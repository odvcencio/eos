//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	_ "embed"
	"math"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

// Disk-backed Q4 slots span all layers, so the physical index can exceed
// the number of logical experts in a layer.
func (m *ResidentExperts) q4BankSlots() int {
	if m.paged != nil {
		return m.r.stats.CacheSlots
	}
	return m.numExperts
}

// An indexed kernel takes byte pitches as u32. Zero broadcasts, so check
// the full size before narrowing and bound the last bank address as well.
func (m *ResidentExperts) kudaBank(bank, input, out uint64, rows, cols, pitch int) (kudaQ4Projection, bool) {
	a, ok := kudaQ4Args(bank, input, out, rows, cols)
	if !ok || pitch <= 0 || pitch > math.MaxUint32 || pitch != backend.Q4PageMatrixBytes(rows, cols) ||
		uint64(m.q4BankSlots()) > (math.MaxUint64-bank)/uint64(pitch) {
		return kudaQ4Projection{}, false
	}
	return a, true
}

// The TQ3 warp reads two rows at a time, with one register per norm.
// Four groups share an unrolled loop. Only contiguous rotated inputs
// and complete tiles are eligible. Mapped UVA banks use the same layout.
func (m *ResidentExperts) canKudaTQ3(bank, input, out uint64, rows, cols, pitch, step, count int) bool {
	if !m.r.kuda.standalone || (m.tq3 != 1 && m.tq3 != 2) ||
		rows <= 0 || rows%8 != 0 || rows > math.MaxInt32 || cols <= 0 || cols > 2048 || cols%256 != 0 ||
		count <= 0 || count > 65535 || count > m.r.topK || rows > math.MaxUint32/count ||
		(step != 0 && step != cols) || m.numExperts <= 0 || m.numExperts > 65536 ||
		bank == 0 || bank%4 != 0 || input == 0 || input%16 != 0 || out == 0 || out%8 != 0 ||
		m.ids == 0 || m.ids%4 != 0 || m.centroids == 0 || m.centroids%4 != 0 {
		return false
	}
	size := backend.ExpertTQ3.MatrixBytes(rows, cols)
	if m.tq3 == 2 {
		size = tq3CompactBytes(rows, cols)
	}
	return size == pitch && size > 0 && size <= math.MaxUint32 &&
		uint64(m.numExperts) <= (math.MaxUint64-bank)/uint64(size)
}

// Cached routes address a smaller slot array. Pass that bound to the
// kernel in place of the number of experts in the original weight bank.
func (m *ResidentExperts) launchKudaTQ3(fn uintptr, bank, input, out, ids uint64, rows, cols, stride, inputStride, count, limit int) error {
	r32, c32, b32, i32 := int32(rows), int32(cols), int32(stride), int32(inputStride)
	centroids, tq3, n := m.centroids, m.tq3, uint32(limit)
	if err := m.r.gpuLaunch(fn, rows/8, count, 128, unsafe.Pointer(&bank), unsafe.Pointer(&input), unsafe.Pointer(&out),
		unsafe.Pointer(&ids), unsafe.Pointer(&centroids), unsafe.Pointer(&tq3), unsafe.Pointer(&r32), unsafe.Pointer(&c32),
		unsafe.Pointer(&b32), unsafe.Pointer(&i32), unsafe.Pointer(&n)); err != nil {
		return err
	}
	if inputStride == 0 {
		m.r.stats.KudaTQ3Gate = true
	} else {
		m.r.stats.KudaTQ3Down = true
	}
	return nil
}

// The gate and up rows share an input. Preserve both raw projections when
// training needs gateOut, or when the activation uses a softcap.
func (m *ResidentExperts) enqueueKudaQ4(banks [2]uint64, input uint64, count int, h *hotExperts, layer int, keepGate bool) (bool, error) {
	r := m.r
	routeIDs, slots := m.ids, m.q4BankSlots()
	if m.paged != nil {
		routeIDs = r.cache.ids
	}
	if !r.kuda.standalone || m.kudaQ4 == 0 || m.tq3 != 0 || slots <= 0 || slots > 65536 ||
		count <= 0 || count > r.topK || count > 65535 || routeIDs == 0 || routeIDs%4 != 0 ||
		r.width <= 0 || r.width > math.MaxInt32/2 || r.hidden <= 0 || r.hidden > math.MaxInt32 ||
		(2*r.width) > math.MaxInt32/count || r.hidden > math.MaxInt32/count {
		return false, nil
	}
	const (
		signedSlots uint32 = 1
		swiglu      uint32 = 2
	)
	ids := [2]uint64{routeIDs, routeIDs}
	limit := [2]uint32{uint32(slots), uint32(slots)}
	var modes [2]uint32
	if h != nil {
		if h.slots < int32(count) || int(h.slots) > m.numExperts || h.routes == 0 || h.routes%4 != 0 {
			return false, nil
		}
		for col, cache := range h.layers[layer].banks {
			if cache != 0 {
				banks[col], ids[col], limit[col], modes[col] = cache, h.routes, uint32(h.slots), signedSlots
			}
		}
	}
	gateOut := r.gateOut
	if !keepGate && r.gateSoftcap == 0 && r.upSoftcap == 0 {
		modes[0] |= swiglu
		gateOut = r.activated
	}
	// Validate both matrices before submitting either projection.
	if _, ok := m.kudaBank(banks[0], input, gateOut, 2*r.width, r.hidden, m.gateBytes); !ok {
		return false, nil
	}
	if _, ok := m.kudaBank(banks[1], r.activated, r.partial, r.hidden, r.width, m.downBytes); !ok {
		return false, nil
	}
	project := func(col int, x, out uint64, rows, cols, pitch, step int) error {
		if modes[col]&signedSlots != 0 {
			if err := routedCUDAError("wait for Kuda Q4 hot bank", h.driver.waitEvent(r.launchStream, h.done[col], 0)); err != nil {
				return err
			}
		}
		nr, nc, bytes, stride := uint32(rows), uint32(cols), uint32(pitch), uint32(step)
		// Uncached host memory favors aligned vector reads over PCIe.
		// A hot bank has already been copied to device memory.
		fn := m.kudaQ4
		mapped := h == nil && len(m.uvaBanks) != 0 && m.uvaBanks[layer][col] &&
			m.kudaQ4Mapped != 0 && cols%2048 == 0 && banks[col]%16 == 0 && pitch%16 == 0
		if mapped {
			fn = m.kudaQ4Mapped
		}
		if err := r.gpuLaunch(fn, (rows+7)/8, count, 128,
			unsafe.Pointer(&banks[col]), unsafe.Pointer(&x), unsafe.Pointer(&out), unsafe.Pointer(&ids[col]),
			unsafe.Pointer(&nr), unsafe.Pointer(&nc), unsafe.Pointer(&bytes), unsafe.Pointer(&stride),
			unsafe.Pointer(&limit[col]), unsafe.Pointer(&modes[col])); err != nil {
			return err
		}
		if modes[col]&signedSlots != 0 {
			r.stats.KudaQ4Cached = true
		} else if mapped {
			r.stats.KudaQ4Mapped = true
		}
		return nil
	}
	if err := project(0, input, gateOut, 2*r.width, r.hidden, m.gateBytes, 0); err != nil {
		return true, err
	}
	if modes[0]&swiglu != 0 {
		r.stats.KudaExpertGate = true
	} else if err := r.activate(count); err != nil {
		return true, err
	}
	if err := project(1, r.activated, r.partial, r.hidden, r.width, m.downBytes, r.width); err != nil {
		return true, err
	}
	r.stats.KudaExpertDown = true
	return true, nil
}

// The looped forward pass only needs the activation.
func (m *ResidentExperts) enqueueLoopedExperts(layer int, input uint64, count int) error {
	r := m.r
	if m.paged != nil || r.kuda.q4Gate == 0 || m.tq3 != 0 || r.gateSoftcap != 0 || r.upSoftcap != 0 ||
		r.hot != nil && r.hot.layers[layer].bytes != 0 ||
		count <= 0 || count > 65535 || m.numExperts <= 0 || m.numExperts > math.MaxUint32 ||
		m.ids == 0 || m.ids%4 != 0 || r.width <= 0 || r.width > math.MaxInt32/2 || r.width%64 != 0 {
		return m.enqueueRouted(layer, input, count)
	}
	banks := m.banks[layer]
	gate, ok := m.kudaBank(banks[0], input, r.activated, 2*r.width, r.hidden, m.gateBytes)
	if !ok {
		return m.enqueueRouted(layer, input, count)
	}

	// A bank packs both sets of codes, then both sets of scales.
	// Pitch selects an expert. The input is broadcast to every route.
	rows, slots, n := uint32(r.width), uint32(count), uint32(m.numExperts)
	pitch, zero := uint32(m.gateBytes), uint32(0)
	up := gate.codes + uint64(r.width)*uint64(r.hidden)/2
	upScales := gate.scales + uint64(r.width)*uint64(r.hidden/backend.RoutedQ4GroupSize)*4
	ids := m.ids
	if err := r.gpuLaunch(r.kuda.q4Gate, (r.width+3)/4, count, 128,
		unsafe.Pointer(&gate.codes), unsafe.Pointer(&gate.scales), unsafe.Pointer(&up), unsafe.Pointer(&upScales),
		unsafe.Pointer(&gate.input), unsafe.Pointer(&gate.output), unsafe.Pointer(&rows), unsafe.Pointer(&gate.words),
		unsafe.Pointer(&ids), unsafe.Pointer(&slots), unsafe.Pointer(&n),
		unsafe.Pointer(&pitch), unsafe.Pointer(&pitch), unsafe.Pointer(&pitch), unsafe.Pointer(&pitch), unsafe.Pointer(&zero)); err != nil {
		return err
	}
	r.stats.KudaExpertGate = true

	if r.kuda.standalone && r.kuda.q4Indexed != 0 {
		if down, ok := m.kudaBank(banks[1], r.activated, r.partial, r.hidden, r.width, m.downBytes); ok {
			pitch, inputStride := uint32(m.downBytes), uint32(r.width*4)
			if err := r.gpuLaunch(r.kuda.q4Indexed, (r.hidden+3)/4, count, 128,
				unsafe.Pointer(&down.codes), unsafe.Pointer(&down.scales), unsafe.Pointer(&down.input), unsafe.Pointer(&down.output),
				unsafe.Pointer(&down.rows), unsafe.Pointer(&down.words), unsafe.Pointer(&ids), unsafe.Pointer(&slots), unsafe.Pointer(&n),
				unsafe.Pointer(&pitch), unsafe.Pointer(&pitch), unsafe.Pointer(&inputStride)); err != nil {
				return err
			}
			r.stats.KudaExpertDown = true
			return nil
		}
	}
	return m.multiply(banks[1], r.activated, r.partial, r.hidden, r.width, m.downBytes, r.width, count, false)
}

//go:embed kuda_tq3.ptx.gz
var kudaTQ3PTX []byte

type kudaTQ3Kernels struct {
	tensorModule, pack, swigluPack, tensor, staged uintptr
	module, rotate, swiglu, grouped                uintptr
	batchReduce, prefillReduce                     uintptr
}

// Load only for resident TQ3. No module loads or lookups during capture.
func (r *RoutedQ4) loadKudaTQ3() error {
	k := &r.tq3Kernels
	if err := routedCUDAError("load Kuda TQ3 kernels", loadPTXGZ(r.d.load, &k.module, kudaTQ3PTX)); err != nil {
		return err
	}
	for _, entry := range []struct {
		fn   *uintptr
		name string
	}{
		{&k.rotate, "kd_tq3_rotate"},
		{&k.swiglu, "kd_tq3_swiglu_rotate"},
		{&k.grouped, "kd_tq3_grouped"},
		{&k.batchReduce, "kd_tq3_batch_reduce"},
		{&k.prefillReduce, "kd_tq3_prefill_reduce"},
	} {
		if err := routedCUDAError(entry.name, r.d.function(entry.fn, k.module, entry.name)); err != nil {
			return err
		}
	}
	return nil
}

func (m *ResidentExperts) canKudaRotate(input, out uint64, cols, count int, fused bool) bool {
	size := cols
	if fused {
		if cols > math.MaxInt32/2 {
			return false
		}
		size *= 2
	}
	return m.r.kuda.standalone && m.rotationRounds >= 1 && m.rotationRounds <= 8 &&
		cols > 0 && cols%backend.RoutedTQ3GroupSize == 0 && count > 0 && count <= 65535 && size <= math.MaxInt32/count &&
		input != 0 && out != 0 && m.perm != 0 && m.sign1 != 0 && m.sign2 != 0 && (input|out|m.perm|m.sign1|m.sign2)%4 == 0
}

// Prefill selects each bank by a sorted (expert, first, count) triple.
// A nil token map means the input rows already follow this order.
func (m *ResidentExperts) canKudaGrouped(bank, input, out, ids, active uint64, rows, cols, stride, groups, batch int) bool {
	r, b := m.r, m.prefill
	if b == nil || !r.kuda.standalone || batch <= 0 || batch > b.tokens || r.topK <= 0 ||
		r.topK > math.MaxInt32/batch || groups <= 0 || groups > 65535 || groups > batch*r.topK ||
		b.groups == 0 || (b.groups|ids|active)%4 != 0 || bank%16 != 0 ||
		rows > math.MaxInt32/(batch*r.topK) || cols > math.MaxInt32/(batch*r.topK) {
		return false
	}
	// This checks one projection's layout and pitch. The group count
	// above bounds the launch independently of the decode route IDs.
	return m.canKudaTQ3(bank, input, out, rows, cols, stride, 0, 1)
}

func (m *ResidentExperts) kudaReduce(bias uint64, tokens int) uintptr {
	b, r := m.prefill, m.r
	if b == nil || tokens > b.tokens || !r.kuda.standalone || r.hidden <= 0 || r.hidden%4 != 0 || tokens <= 0 || tokens > 65535 ||
		r.topK <= 0 || r.topK > math.MaxInt32/tokens || r.hidden > math.MaxInt32/(tokens*r.topK) ||
		b.partial == 0 || b.out == 0 || (b.partial|b.out|bias)%16 != 0 ||
		b.scatter == 0 || b.weights == 0 || (b.scatter|b.weights)%4 != 0 {
		return 0
	}
	if tokens <= residentBatchMaxTokens {
		return r.tq3Kernels.batchReduce
	}
	return r.tq3Kernels.prefillReduce
}

//go:embed kuda_tq3_tensor.ptx.gz
var kudaTQ3TensorPTX []byte

// Resolve these entries only for SM80+ prefill. The tensor module and
// kernel handles belong to the same context as the FP32 variants.
func (r *RoutedQ4) loadKudaTQ3Tensor() error {
	k := &r.tq3Kernels
	if k.tensorModule != 0 {
		return nil
	}
	if err := routedCUDAError("load Kuda TQ3 tensor kernels", loadPTXGZ(r.d.load, &k.tensorModule, kudaTQ3TensorPTX)); err != nil {
		return err
	}
	for _, entry := range []struct {
		fn   *uintptr
		name string
	}{
		{&k.pack, "kd_tq3_pack"},
		{&k.swigluPack, "kd_tq3_swiglu_pack"},
		{&k.tensor, "kd_tq3_tensor"},
		{&k.staged, "kd_tq3_tensor_staged"},
	} {
		if err := routedCUDAError(entry.name, r.d.function(entry.fn, k.tensorModule, entry.name)); err != nil {
			r.d.unload(k.tensorModule)
			k.tensorModule, k.pack, k.swigluPack, k.tensor, k.staged = 0, 0, 0, 0, 0
			return err
		}
	}
	return nil
}

// Decide on the packing and its consumer together. A fallback projection
// must never interpret split FP16 pairs as an ordinary FP32 activation.
func (m *ResidentExperts) canKudaTensor(tokens, groups int, active uint64, down bool, bank, input uint64) bool {
	r, b := m.r, m.prefill
	k := r.tq3Kernels
	if b == nil || k.tensor == 0 || tokens <= residentBatchMaxTokens || (b.routesPerTile != 8 && b.routesPerTile != 16) {
		return false
	}
	if down {
		return k.swigluPack != 0 && r.gateSoftcap == 0 && r.upSoftcap == 0 &&
			m.canKudaGrouped(bank, b.act, b.partial, 0, active, r.hidden, r.width, m.downBytes, groups, tokens) &&
			r.hidden%64 == 0 && m.canKudaRotate(b.gate, b.act, r.width, tokens*r.topK, true)
	}
	return k.pack != 0 && r.width%32 == 0 && b.tokenIDs != 0 &&
		m.canKudaRotate(input, b.inputRot, r.hidden, tokens, false) &&
		m.canKudaGrouped(bank, b.inputRot, b.gate, b.tokenIDs, active, 2*r.width, r.hidden, m.gateBytes, groups, tokens)
}

func (m *ResidentExperts) packTQ3(fn uintptr, input, out uint64, cols, count int) error {
	width, rounds := int32(cols), m.rotationRounds
	return m.r.gpuLaunch(fn, cols/backend.RoutedTQ3GroupSize, count, backend.RoutedTQ3GroupSize,
		unsafe.Pointer(&input), unsafe.Pointer(&out), unsafe.Pointer(&m.perm), unsafe.Pointer(&m.sign1), unsafe.Pointer(&m.sign2),
		unsafe.Pointer(&width), unsafe.Pointer(&rounds))
}
