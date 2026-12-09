//go:build linux && (amd64 || arm64)

package cuda

import (
	_ "embed"
	"errors"
	"fmt"
	"math"
	"slices"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

//go:generate nvcc -arch=compute_75 -ptx resident_prefill.cu -o resident_prefill.ptx
//go:generate nvcc -arch=compute_80 -ptx resident_prefill.cu -o resident_prefill_sm80.ptx
//go:embed resident_prefill.ptx
var residentPrefillPTX string

//go:embed resident_prefill_sm80.ptx
var residentPrefillSM80PTX string

type residentPrefill struct {
	matvec, matvecShort, matvecBatch, matvecBatchVec4, matvecPair, matvecTriple, reduce uintptr
	matvecPairRegisters, matvecTripleRegisters                                          uintptr
	gateUpSwigluBatch, gateUpSwigluVec4                                                 uintptr
	tokens, routesPerTile                      int
	scratchWords                               int
	order                                      []int
	metadata                                   []uint32
	groups, tokenIDs, scatter                  uint64
	weights, input, inputRot                   uint64
	gate, act, partial, out                    uint64
	router                                     *residentPrefillRouter
}

// EnableTQ3Prefill allocates the bounded workspace and loads the block kernels.
func (m *ResidentExperts) EnableTQ3Prefill(tokens int) error {
	return m.EnableTQ3PrefillWithTile(tokens, 4)
}

// EnableTQ3PrefillWithTile selects how many routes share one expert weight tile.
func (m *ResidentExperts) EnableTQ3PrefillWithTile(tokens, routesPerTile int) error {
	var kernel string
	switch routesPerTile {
	case 4:
		kernel = "eos_tq3_prefill_matvec"
	case 8:
		kernel = "eos_tq3_prefill_matvec8"
	case 16:
		kernel = "eos_tq3_prefill_matvec16"
	default:
		return fmt.Errorf("resident TQ3 prefill requires a route tile of 4, 8, or 16")
	}
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 || m.prefill != nil || m.tq3 == 0 || tokens < 2 || tokens > backend.MaxResidentExpertPrefillBlock {
		return fmt.Errorf("resident prefill requires an open TQ3 workspace and a block size from 2 to %d", backend.MaxResidentExpertPrefillBlock)
	}
	routes := tokens * r.topK
	b := &residentPrefill{tokens: tokens, routesPerTile: routesPerTile, order: make([]int, routes), metadata: make([]uint32, 6*routes),
		scratchWords: routes * max(r.hidden, 2*r.width)}
	return r.withContext(func() (err error) {
		var module uintptr
		if r.d.load(&module, residentPrefillSM80PTX) != 0 {
			if err = routedCUDAError("load prefill module", r.d.load(&module, residentPrefillPTX)); err != nil {
				return err
			}
		}
		defer func() {
			if err != nil {
				err = errors.Join(err, routedCUDAError("unload incomplete prefill module", r.d.unload(module)))
			}
		}()
		if err = routedCUDAError("load prefill matvec", r.d.function(&b.matvec, module, kernel)); err != nil {
			return err
		}
		if err = routedCUDAError("load short TQ3 prefill matvec", r.d.function(&b.matvecShort, module, "eos_tq3_prefill_matvec_short")); err != nil {
			return err
		}
		if err = routedCUDAError("load batch TQ3 prefill matvec", r.d.function(&b.matvecBatch, module, "eos_tq3_prefill_matvec_batch")); err != nil {
			return err
		}
		if err = routedCUDAError("load aligned vec4 batch TQ3 prefill matvec", r.d.function(&b.matvecBatchVec4, module, "eos_tq3_prefill_matvec_batch_vec4")); err != nil {
			return err
		}
		if err = routedCUDAError("load paired TQ3 prefill matvec", r.d.function(&b.matvecPair, module, "eos_tq3_prefill_matvec_pair")); err != nil {
			return err
		}
		if err = routedCUDAError("load triple TQ3 prefill matvec", r.d.function(&b.matvecTriple, module, "eos_tq3_prefill_matvec_triple")); err != nil {
			return err
		}
		if err = routedCUDAError("load resident two-position TQ3 matvec", r.d.function(&b.matvecPairRegisters, module, "eos_tq3_prefill_matvec_pair_registers")); err != nil {
			return err
		}
		if err = routedCUDAError("load resident three-position TQ3 matvec", r.d.function(&b.matvecTripleRegisters, module, "eos_tq3_prefill_matvec_triple_registers")); err != nil {
			return err
		}
		if err = routedCUDAError("load prefill reduce", r.d.function(&b.reduce, module, "eos_tq3_prefill_reduce")); err != nil {
			return err
		}
		if err = routedCUDAError("load fused gate_up swiglu TQ3 batch", r.d.function(&b.gateUpSwigluBatch, module, "eos_tq3_prefill_gate_up_swiglu_batch")); err != nil {
			return err
		}
		if err = routedCUDAError("load aligned vec4 fused gate_up swiglu TQ3", r.d.function(&b.gateUpSwigluVec4, module, "eos_tq3_prefill_gate_up_swiglu_vec4")); err != nil {
			return err
		}

		// All offsets are in floats or 32-bit routing words. The metadata is
		// copied together and the vector buffers stay aligned for float4 loads.
		padding := (-len(b.metadata)) & 3
		layout := []struct {
			ptr   *uint64
			words int
		}{
			{&b.groups, 3 * routes}, {&b.tokenIDs, routes}, {&b.scatter, routes}, {&b.weights, routes + padding},
			{&b.input, tokens * r.hidden}, {&b.act, max(tokens*r.hidden, routes*r.width)},
			{&b.partial, b.scratchWords}, {&b.out, tokens * r.hidden},
		}
		n := 0
		for _, buf := range layout {
			n += 4 * buf.words
		}
		var workspace uint64
		if err = r.allocate(&workspace, n, true); err != nil {
			return err
		}
		for _, buf := range layout {
			*buf.ptr = workspace
			workspace += uint64(4 * buf.words)
		}
		// SwiGLU consumes gate outputs before the down projection overwrites
		// them. The routed gate projection consumes inputRot before SwiGLU.
		b.gate, b.inputRot = b.partial, b.act
		r.prefillModule, m.prefill = module, b
		return nil
	})
}

// Attention, DeltaNet, residual mixing, and routed experts use the scratch
// in sequence on the same stream. Each caller supplies its simultaneous buffers.
func (b *residentPrefill) reuseScratch(buffers ...prefillBuffer) bool {
	words := 0
	for _, buffer := range buffers {
		words += buffer.words
	}
	if words > b.scratchWords {
		return false
	}
	address := b.partial
	for _, buffer := range buffers {
		*buffer.ptr = address
		address += uint64(4 * buffer.words)
	}
	return true
}

// ForwardResidentBlock shares weights between routes from different tokens and
// combines outputs in each token's original route order.
func (m *ResidentExperts) ForwardResidentBlock(layer int, dst, input []float32, routes []backend.ExpertRoute) error {
	return m.forwardResidentBlock(layer, dst, input, routes, nil)
}

func (m *ResidentExperts) ForwardResidentBlockWithRouter(layer int, dst, input []float32, selectRoutes func([]float32) ([]backend.ExpertRoute, error)) error {
	if selectRoutes == nil {
		return fmt.Errorf("resident prefill router requires an expert selector")
	}
	return m.forwardResidentBlock(layer, dst, input, nil, selectRoutes)
}

func (m *ResidentExperts) forwardResidentBlock(layer int, dst, input []float32, routes []backend.ExpertRoute,
	selectRoutes func([]float32) ([]backend.ExpertRoute, error)) error {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	b := m.prefill
	tokens := len(input) / r.hidden
	if r.lib == 0 || b == nil || tokens < 1 || tokens > b.tokens || len(input) != tokens*r.hidden ||
		len(dst) != len(input) || layer < 0 || layer >= len(m.banks) || (selectRoutes != nil && b.router == nil) {
		return fmt.Errorf("invalid resident TQ3 prefill block")
	}
	return r.withContext(func() error {
		if err := routedCUDAError("upload prefill inputs", r.d.upload(b.input, unsafe.Pointer(&input[0]), uintptr(len(input)*4))); err != nil {
			return err
		}
		if selectRoutes != nil {
			scores, err := b.router.forward(r, layer, tokens, m.numExperts, b.input)
			if err != nil {
				return err
			}
			routes, err = selectRoutes(scores)
			if err != nil {
				return err
			}
		}
		if len(routes) != tokens*r.topK {
			return fmt.Errorf("invalid resident TQ3 prefill route count")
		}
		groups, err := b.packRoutes(routes, m.numExperts, r.topK)
		if err != nil {
			return err
		}
		if err := routedCUDAError("upload prefill routing", r.d.upload(b.groups, unsafe.Pointer(&b.metadata[0]), uintptr(len(b.metadata)*4))); err != nil {
			return err
		}
		shared := m.shared.loaded(layer)
		if err := m.enqueuePrefillExperts(layer, tokens, b.input, groups, 0, shared); err != nil {
			return err
		}
		if err := routedCUDAError("download prefill outputs", r.d.download(unsafe.Pointer(&dst[0]), b.out, uintptr(len(dst)*4))); err != nil {
			return err
		}
		r.stats.ExpertBatches += uint64(tokens)
		r.stats.ExpertEvaluations += uint64(len(routes))
		r.stats.PrefillExpertBlocks++
		r.stats.PrefillExpertTokens += uint64(tokens)
		if selectRoutes != nil {
			r.stats.RouterPrefillTokens += uint64(tokens)
		}
		if shared {
			r.stats.SharedExpertTokens += uint64(tokens)
			r.stats.SharedExpertPrefillTokens += uint64(tokens)
		}
		return nil
	})
}

func (m *ResidentExperts) enqueuePrefillExperts(layer, tokens int, input uint64, groups int, active uint64, shared bool) error {
	return m.enqueuePrefillExpertsWithBias(layer, tokens, input, groups, active, shared, false)
}

func (m *ResidentExperts) enqueuePrefillExpertsWithBias(layer, tokens int, input uint64, groups int, active uint64, shared, joinSharedFork bool) error {
	r, b := m.r, m.prefill
	routes := tokens * r.topK
	short := 0
	if tokens <= residentBatchMaxTokens {
		short = tokens
	}
	if err := m.rotateInput(input, b.inputRot, r.hidden, tokens); err != nil {
		return err
	}
	if short != 0 && b.routesPerTile <= 8 && b.gateUpSwigluBatch != 0 && m.rotateOnlyFn != 0 {
		w32, c32, s32, comp := int32(r.width), int32(r.hidden), int32(m.gateBytes), m.tq3-1
		bank := m.banks[layer][0]
		gateKernel := b.gateUpSwigluBatch
		if b.gateUpSwigluVec4 != 0 && r.hidden%512 == 0 && m.gateBytes%16 == 0 && (bank&15) == 0 {
			gateKernel = b.gateUpSwigluVec4
		}
		if err := r.gpuLaunch(gateKernel, (r.width+3)/4, groups, 128,
			unsafe.Pointer(&bank), unsafe.Pointer(&b.inputRot), unsafe.Pointer(&b.gate),
			unsafe.Pointer(&b.groups), unsafe.Pointer(&b.tokenIDs), unsafe.Pointer(&m.centroids),
			unsafe.Pointer(&w32), unsafe.Pointer(&c32), unsafe.Pointer(&s32), unsafe.Pointer(&comp), unsafe.Pointer(&active)); err != nil {
			return err
		}
		rounds := m.rotationRounds
		if err := r.gpuLaunch(m.rotateOnlyFn, r.width/backend.RoutedTQ3GroupSize, routes, backend.RoutedTQ3GroupSize,
			unsafe.Pointer(&b.gate), unsafe.Pointer(&b.act), unsafe.Pointer(&m.perm), unsafe.Pointer(&m.sign1), unsafe.Pointer(&m.sign2),
			unsafe.Pointer(&w32), unsafe.Pointer(&rounds)); err != nil {
			return err
		}
	} else {
		if err := m.prefillMatVec(m.banks[layer][0], b.inputRot, b.gate, b.tokenIDs, active, 2*r.width, r.hidden, m.gateBytes, groups, short); err != nil {
			return err
		}
		if err := m.swigluRotate(b.gate, b.act, r.width, routes); err != nil {
			return err
		}
	}
	if err := m.prefillMatVec(m.banks[layer][1], b.act, b.partial, 0, active, r.hidden, r.width, m.downBytes, groups, short); err != nil {
		return err
	}
	hidden, topK := int32(r.hidden), int32(r.topK)
	redBlocks, redThreads := (r.hidden+127)/128, 128
	if r.hidden%4 == 0 {
		redBlocks, redThreads = (r.hidden/4+31)/32, 32
	}
	var bias uint64
	if joinSharedFork {
		if err := r.decodeGraphs.join(); err != nil {
			return err
		}
		bias = m.shared.out
	}
	if err := r.gpuLaunch(b.reduce, redBlocks, tokens, redThreads, unsafe.Pointer(&b.partial),
		unsafe.Pointer(&b.scatter), unsafe.Pointer(&b.weights), unsafe.Pointer(&b.out), unsafe.Pointer(&bias),
		unsafe.Pointer(&hidden), unsafe.Pointer(&topK)); err != nil {
		return err
	}
	if shared {
		return m.shared.forward(r, layer, tokens, input, b.out)
	}
	return nil
}

func (b *residentPrefill) batchRouteTile(tokens int) int {
	if tokens <= residentBatchMaxTokens && b.routesPerTile > 8 {
		return 8
	}
	return b.routesPerTile
}

func (b *residentPrefill) packRoutes(routes []backend.ExpertRoute, experts, topK int) (int, error) {
	order := b.order[:len(routes)]
	for i, route := range routes {
		if route.Expert < 0 || route.Expert >= experts {
			return 0, fmt.Errorf("invalid resident expert %d", route.Expert)
		}
		order[i] = i
	}
	slices.SortFunc(order, func(i, j int) int {
		if byExpert := routes[i].Expert - routes[j].Expert; byExpert != 0 {
			return byExpert
		}
		return i - j
	})
	capacity := len(b.order)
	tile := b.batchRouteTile(len(routes) / topK)
	groups := 0
	for start := 0; start < len(order); {
		expert := routes[order[start]].Expert
		end := start + 1
		for end < min(start+tile, len(order)) && routes[order[end]].Expert == expert {
			end++
		}
		b.metadata[3*groups], b.metadata[3*groups+1], b.metadata[3*groups+2] = uint32(expert), uint32(start), uint32(end-start)
		groups++
		start = end
	}
	for slot, original := range order {
		b.metadata[3*capacity+slot] = uint32(original / topK)
		b.metadata[4*capacity+original] = uint32(slot)
		b.metadata[5*capacity+original] = math.Float32bits(routes[original].Weight)
	}
	return groups, nil
}

func (m *ResidentExperts) prefillMatVec(bank, input, out, tokens, active uint64, rows, cols, stride, groups, short int) error {
	b := m.prefill
	r32, c32, s32, compact := int32(rows), int32(cols), int32(stride), m.tq3-1
	kernel, rowsPerBlock, threads := b.matvec, 4, 128
	// Shared-pointer short kernels avoid register pointer pressure and beat RegisterPointers by 0.25-0.43 ms.
	if short == 2 {
		kernel, rowsPerBlock = b.matvecPair, 8
	} else if short == 3 {
		kernel, rowsPerBlock = b.matvecTriple, 8
	} else if short > 5 {
		kernel, rowsPerBlock = b.matvecBatch, 8
		if b.matvecBatchVec4 != 0 && cols%512 == 0 && stride%16 == 0 && (bank&15) == 0 {
			kernel = b.matvecBatchVec4
		}
	} else if short != 0 {
		kernel, rowsPerBlock = b.matvecShort, 8
	} else if b.routesPerTile == 8 || b.routesPerTile == 16 {
		rowsPerBlock, threads = 128, 256
	}
	return m.r.gpuLaunch(kernel, (rows+rowsPerBlock-1)/rowsPerBlock, groups, threads, unsafe.Pointer(&bank), unsafe.Pointer(&input),
		unsafe.Pointer(&out), unsafe.Pointer(&b.groups), unsafe.Pointer(&tokens), unsafe.Pointer(&m.centroids),
		unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&s32), unsafe.Pointer(&compact), unsafe.Pointer(&active))
}
