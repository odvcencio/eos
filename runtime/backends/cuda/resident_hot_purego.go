//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"errors"
	"fmt"
	"math"
	"os"
	"strconv"
	"unsafe"

	"m31labs.dev/eos/runtime/moecache"
)

// Each layer owns its tags and its spilled projections. The two projections
// share one replacement decision. Route order and reduction order never change.
type hotExpertLayer struct {
	tags, ages uint64
	banks      [2]uint64
	bytes      int32
}

type hotExperts struct {
	layers                         []hotExpertLayer
	slots                          int32
	plan, fill, matvec             uintptr
	kudaPlan, kudaFill, kudaCached uintptr
	routes, stats                  uint64
	// Separate from the shared-expert and DFlash branches, which can already
	// be in flight when the router emits its choices.
	driver        *routedDecodeGraphs
	stream, start uintptr
	done          [2]uintptr
	failed        error
}

func hotExpertSlots(value string, topK, experts int) (int, error) {
	if value == "" || value == "0" {
		return 0, nil
	}
	n, err := strconv.Atoi(value)
	if err != nil || n < topK || n > min(1024, experts) {
		return 0, fmt.Errorf("EOS_CUDA_HOT_EXPERT_SLOTS must be zero or between %d and %d per spilled layer", topK, min(1024, experts))
	}
	return n, nil
}

// Size once during setup. The graph keeps fixed addresses and the router
// never needs to copy expert IDs back to the CPU.
func (m *ResidentExperts) hotExpertLayout(available uint64, slotValue, mibValue string) (*hotExperts, error) {
	topK := m.r.topK
	slots, err := hotExpertSlots(slotValue, topK, m.numExperts)
	if err != nil {
		return nil, err
	}
	var mib uint64
	if mibValue != "" {
		mib, err = strconv.ParseUint(mibValue, 10, 64)
		if err != nil || mib > math.MaxUint64>>20 {
			return nil, fmt.Errorf("EOS_CUDA_HOT_EXPERT_MIB must be a nonnegative integer MiB count that fits in bytes")
		}
	}
	if slots != 0 && mib != 0 {
		return nil, fmt.Errorf("set only one of EOS_CUDA_HOT_EXPERT_SLOTS and EOS_CUDA_HOT_EXPERT_MIB")
	}
	if slots == 0 && mib == 0 {
		return nil, nil
	}
	lo, hi := slots, slots
	if mib != 0 {
		available = min(available, mib<<20)
		lo, hi = topK, min(1024, m.numExperts)
	}
	strides := [2]int{m.gateBytes, m.downBytes}
	layerBytes := make([]uint64, len(m.uvaBanks))
	for l, banks := range m.uvaBanks {
		for col, spill := range banks {
			if !spill {
				continue
			}
			size := strides[col]
			if size <= 0 || size%16 != 0 || size > math.MaxInt32-int(layerBytes[l]) {
				return nil, fmt.Errorf("CUDA hot expert stride must be a positive multiple of 16 and fit in a signed 32-bit layer size")
			}
			layerBytes[l] += uint64(size)
		}
	}
	// Four 64-bit counters and one route index per selection are fixed.
	// Each slot adds a 32-bit expert tag and a 32-bit age per active layer.
	slots, err = moecache.UniformSlots(min(available, math.MaxInt), 32+4*uint64(topK), 8, layerBytes, lo, hi)
	if err != nil {
		return nil, fmt.Errorf("CUDA hot experts after resident banks: %w", err)
	}
	h := &hotExperts{layers: make([]hotExpertLayer, len(layerBytes)), slots: int32(slots)}
	for l, n := range layerBytes {
		h.layers[l].bytes = int32(n)
	}
	return h, nil
}

func (m *ResidentExperts) initHotExperts(available uint64) error {
	if len(m.uvaBanks) == 0 {
		return nil
	}
	r := m.r
	mibEnv := os.Getenv("EOS_CUDA_HOT_EXPERT_MIB")
	if mibEnv == "auto" {
		var uvaBytes uint64
		strides := [2]int{m.gateBytes, m.downBytes}
		for _, banks := range m.uvaBanks {
			for col, spill := range banks {
				if spill && strides[col] > 0 {
					uvaBytes += uint64(strides[col]) * uint64(m.numExperts)
				}
			}
		}
		if autoMiB := autoHotExpertMiB(available, uvaBytes); autoMiB > 0 {
			mibEnv = strconv.FormatUint(autoMiB, 10)
		} else {
			mibEnv = ""
		}
	}
	h, err := m.hotExpertLayout(available, os.Getenv("EOS_CUDA_HOT_EXPERT_SLOTS"), mibEnv)
	if err != nil || h == nil {
		return err
	}
	slots := int(h.slots)
	strides := [2]int{m.gateBytes, m.downBytes}
	payload, active := 0, 0
	for _, l := range h.layers {
		if l.bytes != 0 {
			active++
			payload += slots * int(l.bytes)
		}
	}
	meta := 32 + 4*r.topK + 8*slots*active
	h.driver, err = r.graphDriver()
	if err != nil {
		return err
	}
	for _, k := range []struct {
		name string
		dst  *uintptr
	}{
		{"eos_hot_plan", &h.plan}, {"eos_hot_fill", &h.fill}, {"eos_hot_matvec", &h.matvec},
	} {
		if err := routedCUDAError(k.name, r.d.function(k.dst, r.module, k.name)); err != nil {
			return err
		}
	}
	// Resolve the cache entries before stream capture. Both planners
	// produce the same signed route IDs, so large caches can still use
	// Kuda for the page copies and the cached projection.
	if r.kuda.standalone && r.kudaSumModule != 0 {
		if slots <= 32 {
			if err := routedCUDAError("kd_hot_plan", r.d.function(&h.kudaPlan, r.kudaSumModule, "kd_hot_plan")); err != nil {
				return err
			}
		}
		if err := routedCUDAError("kd_hot_fill", r.d.function(&h.kudaFill, r.kudaSumModule, "kd_hot_fill")); err != nil {
			return err
		}
		if m.tq3 != 0 {
			if err := routedCUDAError("kd_expert_tq3_cached", r.d.function(&h.kudaCached, r.kudaSumModule, "kd_expert_tq3_cached")); err != nil {
				return err
			}
		}
	}
	// Close owns partially constructed resources too.
	r.hot = h
	if err := routedCUDAError("create hot expert stream", h.driver.createStream(&h.stream, 1)); err != nil {
		return err
	}
	for _, e := range []*uintptr{&h.start, &h.done[0], &h.done[1]} {
		if err := routedCUDAError("create hot expert event", h.driver.createEvent(e, 2)); err != nil {
			return err
		}
	}
	var slab uint64
	if err := r.allocate(&slab, payload, true); err != nil {
		return err
	}
	if err := r.allocate(&h.stats, meta, true); err != nil {
		return err
	}
	if err := routedCUDAError("zero hot metadata", r.d.memset32(h.stats, 0, uintptr(meta/4))); err != nil {
		return err
	}
	h.routes = h.stats + 32
	next := h.routes + uint64(4*r.topK)
	for l, b := range m.uvaBanks {
		p := &h.layers[l]
		if p.bytes == 0 {
			continue
		}
		p.tags, p.ages = next, next+uint64(4*slots)
		next += uint64(8 * slots)
		if err := routedCUDAError("initialize hot tags", r.d.memset32(p.tags, ^uint32(0), uintptr(slots))); err != nil {
			return err
		}
		for col, spill := range b {
			if spill {
				p.banks[col] = slab
				slab += uint64(slots * strides[col])
			}
		}
	}
	r.stats.CacheSlots = slots * active
	r.stats.CacheBytes = uint64(payload)
	r.stats.ExpertBufferBytes += uint64(payload)
	return nil
}

func (h *hotExperts) close() error {
	var err error
	for _, e := range []uintptr{h.start, h.done[0], h.done[1]} {
		if e != 0 {
			err = errors.Join(err, routedCUDAError("destroy hot expert event", h.driver.destroyEvent(e)))
		}
	}
	if h.stream != 0 {
		err = errors.Join(err, routedCUDAError("destroy hot expert stream", h.driver.destroyStream(h.stream)))
	}
	return err
}

// planAndFill runs entirely on device, including on graph replay. Copy kernels
// gather from pinned UVA pages because the CPU never sees the selected IDs.
// Signal gate/up readiness before beginning the down transfer.
func (h *hotExperts) planAndFill(m *ResidentExperts, layer, count int) error {
	r, p := m.r, h.layers[layer]
	ids, n := m.ids, int32(count)
	plan, threads := h.plan, 1
	if r.kuda.standalone && h.kudaPlan != 0 && count > 0 && count <= int(h.slots) && h.slots <= 32 {
		plan, threads = h.kudaPlan, 32
	}
	if err := r.gpuLaunch(plan, 1, 1, threads, unsafe.Pointer(&ids), unsafe.Pointer(&p.tags), unsafe.Pointer(&p.ages), unsafe.Pointer(&h.routes), unsafe.Pointer(&h.stats), unsafe.Pointer(&n), unsafe.Pointer(&h.slots), unsafe.Pointer(&p.bytes)); err != nil {
		return err
	}
	if threads == 32 {
		r.stats.KudaHotPlan = true
	}
	g := h.driver
	if err := routedCUDAError("signal hot routes", g.recordEvent(h.start, r.launchStream)); err != nil {
		return err
	}
	if err := routedCUDAError("wait for hot routes", g.waitEvent(h.stream, h.start, 0)); err != nil {
		return err
	}
	prev := r.launchStream
	r.launchStream = h.stream
	defer func() { r.launchStream = prev }()
	for col, cache := range p.banks {
		if cache == 0 {
			continue
		}
		src := m.banks[layer][col]
		size := int32([2]int{m.gateBytes, m.downBytes}[col])
		fill := h.fill
		if r.kuda.standalone && h.kudaFill != 0 {
			fill = h.kudaFill
		}
		if err := r.gpuLaunch(fill, (int(size)+4095)/4096, count, 256, unsafe.Pointer(&src), unsafe.Pointer(&cache), unsafe.Pointer(&ids), unsafe.Pointer(&h.routes), unsafe.Pointer(&size)); err != nil {
			return err
		}
		if h.kudaFill != 0 && fill == h.kudaFill {
			r.stats.KudaHotFill = true
		}
		if err := routedCUDAError("signal hot bank ready", g.recordEvent(h.done[col], h.stream)); err != nil {
			return err
		}
	}
	return nil
}

func (h *hotExperts) multiply(m *ResidentExperts, layer, col int, input, out uint64, rows, cols, stride, inputStride, count int) error {
	bank := h.layers[layer].banks[col]
	if bank == 0 {
		return m.multiply(m.banks[layer][col], input, out, rows, cols, stride, inputStride, count, len(m.uvaBanks) != 0 && m.uvaBanks[layer][col])
	}
	r := m.r
	// Signed slot IDs are valid for all routes only after this bank's fill
	// event. The other bank and the shared expert may still be in flight.
	if h.kudaCached != 0 && m.canKudaTQ3(bank, input, out, rows, cols, stride, inputStride, count) {
		if err := routedCUDAError("wait for Kuda hot bank", h.driver.waitEvent(r.launchStream, h.done[col], 0)); err != nil {
			return err
		}
		if err := m.launchKudaTQ3(h.kudaCached, bank, input, out, h.routes, rows, cols, stride, inputStride, count, int(h.slots)); err != nil {
			return err
		}
		r.stats.KudaTQ3Cached = true
		return nil
	}
	r32, c32, b32, i32 := int32(rows), int32(cols), int32(stride), int32(inputStride)
	tq, centroids := m.tq3, m.centroids
	perBlock := 4
	if tq != 0 {
		perBlock = 8
	}
	for misses := int32(0); misses < 2; misses++ {
		if misses != 0 {
			if err := routedCUDAError("wait for hot bank", h.driver.waitEvent(r.launchStream, h.done[col], 0)); err != nil {
				return err
			}
		}
		if err := r.gpuLaunch(h.matvec, (rows+perBlock-1)/perBlock, count, 128, unsafe.Pointer(&bank), unsafe.Pointer(&input), unsafe.Pointer(&out),
			unsafe.Pointer(&h.routes), unsafe.Pointer(&centroids), unsafe.Pointer(&tq), unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&b32), unsafe.Pointer(&i32), unsafe.Pointer(&misses)); err != nil {
			return err
		}
	}
	return nil
}
