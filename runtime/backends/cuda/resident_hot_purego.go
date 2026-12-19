//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"errors"
	"fmt"
	"os"
	"strconv"
	"unsafe"
)

// Each layer owns its tags and its spilled projections. The two projections
// share one replacement decision. Route order and reduction order never change.
type hotExpertLayer struct {
	tags, ages uint64
	banks      [2]uint64
	bytes      int32
}

type hotExperts struct {
	layers             []hotExpertLayer
	slots              int32
	plan, fill, matvec uintptr
	routes, stats      uint64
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

func (m *ResidentExperts) initHotExperts(available uint64) error {
	if len(m.uvaBanks) == 0 {
		return nil
	}
	r := m.r
	slots, err := hotExpertSlots(os.Getenv("EOS_CUDA_HOT_EXPERT_SLOTS"), r.topK, m.numExperts)
	if err != nil || slots == 0 {
		return err
	}
	h := &hotExperts{layers: make([]hotExpertLayer, len(m.banks)), slots: int32(slots)}
	strides := [2]int{m.gateBytes, m.downBytes}
	payload, active := 0, 0
	for l, b := range m.uvaBanks {
		if !b[0] && !b[1] {
			continue
		}
		active++
		for col, spill := range b {
			if spill {
				if strides[col]%16 != 0 {
					return fmt.Errorf("CUDA hot expert stride must be a multiple of 16")
				}
				h.layers[l].bytes += int32(strides[col])
				payload += slots * strides[col]
			}
		}
	}
	meta := 32 + 4*r.topK + 8*slots*active
	if uint64(payload+meta) > available {
		return fmt.Errorf("CUDA hot experts require %d extra bytes, %d available after resident banks", payload+meta, available)
	}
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
	if err := r.gpuLaunch(h.plan, 1, 1, 1, unsafe.Pointer(&ids), unsafe.Pointer(&p.tags), unsafe.Pointer(&p.ages), unsafe.Pointer(&h.routes), unsafe.Pointer(&h.stats), unsafe.Pointer(&n), unsafe.Pointer(&h.slots), unsafe.Pointer(&p.bytes)); err != nil {
		return err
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
		if err := r.gpuLaunch(h.fill, (int(size)+4095)/4096, count, 256, unsafe.Pointer(&src), unsafe.Pointer(&cache), unsafe.Pointer(&ids), unsafe.Pointer(&h.routes), unsafe.Pointer(&size)); err != nil {
			return err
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
		return m.multiply(m.banks[layer][col], input, out, rows, cols, stride, inputStride, count)
	}
	r := m.r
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
