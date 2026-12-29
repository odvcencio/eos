//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

// The device owns all tags and LRU links. Never mix this directory with the
// host cache for the same slab, even when an operator needs a scalar fallback.
type deviceQ4Cache struct {
	decode                                     *q4DecodePager
	plan, project, sum                         uintptr
	state, slots, requests, hostIDs, activated uint64
	capacity, populated, maxTokens             int
	fills                                      []uint32
}

func (m *ResidentExperts) initDeviceQ4Cache() error {
	r, p := m.r, m.paged
	capacity := r.stats.CacheSlots
	if r.kudaSumModule == 0 || capacity > 8192 || len(m.banks) > 65535 || m.numExperts > 256 {
		if p.segmented {
			return fmt.Errorf("segmented Q4 eviction requires a Kuda device directory (up to 8192 slots, 65535 layers and 256 experts)")
		}
		return nil
	}
	plan, words := "kd_q4_page_plan", 2*capacity+1
	if p.segmented {
		if capacity <= 512 {
			return fmt.Errorf("segmented Q4 eviction requires more than 512 slots for a protected list")
		}
		plan = "kd_q4_segmented_page_plan"
		words++ // Protected head and count follow the ordinary link and tag arrays.
	}
	d := &deviceQ4Cache{capacity: capacity, maxTokens: min(p.block, min(512, capacity)/r.topK)}
	for _, k := range []prefillKernel{
		{plan, &d.plan},
		{"kd_expert_q4_batch", &d.project},
		{"kd_expert_sum4_batch", &d.sum},
		{"kd_router_bf16_2048", &r.cache.router2048},
		{"kd_router_bf16_2048_warp", &r.cache.routerWarp2048},
	} {
		if err := routedCUDAError(k.name, r.d.function(k.ptr, r.kudaSumModule, k.name)); err != nil {
			return err
		}
	}
	maxRoutes := d.maxTokens * r.topK
	d.fills = make([]uint32, maxRoutes)
	if err := r.allocatePrefillBuffers(
		prefillBuffer{&d.state, words},
		prefillBuffer{&d.slots, maxRoutes},
		prefillBuffer{&d.requests, maxRoutes + 1},
		prefillBuffer{&d.hostIDs, p.block * r.topK},
		prefillBuffer{&d.activated, maxRoutes * r.width},
	); err != nil {
		return err
	}
	r.stats.KudaQ4Segmented = p.segmented
	p.device = d
	return nil
}

func (m *ResidentExperts) launchQ4Plan(layer int, ids, slots uint64, count, topK int, clear bool) error {
	r, d := m.r, m.paged.device
	capacity, block, experts := uint32(d.capacity), uint32(layer), uint32(m.numExperts)
	n, k, reset := uint32(count), uint32(topK), uint32(0)
	if clear {
		reset = 1
	}
	return r.gpuLaunch(d.plan, 1, 1, 256,
		unsafe.Pointer(&d.state), unsafe.Pointer(&ids), unsafe.Pointer(&slots), unsafe.Pointer(&d.requests),
		unsafe.Pointer(&capacity), unsafe.Pointer(&block), unsafe.Pointer(&experts),
		unsafe.Pointer(&n), unsafe.Pointer(&k), unsafe.Pointer(&reset))
}

// Resolve a complete token group on device. A block spans at most one
// cacheful of routes, so later fills cannot evict an earlier output slot.
func (m *ResidentExperts) planDeviceQ4(layer int, ids, slots uint64, count, topK int) error {
	r, p := m.r, m.paged
	d := p.device
	if r.launchStream != 0 || count < 1 || count > len(d.fills) || topK < 1 || count%topK != 0 || layer < 0 || layer >= len(m.banks) {
		return fmt.Errorf("invalid device Q4 plan")
	}
	old := d.populated
	// Planning precedes I/O. Any failure leaves the directory invalid,
	// including a down upload that failed after the gate upload succeeded.
	d.populated = 0
	if err := m.launchQ4Plan(layer, ids, slots, count, topK, old == 0); err != nil {
		return err
	}
	var missing uint32
	if err := routedCUDAError("read Q4 fill count", r.d.download(unsafe.Pointer(&missing), d.requests, 4)); err != nil {
		return err
	}
	if missing > uint32(count) {
		return fmt.Errorf("invalid Q4 routing at layer %d", layer)
	}
	if missing != 0 {
		if err := routedCUDAError("read Q4 fill requests", r.d.download(unsafe.Pointer(&d.fills[0]), d.requests+4, uintptr(missing*4))); err != nil {
			return err
		}
		if err := m.fillDeviceQ4(layer, d.fills[:missing]); err != nil {
			return err
		}
	}
	d.populated = min(old+int(missing), d.capacity)
	r.stats.CacheEvictions += uint64(old + int(missing) - d.populated)
	r.stats.CacheHits += uint64(uint32(count) - missing)
	r.stats.CacheMisses += uint64(missing)
	r.stats.KudaQ4Plans++
	r.stats.KudaQ4PlanRoutes += uint64(count)
	return nil
}

func (m *ResidentExperts) fillDeviceQ4(layer int, requests []uint32) error {
	r, p := m.r, m.paged
	for len(requests) > 0 {
		n := min(len(requests), r.q4ReadLimit())
		var pages [maxQ4Reads]backend.Q4ExpertPage
		var pending [maxQ4Reads]*backend.Q4ExpertPage
		for i, req := range requests[:n] {
			id := int(req & 65535)
			if id >= m.numExperts || int(req>>16) >= p.device.capacity {
				return fmt.Errorf("invalid Q4 cache request %#x", req)
			}
			pages[i].Layer, pages[i].Expert = layer, id
			pending[i] = &pages[i]
		}
		if err := r.readQ4Window(pending[:n], p.read); err != nil {
			return err
		}
		for i, req := range requests[:n] {
			if err := r.uploadPage(int32(req>>16), pages[i]); err != nil {
				return err
			}
		}
		requests = requests[n:]
	}
	return nil
}

func (m *ResidentExperts) enqueueDeviceQ4Block(layer, tokens int, input, ids uint64, shared bool) error {
	r, b, d := m.r, m.prefill, m.paged.device
	// Gate softcaps need the uncombined gate/up values. Use the existing
	// single-token implementation without changing directory ownership.
	batch := d.maxTokens
	if r.gateSoftcap != 0 || r.upSoftcap != 0 || input%16 != 0 {
		batch = 1
	}
	for start := 0; start < tokens; start += batch {
		n := min(batch, tokens-start)
		first := uint64(start * r.topK * 4)
		offset := uint64(start * r.hidden * 4)
		x, y, w := input+offset, b.out+offset, b.weights+first
		slots := d.slots
		if n == 1 {
			slots = r.cache.ids
		}
		if pager := d.decode; pager != nil && pager.active {
			if pager.pipeline != 0 && n > 1 {
				if err := pager.enqueuePipeline(m, layer, n, ids+first, x, w, y); err != nil {
					return err
				}
				continue
			}
			if err := pager.enqueueGroup(m, layer, n, ids+first, slots); err != nil {
				return err
			}
		} else if err := m.planDeviceQ4(layer, ids+first, slots, n*r.topK, r.topK); err != nil {
			return err
		}
		if n == 1 {
			if err := m.enqueuePagedProjections(layer, x, r.topK); err != nil {
				return err
			}
			if err := r.sumExpertRows(r.partial, w, y, 0, r.topK); err != nil {
				return err
			}
		} else if err := m.batchDeviceQ4(x, w, y, slots, n); err != nil {
			return err
		}
	}
	if shared {
		return m.shared.forward(r, layer, tokens, input, b.out)
	}
	return nil
}

func (m *ResidentExperts) batchDeviceQ4(input, weights, out, slots uint64, tokens int) error {
	if err := m.projectDeviceQ4(input, slots, tokens); err != nil {
		return err
	}
	r, b, d := m.r, m.prefill, m.paged.device
	var bias uint64
	hidden, k := uint32(r.hidden), uint32(r.topK)
	if err := r.gpuLaunch(d.sum, (r.hidden+127)/128, tokens, 32, unsafe.Pointer(&b.partial), unsafe.Pointer(&weights),
		unsafe.Pointer(&out), unsafe.Pointer(&bias), unsafe.Pointer(&hidden), unsafe.Pointer(&k)); err != nil {
		return err
	}
	r.stats.KudaQ4Paged, r.stats.KudaExpertGate, r.stats.KudaExpertDown, r.stats.KudaExpertSum = true, true, true, true
	r.stats.KudaQ4BatchTokens += uint64(tokens)
	return nil
}

func (m *ResidentExperts) projectDeviceQ4(input, slots uint64, tokens int) error {
	r, b, d := m.r, m.prefill, m.paged.device
	capacity := uint32(d.capacity)
	project := func(bank, x, y uint64, rows, cols, pitch, step int, mode uint32) error {
		nr, nc, stride, advance := uint32(rows), uint32(cols), uint32(pitch), uint32(step)
		return r.gpuLaunch(d.project, rows/8, tokens*r.topK, 128,
			unsafe.Pointer(&bank), unsafe.Pointer(&x), unsafe.Pointer(&y), unsafe.Pointer(&slots),
			unsafe.Pointer(&nr), unsafe.Pointer(&nc), unsafe.Pointer(&stride), unsafe.Pointer(&advance),
			unsafe.Pointer(&capacity), unsafe.Pointer(&mode))
	}
	// Gate/up shares one input per token. Down consumes one row per route.
	if err := project(r.gateUp, input, d.activated, 2*r.width, r.hidden, r.gateBytes, r.topK, 2); err != nil {
		return err
	}
	if err := project(r.down, d.activated, b.partial, r.hidden, r.width, r.downBytes, r.width, 0); err != nil {
		return err
	}
	return nil
}
