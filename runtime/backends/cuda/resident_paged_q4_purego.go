//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"context"
	"fmt"
	"math"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

type pagedQ4 struct {
	read      func(layer, expert int) (backend.Q4ExpertPage, error)
	budget    int64
	block     int
	ids       []uint32
	device    *deviceQ4Cache
	segmented bool
}

// NewPagedQ4Experts keeps the dense stack and a bounded cache of Q4 experts
// on the device. The reader must supply immutable pages for the model lifetime.
// This entry point uses least-recently-used eviction.
func NewPagedQ4Experts(ctx context.Context, device, hidden, width, topK, layers, experts int,
	read func(layer, expert int) (backend.Q4ExpertPage, error), cacheBytes int64, block int) (*ResidentExperts, error) {
	return NewPagedQ4ExpertsWithPolicy(ctx, device, hidden, width, topK, layers, experts, read, cacheBytes, block, "lru")
}

// NewPagedQ4ExpertsWithPolicy accepts "lru" (also the empty default) or
// "segmented". The segmented policy requires a Kuda device directory.
func NewPagedQ4ExpertsWithPolicy(ctx context.Context, device, hidden, width, topK, layers, experts int,
	read func(layer, expert int) (backend.Q4ExpertPage, error), cacheBytes int64, block int, policy string) (*ResidentExperts, error) {
	if policy != "" && policy != "lru" && policy != "segmented" {
		return nil, fmt.Errorf("unknown Q4 cache policy %q", policy)
	}
	if read == nil || cacheBytes <= 0 || block < 2 || block > backend.MaxResidentExpertPrefillBlock {
		return nil, fmt.Errorf("paged Q4 requires a page reader, a positive cache budget and a block size from 2 to %d", backend.MaxResidentExpertPrefillBlock)
	}
	if layers < 1 || experts < topK || experts > 65536 {
		return nil, fmt.Errorf("invalid paged Q4 expert geometry: layers=%d experts=%d topK=%d", layers, experts, topK)
	}
	if policy == "segmented" && (layers > 65535 || experts > 256) {
		return nil, fmt.Errorf("segmented Q4 eviction requires up to 65535 layers and 256 experts (got layers=%d experts=%d)", layers, experts)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	p := &pagedQ4{segmented: policy == "segmented", read: read, budget: cacheBytes, block: block}
	return newResidentExperts(ctx, device, hidden, width, topK, layers, experts, backend.ExpertQ4, turboquant.QuantizerSpec{}, nil, 0, 0, 0, nil, p)
}

// EnablePagedQ4ReadAhead permits concurrent reads of different missing
// experts in one group. Call this only with a concurrency-safe reader.
// The host stages up to four pages within 8 MiB, or a single larger page.
func (m *ResidentExperts) EnablePagedQ4ReadAhead() {
	if m.paged == nil {
		return
	}
	m.r.mu.Lock()
	defer m.r.mu.Unlock()
	if m.r.cache != nil {
		m.r.cache.readAhead = true
	}
}

func (m *ResidentExperts) initPagedQ4(available uintptr) error {
	r, p := m.r, m.paged
	page := int64(r.gateBytes + r.downBytes)
	slots := min(p.budget/page, int64(len(m.banks))*int64(m.numExperts))
	if slots < int64(r.topK) || slots*page > int64(available) {
		return fmt.Errorf("paged Q4 needs at least %d bytes for %d routes, requested %d bytes with %d free", page*int64(r.topK), r.topK, p.budget, available)
	}
	if err := r.allocateExpertPages(slots * page); err != nil {
		return err
	}

	// Dense operators share partial scratch. Routes stay in token order, so
	// there is no TQ3 rotation, grouping or scatter workspace.
	routes := p.block * r.topK
	p.ids = make([]uint32, routes)
	b := &residentPrefill{tokens: p.block, routesPerTile: 4, metadata: make([]uint32, routes), scratchWords: routes * max(r.hidden, 2*r.width)}
	if err := r.allocatePrefillBuffers(prefillBuffer{&b.input, b.tokens * r.hidden}, prefillBuffer{&b.out, b.tokens * r.hidden},
		prefillBuffer{&b.partial, b.scratchWords}, prefillBuffer{&b.weights, routes}); err != nil {
		return err
	}
	m.prefill = b
	return m.initDeviceQ4Cache()
}

func (m *ResidentExperts) pagedIDs(src uint64, count int) ([]uint32, error) {
	r := m.r
	if r.launchStream != 0 {
		return nil, fmt.Errorf("paged Q4 requires synchronous routing")
	}
	ids := m.paged.ids[:count]
	if err := routedCUDAError("read paged Q4 routes", r.d.download(unsafe.Pointer(&ids[0]), src, uintptr(count*4))); err != nil {
		return nil, err
	}
	return ids, nil
}

func (m *ResidentExperts) enqueuePagedQ4(layer int, input uint64, ids []uint32) error {
	r := m.r
	var pages [32]backend.Q4ExpertPage
	for i, id := range ids {
		if int(id) >= m.numExperts {
			return fmt.Errorf("invalid paged Q4 expert %d at layer %d", id, layer)
		}
		pages[i].Layer, pages[i].Expert = layer, int(id)
	}
	count := len(ids)
	if err := r.preparePages(pages[:count], m.paged.read); err != nil {
		return err
	}
	return m.enqueuePagedProjections(layer, input, count)
}

func (m *ResidentExperts) enqueuePagedProjections(layer int, input uint64, count int) error {
	r := m.r
	banks := [2]uint64{r.gateUp, r.down}
	if submitted, err := m.enqueueKudaQ4(banks, input, count, nil, layer, false); submitted {
		if err == nil {
			r.stats.KudaQ4Paged = true
		}
		return err
	}
	return m.routedProjections(input, count, func(col int, x, out uint64, rows, cols, stride, inputStride int) error {
		return r.matVec(banks[col], x, out, rows, cols, stride, inputStride, count)
	})
}

// Copy route IDs once per layer, leaving weights and activations on device.
// Process each token before recycling any slot it references, even when the
// cache holds only one top-k set.
func (m *ResidentExperts) enqueuePagedBlock(layer, tokens int, input uint64, routes []backend.ExpertRoute, shared bool) error {
	r, b := m.r, m.prefill
	ids := m.paged.ids[:tokens*r.topK]
	if routes == nil {
		if m.paged.device != nil {
			return m.enqueueDeviceQ4Block(layer, tokens, input, m.prefillStack.ids, shared)
		}
		if _, err := m.pagedIDs(m.prefillStack.ids, len(ids)); err != nil {
			return err
		}
	} else {
		for i, route := range routes {
			if route.Expert < 0 || route.Expert >= m.numExperts {
				return fmt.Errorf("invalid paged Q4 expert %d", route.Expert)
			}
			ids[i] = uint32(route.Expert)
			b.metadata[i] = math.Float32bits(route.Weight)
		}
		if err := routedCUDAError("upload paged Q4 weights", r.d.upload(b.weights, unsafe.Pointer(&b.metadata[0]), uintptr(len(ids)*4))); err != nil {
			return err
		}
		if d := m.paged.device; d != nil {
			if err := routedCUDAError("upload paged Q4 route IDs", r.d.upload(d.hostIDs, unsafe.Pointer(&ids[0]), uintptr(len(ids)*4))); err != nil {
				return err
			}
			return m.enqueueDeviceQ4Block(layer, tokens, input, d.hostIDs, shared)
		}
	}
	for t := range tokens {
		start := t * r.topK
		offset := uint64(t * r.hidden * 4)
		if err := m.copyDevice(r.coef, b.weights+uint64(start*4), r.topK*4, "copy paged Q4 coefficients"); err != nil {
			return err
		}
		if err := m.enqueuePagedQ4(layer, input+offset, ids[start:start+r.topK]); err != nil {
			return err
		}
		if err := r.reduceExperts(r.topK); err != nil {
			return err
		}
		if err := m.copyDevice(b.out+offset, r.out, r.hidden*4, "store paged Q4 output"); err != nil {
			return err
		}
	}
	if shared {
		return m.shared.forward(r, layer, tokens, input, b.out)
	}
	return nil
}
