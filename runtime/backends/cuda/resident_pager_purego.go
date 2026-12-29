//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"
)

// One mapped mailbox and eight packed pages, reused in stream order. The GPU
// publishes only misses. Its next publication follows the previous page copy.
type q4DecodePager struct {
	plan, scatter, request uintptr
	window                 uint64
	groupTokens            int
	addr                   uint64
	control                *[32]uint32
	stage                  []byte
	read                   func(layer, expert int, gate, down []byte) error
	active                 bool
	stop                   atomic.Bool
	done                   chan error
	misses, exchanges      int
}

// EnablePagedQ4Decode provides a concurrent disk reader for the Kuda decoder.
// The reader fills the supplied buffers and must not retain them. A false
// result keeps synchronous paging for unsupported devices or shapes.
func (m *ResidentExperts) EnablePagedQ4Decode(read func(layer, expert int, gate, down []byte) error) (bool, error) {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	page := r.gateBytes + r.downBytes
	if m.paged == nil || m.paged.device == nil || r.topK != 8 || r.d.streamSync == nil ||
		page > 2<<20 || (r.gateBytes|r.downBytes)&15 != 0 || r.lib == 0 {
		return false, nil
	}
	d := m.paged.device
	if read == nil || d.decode != nil {
		return false, fmt.Errorf("paged Q4 decode requires a reader and a new pager")
	}
	plan := "kd_q4_decode_plan"
	if m.paged.segmented {
		plan = "kd_q4_segmented_decode_plan"
	}
	p := &q4DecodePager{read: read, done: make(chan error, 1)}
	if err := r.withContext(func() error {
		for _, k := range []prefillKernel{{plan, &p.plan}, {"kd_q4_page_copy", &p.scatter}, {"kd_q4_group_request", &p.request}} {
			if err := routedCUDAError(k.name, r.d.function(k.ptr, r.kudaSumModule, k.name)); err != nil {
				return err
			}
		}
		// Preserve the original fill list until all windows have been copied.
		if err := r.allocate(&p.window, 9*4, false); err != nil {
			return err
		}
		var host unsafe.Pointer
		if err := r.allocatePinnedUVA(&host, &p.addr, 128+8*page); err != nil {
			return err
		}
		p.control = (*[32]uint32)(host)
		p.stage = unsafe.Slice((*byte)(unsafe.Add(host, 128)), 8*page)
		return nil
	}); err != nil {
		return false, err
	}
	d.decode = p
	return true, nil
}

// One grouped plan protects all its slots until both expert projections
// finish. Larger or softcapped groups keep the synchronous, chunked path.
func (m *ResidentExperts) mappedGroupPager(tokens int) *q4DecodePager {
	if m.paged == nil || m.paged.device == nil || tokens < 1 || tokens > m.paged.device.maxTokens ||
		m.r.gateSoftcap != 0 || m.r.upSoftcap != 0 {
		return nil
	}
	return m.paged.device.decode
}

// start and finish run under r.mu on the context thread. The worker only
// touches host memory and immutable model metadata. It never calls CUDA.
func (p *q4DecodePager) start(m *ResidentExperts) {
	p.startGroup(m, 0)
}

// A zero group size selects the single-token decode protocol.
func (p *q4DecodePager) startGroup(m *ResidentExperts, tokens int) {
	p.groupTokens = tokens
	clear(p.control[:])
	p.active = true
	p.misses, p.exchanges = 0, 0
	p.stop.Store(false)
	go func() { p.done <- p.service(m) }()
}

func (p *q4DecodePager) service(m *ResidentExperts) error {
	var last uint32
	for !p.stop.Load() {
		word := atomic.LoadUint32(&p.control[0])
		if word == last {
			runtime.Gosched()
			continue
		}
		layer, n, window := int(word&65535)-1, int(word>>16&15), int(word>>20)
		// Consecutive windows in a layer must follow a full eight-page
		// publication. A hit-only layer may have no publication at all.
		next := 0
		if layer == int(last&65535)-1 && last>>16&15 == 8 {
			next = int(last>>20) + 1
		}
		if layer < 0 || layer >= len(m.banks) || n < 1 || n > 8 || window >= max(1, p.groupTokens) ||
			(window == 0 && layer < int(last&65535)) || window != next {
			atomic.StoreUint32(&p.control[16], ^uint32(0))
			return fmt.Errorf("invalid Q4 decode publication %#x", word)
		}
		if err := p.fill(m, layer, n); err != nil {
			atomic.StoreUint32(&p.control[16], ^uint32(0))
			return err
		}
		p.misses += n
		p.exchanges++
		last = word
		atomic.StoreUint32(&p.control[16], word)
	}
	return nil
}

func (p *q4DecodePager) fill(m *ResidentExperts, layer, n int) error {
	r := m.r
	size := r.gateBytes + r.downBytes
	var ids [8]int
	for i := range n {
		req := p.control[2+i]
		ids[i] = int(req & 65535)
		if ids[i] >= m.numExperts || int(req>>16) >= m.paged.device.capacity {
			return fmt.Errorf("invalid Q4 decode request %#x", req)
		}
	}
	var errs [8]error
	load := func(i int) {
		page := p.stage[i*size : (i+1)*size : (i+1)*size]
		errs[i] = p.read(layer, ids[i], page[:r.gateBytes:r.gateBytes], page[r.gateBytes:])
	}
	// All eight mapped pages already have disjoint storage. Start the
	// entire window together and join every reader before acknowledging.
	var wg sync.WaitGroup
	for i := 1; i < n; i++ {
		wg.Go(func() { load(i) })
	}
	load(0)
	wg.Wait()
	for i, err := range errs[:n] {
		if err != nil {
			return fmt.Errorf("read Q4 layer %d expert %d: %w", layer, ids[i], err)
		}
	}
	return nil
}

func (p *q4DecodePager) enqueue(m *ResidentExperts, layer int, input uint64) error {
	r, d := m.r, m.paged.device
	capacity, index, experts := uint32(d.capacity), uint32(layer), uint32(m.numExperts)
	k, reset := uint32(8), uint32(0)
	if layer == 0 && d.populated == 0 {
		reset = 1
	}
	if err := r.gpuLaunch(p.plan, 1, 1, 256, unsafe.Pointer(&d.state), unsafe.Pointer(&m.ids), unsafe.Pointer(&r.cache.ids), unsafe.Pointer(&d.requests),
		unsafe.Pointer(&capacity), unsafe.Pointer(&index), unsafe.Pointer(&experts), unsafe.Pointer(&k), unsafe.Pointer(&k), unsafe.Pointer(&reset), unsafe.Pointer(&p.addr)); err != nil {
		return err
	}
	if err := p.copyPages(m, d.requests); err != nil {
		return err
	}
	return m.enqueuePagedProjections(layer, input, 8)
}

func (p *q4DecodePager) enqueueGroup(m *ResidentExperts, layer, tokens int, ids, slots uint64) error {
	r, d := m.r, m.paged.device
	if tokens != p.groupTokens || layer < 0 || layer >= len(m.banks) {
		return fmt.Errorf("invalid Q4 group of %d tokens at layer %d", tokens, layer)
	}
	if err := m.launchQ4Plan(layer, ids, slots, tokens*8, 8, layer == 0 && d.populated == 0); err != nil {
		return err
	}
	index, count := uint32(layer), uint32(tokens*8)
	for window := uint32(0); window < uint32(tokens); window++ {
		if err := r.gpuLaunch(p.request, 1, 1, 1, unsafe.Pointer(&d.requests), unsafe.Pointer(&p.window),
			unsafe.Pointer(&p.addr), unsafe.Pointer(&index), unsafe.Pointer(&count), unsafe.Pointer(&window)); err != nil {
			return err
		}
		if err := p.copyPages(m, p.window); err != nil {
			return err
		}
	}
	return nil
}

func (p *q4DecodePager) copyPages(m *ResidentExperts, requests uint64) error {
	r := m.r
	capacity := uint32(m.paged.device.capacity)
	stage := p.addr + 128
	gate, down := uint32(r.gateBytes), uint32(r.downBytes)
	return r.gpuLaunch(p.scatter, 32, 8, 256, unsafe.Pointer(&requests), unsafe.Pointer(&stage), unsafe.Pointer(&r.gateUp), unsafe.Pointer(&r.down),
		unsafe.Pointer(&capacity), unsafe.Pointer(&gate), unsafe.Pointer(&down))
}

func (p *q4DecodePager) finish(m *ResidentExperts, err error) error {
	r, d := m.r, m.paged.device
	// The normal output download already drained the stream. If submission
	// stopped early, service any outstanding request before reusing the stage.
	if err != nil {
		err = errors.Join(err, routedCUDAError("drain Q4 decode", r.d.streamSync(0)))
	}
	p.stop.Store(true)
	err = errors.Join(err, <-p.done)
	p.active = false
	if code := atomic.LoadUint32(&p.control[1]); code != 0 {
		switch code {
		case 1:
			err = errors.Join(err, errors.New("invalid Q4 decode request"))
		case 2:
			err = errors.Join(err, errors.New("Q4 page worker did not reply within 500 ms"))
		case 3:
			err = errors.Join(err, errors.New("Q4 page worker rejected the request"))
		default:
			err = errors.Join(err, fmt.Errorf("unknown Q4 page worker status %d", code))
		}
	}
	if err != nil {
		d.populated = 0
		return err
	}
	plans := len(m.banks)
	used := d.populated + p.misses
	d.populated = min(used, d.capacity)
	r.stats.CacheEvictions += uint64(used - d.populated)
	routes := 8 * plans * max(1, p.groupTokens)
	r.stats.CacheHits += uint64(routes - p.misses)
	r.stats.CacheMisses += uint64(p.misses)
	r.stats.ExpertBytesUploaded += uint64(p.misses) * uint64(r.gateBytes+r.downBytes)
	r.stats.KudaQ4Plans += uint64(plans)
	r.stats.KudaQ4PlanRoutes += uint64(routes)
	if p.groupTokens == 0 {
		r.stats.KudaQ4DecodePlans += uint64(plans)
		r.stats.KudaQ4DecodeFills += uint64(p.exchanges)
	} else {
		r.stats.KudaQ4GroupPlans += uint64(plans)
		r.stats.KudaQ4GroupFills += uint64(p.exchanges)
	}
	return nil
}
