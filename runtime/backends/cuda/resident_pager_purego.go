//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"errors"
	"fmt"
	"os"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"
)

// A mapped mailbox serves one ordered stream of demand misses. The
// pipeline can post one bank while the GPU copies the other.
type q4DecodePager struct {
	plan, scatter, request uintptr
	pipeline               uintptr
	split                  uintptr
	masks, previewAddr     uint64
	preview                []uint32
	pending                *q4PendingWindow
	earlyReads             int
	predictor              *q4Predictor
	forks                  int
	window                 uint64
	groupTokens            int
	prefill                bool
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
		pages := 8
		if d.maxTokens > 1 && os.Getenv("EOS_KUDA_Q4_PIPELINE") == "1" {
			if err := routedCUDAError("kd_q4_pipeline", r.d.function(&p.pipeline, r.kudaSumModule, "kd_q4_pipeline")); err != nil {
				return err
			}
			pages = 16
			if os.Getenv("EOS_KUDA_Q4_PREDICT") == "1" {
				p.predictor = &q4Predictor{}
				pages = 24
			}
		}
		previewWords := 0
		if p.pipeline != 0 && d.maxTokens >= 8 && os.Getenv("EOS_KUDA_Q4_STAGE") == "1" {
			if err := routedCUDAError("kd_q4_stage_routes", r.d.function(&p.split, r.kudaSumModule, "kd_q4_stage_routes")); err != nil {
				return err
			}
			if err := r.allocate(&p.masks, 2*d.maxTokens*8*4, false); err != nil {
				return err
			}
			pages += 8
			previewWords = d.maxTokens * 8 * len(m.banks)
		}
		var host unsafe.Pointer
		if err := r.allocatePinnedUVA(&host, &p.addr, 128+pages*page+previewWords*4); err != nil {
			return err
		}
		p.control = (*[32]uint32)(host)
		p.stage = unsafe.Slice((*byte)(unsafe.Add(host, 128)), pages*page)
		if previewWords != 0 {
			offset := 128 + pages*page
			p.previewAddr = p.addr + uint64(offset)
			p.preview = unsafe.Slice((*uint32)(unsafe.Add(host, offset)), previewWords)
		}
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
	p.startWorker(m, tokens, false)
}

func (p *q4DecodePager) startWorker(m *ResidentExperts, tokens int, prefill bool) {
	if q := p.predictor; q != nil {
		width := 0
		if prefill {
			width = tokens
		}
		q.begin(m, width)
	}
	p.groupTokens, p.prefill = tokens, prefill
	clear(p.control[:])
	p.active = true
	p.misses, p.exchanges, p.forks, p.earlyReads = 0, 0, 0, 0
	p.stop.Store(false)
	go func() { p.done <- p.service(m) }()
}

func (p *q4DecodePager) service(m *ResidentExperts) error {
	fill := p.fill
	if p.staging() {
		queue := &q4StageQueue{pager: p}
		defer queue.close()
		fill = queue.fill
	}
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
		if err := fill(m, layer, window, n); err != nil {
			atomic.StoreUint32(&p.control[16], ^uint32(0))
			return err
		}
		// The host must snapshot all metadata before releasing the
		// mailbox. The GPU can overwrite it immediately after the ack.
		q := p.predictor
		predict := false
		if q != nil {
			q.observe(layer, window, p.control[2:2+n])
			predict = q.current.tokens > 1 && p.control[10] == uint32(n)
		}
		p.misses += n
		p.exchanges++
		last = word
		atomic.StoreUint32(&p.control[16], word)
		if predict && !p.stop.Load() {
			p.prefetch(m, layer+1)
		}
	}
	return nil
}

func checkQ4Requests(m *ResidentExperts, requests []uint32) error {
	for _, req := range requests {
		if int(req&65535) >= m.numExperts || int(req>>16) >= m.paged.device.capacity {
			return fmt.Errorf("invalid Q4 decode request %#x", req)
		}
	}
	return nil
}

// A guess can never change the plan. Reuse only a completed read for
// exactly this layer, ID and position in the first window.
func (p *q4DecodePager) predicted(layer, window, i, id int) bool {
	if q := p.predictor; q != nil && window == 0 && i < len(q.staged) && q.staged[i] == q4Key(layer, id) {
		q.used++
		return true
	}
	return false
}

func (p *q4DecodePager) fill(m *ResidentExperts, layer, window, n int) error {
	requests := p.control[2 : 2+n]
	if err := checkQ4Requests(m, requests); err != nil {
		return err
	}
	var errs [8]error
	var wg sync.WaitGroup
	// Use the worker itself for the last read, including single misses.
	for i := n - 1; i >= 0; i-- {
		id := int(requests[i] & 65535)
		if p.takePrefetch(m, layer, window, i, id) {
			continue
		}
		if i == 0 {
			errs[i] = p.readPage(m, layer, window, i, id)
		} else {
			wg.Go(func() { errs[i] = p.readPage(m, layer, window, i, id) })
		}
	}
	wg.Wait()
	for i, err := range errs[:n] {
		if err != nil {
			return fmt.Errorf("read Q4 layer %d expert %d: %w", layer, requests[i]&65535, err)
		}
	}
	return nil
}

func (p *q4DecodePager) readPage(m *ResidentExperts, layer, window, i, id int) error {
	r := m.r
	size := r.gateBytes + r.downBytes
	offset := (p.bank(layer, window)*8 + i) * size
	page := p.stage[offset : offset+size : offset+size]
	return p.read(layer, id, page[:r.gateBytes:r.gateBytes], page[r.gateBytes:])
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
	if err := p.copyPages(m, d.requests, 0); err != nil {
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
		if err := p.copyPages(m, p.window, 0); err != nil {
			return err
		}
	}
	return nil
}

func (p *q4DecodePager) copyPages(m *ResidentExperts, requests uint64, bank int) error {
	r := m.r
	capacity := uint32(m.paged.device.capacity)
	stage := p.addr + 128 + uint64(bank*8*(r.gateBytes+r.downBytes))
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
		// Submission may have failed before the join event was recorded.
		if g := r.decodeGraphs; g != nil && g.pagedAux && g.auxStream != 0 && p.forks > 0 {
			err = errors.Join(err, routedCUDAError("drain Q4 prefix", r.d.streamSync(g.auxStream)))
		}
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
	if q := p.predictor; q != nil {
		q.commit()
		r.stats.KudaQ4PrefetchReads += uint64(q.reads)
		r.stats.KudaQ4PrefetchUsed += uint64(q.used)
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
		if p.pipeline != 0 && p.groupTokens > 1 {
			r.stats.KudaQ4PipelinePlans += uint64(plans)
			r.stats.KudaQ4PrefixForks += uint64(p.forks)
			if p.staging() {
				r.stats.KudaQ4StagePlans += uint64(plans)
				r.stats.KudaQ4EarlyReads += uint64(p.earlyReads)
			}
		}
		r.stats.KudaQ4GroupFills += uint64(p.exchanges)
	}
	return nil
}
