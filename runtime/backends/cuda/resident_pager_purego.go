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
	plan, scatter     uintptr
	addr              uint64
	control           *[32]uint32
	stage             []byte
	read              func(layer, expert int, gate, down []byte) error
	active            bool
	stop              atomic.Bool
	done              chan error
	misses, exchanges int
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
	p := &q4DecodePager{read: read, done: make(chan error, 1)}
	if err := r.withContext(func() error {
		for _, k := range []prefillKernel{{"kd_q4_decode_plan", &p.plan}, {"kd_q4_page_copy", &p.scatter}} {
			if err := routedCUDAError(k.name, r.d.function(k.ptr, r.kudaSumModule, k.name)); err != nil {
				return err
			}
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

// start and finish run under r.mu on the context thread. The worker only
// touches host memory and immutable model metadata. It never calls CUDA.
func (p *q4DecodePager) start(m *ResidentExperts) {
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
		layer, n := int(word&65535)-1, int(word>>16)
		if layer < int(last&65535) || layer >= len(m.banks) || n < 1 || n > 8 {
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
	for start := 0; start < n; start += maxQ4Reads {
		end := min(n, start+maxQ4Reads)
		var wg sync.WaitGroup
		for i := start + 1; i < end; i++ {
			wg.Go(func() { load(i) })
		}
		load(start)
		wg.Wait()
		for i := start; i < end; i++ {
			if errs[i] != nil {
				return fmt.Errorf("read Q4 layer %d expert %d: %w", layer, ids[i], errs[i])
			}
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
	stage := p.addr + 128
	gate, down := uint32(r.gateBytes), uint32(r.downBytes)
	if err := r.gpuLaunch(p.scatter, 32, 8, 256, unsafe.Pointer(&d.requests), unsafe.Pointer(&stage), unsafe.Pointer(&r.gateUp), unsafe.Pointer(&r.down),
		unsafe.Pointer(&capacity), unsafe.Pointer(&gate), unsafe.Pointer(&down)); err != nil {
		return err
	}
	return m.enqueuePagedProjections(layer, input, 8)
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
	r.stats.CacheHits += uint64(8*plans - p.misses)
	r.stats.CacheMisses += uint64(p.misses)
	r.stats.ExpertBytesUploaded += uint64(p.misses) * uint64(r.gateBytes+r.downBytes)
	r.stats.KudaQ4Plans += uint64(plans)
	r.stats.KudaQ4PlanRoutes += uint64(plans * 8)
	r.stats.KudaQ4DecodePlans += uint64(plans)
	r.stats.KudaQ4DecodeFills += uint64(p.exchanges)
	return nil
}
