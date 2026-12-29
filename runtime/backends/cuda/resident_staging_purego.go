//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"slices"
	"sync"
	"unsafe"
)

// One window is being served and up to one more can be queued.
// The service loop owns the metadata. Each reader owns one error slot
// and one disjoint page until it signals completion.
type q4PendingWindow struct {
	layer, window, count int
	requests             [8]uint32
	invalid              error
	errs                 [8]error
	wg                   sync.WaitGroup
}

type q4StageRead struct {
	w     *q4PendingWindow
	index int
}

type q4StageQueue struct {
	pager   *q4DecodePager
	jobs    chan q4StageRead
	workers sync.WaitGroup
	windows [2]q4PendingWindow
}

// Feed one FIFO with the entire demand window before its preview.
// Eight readers can cover the current window. Each freed reader can
// start another page without waiting for the slowest demand read.
func (q *q4StageQueue) start(m *ResidentExperts) {
	q.jobs = make(chan q4StageRead, 16)
	p := q.pager
	for range 8 {
		q.workers.Go(func() {
			for job := range q.jobs {
				w, i := job.w, job.index
				id := int(w.requests[i] & 65535)
				if err := p.readPage(m, w.layer, w.window, i, id); err != nil {
					w.errs[i] = fmt.Errorf("read Q4 layer %d expert %d: %w", w.layer, id, err)
				}
				w.wg.Done()
			}
		})
	}
}

func (q *q4StageQueue) submit(m *ResidentExperts, layer, window int, requests []uint32) *q4PendingWindow {
	// The previous user of this descriptor finished before the
	// preceding acknowledgement. The GPU copies from a separate bank.
	w := &q.windows[window&1]
	w.layer, w.window, w.count = layer, window, len(requests)
	copy(w.requests[:], requests)
	requests = w.requests[:w.count]
	clear(w.errs[:])
	w.invalid = checkQ4Requests(m, requests)
	if w.invalid != nil {
		return w
	}
	// Submit every demand read that does not match an isolated speculative
	// read first, so disjoint demand never waits on predictions (and stalled
	// cross-bank predictions never hold back demand).
	pred := q.pager.predictor
	var matched [4]bool
	w.wg.Add(len(requests))
	for i, req := range requests {
		if pred.matches(layer, window, i, int(req&65535)) {
			matched[i] = true
			continue
		}
		q.jobs <- q4StageRead{w, i}
	}
	for i, hit := range matched {
		if !hit || i >= len(requests) {
			continue
		}
		if q.pager.takePrefetch(m, layer, window, i, int(requests[i]&65535)) {
			w.wg.Done()
			continue
		}
		q.jobs <- q4StageRead{w, i}
	}
	return w
}

// On any return, including a rejected preview or a worker failure, drain
// queued demand reads before the next group can reuse pinned pages.
// Speculative reads write only into isolated heap buffers.
func (q *q4StageQueue) close() {
	if q.jobs != nil {
		close(q.jobs)
		q.workers.Wait()
	}
	q.pager.pending = nil
}

func (p *q4DecodePager) staging() bool {
	return p.split != 0 && p.prefill && p.groupTokens >= 8
}

// Each layer has a separate preview so even a device timeout cannot
// overwrite a preview the worker is still reading. The first pipeline
// publication follows this kernel in stream order.
func (p *q4DecodePager) splitRoutes(m *ResidentExperts, layer int, cutoff uint32) error {
	r, d := m.r, m.paged.device
	count, capacity := uint32(p.groupTokens*8), uint32(d.capacity)
	preview := p.previewAddr + uint64(layer)*uint64(count)*4
	return r.gpuLaunch(p.split, 1, 1, 256,
		unsafe.Pointer(&d.slots), unsafe.Pointer(&d.requests), unsafe.Pointer(&p.masks),
		unsafe.Pointer(&preview), unsafe.Pointer(&count), unsafe.Pointer(&capacity), unsafe.Pointer(&cutoff))
}

func (q *q4StageQueue) fill(m *ResidentExperts, layer, window, n int) error {
	p := q.pager
	remaining := int(p.control[10])
	start := window * 8
	routes := p.groupTokens * 8
	if remaining < n || remaining > routes-start || min(remaining, 8) != n {
		return fmt.Errorf("invalid Q4 preview length %d at layer %d window %d", remaining, layer, window)
	}
	current := p.pending
	requests := p.control[2 : 2+n]
	if window == 0 {
		if current != nil {
			return fmt.Errorf("unfinished Q4 window at layer %d", layer)
		}
		// Start readers only if there is another window.
		if remaining <= 8 {
			return p.fill(m, layer, window, n)
		}
		if q.jobs == nil {
			q.start(m)
		}
		current = q.submit(m, layer, window, requests)
	} else if current == nil || current.layer != layer || current.window != window || current.count != n ||
		!slices.Equal(current.requests[:n], requests) {
		return fmt.Errorf("Q4 demand changed at layer %d window %d", layer, window)
	}
	if current.invalid != nil {
		return current.invalid
	}
	p.pending = nil
	if remaining > 8 {
		count := min(remaining-8, 8)
		base := layer*routes + start + 8
		p.pending = q.submit(m, layer, window+1, p.preview[base:base+count])
	}
	current.wg.Wait()
	for _, err := range current.errs[:n] {
		if err != nil {
			return err
		}
	}
	if window > 0 {
		p.earlyReads += n
	}
	return nil
}
