//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"slices"
	"sync"
	"unsafe"
)

// A single outstanding read is enough to keep two windows in flight
// while the GPU owns the previous bank. Snapshot the packed requests
// before handing work to the reader. Only the service loop owns control.
type q4PendingWindow struct {
	layer, window, count int
	requests             [8]uint32
	wg                   sync.WaitGroup
	err                  error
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

func (p *q4DecodePager) fillStaged(m *ResidentExperts, layer, window, n int) error {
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
	} else if current == nil || current.layer != layer || current.window != window || current.count != n ||
		!slices.Equal(current.requests[:n], requests) {
		return fmt.Errorf("Q4 demand changed at layer %d window %d", layer, window)
	}
	p.pending = nil
	if remaining > 8 {
		next := &q4PendingWindow{layer: layer, window: window + 1, count: min(remaining-8, 8)}
		base := layer*routes + start + 8
		copy(next.requests[:], p.preview[base:base+next.count])
		next.wg.Go(func() {
			next.err = p.fillRequests(m, layer, next.window, next.requests[:next.count])
		})
		p.pending = next
	}
	if current == nil {
		return p.fill(m, layer, window, n)
	}
	current.wg.Wait()
	if current.err == nil {
		p.earlyReads += n
	}
	return current.err
}

// On an early exit, a read can outlive its GPU request. Finish it before
// the next group can reuse the stage or the model can close its files.
func (p *q4DecodePager) drainPending() {
	if p.pending != nil {
		p.pending.wg.Wait()
		p.pending = nil
	}
}
