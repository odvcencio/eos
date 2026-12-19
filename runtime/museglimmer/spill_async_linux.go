//go:build linux && (amd64 || arm64)

package museglimmer

import "os"

const (
	cuStreamNonBlocking  = 1
	cuEventDisableTiming = 2
)

type spillPipeline struct {
	bases                     [2]uint64
	altDevLayers              []devLayer
	copyStream, computeStream uintptr
	copyDone                  [2]uintptr
	computeDone               [2]uintptr
	slotUsed                  [2]bool
	slotReady                 [2]bool
	prefetched                [2]int
	firstSpill                int
	nextSpill                 []int
	nextSlot                  int
	active                    bool
	enabled                   bool
}

func buildSpillSchedule(layers []hostLayer, devLayers []devLayer) (int, []int) {
	first := -1
	for i := range layers {
		if i < len(devLayers) && !devLayers[i].onGPU && layers[i].pinned != nil {
			first = i
			break
		}
	}
	next := make([]int, len(layers))
	n := -1
	for i := len(layers) - 1; i >= 0; i-- {
		next[i] = n
		if i < len(devLayers) && !devLayers[i].onGPU && layers[i].pinned != nil {
			n = i
		}
	}
	return first, next
}

func (p *spillPipeline) mirrorLayerAddresses(devLayers []devLayer, hostLayers []hostLayer, base0, base1 uint64) []devLayer {
	out := append([]devLayer(nil), devLayers...)
	for i := range out {
		if i >= len(hostLayers) || out[i].onGPU || hostLayers[i].pinned == nil {
			continue
		}
		a, b := out[i].matrices(), devLayers[i].matrices()
		for j := range a {
			a[j].codes = base1 + (b[j].codes - base0)
			a[j].scales = base1 + (b[j].scales - base0)
		}
	}
	return out
}

func (p *spillPipeline) init(d *nvfp4Driver, base0, base1 uint64, devLayers []devLayer, hostLayers []hostLayer, spillCap int) error {
	*p = spillPipeline{firstSpill: -1, prefetched: [2]int{-1, -1}}
	if os.Getenv("EOS_ASYNC_SPILL") == "0" || d == nil || !d.hasEvents || !d.hasGraphs || !d.hasPinned || base0 == 0 || base1 == 0 {
		return nil
	}
	first, next := buildSpillSchedule(hostLayers, devLayers)
	count := 0
	for i := first; i >= 0; i = next[i] {
		count++
	}
	if count < 2 {
		return nil
	}
	p.bases = [2]uint64{base0, base1}
	p.firstSpill, p.nextSpill = first, next
	p.altDevLayers = p.mirrorLayerAddresses(devLayers, hostLayers, base0, base1)
	fail := func(err error) error { p.destroy(d); return err }
	if err := cudaErr("create copy stream", d.streamCreate(&p.copyStream, cuStreamNonBlocking)); err != nil {
		return fail(err)
	}
	if err := cudaErr("create compute stream", d.streamCreate(&p.computeStream, cuStreamNonBlocking)); err != nil {
		return fail(err)
	}
	for i := 0; i < 2; i++ {
		if err := cudaErr("create copy event", d.eventCreate(&p.copyDone[i], cuEventDisableTiming)); err != nil {
			return fail(err)
		}
		if err := cudaErr("create compute event", d.eventCreate(&p.computeDone[i], cuEventDisableTiming)); err != nil {
			return fail(err)
		}
	}
	p.active, p.enabled = true, true
	_ = spillCap
	return nil
}
func (p *spillPipeline) isActive() bool { return p != nil && p.active && p.enabled }
func (p *spillPipeline) computeStreamHandle() uintptr {
	if p.isActive() {
		return p.computeStream
	}
	return 0
}
func (p *spillPipeline) beginPass(d *nvfp4Driver, layers []hostLayer) error {
	if !p.isActive() || p.firstSpill < 0 {
		return nil
	}
	p.slotUsed = [2]bool{}
	p.slotReady = [2]bool{}
	p.prefetched = [2]int{-1, -1}
	p.nextSlot = 0
	h := layers[p.firstSpill]
	if err := cudaErr("prefetch spill", d.htoDAsync(p.bases[0], h.pinned, uintptr(h.spillBytes), p.copyStream)); err != nil {
		return err
	}
	if err := cudaErr("record copy", d.eventRecord(p.copyDone[0], p.copyStream)); err != nil {
		return err
	}
	p.slotReady[0] = true
	p.prefetched[0] = p.firstSpill
	return nil
}
func (p *spillPipeline) acquire(d *nvfp4Driver, layers []hostLayer, devLayers []devLayer, li int) (*devLayer, int, error) {
	if !p.isActive() || layers[li].pinned == nil || devLayers[li].onGPU {
		return &devLayers[li], -1, nil
	}
	slot := -1
	for i := 0; i < 2; i++ {
		if p.prefetched[i] == li {
			slot = i
			break
		}
	}
	if slot < 0 {
		slot = p.nextSlot
		if p.slotUsed[slot] {
			if err := cudaErr("wait compute", d.streamWaitEvent(p.copyStream, p.computeDone[slot], 0)); err != nil {
				return nil, -1, err
			}
		}
		h := layers[li]
		if err := cudaErr("stage spill", d.htoDAsync(p.bases[slot], h.pinned, uintptr(h.spillBytes), p.copyStream)); err != nil {
			return nil, -1, err
		}
		if err := cudaErr("record copy", d.eventRecord(p.copyDone[slot], p.copyStream)); err != nil {
			return nil, -1, err
		}
		p.prefetched[slot] = li
		p.slotReady[slot] = true
	}
	if err := cudaErr("wait copy", d.streamWaitEvent(p.computeStream, p.copyDone[slot], 0)); err != nil {
		return nil, -1, err
	}
	other := slot ^ 1
	next := p.nextSpill[li]
	if next >= 0 && p.prefetched[other] != next {
		if p.slotUsed[other] {
			if err := cudaErr("wait compute", d.streamWaitEvent(p.copyStream, p.computeDone[other], 0)); err != nil {
				return nil, -1, err
			}
		}
		h := layers[next]
		if err := cudaErr("prefetch spill", d.htoDAsync(p.bases[other], h.pinned, uintptr(h.spillBytes), p.copyStream)); err != nil {
			return nil, -1, err
		}
		if err := cudaErr("record copy", d.eventRecord(p.copyDone[other], p.copyStream)); err != nil {
			return nil, -1, err
		}
		p.prefetched[other] = next
		p.slotReady[other] = true
	}
	p.nextSlot = other
	if slot == 0 {
		return &devLayers[li], slot, nil
	}
	return &p.altDevLayers[li], slot, nil
}
func (p *spillPipeline) release(d *nvfp4Driver, slot int) error {
	if !p.isActive() || slot < 0 || slot > 1 {
		return nil
	}
	if err := cudaErr("record compute", d.eventRecord(p.computeDone[slot], p.computeStream)); err != nil {
		return err
	}
	p.slotUsed[slot] = true
	p.prefetched[slot] = -1
	p.slotReady[slot] = false
	return nil
}
func (p *spillPipeline) syncPass(d *nvfp4Driver) error {
	if !p.isActive() {
		return nil
	}
	return cudaErr("sync compute", d.streamSync(p.computeStream))
}
func (p *spillPipeline) destroy(d *nvfp4Driver) {
	if d != nil {
		if p.copyStream != 0 {
			_ = d.streamSync(p.copyStream)
		}
		if p.computeStream != 0 {
			_ = d.streamSync(p.computeStream)
		}
		for _, e := range p.copyDone {
			if e != 0 {
				_ = d.eventDestroy(e)
			}
		}
		for _, e := range p.computeDone {
			if e != 0 {
				_ = d.eventDestroy(e)
			}
		}
		if p.copyStream != 0 {
			_ = d.streamDestroy(p.copyStream)
		}
		if p.computeStream != 0 {
			_ = d.streamDestroy(p.computeStream)
		}
		if p.bases[1] != 0 && d.free != nil {
			_ = d.free(p.bases[1])
		}
	}
	*p = spillPipeline{firstSpill: -1, prefetched: [2]int{-1, -1}}
}
