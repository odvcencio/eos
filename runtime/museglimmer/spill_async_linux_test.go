//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"testing"
	"unsafe"
)

func asyncMockDriver() nvfp4Driver {
	var id uintptr = 10
	return nvfp4Driver{hasEvents: true, hasGraphs: true, hasPinned: true, streamCreate: func(p *uintptr, f uint32) int32 { *p = id; id++; return 0 }, streamDestroy: func(uintptr) int32 { return 0 }, streamSync: func(uintptr) int32 { return 0 }, eventCreate: func(p *uintptr, f uint32) int32 { *p = id; id++; return 0 }, eventDestroy: func(uintptr) int32 { return 0 }, eventRecord: func(uintptr, uintptr) int32 { return 0 }, streamWaitEvent: func(uintptr, uintptr, uint32) int32 { return 0 }, htoDAsync: func(uint64, unsafe.Pointer, uintptr, uintptr) int32 { return 0 }, free: func(uint64) int32 { return 0 }}
}
func spillFixtures(n int) ([]hostLayer, []devLayer) {
	h := make([]hostLayer, n)
	d := make([]devLayer, n)
	for i := range h {
		h[i].pinned = unsafe.Pointer(uintptr(i + 1))
		h[i].spillBytes = 64
		d[i].q = devNVFP4{codes: 100, scales: 120}
		d[i].k = devNVFP4{codes: 140, scales: 160}
		d[i].v = devNVFP4{codes: 180, scales: 200}
		d[i].gate = devNVFP4{codes: 220, scales: 240}
		d[i].o = devNVFP4{codes: 260, scales: 280}
		d[i].mlpGate = devNVFP4{codes: 300, scales: 320}
		d[i].mlpUp = devNVFP4{codes: 340, scales: 360}
		d[i].mlpDown = devNVFP4{codes: 380, scales: 400}
	}
	return h, d
}
func TestAsyncSpillDoubleBufferOrder(t *testing.T) {
	d := asyncMockDriver()
	h, l := spillFixtures(4)
	p := spillPipeline{}
	if err := p.init(&d, 100, 1000, l, h, 0); err != nil {
		t.Fatal(err)
	}
	defer p.destroy(&d)
	if !p.isActive() || p.copyStream == p.computeStream {
		t.Fatal("pipeline not active or streams alias")
	}
	if err := p.beginPass(&d, h); err != nil {
		t.Fatal(err)
	}
	for i := range h {
		_, slot, err := p.acquire(&d, h, l, i)
		if err != nil {
			t.Fatal(err)
		}
		if slot != i%2 {
			t.Fatalf("layer %d got slot %d", i, slot)
		}
		if err := p.release(&d, slot); err != nil {
			t.Fatal(err)
		}
	}
	for i := range p.altDevLayers {
		a, b := p.altDevLayers[i].matrices(), l[i].matrices()
		for j := range a {
			if a[j].codes != 1000+(b[j].codes-100) || a[j].scales != 1000+(b[j].scales-100) {
				t.Fatalf("bad address mirror layer %d matrix %d", i, j)
			}
		}
	}
}
func TestAsyncSpillFallbacks(t *testing.T) {
	h, l := spillFixtures(3)
	d := asyncMockDriver()
	p := spillPipeline{}
	d.hasEvents = false
	if err := p.init(&d, 100, 1000, l, h, 0); err != nil || p.isActive() {
		t.Fatal("events fallback")
	}
	d = asyncMockDriver()
	t.Setenv("EOS_ASYNC_SPILL", "0")
	if err := p.init(&d, 100, 1000, l, h, 0); err != nil || p.isActive() {
		t.Fatal("environment fallback")
	}
	t.Setenv("EOS_ASYNC_SPILL", "1")
	h = h[:1]
	l = l[:1]
	if err := p.init(&d, 100, 1000, l, h, 0); err != nil || p.isActive() {
		t.Fatal("single spill fallback")
	}
	freed := uint64(0)
	d.free = func(v uint64) int32 { freed = v; return 0 }
	p.bases = [2]uint64{100, 1000}
	p.destroy(&d)
	if freed != 1000 {
		t.Fatalf("freed %d", freed)
	}
}
