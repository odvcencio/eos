//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"slices"
	"testing"
	"unsafe"
)

func TestSM120TapRollback(t *testing.T) {
	// Model the device allocation as a single array. Each layer writes the
	// whole verification block, but only the committed row may reach the CPU.
	const base = 1024
	var buf []float32
	e := SM120Engine{hidden: 2, layers: make([]hostLayer, 4), stream: 1, lmOnGPU: true, graphGreedy: 12, graphVerify8: 13, dBLMOut: 1, dVerifySplitO: 1, dArgmaxBS1Vals: 1}
	e.d = nvfp4Driver{
		hasDtoD: true, hasGraphs: true,
		alloc: func(dst *uint64, n uintptr) int32 {
			*dst = base
			buf = make([]float32, n/4)
			return 0
		},
		free: func(uint64) int32 { return 0 },
		dtoD: func(dst, src uint64, n uintptr) int32 {
			for i := range n / 4 {
				buf[int((dst-base)/4)+int(i)] = float32(src) + float32(i)
			}
			return 0
		},
		dtoH: func(dst unsafe.Pointer, src uint64, n uintptr) int32 {
			copy(unsafe.Slice((*float32)(dst), n/4), buf[(src-base)/4:])
			return 0
		},
	}
	for _, ids := range [][]int{{-1}, {4}, {1, 1}} {
		if e.ensureTaps(ids) == nil {
			t.Fatalf("accepted invalid layers %v", ids)
		}
	}
	if err := e.ensureTaps([]int{3, 1}); err != nil {
		t.Fatal(err)
	}
	e.captureTaps = true
	if e.ensureDecodeGraph(true) != 0 || e.ensureVerifyGraph8() != 0 {
		t.Fatal("replayed a graph without taps")
	}
	for li := range e.layers {
		if err := e.captureTap(li, uint64(li*100), 4); err != nil {
			t.Fatal(err)
		}
	}
	if e.tapRow != 3 {
		t.Fatalf("prefill row %d", e.tapRow)
	}
	e.tapRow = 1 // anchor plus one accepted proposal
	taps, err := e.readTapsHost()
	if err != nil || !slices.Equal(taps[0], []float32{302, 303}) || !slices.Equal(taps[1], []float32{102, 103}) {
		t.Fatalf("committed taps %v, %v", taps, err)
	}
	if err := e.ensureTaps([]int{1}); err != nil {
		t.Fatal(err)
	}
	if e.gpuUsedB != 2*glimmerMaxBatch*4 {
		t.Fatalf("tap bytes %d", e.gpuUsedB)
	}
	e.captureTaps = false
	if e.ensureDecodeGraph(true) != 12 || e.ensureVerifyGraph8() != 13 {
		t.Fatal("ordinary decode lost its graphs")
	}
	if taps, err := e.readTapsHost(); err != nil || taps != nil {
		t.Fatal("reused previous taps")
	}
}
