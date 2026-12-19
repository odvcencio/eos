//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"bytes"
	"os"
	"slices"
	"testing"
	"unsafe"
)

func TestPackedSpill(t *testing.T) {
	const base = 4096
	var arena []byte
	var copies, async, allocs, frees, syncs, deviceFrees int
	var failAlloc, failCopy bool
	e := SM120Engine{spillBase: base, layers: make([]hostLayer, 3)}
	e.d = nvfp4Driver{
		hasPinned: true,
		hostAlloc: func(ptr *unsafe.Pointer, n uintptr, flags uint32) int32 {
			allocs++
			if failAlloc {
				return 2
			}
			*ptr = unsafe.Pointer(&make([]byte, n)[0])
			return 0
		},
		sync: func() int32 { syncs++; return 0 },
		hostFree: func(ptr unsafe.Pointer) int32 {
			if syncs != 1 || ptr == nil {
				t.Fatalf("premature pin release")
			}
			frees++
			return 0
		},
		free: func(ptr uint64) int32 {
			if ptr != base {
				t.Fatal("freed interior pointer")
			}
			deviceFrees++
			return 0
		},
		htoD: func(dst uint64, src unsafe.Pointer, n uintptr) int32 {
			copies++
			copy(arena[dst-base:], unsafe.Slice((*byte)(src), n))
			return 0
		},
		htoDAsync: func(dst uint64, src unsafe.Pointer, n, stream uintptr) int32 {
			async++
			if stream != 0 || dst != base || n != uintptr(len(arena)) {
				t.Fatal("bad packed copy")
			}
			if failCopy {
				return 1
			}
			copy(arena, unsafe.Slice((*byte)(src), n))
			return 0
		},
	}
	var want [3]hostLayer
	var dev [3]devLayer
	for layer := range e.layers {
		h := &e.layers[layer]
		for j, m := range h.matrices() {
			*m = hostNVFP4{codes: bytes.Repeat([]byte{byte(layer*16 + j + 1)}, 8192), scales: bytes.Repeat([]byte{byte(layer*16 + j + 9)}, 1024), rows: 8, cols: 2048, scale2: float32(j + layer)}
		}
		if layer == 0 {
			e.spillCapacity = h.spillSize()
			arena = make([]byte, e.spillCapacity)
		}
		want[layer] = *h
		dev[layer].kCache = uint64(layer + 1)
		failAlloc = layer == 2
		limit := uint64(1)
		if layer == 0 {
			limit = 0
		}
		if err := e.bindSpill(h, &dev[layer], limit); err != nil {
			t.Fatal(err)
		}
		if (h.pinned != nil) != (layer == 1) {
			t.Fatalf("unexpected allocation at %d", layer)
		}
	}
	if allocs != 2 || e.pinnedBytes != uint64(len(arena)) || e.spillBytes != 3*e.pinnedBytes {
		t.Fatal("incorrect pin accounting")
	}
	for _, layer := range []int{1, 0, 2, 1} {
		dl, err := e.stageSpillWeights(&e.layers[layer], &dev[layer])
		if err != nil || dl != &dev[layer] || dl.kCache != uint64(layer+1) {
			t.Fatalf("layer %d: %v", layer, err)
		}
		for j, m := range dl.matrices() {
			ref := want[layer].matrices()[j]
			c, s := int(m.codes-base), int(m.scales-base)
			if m.scale2 != ref.scale2 || !bytes.Equal(arena[c:c+len(ref.codes)], ref.codes) || !bytes.Equal(arena[s:s+len(ref.scales)], ref.scales) {
				t.Fatalf("bad staged projection %d layer %d", j, layer)
			}
		}
	}
	if async != 2 || copies != 32 {
		t.Fatalf("copies %d async %d", copies, async)
	}
	failCopy = true
	if _, err := e.stageSpillWeights(&e.layers[1], &dev[1]); err == nil {
		t.Fatal("ignored transfer error")
	}
	e.releaseSpill()
	e.releaseSpill()
	if frees != 1 || deviceFrees != 1 || syncs != 1 {
		t.Fatal("invalid spill cleanup")
	}
}

func TestSpillLimit(t *testing.T) {
	e := SM120Engine{spillBase: 1, spillCapacity: 1 << 20, pinnedBytes: 1}
	e.d.hasPinned = true // A pin attempt would call a nil allocator.
	var h hostLayer
	h.q.codes = make([]byte, 1<<20)
	if err := e.bindSpill(&h, &devLayer{}, 1); err != nil || h.pinned != nil {
		t.Fatal("over budget", err)
	}
	h.q.scales = []byte{1}
	if err := e.bindSpill(&h, &devLayer{}, 1); err == nil {
		t.Fatal("accepted oversized layer")
	}
}

func TestTiledSlidingRows(t *testing.T) {
	for _, tc := range []struct{ slots, context, want int }{
		{1, 1024, 2048}, {4, 2048, 2048}, {4, 4097, 4096}, {4, 8192, 8192}, {8, 32768, 16384},
	} {
		e := SM120Engine{maxBatchSlots: tc.slots, maxFullSlots: tc.context, slidingWindow: 2048}
		if got := e.tiledSlidingRows(); got != tc.want {
			t.Fatalf("%+v: got %d rows", tc, got)
		}
	}
	e := SM120Engine{maxBatchSlots: 4, maxFullSlots: 16384, slidingWindow: 2048, prefillMaxB: 128}
	e.slotCapFull, e.slotCapSlide = e.SlotContextCap(), e.tiledSlidingRows()/4
	if e.slotCapSlide != 2175 || e.slotTileLimit(128) != 4096 {
		t.Fatal("missing scratch rows for tiled sliding attention")
	}
	e.slotCapSlide--
	if e.slotTileLimit(128) != e.slotCapSlide {
		t.Fatal("tile may overwrite live keys")
	}
}

func TestSlotKVViews(t *testing.T) {
	e := SM120Engine{nKV: 2, kvDim: 256, slotCapFull: 257, slotCapSlide: 128, maxBatchSlots: 4, devLayers: []devLayer{
		{isQ4KV: true, kCodes: 1, vCodes: 2, kScales: 3, vScales: 4},
		{isSliding: true, kCache: 11, vCache: 12},
		{kCache: 21, vCache: 22},
	}}
	q := e.slotLayer(0, 3)
	if q.kCodes != 1+3*257*128 || q.vCodes != 2+3*257*128 || q.kScales != 3+3*257*32 || q.vScales != 4+3*257*32 || e.devLayers[0].kCodes != 1 {
		t.Fatal("wrong Q4 offsets")
	}
	if x := e.slotLayer(1, 2); x.kCache != 11+2*128*512 || x.vCache != 12+2*128*512 {
		t.Fatal("wrong sliding KV offsets")
	}
	if x := e.slotLayer(2, 1); x.kCache != 21+257*512 || x.vCache != 22+257*512 {
		t.Fatal("wrong FP16 offsets")
	}
	e.slotSlideK = []uint64{0, 101, 0}
	e.slotSlideV = []uint64{0, 102, 0}
	e.slidingWindow, e.slotCapSlide = 2048, 2048
	if x := e.slotLayer(1, 1); x.kCache != 101+2048*512 || x.vCache != 102+2048*512 {
		t.Fatal("wrong dedicated pool offsets")
	}
	for _, bad := range [][]int{{-1}, {4}, {1, 1}} {
		if _, err := e.StepBatchSlots(bad, bad); err == nil {
			t.Fatalf("accepted invalid slots %v", bad)
		}
	}
	e.prefillAllocB = 64
	for _, start := range []int{-1, 127} {
		if err := e.runPrefillTile([]int{1, 2}, start, nil, 0, 3); err == nil {
			t.Fatal("accepted tile crossing slot boundary")
		}
	}
}

// Use the real checkpoint to compare replaying a single slot with interleaved
// prompts. Mismatched KV offsets contaminate the continuation after prefill.
func TestPinnedSlotPrefillGPU(t *testing.T) {
	dir := os.Getenv("EOS_GLIMMER_SPILL_TEST_MODEL")
	if dir == "" {
		t.Skip("set EOS_GLIMMER_SPILL_TEST_MODEL to a local NVFP4 checkpoint")
	}
	e, err := OpenSM120EngineWithOptions(dir, SM120Options{VRAMCapGiB: 12, PinSpillMiB: 3000, SlotPrefill: true, MaxBatchSlots: 4, MaxFullSlots: 16384})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	if e.cpuLayers == 0 || e.pinnedBytes != e.spillBytes || e.pinnedBytes == 0 {
		t.Fatalf("need fully pinned host staging, got %+v", e.Stats())
	}
	if e.SlotContextCap() != 4096 {
		t.Fatalf("expected 4096 rows per slot, got %d", e.SlotContextCap())
	}
	a := slices.Repeat([]int{200000, 198, 279, 1081, 16, 11, 220, 17}, 10)
	b := slices.Repeat([]int{198, 24, 220, 17, 11}, 13)
	override := map[int][]float32{64: make([]float32, e.hidden)}
	prefill := func(slot int, p []int, ov map[int][]float32) int {
		tok, err := e.PrefillSlot(slot, p, ov)
		if err != nil {
			t.Fatal(err)
		}
		if e.slotSeqLens[slot] != len(p) {
			t.Fatal("wrong position")
		}
		return tok
	}
	step := func(slot, tok int) int {
		ids, err := e.StepBatchSlots([]int{slot}, []int{tok})
		if err != nil {
			t.Fatal(err)
		}
		return ids[0]
	}
	x := prefill(0, a, nil)
	wantX := step(0, x)
	y := prefill(0, b, override)
	wantY := step(0, y)
	if prefill(3, a, nil) != x || prefill(1, b, override) != y {
		t.Fatal("prefill depends on slot")
	}
	if step(3, x) != wantX || step(1, y) != wantY {
		t.Fatal("cross-slot KV contamination")
	}
	prefill(3, a, nil)
	prefill(1, b, override)
	ids, err := e.StepBatchSlots([]int{3, 1}, []int{x, y})
	if err != nil || !slices.Equal(ids, []int{wantX, wantY}) {
		t.Fatalf("grouped decode got %v, want [%d %d], err %v", ids, wantX, wantY, err)
	}
	if e.prefillAllocB <= glimmerMaxBatch {
		t.Fatal("batched prefill was not exercised")
	}
	if e.Stats().GPUUsedMiB > 12*1024 {
		t.Fatal("exceeded VRAM cap")
	}
}
