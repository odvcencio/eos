//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"math"
	"math/rand"
	"runtime"
	"testing"
	"time"
	"unsafe"

	"github.com/ebitengine/purego"
)

func TestDFlash2CUDAMultiSlotParityAndBench(t *testing.T) {
	lib, drv, dev, info, err := openDriver(0)
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer purego.Dlclose(lib)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var ctx uintptr
	if err := cudaErr("retain", drv.retain(&ctx, dev)); err != nil {
		t.Skipf("CUDA retain failed: %v", err)
	}
	defer drv.release(dev)
	if err := cudaErr("push", drv.push(ctx)); err != nil {
		t.Fatal(err)
	}
	defer func() { var p uintptr; _ = drv.pop(&p) }()

	rng := rand.New(rand.NewSource(3031))
	df, lmC, lmS, lmS2 := makeSmallRealDFlash2(t, rng)
	// Ensure sliding window forces ring wrap during tests.
	df.Config.SlidingWindow = 64

	var dC, dS uint64
	if err := cudaErr("alloc lmC", drv.alloc(&dC, uintptr(len(lmC)))); err != nil {
		t.Fatal(err)
	}
	defer drv.free(dC)
	if err := cudaErr("alloc lmS", drv.alloc(&dS, uintptr(len(lmS)))); err != nil {
		t.Fatal(err)
	}
	defer drv.free(dS)
	_ = drv.htoD(dC, unsafe.Pointer(&lmC[0]), uintptr(len(lmC)))
	_ = drv.htoD(dS, unsafe.Pointer(&lmS[0]), uintptr(len(lmS)))
	lmDev := devNVFP4{codes: dC, scales: dS, scale2: lmS2, rows: df.Config.VocabSize, cols: df.Config.HiddenSize}

	h := df.Config.HiddenSize
	nTaps := len(df.targetIDs)
	randVec := func(n int) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = float32(rng.NormFloat64() * 0.4)
		}
		return s
	}
	mkRows := func(n int) [][][]float32 {
		rows := make([][][]float32, n)
		for r := range rows {
			rows[r] = make([][]float32, nTaps)
			for ti := range rows[r] {
				rows[r][ti] = randVec(h)
			}
		}
		return rows
	}

	// Kill-switch test.
	t.Setenv("EOS_DFLASH2_NO_MULTISLOT", "1")
	t.Setenv("EOS_DFLASH2_NO_GRAPH", "1")
	eng, err := newDFlash2CUDAEngine(drv, info, df, lmDev, "gpu", 0)
	if err != nil {
		t.Fatalf("newDFlash2CUDAEngine: %v", err)
	}
	defer eng.Close()
	if err := eng.EnableMultiSlot(4); err == nil {
		t.Fatal("expected EnableMultiSlot to fail when EOS_DFLASH2_NO_MULTISLOT=1")
	}

	t.Setenv("EOS_DFLASH2_NO_MULTISLOT", "0")
	if err := eng.EnableMultiSlot(4); err != nil {
		t.Fatalf("EnableMultiSlot(4): %v", err)
	}
	if eng.MaxSlots() != 4 {
		t.Fatalf("MaxSlots=%d want 4", eng.MaxSlots())
	}

	// Prepare 4 independent contexts: mixed lengths including 0, exact window (64), and wrapped (73 > 64).
	ctxLens := []int{19, 0, 73, 64}
	slotRows := make([][][][]float32, 4)
	anchors := make([][]float32, 4)
	prevToks := []int{11, 29, 47, 83}
	mask := randVec(h)
	const count = 3
	const mult, softcap = float32(1.0), float32(30.0)

	eng.SetMask(mask)
	for s := 0; s < 4; s++ {
		slotRows[s] = mkRows(ctxLens[s])
		anchors[s] = randVec(h)
		if err := eng.IngestSlotContext(s, slotRows[s]); err != nil {
			t.Fatalf("IngestSlotContext(%d): %v", s, err)
		}
		if eng.SlotContextLen(s) != ctxLens[s] {
			t.Fatalf("slot %d ctxLen=%d want %d", s, eng.SlotContextLen(s), ctxLens[s])
		}
	}

	// Reference: 4 independent single-slot runs on a separate engine.
	ref, err := newDFlash2CUDAEngine(drv, info, df, lmDev, "gpu", 0)
	if err != nil {
		t.Fatalf("ref engine: %v", err)
	}
	defer ref.Close()
	refDrafts := make([][]int, 4)
	refTopV := make([][]float32, 4)
	refTopI := make([][]int32, 4)
	topK := eng.topK
	for s := 0; s < 4; s++ {
		ref.ResetContext()
		if err := ref.IngestContext(slotRows[s]); err != nil {
			t.Fatalf("ref IngestContext(%d): %v", s, err)
		}
		got, err := ref.DraftBatchWithContext(anchors[s], mask, nil, prevToks[s], count, mult, softcap)
		if err != nil {
			t.Fatalf("ref DraftBatchWithContext(%d): %v", s, err)
		}
		refDrafts[s] = got
		refTopV[s] = append([]float32(nil), ref.topVHost[:count*topK]...)
		refTopI[s] = append([]int32(nil), ref.topIHost[:count*topK]...)
	}

	// Run batched multi-slot in shuffled slot order [3, 0, 2, 1].
	order := []int{3, 0, 2, 1}
	ordAnchors := make([][]float32, 4)
	ordPrevs := make([]int, 4)
	for i, s := range order {
		ordAnchors[i] = anchors[s]
		ordPrevs[i] = prevToks[s]
	}
	gotMS, err := eng.DraftBatchMultiSlotHost(order, ordAnchors, ordPrevs, count, mult, softcap)
	if err != nil {
		t.Fatalf("DraftBatchMultiSlotHost: %v", err)
	}

	var maxLogitDiff float64
	for i, s := range order {
		if len(gotMS[i]) != len(refDrafts[s]) {
			t.Fatalf("slot %d draft len mismatch: got=%v want=%v", s, gotMS[i], refDrafts[s])
		}
		for j := range gotMS[i] {
			if gotMS[i][j] != refDrafts[s][j] {
				t.Fatalf("slot %d tok[%d] mismatch: got=%d want=%d (gotAll=%v wantAll=%v)", s, j, gotMS[i][j], refDrafts[s][j], gotMS[i], refDrafts[s])
			}
		}
		for j := 0; j < count*topK; j++ {
			if eng.topIHost[i*count*topK+j] != refTopI[s][j] {
				t.Fatalf("slot %d topI[%d] mismatch: got=%d want=%d", s, j, eng.topIHost[i*count*topK+j], refTopI[s][j])
			}
			d := math.Abs(float64(eng.topVHost[i*count*topK+j] - refTopV[s][j]))
			if d > maxLogitDiff {
				maxLogitDiff = d
			}
		}
	}
	t.Logf("CUDA MULTISLOT HOST PARITY (S=4, count=3, order=%v, ctxLens=%v): 100%% token match, maxLogitDiff=%.3e", order, ctxLens, maxLogitDiff)
	if maxLogitDiff > 1e-4 {
		t.Fatalf("CUDA multi-slot maxLogitDiff=%.3e > 1e-4", maxLogitDiff)
	}

	// Device-anchor path (DraftBatchMultiSlot) parity.
	flatAnchors := make([]float32, 4*h)
	for i, a := range ordAnchors {
		copy(flatAnchors[i*h:(i+1)*h], a)
	}
	var dAnchors uint64
	if err := cudaErr("alloc dAnchors", drv.alloc(&dAnchors, uintptr(len(flatAnchors)*4))); err != nil {
		t.Fatal(err)
	}
	defer drv.free(dAnchors)
	_ = drv.htoD(dAnchors, unsafe.Pointer(&flatAnchors[0]), uintptr(len(flatAnchors)*4))
	gotDev, err := eng.DraftBatchMultiSlot(order, dAnchors, ordPrevs, count, mult, softcap)
	if err != nil {
		t.Fatalf("DraftBatchMultiSlot: %v", err)
	}
	for i, s := range order {
		for j := range gotDev[i] {
			if gotDev[i][j] != refDrafts[s][j] {
				t.Fatalf("device slot %d tok[%d] mismatch: got=%d want=%d", s, j, gotDev[i][j], refDrafts[s][j])
			}
		}
	}

	// CopySlotContext parity: unwrapped (slot 0, len=19 -> slot 1) and wrapped (slot 2, len=73 -> slot 1).
	if err := eng.CopySlotContext(1, 0, 19); err != nil {
		t.Fatalf("CopySlotContext unwrapped: %v", err)
	}
	if eng.SlotContextLen(1) != 19 {
		t.Fatalf("slot 1 ctxLen=%d want 19", eng.SlotContextLen(1))
	}
	gotCopyU, err := eng.DraftBatchMultiSlotHost([]int{1}, [][]float32{anchors[0]}, []int{prevToks[0]}, count, mult, softcap)
	if err != nil {
		t.Fatalf("draft copy unwrapped: %v", err)
	}
	for j := range refDrafts[0] {
		if gotCopyU[0][j] != refDrafts[0][j] {
			t.Fatalf("CopySlotContext unwrapped mismatch at %d: got=%d want=%d", j, gotCopyU[0][j], refDrafts[0][j])
		}
	}

	if err := eng.CopySlotContext(1, 2, 73); err != nil {
		t.Fatalf("CopySlotContext wrapped: %v", err)
	}
	if eng.SlotContextLen(1) != 73 {
		t.Fatalf("slot 1 wrapped ctxLen=%d want 73", eng.SlotContextLen(1))
	}
	gotCopyW, err := eng.DraftBatchMultiSlotHost([]int{1}, [][]float32{anchors[2]}, []int{prevToks[2]}, count, mult, softcap)
	if err != nil {
		t.Fatalf("draft copy wrapped: %v", err)
	}
	for j := range refDrafts[2] {
		if gotCopyW[0][j] != refDrafts[2][j] {
			t.Fatalf("CopySlotContext wrapped mismatch at %d: got=%d want=%d", j, gotCopyW[0][j], refDrafts[2][j])
		}
	}
	// Eviction guard must reject prefixLen whose live ring positions were overwritten.
	if err := eng.CopySlotContext(1, 2, 65); err == nil {
		t.Fatal("expected eviction guard error for CopySlotContext(1, 2, 65) when srcLen=73 window=64")
	}

	// Test IngestSlotsContextMeta (dflash_k_norm_rope_cache_f16_slots) parity vs slot 0 & slot 3.
	eng.ResetSlotContext(1)
	eng.ResetSlotContext(3)
	var metaSlots, metaPos []int
	var metaRows [][][]float32
	for r := 0; r < 19; r++ {
		metaSlots = append(metaSlots, 1)
		metaPos = append(metaPos, r)
		metaRows = append(metaRows, slotRows[0][r])
	}
	if err := eng.IngestSlotsContextMeta(metaSlots, metaPos, metaRows); err != nil {
		t.Fatalf("IngestSlotsContextMeta: %v", err)
	}
	gotMeta, err := eng.DraftBatchMultiSlotHost([]int{1}, [][]float32{anchors[0]}, []int{prevToks[0]}, count, mult, softcap)
	if err != nil {
		t.Fatalf("draft meta: %v", err)
	}
	for j := range refDrafts[0] {
		if gotMeta[0][j] != refDrafts[0][j] {
			t.Fatalf("IngestSlotsContextMeta mismatch at %d: got=%d want=%d", j, gotMeta[0][j], refDrafts[0][j])
		}
	}

	// Test IngestSlotContextDevice parity on slot 3.
	packDev := func(rows [][][]float32, capRows int) []float32 {
		f := make([]float32, nTaps*capRows*h)
		for r, taps := range rows {
			for ti, tap := range taps {
				copy(f[(ti*capRows+r)*h:(ti*capRows+r+1)*h], tap)
			}
		}
		return f
	}
	hostDevTaps := packDev(slotRows[0], 32)
	var dTaps uint64
	if err := cudaErr("alloc dTaps", drv.alloc(&dTaps, uintptr(len(hostDevTaps)*4))); err != nil {
		t.Fatal(err)
	}
	defer drv.free(dTaps)
	_ = drv.htoD(dTaps, unsafe.Pointer(&hostDevTaps[0]), uintptr(len(hostDevTaps)*4))
	eng.ResetSlotContext(3)
	if err := eng.IngestSlotContextDevice(3, dTaps, 32, 0, len(slotRows[0])); err != nil {
		t.Fatalf("IngestSlotContextDevice: %v", err)
	}
	gotDevIng, err := eng.DraftBatchMultiSlotHost([]int{3}, [][]float32{anchors[0]}, []int{prevToks[0]}, count, mult, softcap)
	if err != nil {
		t.Fatalf("draft dev ingest: %v", err)
	}
	for j := range refDrafts[0] {
		if gotDevIng[0][j] != refDrafts[0][j] {
			t.Fatalf("IngestSlotContextDevice mismatch at %d: got=%d want=%d", j, gotDevIng[0][j], refDrafts[0][j])
		}
	}

	// Verify TruncateSlotContext & ResetSlotContext isolate slots.
	eng.TruncateSlotContext(1, 5)
	if eng.SlotContextLen(1) != 5 || eng.SlotContextLen(0) != 19 || eng.SlotContextLen(2) != 73 {
		t.Fatalf("unexpected ctxLens after truncate: s0=%d s1=%d s2=%d", eng.SlotContextLen(0), eng.SlotContextLen(1), eng.SlotContextLen(2))
	}
	t.Log("PASS CUDA CopySlotContext (unwrapped & wrapped), IngestSlotsContextMeta, IngestSlotContextDevice, Reset/Truncate isolation")

	// Benchmark realistic 5-layer DFlash-2 (H=1024, Inter=2048, V=32768) S=2 and S=4 vs serial.
	bDF, bLMC, bLMS, bLMS2 := makeBenchRealDFlash2(t, rng, 5, 1024, 2048, 8, 2, 128, 32768, 128, 8, 8)
	var bdC, bdS uint64
	if err := cudaErr("alloc bLMC", drv.alloc(&bdC, uintptr(len(bLMC)))); err != nil {
		t.Fatal(err)
	}
	defer drv.free(bdC)
	if err := cudaErr("alloc bLMS", drv.alloc(&bdS, uintptr(len(bLMS)))); err != nil {
		t.Fatal(err)
	}
	defer drv.free(bdS)
	_ = drv.htoD(bdC, unsafe.Pointer(&bLMC[0]), uintptr(len(bLMC)))
	_ = drv.htoD(bdS, unsafe.Pointer(&bLMS[0]), uintptr(len(bLMS)))
	bLM := devNVFP4{codes: bdC, scales: bdS, scale2: bLMS2, rows: bDF.Config.VocabSize, cols: bDF.Config.HiddenSize}

	bEng, err := newDFlash2CUDAEngine(drv, info, bDF, bLM, "gpu", 0)
	if err != nil {
		t.Fatalf("bench engine: %v", err)
	}
	defer bEng.Close()
	if err := bEng.EnableMultiSlot(4); err != nil {
		t.Fatalf("bench EnableMultiSlot(4): %v", err)
	}
	bMask := randVec(1024)
	bEng.SetMask(bMask)
	bAnchors := [][]float32{randVec(1024), randVec(1024), randVec(1024), randVec(1024)}
	bPrevs := []int{7, 13, 19, 23}
	bCtx := make([][][]float32, 64)
	for r := range bCtx {
		bCtx[r] = [][]float32{randVec(1024), randVec(1024)}
	}
	for s := 0; s < 4; s++ {
		if err := bEng.IngestSlotContext(s, bCtx); err != nil {
			t.Fatal(err)
		}
	}

	bFlat := make([]float32, 4*1024)
	for s := 0; s < 4; s++ {
		copy(bFlat[s*1024:(s+1)*1024], bAnchors[s])
	}
	var bdAnchors uint64
	if err := cudaErr("alloc bdAnchors", drv.alloc(&bdAnchors, uintptr(len(bFlat)*4))); err != nil {
		t.Fatal(err)
	}
	defer drv.free(bdAnchors)
	_ = drv.htoD(bdAnchors, unsafe.Pointer(&bFlat[0]), uintptr(len(bFlat)*4))

	for _, S := range []int{2, 4} {
		slots := []int{0, 1, 2, 3}[:S]
		prevs := bPrevs[:S]
		// Warmup
		for i := 0; i < 5; i++ {
			for s := 0; s < S; s++ {
				if _, err := bEng.DraftBatchMultiSlot(slots[s:s+1], bdAnchors+uint64(s*1024*4), prevs[s:s+1], count, 1.0, 0); err != nil {
					t.Fatal(err)
				}
			}
			if _, err := bEng.DraftBatchMultiSlot(slots, bdAnchors, prevs, count, 1.0, 0); err != nil {
				t.Fatal(err)
			}
		}
		const iters = 30
		t0 := time.Now()
		for i := 0; i < iters; i++ {
			for s := 0; s < S; s++ {
				if _, err := bEng.DraftBatchMultiSlot(slots[s:s+1], bdAnchors+uint64(s*1024*4), prevs[s:s+1], count, 1.0, 0); err != nil {
					t.Fatal(err)
				}
			}
		}
		dSerial := time.Since(t0) / iters
		t1 := time.Now()
		for i := 0; i < iters; i++ {
			if _, err := bEng.DraftBatchMultiSlot(slots, bdAnchors, prevs, count, 1.0, 0); err != nil {
				t.Fatal(err)
			}
		}
		dBatch := time.Since(t1) / iters
		t.Logf("BENCH CUDA DFlash-2 5L (H=1024, Inter=2048, V=32768, ctx=64, count=%d, S=%d): serial=%v batch=%v speedup=%.2fx",
			count, S, dSerial, dBatch, float64(dSerial)/float64(dBatch))
	}
}
