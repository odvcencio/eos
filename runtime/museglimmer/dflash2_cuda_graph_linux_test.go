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

func makeBenchRealDFlash2(t *testing.T, rng *rand.Rand, nLayers, h, inter, nQ, nKV, hd, vocab, rank, topK, block int) (*RealDFlash2Drafter, []byte, []byte, float32) {
	t.Helper()
	convK, convG := 2, 16
	convOut := 2 * convK * (h / convG)
	cfg := AssistantConfig{
		HiddenSize:        h,
		IntermediateSize:  inter,
		NumHiddenLayers:   nLayers,
		NumAttentionHeads: nQ,
		NumKeyValueHeads:  nKV,
		HeadDim:           hd,
		RMSNormEps:        1e-5,
		VocabSize:         vocab,
		DFlashConfig: DFlash2Config{
			BlockSize:      block,
			TargetLayerIDs: []int{1, 3},
			ConvKernelSize: convK,
			ConvGroupSize:  convG,
			SelectorRank:   rank,
			SelectorTopK:   topK,
		},
	}
	randF32 := func(n int, scale float64) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = float32(rng.NormFloat64() * scale)
		}
		return s
	}
	mkNVFP4 := func(rows, cols int) draftLinear {
		c, s, s2 := dfPackNVFP4Random(rng, rows, cols, false)
		return draftLinear{realLinear: realLinear{kind: "NVFP4", rows: rows, cols: cols, data: c, scales: s, scale2: s2}}
	}
	mkBF16 := func(rows, cols int) draftLinear {
		b := dfF32ToBF16Bytes(randF32(rows*cols, 0.05))
		return draftLinear{realLinear: realLinear{kind: "BF16", rows: rows, cols: cols, data: b}}
	}
	d := &RealDFlash2Drafter{
		Config:     cfg,
		targetIDs:  []int{1, 3},
		theta:      500000,
		fc:         mkNVFP4(h, 2*h),
		hiddenNorm: randF32(h, 1.0),
		normW:      randF32(h, 1.0),
		hiddenProj: mkBF16(rank, h),
		predBook:   randF32(vocab*rank, 0.1),
		succBook:   randF32(vocab*rank, 0.1),
		layers:     make([]draftLayer, nLayers),
	}
	for i := range d.layers {
		d.layers[i] = draftLayer{
			inputNorm:     randF32(h, 1.0),
			postNorm:      randF32(h, 1.0),
			qNorm:         randF32(hd, 1.0),
			kNorm:         randF32(hd, 1.0),
			q:             mkNVFP4(nQ*hd, h),
			k:             mkNVFP4(nKV*hd, h),
			v:             mkNVFP4(nKV*hd, h),
			o:             mkNVFP4(h, nQ*hd),
			gate:          mkNVFP4(inter, h),
			up:            mkNVFP4(inter, h),
			down:          mkNVFP4(h, inter),
			attentionConv: draftConv{base: randF32(2*convK*h, 0.05), proj: mkBF16(convOut, h)},
			mlpConv:       draftConv{base: randF32(2*convK*h, 0.05), proj: mkBF16(convOut, h)},
		}
	}
	lmC, lmS, lmS2 := dfPackNVFP4Random(rng, vocab, h, false)
	return d, lmC, lmS, lmS2
}

func TestDFlash2CUDAGraphParityAndBench(t *testing.T) {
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

	rng := rand.New(rand.NewSource(2026))
	df, lmC, lmS, lmS2 := makeSmallRealDFlash2(t, rng)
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
	randF32 := func(n int) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = float32(rng.NormFloat64() * 0.5)
		}
		return s
	}

	// Build eager engine (EOS_DFLASH2_NO_GRAPH=1) and graph engine.
	t.Setenv("EOS_DFLASH2_NO_GRAPH", "1")
	eager, err := newDFlash2CUDAEngine(drv, info, df, lmDev, "gpu", 0)
	if err != nil {
		t.Fatalf("eager engine: %v", err)
	}
	defer eager.Close()
	if eager.graphEnabled {
		t.Fatalf("expected eager.graphEnabled=false with EOS_DFLASH2_NO_GRAPH=1")
	}

	t.Setenv("EOS_DFLASH2_NO_GRAPH", "0")
	graphed, err := newDFlash2CUDAEngine(drv, info, df, lmDev, "gpu", 0)
	if err != nil {
		t.Fatalf("graph engine: %v", err)
	}
	defer graphed.Close()
	if !graphed.graphEnabled {
		t.Fatalf("expected graphed.graphEnabled=true on resident GPU mode")
	}

	// 1. Parity across advancing ctxLen, multiple nNew tiers (1, 0, 3, 10), and blockCounts (4, 7).
	steps := []struct {
		nNew  int
		count int
		prev  int
	}{
		{1, 7, 11},
		{0, 7, 23},
		{3, 7, 37},
		{1, 4, 41},
		{10, 4, 53},
		{0, 4, 61},
		{1, 7, 73},
	}
	maxValDiff := 0.0
	maxZDiff := 0.0
	for si, st := range steps {
		anchor := randF32(h)
		mask := randF32(h)
		var taps [][][]float32
		for r := 0; r < st.nNew; r++ {
			taps = append(taps, [][]float32{randF32(h), randF32(h)})
		}
		gotE, err := eager.DraftBatchWithContext(anchor, mask, taps, st.prev, st.count, 1.0, 0)
		if err != nil {
			t.Fatalf("step %d eager: %v", si, err)
		}
		gotG, err := graphed.DraftBatchWithContext(anchor, mask, taps, st.prev, st.count, 1.0, 0)
		if err != nil {
			t.Fatalf("step %d graph: %v", si, err)
		}
		if eager.ctxLen != graphed.ctxLen {
			t.Fatalf("step %d ctxLen mismatch: eager=%d graph=%d", si, eager.ctxLen, graphed.ctxLen)
		}
		if len(gotE) != len(gotG) {
			t.Fatalf("step %d len mismatch: eager=%d graph=%d", si, len(gotE), len(gotG))
		}
		for i := range gotE {
			if gotE[i] != gotG[i] {
				t.Fatalf("step %d tok[%d] mismatch: eager=%d graph=%d", si, i, gotE[i], gotG[i])
			}
		}
		for i := 0; i < st.count*df.Config.DFlashConfig.SelectorTopK; i++ {
			if eager.topIHost[i] != graphed.topIHost[i] {
				t.Fatalf("step %d topI[%d] mismatch: eager=%d graph=%d", si, i, eager.topIHost[i], graphed.topIHost[i])
			}
			d := math.Abs(float64(eager.topVHost[i] - graphed.topVHost[i]))
			if d > maxValDiff {
				maxValDiff = d
			}
		}
		for i := 0; i < st.count*df.Config.DFlashConfig.SelectorRank; i++ {
			d := math.Abs(float64(eager.zHost[i] - graphed.zHost[i]))
			if d > maxZDiff {
				maxZDiff = d
			}
		}
	}
	if maxValDiff != 0 || maxZDiff != 0 {
		t.Fatalf("host-taps graph vs eager not bit-exact: maxTopV=%g maxZ=%g", maxValDiff, maxZDiff)
	}
	if graphed.graphHits == 0 || graphed.graphCaptures == 0 {
		t.Fatalf("expected graph captures and hits, got captures=%d hits=%d", graphed.graphCaptures, graphed.graphHits)
	}

	// 2. Device-tap path parity (DraftBatchWithDeviceTaps) with advancing startRow.
	eager.ResetContext()
	graphed.ResetContext()
	const tapCap = 16
	nTaps := len(df.targetIDs)
	hostTaps := randF32(nTaps * tapCap * h)
	var dTaps uint64
	if err := cudaErr("alloc dTaps", drv.alloc(&dTaps, uintptr(len(hostTaps)*4))); err != nil {
		t.Fatal(err)
	}
	defer drv.free(dTaps)
	_ = drv.htoD(dTaps, unsafe.Pointer(&hostTaps[0]), uintptr(len(hostTaps)*4))

	for _, st := range []struct {
		start, nNew, count, prev int
	}{
		{0, 1, 7, 5},
		{1, 3, 7, 9},
		{4, 1, 7, 13},
	} {
		anchor := randF32(h)
		mask := randF32(h)
		gotE, err := eager.DraftBatchWithDeviceTaps(anchor, mask, dTaps, tapCap, st.start, st.nNew, st.prev, st.count, 1.0, 0)
		if err != nil {
			t.Fatalf("devtap eager: %v", err)
		}
		gotG, err := graphed.DraftBatchWithDeviceTaps(anchor, mask, dTaps, tapCap, st.start, st.nNew, st.prev, st.count, 1.0, 0)
		if err != nil {
			t.Fatalf("devtap graph: %v", err)
		}
		for i := range gotE {
			if gotE[i] != gotG[i] {
				t.Fatalf("devtap tok[%d] mismatch: eager=%d graph=%d", i, gotE[i], gotG[i])
			}
		}
		for i := 0; i < st.count*df.Config.DFlashConfig.SelectorTopK; i++ {
			if d := math.Abs(float64(eager.topVHost[i] - graphed.topVHost[i])); d > maxValDiff {
				maxValDiff = d
			}
		}
	}
	if maxValDiff != 0 {
		t.Fatalf("devtap graph vs eager maxTopV=%g != 0", maxValDiff)
	}
	t.Logf("PASS DFlash-2 Graph vs Eager parity: maxTopV=%.1f maxZ=%.1f captures=%d hits=%d",
		maxValDiff, maxZDiff, graphed.graphCaptures, graphed.graphHits)

	// 3. Benchmark realistic 5-layer DFlash-2 draft latency (nLayers=5, H=1024, Inter=2048, V=32768).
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
	bAnchor := randF32(1024)
	bMask := randF32(1024)
	bTaps := [][][]float32{{randF32(1024), randF32(1024)}}

	measure := func(noGraph string) time.Duration {
		t.Setenv("EOS_DFLASH2_NO_GRAPH", noGraph)
		eng, err := newDFlash2CUDAEngine(drv, info, bDF, bLM, "gpu", 0)
		if err != nil {
			t.Fatalf("bench engine (noGraph=%s): %v", noGraph, err)
		}
		defer eng.Close()
		for i := 0; i < 10; i++ {
			eng.ctxLen = 64
			if _, err := eng.DraftBatchWithContext(bAnchor, bMask, bTaps, 7, 7, 1.0, 0); err != nil {
				t.Fatalf("warmup: %v", err)
			}
		}
		const iters = 60
		t0 := time.Now()
		for i := 0; i < iters; i++ {
			eng.ctxLen = 64 + (i % 32)
			if _, err := eng.DraftBatchWithContext(bAnchor, bMask, bTaps, 7, 7, 1.0, 0); err != nil {
				t.Fatalf("bench iter %d: %v", i, err)
			}
		}
		return time.Since(t0) / iters
	}

	dEager := measure("1")
	dGraph := measure("0")
	t.Logf("BENCH DFlash-2 5L (H=1024, Inter=2048, V=32768, B=8, nNew=1): eager=%v graph=%v speedup=%.2fx",
		dEager, dGraph, float64(dEager)/float64(dGraph))
}
