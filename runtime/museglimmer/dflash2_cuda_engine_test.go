//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"math"
	"math/rand"
	"os"
	"runtime"
	"testing"
	"time"
	"unsafe"

	"github.com/ebitengine/purego"
)

func makeSmallRealDFlash2(t *testing.T, rng *rand.Rand) (*RealDFlash2Drafter, []byte, []byte, float32) {
	t.Helper()
	h, inter, nQ, nKV, hd, vocab, rank, topK, block := 128, 256, 4, 2, 32, 512, 16, 8, 8
	convK, convG := 2, 16
	convOut := 2 * convK * (h / convG)
	cfg := AssistantConfig{
		HiddenSize:        h,
		IntermediateSize:  inter,
		NumHiddenLayers:   2,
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
		layers:     make([]draftLayer, 2),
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

func TestDFlash2CUDAEngineSmallParity(t *testing.T) {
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

	rng := rand.New(rand.NewSource(99))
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
	anchor := randF32(h)
	mask := randF32(h)
	taps := [][]float32{randF32(h), randF32(h)}
	count := 7
	prev := 42
	mult := float32(1.0)

	// Reference CPU draft using RealDFlash2Drafter.draftRows + NVFP4 LM head + selectCandidate.
	rows := df.draftRows(anchor, mask, taps, count)
	if len(rows) != count+1 {
		t.Fatalf("cpu draftRows len=%d", len(rows))
	}
	cpuDraft := make([]int, 0, count)
	p := prev
	for _, hidden := range rows[1:] {
		logits := dfNVFP4Ref(lmC, lmS, lmS2, hidden, df.Config.VocabSize, h, 1)
		id := df.selectCandidate(hidden, logits, p, mult)
		if id < 0 {
			t.Fatal("cpu selectCandidate failed")
		}
		cpuDraft = append(cpuDraft, id)
		p = id
	}

	// 1. Exact FP32 reference mode verifies zero logic bugs in both gpu & staged paths.
	t.Setenv("EOS_DFLASH_FP32", "1")
	for _, mode := range []string{"gpu", "staged"} {
		eng, err := newDFlash2CUDAEngine(drv, info, df, lmDev, mode, 0)
		if err != nil {
			t.Fatalf("newDFlash2CUDAEngine(%s): %v", mode, err)
		}
		got, err := eng.DraftBatch(anchor, mask, taps, prev, count, mult)
		gpuMB := float64(eng.GPUBytes()) / (1024 * 1024)
		pinMB := float64(eng.PinnedBytes()) / (1024 * 1024)
		eng.Close()
		if err != nil {
			t.Fatalf("DraftBatch(%s): %v", mode, err)
		}
		if len(got) != len(cpuDraft) {
			t.Fatalf("fp32 mode=%s len got=%d want=%d", mode, len(got), len(cpuDraft))
		}
		for i := range cpuDraft {
			if got[i] != cpuDraft[i] {
				t.Fatalf("fp32 mode=%s token[%d] got=%d want=%d (all got=%v want=%v)", mode, i, got[i], cpuDraft[i], got, cpuDraft)
			}
		}
		t.Logf("fp32 mode=%-6s EXACT %d/%d match: %v (gpu=%.2f MiB pinned=%.2f MiB)", mode, len(got), len(cpuDraft), got, gpuMB, pinMB)
	}
	// 2. Default SM80+/SM120 BF16 Tensor Core mode.
	t.Setenv("EOS_DFLASH_FP32", "0")
	engA16, err := newDFlash2CUDAEngine(drv, info, df, lmDev, "gpu", 0)
	if err != nil {
		t.Fatalf("newDFlash2CUDAEngine(a16): %v", err)
	}
	gotA16, err := engA16.DraftBatch(anchor, mask, taps, prev, count, mult)
	engA16.Close()
	if err != nil {
		t.Fatalf("DraftBatch(a16): %v", err)
	}
	matches := 0
	for i := range cpuDraft {
		if i < len(gotA16) && gotA16[i] == cpuDraft[i] {
			matches++
		}
	}
	if matches < 5 {
		t.Fatalf("a16 mode matched only %d/%d tokens (got=%v want=%v)", matches, len(cpuDraft), gotA16, cpuDraft)
	}
	t.Logf("a16  mode=gpu    %d/%d match vs FP32 ref (got=%v want=%v)", matches, len(cpuDraft), gotA16, cpuDraft)
}

func TestDFlash2CUDAEngineContextKVParity(t *testing.T) {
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

	rng := rand.New(rand.NewSource(123))
	df, lmC, lmS, lmS2 := makeSmallRealDFlash2(t, rng)
	// Small sliding window forces ring wraparound across prompt + committed rounds.
	df.Config.SlidingWindow = 4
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
			s[i] = float32(rng.NormFloat64() * 0.4)
		}
		return s
	}
	mkTapRows := func(n int) [][][]float32 {
		out := make([][][]float32, n)
		for r := range out {
			out[r] = [][]float32{randF32(h), randF32(h)}
		}
		return out
	}

	promptTaps := mkTapRows(6)
	round1New := mkTapRows(3)
	round2New := mkTapRows(2)
	mask := randF32(h)
	anchor0, anchor1, anchor2 := randF32(h), randF32(h), randF32(h)

	cpuDraft := func(anchor []float32, newTaps [][][]float32, prev, count int) []int {
		rows := df.draftRowsWithContext(anchor, mask, newTaps, count)
		if len(rows) != count+1 {
			t.Fatalf("cpu draftRowsWithContext len=%d", len(rows))
		}
		out := make([]int, 0, count)
		p := prev
		for _, hidden := range rows[1:] {
			logits := dfNVFP4Ref(lmC, lmS, lmS2, hidden, df.Config.VocabSize, h, 1)
			id := df.selectCandidate(hidden, logits, p, 1.0)
			if id < 0 {
				t.Fatal("cpu selectCandidate failed")
			}
			out = append(out, id)
			p = id
		}
		return out
	}

	df.ResetContext()
	if err := df.IngestContext(promptTaps); err != nil {
		t.Fatal(err)
	}
	want0 := cpuDraft(anchor0, nil, 11, 7)
	want1 := cpuDraft(anchor1, round1New, 19, 7)
	want2 := cpuDraft(anchor2, round2New, 27, 7)

	// Exact FP32 mode proves FP16 context KV ring + sliding-window wraparound + online-softmax GQA.
	t.Setenv("EOS_DFLASH_FP32", "1")
	eng, err := newDFlash2CUDAEngine(drv, info, df, lmDev, "gpu", 0)
	if err != nil {
		t.Fatalf("newDFlash2CUDAEngine: %v", err)
	}
	defer eng.Close()
	eng.ResetContext()
	if err := eng.IngestContext(promptTaps); err != nil {
		t.Fatalf("IngestContext: %v", err)
	}
	got0, err := eng.DraftBatchWithContext(anchor0, mask, nil, 11, 7, 1.0, 0)
	if err != nil {
		t.Fatal(err)
	}
	got1, err := eng.DraftBatchWithContext(anchor1, mask, round1New, 19, 7, 1.0, 0)
	if err != nil {
		t.Fatal(err)
	}
	got2, err := eng.DraftBatchWithContext(anchor2, mask, round2New, 27, 7, 1.0, 0)
	if err != nil {
		t.Fatal(err)
	}
	for r, pair := range []struct {
		got, want []int
	}{{got0, want0}, {got1, want1}, {got2, want2}} {
		if len(pair.got) != len(pair.want) {
			t.Fatalf("fp32 round %d len got=%d want=%d", r, len(pair.got), len(pair.want))
		}
		for i := range pair.want {
			if pair.got[i] != pair.want[i] {
				t.Fatalf("fp32 round %d tok[%d] got=%d want=%d (got=%v want=%v)", r, i, pair.got[i], pair.want[i], pair.got, pair.want)
			}
		}
		t.Logf("fp32 ctx-kv round %d (window=4 wrapped) EXACT %d/%d: %v", r, len(pair.got), len(pair.want), pair.got)
	}

	// Default A16 Tensor Core mode checks high match across wrapped context rounds.
	t.Setenv("EOS_DFLASH_FP32", "0")
	engA16, err := newDFlash2CUDAEngine(drv, info, df, lmDev, "gpu", 0)
	if err != nil {
		t.Fatalf("newDFlash2CUDAEngine(a16): %v", err)
	}
	defer engA16.Close()
	engA16.ResetContext()
	if err := engA16.IngestContext(promptTaps); err != nil {
		t.Fatalf("a16 IngestContext: %v", err)
	}
	a0, err := engA16.DraftBatchWithContext(anchor0, mask, nil, 11, 7, 1.0, 0)
	if err != nil {
		t.Fatal(err)
	}
	a1, err := engA16.DraftBatchWithContext(anchor1, mask, round1New, 19, 7, 1.0, 0)
	if err != nil {
		t.Fatal(err)
	}
	a2, err := engA16.DraftBatchWithContext(anchor2, mask, round2New, 27, 7, 1.0, 0)
	if err != nil {
		t.Fatal(err)
	}
	for r, pair := range []struct {
		got, want []int
	}{{a0, want0}, {a1, want1}, {a2, want2}} {
		m := 0
		for i := range pair.want {
			if i < len(pair.got) && pair.got[i] == pair.want[i] {
				m++
			}
		}
		if m < 5 {
			t.Fatalf("a16 round %d matched only %d/%d (got=%v want=%v)", r, m, len(pair.want), pair.got, pair.want)
		}
		t.Logf("a16  ctx-kv round %d (window=4 wrapped) %d/%d: %v", r, m, len(pair.want), pair.got)
	}
}

func TestDFlash2CUDAEngineRealBench(t *testing.T) {
	dir := "/home/draco/work/eos/datasets/muse-glimmer-1.5-30b-nvfp4-assistant"
	if _, err := os.Stat(dir + "/model.safetensors"); err != nil {
		t.Skipf("real DFlash-2 assistant not present: %v", err)
	}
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

	df, err := LoadDFlash2Assistant(dir)
	if err != nil {
		t.Fatalf("LoadDFlash2Assistant: %v", err)
	}
	rng := rand.New(rand.NewSource(7))
	h := df.Config.HiddenSize
	vocab := 2048 // small synthetic vocab slice for fast standalone bench
	lmC, lmS, lmS2 := dfPackNVFP4Random(rng, vocab, h, false)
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
	lmDev := devNVFP4{codes: dC, scales: dS, scale2: lmS2, rows: vocab, cols: h}

	randF32 := func(n int) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = float32(rng.NormFloat64() * 0.25)
		}
		return s
	}
	anchor := randF32(h)
	mask := randF32(h)
	taps := make([][]float32, len(df.targetIDs))
	for i := range taps {
		taps[i] = randF32(h)
	}
	_ = math.Sqrt(2)

	for _, mode := range []string{"gpu", "staged"} {
		eng, err := newDFlash2CUDAEngine(drv, info, df, lmDev, mode, 0)
		if err != nil {
			t.Fatalf("newDFlash2CUDAEngine(%s): %v", mode, err)
		}
		// Warmup
		_, err = eng.DraftBatch(anchor, mask, taps, 100, 7, 1.0)
		if err != nil {
			eng.Close()
			t.Fatalf("warmup DraftBatch(%s): %v", mode, err)
		}
		t0 := time.Now()
		var last []int
		for iter := 0; iter < 5; iter++ {
			last, err = eng.DraftBatch(anchor, mask, taps, 100, 7, 1.0)
			if err != nil {
				eng.Close()
				t.Fatalf("DraftBatch(%s): %v", mode, err)
			}
		}
		ms := float64(time.Since(t0).Microseconds()) / 1000.0 / 5.0
		t.Logf("REAL 5L DFlash-2 mode=%-6s avg=%.2f ms/round (7 tokens, vocab=%d) gpu=%.1f MiB pinned=%.1f MiB draft=%v",
			mode, ms, vocab, float64(eng.GPUBytes())/(1024*1024), float64(eng.PinnedBytes())/(1024*1024), last)
		eng.Close()
	}
}
