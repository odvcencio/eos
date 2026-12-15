//go:build linux && (amd64 || arm64)

package eosruntime

import (
	"context"
	"math"
	"math/rand"
	"os"
	"testing"
	"time"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/cuda"
	"m31labs.dev/turboquant"
)

func TestRecurrentMoECUDARealDFlash2VsCPU(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	dir := os.Getenv("EOS_TEST_DFLASH2_DIR")
	if dir == "" {
		t.Skip("set EOS_TEST_DFLASH2_DIR to a RadixArk DFlash2 checkpoint")
	}
	bundle, err := LoadRecurrentMoEDFlashDir(dir, WeightFormatF32)
	if err != nil {
		t.Fatalf("LoadRecurrentMoEDFlashDir: %v", err)
	}
	cfg := bundle.Weights.Config
	cpu := NewRecurrentMoEDFlashCPU(bundle.Weights)

	const numLayers = 40
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	m, err := cuda.NewResidentExperts(context.Background(), 0, cfg.HiddenSize, 128, 2, numLayers, 4, backend.ExpertTQ3,
		spec, func(layer int, down bool) ([]byte, error) {
			rows, cols := 256, cfg.HiddenSize
			if down {
				rows, cols = cfg.HiddenSize, 128
			}
			return make([]byte, 4*backend.ExpertTQ3.MatrixBytes(rows, cols)), nil
		}, 1)
	if err != nil {
		t.Fatalf("NewResidentExperts: %v", err)
	}
	defer m.Close()
	if err := m.EnableTQ3Prefill(64); err != nil {
		t.Fatalf("EnableTQ3Prefill: %v", err)
	}
	if err := m.EnableRoutedDecodeGraph(); err != nil {
		t.Fatalf("EnableRoutedDecodeGraph: %v", err)
	}

	// Load dummy DeltaNet layer 0 so StartZeroDeltaNetDecode works.
	q4Zero := func(rows, cols int) backend.Q4Projection {
		return backend.Q4Projection{
			Rows:   rows,
			Cols:   cols,
			Codes:  make([]byte, rows*(cols/2)),
			Scales: make([]float32, rows*(cols/64)),
		}
	}
	qkvRows := (2*16 + 32) * 128
	if err := m.LoadDeltaNetPrefillLayer(0, backend.DeltaNetPrefillWeights{
		KeyHeads:         16,
		ValueHeads:       32,
		KeyWidth:         128,
		ValueWidth:       128,
		ConvolutionWidth: 4,
		Epsilon:          1e-6,
		QKV:              q4Zero(qkvRows, cfg.HiddenSize),
		Z:                q4Zero(32*128, cfg.HiddenSize),
		A:                q4Zero(32, cfg.HiddenSize),
		B:                q4Zero(32, cfg.HiddenSize),
		Output:           q4Zero(cfg.HiddenSize, 32*128),
		Convolution:      make([]float32, 4*qkvRows),
		DecayLog:         make([]float32, 32),
		TimeBias:         make([]float32, 32),
		Norm:             make([]float32, 128),
	}); err != nil {
		t.Fatalf("LoadDeltaNetPrefillLayer: %v", err)
	}

	const vocabRows = 248320
	vCodes := make([]byte, vocabRows*cfg.HiddenSize/2)
	vRng := rand.New(rand.NewSource(123))
	_, _ = vRng.Read(vCodes)
	vScales := make([]float32, vocabRows*(cfg.HiddenSize/64))
	for i := range vScales {
		vScales[i] = 0.01
	}
	if err := m.LoadQ4VocabHead(vocabRows, cfg.HiddenSize, vCodes, vScales); err != nil {
		t.Fatalf("LoadQ4VocabHead: %v", err)
	}

	// Test raw hidden output parity by stripping SelectorHiddenProj on first check,
	// OR compare GPU SelectorHiddenProj directly against CPU HiddenProj @ wantPred!
	if err := m.LoadRecurrentMoEDFlash(bundle.Weights); err != nil {
		t.Fatalf("LoadRecurrentMoEDFlash: %v", err)
	}
	raw, err := m.StartZeroDeltaNetDecode([]int{0})
	if err != nil {
		t.Fatalf("StartZeroDeltaNetDecode: %v", err)
	}
	defer raw.Close()
	dfSess := raw.(backend.RecurrentMoEDFlashSession)
	if ok, err := dfSess.StartResidentDFlash(); err != nil || !ok {
		t.Fatalf("StartResidentDFlash: ok=%v err=%v", ok, err)
	}

	rng := rand.New(rand.NewSource(42))
	anchor := make([]float32, cfg.HiddenSize)
	mask := make([]float32, cfg.HiddenSize)
	for i := range cfg.HiddenSize {
		anchor[i] = float32(rng.NormFloat64()) * 0.25
		mask[i] = float32(rng.NormFloat64()) * 0.25
	}
	blk := make([]float32, 8*cfg.HiddenSize)
	copy(blk[:cfg.HiddenSize], anchor)
	for s := 1; s < 8; s++ {
		copy(blk[s*cfg.HiddenSize:], mask)
	}
	wantFull, err := cpu.ForwardBlock(blk, 0, 8)
	if err != nil {
		t.Fatalf("cpu.ForwardBlock: %v", err)
	}
	wantPred := wantFull[cfg.HiddenSize:]
	// Project CPU wantPred through Selector.HiddenProj to match CUDA GPU-side SelectorHiddenProj.
	wantProj := make([]float32, 7*cfg.SelectorRank)
	for s := range 7 {
		dflashMatVec(wantProj[s*cfg.SelectorRank:(s+1)*cfg.SelectorRank], bundle.Weights.SelectorHiddenProj, wantPred[s*cfg.HiddenSize:(s+1)*cfg.HiddenSize])
	}

	_, _, gotProj, err := dfSess.DraftResidentDFlash(anchor, mask, 7)
	if err != nil {
		t.Fatalf("DraftResidentDFlash: %v", err)
	}
	if len(gotProj) != len(wantProj) {
		t.Fatalf("gotProj len=%d want %d", len(gotProj), len(wantProj))
	}
	var diffSq, refSq float64
	for i := range wantProj {
		d := float64(gotProj[i] - wantProj[i])
		diffSq += d * d
		refSq += float64(wantProj[i]) * float64(wantProj[i])
	}
	rel := math.Sqrt(diffSq / max(1e-12, refSq))
	t.Logf("REAL RadixArk 395M DFlash2 CUDA BF16 vs CPU (0-ctx, 8-tok, GPU SelectorProj): relDiff=%.4e", rel)
	if rel > 2e-3 {
		t.Fatalf("CUDA DFlash2 MISMATCH! relDiff=%.4e > 2e-3", rel)
	}

	// Verify latency with CUDA Graphs enabled on block=6 and block=8.
	for _, count := range []int{5, 7} {
		for range 5 {
			if _, _, _, err := dfSess.DraftResidentDFlash(anchor, mask, count); err != nil {
				t.Fatalf("warmup(count=%d): %v", count, err)
			}
		}
		t0 := time.Now()
		const iters = 20
		for range iters {
			if _, _, _, err := dfSess.DraftResidentDFlash(anchor, mask, count); err != nil {
				t.Fatalf("bench(count=%d): %v", count, err)
			}
		}
		ms := float64(time.Since(t0).Microseconds()) / (1000.0 * iters)
		t.Logf("REAL RadixArk 395M DFlash2 CUDA BF16 + Graph (block=%d, full 248320-vocab + TopK16-TC8 + GPU SelectorProj): %.2f ms/round", count+1, ms)
	}
}

func TestRecurrentMoECUDARealDFlash2Modes(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	dir := os.Getenv("EOS_TEST_DFLASH2_DIR")
	if dir == "" {
		t.Skip("set EOS_TEST_DFLASH2_DIR to a RadixArk DFlash2 checkpoint")
	}
	for _, mode := range []string{"q4mlp", "q4", "nvfp4mlp", "nvfp4q4", "nvfp4"} {
		t.Run(mode, func(t *testing.T) {
			bundle, err := LoadRecurrentMoEDFlashDirMode(dir, mode)
			if err != nil {
				t.Fatalf("LoadRecurrentMoEDFlashDirMode(%s): %v", mode, err)
			}
			cfg := bundle.Weights.Config
			cpu := NewRecurrentMoEDFlashCPU(bundle.Weights)
			spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
			m, err := cuda.NewResidentExperts(context.Background(), 0, cfg.HiddenSize, 128, 2, 40, 4, backend.ExpertTQ3,
				spec, func(layer int, down bool) ([]byte, error) {
					rows, cols := 256, cfg.HiddenSize
					if down {
						rows, cols = cfg.HiddenSize, 128
					}
					return make([]byte, 4*backend.ExpertTQ3.MatrixBytes(rows, cols)), nil
				}, 1)
			if err != nil {
				t.Fatalf("NewResidentExperts: %v", err)
			}
			defer m.Close()
			if err := m.EnableTQ3Prefill(64); err != nil {
				t.Fatalf("EnableTQ3Prefill: %v", err)
			}
			if err := m.EnableRoutedDecodeGraph(); err != nil {
				t.Fatalf("EnableRoutedDecodeGraph: %v", err)
			}
			q4Zero := func(rows, cols int) backend.Q4Projection {
				return backend.Q4Projection{Rows: rows, Cols: cols, Codes: make([]byte, rows*(cols/2)), Scales: make([]float32, rows*(cols/64))}
			}
			qkvRows := (2*16 + 32) * 128
			if err := m.LoadDeltaNetPrefillLayer(0, backend.DeltaNetPrefillWeights{
				KeyHeads: 16, ValueHeads: 32, KeyWidth: 128, ValueWidth: 128, ConvolutionWidth: 4, Epsilon: 1e-6,
				QKV: q4Zero(qkvRows, cfg.HiddenSize), Z: q4Zero(32*128, cfg.HiddenSize),
				A: q4Zero(32, cfg.HiddenSize), B: q4Zero(32, cfg.HiddenSize), Output: q4Zero(cfg.HiddenSize, 32*128),
				Convolution: make([]float32, 4*qkvRows), DecayLog: make([]float32, 32), TimeBias: make([]float32, 32), Norm: make([]float32, 128),
			}); err != nil {
				t.Fatalf("LoadDeltaNetPrefillLayer: %v", err)
			}
			const vocabRows = 248320
			vCodes := make([]byte, vocabRows*cfg.HiddenSize/2)
			vScales := make([]float32, vocabRows*(cfg.HiddenSize/64))
			for i := range vScales {
				vScales[i] = 0.01
			}
			if err := m.LoadQ4VocabHead(vocabRows, cfg.HiddenSize, vCodes, vScales); err != nil {
				t.Fatalf("LoadQ4VocabHead: %v", err)
			}
			if err := m.LoadRecurrentMoEDFlash(bundle.Weights); err != nil {
				t.Fatalf("LoadRecurrentMoEDFlash: %v", err)
			}
			raw, err := m.StartZeroDeltaNetDecode([]int{0})
			if err != nil {
				t.Fatalf("StartZeroDeltaNetDecode: %v", err)
			}
			defer raw.Close()
			dfSess := raw.(backend.RecurrentMoEDFlashSession)
			if ok, err := dfSess.StartResidentDFlash(); err != nil || !ok {
				t.Fatalf("StartResidentDFlash: ok=%v err=%v", ok, err)
			}
			rng := rand.New(rand.NewSource(99))
			anchor := make([]float32, cfg.HiddenSize)
			mask := make([]float32, cfg.HiddenSize)
			for i := range cfg.HiddenSize {
				anchor[i] = float32(rng.NormFloat64()) * 0.25
				mask[i] = float32(rng.NormFloat64()) * 0.25
			}
			blk := make([]float32, 8*cfg.HiddenSize)
			copy(blk[:cfg.HiddenSize], anchor)
			for s := 1; s < 8; s++ {
				copy(blk[s*cfg.HiddenSize:], mask)
			}
			wantFull, err := cpu.ForwardBlock(blk, 0, 8)
			if err != nil {
				t.Fatalf("cpu.ForwardBlock: %v", err)
			}
			wantPred := wantFull[cfg.HiddenSize:]
			wantProj := make([]float32, 7*cfg.SelectorRank)
			for s := range 7 {
				dflashMatVec(wantProj[s*cfg.SelectorRank:(s+1)*cfg.SelectorRank], bundle.Weights.SelectorHiddenProj, wantPred[s*cfg.HiddenSize:(s+1)*cfg.HiddenSize])
			}
			_, _, gotProj, err := dfSess.DraftResidentDFlash(anchor, mask, 7)
			if err != nil {
				t.Fatalf("DraftResidentDFlash(%s): %v", mode, err)
			}
			var diffSq, refSq, gotSq, dot float64
			for i := range wantProj {
				g := float64(gotProj[i])
				w := float64(wantProj[i])
				d := g - w
				diffSq += d * d
				refSq += w * w
				gotSq += g * g
				dot += g * w
			}
			rel := math.Sqrt(diffSq / max(1e-12, refSq))
			cos := dot / math.Sqrt(max(1e-12, refSq)*max(1e-12, gotSq))
			t.Logf("REAL RadixArk 395M DFlash2 CUDA %s vs CPU: relDiff=%.4e cos=%.6f", mode, rel, cos)
			maxRel, minCos := 1e-2, 0.9999
			switch mode {
			case "nvfp4q4":
				// Q4 attention DP4A + NVFP4 FC/MLP hardware cvt.rn vs software E2M1 ties diverge across 5 layers.
				maxRel, minCos = 3e-2, 0.9995
			case "nvfp4":
				// Full 5-layer NVFP4 quantizes Q/K/V/O activations before QK-norm + softmax;
				// hardware cvt.rn vs software E2M1 ties diverge ~1 ULP before softmax across 5 layers.
				maxRel, minCos = 6e-2, 0.9985
			}
			if rel > maxRel || cos < minCos {
				t.Fatalf("CUDA DFlash2 %s MISMATCH! relDiff=%.4e (>%.1e) cos=%.6f (<%.4f)", mode, rel, maxRel, cos, minCos)
			}
			for _, count := range []int{5, 7} {
				for range 5 {
					if _, _, _, err := dfSess.DraftResidentDFlash(anchor, mask, count); err != nil {
						t.Fatalf("warmup(%s, count=%d): %v", mode, count, err)
					}
				}
				t0 := time.Now()
				const iters = 20
				for range iters {
					if _, _, _, err := dfSess.DraftResidentDFlash(anchor, mask, count); err != nil {
						t.Fatalf("bench(%s, count=%d): %v", mode, count, err)
					}
				}
				ms := float64(time.Since(t0).Microseconds()) / (1000.0 * iters)
				t.Logf("REAL RadixArk 395M DFlash2 CUDA %s + Graph (block=%d, full 248320-vocab + TopK16-TC8): %.2f ms/round", mode, count+1, ms)
			}
			// Also benchmark Pinned-UVA GPU Selector + Short-Vocab (65536) on NVFP4 / BF16 modes.
			if bundle.Selector != nil {
				sel := bundle.Selector
				if err := m.LoadRecurrentMoEDFlashSelectorCodebooks(sel.VocabSize, sel.Rank, sel.TopK, sel.OutputMult, sel.PredCodebook, sel.SuccCodebook); err != nil {
					t.Fatalf("LoadRecurrentMoEDFlashSelectorCodebooks(%s): %v", mode, err)
				}
				greedSess := raw.(backend.RecurrentMoEDFlashGPUSelectorSession)
				if _, err := greedSess.DraftResidentDFlashGreedy(42, anchor, mask, 7, 0); err != nil {
					t.Fatalf("GPU selector warmup(%s): %v", mode, err)
				}
				tSel := time.Now()
				const selIters = 20
				for range selIters {
					if _, err := greedSess.DraftResidentDFlashGreedy(42, anchor, mask, 7, 0); err != nil {
						t.Fatalf("GPU selector bench(%s): %v", mode, err)
					}
				}
				msFull := float64(time.Since(tSel).Microseconds()) / (1000.0 * selIters)

				shortRows := make([]int32, 65536)
				for i := range shortRows {
					shortRows[i] = int32(i)
				}
				if err := m.EnableDFlashShortVocab(shortRows); err != nil {
					t.Fatalf("EnableDFlashShortVocab(%s): %v", mode, err)
				}
				if _, err := greedSess.DraftResidentDFlashGreedy(42, anchor, mask, 7, 0); err != nil {
					t.Fatalf("shortVocab warmup(%s): %v", mode, err)
				}
				tSV := time.Now()
				for range selIters {
					if _, err := greedSess.DraftResidentDFlashGreedy(42, anchor, mask, 7, 0); err != nil {
						t.Fatalf("shortVocab bench(%s): %v", mode, err)
					}
				}
				msSV := float64(time.Since(tSV).Microseconds()) / (1000.0 * selIters)
				t.Logf("REAL RadixArk 395M DFlash2 CUDA %s + UVA GPUSelector (block=8): full248K=%.2f ms/round, short65K=%.2f ms/round",
					mode, msFull, msSV)
			}
		})
	}
}
