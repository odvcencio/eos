//go:build linux && cgo

package cuda

import (
	"math"
	"math/rand"
	"testing"
)

func TestFastTransformerLoRAColSliceParity(t *testing.T) {
	k := requireFastKernels(t)
	defer k.Close()

	rng := rand.New(rand.NewSource(701))
	rows, fullCols, sliceCols, colOffset := 13, 24, 12, 12
	dstHost := hostRandF32(rng, rows*fullCols, 1.0)
	srcHost := hostRandF32(rng, rows*sliceCols, 1.0)

	wantAdd := append([]float32(nil), dstHost...)
	wantExtract := make([]float32, rows*sliceCols)
	for r := 0; r < rows; r++ {
		for c := 0; c < sliceCols; c++ {
			wantAdd[r*fullCols+colOffset+c] += srcHost[r*sliceCols+c]
		}
	}

	// F32 check
	dDst, err := k.UploadF32(dstHost)
	if err != nil {
		t.Fatalf("UploadF32 dst: %v", err)
	}
	defer k.Free(dDst)
	dSrc, err := k.UploadF32(srcHost)
	if err != nil {
		t.Fatalf("UploadF32 src: %v", err)
	}
	defer k.Free(dSrc)
	dExt, err := k.AllocF32(rows * sliceCols)
	if err != nil {
		t.Fatalf("AllocF32 ext: %v", err)
	}
	defer k.Free(dExt)

	if err := k.AddColSlice2D(0, dDst, dSrc, rows, fullCols, sliceCols, colOffset, false); err != nil {
		t.Fatalf("AddColSlice2D F32: %v", err)
	}
	if err := k.ExtractColSlice2D(0, dDst, dExt, rows, fullCols, sliceCols, colOffset, false); err != nil {
		t.Fatalf("ExtractColSlice2D F32: %v", err)
	}
	if err := k.Sync(); err != nil {
		t.Fatalf("Sync F32: %v", err)
	}
	gotAdd := make([]float32, rows*fullCols)
	gotExt := make([]float32, rows*sliceCols)
	_ = k.DownloadF32(gotAdd, dDst)
	_ = k.DownloadF32(gotExt, dExt)
	for r := 0; r < rows; r++ {
		for c := 0; c < sliceCols; c++ {
			wantExtract[r*sliceCols+c] = wantAdd[r*fullCols+colOffset+c]
		}
	}
	assertMaxAbsRel(t, "AddColSlice2D_F32", gotAdd, wantAdd, 1e-6, 1e-6)
	assertMaxAbsRel(t, "ExtractColSlice2D_F32", gotExt, wantExtract, 0, 0)

	// BF16 check
	dDstBF16 := uploadAsBF16(t, k, dstHost)
	defer k.Free(dDstBF16)
	dSrcBF16 := uploadAsBF16(t, k, srcHost)
	defer k.Free(dSrcBF16)
	dExtBF16, err := k.AllocBF16(rows * sliceCols)
	if err != nil {
		t.Fatalf("AllocBF16 ext: %v", err)
	}
	defer k.Free(dExtBF16)

	if err := k.AddColSlice2D(0, dDstBF16, dSrcBF16, rows, fullCols, sliceCols, colOffset, true); err != nil {
		t.Fatalf("AddColSlice2D BF16: %v", err)
	}
	if err := k.ExtractColSlice2D(0, dDstBF16, dExtBF16, rows, fullCols, sliceCols, colOffset, true); err != nil {
		t.Fatalf("ExtractColSlice2D BF16: %v", err)
	}
	if err := k.Sync(); err != nil {
		t.Fatalf("Sync BF16: %v", err)
	}
	gotAddBF16 := downloadFromBF16(t, k, dDstBF16, rows*fullCols)
	gotExtBF16 := downloadFromBF16(t, k, dExtBF16, rows*sliceCols)

	dstR := hostRoundBF16(dstHost)
	srcR := hostRoundBF16(srcHost)
	wantAddBF16 := append([]float32(nil), dstR...)
	for r := 0; r < rows; r++ {
		for c := 0; c < sliceCols; c++ {
			idx := r*fullCols + colOffset + c
			wantAddBF16[idx] = hostBF16BitsToF32(hostF32ToBF16Bits(dstR[idx] + srcR[r*sliceCols+c]))
		}
	}
	wantExtBF16 := make([]float32, rows*sliceCols)
	for r := 0; r < rows; r++ {
		for c := 0; c < sliceCols; c++ {
			wantExtBF16[r*sliceCols+c] = wantAddBF16[r*fullCols+colOffset+c]
		}
	}
	assertMaxAbsRel(t, "AddColSlice2D_BF16", gotAddBF16, wantAddBF16, 1e-6, 1e-6)
	assertMaxAbsRel(t, "ExtractColSlice2D_BF16", gotExtBF16, wantExtBF16, 0, 0)
}

func TestFastTransformerLoRA_GradCheck(t *testing.T) {
	cases := []struct {
		name    string
		targets string
		probes  []string
	}{
		{
			name:    "Slim_Looped3_SWA_SwiGLU_Ckpt",
			targets: "slim",
			probes: []string{
				"layer.0.q_proj.lora_A", "layer.0.q_proj.lora_B",
				"layer.1.q_proj.lora_A", "layer.1.q_proj.lora_B",
				"layer.1.v_proj.lora_A", "layer.1.v_proj.lora_B",
				"layer.1.o_proj.lora_A", "layer.1.o_proj.lora_B",
				"layer.1.down_proj.lora_A", "layer.1.down_proj.lora_B",
				"layer.2.v_proj.lora_A", "layer.2.down_proj.lora_B",
				"layer.3.o_proj.lora_A", "layer.3.down_proj.lora_B",
			},
		},
		{
			name:    "All_Looped3_SWA_SwiGLU_Ckpt",
			targets: "all",
			probes: []string{
				"layer.0.q_proj.lora_A", "layer.0.gate_proj.lora_B",
				"layer.1.k_proj.lora_A", "layer.1.k_proj.lora_B",
				"layer.1.v_proj.lora_A", "layer.1.o_proj.lora_B",
				"layer.1.gate_proj.lora_A", "layer.1.gate_proj.lora_B",
				"layer.1.up_proj.lora_A", "layer.1.up_proj.lora_B",
				"layer.1.down_proj.lora_A", "layer.1.down_proj.lora_B",
				"layer.2.gate_proj.lora_A", "layer.2.up_proj.lora_B",
				"layer.3.up_proj.lora_A", "layer.3.down_proj.lora_B",
			},
		},
	}

	B, T := 2, 6
	tokens := []int32{1, 5, 12, 3, 9, 2, 7, 15, 4, 8, 11, 6}
	targets := []int32{5, 12, 3, 9, 2, -1, 15, 4, 8, 11, 6, 1}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfgF32 := FastTransformerConfig{
				VocabSize: 32, MaxSeqLen: 8, MaxBatchSize: 2, ModelDim: 16, FFNDim: 32,
				NumLayers: 4, LoopStart: 1, LoopEnd: 3, LoopPasses: 3,
				SlidingWindowSize: 3, GlobalLayerStride: 2,
				NumQHeads: 4, NumKVHeads: 2,
				Causal: true, UseRMSNorm: true, UseSwiGLU: true, UseBF16: false,
				ActivationCheckpointing: true, TieEmbeddings: true, VocabChunkSize: 13,
				LoRARank: 4, LoRAAlpha: 8, LoRATargets: tc.targets,
			}
			eng := requireFastEngine(t, cfgF32)
			defer eng.Close()
			eng.pedanticF32 = true

			// Scale base weights and initialize non-zero lora_A + lora_B so all LoRA grads are active.
			baseP, err := eng.ReadMasterParams()
			if err != nil {
				t.Fatalf("ReadMasterParams: %v", err)
			}
			for i := range baseP {
				baseP[i] *= 3.0
			}
			if err := eng.WriteMasterParams(baseP); err != nil {
				t.Fatalf("WriteMasterParams: %v", err)
			}

			rng := rand.New(rand.NewSource(901))
			loraWeights, err := eng.ExportLoRAF32()
			if err != nil {
				t.Fatalf("ExportLoRAF32: %v", err)
			}
			for name, w := range loraWeights {
				for i := range w {
					w[i] = (rng.Float32()*2 - 1) * 0.25
				}
				loraWeights[name] = w
			}
			if err := eng.LoadLoRAF32(loraWeights); err != nil {
				t.Fatalf("LoadLoRAF32: %v", err)
			}

			if _, err := eng.ComputeGradients(tokens, targets, B, T); err != nil {
				t.Fatalf("ComputeGradients F32: %v", err)
			}
			grads, err := eng.readLoRAGradSlab()
			if err != nil {
				t.Fatalf("readLoRAGradSlab: %v", err)
			}
			loraParams, err := eng.readLoRAMasterParams()
			if err != nil {
				t.Fatalf("readLoRAMasterParams: %v", err)
			}

			eps := float32(3e-3)
			maxRelLarge := 0.0
			checkedLarge := 0
			for _, pname := range tc.probes {
				off, sz, ok := eng.loraParamOffset(pname)
				if !ok || sz == 0 {
					t.Fatalf("missing LoRA param %q", pname)
				}
				// Pick the element with largest |analytic| gradient to avoid FP32 loss ULP noise on near-zero entries.
				idx := off
				bestAbs := -1.0
				for k := 0; k < sz; k++ {
					a := math.Abs(float64(grads[off+k]))
					if a > bestAbs {
						bestAbs = a
						idx = off + k
					}
				}
				orig := loraParams[idx]

				loraParams[idx] = orig + eps
				_ = eng.writeLoRAMasterParams(loraParams)
				lPlus, err := eng.ComputeGradients(tokens, targets, B, T)
				if err != nil {
					t.Fatalf("lPlus: %v", err)
				}

				loraParams[idx] = orig - eps
				_ = eng.writeLoRAMasterParams(loraParams)
				lMinus, err := eng.ComputeGradients(tokens, targets, B, T)
				if err != nil {
					t.Fatalf("lMinus: %v", err)
				}

				loraParams[idx] = orig
				fd := float64(lPlus-lMinus) / float64(2*eps)
				analytic := float64(grads[idx])
				absErr := math.Abs(fd - analytic)
				rel := absErr / math.Max(math.Abs(fd), math.Abs(analytic))
				if math.Abs(analytic) >= 5e-2 {
					checkedLarge++
					if rel > maxRelLarge {
						maxRelLarge = rel
					}
					if rel >= 2e-3 {
						t.Fatalf("%s[%d] FD mismatch: analytic=%.6f fd=%.6f abs=%.2e rel=%.2e", pname, idx-off, analytic, fd, absErr, rel)
					}
				} else if absErr > 5e-4 {
					t.Fatalf("%s[%d] small-grad FD mismatch: analytic=%.6f fd=%.6f abs=%.2e", pname, idx-off, analytic, fd, absErr)
				}
				t.Logf("%s[%d]: analytic=%.6f fd=%.6f rel=%.2e", pname, idx-off, analytic, fd, rel)
			}
			_ = eng.writeLoRAMasterParams(loraParams)
			if checkedLarge == 0 {
				t.Fatalf("expected at least one probe with |g| >= 5e-2")
			}
			t.Logf("%s F32 FD maxRel(|g|>=5e-2)=%.2e (%d probes)", tc.name, maxRelLarge, checkedLarge)

			// BF16 parity against F32 (using unscaled pretrained-like base and small LoRA weights
			// so 8 looped SwiGLU layers do not amplify BF16 quantization drift).
			cfgBF16 := cfgF32
			cfgBF16.UseBF16 = true
			engBF16 := requireFastEngine(t, cfgBF16)
			defer engBF16.Close()

			smallLoRA := make(map[string][]float32, len(loraWeights))
			for k, w := range loraWeights {
				cp := make([]float32, len(w))
				for i, v := range w {
					cp[i] = v * 0.2
				}
				smallLoRA[k] = hostRoundBF16(cp)
			}
			if err := engBF16.LoadLoRAF32(smallLoRA); err != nil {
				t.Fatalf("engBF16 LoadLoRAF32: %v", err)
			}

			baseWRounded, err := engBF16.ExportWeightsF32()
			if err != nil {
				t.Fatalf("engBF16 ExportWeightsF32: %v", err)
			}
			if err := eng.LoadWeightsF32(baseWRounded); err != nil {
				t.Fatalf("eng LoadWeightsF32 rounded: %v", err)
			}
			if err := eng.LoadLoRAF32(smallLoRA); err != nil {
				t.Fatalf("eng LoadLoRAF32 rounded: %v", err)
			}

			lossF32, err := eng.ComputeGradients(tokens, targets, B, T)
			if err != nil {
				t.Fatalf("ComputeGradients F32 rounded: %v", err)
			}
			lossBF16, err := engBF16.ComputeGradients(tokens, targets, B, T)
			if err != nil {
				t.Fatalf("ComputeGradients BF16: %v", err)
			}
			lossRel := math.Abs(float64(lossF32-lossBF16)) / math.Max(math.Abs(float64(lossF32)), 1e-4)
			if lossRel > 1e-2 {
				t.Fatalf("BF16 vs F32 loss mismatch: bf16=%.6f f32=%.6f rel=%.2e", lossBF16, lossF32, lossRel)
			}

			gF32, _ := eng.readLoRAGradSlab()
			gBF16, _ := engBF16.readLoRAGradSlab()
			maxAbs, maxRel := assertMaxAbsRel(t, tc.name+"_BF16VsF32_LoRAGrad", gBF16, gF32, 2e-2, 5e-2)
			t.Logf("%s BF16 vs F32 parity: lossF32=%.5f lossBF16=%.5f lossRel=%.2e maxAbs=%.2e maxRel=%.2e",
				tc.name, lossF32, lossBF16, lossRel, maxAbs, maxRel)
		})
	}
}

func TestFastTransformerLoRA_FrozenBaseAndConvergence(t *testing.T) {
	cfg := FastTransformerConfig{
		VocabSize: 48, MaxSeqLen: 16, MaxBatchSize: 2, ModelDim: 32, FFNDim: 64,
		NumLayers: 3, LoopStart: 1, LoopEnd: 2, LoopPasses: 2,
		SlidingWindowSize: 6, GlobalLayerStride: 2,
		NumQHeads: 4, NumKVHeads: 2,
		Causal: true, UseRMSNorm: true, UseSwiGLU: true, UseBF16: false,
		ActivationCheckpointing: true, UseCUDAGraph: true, TieEmbeddings: true,
		LearningRate: 1e-2, WeightDecay: 0.0, MaxGradNorm: 1.0,
		LoRARank: 4, LoRAAlpha: 8, LoRATargets: "all",
	}
	eng := requireFastEngine(t, cfg)
	defer eng.Close()

	// Scale frozen base embeddings/norms to pretrained magnitude (std ~ 1/sqrt(D)) so
	// frozen lm_head logits span [-5, +5] after RMSNorm rather than being capped at ~0.6.
	origBase, err := eng.ExportWeightsF32()
	if err != nil {
		t.Fatalf("ExportWeightsF32 initial: %v", err)
	}
	for i := range origBase["tok_embed"] {
		origBase["tok_embed"][i] *= 8.0
	}
	for i := range origBase["final_norm_w"] {
		origBase["final_norm_w"][i] *= 2.0
	}
	if err := eng.LoadWeightsF32(origBase); err != nil {
		t.Fatalf("LoadWeightsF32: %v", err)
	}
	reexported, err := eng.ExportWeightsF32()
	if err != nil {
		t.Fatalf("ExportWeightsF32 roundtrip: %v", err)
	}
	for name, want := range origBase {
		assertMaxAbsRel(t, "BaseRoundtrip_"+name, reexported[name], want, 0, 0)
	}

	B, T := 2, 12
	tokens := make([]int32, B*T)
	targets := make([]int32, B*T)
	for i := range tokens {
		tokens[i] = int32((i * 5) % 24)
		targets[i] = int32((i*5 + 1) % 24)
	}

	var firstLoss, lastLoss float32
	for step := 1; step <= 25; step++ {
		res, err := eng.TrainStep(tokens, targets, B, T)
		if err != nil {
			t.Fatalf("TrainStep %d: %v", step, err)
		}
		if step >= 2 && !res.GraphReplay {
			t.Fatalf("expected GraphReplay=true on step %d", step)
		}
		if step == 1 {
			firstLoss = res.Loss
		}
		lastLoss = res.Loss
	}
	if lastLoss >= firstLoss*0.5 {
		t.Fatalf("expected strong LoRA convergence over 25 steps: first=%.4f last=%.4f", firstLoss, lastLoss)
	}

	// Base weights must remain bit-identically frozen after 25 LoRA steps.
	afterTrainBase, err := eng.ExportWeightsF32()
	if err != nil {
		t.Fatalf("ExportWeightsF32 after train: %v", err)
	}
	for name, want := range origBase {
		assertMaxAbsRel(t, "FrozenBase_"+name, afterTrainBase[name], want, 0, 0)
	}

	// ExportLoRAF32 -> LoadLoRAF32 roundtrip.
	trainedLoRA, err := eng.ExportLoRAF32()
	if err != nil {
		t.Fatalf("ExportLoRAF32: %v", err)
	}
	if err := eng.ResetLoRA(42); err != nil {
		t.Fatalf("ResetLoRA: %v", err)
	}
	// After ResetLoRA (lora_B == 0), initial forward/loss matches exact initial base loss.
	resetLoss, err := eng.ComputeGradients(tokens, targets, B, T)
	if err != nil {
		t.Fatalf("ComputeGradients after ResetLoRA: %v", err)
	}
	if math.Abs(float64(resetLoss-firstLoss)) > 1e-5 {
		t.Fatalf("ResetLoRA loss mismatch: got=%.6f want initial=%.6f", resetLoss, firstLoss)
	}

	// Verify cached CUDA graph still works cleanly after ResetLoRA (step resets to 1).
	resPostReset, err := eng.TrainStep(tokens, targets, B, T)
	if err != nil {
		t.Fatalf("TrainStep post ResetLoRA: %v", err)
	}
	if resPostReset.Step != 1 {
		t.Fatalf("expected Step=1 after ResetLoRA, got %d", resPostReset.Step)
	}
	if !resPostReset.GraphReplay {
		t.Fatalf("expected cached CUDA graph replay after ResetLoRA")
	}

	// Restore trained LoRA and confirm loss matches low converged regime.
	if err := eng.LoadLoRAF32(trainedLoRA); err != nil {
		t.Fatalf("LoadLoRAF32: %v", err)
	}
	restoredLoss, err := eng.ComputeGradients(tokens, targets, B, T)
	if err != nil {
		t.Fatalf("ComputeGradients restored LoRA: %v", err)
	}
	if restoredLoss >= firstLoss*0.5 {
		t.Fatalf("expected restored LoRA loss < 0.5*firstLoss: restored=%.4f first=%.4f", restoredLoss, firstLoss)
	}
	t.Logf("LoRA converged: step1=%.4f -> step25=%.4f, resetLoss=%.4f, restoredLoss=%.4f",
		firstLoss, lastLoss, resetLoss, restoredLoss)
}

func TestFastTransformerLoRA_Needle396MVramAndStep(t *testing.T) {
	cfg := FastTransformerConfig{
		VocabSize:               32768,
		MaxBatchSize:            1,
		MaxSeqLen:               256,
		ModelDim:                1280,
		FFNDim:                  3584,
		NumLayers:               20,
		NumQHeads:               20,
		NumKVHeads:              4,
		Causal:                  true,
		UseRMSNorm:              true,
		UseSwiGLU:               true,
		UseBF16:                 true,
		ActivationCheckpointing: true,
		TieEmbeddings:           true,
		LoopStart:               4,
		LoopEnd:                 16,
		LoopPasses:              3,
		SlidingWindowSize:       1024,
		GlobalLayerStride:       4,
		LearningRate:            1e-4,
		LoRARank:                4,
		LoRAAlpha:               8,
		LoRATargets:             "slim",
	}
	eng := requireFastEngine(t, cfg)
	defer eng.Close()

	if got := eng.LoRAParams(); got != 921600 {
		t.Fatalf("LoRAParams()=%d want 921600", got)
	}

	wb, gb, cb, sb := eng.SlabBytes()
	totalBytes := wb + gb + cb + sb
	const limitBytes = int(2.5 * 1024 * 1024 * 1024)
	t.Logf("Eos-Needle-396M LoRA Slabs: weights=%.2f MiB (incl LoRA=%.2f MiB) grads=%.2f MiB ckpts=%.2f MiB scratch=%.2f MiB total=%.2f MiB (%.3f GiB) TotalParams=%d LoRAParams=%d",
		float64(wb)/(1024*1024),
		float64(eng.loraSlabBytes)/(1024*1024),
		float64(gb)/(1024*1024),
		float64(cb)/(1024*1024),
		float64(sb)/(1024*1024),
		float64(totalBytes)/(1024*1024),
		float64(totalBytes)/(1024*1024*1024),
		eng.TotalParams(),
		eng.LoRAParams(),
	)
	if totalBytes >= limitBytes {
		t.Fatalf("SlabBytes total %d bytes (%.3f GiB) exceeded 2.5 GiB limit", totalBytes, float64(totalBytes)/(1024*1024*1024))
	}

	B, T := 1, 256
	tokens := make([]int32, B*T)
	targets := make([]int32, B*T)
	for i := 0; i < T; i++ {
		tokens[i] = int32((i*37 + 1) % 32768)
		targets[i] = int32(((i+1)*37 + 1) % 32768)
	}
	for step := 1; step <= 3; step++ {
		res, err := eng.TrainStep(tokens, targets, B, T)
		if err != nil {
			t.Fatalf("TrainStep %d: %v", step, err)
		}
		if math.IsNaN(float64(res.Loss)) || math.IsInf(float64(res.Loss), 0) || res.Loss <= 0 {
			t.Fatalf("step %d non-finite/invalid loss: %v", step, res.Loss)
		}
		t.Logf("Needle-396M LoRA step %d: loss=%.4f", res.Step, res.Loss)
	}

	loraW, err := eng.ExportLoRAF32()
	if err != nil {
		t.Fatalf("ExportLoRAF32: %v", err)
	}
	if len(loraW) != 20*4*2 {
		t.Fatalf("ExportLoRAF32 tensor count=%d want %d", len(loraW), 20*4*2)
	}
	for name, w := range loraW {
		for i, v := range w {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("ExportLoRAF32[%q][%d] non-finite: %v", name, i, v)
			}
		}
	}
}
