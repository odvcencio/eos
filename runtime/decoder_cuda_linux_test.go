//go:build linux && cgo

package eosruntime

import (
	"testing"
	"time"

	_ "m31labs.dev/eos/runtime/backends/cuda"
)

func TestDecoderCUDA_PrefillDecodeParityAndThroughput(t *testing.T) {
	variants := []struct {
		name   string
		cfg    DecoderConfig
		format WeightQuantFormat
	}{
		{
			name: "standard_llama_gqa_f32",
			cfg: DecoderConfig{
				ModelType:             "llama",
				VocabSize:             128,
				HiddenSize:            64,
				IntermediateSize:      192,
				NumHiddenLayers:       2,
				NumAttentionHeads:     4,
				NumKeyValueHeads:      2,
				HeadDim:               16,
				MaxPositionEmbeddings: 128,
				RMSNormEps:            1e-6,
				RopeTheta:             500000,
			},
			format: WeightFormatF32,
		},
		{
			name: "qwen3_qk_norm_qkv_biases_explicit_headdim",
			cfg: DecoderConfig{
				ModelType:             "qwen3",
				VocabSize:             128,
				HiddenSize:            48,
				IntermediateSize:      128,
				NumHiddenLayers:       2,
				NumAttentionHeads:     4,
				NumKeyValueHeads:      2,
				HeadDim:               16,
				MaxPositionEmbeddings: 128,
				RMSNormEps:            1e-6,
				RopeTheta:             1000000,
				UseQKVBiases:          true,
				UseQKNorm:             true,
			},
			format: WeightFormatF32,
		},
		{
			name: "looped_swa_softcap_q8",
			cfg: DecoderConfig{
				ModelType:             "qwen3",
				VocabSize:             128,
				HiddenSize:            64,
				IntermediateSize:      192,
				NumHiddenLayers:       4,
				NumAttentionHeads:     4,
				NumKeyValueHeads:      2,
				HeadDim:               16,
				MaxPositionEmbeddings: 128,
				RMSNormEps:            1e-6,
				RopeTheta:             1000000,
				UseQKVBiases:          true,
				UseQKNorm:             true,
				LoopStart:             1,
				LoopEnd:               3,
				LoopPasses:            3, // 8 logical layers
				SlidingWindowSize:     4,
				GlobalLayerStride:     3,
				FinalLogitSoftcap:     25.0,
			},
			format: WeightFormatQ8,
		},
		{
			name: "q4_tied_embeddings",
			cfg: DecoderConfig{
				ModelType:             "qwen2",
				VocabSize:             128,
				HiddenSize:            64,
				IntermediateSize:      128,
				NumHiddenLayers:       2,
				NumAttentionHeads:     4,
				NumKeyValueHeads:      2,
				HeadDim:               16,
				MaxPositionEmbeddings: 128,
				RMSNormEps:            1e-6,
				RopeTheta:             1000000,
				UseQKVBiases:          true,
				TieWordEmbeddings:     true,
			},
			format: WeightFormatQ4,
		},
	}

	prompt := []int32{3, 17, 42, 8, 29, 11, 63, 5, 99, 14}
	followUps := []int32{7, 22, 51, 88}

	for _, tc := range variants {
		t.Run(tc.name, func(t *testing.T) {
			model := buildSyntheticDecoderModel(t, tc.cfg, 1337, tc.format)
			if got := model.BackendName(); got != "cpu" {
				t.Fatalf("initial BackendName = %q, want cpu", got)
			}

			cpuCache, err := model.NewKVCache(KVCacheModeDense, 0, 64)
			if err != nil {
				t.Fatalf("cpu NewKVCache: %v", err)
			}
			defer cpuCache.Close()

			cpuPrefill, err := model.Prefill(prompt, cpuCache)
			if err != nil {
				t.Fatalf("cpu Prefill: %v", err)
			}
			cpuSteps := make([][]float32, len(followUps))
			for i, tok := range followUps {
				cpuSteps[i], err = model.DecodeStep(tok, cpuCache)
				if err != nil {
					t.Fatalf("cpu DecodeStep[%d]: %v", i, err)
				}
			}

			if err := model.EnableCUDA(); err != nil {
				t.Fatalf("EnableCUDA: %v", err)
			}
			defer model.Close()
			if got := model.BackendName(); got != "cuda" {
				t.Fatalf("BackendName after EnableCUDA = %q, want cuda", got)
			}

			gpuCache, err := model.NewKVCache(KVCacheModeDense, 0, 64)
			if err != nil {
				t.Fatalf("gpu NewKVCache: %v", err)
			}
			defer gpuCache.Close()

			gpuPrefill, err := model.Prefill(prompt, gpuCache)
			if err != nil {
				t.Fatalf("gpu Prefill: %v", err)
			}
			if cos := cosineSimF32(gpuPrefill, cpuPrefill); cos <= 0.9999 {
				t.Fatalf("prefill GPU vs CPU cosine = %.6f, want > 0.9999", cos)
			}

			for i, tok := range followUps {
				gpuStep, err := model.DecodeStep(tok, gpuCache)
				if err != nil {
					t.Fatalf("gpu DecodeStep[%d]: %v", i, err)
				}
				if cos := cosineSimF32(gpuStep, cpuSteps[i]); cos <= 0.9999 {
					t.Fatalf("decode step %d GPU vs CPU cosine = %.6f, want > 0.9999", i, cos)
				}
			}

			if gpuCache.LiveBytes() == 0 {
				t.Fatalf("expected non-zero gpuCache.LiveBytes()")
			}

			// Verify Generate GPU vs host-only override parity.
			hostOnly := false
			resCPU, err := model.Generate(prompt, GenerateOptions{
				MaxNewTokens: 6,
				Temperature:  0,
				StopTokenIDs: []int32{9999},
				UseCUDA:      &hostOnly,
			})
			if err != nil {
				t.Fatalf("Generate hostOnly: %v", err)
			}
			resGPU, err := model.Generate(prompt, GenerateOptions{
				MaxNewTokens: 6,
				Temperature:  0,
				StopTokenIDs: []int32{9999},
			})
			if err != nil {
				t.Fatalf("Generate CUDA: %v", err)
			}
			if len(resCPU.GeneratedTokens) != len(resGPU.GeneratedTokens) {
				t.Fatalf("Generate token len mismatch: cpu=%v gpu=%v", resCPU.GeneratedTokens, resGPU.GeneratedTokens)
			}
			for i := range resCPU.GeneratedTokens {
				if resCPU.GeneratedTokens[i] != resGPU.GeneratedTokens[i] {
					t.Fatalf("Generate greedy mismatch at %d: cpu=%v gpu=%v", i, resCPU.GeneratedTokens, resGPU.GeneratedTokens)
				}
			}

			// Verify TurboQuant KV cache continues to work cleanly when CUDA is enabled.
			resTQ, err := model.Generate(prompt, GenerateOptions{
				MaxNewTokens:   4,
				Temperature:    0,
				StopTokenIDs:   []int32{9999},
				KVCacheMode:    KVCacheModeTurboQuant,
				TurboQuantBits: 4,
			})
			if err != nil {
				t.Fatalf("Generate TurboQuant with CUDA enabled: %v", err)
			}
			if resTQ.KVCompression <= 1.0 {
				t.Fatalf("expected KVCompression > 1.0 for TurboQuant, got %.2f", resTQ.KVCompression)
			}
		})
	}

	t.Run("throughput_inkling_512d", func(t *testing.T) {
		cfg := DecoderConfig{
			ModelType:             "qwen3",
			VocabSize:             4096,
			HiddenSize:            512,
			IntermediateSize:      1536,
			NumHiddenLayers:       4,
			NumAttentionHeads:     8,
			NumKeyValueHeads:      2,
			HeadDim:               64,
			MaxPositionEmbeddings: 512,
			RMSNormEps:            1e-6,
			RopeTheta:             1000000,
			UseQKNorm:             true,
			LoopStart:             1,
			LoopEnd:               3,
			LoopPasses:            3, // 8 logical layers
			SlidingWindowSize:     32,
			GlobalLayerStride:     4,
			FinalLogitSoftcap:     30.0,
		}
		model := buildSyntheticDecoderModel(t, cfg, 9001, WeightFormatF32)

		prompt := make([]int32, 64)
		for i := range prompt {
			prompt[i] = int32((i*37 + 5) % cfg.VocabSize)
		}

		// CPU timing
		cpuCache, err := model.NewKVCache(KVCacheModeDense, 0, 256)
		if err != nil {
			t.Fatalf("cpu cache: %v", err)
		}
		defer cpuCache.Close()

		t0 := time.Now()
		cpuLogits, err := model.Prefill(prompt, cpuCache)
		if err != nil {
			t.Fatalf("cpu prefill: %v", err)
		}
		cpuPrefillDur := time.Since(t0)

		t1 := time.Now()
		var cpuDecLogits []float32
		for s := 0; s < 16; s++ {
			cpuDecLogits, err = model.DecodeStep(int32((s+10)%cfg.VocabSize), cpuCache)
			if err != nil {
				t.Fatalf("cpu decode: %v", err)
			}
		}
		cpuDecodeDur := time.Since(t1)

		if err := model.EnableCUDA(); err != nil {
			t.Fatalf("EnableCUDA: %v", err)
		}
		defer model.Close()

		gpuCache, err := model.NewKVCache(KVCacheModeDense, 0, 256)
		if err != nil {
			t.Fatalf("gpu cache: %v", err)
		}
		defer gpuCache.Close()

		// Warmup once
		if _, err := model.Prefill(prompt[:4], gpuCache); err != nil {
			t.Fatalf("gpu warmup: %v", err)
		}
		gpuCache.Reset()

		t2 := time.Now()
		gpuLogits, err := model.Prefill(prompt, gpuCache)
		if err != nil {
			t.Fatalf("gpu prefill: %v", err)
		}
		gpuPrefillDur := time.Since(t2)

		if cos := cosineSimF32(gpuLogits, cpuLogits); cos <= 0.9999 {
			t.Fatalf("512d prefill GPU vs CPU cosine = %.6f, want > 0.9999", cos)
		}

		t3 := time.Now()
		var gpuDecLogits []float32
		for s := 0; s < 16; s++ {
			gpuDecLogits, err = model.DecodeStep(int32((s+10)%cfg.VocabSize), gpuCache)
			if err != nil {
				t.Fatalf("gpu decode: %v", err)
			}
		}
		gpuDecodeDur := time.Since(t3)

		if cos := cosineSimF32(gpuDecLogits, cpuDecLogits); cos <= 0.9999 {
			t.Fatalf("512d decode GPU vs CPU cosine = %.6f, want > 0.9999", cos)
		}

		cpuPrefillTPS := float64(len(prompt)) / cpuPrefillDur.Seconds()
		gpuPrefillTPS := float64(len(prompt)) / gpuPrefillDur.Seconds()
		cpuDecodeTPS := 16.0 / cpuDecodeDur.Seconds()
		gpuDecodeTPS := 16.0 / gpuDecodeDur.Seconds()

		t.Logf("Inkling-512d (8 logical layers, Looped+SWA): CPU prefill=%.1f tok/s decode=%.1f tok/s | CUDA prefill=%.1f tok/s decode=%.1f tok/s",
			cpuPrefillTPS, cpuDecodeTPS, gpuPrefillTPS, gpuDecodeTPS)

		// Also measure steady-state 64-token CUDA decode throughput.
		t4 := time.Now()
		for s := 0; s < 64; s++ {
			if _, err := model.DecodeStep(int32((s+100)%cfg.VocabSize), gpuCache); err != nil {
				t.Fatalf("gpu decode 64: %v", err)
			}
		}
		gpuDecode64TPS := 64.0 / time.Since(t4).Seconds()
		t.Logf("CUDA steady 64-token decode: %.1f tok/s", gpuDecode64TPS)
	})
}

func TestDecoderCUDA_QuantizedQ8AndQ4VRAMAndParity(t *testing.T) {
	cfg := DecoderConfig{
		ModelType:             "qwen3",
		VocabSize:             512,
		HiddenSize:            256,
		IntermediateSize:      768,
		NumHiddenLayers:       4,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               64,
		MaxPositionEmbeddings: 256,
		RMSNormEps:            1e-6,
		RopeTheta:             1000000,
		UseQKVBiases:          true,
		UseQKNorm:             true,
	}

	f32Model := buildSyntheticDecoderModel(t, cfg, 4242, WeightFormatF32)
	q8Model := buildSyntheticDecoderModel(t, cfg, 4242, WeightFormatQ8)
	q4Model := buildSyntheticDecoderModel(t, cfg, 4242, WeightFormatQ4)

	if got := f32Model.WeightVRAMBytes(); got != 0 {
		t.Fatalf("expected initial WeightVRAMBytes == 0, got %d", got)
	}

	if err := f32Model.EnableCUDA(); err != nil {
		t.Fatalf("f32 EnableCUDA: %v", err)
	}
	defer f32Model.Close()
	if err := q8Model.EnableCUDA(); err != nil {
		t.Fatalf("q8 EnableCUDA: %v", err)
	}
	defer q8Model.Close()
	if err := q4Model.EnableCUDA(); err != nil {
		t.Fatalf("q4 EnableCUDA: %v", err)
	}
	defer q4Model.Close()

	f32VRAM := f32Model.WeightVRAMBytes()
	q8VRAM := q8Model.WeightVRAMBytes()
	q4VRAM := q4Model.WeightVRAMBytes()
	if f32VRAM == 0 {
		t.Fatalf("expected non-zero f32 WeightVRAMBytes")
	}
	if q4VRAM >= f32VRAM/4 {
		t.Fatalf("q4 WeightVRAMBytes = %d, want < f32/4 (%d)", q4VRAM, f32VRAM/4)
	}
	if q8VRAM >= f32VRAM/3 {
		t.Fatalf("q8 WeightVRAMBytes = %d, want < f32/3 (%d)", q8VRAM, f32VRAM/3)
	}
	t.Logf("WeightVRAMBytes: F32=%.2f MB | Q8=%.2f MB (%.2fx smaller) | Q4=%.2f MB (%.2fx smaller)",
		float64(f32VRAM)/(1024*1024),
		float64(q8VRAM)/(1024*1024), float64(f32VRAM)/float64(q8VRAM),
		float64(q4VRAM)/(1024*1024), float64(f32VRAM)/float64(q4VRAM))

	prompt := []int32{5, 42, 117, 255, 19, 301, 411, 88, 12, 64, 199, 500, 7, 33, 91, 204}
	const decodeSteps = 16

	measureModel := func(label string, m *DecoderModel) {
		t.Helper()
		hostOnly := false
		cpuCache, err := m.NewKVCache(KVCacheModeDense, 0, 128)
		if err != nil {
			t.Fatalf("%s cpu cache: %v", label, err)
		}
		defer cpuCache.Close()

		// Compare CPU vs CUDA logits using the model's forward paths directly.
		cpuLogits, err := m.prefillCPU(prompt, cpuCache)
		if err != nil {
			t.Fatalf("%s cpu prefill: %v", label, err)
		}
		cpuSteps := make([][]float32, decodeSteps)
		for s := 0; s < decodeSteps; s++ {
			tok := int32((s*29 + 13) % cfg.VocabSize)
			cpuSteps[s], err = m.forwardToken(tok, cpuCache, true)
			if err != nil {
				t.Fatalf("%s cpu decode[%d]: %v", label, s, err)
			}
		}

		gpuCache, err := m.NewKVCache(KVCacheModeDense, 0, 128)
		if err != nil {
			t.Fatalf("%s gpu cache: %v", label, err)
		}
		defer gpuCache.Close()

		gpuLogits, err := m.Prefill(prompt, gpuCache)
		if err != nil {
			t.Fatalf("%s gpu prefill: %v", label, err)
		}
		minCos := cosineSimF32(gpuLogits, cpuLogits)
		if minCos <= 0.9999 {
			t.Fatalf("%s prefill GPU vs CPU cosine = %.6f, want > 0.9999", label, minCos)
		}

		for s := 0; s < decodeSteps; s++ {
			tok := int32((s*29 + 13) % cfg.VocabSize)
			stepLogits, err := m.DecodeStep(tok, gpuCache)
			if err != nil {
				t.Fatalf("%s gpu decode[%d]: %v", label, s, err)
			}
			cos := cosineSimF32(stepLogits, cpuSteps[s])
			if cos < minCos {
				minCos = cos
			}
			if cos <= 0.9999 {
				t.Fatalf("%s decode[%d] GPU vs CPU cosine = %.6f, want > 0.9999", label, s, cos)
			}
		}

		// Also check Generate greedy parity against host-only.
		resCPU, err := m.Generate(prompt, GenerateOptions{
			MaxNewTokens: 6,
			Temperature:  0,
			StopTokenIDs: []int32{9999},
			UseCUDA:      &hostOnly,
		})
		if err != nil {
			t.Fatalf("%s Generate CPU: %v", label, err)
		}
		resGPU, err := m.Generate(prompt, GenerateOptions{
			MaxNewTokens: 6,
			Temperature:  0,
			StopTokenIDs: []int32{9999},
		})
		if err != nil {
			t.Fatalf("%s Generate CUDA: %v", label, err)
		}
		for i := range resCPU.GeneratedTokens {
			if resCPU.GeneratedTokens[i] != resGPU.GeneratedTokens[i] {
				t.Fatalf("%s greedy token mismatch at %d: cpu=%v gpu=%v", label, i, resCPU.GeneratedTokens, resGPU.GeneratedTokens)
			}
		}

		// Measure steady-state single-token decode tok/s.
		gpuCache.Reset()
		if _, err := m.Prefill(prompt, gpuCache); err != nil {
			t.Fatalf("%s bench prefill: %v", label, err)
		}
		const benchSteps = 64
		tStart := time.Now()
		for s := 0; s < benchSteps; s++ {
			if _, err := m.DecodeStep(int32((s+7)%cfg.VocabSize), gpuCache); err != nil {
				t.Fatalf("%s bench decode[%d]: %v", label, s, err)
			}
		}
		tps := float64(benchSteps) / time.Since(tStart).Seconds()
		t.Logf("%s: min_cos=%.6f decode=%.1f tok/s", label, minCos, tps)
	}

	measureModel("f32", f32Model)
	measureModel("q8", q8Model)
	measureModel("q4", q4Model)

	// Verify tied embeddings in Q4 share the quantized GPU buffer with zero duplication.
	tiedCfg := cfg
	tiedCfg.TieWordEmbeddings = true
	tiedQ4 := buildSyntheticDecoderModel(t, tiedCfg, 4242, WeightFormatQ4)
	if err := tiedQ4.EnableCUDA(); err != nil {
		t.Fatalf("tiedQ4 EnableCUDA: %v", err)
	}
	tiedVRAM := tiedQ4.WeightVRAMBytes()
	if tiedVRAM >= q4VRAM {
		t.Fatalf("expected tied Q4 VRAM (%d) < untied Q4 VRAM (%d)", tiedVRAM, q4VRAM)
	}
	measureModel("q4_tied", tiedQ4)
	tiedQ4.Close()
	if got := tiedQ4.WeightVRAMBytes(); got != 0 {
		t.Fatalf("expected WeightVRAMBytes == 0 after Close, got %d", got)
	}
}
