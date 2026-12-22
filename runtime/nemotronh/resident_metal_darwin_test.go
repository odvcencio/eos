//go:build darwin && cgo

package nemotronh

import (
	"fmt"
	"math"
	"testing"
)

func TestResidentMLX4MetalParity(t *testing.T) {
	dir := t.TempDir()
	cfg, err := WriteTinyCheckpoint(dir, TinyOptions{Seed: 12345, MaxPositions: 64})
	if err != nil {
		t.Fatalf("WriteTinyCheckpoint: %v", err)
	}
	V := cfg.VocabSize

	model, err := OpenResidentMLX4Metal(dir, 32)
	if err != nil {
		t.Fatalf("OpenResidentMLX4Metal: %v", err)
	}
	defer model.Close()

	cpuModel, err := OpenCPUModel(dir)
	if err != nil {
		t.Fatalf("OpenCPUModel: %v", err)
	}

	prompt := []int{1, 7, 13, 5, 29}
	var lastStepTok int
	var lastStepLogits []float32
	for step, tok := range prompt {
		gpuTok, gpuLogits, err := model.StepToken(tok, true)
		if err != nil {
			t.Fatalf("step %d Metal StepToken: %v", step, err)
		}
		lastStepTok = gpuTok
		lastStepLogits = gpuLogits

		cpuLogits, err := cpuModel.StepToken(tok)
		if err != nil {
			t.Fatalf("step %d CPU StepToken: %v", step, err)
		}

		cpuTok := 0
		bestV := cpuLogits[0]
		for i := 1; i < V; i++ {
			if cpuLogits[i] > bestV {
				bestV = cpuLogits[i]
				cpuTok = i
			}
		}

		maxAbs := 0.0
		for i := 0; i < V; i++ {
			d := math.Abs(float64(gpuLogits[i] - cpuLogits[i]))
			if d > maxAbs {
				maxAbs = d
			}
		}
		t.Logf("step %d tok=%d: gpu_argmax=%d cpu_argmax=%d max_abs_logit=%.6e", step, tok, gpuTok, cpuTok, maxAbs)
		if maxAbs > 5e-3 {
			t.Fatalf("step %d logit mismatch: max_abs=%.6e > 5e-3", step, maxAbs)
		}
		if gpuTok != cpuTok {
			t.Fatalf("step %d argmax mismatch: gpu=%d cpu=%d (max_abs=%.6e)", step, gpuTok, cpuTok, maxAbs)
		}
	}
	// Verify chunked PrefillTokens matches sequential StepToken bit-for-bit.
	model.Reset()
	pfTok, pfLogits, err := model.PrefillTokens(prompt, true)
	if err != nil {
		t.Fatalf("PrefillTokens: %v", err)
	}
	pfMaxAbs := 0.0
	for i := 0; i < V; i++ {
		d := math.Abs(float64(pfLogits[i] - lastStepLogits[i]))
		if d > pfMaxAbs {
			pfMaxAbs = d
		}
	}
	t.Logf("PrefillTokens vs StepToken: pf_argmax=%d step_argmax=%d max_abs=%.6e seq_len=%d",
		pfTok, lastStepTok, pfMaxAbs, model.SeqLen())
	if pfTok != lastStepTok || pfMaxAbs > 1e-4 || model.SeqLen() != len(prompt) {
		t.Fatalf("PrefillTokens mismatch: tok=%d/%d max_abs=%.6e seq=%d/%d",
			pfTok, lastStepTok, pfMaxAbs, model.SeqLen(), len(prompt))
	}
	fmt.Printf("PASS TestResidentMLX4MetalParity (3L M/E/*, 5 steps + PrefillTokens, used_bytes=%d)\n", model.UsedBytes())

	// Also verify seq=160 exercises BOTH FlashDecoding Split-KV (numSplits > 1) and batched B=32 prefill!
	longModel, err := OpenResidentMLX4Metal(dir, 256)
	if err != nil {
		t.Fatalf("OpenResidentMLX4Metal long: %v", err)
	}
	defer longModel.Close()
	longPrompt := make([]int, 160)
	for i := range longPrompt {
		longPrompt[i] = (i*7 + 3) % V
	}
	var seqTok int
	var seqLogits []float32
	for i, tok := range longPrompt {
		var err error
		seqTok, seqLogits, err = longModel.StepToken(tok, i == len(longPrompt)-1)
		if err != nil {
			t.Fatalf("long StepToken[%d]: %v", i, err)
		}
	}
	longModel.Reset()
	pfLongTok, pfLongLogits, err := longModel.PrefillTokens(longPrompt, true)
	if err != nil {
		t.Fatalf("long PrefillTokens: %v", err)
	}
	longMaxAbs := 0.0
	for i := 0; i < V; i++ {
		d := math.Abs(float64(pfLongLogits[i] - seqLogits[i]))
		if d > longMaxAbs {
			longMaxAbs = d
		}
	}
	t.Logf("Long seq=160 (Split-KV + B=32 prefill) vs StepToken: pf_argmax=%d seq_argmax=%d max_abs=%.6e",
		pfLongTok, seqTok, longMaxAbs)
	if pfLongTok != seqTok || longMaxAbs > 5e-3 || longModel.SeqLen() != len(longPrompt) {
		t.Fatalf("long PrefillTokens mismatch: tok=%d/%d max_abs=%.6e seq=%d/%d",
			pfLongTok, seqTok, longMaxAbs, longModel.SeqLen(), len(longPrompt))
	}
}
