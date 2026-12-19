//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"os"
	"runtime"
	"slices"
	"testing"
	"unsafe"
)

func TestSpillLookupEligibility(t *testing.T) {
	e := &SM120Engine{lmOnGPU: true, cpuLayers: 1}
	opts := GenerateOptions{SpeculateLookup: true}
	if !e.canSpeculate(opts, true) || e.canSpeculate(opts, false) || e.canSpeculate(GenerateOptions{}, true) {
		t.Fatal("expected opt-in greedy lookup with a resident head")
	}
	// GPU-native DFlash-2 can draft with host-staged layers when lm_head is resident.
	opts.Drafter = struct{ TokenDrafter }{}
	if !e.canSpeculate(opts, true) {
		t.Fatal("expected DFlash eligible with resident lm_head")
	}
	if e.canSpeculate(opts, false) {
		t.Fatal("drafter requires greedy decoding")
	}
	e.cpuLayers = 0
	if !e.canSpeculate(opts, true) {
		t.Fatal("resident drafter disabled")
	}
	e.lmOnGPU = false
	if e.canSpeculate(opts, true) {
		t.Fatal("drafter requires a resident language head")
	}
	opts.Drafter = nil
	if e.canSpeculate(opts, true) {
		t.Fatal("verification requires a resident language head")
	}
}

func TestSpillLookupGreedyParity(t *testing.T) {
	dir := os.Getenv("EOS_GLIMMER_SPILL_TEST_MODEL")
	if dir == "" {
		t.Skip("set EOS_GLIMMER_SPILL_TEST_MODEL to a local NVFP4 checkpoint")
	}
	e, err := OpenSM120Engine(dir, 12, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	if e.cpuLayers == 0 || !e.lmOnGPU {
		t.Fatal("fixture requires host-staged layers and a resident head")
	}
	t.Run("hidden rows", func(t *testing.T) {
		// A near tie at the LM head can hide small errors on most prompts.
		// Compare every hidden coordinate before projecting the predictions.
		e.mu.Lock()
		defer e.mu.Unlock()
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		if err := cudaErr("cuCtxPushCurrent", e.d.push(e.ctx)); err != nil {
			t.Fatal(err)
		}
		defer func() { var ctx uintptr; _ = e.d.pop(&ctx) }()
		tokens := []int{200000, 198, 279, 1081, 16, 11, 220, 17}
		want := make([]float32, len(tokens)*e.hidden)
		for i, id := range tokens {
			if err := e.runLayersGPU(id); err != nil {
				t.Fatal(err)
			}
			if err := cudaErr("read greedy row", e.d.dtoH(unsafe.Pointer(&want[i*e.hidden]), e.dX, uintptr(e.hidden*4))); err != nil {
				t.Fatal(err)
			}
		}
		e.seqLen = 0
		if _, err := e.runVerifyBatchGPU(tokens); err != nil {
			t.Fatal(err)
		}
		got := make([]float32, len(want))
		if err := cudaErr("read verification rows", e.d.dtoH(unsafe.Pointer(&got[0]), e.dBX, uintptr(len(got)*4))); err != nil {
			t.Fatal(err)
		}
		for i, val := range want {
			if got[i] != val {
				t.Fatalf("row %d coordinate %d: got %g, want %g", i/e.hidden, i%e.hidden, got[i], val)
			}
		}
	})
	rounds := 0
	for _, pattern := range [][]int{{220}, {198, 279, 1081}, {16, 11, 220, 17, 11, 220}} {
		prompt := slices.Repeat(pattern, 16)
		want, base, err := e.Generate(prompt, GenerateOptions{MaxTokens: 16})
		if err != nil {
			t.Fatal(err)
		}
		got, fast, err := e.Generate(prompt, GenerateOptions{MaxTokens: 16, SpeculateLookup: true})
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("layers %d/%d resident/staged, VRAM %.1f -> %.1f MiB, tokens %d, greedy %.2f tok/s, lookup %.2f tok/s, accepted %d/%d across %d rounds", fast.GPULayers, fast.CPULayers, base.GPUUsedMiB, fast.GPUUsedMiB, len(got), base.DecodeTokPerSec, fast.DecodeTokPerSec, fast.SpecAccepted, fast.SpecProposed, fast.SpecRounds)
		if !slices.Equal(got, want) {
			t.Fatalf("lookup output %v, greedy %v", got, want)
		}
		if e.dBLMOut != 0 || e.dVerifySplitO != 0 || e.dArgmaxBS1Vals != 0 || fast.GPUUsedMiB != base.GPUUsedMiB {
			t.Fatal("streamed verification allocated device scratch")
		}
		rounds += fast.SpecRounds
	}
	if rounds == 0 {
		t.Fatal("fixture never proposed a continuation")
	}
}
