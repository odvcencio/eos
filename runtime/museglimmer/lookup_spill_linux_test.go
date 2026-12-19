//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"os"
	"slices"
	"testing"
)

func TestSpillLookupEligibility(t *testing.T) {
	e := &SM120Engine{lmOnGPU: true, cpuLayers: 1}
	opts := GenerateOptions{SpeculateLookup: true}
	if !e.canSpeculate(opts, true) || e.canSpeculate(opts, false) || e.canSpeculate(GenerateOptions{}, true) {
		t.Fatal("expected opt-in greedy lookup with a resident head")
	}
	// No tap access is legal for a host-staged layer.
	opts.Drafter = struct{ TokenDrafter }{}
	if e.canSpeculate(opts, true) {
		t.Fatal("DFlash requires resident layers")
	}
	e.cpuLayers = 0
	if !e.canSpeculate(opts, true) {
		t.Fatal("resident drafter disabled")
	}
	opts.Drafter = nil
	e.lmOnGPU = false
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
		if e.dVerifySplitO != 0 || e.dArgmaxBS1Vals != 0 {
			t.Fatal("streamed verification allocated graph scratch")
		}
		rounds += fast.SpecRounds
	}
	if rounds == 0 {
		t.Fatal("fixture never proposed a continuation")
	}
}
