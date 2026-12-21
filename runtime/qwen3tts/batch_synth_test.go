package qwen3tts

import (
	"context"
	"slices"
	"testing"
)

// recordingMultiBatchStepper wraps up to 16 cpuQwen3Stepper instances to prove
// SynthesizeBatch packs active utterances/CFG branches into ForwardEmbeddingsBatch
// and retires slots immediately on EOS/maxNew.
type recordingMultiBatchStepper struct {
	spec       Qwen3StepperSpec
	maxSlots   int
	slots      []*cpuQwen3Stepper
	activeSlot int
	batchSizes []int
	singleStep int
}

func newRecordingMultiBatchStepper(t *testing.T, spec Qwen3StepperSpec, maxSlots int) *recordingMultiBatchStepper {
	t.Helper()
	s0, err := newCPUQwen3Stepper(spec)
	if err != nil {
		t.Fatalf("newCPUQwen3Stepper(0): %v", err)
	}
	return &recordingMultiBatchStepper{
		spec:     spec,
		maxSlots: maxSlots,
		slots:    []*cpuQwen3Stepper{s0},
	}
}

func (r *recordingMultiBatchStepper) MaxBatchSlots() int { return r.maxSlots }

func (r *recordingMultiBatchStepper) EnsureBatchSlots(n int) error {
	for len(r.slots) < n {
		s, err := newCPUQwen3Stepper(r.spec)
		if err != nil {
			return err
		}
		r.slots = append(r.slots, s)
	}
	return nil
}

func (r *recordingMultiBatchStepper) SetActiveCache(slot int) error {
	if err := r.EnsureBatchSlots(slot + 1); err != nil {
		return err
	}
	r.activeSlot = slot
	return nil
}

func (r *recordingMultiBatchStepper) ResetCache(slot int) {
	if slot >= 0 && slot < len(r.slots) {
		r.slots[slot].Reset()
	}
}

func (r *recordingMultiBatchStepper) ForwardEmbeddings(embeds []float32, computeLogits bool) ([]float32, []float32, error) {
	r.singleStep++
	return r.slots[r.activeSlot].ForwardEmbeddings(embeds, computeLogits)
}

func (r *recordingMultiBatchStepper) ForwardEmbeddingsBatch(slots []int, embeds []float32, computeLogits bool) ([]float32, []float32, error) {
	r.batchSizes = append(r.batchSizes, len(slots))
	H := r.spec.HiddenSize
	var outLogits, outHiddens []float32
	outHiddens = make([]float32, len(slots)*H)
	for i, sl := range slots {
		if err := r.EnsureBatchSlots(sl + 1); err != nil {
			return nil, nil, err
		}
		l, h, err := r.slots[sl].ForwardEmbeddings(embeds[i*H:(i+1)*H], computeLogits)
		if err != nil {
			return nil, nil, err
		}
		copy(outHiddens[i*H:(i+1)*H], h)
		if computeLogits {
			if outLogits == nil {
				outLogits = make([]float32, len(slots)*len(l))
			}
			copy(outLogits[i*len(l):(i+1)*len(l)], l)
		}
	}
	return outLogits, outHiddens, nil
}

func (r *recordingMultiBatchStepper) Reset()                 { r.slots[r.activeSlot].Reset() }
func (r *recordingMultiBatchStepper) SeqLen() int            { return r.slots[r.activeSlot].SeqLen() }
func (r *recordingMultiBatchStepper) Snapshot() (any, error) { return r.slots[r.activeSlot].Snapshot() }
func (r *recordingMultiBatchStepper) Restore(snap any) error { return r.slots[r.activeSlot].Restore(snap) }
func (r *recordingMultiBatchStepper) Close() error           { return nil }

func makeSynthTestSpec(cfg *Config, weights *ModelWeights) Qwen3StepperSpec {
	return Qwen3StepperSpec{
		HiddenSize:        cfg.Talker.HiddenSize,
		IntermediateSize:  cfg.Talker.IntermediateSize,
		NumLayers:         cfg.Talker.NumHiddenLayers,
		NumAttentionHeads: cfg.Talker.NumAttentionHeads,
		NumKeyValueHeads:  cfg.Talker.NumKeyValueHeads,
		HeadDim:           cfg.Talker.HeadDim,
		RMSNormEps:        cfg.Talker.RMSNormEps,
		RopeTheta:         cfg.Talker.RopeTheta,
		HasQKNorm:         true,
		Layers:            weights.Talker.Layers,
		FinalNorm:         weights.Talker.FinalNorm,
		LMHead:            &weights.Talker.CodecHead,
	}
}

func TestSynthesizeBatchNonCFGParityAndEarlyRetirement(t *testing.T) {
	cfg, weights := makeSyntheticFixture(t, 16, 16, 4, 16, "custom_voice", "1b7")
	spec := makeSynthTestSpec(cfg, weights)
	doSample := false
	reqs := []SynthesisRequest{
		{Text: "One", Language: "english", Speaker: "serena", DoSample: &doSample, Seed: 1, MaxNewTokens: 2, MinNewTokens: 2},
		{Text: "Two words here", Language: "english", Speaker: "serena", DoSample: &doSample, Seed: 2, MaxNewTokens: 5, MinNewTokens: 5},
		{Text: "Three longer phrase", Language: "english", Speaker: "serena", DoSample: &doSample, Seed: 3, MaxNewTokens: 4, MinNewTokens: 4},
		{Text: "Four!", Language: "english", Speaker: "serena", DoSample: &doSample, Seed: 4, MaxNewTokens: 3, MinNewTokens: 3},
	}

	// Sequential reference.
	t.Setenv("EOS_Q3T_NO_BATCH", "")
	engRef, err := NewEngineFromParts(cfg, weights, mockTokenizer{})
	if err != nil {
		t.Fatal(err)
	}
	defer engRef.Close()
	refRes := make([]SynthesizeBatchResult, len(reqs))
	for i, r := range reqs {
		pcm, codes, stats, err := engRef.Synthesize(context.Background(), r)
		if err != nil {
			t.Fatalf("ref[%d]: %v", i, err)
		}
		refRes[i] = SynthesizeBatchResult{PCM: pcm, Codes: codes, Stats: stats}
	}

	// Batched via MultiBatchStepper.
	engBat, err := NewEngineFromParts(cfg, weights, mockTokenizer{})
	if err != nil {
		t.Fatal(err)
	}
	defer engBat.Close()
	rec := newRecordingMultiBatchStepper(t, spec, 16)
	engBat.SetTalkerBackend(rec, "rec-multi")

	batRes, err := engBat.SynthesizeBatch(context.Background(), reqs)
	if err != nil {
		t.Fatalf("SynthesizeBatch: %v", err)
	}
	// Expected active batch sizes across frames: step 0->1: [4], 1->2: [3], 2->3: [2], 3->4: [1] (single tail step).
	if !slices.Equal(rec.batchSizes, []int{4, 3, 2}) {
		t.Fatalf("unexpected batch sizes (early retirement): got %v, want [4 3 2]", rec.batchSizes)
	}
	for i := range reqs {
		if batRes[i].Stats.Frames != refRes[i].Stats.Frames {
			t.Fatalf("item %d frames: got %d want %d", i, batRes[i].Stats.Frames, refRes[i].Stats.Frames)
		}
		if !slices.Equal(batRes[i].Codes, refRes[i].Codes) {
			t.Fatalf("item %d codes mismatch:\n  got:  %v\n  want: %v", i, batRes[i].Codes, refRes[i].Codes)
		}
		if !slices.Equal(batRes[i].PCM, refRes[i].PCM) {
			t.Fatalf("item %d PCM mismatch", i)
		}
	}

	// Kill-switch fallback: EOS_Q3T_NO_BATCH=1 must not call ForwardEmbeddingsBatch.
	t.Setenv("EOS_Q3T_NO_BATCH", "1")
	recOff := newRecordingMultiBatchStepper(t, spec, 16)
	engOff, err := NewEngineFromParts(cfg, weights, mockTokenizer{})
	if err != nil {
		t.Fatal(err)
	}
	defer engOff.Close()
	engOff.SetTalkerBackend(recOff, "rec-off")
	offRes, err := engOff.SynthesizeBatch(context.Background(), reqs)
	if err != nil {
		t.Fatalf("SynthesizeBatch kill-switch: %v", err)
	}
	if len(recOff.batchSizes) != 0 {
		t.Fatalf("EOS_Q3T_NO_BATCH=1 still invoked ForwardEmbeddingsBatch: %v", recOff.batchSizes)
	}
	for i := range reqs {
		if !slices.Equal(offRes[i].Codes, refRes[i].Codes) {
			t.Fatalf("kill-switch item %d codes mismatch", i)
		}
	}
}

func TestSynthesizeBatchCFGAndWavePacking(t *testing.T) {
	cfg, weights := makeSyntheticFixture(t, 16, 16, 4, 16, "custom_voice", "1b7")
	spec := makeSynthTestSpec(cfg, weights)
	doSample := true
	temp := 0.8
	cfgScale := 1.5
	rep := 1.1
	reqs := []SynthesisRequest{
		{Text: "Alpha line", Language: "english", Speaker: "serena", Instruct: "warm", NegInstruct: "flat", CFGScale: &cfgScale, DoSample: &doSample, Temperature: &temp, RepetitionPenalty: &rep, Seed: 11, MaxNewTokens: 4, MinNewTokens: 4},
		{Text: "Beta", Language: "english", Speaker: "serena", Instruct: "bright", CFGScale: &cfgScale, DoSample: &doSample, Temperature: &temp, RepetitionPenalty: &rep, Seed: 22, MaxNewTokens: 2, MinNewTokens: 2},
		{Text: "Gamma phrase", Language: "english", Speaker: "serena", DoSample: &doSample, Temperature: &temp, RepetitionPenalty: &rep, Seed: 33, MaxNewTokens: 3, MinNewTokens: 3},
	}

	// Sequential reference.
	engRef, err := NewEngineFromParts(cfg, weights, mockTokenizer{})
	if err != nil {
		t.Fatal(err)
	}
	defer engRef.Close()
	refRes := make([]SynthesizeBatchResult, len(reqs))
	for i, r := range reqs {
		pcm, codes, stats, err := engRef.Synthesize(context.Background(), r)
		if err != nil {
			t.Fatalf("ref[%d]: %v", i, err)
		}
		refRes[i] = SynthesizeBatchResult{PCM: pcm, Codes: codes, Stats: stats}
	}

	// Force wave packing with maxSlots=4: item 0 (CFG=2) + item 1 (CFG=2) in wave 1 (4 slots),
	// then item 2 (non-CFG=1) in wave 2!
	engBat, err := NewEngineFromParts(cfg, weights, mockTokenizer{})
	if err != nil {
		t.Fatal(err)
	}
	defer engBat.Close()
	rec := newRecordingMultiBatchStepper(t, spec, 4)
	engBat.SetTalkerBackend(rec, "rec-cfg-wave")

	batRes, err := engBat.SynthesizeBatch(context.Background(), reqs)
	if err != nil {
		t.Fatalf("SynthesizeBatch CFG: %v", err)
	}
	// Wave 1 (items 0 & 1, both CFG): step 0->1: 4 branches, 1->2: item 1 retired -> 2 branches, 2->3: 2 branches.
	if !slices.Equal(rec.batchSizes, []int{4, 2, 2}) {
		t.Fatalf("unexpected CFG batch sizes: got %v, want [4 2 2]", rec.batchSizes)
	}
	for i := range reqs {
		if !slices.Equal(batRes[i].Codes, refRes[i].Codes) {
			t.Fatalf("CFG item %d codes mismatch:\n  got:  %v\n  want: %v", i, batRes[i].Codes, refRes[i].Codes)
		}
		if !slices.Equal(batRes[i].PCM, refRes[i].PCM) {
			t.Fatalf("CFG item %d PCM mismatch", i)
		}
	}
}
