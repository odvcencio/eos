package eosruntime

import (
	"encoding/json"
	"math"
	"slices"
	"strings"
	"testing"
)

func TestRecurrentMoEIntentContextProbeValidateJSONAndLegacy(t *testing.T) {
	valid := &recurrentMoEIntentContext{
		Prompt: []float32{1, 0},
		Opener: []float32{0, 1},
		Bias:   0.5,
		Probe:  "xy",
	}
	if err := valid.validate(2); err != nil {
		t.Fatalf("validate(valid probe) = %v, want nil", err)
	}

	data, err := json.Marshal(valid)
	if err != nil {
		t.Fatalf("marshal valid context: %v", err)
	}
	if !strings.Contains(string(data), `"probe":"xy"`) {
		t.Fatalf("marshaled context %s does not contain probe", data)
	}
	var decoded recurrentMoEIntentContext
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("unmarshal valid context: %v", err)
	}
	if decoded.Probe != "xy" || decoded.Bias != 0.5 ||
		!slices.Equal(decoded.Prompt, valid.Prompt) ||
		!slices.Equal(decoded.Opener, valid.Opener) {
		t.Fatalf("roundtrip = %+v, want %+v", decoded, valid)
	}
	if err := decoded.validate(2); err != nil {
		t.Fatalf("validate(roundtrip) = %v, want nil", err)
	}

	legacy := []byte(`{"prompt":[1,0],"opener":[0,1],"bias":0.5}`)
	var legacyCtx recurrentMoEIntentContext
	if err := json.Unmarshal(legacy, &legacyCtx); err != nil {
		t.Fatalf("unmarshal legacy context: %v", err)
	}
	if legacyCtx.Probe != "" {
		t.Fatalf("legacy Probe = %q, want empty", legacyCtx.Probe)
	}
	if err := legacyCtx.validate(2); err != nil {
		t.Fatalf("validate(legacy) = %v, want nil", err)
	}
	legacyData, err := json.Marshal(&legacyCtx)
	if err != nil {
		t.Fatalf("marshal legacy context: %v", err)
	}
	if strings.Contains(string(legacyData), `"probe"`) {
		t.Fatalf("legacy marshal %s unexpectedly contains probe", legacyData)
	}

	for _, probe := range []string{" xy", "xy ", "<|im_start|>", strings.Repeat("a", 513)} {
		ctx := &recurrentMoEIntentContext{
			Prompt: []float32{1, 0},
			Opener: []float32{0, 1},
			Bias:   0.5,
			Probe:  probe,
		}
		if err := ctx.validate(2); err == nil {
			t.Fatalf("validate(probe %q) = nil, want error", probe)
		}
	}
}

func TestRecurrentMoEIntentContextProbeScoreUsesPromptBeforeOpener(t *testing.T) {
	ctx := &recurrentMoEIntentContext{
		Prompt: []float32{1, 0},
		Opener: []float32{0, 1},
		Bias:   0.5,
		Probe:  "xy",
	}
	hidden := []float32{0, 2}
	promptMixed := []float32{3, 4}

	// Bias + Prompt·promptMixed/|promptMixed| + Opener·hidden/|hidden|
	// = 0.5 + 3/5 + 2/2 = 2.1. Swapping prompt and opener states would
	// instead give 0.5 + 0/2 + 4/5 = 1.3.
	got, err := ctx.score(hidden, promptMixed)
	if err != nil {
		t.Fatalf("score: %v", err)
	}
	if math.Abs(got-2.1) > 1e-12 {
		t.Fatalf("score = %v, want 2.1", got)
	}

	scaled, err := ctx.score(hidden, []float32{30, 40})
	if err != nil {
		t.Fatalf("score scaled prompt: %v", err)
	}
	if math.Abs(scaled-got) > 1e-12 {
		t.Fatalf("score scaled prompt = %v, want %v", scaled, got)
	}

	legacy := &recurrentMoEIntentContext{
		Prompt: []float32{1, 0},
		Opener: []float32{0, 1},
		Bias:   0.5,
	}
	legacyScore, err := legacy.score(hidden, promptMixed)
	if err != nil {
		t.Fatalf("score legacy: %v", err)
	}
	if math.Abs(legacyScore-got) > 1e-12 {
		t.Fatalf("legacy score = %v, want %v", legacyScore, got)
	}
}

func TestRecurrentMoEProbePrepareIntentProbeSwapAndNoOps(t *testing.T) {
	f := draftTestFixtureFor(t)

	makeReadout := func() *recurrentMoESemanticReadout {
		return &recurrentMoESemanticReadout{
			promptMixed: []float32{9, 9},
			tokenizer:   f.tok,
			memory:      &semanticMemory{},
			adapter: &recurrentMoEEvidenceAdapter{
				Intent: &recurrentMoEIntentProjection{
					Context: &recurrentMoEIntentContext{
						Prompt: []float32{1, 0},
						Opener: []float32{0, 1},
						Probe:  "xy",
					},
				},
			},
		}
	}

	t.Run("swap on success", func(t *testing.T) {
		model := probeTestModel(t, f.vocab)
		delta := &semanticTailFakeDelta{}
		fake := &probeContinuationFake{sign: 1}
		device := &recurrentMoEDeviceDecode{delta: delta, routed: fake}
		state := &RecurrentMoETextState{model: model, position: 2}
		r := makeReadout()
		original := []float32{9, 9}

		if err := model.prepareIntentProbe(t.Context(), r, state, device, 256); err != nil {
			t.Fatalf("prepareIntentProbe: %v", err)
		}
		if len(r.promptMixed) != 2 {
			t.Fatalf("promptMixed = %v, want len 2", r.promptMixed)
		}
		if slices.Equal(r.promptMixed, original) {
			t.Fatalf("promptMixed = %v, want probe output replacing %v", r.promptMixed, original)
		}
		if delta.calls != 1 || fake.calls != 1 {
			t.Fatalf("checkpoint calls = %d, continuation calls = %d, want 1/1", delta.calls, fake.calls)
		}
		if state.position != 2 || state.failed {
			t.Fatalf("shared state mutated: position=%d failed=%v", state.position, state.failed)
		}
	})

	for _, tc := range []struct {
		name   string
		mutate func(r *recurrentMoESemanticReadout)
	}{
		{"no memory", func(r *recurrentMoESemanticReadout) { r.memory = nil }},
		{"no adapter", func(r *recurrentMoESemanticReadout) { r.adapter = nil }},
		{"no intent", func(r *recurrentMoESemanticReadout) { r.adapter.Intent = nil }},
		{"no context", func(r *recurrentMoESemanticReadout) { r.adapter.Intent.Context = nil }},
		{"no probe", func(r *recurrentMoESemanticReadout) { r.adapter.Intent.Context.Probe = "" }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model := probeTestModel(t, f.vocab)
			delta := &semanticTailFakeDelta{}
			fake := &probeContinuationFake{sign: 1}
			device := &recurrentMoEDeviceDecode{delta: delta, routed: fake}
			state := &RecurrentMoETextState{model: model, position: 2}
			r := makeReadout()
			tc.mutate(r)
			original := []float32{9, 9}

			if err := model.prepareIntentProbe(t.Context(), r, state, device, 256); err != nil {
				t.Fatalf("prepareIntentProbe = %v, want nil no-op", err)
			}
			if !slices.Equal(r.promptMixed, original) {
				t.Fatalf("promptMixed = %v, want unchanged %v", r.promptMixed, original)
			}
			if delta.calls != 0 || fake.calls != 0 {
				t.Fatalf("checkpoint calls = %d, continuation calls = %d, want 0/0", delta.calls, fake.calls)
			}
			if state.position != 2 || state.failed {
				t.Fatalf("shared state mutated: position=%d failed=%v", state.position, state.failed)
			}
		})
	}
}
