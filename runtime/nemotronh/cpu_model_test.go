package nemotronh

import (
	"math"
	"slices"
	"testing"
)

func openTinyCPUModel(t *testing.T, dir string) *CPUModel {
	t.Helper()
	m, err := OpenCPUModel(dir)
	if err != nil {
		t.Fatalf("OpenCPUModel: %v", err)
	}
	return m
}

func stepFinite(t *testing.T, m *CPUModel, token, vocab int) []float32 {
	t.Helper()
	logits, err := m.StepToken(token)
	if err != nil {
		t.Fatalf("StepToken(%d): %v", token, err)
	}
	if len(logits) != vocab {
		t.Fatalf("StepToken(%d): %d logits, want %d", token, len(logits), vocab)
	}
	for i, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("StepToken(%d): logit %d is %v", token, i, v)
		}
	}
	return logits
}

func TestCPUModelDeterministic(t *testing.T) {
	dir := t.TempDir()
	cfg, err := WriteTinyCheckpoint(dir, TinyOptions{Seed: 12345})
	if err != nil {
		t.Fatalf("WriteTinyCheckpoint: %v", err)
	}
	a, b := openTinyCPUModel(t, dir), openTinyCPUModel(t, dir)
	var first []float32
	for i, tok := range []int{1, 7, 13, 5, 29} {
		la := stepFinite(t, a, tok, cfg.VocabSize)
		lb := stepFinite(t, b, tok, cfg.VocabSize)
		if len(la) != 32 || !slices.Equal(la, lb) {
			t.Fatalf("step %d: logits differ between two opens of one checkpoint", i)
		}
		if i == 0 {
			first = slices.Clone(la)
		}
	}
	a.Reset()
	if got := stepFinite(t, a, 1, cfg.VocabSize); !slices.Equal(got, first) {
		t.Fatal("first step after Reset does not repeat")
	}
	if _, err := a.StepToken(cfg.VocabSize); err == nil {
		t.Fatal("StepToken accepted an out-of-range token")
	}
}

func TestCPUModelPatterns(t *testing.T) {
	for _, tc := range []struct {
		name string
		opts TinyOptions
		want []LayerType
	}{
		{"mamba", TinyOptions{Seed: 1, Pattern: "M"}, []LayerType{LayerMamba}},
		{"moe", TinyOptions{Seed: 1, Pattern: "E"}, []LayerType{LayerMoE}},
		{"attention", TinyOptions{Seed: 1, Pattern: "*"}, []LayerType{LayerAttention}},
		{"reordered-grouped", TinyOptions{Seed: 1, Pattern: "*EM", Groups: 2, TopkGroups: 1}, []LayerType{LayerAttention, LayerMoE, LayerMamba}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			cfg, err := WriteTinyCheckpoint(dir, tc.opts)
			if err != nil {
				t.Fatalf("WriteTinyCheckpoint: %v", err)
			}
			if cfg.HybridOverridePattern != tc.opts.Pattern || cfg.NumHiddenLayers != len(tc.want) || !slices.Equal(cfg.LayersBlockType, tc.want) {
				t.Fatalf("config pattern=%q layers=%d types=%v", cfg.HybridOverridePattern, cfg.NumHiddenLayers, cfg.LayersBlockType)
			}
			m := openTinyCPUModel(t, dir)
			stepFinite(t, m, 1, cfg.VocabSize)
			stepFinite(t, m, 7, cfg.VocabSize)
		})
	}
	if _, err := WriteTinyCheckpoint(t.TempDir(), TinyOptions{Pattern: "M-"}); err == nil {
		t.Fatal("WriteTinyCheckpoint accepted an MLP layer")
	}
}
