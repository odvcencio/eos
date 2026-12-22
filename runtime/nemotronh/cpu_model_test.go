package nemotronh

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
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

// The Metal and CUDA tests are written against the default sizes, so the
// default options must keep writing the same bytes. The hashes cover
// config.json followed by model.safetensors. arm64 and amd64 write the same.
func TestTinyCheckpointDefaultBytes(t *testing.T) {
	for _, tc := range []struct {
		opts TinyOptions
		want string
	}{
		{TinyOptions{Seed: 12345}, "37c205262d81a41fde98136aa3e12dc9413d0bf284091cc1563955ef707bc60c"},
		{TinyOptions{Seed: 12345, MaxPositions: 64}, "635c8da8f8a5fe57341b8f025d72f89123b51aae5cd013e063057c5a8f693f74"},
		{TinyOptions{Seed: 54321}, "a254745bed561bd86429dda62be217373cccc94a6bfbead6cbd56a6c8e9b298c"},
		{TinyOptions{Seed: 7, Groups: 2, TopkGroups: 1}, "a0821b11e26d2e2e99438ea080ec4ef3e5ce6e13f1178d65fb61e7585a5267d8"},
	} {
		dir := t.TempDir()
		if _, err := WriteTinyCheckpoint(dir, tc.opts); err != nil {
			t.Fatal(err)
		}
		h := sha256.New()
		for _, name := range []string{"config.json", "model.safetensors"} {
			b, err := os.ReadFile(filepath.Join(dir, name))
			if err != nil {
				t.Fatal(err)
			}
			h.Write(b)
		}
		if got := hex.EncodeToString(h.Sum(nil)); got != tc.want {
			t.Errorf("%+v: checkpoint hash %s, want %s", tc.opts, got, tc.want)
		}
	}
}

// The pinned values come from a CPU forward pass that matched the Metal and CUDA
// engines on this checkpoint.
func TestCPUModelPinnedLogits(t *testing.T) {
	dir := t.TempDir()
	if _, err := WriteTinyCheckpoint(dir, TinyOptions{Seed: 12345}); err != nil {
		t.Fatalf("WriteTinyCheckpoint: %v", err)
	}
	m := openTinyCPUModel(t, dir)
	indices := []int{0, 7, 19, 31}
	want := map[int][]float32{
		0: {-2.1972225, 1.4640994, -1.0801718, -1.5767494},
		4: {0.6575227, 1.3393497, -1.2502270, 2.1306920},
	}
	for step, tok := range []int{1, 7, 13, 5, 29} {
		logits := stepFinite(t, m, tok, 32)
		for i, w := range want[step] {
			if got := logits[indices[i]]; math.Abs(float64(got-w)) > 1e-5 {
				t.Errorf("step %d logit %d = %.7f, want %.7f", step, indices[i], got, w)
			}
		}
	}
}

func TestCPUModelLoadsWrittenConfig(t *testing.T) {
	dir := t.TempDir()
	want, err := WriteTinyCheckpoint(dir, TinyOptions{Seed: 1, Groups: 2, TopkGroups: 1, MaxPositions: 64, Pattern: "*EM"})
	if err != nil {
		t.Fatalf("WriteTinyCheckpoint: %v", err)
	}
	// ParseConfigJSON derives the EOS fields and fills the omitted architectures key.
	want.EOSTokenID, want.EOSTokenIDs = 2, []int{2, 11}
	want.Architectures = DefaultCascade3Config().Architectures
	if got := openTinyCPUModel(t, dir).cfg; !reflect.DeepEqual(got, want) {
		t.Fatalf("loaded config\n%+v\nwant\n%+v", got, want)
	}
}

func TestCPUModelUsesExpertGroups(t *testing.T) {
	logits := func(groups int) []float32 {
		dir := t.TempDir()
		if _, err := WriteTinyCheckpoint(dir, TinyOptions{Seed: 12345, Groups: groups, TopkGroups: 1}); err != nil {
			t.Fatalf("WriteTinyCheckpoint: %v", err)
		}
		m := openTinyCPUModel(t, dir)
		var all []float32
		for _, tok := range []int{1, 7, 13, 5, 29} {
			all = append(all, stepFinite(t, m, tok, 32)...)
		}
		return all
	}
	if d := maxAbsDiff(logits(1), logits(2)); d < 1e-3 {
		t.Fatalf("one of two expert groups matches one of one: max_abs=%g", d)
	}
}

func editTinyConfig(t *testing.T, dir string, edits map[string]any) {
	t.Helper()
	path := filepath.Join(dir, "config.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	for k, v := range edits {
		cfg[k] = v
	}
	if raw, err = json.Marshal(cfg); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		t.Fatal(err)
	}
}

func editTinyTensors(t *testing.T, dir string, edit func(map[string]stTensor)) {
	t.Helper()
	r, err := OpenSafetensors(dir)
	if err != nil {
		t.Fatal(err)
	}
	tensors := make(map[string]stTensor)
	for _, name := range r.TensorNames() {
		tm, _ := r.Info(name)
		var data []byte
		if err := r.StreamTensor(name, 0, func(chunk []byte, _ int64) error {
			data = append(data, chunk...)
			return nil
		}); err != nil {
			t.Fatal(err)
		}
		tensors[name] = stTensor{dtype: tm.DType, shape: tm.Shape, data: data}
	}
	if err := r.Close(); err != nil {
		t.Fatal(err)
	}
	edit(tensors)
	if err := writeSafetensors(filepath.Join(dir, "model.safetensors"), tensors); err != nil {
		t.Fatal(err)
	}
}

func TestOpenCPUModelErrors(t *testing.T) {
	config := func(key string, value any) func(*testing.T, string) {
		return func(t *testing.T, dir string) { editTinyConfig(t, dir, map[string]any{key: value}) }
	}
	for _, tc := range []struct {
		name    string
		corrupt func(*testing.T, string)
		want    []string
	}{
		{"missing tensor", func(t *testing.T, dir string) {
			editTinyTensors(t, dir, func(m map[string]stTensor) { delete(m, "backbone.norm_f.weight") })
		}, []string{"backbone.norm_f.weight", "not found"}},
		{"wrong shape", func(t *testing.T, dir string) {
			editTinyTensors(t, dir, func(m map[string]stTensor) {
				x := m["backbone.norm_f.weight"]
				x.shape = []int{8, 8}
				m["backbone.norm_f.weight"] = x
			})
		}, []string{"backbone.norm_f.weight", "shape"}},
		{"mlp layer", config("hybrid_override_pattern", "ME-"), []string{"mlp layer 2"}},
		{"bias flag", config("attention_bias", true), []string{"bias"}},
		{"mamba activation", config("mamba_hidden_act", "gelu"), []string{"mamba_hidden_act", "gelu"}},
		{"mlp activation", config("mlp_hidden_act", "gelu"), []string{"mlp_hidden_act", "gelu"}},
		{"unused shared experts", config("moe_shared_expert_intermediate_size", 0), []string{"moe_shared_expert_intermediate_size", "shared_experts"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			if _, err := WriteTinyCheckpoint(dir, TinyOptions{Seed: 1}); err != nil {
				t.Fatalf("WriteTinyCheckpoint: %v", err)
			}
			tc.corrupt(t, dir)
			_, err := OpenCPUModel(dir)
			if err == nil {
				t.Fatal("OpenCPUModel succeeded")
			}
			for _, w := range tc.want {
				if !strings.Contains(err.Error(), w) {
					t.Errorf("error %q does not mention %q", err, w)
				}
			}
		})
	}
}

// arm64 may compute x*y+z with one rounding, and amd64 does not. The inputs
// here tell the two apart: a*a rounds to 1+2^-11, so taking that from a*a
// leaves 0, or 2^-24 when the two are fused.
func TestDotProductIsNotFused(t *testing.T) {
	a := float32(1 + 1.0/(1<<12))
	out := []float32{1}
	LinearF32([]float32{-1, a}, []float32{1 + 1.0/(1<<11), a}, nil, 1, 2, 1, out)
	if out[0] != 0 {
		t.Errorf("LinearF32 = %g, want 0: a multiply and an add were fused", out[0])
	}
}
