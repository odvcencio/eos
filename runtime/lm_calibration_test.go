package eosruntime

import (
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestCalibratedLMExposure(t *testing.T) {
	cfg := DecoderConfig{NumHiddenLayers: 4}
	if got := lmLayerExposure(cfg); !slices.Equal(got, []float64{4, 3, 2, 1}) {
		t.Fatalf("plain exposure %v", got)
	}
	cfg.LoopStart, cfg.LoopEnd, cfg.LoopPasses = 1, 3, 2
	// Logical layers 0,1,2,1,2,3 count 6,5,4,3,2,1 blocks respectively.
	if got := lmLayerExposure(cfg); !slices.Equal(got, []float64{6, 8, 6, 1}) {
		t.Fatalf("looped exposure %v", got)
	}
}

func TestProjectionBenefitUsesActivations(t *testing.T) {
	src := []float32{1, 0.04}
	w, err := QuantizeLinearWeight(1, 2, src, WeightFormatQ4, 2)
	if err != nil {
		t.Fatal(err)
	}
	// The first channel is represented exactly in both formats.
	if v, _, err := projectionBenefit(w, src, []float64{1, 0}); err != nil || v != 0 {
		t.Fatalf("inactive channel: %v %v", v, err)
	}
	if v, c, err := projectionBenefit(w, src, []float64{0, 1}); err != nil || v <= 0 || c != 1 {
		t.Fatalf("active channel: %v %d %v", v, c, err)
	}
	if _, _, err := projectionBenefit(w, src, []float64{1, math.NaN()}); err == nil {
		t.Fatal("accepted non-finite inputs")
	}
	r := LMPrecisionReport{BudgetBytes: 5}
	selectLMUpgrades([]lmPromotion{{"b", 3, 3}, {"a", 3, 3}, {"c", 2.5, 2}, {"expensive", 8, 10}}, &r)
	if r.ExtraBytes != 5 || !slices.Equal(r.Q8Projections, []string{"c", "a"}) {
		t.Fatalf("ranking %+v", r)
	}
}

func TestCalibratedLMImport(t *testing.T) {
	dir, _ := createSyntheticHFModelDir(t, "qwen3", false, true, true)
	out := t.TempDir()
	opts := PretrainedLMImportOptions{
		SourceDir: dir, OutPath: filepath.Join(out, "mixed.mll"), WeightFormat: WeightFormatQ4,
		GroupSize: 64, CalibrationTexts: []string{"func add(", "The sun"}, Q8BudgetBytes: 2048,
	}
	rep, err := ImportPretrainedLMFromDir(opts)
	if err != nil {
		t.Fatal(err)
	}
	r := rep.Precision
	if r == nil || r.ExtraBytes != 2048 || r.CalibrationTokens <= 0 || len(r.Q8Projections) == 0 || rep.WeightFormat != "mixed" {
		t.Fatalf("bad report %+v", r)
	}
	again, err := ImportPretrainedLMFromDir(opts)
	if err != nil || again.IdentitySHA256 != rep.IdentitySHA256 {
		t.Fatalf("non-reproducible import: %v", err)
	}
	for _, bad := range []struct {
		prompts []string
		budget  int64
		format  WeightQuantFormat
	}{
		{nil, 1, WeightFormatQ4}, {[]string{"a"}, 0, WeightFormatQ4}, {[]string{" "}, 1, WeightFormatQ4}, {[]string{"a"}, 1, WeightFormatQ8},
	} {
		invalid := opts
		invalid.CalibrationTexts, invalid.Q8BudgetBytes, invalid.WeightFormat = bad.prompts, bad.budget, bad.format
		if _, err := ImportPretrainedLMFromDir(invalid); err == nil {
			t.Fatalf("accepted %+v", bad)
		}
	}
	opts.OutPath = filepath.Join(out, "unchanged.mll")
	opts.Q8BudgetBytes = 1
	tiny, err := ImportPretrainedLMFromDir(opts)
	if err != nil || tiny.Precision == nil || tiny.Precision.ExtraBytes != 0 || tiny.WeightFormat != WeightFormatQ4 {
		t.Fatalf("tiny budget: %v %v", tiny, err)
	}
	opts.CalibrationTexts = nil
	opts.Q8BudgetBytes = 0
	base, err := ImportPretrainedLMFromDir(opts)
	if err != nil || base.Precision != nil || base.IdentitySHA256 != tiny.IdentitySHA256 || base.IdentitySHA256 == rep.IdentitySHA256 {
		t.Fatalf("default import: %v %v", base, err)
	}

	// The artifact must run independently after the source moves.
	if err := os.Rename(filepath.Join(dir, "model.safetensors"), filepath.Join(dir, "moved.safetensors")); err != nil {
		t.Fatal(err)
	}
	pkg, err := LoadPretrainedLMPackage(rep.OutputPath)
	if err != nil {
		t.Fatal(err)
	}
	m := pkg.Model
	defer m.Close()
	if pkg.WeightFormat != "mixed" || m.EmbedTokens.Format != WeightFormatQ4 || m.LMHead.Format != WeightFormatQ4 {
		t.Fatal("unexpected model or vocabulary format")
	}
	var promoted int
	for _, l := range m.Layers {
		for _, w := range []*LinearWeight{l.QProj, l.KProj, l.VProj, l.OProj, l.GateProj, l.UpProj, l.DownProj} {
			switch w.Format {
			case WeightFormatQ8:
				promoted++
			case WeightFormatQ4:
			default:
				t.Fatalf("bad format %s", w.Format)
			}
		}
	}
	if promoted != len(r.Q8Projections) {
		t.Fatalf("found %d upgrades, report %+v", promoted, r)
	}
	cache, err := m.NewKVCache(KVCacheModeDense, 0, 32)
	if err != nil {
		t.Fatal(err)
	}
	defer cache.Close()
	logits, err := m.Prefill(pkg.Tokenizer.Encode("return "), cache)
	if err != nil || len(logits) != pkg.Config.VocabSize {
		t.Fatalf("prefill: %v", err)
	}
	for _, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatal("non-finite logits")
		}
	}
}
