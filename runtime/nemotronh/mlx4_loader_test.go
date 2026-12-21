package nemotronh

import (
	"math"
	"math/rand"
	"testing"
)

func TestMLX4PackDequantAndGEMV(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	rows, cols, gs := 17, 128, 64
	w := make([]float32, rows*cols)
	x := make([]float32, cols)
	for i := range w {
		w[i] = float32(rng.NormFloat64() * 0.5)
	}
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	m, err := PackMLX4Affine(w, rows, cols, gs)
	if err != nil {
		t.Fatalf("PackMLX4Affine: %v", err)
	}
	if err := m.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
	got := make([]float32, rows)
	if err := MLX4AffineGEMV(m, x, got); err != nil {
		t.Fatalf("MLX4AffineGEMV: %v", err)
	}
	// Compare GEMV directly against dequantized row dot product.
	rowBuf := make([]float32, cols)
	var maxErr float64
	for r := 0; r < rows; r++ {
		if err := MLX4AffineDequantRow(m, r, rowBuf); err != nil {
			t.Fatalf("dequant row %d: %v", r, err)
		}
		var ref float32
		for c := 0; c < cols; c++ {
			ref += rowBuf[c] * x[c]
		}
		if d := math.Abs(float64(got[r] - ref)); d > maxErr {
			maxErr = d
		}
	}
	if maxErr > 1e-4 {
		t.Fatalf("MLX4 GEMV vs dequant dot maxErr=%g > 1e-4", maxErr)
	}
	// Check cosine similarity vs original FP32 weights.
	refFP32 := make([]float32, rows)
	for r := 0; r < rows; r++ {
		var s float32
		for c := 0; c < cols; c++ {
			s += w[r*cols+c] * x[c]
		}
		refFP32[r] = s
	}
	cos := CosineSimilarity(got, refFP32)
	if cos < 0.99 {
		t.Fatalf("MLX4 GEMV vs FP32 cosine=%.6f < 0.99", cos)
	}
	t.Logf("MLX4 affine gs=64: GEMV_vs_dequant=%.3e cosine_vs_fp32=%.6f", maxErr, cos)
}

func TestParseConfigJSONArrayEOSAndQuant(t *testing.T) {
	raw := []byte(`{
		"model_type": "nemotron_h",
		"hidden_size": 2688,
		"num_hidden_layers": 52,
		"hybrid_override_pattern": "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
		"eos_token_id": [2, 11],
		"quantization": {"group_size": 64, "bits": 4, "mode": "affine"}
	}`)
	cfg, err := ParseConfigJSON(raw)
	if err != nil {
		t.Fatalf("ParseConfigJSON: %v", err)
	}
	if cfg.EOSTokenID != 2 || len(cfg.EOSTokenIDs) != 2 || cfg.EOSTokenIDs[1] != 11 {
		t.Fatalf("unexpected EOS ids: %d %v", cfg.EOSTokenID, cfg.EOSTokenIDs)
	}
	if cfg.Quantization == nil || cfg.Quantization.GroupSize != 64 || cfg.Quantization.Bits != 4 {
		t.Fatalf("unexpected quantization: %+v", cfg.Quantization)
	}
}
