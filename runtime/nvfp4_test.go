package eosruntime

import (
	"math"
	"math/rand"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

func TestNVFP4QuantizationAndMatVec(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	const rows, cols = 64, 256
	wF32 := make([]float32, rows*cols)
	xF32 := make([]float32, cols)
	for i := range wF32 {
		wF32[i] = float32(rng.NormFloat64()) * 0.15
	}
	for i := range xF32 {
		xF32[i] = float32(rng.NormFloat64()) * 1.2
	}
	nv, err := QuantizeF32ToNVFP4(rows, cols, wF32)
	if err != nil {
		t.Fatalf("QuantizeF32ToNVFP4: %v", err)
	}
	want := make([]float32, rows)
	for r := range rows {
		var sum float64
		for c := range cols {
			sum += float64(wF32[r*cols+c]) * float64(xF32[c])
		}
		want[r] = float32(sum)
	}
	gotDeq := make([]float32, rows)
	MatVecNVFP4Deq(gotDeq, nv, xF32)
	var diffDeqSq, refSq float64
	for i := range rows {
		d := float64(gotDeq[i] - want[i])
		diffDeqSq += d * d
		refSq += float64(want[i]) * float64(want[i])
	}
	relDeq := math.Sqrt(diffDeqSq / max(1e-12, refSq))
	if relDeq > 0.13 {
		t.Fatalf("NVFP4 MatVecDeq relErr=%.4f too high", relDeq)
	}
	got := make([]float32, rows)
	MatVecNVFP4(got, nv, xF32)
	var diffSq float64
	for i := range rows {
		d := float64(got[i] - want[i])
		diffSq += d * d
	}
	rel := math.Sqrt(diffSq / max(1e-12, refSq))
	if rel > 0.18 {
		t.Fatalf("NVFP4 MatVec relErr=%.4f too high", rel)
	}
	xc, xs, xg := QuantizeXToNVFP4(xF32)
	gotPre := make([]float32, rows)
	MatVecNVFP4PreQuantized(gotPre, nv, xc, xs, xg)
	for i := range rows {
		if math.Abs(float64(gotPre[i]-got[i])) > 1e-6 {
			t.Fatalf("PreQuantized vs MatVec mismatch at %d: %g vs %g", i, gotPre[i], got[i])
		}
	}
	// Verify UE4M3 edge encoding/decoding
	for _, v := range []float32{0, 1.0 / 512.0, 0.5, 1.0, 1.875, 12.0, 448.0} {
		b := EncodeUE4M3(v)
		dec := DecodeUE4M3(b)
		if math.Abs(float64(dec-v)) > float64(v)*0.08+1e-4 {
			t.Fatalf("UE4M3(%g) -> 0x%02x -> %g", v, b, dec)
		}
	}
	// Verify BF16 path matches F32 path identically when given BF16-representable values
	bf16 := make([]byte, 2*rows*cols)
	wBF16F32 := make([]float32, rows*cols)
	for i, v := range wF32 {
		bits := math.Float32bits(v) & 0xffff0000
		bf16[2*i] = byte(bits >> 16)
		bf16[2*i+1] = byte(bits >> 24)
		wBF16F32[i] = math.Float32frombits(bits)
	}
	nvExactF32, err := QuantizeF32ToNVFP4(rows, cols, wBF16F32)
	if err != nil {
		t.Fatalf("QuantizeF32ToNVFP4(bf16): %v", err)
	}
	nvB, err := QuantizeBF16ToNVFP4(rows, cols, bf16)
	if err != nil {
		t.Fatalf("QuantizeBF16ToNVFP4: %v", err)
	}
	gotB := make([]float32, rows)
	gotExactB := make([]float32, rows)
	MatVecNVFP4(gotB, nvB, xF32)
	MatVecNVFP4(gotExactB, nvExactF32, xF32)
	var m backend.RecurrentMoEDFlashMatrix
	m.NVFP4 = nvB
	if !m.IsNVFP4() {
		t.Fatalf("expected IsNVFP4() = true")
	}
	for i := range rows {
		if math.Abs(float64(gotB[i]-gotExactB[i])) > 1e-6 {
			t.Fatalf("BF16 vs F32 NVFP4 diverged at %d: %g vs %g", i, gotB[i], gotExactB[i])
		}
	}
}

func TestQuantizeF32ToNVFP4LargeParity(t *testing.T) {
	rng := rand.New(rand.NewSource(1337))
	const rows, cols = 256, 512 // 131,072 elements -> exercises multi-worker path
	wF32 := make([]float32, rows*cols)
	xF32 := make([]float32, cols)
	for i := range wF32 {
		wF32[i] = float32(rng.NormFloat64()) * 0.12
	}
	for i := range xF32 {
		xF32[i] = float32(rng.NormFloat64()) * 0.9
	}
	nv1, err := QuantizeF32ToNVFP4(rows, cols, wF32)
	if err != nil {
		t.Fatalf("QuantizeF32ToNVFP4(1): %v", err)
	}
	nv2, err := QuantizeF32ToNVFP4(rows, cols, wF32)
	if err != nil {
		t.Fatalf("QuantizeF32ToNVFP4(2): %v", err)
	}
	if nv1.GlobalScale != nv2.GlobalScale || string(nv1.Codes) != string(nv2.Codes) || string(nv1.Scales) != string(nv2.Scales) {
		t.Fatalf("parallel NVFP4 quantization was not deterministic")
	}
	bf16 := make([]byte, 2*rows*cols)
	wBF16 := make([]float32, rows*cols)
	for i, v := range wF32 {
		bits := math.Float32bits(v) & 0xffff0000
		bf16[2*i] = byte(bits >> 16)
		bf16[2*i+1] = byte(bits >> 24)
		wBF16[i] = math.Float32frombits(bits)
	}
	nvBRef, err := QuantizeF32ToNVFP4(rows, cols, wBF16)
	if err != nil {
		t.Fatalf("QuantizeF32ToNVFP4(bf16-rounded): %v", err)
	}
	nvB, err := QuantizeBF16ToNVFP4(rows, cols, bf16)
	if err != nil {
		t.Fatalf("QuantizeBF16ToNVFP4: %v", err)
	}
	if nvB.GlobalScale != nvBRef.GlobalScale || string(nvB.Codes) != string(nvBRef.Codes) || string(nvB.Scales) != string(nvBRef.Scales) {
		t.Fatalf("parallel QuantizeBF16ToNVFP4 diverged from QuantizeF32ToNVFP4")
	}
	want := make([]float32, rows)
	for r := range rows {
		var sum float64
		for c := range cols {
			sum += float64(wF32[r*cols+c]) * float64(xF32[c])
		}
		want[r] = float32(sum)
	}
	xc, xs, xg := QuantizeXToNVFP4(xF32)
	got := make([]float32, rows)
	MatVecNVFP4PreQuantized(got, nv1, xc, xs, xg)
	var diffSq, refSq float64
	for i := range rows {
		d := float64(got[i] - want[i])
		diffSq += d * d
		refSq += float64(want[i]) * float64(want[i])
	}
	if rel := math.Sqrt(diffSq / max(1e-12, refSq)); rel > 0.18 {
		t.Fatalf("large parallel NVFP4 MatVec relErr=%.4f too high", rel)
	}
}
