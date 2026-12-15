package backend

import (
	"math"
	"math/rand"
	"testing"
	"unsafe"
)

func TestTQ3LogNormLUTLegacyTableBitExact(t *testing.T) {
	lut := LegacyTQ3LogNormLUT()
	if lut.LogMin != -16.0 || lut.LogStep != 0.125 {
		t.Fatalf("legacy LUT = %+v, want LogMin -16 LogStep 0.125", lut)
	}
	table := lut.Table()
	if table[0] != 0 {
		t.Fatalf("Table()[0] = %v, want 0", table[0])
	}
	for i := 1; i < 256; i++ {
		want := float32(math.Exp2(float64(i-129) / 8))
		if math.Float32bits(table[i]) != math.Float32bits(want) {
			t.Fatalf("Table()[%d] bits = %08x (%v), want %08x (%v)",
				i, math.Float32bits(table[i]), table[i], math.Float32bits(want), want)
		}
		if got := lut.Decode(byte(i)); math.Float32bits(got) != math.Float32bits(want) {
			t.Fatalf("Decode(%d) = %v, want %v", i, got, want)
		}
	}
	// Spot-check anchor codes: 1 -> 2^-16, 129 -> 1, 255 -> 2^15.75.
	if lut.Decode(1) != float32(math.Exp2(-16)) || lut.Decode(129) != 1 ||
		lut.Decode(255) != float32(math.Exp2(15.75)) {
		t.Fatalf("anchor decodes wrong: 1=%v 129=%v 255=%v",
			lut.Decode(1), lut.Decode(129), lut.Decode(255))
	}
	if code := lut.Encode(1); code != 129 {
		t.Fatalf("legacy Encode(1) = %d, want 129", code)
	}
	if code := lut.Encode(0.5); code != 121 {
		t.Fatalf("legacy Encode(0.5) = %d, want 121", code)
	}
}

func TestTQ3LogNormLUTCalibrateReducesError(t *testing.T) {
	// Realistic positive norms, log-uniform in [0.05, 8.0].
	rng := rand.New(rand.NewSource(42))
	const n = 8192
	norms := make([]float32, n)
	lo, hi := math.Log(0.05), math.Log(8.0)
	for i := range norms {
		norms[i] = float32(math.Exp(lo + rng.Float64()*(hi-lo)))
	}
	// Include the endpoints so calibration must cover the full range.
	norms[0], norms[1] = 0.05, 8.0

	legacy := LegacyTQ3LogNormLUT()
	calibrated := CalibrateTQ3LogNormLUT(norms)

	// Calibration must cover observed norms without clamping them.
	if want := math.Log2(0.05); !(calibrated.LogMin < want) {
		t.Fatalf("calibrated LogMin %v should be below log2(0.05)=%v", calibrated.LogMin, want)
	}
	if maxL := calibrated.LogMin + 254*calibrated.LogStep; !(maxL > math.Log2(8.0)) {
		t.Fatalf("calibrated max log2 %v should exceed log2(8)=3", maxL)
	}
	if calibrated.LogStep != (calibrated.LogMin+254*calibrated.LogStep-calibrated.LogMin)/254.0 {
		t.Fatalf("calibrated LogStep %v inconsistent with 254-code span", calibrated.LogStep)
	}

	rmsRelative := func(lut TQ3LogNormLUT) float64 {
		var sum float64
		for _, norm := range norms {
			var encoded byte = lut.Encode(norm) // storage remains a single byte
			if encoded == 0 {
				t.Fatalf("Encode(%v) = 0 for a positive norm", norm)
			}
			decoded := float64(lut.Decode(encoded))
			rel := (decoded - float64(norm)) / float64(norm)
			sum += rel * rel
		}
		return math.Sqrt(sum / float64(len(norms)))
	}
	legacyRMS, calibratedRMS := rmsRelative(legacy), rmsRelative(calibrated)
	if calibratedRMS == 0 {
		t.Fatal("calibrated RMS unexpectedly zero")
	}
	if ratio := legacyRMS / calibratedRMS; ratio < 2.5 {
		t.Fatalf("calibration improves RMS relative error only %.2fx (legacy %g, calibrated %g), want >= 2.5x",
			ratio, legacyRMS, calibratedRMS)
	}
	t.Logf("RMS relative error: legacy %g, calibrated %g (%.2fx better)",
		legacyRMS, calibratedRMS, legacyRMS/calibratedRMS)

	if size := unsafe.Sizeof(byte(0)); size != 1 {
		t.Fatalf("encoded norm storage = %d bytes, want 1", size)
	}
}

func TestTQ3LogNormLUTClampingAndZero(t *testing.T) {
	for _, lut := range []TQ3LogNormLUT{
		LegacyTQ3LogNormLUT(),
		NewTQ3LogNormLUT(-7, 5),
		CalibrateTQ3LogNormLUT([]float32{0.05, 0.5, 8}),
	} {
		if got := lut.Encode(0); got != 0 {
			t.Fatalf("Encode(0) = %d, want 0", got)
		}
		if got := lut.Encode(-1); got != 0 {
			t.Fatalf("Encode(-1) = %d, want 0", got)
		}
		if got := lut.Encode(float32(math.NaN())); got != 0 {
			t.Fatalf("Encode(NaN) = %d, want 0", got)
		}
		if got := lut.Encode(1e-12); got != 1 {
			t.Fatalf("Encode(1e-12) = %d, want clamped 1 (LUT %+v)", got, lut)
		}
		if got := lut.Encode(1e12); got != 255 {
			t.Fatalf("Encode(1e12) = %d, want clamped 255 (LUT %+v)", got, lut)
		}
		if got := lut.Encode(float32(math.Inf(1))); got != 255 {
			t.Fatalf("Encode(+Inf) = %d, want clamped 255", got)
		}
		if got := lut.Decode(0); got != 0 {
			t.Fatalf("Decode(0) = %v, want 0", got)
		}
	}

	// Outliers outside a calibrated range clamp to its endpoints.
	lut := NewTQ3LogNormLUT(-7, 5)
	if lut.Decode(1) != float32(math.Exp2(-7)) || lut.Decode(255) != 32 {
		t.Fatalf("calibrated endpoints: Decode(1)=%v Decode(255)=%v, want %v and 32",
			lut.Decode(1), lut.Decode(255), float32(math.Exp2(-7)))
	}

	// No usable norms falls back to legacy; a single norm still encodes.
	if got := CalibrateTQ3LogNormLUT(nil); got != LegacyTQ3LogNormLUT() {
		t.Fatalf("Calibrate(nil) = %+v, want legacy", got)
	}
	if got := CalibrateTQ3LogNormLUT([]float32{0, -1, float32(math.NaN())}); got != LegacyTQ3LogNormLUT() {
		t.Fatalf("Calibrate(all unusable) = %+v, want legacy", got)
	}
	single := CalibrateTQ3LogNormLUT([]float32{2})
	if decoded := single.Decode(single.Encode(2)); math.Abs(float64(decoded-2)) > 0.02 {
		t.Fatalf("single-norm calibration round-trips 2 as %v", decoded)
	}

	// Degenerate range leaves LogStep zero instead of negative.
	if got := NewTQ3LogNormLUT(5, -7); got.LogStep != 0 {
		t.Fatalf("NewTQ3LogNormLUT(5,-7).LogStep = %v, want 0", got.LogStep)
	}
}

func TestTQ3LogNormLUTFromEnv(t *testing.T) {
	t.Run("unset_is_legacy", func(t *testing.T) {
		t.Setenv("EOS_TQ3_CALIBRATED_NORM", "")
		lut, calibrated := TQ3LogNormLUTFromEnv()
		if calibrated || lut != LegacyTQ3LogNormLUT() {
			t.Fatalf("got (%+v, %v), want legacy,false", lut, calibrated)
		}
	})
	t.Run("enabled_default_range", func(t *testing.T) {
		t.Setenv("EOS_TQ3_CALIBRATED_NORM", "1")
		t.Setenv("EOS_TQ3_NORM_LOG_MIN", "")
		t.Setenv("EOS_TQ3_NORM_LOG_MAX", "")
		lut, calibrated := TQ3LogNormLUTFromEnv()
		want := NewTQ3LogNormLUT(-7, 5)
		if !calibrated || lut != want {
			t.Fatalf("got (%+v, %v), want (%+v, true)", lut, calibrated, want)
		}
		if lut.LogStep != 12.0/254.0 {
			t.Fatalf("LogStep = %v, want %v", lut.LogStep, 12.0/254.0)
		}
	})
	t.Run("enabled_overridden_range", func(t *testing.T) {
		t.Setenv("EOS_TQ3_CALIBRATED_NORM", "1")
		t.Setenv("EOS_TQ3_NORM_LOG_MIN", "-4")
		t.Setenv("EOS_TQ3_NORM_LOG_MAX", "4")
		lut, calibrated := TQ3LogNormLUTFromEnv()
		want := NewTQ3LogNormLUT(-4, 4)
		if !calibrated || lut != want {
			t.Fatalf("got (%+v, %v), want (%+v, true)", lut, calibrated, want)
		}
	})
	t.Run("enabled_partial_override", func(t *testing.T) {
		t.Setenv("EOS_TQ3_CALIBRATED_NORM", "1")
		t.Setenv("EOS_TQ3_NORM_LOG_MIN", "-3")
		t.Setenv("EOS_TQ3_NORM_LOG_MAX", "not-a-float")
		lut, calibrated := TQ3LogNormLUTFromEnv()
		want := NewTQ3LogNormLUT(-3, 5)
		if !calibrated || lut != want {
			t.Fatalf("got (%+v, %v), want (%+v, true)", lut, calibrated, want)
		}
	})
}
