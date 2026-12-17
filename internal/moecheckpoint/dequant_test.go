package moecheckpoint

import (
	"math"
	"testing"
)

func refE4M3(b byte) float32 {
	sign := b >> 7
	exp, mant := (b>>3)&15, b&7
	if exp == 15 && mant == 7 {
		return float32(math.NaN())
	}
	var x float32
	if exp == 0 {
		x = float32(math.Ldexp(float64(mant)/8, -6))
	} else {
		x = float32(math.Ldexp(1+float64(mant)/8, int(exp)-7))
	}
	if sign != 0 {
		x = -x
	}
	return x
}

func refBF16(f float32) float32 {
	bits := math.Float32bits(f)
	if math.IsNaN(float64(f)) {
		return math.Float32frombits((bits & 0xffff0000) | 0x00400000)
	}
	if math.IsInf(float64(f), 0) {
		return f
	}
	bits += 0x7fff + ((bits >> 16) & 1)
	return math.Float32frombits(bits & 0xffff0000)
}

func TestDecodeF8E4M3FNAllBytes(t *testing.T) {
	for i := 0; i < 256; i++ {
		got, want := DecodeF8E4M3FN(byte(i)), refE4M3(byte(i))
		if math.IsNaN(float64(want)) {
			if !math.IsNaN(float64(got)) {
				t.Fatalf("%02x: got %v, want NaN", i, got)
			}
			continue
		}
		if math.Float32bits(got) != math.Float32bits(want) {
			t.Fatalf("%02x: got %08x, want %08x", i, math.Float32bits(got), math.Float32bits(want))
		}
	}
	if math.Float32bits(DecodeF8E4M3FN(0x80)) != 0x80000000 {
		t.Fatal("negative zero lost")
	}
}

func TestDequantizeNVFP4MatrixAllNibbles(t *testing.T) {
	codes := make([]byte, 16)
	for i := range codes {
		codes[i] = byte((i*2+1)<<4 | (i*2)&15)
	}
	scales := []byte{0x38, 0x38}
	got, err := DequantizeNVFP4Matrix(codes, scales, 3, 1, 1, 32)
	if err != nil {
		t.Fatal(err)
	}
	for i := range got {
		n := byte(i & 15)
		mag := [...]float32{0, .5, 1, 1.5, 2, 3, 4, 6, math.Float32frombits(0x80000000), -.5, -1, -1.5, -2, -3, -4, -6}
		want := refBF16(mag[n] * refE4M3(scales[0]) * 3)
		if math.Float32bits(got[i]) != math.Float32bits(want) {
			t.Fatalf("%d: got %08x want %08x", i, math.Float32bits(got[i]), math.Float32bits(want))
		}
	}
}

func TestDequantizeMXFP8MatrixReference(t *testing.T) {
	weights := make([]byte, 64)
	for i := range weights {
		weights[i] = byte(i * 7)
	}
	scales := []byte{120, 130}
	got, err := DequantizeMXFP8Matrix(weights, scales, 2, 32)
	if err != nil {
		t.Fatal(err)
	}
	for i := range got {
		factor := float32(math.Exp2(float64(scales[i/32]) - 127))
		want := refBF16(refE4M3(weights[i]) * factor)
		if math.Float32bits(got[i]) != math.Float32bits(want) {
			t.Fatalf("%d: got %08x want %08x", i, math.Float32bits(got[i]), math.Float32bits(want))
		}
	}
}
