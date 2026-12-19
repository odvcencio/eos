package mistral

import (
	"math"
	"testing"
)

func TestNVFP4MatVecGolden(t *testing.T) {
	// Values are [1, -1, 2, -2] and [0.5, -0.5, 1, -1].
	packed := []byte{0xa2, 0xc4, 0x91, 0xa2}
	got, err := NVFP4MatVec(packed, []byte{0x38, 0x40}, 0.5, []float32{1, 2, 2, 0.5}, 2, 4)
	if err != nil {
		t.Fatal(err)
	}
	// Row sums are 2 and 1 before applying block and tensor scales.
	if got[0] != 1 || got[1] != 1 {
		t.Fatalf("got %v, want [1 1]", got)
	}
}

func TestMXFP4MatVecMultipleBlocks(t *testing.T) {
	packed := make([]byte, 34) // 2 rows x 33 columns
	// First and last values in each row are +1; all others are zero.
	packed[0], packed[16], packed[17], packed[33] = 2, 0xf2, 2, 0xf2
	scales := []byte{127, 128, 127, 126}
	x := make([]float32, 33)
	for i := range x {
		x[i] = 1
	}
	got, err := MXFP4MatVec(packed, scales, x, 2, 33)
	if err != nil {
		t.Fatal(err)
	}
	if got[0] != 3 || got[1] != 1.5 {
		t.Fatalf("got %v, want [3 1.5]", got)
	}
}

func TestFP4E2M1Boundaries(t *testing.T) {
	want := []float32{0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6}
	for i, w := range want {
		if got := decodeE2M1(byte(i)); got != w {
			t.Errorf("decodeE2M1(%x) = %v, want %v", i, got, w)
		}
	}
}

func TestNVFP4RejectsInvalidInputs(t *testing.T) {
	cases := []struct {
		name string
		p, s []byte
		x    []float32
		r, c int
		m    float32
	}{
		{"wrong-packed", []byte{0, 0}, []byte{0x38}, []float32{1}, 1, 1, 1},
		{"wrong-scale", []byte{0}, nil, []float32{1}, 1, 1, 1},
		{"zero-scale", []byte{0}, []byte{0}, []float32{1}, 1, 1, 1},
		{"negative-scale", []byte{0}, []byte{0xb8}, []float32{1}, 1, 1, 1},
		{"nan-multiplier", []byte{0}, []byte{0x38}, []float32{1}, 1, 1, float32(math.NaN())},
		{"wrong-x", []byte{0}, []byte{0x38}, nil, 1, 1, 1},
		{"zero-rows", nil, nil, []float32{1}, 0, 1, 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := NVFP4MatVec(tc.p, tc.s, tc.m, tc.x, tc.r, tc.c); err == nil {
				t.Fatal("expected error")
			}
		})
	}
}

func TestMXFP4RejectsReservedScaleAndShapes(t *testing.T) {
	if _, err := MXFP4MatVec([]byte{0}, []byte{0xff}, []float32{1}, 1, 1); err == nil {
		t.Fatal("expected reserved scale error")
	}
	if _, err := MXFP4MatVec([]byte{0}, []byte{127}, []float32{1}, 1, 2); err == nil {
		t.Fatal("expected exact shape validation error")
	}
}
