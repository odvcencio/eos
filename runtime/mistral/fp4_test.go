package mistral

import (
	"math"
	"math/rand/v2"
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

func TestNVFP4ZeroBlock(t *testing.T) {
	v, err := NVFP4MatVec([]byte{0x77}, []byte{0}, 1, []float32{2, 4}, 1, 2)
	if err != nil || v[0] != 0 {
		t.Fatalf("zero block: %v %v", v, err)
	}
}

// scalarFP4MatVec retains the original, one-nibble-at-a-time evaluation for
// comparison with the packed pair loop. Inputs come from valid test fixtures.
func scalarFP4MatVec(packed, scales []byte, multiplier float32, x []float32, rows, block int) []float32 {
	cols := len(x)
	stride, groups := (cols+1)/2, (cols+block-1)/block
	out := make([]float32, rows)
	for row := range rows {
		var sum float32
		for group := range groups {
			s := scales[row*groups+group]
			var factor float32
			if block == 16 {
				factor, _ = decodeE4M3FNScale(s)
			} else {
				factor = float32(math.Ldexp(1, int(s)-127))
			}
			for c := group * block; c < min((group+1)*block, cols); c++ {
				n := packed[row*stride+c/2] >> (4 * (c % 2)) & 15
				sum += decodeE2M1(n) * factor * multiplier * x[c]
			}
		}
		out[row] = sum
	}
	return out
}

func fp4Fixture(rows, cols, block int) ([]byte, []byte, []float32) {
	rng := rand.New(rand.NewPCG(uint64(cols), uint64(block)))
	packed := make([]byte, rows*((cols+1)/2))
	scales := make([]byte, rows*((cols+block-1)/block))
	x := make([]float32, cols)
	for i := range packed {
		packed[i] = byte(rng.Uint32())
	}
	for i := range scales {
		if block == 16 {
			scales[i] = byte(rng.IntN(127))
		} else {
			// Avoid overflow when summing the largest UE8M0 exponents.
			scales[i] = byte(rng.IntN(240))
		}
	}
	scales[0] = 0
	for i := range x {
		x[i] = 2*rng.Float32() - 1
	}
	return packed, scales, x
}

func TestFP4MatVecScalarParity(t *testing.T) {
	const rows = 13
	for _, block := range []int{16, 32} {
		for _, cols := range []int{1, 2, 3, 15, 16, 17, 30, 31, 32, 33, 63, 64, 65, 129, 4096} {
			packed, scales, x := fp4Fixture(rows, cols, block)
			var got []float32
			var err error
			multiplier := float32(1)
			if block == 16 {
				multiplier = 1.0 / 8096
				got, err = NVFP4MatVec(packed, scales, multiplier, x, rows, cols)
			} else {
				got, err = MXFP4MatVec(packed, scales, x, rows, cols)
			}
			if err != nil {
				t.Fatal(err)
			}
			want := scalarFP4MatVec(packed, scales, multiplier, x, rows, block)
			for row := range rows {
				if math.Float32bits(got[row]) != math.Float32bits(want[row]) {
					t.Fatalf("block %d cols %d row %d: got %v, want %v", block, cols, row, got[row], want[row])
				}
			}
		}
	}
}

func BenchmarkNVFP4MatVec(b *testing.B) {
	const rows, cols = 2048, 4096
	const multiplier = 1.0 / 8096
	packed, scales, x := fp4Fixture(rows, cols, 16)
	b.Run("scalar", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(int64(len(packed) + len(scales)))
		for b.Loop() {
			scalarFP4MatVec(packed, scales, multiplier, x, rows, 16)
		}
	})
	b.Run("packed", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(int64(len(packed) + len(scales)))
		for b.Loop() {
			if _, err := NVFP4MatVec(packed, scales, multiplier, x, rows, cols); err != nil {
				b.Fatal(err)
			}
		}
	})
}
