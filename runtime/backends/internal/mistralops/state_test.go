package mistralops

import (
	"math"
	"testing"
)

func TestProjectionLayout(t *testing.T) {
	// At 33 columns each packed row needs 17 code bytes and either three
	// NVFP4 scales or two MXFP4 scales. No padding between groups.
	for format, stride := range []int{132, 66, 66, 20, 19} {
		size := 2 * 3 * stride
		if err := Validate(size, format, 2, 33, 3, 1, 99); err != nil {
			t.Fatalf("format %d: %v", format, err)
		}
		for _, wrong := range []int{size - 1, size + 1} {
			if Validate(wrong, format, 2, 33, 3, 1, 99) == nil {
				t.Errorf("format %d accepted %d bytes", format, wrong)
			}
		}
	}
	for name, err := range map[string]error{
		"unknown format":      Validate(4, 5, 1, 1, 1, 1, 1),
		"missing group input": Validate(8, 0, 1, 1, 2, 1, 1),
		"empty groups":        Validate(4, 0, 1, 1, 0, 1, 0),
		"output too large":    Validate(8<<20, 0, 1<<20, 1, 2, 1, 2),
		"input too large":     Validate(8<<20, 0, 1, 1<<20, 2, 1, 2<<20),
		"zero gain":           Validate(2, 3, 1, 1, 1, 0, 1),
		"infinite gain":       Validate(2, 3, 1, 1, 1, float32(math.Inf(1)), 1),
		"nonfinite output":    Check([]float32{0, float32(math.NaN())}),
	} {
		if err == nil {
			t.Errorf("accepted %s", name)
		}
	}
}

func TestAttentionLayout(t *testing.T) {
	q, k, v := make([]float32, 16*256), make([]float32, 256), make([]float32, 256)
	mqa := func(pos, capacity int, selection []int) error {
		return ValidateAttention(0, pos, capacity, 16, 256, 0, 1, q, k, v, selection)
	}
	for _, selection := range [][]int{nil, {3, 0}} {
		if err := mqa(3, 1<<20, selection); err != nil {
			t.Fatal(err)
		}
	}
	latent := make([]float32, 320)
	mla := func(value []float32) error {
		return ValidateAttention(1, 0, 1<<20, 32, 256, 64, 1, make([]float32, 32*320), latent, value, nil)
	}
	for _, value := range [][]float32{nil, latent[:256]} {
		if err := mla(value); err != nil {
			t.Fatal(err)
		}
	}
	latent[0] = 1
	for name, err := range map[string]error{
		"separate latent value":  mla(v),
		"capacity exhausted":     mqa(3, 3, nil),
		"overflowing row offset": mqa(0, math.MaxInt32/512+1, nil),
		"empty selection":        mqa(3, 4, []int{}),
		"negative index":         mqa(3, 4, []int{-1}),
		"future index":           mqa(3, 4, []int{0, 4}),
		"short key":              ValidateAttention(0, 0, 1, 16, 256, 0, 1, q, k[:255], v, nil),
		"NaN scale":              ValidateAttention(0, 0, 1, 16, 256, 0, float32(math.NaN()), q, k, v, nil),
		"packed input too large": ValidateAttention(0, 0, 1, 4096, 256, 0, 1, make([]float32, StateWorkspace), k, v, nil),
	} {
		if err == nil {
			t.Errorf("accepted %s", name)
		}
	}
	k[0] = float32(math.Inf(-1))
	if mqa(0, 1, nil) == nil {
		t.Error("accepted nonfinite key")
	}
}

func TestDeltaLayout(t *testing.T) {
	q, k, v := make([]float32, 24*128), make([]float32, 2*24*128), make([]float32, 2*24*64)
	beta, decay := make([]float32, 48), make([]float32, 24)
	delta := func(steps int, keys, rates []float32) error {
		return ValidateDelta(0, 0, 24, 128, 64, steps, q, keys, v, rates, decay)
	}
	beta[47], decay[23] = 1, 1
	if err := delta(2, k, beta); err != nil {
		t.Fatal(err)
	}
	for name, err := range map[string]error{
		"missing step keys":      delta(2, k[:len(q)], beta),
		"missing step rates":     delta(2, k, beta[:24]),
		"overflowing step count": delta(math.MaxInt, k, beta),
		"negative position":      ValidateDelta(0, -1, 24, 128, 64, 2, q, k, v, beta, decay),
	} {
		if err == nil {
			t.Errorf("accepted %s", name)
		}
	}
	for _, rate := range []float32{-1, 1.01, float32(math.NaN())} {
		beta[47] = rate
		if delta(2, k, beta) == nil {
			t.Errorf("accepted beta %g", rate)
		}
	}
	beta[47], decay[23] = 1, float32(math.Inf(1))
	if delta(2, k, beta) == nil {
		t.Error("accepted infinite decay")
	}
}
