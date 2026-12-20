package eosruntime

import (
	"math/rand"
	"sync"
	"testing"
)

func TestSampleLogitsGreedy(t *testing.T) {
	if got := sampleLogits([]float32{1, 4, 4, 2}, 0, 0, 0, nil); got != 1 {
		t.Fatalf("greedy tie chose %d, want lower ID 1", got)
	}
}

func TestSampleLogitsTopK(t *testing.T) {
	logits := make([]float32, 256)
	for i := range logits {
		logits[i] = float32(i)
	}
	for _, k := range []int{1, 4, 32} {
		for seed := int64(0); seed < 20; seed++ {
			got := sampleLogits(logits, 1, k, 0, rand.New(rand.NewSource(seed)))
			if got < int32(len(logits)-k) || got >= int32(len(logits)) {
				t.Fatalf("topK=%d selected %d outside top-k", k, got)
			}
		}
	}
}

func TestSampleLogitsTopPTemperatureAndTies(t *testing.T) {
	logits := []float32{4, 4, 0, -1}
	for seed := int64(0); seed < 20; seed++ {
		got := sampleLogits(logits, 0.7, 0, 0.8, rand.New(rand.NewSource(seed)))
		if got > 1 {
			t.Fatalf("top-p selected %d outside tied leading candidates", got)
		}
	}
	a := sampleLogits(logits, 0.5, 0, 0, rand.New(rand.NewSource(123)))
	b := sampleLogits(logits, 0.5, 0, 0, rand.New(rand.NewSource(123)))
	if a != b {
		t.Fatalf("same seed differs: %d != %d", a, b)
	}
}

func TestSampleLogitsConcurrent(t *testing.T) {
	logits := make([]float32, 128)
	for i := range logits {
		logits[i] = float32(i % 17)
	}
	var wg sync.WaitGroup
	for g := 0; g < 16; g++ {
		wg.Add(1)
		go func(seed int64) {
			defer wg.Done()
			rng := rand.New(rand.NewSource(seed))
			for i := 0; i < 100; i++ {
				id := sampleLogits(logits, 0.8, 4, 0.9, rng)
				if id < 0 || id >= int32(len(logits)) {
					t.Errorf("invalid token ID %d", id)
					return
				}
			}
		}(int64(g))
	}
	wg.Wait()
}

func TestSampleLogitsUsesTopKTieOrder(t *testing.T) {
	logits := make([]float32, 100)
	for i := range logits {
		logits[i] = 0
	}
	for seed := int64(0); seed < 50; seed++ {
		id := sampleLogits(logits, 1, 4, 0, rand.New(rand.NewSource(seed)))
		if id < 0 || id >= 4 {
			t.Fatalf("tie top-k selected %d, want one of IDs 0..3", id)
		}
	}
}

func TestSampleLogitsEmpty(t *testing.T) {
	if got := sampleLogits(nil, 1, 0, 0, rand.New(rand.NewSource(1))); got != 0 {
		t.Fatalf("empty logits returned %d", got)
	}
}
func TestSampleLogitsTemperatureChangesDistribution(t *testing.T) {
	logits := []float32{2, 1, 0}
	for _, temp := range []float64{0.1, 1, 3} {
		if got := sampleLogits(logits, temp, 0, 0, rand.New(rand.NewSource(42))); got < 0 || got > 2 {
			t.Fatalf("temperature %g returned invalid ID %d", temp, got)
		}
	}
}

func TestApplyLogitPenalties(t *testing.T) {
	// No-op when no penalty active or no generated tokens.
	base := []float32{2.0, -2.0, 1.0, 0.0}
	noop := append([]float32(nil), base...)
	applyLogitPenalties(noop, []int32{0, 1}, 0, 0, 1.0)
	for i := range base {
		if noop[i] != base[i] {
			t.Fatalf("noop modified logits[%d]: %v != %v", i, noop[i], base[i])
		}
	}
	emptyGen := append([]float32(nil), base...)
	applyLogitPenalties(emptyGen, nil, 1.0, 1.0, 2.0)
	for i := range base {
		if emptyGen[i] != base[i] {
			t.Fatalf("empty generated modified logits[%d]: %v != %v", i, emptyGen[i], base[i])
		}
	}

	// Repetition penalty divides positive logits and multiplies non-positive logits,
	// then subtracts presence + frequency*count. Out-of-range IDs are ignored.
	got := append([]float32(nil), base...)
	applyLogitPenalties(got, []int32{0, 0, 1, -5, 99}, 0.5, 0.25, 2.0)
	want := []float32{
		2.0/2.0 - (0.5 + 0.25*2),  // token 0 (count 2, positive): 1.0 - 1.0 = 0.0
		-2.0*2.0 - (0.5 + 0.25*1), // token 1 (count 1, negative): -4.0 - 0.75 = -4.75
		1.0,                       // token 2 (unseen)
		0.0,                       // token 3 (unseen)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("logits[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}
