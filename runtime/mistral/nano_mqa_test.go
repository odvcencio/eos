package mistral

import (
	"errors"
	"math"
	"slices"
	"testing"
)

func newTestNanoMQA(t *testing.T, capacity int) *nanoMQA {
	t.Helper()
	a, err := newNanoMQA(Config{
		Heads: 2, KVHeads: 1, HeadDim: 2,
		DSA: &DSAConfig{Heads: 2, HeadDim: 2, TopK: 2},
	}, capacity)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

func TestNanoMQAScaledSoftmax(t *testing.T) {
	a := newTestNanoMQA(t, 3)
	// Opposite queries with a large common logit offset exercise stable
	// softmax. Both heads share the same key and value vectors.
	q := []float32{1, 1, -1, -1}
	k := []float32{1000, 0}
	v := []float32{2, 4}
	ik := []float32{2, 0}
	got, err := a.step(q, k, v, nil, ik, nil)
	if err != nil || !slices.Equal(got, []float32{2, 4, 2, 4}) {
		t.Fatalf("first token = %v, %v", got, err)
	}
	// Callers may reuse their projection buffers.
	k[1], v[0], v[1], ik[0] = 1, 12, 9, 1
	p := 1 / (1 + math.Exp(-1/math.Sqrt2))
	want := []float32{float32(2 + 10*p), float32(4 + 5*p), float32(12 - 10*p), float32(9 - 5*p)}
	for i := 1; i <= 2; i++ {
		var iq, iw []float32
		if i == 2 {
			// The newest token has the largest attention logit in head 0,
			// but its index score excludes it from both heads.
			k[1], v[0], v[1], ik[0] = 20, 100, 100, 0
			iq, iw = []float32{1, 0, 0, 1}, []float32{1, 1}
		}
		got, err = a.step(q, k, v, iq, ik, iw)
		if err != nil {
			t.Fatal(err)
		}
		for j, w := range want {
			if math.Abs(float64(got[j]-w)) > 1e-5 {
				t.Fatalf("token %d got %v, want %v", i, got, want)
			}
		}
	}
}

func TestNanoMQASharedIndexKey(t *testing.T) {
	a := newTestNanoMQA(t, 5)
	q, kv := make([]float32, 4), make([]float32, 2)
	iq, iw := []float32{1, 0, 0, 1}, []float32{2, -1}
	// The two index heads score each shared key as 2*relu(x)-relu(y).
	// Equal scores retain the earlier token, even during heap eviction.
	keys := [][]float32{{2, 0}, {3, 2}, {0, -10}, {3, 0}, {4, 2}}
	want := [][]int{nil, nil, {0, 1}, {0, 3}, {3, 4}}
	calls := 0
	a.attend = func(query, key, value []float32, positions []int) ([]float32, error) {
		if len(query) != 4 || len(key) != 2 || len(value) != 2 {
			t.Fatal("invalid hook inputs")
		}
		if (positions == nil) != (want[calls] == nil) || !slices.Equal(positions, want[calls]) {
			t.Fatalf("token %d selected %v, want %v", calls, positions, want[calls])
		}
		calls++
		return []float32{float32(calls), 0, 0, 0}, nil
	}
	for i, key := range keys {
		got, err := a.step(q, kv, kv, iq, key, iw)
		if err != nil || got[0] != float32(i+1) {
			t.Fatalf("token %d got %v, %v", i, got, err)
		}
	}
	if a.keys != nil || a.values != nil || len(a.indexKeys) != 2*len(keys) {
		t.Fatal("hook should retain only one index key per token on CPU")
	}
}

func TestNanoMQAHookRetryAndTruncate(t *testing.T) {
	a := newTestNanoMQA(t, 3)
	q, kv := make([]float32, 4), make([]float32, 2)
	iq, iw := []float32{1, 0, 0, 1}, []float32{1, 1}
	failure := errors.New("attention failed")
	fail := true
	a.attend = func(q, k, v []float32, positions []int) ([]float32, error) {
		if positions != nil {
			if fail {
				return nil, failure
			}
			if !slices.Equal(positions, []int{0, 2}) {
				t.Fatalf("replay selected %v", positions)
			}
		}
		return q, nil
	}
	step := func(score float32) error {
		_, err := a.step(q, kv, kv, iq, []float32{score, 0}, iw)
		return err
	}
	for _, score := range []float32{3, 100} {
		if err := step(score); err != nil {
			t.Fatal(err)
		}
	}
	if err := a.truncate(1); err != nil {
		t.Fatal(err)
	}
	if err := step(1); err != nil {
		t.Fatal(err)
	}
	if err := step(0); !errors.Is(err, failure) {
		t.Fatalf("hook error = %v", err)
	}
	fail = false
	if err := step(2); err != nil {
		t.Fatal(err)
	}
}

func TestNanoMQAValidationAndReplay(t *testing.T) {
	a := newTestNanoMQA(t, 3)
	q, kv := make([]float32, 4), make([]float32, 2)
	iq, iw := []float32{1, 0, 0, 1}, []float32{1, 1}
	for _, value := range []float32{1, 20} {
		if _, err := a.step(q, kv, []float32{value, 0}, nil, kv, nil); err != nil {
			t.Fatal(err)
		}
	}
	for _, tc := range []struct {
		name                string
		q, k, v, iq, ik, iw []float32
	}{
		{"query", nil, kv, kv, iq, kv, iw},
		{"key", q, q, kv, iq, kv, iw},
		{"value", q, kv, q, iq, kv, iw},
		{"index key per head", q, kv, kv, iq, q, iw},
		{"missing index query", q, kv, kv, nil, kv, iw},
		{"missing weights", q, kv, kv, iq, kv, nil},
		{"infinite weight", q, kv, kv, iq, kv, []float32{float32(math.Inf(1)), 0}},
		{"NaN index key", q, kv, kv, iq, []float32{0, float32(math.NaN())}, iw},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := a.step(tc.q, tc.k, tc.v, tc.iq, tc.ik, tc.iw); err == nil {
				t.Fatal("accepted invalid input")
			}
		})
	}
	if a.truncate(-1) == nil || a.truncate(3) == nil {
		t.Fatal("accepted invalid truncation")
	}
	if err := a.truncate(1); err != nil {
		t.Fatal(err)
	}
	for _, value := range []float32{5, 100} {
		// All scores tie, so the first two values survive sparse selection.
		got, err := a.step(q, kv, []float32{value, 0}, iq, kv, iw)
		if err != nil || !slices.Equal(got, []float32{3, 0, 3, 0}) {
			t.Fatalf("after replay got %v, %v", got, err)
		}
	}
	if _, err := a.step(q, kv, kv, iq, kv, iw); err == nil {
		t.Fatal("accepted token over capacity")
	}
	if err := a.truncate(0); err != nil {
		t.Fatal(err)
	}
	if got, err := a.step(q, kv, iw, nil, kv, nil); err != nil || !slices.Equal(got, []float32{1, 1, 1, 1}) {
		t.Fatalf("after reset got %v, %v", got, err)
	}
}

func TestNanoMQAInvalidShape(t *testing.T) {
	c := Config{Heads: 1, HeadDim: 2, MaxContext: 3, DSA: &DSAConfig{Heads: 2, HeadDim: 2, TopK: 1}}
	for _, capacity := range []int{0, 4} {
		if _, err := newNanoMQA(c, capacity); err == nil {
			t.Fatalf("accepted capacity %d", capacity)
		}
	}
	c.DSA.HeadDim = math.MaxUint64
	if _, err := newNanoMQA(c, 1); err == nil {
		t.Fatal("accepted overflowing index dimensions")
	}
}
