package eosruntime

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"testing"
)

func TestRecurrentMoEIntentDualValidate(t *testing.T) {
	mk := func(emb, unemb []float32) *recurrentMoEIntentProjection {
		s := engineeredIntentScope(1)
		s.Embedding = emb
		s.Unembedding = unemb
		return &recurrentMoEIntentProjection{
			PositiveKey: "word/left",
			NegativeKey: "word/right",
			Gain:        4,
			Embedding:   []float32{1, 0},
			Unembedding: []float32{0, 1},
			Hidden:      []float32{1, -1},
			Scope:       s,
		}
	}
	cases := []struct {
		name    string
		emb     []float32
		unemb   []float32
		wantErr bool
	}{
		{"legacy nil nil", nil, nil, false},
		{"both valid", []float32{1, 0}, []float32{0, 1}, false},
		{"both boundary", []float32{10000, -10000}, []float32{10000, 0}, false},
		{"embedding only", []float32{1, 0}, nil, true},
		{"unembedding only", nil, []float32{0, 1}, true},
		{"both empty", []float32{}, []float32{}, true},
		{"embedding empty unembedding nil", []float32{}, nil, true},
		{"embedding nil unembedding empty", nil, []float32{}, true},
		{"embedding empty unembedding valid", []float32{}, []float32{0, 1}, true},
		{"embedding valid unembedding empty", []float32{1, 0}, []float32{}, true},
		{"embedding long", []float32{1, 0, 0}, []float32{0, 1}, true},
		{"unembedding short", []float32{1, 0}, []float32{0}, true},
		{"both long", []float32{1, 0, 0}, []float32{0, 1, 0}, true},
		{"embedding NaN", []float32{float32(math.NaN()), 0}, []float32{0, 1}, true},
		{"unembedding Inf", []float32{1, 0}, []float32{0, float32(math.Inf(1))}, true},
		{"embedding too large", []float32{10001, 0}, []float32{0, 1}, true},
		{"unembedding too negative", []float32{1, 0}, []float32{-10001, 1}, true},
	}
	for _, tc := range cases {
		p := mk(tc.emb, tc.unemb)
		err := p.validate(2, 2)
		if tc.wantErr && err == nil {
			t.Fatalf("%s: invalid dual scope accepted", tc.name)
		}
		if !tc.wantErr && err != nil {
			t.Fatalf("%s: valid dual scope rejected: %v", tc.name, err)
		}
		if err := p.Scope.validate(2); tc.wantErr && err == nil {
			t.Fatalf("%s: scope-level validation accepted invalid fields", tc.name)
		}
	}

	roundtrip := func(p *recurrentMoEIntentProjection) *recurrentMoEIntentProjection {
		data, err := json.Marshal(p)
		if err != nil {
			t.Fatal(err)
		}
		var decoded recurrentMoEIntentProjection
		if err := json.Unmarshal(data, &decoded); err != nil {
			t.Fatal(err)
		}
		if err := decoded.validate(2, 2); err != nil {
			t.Fatalf("JSON roundtrip invalid: %v (%s)", err, data)
		}
		if decoded.Scope == nil {
			t.Fatal("JSON roundtrip lost scope")
		}
		return &decoded
	}

	legacy := roundtrip(mk(nil, nil))
	if legacy.Scope.Embedding != nil || legacy.Scope.Unembedding != nil {
		t.Fatalf("legacy JSON roundtrip gained dual fields: %v %v", legacy.Scope.Embedding, legacy.Scope.Unembedding)
	}
	active := roundtrip(mk([]float32{1, 0}, []float32{0, 1}))
	if !slices.Equal(active.Scope.Embedding, []float32{1, 0}) {
		t.Fatalf("JSON roundtrip embedding = %v", active.Scope.Embedding)
	}
	if !slices.Equal(active.Scope.Unembedding, []float32{0, 1}) {
		t.Fatalf("JSON roundtrip unembedding = %v", active.Scope.Unembedding)
	}
}

func TestRecurrentMoEIntentDualScores(t *testing.T) {
	const hidden = 2
	const gain = 4.0
	tok := semanticTestTokenizer(t)
	ids := tok.Encode(" left")
	if len(ids) == 0 {
		t.Fatal("test tokenizer produced no ids for left")
	}

	counts := make(map[string]int)
	total := 0
	read := func(name string, row *int64) (SafeTensorData, error) {
		key := fmt.Sprintf("%s/%d", name, *row)
		counts[key]++
		total++
		if counts[key] > 1 {
			return SafeTensorData{}, fmt.Errorf("second read of tensor row %s", key)
		}
		payload := make([]byte, 8)
		x, y := float32(3), float32(4)
		if name == "lm_head.weight" {
			x, y = 4, 3
		}
		binary.LittleEndian.PutUint32(payload[0:], math.Float32bits(x))
		binary.LittleEndian.PutUint32(payload[4:], math.Float32bits(y))
		return SafeTensorData{Shape: []int64{2}, DType: "F32", Bytes: payload}, nil
	}
	resetReads := func() {
		counts = make(map[string]int)
		total = 0
	}
	wantReads := 2 * len(ids)
	verifyReads := func(what string) {
		if total != wantReads {
			t.Fatalf("%s: reads = %d, want %d (%v)", what, total, wantReads, counts)
		}
		for key, n := range counts {
			if n != 1 {
				t.Fatalf("%s: tensor row %s read %d times", what, key, n)
			}
		}
	}

	mkScope := func(offset [3]float32, emb, unemb []float32) *recurrentMoEIntentScope {
		s := engineeredIntentScope(1)
		for i := range s.Output {
			s.Output[i] = 0
		}
		copy(s.Offset, offset[:])
		s.Embedding = emb
		s.Unembedding = unemb
		return s
	}
	// Different rows and directions expose crossed input/output weights.
	mkProj := func(s *recurrentMoEIntentScope) *recurrentMoEIntentProjection {
		p := &recurrentMoEIntentProjection{
			PositiveKey: "word/left",
			NegativeKey: "word/right",
			Gain:        gain,
			Embedding:   []float32{0, 1},
			Unembedding: []float32{0, 1},
			Hidden:      []float32{0, 0},
			Scope:       s,
		}
		if err := p.validate(2, hidden); err != nil {
			t.Fatalf("invalid fixture projection: %v", err)
		}
		return p
	}
	state := []float32{5, -7}
	close := func(a, b float64) bool { return math.Abs(a-b) <= 1e-12 }

	// Independent gate math for logits [0,0,9].
	eNeg9 := math.Exp(-9)
	denom := 2*eNeg9 + 1
	pDesired := eNeg9 / denom
	pExcluded := 1 / denom

	// Active weights pick +3/5 from the input row and -1.5/5 from the
	// output row. Swapping the directions would give a different score.
	evidenceActive := float64(len(ids)) * (3.0/5.0 - 1.5/5.0)
	evidenceBase := float64(len(ids)) * (4.0/5.0 + 3.0/5.0)
	fallbackZ := evidenceBase
	wantActive := gain * math.Tanh(evidenceActive*(pDesired-pExcluded))
	wantFallback := gain * math.Tanh(fallbackZ)
	wantGatedBase := gain * math.Tanh(evidenceBase*(pDesired-pExcluded))

	score := func(p *recurrentMoEIntentProjection, what string) float64 {
		resetReads()
		got, err := p.score("left", tok, read, state, 1)
		if err != nil {
			t.Fatalf("%s: %v", what, err)
		}
		verifyReads(what)
		return got
	}

	active := mkProj(mkScope([3]float32{0, 0, 9}, []float32{1, 0}, []float32{0, -0.5}))
	gotActive := score(active, "active dual")
	if !close(gotActive, wantActive) {
		t.Fatalf("active dual score = %v, want independently computed %v", gotActive, wantActive)
	}
	if math.Abs(gotActive-wantFallback) < 1e-6 {
		t.Fatalf("active dual score %v did not resolve away from fallback %v", gotActive, wantFallback)
	}

	fallbackProj := mkProj(mkScope([3]float32{0, 0, 0}, []float32{1, 0}, []float32{0, -0.5}))
	gotFallback := score(fallbackProj, "fallback gate")
	if !close(gotFallback, wantFallback) {
		t.Fatalf("exclusion-abstained score = %v, want unchanged fallback %v", gotFallback, wantFallback)
	}
	if gotActive == gotFallback {
		t.Fatal("activating dual caller resolved the fallback value")
	}

	original := mkProj(mkScope([3]float32{0, 0, 9}, nil, nil))
	gotOriginal := score(original, "original gated")
	if !close(gotOriginal, wantGatedBase) {
		t.Fatalf("original gated score = %v, want %v", gotOriginal, wantGatedBase)
	}

	sameAsBase := mkProj(mkScope([3]float32{0, 0, 9}, []float32{0, 1}, []float32{0, 1}))
	gotSame := score(sameAsBase, "dual equal to base")
	if gotSame != gotOriginal {
		t.Fatalf("dual equal to base = %v, want exact original %v", gotSame, gotOriginal)
	}
	if !close(gotSame, wantGatedBase) {
		t.Fatalf("dual equal to base = %v, want independently computed %v", gotSame, wantGatedBase)
	}
}
