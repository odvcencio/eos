package mistral

import (
	"math"
	"testing"
)

func TestMLAIncrementalDenseParity(t *testing.T) {
	c := Config{Heads: 2, NopeDim: 2, RopeDim: 4, ValueDim: 2, KVRank: 3}
	m, err := NewMLA(c, 4)
	if err != nil {
		t.Fatal(err)
	}
	keys := make([][]float64, 0)
	vals := make([][]float64, 0)
	for pos := 0; pos < 3; pos++ {
		q := []float32{.2, .4, .1, .3, .5, .1, .2, .6, .3, -.5, .4, .8}
		kv := []float32{float32(pos + 1), .5, float32(pos) * .3}
		kr := []float32{.1, float32(pos) * .2, .3, .4}
		b := make([]float32, 2*4*3)
		for i := range b {
			b[i] = float32(i+1) * .03
		}
		got, e := m.Step(q, kv, kr, b, 10000, .5)
		if e != nil {
			t.Fatal(e)
		}
		// Independent dense expansion: project compressed keys/values, rotate keys,
		// then perform causal scaled attention for every head.
		for h := 0; h < 2; h++ {
			base := h * 12
			key := make([]float64, 6)
			value := make([]float64, 2)
			for d := 0; d < 2; d++ {
				for r := 0; r < 3; r++ {
					key[d] += float64(b[base+d*3+r]) * float64(kv[r])
				}
			}
			for r := 0; r < 4; r++ {
				key[2+r] = float64(kr[r])
			}
			for d := 0; d < 2; d++ {
				for r := 0; r < 3; r++ {
					value[d] += float64(b[base+(2+d)*3+r]) * float64(kv[r])
				}
			}
			for i := 0; i < 2; i++ {
				j := 2*i + 1
				a := float64(pos) / math.Pow(10000, float64(2*i)/4)
				x, y := key[2+2*i], key[2+j]
				key[2+2*i] = x*math.Cos(a) - y*math.Sin(a)
				key[2+j] = x*math.Sin(a) + y*math.Cos(a)
			}
			keys = append(keys, key)
			vals = append(vals, value)
		}
		want := make([]float64, 4)
		for h := 0; h < 2; h++ {
			scores := make([]float64, pos+1)
			mx := math.Inf(-1)
			for t := 0; t <= pos; t++ {
				for d := 0; d < 2; d++ {
					scores[t] += float64(q[h*6+d]) * keys[t*2+h][d]
				}
				for d := 0; d < 4; d += 2 {
					a := float64(pos) * math.Pow(10000, -float64(d)/4)
					x, y := float64(q[h*6+2+d]), float64(q[h*6+3+d])
					scores[t] += (x*math.Cos(a)-y*math.Sin(a))*keys[t*2+h][2+d] + (x*math.Sin(a)+y*math.Cos(a))*keys[t*2+h][3+d]
				}
				scores[t] *= .5
				if scores[t] > mx {
					mx = scores[t]
				}
			}
			den := 0.0
			for t := range scores {
				scores[t] = math.Exp(scores[t] - mx)
				den += scores[t]
			}
			for t, s := range scores {
				for d := 0; d < 2; d++ {
					want[h*2+d] += s / den * vals[t*2+h][d]
				}
			}
		}
		for i, x := range got {
			if math.Abs(float64(x)-want[i]) > 1e-5 {
				t.Fatalf("step %d output %d: got %g want %g", pos, i, x, want[i])
			}
		}
	}
	if err := m.Truncate(1); err != nil || m.Len() != 1 {
		t.Fatalf("truncate: len=%d err=%v", m.Len(), err)
	}
	m.Reset()
	if m.Len() != 0 {
		t.Fatal("reset did not clear cache")
	}
}

func TestMLARejectsInvalidInputs(t *testing.T) {
	if _, err := NewMLA(Config{}, 1); err == nil {
		t.Fatal("accepted invalid config")
	}
	m, _ := NewMLA(Config{Heads: 1, NopeDim: 1, RopeDim: 2, ValueDim: 1, KVRank: 1}, 1)
	if _, err := m.Step(nil, nil, nil, nil, 10000, 1); err == nil {
		t.Fatal("accepted invalid input")
	}
}
