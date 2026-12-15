package eosruntime

import (
	"fmt"
	"math"
)

// recurrentMoEIntentScope holds a frozen word-level bidirectional tanh RNN.
// Each flat matrix is row-major, with the forward direction first.
type recurrentMoEIntentScope struct {
	Width     int       `json:"width"`
	Input     []float32 `json:"input"`
	Recurrent []float32 `json:"recurrent"`
	Bias      []float32 `json:"bias"`
	Output    []float32 `json:"output"`
	Offset    []float32 `json:"offset"`

	// Optional word weights for contrasts, distinct from the whole-question score.
	Embedding   []float32 `json:"embedding,omitempty"`
	Unembedding []float32 `json:"unembedding,omitempty"`

	// Optional calibration. Zero MinMass and a missing MinPeak reproduce
	// the previous gate (peak threshold 0.8).
	MinMass float64  `json:"min_mass"`
	MinPeak *float64 `json:"min_peak"`
}

func (s *recurrentMoEIntentScope) validate(hidden int) error {
	if s == nil {
		return nil
	}
	if (s.Width != 12 && s.Width != 24) || hidden <= 0 {
		return fmt.Errorf("invalid RecurrentMoE intent scope")
	}
	if !(s.MinMass >= 0 && s.MinMass <= 0.5) {
		return fmt.Errorf("invalid RecurrentMoE intent scope min_mass")
	}
	if s.MinPeak != nil && !(*s.MinPeak >= 0 && *s.MinPeak <= 1) {
		return fmt.Errorf("invalid RecurrentMoE intent scope min_peak")
	}
	w := s.Width
	for _, e := range []struct {
		t []float32
		n int
	}{
		{s.Input, 2 * w * hidden}, {s.Recurrent, 2 * w * w},
		{s.Bias, 2 * w}, {s.Output, 6 * w}, {s.Offset, 3},
	} {
		if len(e.t) != e.n {
			return fmt.Errorf("invalid RecurrentMoE intent scope width")
		}
		for _, v := range e.t {
			if !(math.Abs(float64(v)) <= 1e4) {
				return fmt.Errorf("invalid RecurrentMoE intent scope weight")
			}
		}
	}
	if s.Embedding != nil || s.Unembedding != nil {
		for _, vec := range [][]float32{s.Embedding, s.Unembedding} {
			if len(vec) != hidden {
				return fmt.Errorf("invalid RecurrentMoE intent scope embedding width")
			}
			for _, v := range vec {
				if !(math.Abs(float64(v)) <= 1e4) {
					return fmt.Errorf("invalid RecurrentMoE intent scope embedding weight")
				}
			}
		}
	}
	return nil
}

// score tags the qualifier in both directions. Keep the original projection
// unless a word is confidently excluded. The signed score cancels evidence
// shared by both alternatives. Tensor dimensions are validated at load time.
func (s *recurrentMoEIntentScope) score(x [][]float64, evidence []float64, fallback float64) float64 {
	if s == nil || len(x) == 0 {
		return fallback
	}
	w, n, hdim := s.Width, len(x), len(x[0])
	hs := [][]float64{make([]float64, n*w), make([]float64, n*w)}
	for d := 0; d < 2; d++ {
		h, nh := make([]float64, w), make([]float64, w)
		for ii := 0; ii < n; ii++ {
			t := ii
			if d == 1 {
				t = n - 1 - ii
			}
			for i := 0; i < w; i++ {
				v := float64(s.Bias[d*w+i])
				ib, rb := (d*w+i)*hdim, (d*w+i)*w
				for j := 0; j < hdim; j++ {
					v += float64(s.Input[ib+j]) * x[t][j]
				}
				for j := 0; j < w; j++ {
					v += float64(s.Recurrent[rb+j]) * h[j]
				}
				nh[i] = math.Tanh(v)
			}
			h, nh = nh, h
			copy(hs[d][t*w:], h)
		}
	}
	maxExcluded, z, sumDesired, sumExcluded := 0.0, 0.0, 0.0, 0.0
	for t := 0; t < n; t++ {
		var logits, p [3]float64
		for c := 0; c < 3; c++ {
			v := float64(s.Offset[c])
			for j := 0; j < w; j++ {
				v += float64(s.Output[c*2*w+j])*hs[0][t*w+j] +
					float64(s.Output[c*2*w+w+j])*hs[1][t*w+j]
			}
			logits[c] = v
		}
		m := math.Max(logits[0], math.Max(logits[1], logits[2]))
		sum := 0.0
		for c := 0; c < 3; c++ {
			p[c] = math.Exp(logits[c] - m)
			sum += p[c]
		}
		for c := 0; c < 3; c++ {
			p[c] /= sum
		}
		maxExcluded = math.Max(maxExcluded, p[2])
		sumDesired += p[1]
		sumExcluded += p[2]
		z += evidence[t] * (p[1] - p[2])
	}

	peak := 0.8
	if s.MinPeak != nil {
		peak = *s.MinPeak
	}
	if maxExcluded < peak ||
		math.Min(sumDesired, sumExcluded)/float64(n) < s.MinMass {
		return fallback
	}
	return z
}
