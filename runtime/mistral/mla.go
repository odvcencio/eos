package mistral

import (
	"fmt"
	"math"
)

// MLA keeps the normalized latent and one rotated key per position.
// It never materializes the per-head K/V history.
type MLA struct {
	heads, nope, rope, value, rank int
	capacity, length               int
	latent, rotary                 []float32
	yarn                           YaRNConfig
}

// NewMLA creates an empty causal cache. Storage grows as positions are used.
func NewMLA(c Config, capacity int) (*MLA, error) {
	if c.Heads == 0 || c.NopeDim == 0 || c.RopeDim == 0 || c.RopeDim%2 != 0 || c.ValueDim == 0 || c.KVRank == 0 || capacity <= 0 || (c.MaxContext != 0 && uint64(capacity) > c.MaxContext) ||
		c.NopeDim > math.MaxUint64-c.RopeDim || c.NopeDim > math.MaxUint64-c.ValueDim {
		return nil, fmt.Errorf("mistral: invalid MLA shape or capacity")
	}
	for _, shape := range [][]uint64{{c.Heads, c.NopeDim + c.RopeDim}, {c.Heads, c.NopeDim + c.ValueDim, c.KVRank}, {uint64(capacity), c.RopeDim}, {uint64(capacity), c.KVRank}} {
		if n, err := product(shape...); err != nil || n > math.MaxInt/8 {
			return nil, fmt.Errorf("mistral: MLA dimensions overflow")
		}
	}
	m := &MLA{heads: int(c.Heads), nope: int(c.NopeDim), rope: int(c.RopeDim), value: int(c.ValueDim), rank: int(c.KVRank), capacity: capacity}
	if y := c.YaRN; y != nil {
		if !(y.Factor >= 1 && y.Alpha > 0 && y.Beta >= y.Alpha) || math.IsInf(y.Beta, 0) || math.IsInf(y.Factor, 0) || y.OriginalMax == 0 || y.ApplyScale {
			return nil, fmt.Errorf("mistral: invalid or unsupported YaRN parameters")
		}
		m.yarn = *y
	}
	return m, nil
}

// Native Mistral stores adjacent real/imaginary pairs in both Q and K.
// Small 4 applies the YaRN magnitude correction to the whole softmax score.
func (m *MLA) rotations(theta float64) []float64 {
	y := m.yarn
	var lo, hi float64
	if y.Factor > 1 {
		correction := func(b float64) float64 {
			return float64(m.rope) * math.Log(float64(y.OriginalMax)/(2*math.Pi*b)) / (2 * math.Log(theta))
		}
		lo = max(0, math.Floor(correction(y.Beta)))
		hi = min(float64(m.rope-1), math.Ceil(correction(y.Alpha)))
		if lo == hi {
			hi += .001
		}
	}
	rot := make([]float64, m.rope)
	for i := 0; i < m.rope; i += 2 {
		angle := float64(m.length) * math.Pow(theta, -float64(i)/float64(m.rope))
		if y.Factor > 1 {
			ramp := min(1, max(0, (float64(i/2)-lo)/(hi-lo)))
			angle *= 1 - ramp + ramp/y.Factor
		}
		rot[i+1], rot[i] = math.Sincos(angle)
	}
	return rot
}

func rotatePairs(out, in []float32, rot []float64) {
	for j := 0; j < len(rot); j += 2 {
		x, y := float64(in[j]), float64(in[j+1])
		out[j] = float32(x*rot[j] - y*rot[j+1])
		out[j+1] = float32(x*rot[j+1] + y*rot[j])
	}
}

// Step consumes one position. kvB is [heads, nope+value, rank]. The key
// projection is absorbed into Q and the value projection runs after reduction.
func (m *MLA) Step(q, kv, kRope, kvB []float32, theta, scale float64) ([]float32, error) {
	if m == nil || m.length >= m.capacity || len(q) != m.heads*(m.nope+m.rope) || len(kv) != m.rank || len(kRope) != m.rope || len(kvB) != m.heads*(m.nope+m.value)*m.rank {
		return nil, fmt.Errorf("mistral: invalid MLA inputs or cache full")
	}
	if !(theta > 1 && scale > 0) || math.IsInf(theta, 0) || math.IsInf(scale, 0) {
		return nil, fmt.Errorf("mistral: invalid rotary theta or attention scale")
	}
	rot := m.rotations(theta)
	// Commit history only once all heads have produced finite results.
	latents := append(m.latent, kv...)
	keys := append(m.rotary, kRope...)
	rotatePairs(keys[m.length*m.rope:], kRope, rot)
	query := make([]float32, m.rope)
	absorbed := make([]float64, m.rank)
	reduced := make([]float64, m.rank)
	scores := make([]float64, m.length+1)
	out := make([]float32, m.heads*m.value)
	for h := 0; h < m.heads; h++ {
		clear(absorbed)
		clear(reduced)
		head := q[h*(m.nope+m.rope):]
		w := kvB[h*(m.nope+m.value)*m.rank:]
		for d, v := range head[:m.nope] {
			for j, a := range w[d*m.rank : (d+1)*m.rank] {
				absorbed[j] += float64(a) * float64(v)
			}
		}
		rotatePairs(query, head[m.nope:], rot)
		peak := math.Inf(-1)
		for t := range scores {
			var dot float64
			for j, a := range absorbed {
				dot += a * float64(latents[t*m.rank+j])
			}
			for j, a := range query {
				dot += float64(a) * float64(keys[t*m.rope+j])
			}
			scores[t] = dot * scale
			peak = max(peak, scores[t])
		}
		sum := 0.0
		for t, s := range scores {
			a := math.Exp(s - peak)
			sum += a
			for j, v := range latents[t*m.rank : (t+1)*m.rank] {
				reduced[j] += a * float64(v)
			}
		}
		for d := 0; d < m.value; d++ {
			var v float64
			base := (m.nope + d) * m.rank
			for j, a := range reduced {
				v += a * float64(w[base+j])
			}
			out[h*m.value+d] = float32(v / sum)
			if !finite(out[h*m.value+d]) {
				return nil, fmt.Errorf("mistral: non-finite attention output")
			}
		}
	}
	m.length++
	m.latent, m.rotary = latents, keys
	return out, nil
}

// Reset clears all cached positions.
func (m *MLA) Reset() { _ = m.Truncate(0) }

// Truncate keeps the first n positions for replay after speculative rejection.
func (m *MLA) Truncate(n int) error {
	if m == nil || n < 0 || n > m.length {
		return fmt.Errorf("mistral: invalid MLA cache truncation")
	}
	m.length = n
	m.latent = m.latent[:n*m.rank]
	m.rotary = m.rotary[:n*m.rope]
	return nil
}

// Len returns the number of cached tokens.
func (m *MLA) Len() int { return m.length }
