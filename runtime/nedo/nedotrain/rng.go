package nedotrain

import (
	"math/rand/v2"
)

// RNG is the trainer's seeded random source. It wraps a PCG generator so a run
// is reproducible from its seed. It is not safe for concurrent use.
type RNG struct {
	r *rand.Rand
}

// NewRNG returns a generator seeded with seed.
func NewRNG(seed uint64) *RNG {
	return &RNG{r: rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))}
}

// Float64 returns a uniform value in [0, 1).
func (g *RNG) Float64() float64 { return g.r.Float64() }

// Uniform returns a uniform value in [lo, hi).
func (g *RNG) Uniform(lo, hi float64) float64 { return lo + (hi-lo)*g.r.Float64() }

// Intn returns a uniform integer in [0, n). It panics if n <= 0.
func (g *RNG) Intn(n int) int { return g.r.IntN(n) }

// IntRange returns a uniform integer in [lo, hi).
func (g *RNG) IntRange(lo, hi int) int { return lo + g.r.IntN(hi-lo) }

// Normal returns a standard normal value.
func (g *RNG) Normal() float64 { return g.r.NormFloat64() }

// Bool returns true with probability 1/2.
func (g *RNG) Bool() bool { return g.r.IntN(2) == 1 }

// Perm returns a random permutation of [0, n).
func (g *RNG) Perm(n int) []int { return g.r.Perm(n) }
