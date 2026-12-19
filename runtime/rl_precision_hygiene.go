package eosruntime

import (
	"math"
	"sort"
	"strings"
)

// ShouldPinFP32ControlPlane identifies sensitive control-plane tensors whose
// silent BF16 downcast causes severe logit drift (e.g. message_gate.down_proj,
// attention output gate, MoE routers). Keep these pinned in FP32.
func ShouldPinFP32ControlPlane(tensorName string) bool {
	n := strings.ToLower(tensorName)
	return strings.Contains(n, "message_gate.down_proj") ||
		strings.Contains(n, "self_attn.gate_proj") ||
		strings.Contains(n, "router") ||
		strings.Contains(n, "mlp.gate.weight")
}

// MuseGlimmerLoRATarget returns true ONLY for the 7 standard adapted projections
// (q/k/v/o, mlp.{gate,up,down}), deliberately skipping attention output gate and vision_tower.
func MuseGlimmerLoRATarget(tensorName string) bool {
	n := strings.ToLower(tensorName)
	if strings.Contains(n, "vision_tower") || strings.Contains(n, "vision_adapter") || strings.Contains(n, "vision_projection") {
		return false
	}
	if strings.Contains(n, "self_attn.gate_proj") || strings.Contains(n, "message_gate") {
		return false
	}
	for _, suf := range []string{
		".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj", ".self_attn.o_proj",
		".mlp.gate_proj", ".mlp.up_proj", ".mlp.down_proj",
	} {
		if strings.Contains(n, suf) {
			return true
		}
	}
	return false
}

// Philox4x32 produces 4 deterministic 32-bit pseudorandom words (10 rounds),
// matching cuda_philox so stochastic rounding avoids splitmix1 correlation artifacts.
func Philox4x32(ctr [4]uint32, key [2]uint32) [4]uint32 {
	const (
		m0 = uint32(0xD2511F53)
		m1 = uint32(0xCD9E8D57)
		w0 = uint32(0x9E3779B9)
		w1 = uint32(0xBB67AE85)
	)
	for r := 0; r < 10; r++ {
		p0 := uint64(m0) * uint64(ctr[0])
		p1 := uint64(m1) * uint64(ctr[2])
		hi0, lo0 := uint32(p0>>32), uint32(p0)
		hi1, lo1 := uint32(p1>>32), uint32(p1)
		ctr = [4]uint32{
			hi1 ^ ctr[1] ^ key[0],
			lo1,
			hi0 ^ ctr[3] ^ key[1],
			lo0,
		}
		key[0] += w0
		key[1] += w1
	}
	return ctr
}

// StochasticRoundBF16 converts FP32 to BF16 using Philox4x32 stochastic rounding,
// eliminating the systematic +1/256 RTN curl bias in RL updates.
func StochasticRoundBF16(x float32, key, counter uint64) uint16 {
	bits := math.Float32bits(x)
	// Preserve NaN/Inf.
	if (bits & 0x7f800000) == 0x7f800000 {
		return uint16(bits >> 16)
	}
	r := Philox4x32([4]uint32{uint32(counter), uint32(counter >> 32), 0, 0}, [2]uint32{uint32(key), uint32(key >> 32)})
	rand16 := r[0] & 0xffff
	return uint16((bits + rand16) >> 16)
}

// RoutingReplayBuffer records decode-time top-k MoE expert IDs per (layer, tokenPos)
// so training forward passes replay exact decode routing (eliminating R3 drift).
type RoutingReplayBuffer struct {
	entries map[[2]int][]int
}

func NewRoutingReplayBuffer() *RoutingReplayBuffer {
	return &RoutingReplayBuffer{entries: make(map[[2]int][]int)}
}

func (r *RoutingReplayBuffer) Record(layer, tokenPos int, experts []int) {
	cp := make([]int, len(experts))
	copy(cp, experts)
	r.entries[[2]int{layer, tokenPos}] = cp
}

func (r *RoutingReplayBuffer) Replay(layer, tokenPos int) ([]int, bool) {
	v, ok := r.entries[[2]int{layer, tokenPos}]
	return v, ok
}

// LoRASoupAngleDeg returns the angle in degrees between two flattened LoRA deltas.
// Orthogonal deltas (~90°) merge additively with minimal interference.
func LoRASoupAngleDeg(a, b []float32) float64 {
	if len(a) == 0 || len(a) != len(b) {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 90
	}
	c := dot / (math.Sqrt(na) * math.Sqrt(nb))
	if c > 1 {
		c = 1
	} else if c < -1 {
		c = -1
	}
	return math.Acos(c) * 180.0 / math.Pi
}

// MergeOrthogonalLoRA computes wA*a + wB*b elementwise.
func MergeOrthogonalLoRA(a, b []float32, wA, wB float32) []float32 {
	out := make([]float32, len(a))
	for i := range a {
		out[i] = wA*a[i] + wB*b[i]
	}
	return out
}

// ExpertAblationScore ranks MoE experts by causal ablation impact (baseLoss - ablatedLoss).
type ExpertAblationScore struct {
	ExpertID   int
	DeltaLoss  float64
	Selectivity float64
}

// RankCausalExpertAblation sorts experts by descending negative impact (highest selectivity first).
func RankCausalExpertAblation(baseLoss float64, ablatedLosses map[int]float64) []ExpertAblationScore {
	if len(ablatedLosses) == 0 {
		return nil
	}
	sum := 0.0
	scores := make([]ExpertAblationScore, 0, len(ablatedLosses))
	for id, loss := range ablatedLosses {
		d := loss - baseLoss
		scores = append(scores, ExpertAblationScore{ExpertID: id, DeltaLoss: d})
		sum += math.Abs(d)
	}
	mean := sum / float64(len(scores))
	if mean <= 0 {
		mean = 1e-12
	}
	for i := range scores {
		scores[i].Selectivity = math.Abs(scores[i].DeltaLoss) / mean
	}
	sort.Slice(scores, func(i, j int) bool {
		if scores[i].DeltaLoss == scores[j].DeltaLoss {
			return scores[i].ExpertID < scores[j].ExpertID
		}
		return scores[i].DeltaLoss > scores[j].DeltaLoss
	})
	return scores
}
