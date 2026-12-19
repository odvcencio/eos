package eosruntime

import (
	"math"
	"testing"
)

func TestPhiloxStochasticRoundingAndRLHygiene(t *testing.T) {
	if !ShouldPinFP32ControlPlane("layers.3.message_gate.down_proj.weight") {
		t.Fatal("expected message_gate.down_proj pinned to FP32")
	}
	if !ShouldPinFP32ControlPlane("model.language_model.layers.0.self_attn.gate_proj.weight") {
		t.Fatal("expected self_attn.gate_proj pinned to FP32")
	}
	if !MuseGlimmerLoRATarget("model.language_model.layers.0.self_attn.q_proj.weight") {
		t.Fatal("expected q_proj to be a LoRA target")
	}
	if MuseGlimmerLoRATarget("model.language_model.layers.0.self_attn.gate_proj.weight") {
		t.Fatal("expected self_attn.gate_proj skipped in Glimmer LoRA")
	}
	if MuseGlimmerLoRATarget("model.vision_tower.layers.0.attn.q_proj.weight") {
		t.Fatal("expected vision_tower skipped in Glimmer LoRA")
	}

	// Verify Philox stochastic rounding is unbiased in expectation (eliminates RTN bias).
	const x = float32(1.0 + 1.0/512.0) // 25% between 1.0 and 1.0+1/128 in BF16
	sum := 0.0
	const trials = 4096
	for i := 0; i < trials; i++ {
		bf := StochasticRoundBF16(x, 0x123456789abcdef0, uint64(i))
		sum += float64(math.Float32frombits(uint32(bf) << 16))
	}
	mean := sum / trials
	if math.Abs(mean-float64(x)) > 1e-3 {
		t.Fatalf("stochastic rounding biased: mean=%f target=%f", mean, x)
	}
	t.Logf("Philox4x32 SR mean=%.6f target=%.6f (err=%.2e)", mean, x, math.Abs(mean-float64(x)))

	// Routing replay buffer (R3).
	buf := NewRoutingReplayBuffer()
	buf.Record(5, 17, []int{2, 9, 14})
	got, ok := buf.Replay(5, 17)
	if !ok || len(got) != 3 || got[1] != 9 {
		t.Fatalf("unexpected replay: %v %v", got, ok)
	}

	// Orthogonal LoRA soup angle.
	ang := LoRASoupAngleDeg([]float32{1, 0, 0, 0}, []float32{0, 1, 0, 0})
	if math.Abs(ang-90.0) > 1e-6 {
		t.Fatalf("expected 90 deg, got %f", ang)
	}
	merged := MergeOrthogonalLoRA([]float32{1, 2}, []float32{3, 4}, 0.5, 0.5)
	if merged[0] != 2 || merged[1] != 3 {
		t.Fatalf("unexpected merge: %v", merged)
	}

	// Causal expert ablation selectivity.
	ranks := RankCausalExpertAblation(1.0, map[int]float64{0: 1.01, 7: 1.80, 3: 1.02})
	if ranks[0].ExpertID != 7 || ranks[0].Selectivity <= 2.0 {
		t.Fatalf("unexpected ablation ranking: %+v", ranks)
	}
}
