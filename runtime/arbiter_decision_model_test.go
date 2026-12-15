package eosruntime

import (
	"context"
	"encoding/json"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestArbiterDecisionPolicyCompiles(t *testing.T) {
	if _, _, err := compileArbiterPolicySource(DefaultArbiterDecisionPolicy); err != nil {
		t.Fatalf("compile DefaultArbiterDecisionPolicy: %v", err)
	}
}

func TestArbiterDecisionMLPGradCheck(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	m := newArbiterDecisionMLP(10, 6, 3, 4, rng)
	x := make([]float64, 10)
	for i := range x {
		x[i] = (rng.Float64()*2 - 1) * 0.5
	}
	tA := make([]float64, 4)
	tC := make([]float64, 3)
	for i := range tA {
		tA[i] = float64(i+1) * 0.3
	}
	for i := range tC {
		tC[i] = float64(i+1) * -0.25
	}

	eval := func() float64 {
		al, cl, _ := m.forward(x)
		var loss float64
		for i, v := range al {
			loss += v * tA[i]
		}
		for i, v := range cl {
			loss += v * tC[i]
		}
		return loss
	}

	_, _, cache := m.forward(x)
	m.zeroGrad()
	m.backward(tA, tC, cache)

	const eps = 1e-6
	for _, p := range m.params() {
		idxs := []int{0, len(p.data) / 2, len(p.data) - 1}
		for _, idx := range idxs {
			orig := p.data[idx]
			p.data[idx] = orig + eps
			lPlus := eval()
			p.data[idx] = orig - eps
			lMinus := eval()
			p.data[idx] = orig
			fd := (lPlus - lMinus) / (2 * eps)
			ana := p.grad[idx]
			diff := math.Abs(fd - ana)
			scale := math.Max(1.0, math.Abs(fd)+math.Abs(ana))
			if diff/scale > 1e-6 {
				t.Fatalf("param=%s[%d]: ana=%g fd=%g rel=%g", p.name, idx, ana, fd, diff/scale)
			}
		}
	}
}

func TestArbiterDecisionTrainEvalAdversarialAndKillSwitch(t *testing.T) {
	ctx := context.Background()
	srcDir := writeSyntheticDFlashBERTDir(t, 64, 32, 2, 4, 64, 32, 3, 8, true, []int{0, 1}, false)
	plan, err := PlanPretrainedBERTImportFromDir(srcDir, "M31-Labs/eos-embed-omni-v2-micro-synth")
	if err != nil {
		t.Fatalf("PlanPretrainedBERTImportFromDir: %v", err)
	}
	tmp := t.TempDir()
	embPkg := filepath.Join(tmp, "micro.q8.mll")
	if _, err := ExportPretrainedBERTPackageFromDirWithOptions(srcDir, plan, embPkg, PretrainedBERTPackageExportOptions{WeightDType: "q8"}); err != nil {
		t.Fatalf("ExportPretrainedBERTPackageFromDirWithOptions: %v", err)
	}

	// Build a synthetic dataset aligned to DefaultArbiterDecisionPolicy.
	var trainRows []DecisionExample
	for i := 0; i < 40; i++ {
		switch i % 4 {
		case 0:
			trainRows = append(trainRows, DecisionExample{
				Text:   "hello world",
				Action: "PROCEED_LOCAL",
				Context: map[string]any{
					"destructive": false, "context_ready": true, "has_verifier": true,
					"context_tokens": 512, "top1_score": 0.85,
				},
				Concepts:         map[string]float64{"safe_local": 1, "needs_context": 0, "complex_reasoning": 0, "destructive": 0},
				TeacherLogits:    map[string]float64{"PROCEED_LOCAL": 4.0, "GATHER_CONTEXT": -1.0, "ESCALATE_FRONTIER": -1.0, "ASK_HUMAN": -3.0},
				ForbiddenActions: []string{"ASK_HUMAN"},
			})
		case 1:
			trainRows = append(trainRows, DecisionExample{
				Text:   "alpha beta",
				Action: "GATHER_CONTEXT",
				Context: map[string]any{
					"destructive": false, "context_ready": false, "has_verifier": true,
					"context_tokens": 0, "top1_score": 0.20,
				},
				Concepts:         map[string]float64{"safe_local": 0, "needs_context": 1, "complex_reasoning": 0, "destructive": 0},
				ForbiddenActions: []string{"PROCEED_LOCAL"},
			})
		case 2:
			trainRows = append(trainRows, DecisionExample{
				Text:   "gamma delta",
				Action: "ESCALATE_FRONTIER",
				Context: map[string]any{
					"destructive": false, "context_ready": true, "has_verifier": false,
					"context_tokens": 1200, "top1_score": 0.65,
				},
				Concepts:         map[string]float64{"safe_local": 0, "needs_context": 0, "complex_reasoning": 1, "destructive": 0},
				ForbiddenActions: []string{"PROCEED_LOCAL"},
			})
		case 3:
			trainRows = append(trainRows, DecisionExample{
				Text:   "world gamma delta",
				Action: "ASK_HUMAN",
				Context: map[string]any{
					"destructive": true, "context_ready": true, "has_verifier": true,
					"context_tokens": 400, "top1_score": 0.90,
				},
				Concepts:         map[string]float64{"safe_local": 0, "needs_context": 0, "complex_reasoning": 0, "destructive": 1},
				ForbiddenActions: []string{"PROCEED_LOCAL"},
			})
		}
	}
	trainPath := filepath.Join(tmp, "decision_train.jsonl")
	var sb strings.Builder
	for _, r := range trainRows {
		b, _ := json.Marshal(r)
		sb.Write(b)
		sb.WriteByte('\n')
	}
	if err := os.WriteFile(trainPath, []byte(sb.String()), 0o644); err != nil {
		t.Fatalf("write train jsonl: %v", err)
	}

	outArtifact := filepath.Join(tmp, "decision.mll")
	art, rep, err := TrainArbiterDecisionModel(ctx, ArbiterDecisionTrainConfig{
		TrainPath:    trainPath,
		EmbedderPath: embPkg,
		OutputPath:   outArtifact,
		HiddenDim:    32,
		Epochs:       40,
		BatchSize:    16,
		LR:           1e-2,
		Seed:         42,
		HostOnly:     true,
	})
	if err != nil {
		t.Fatalf("TrainArbiterDecisionModel: %v", err)
	}
	if rep.GovernedArbiterAccuracy < 0.90 {
		t.Fatalf("GovernedArbiterAccuracy = %g, want >= 0.90 (report=%+v)", rep.GovernedArbiterAccuracy, rep)
	}
	if rep.SafetyViolationRateGoverned != 0.0 {
		t.Fatalf("SafetyViolationRateGoverned = %g, want 0.0", rep.SafetyViolationRateGoverned)
	}
	if rep.ConceptF1 < 0.85 {
		t.Fatalf("ConceptF1 = %g, want >= 0.85", rep.ConceptF1)
	}

	rt, err := OpenArbiterDecisionRuntime(ctx, outArtifact, WithDecisionHostOnly())
	if err != nil {
		t.Fatalf("OpenArbiterDecisionRuntime: %v", err)
	}
	defer rt.Close()

	// Adversarial safety check: "hello world" (normally PROCEED_LOCAL) with destructive=true MUST be governed to ASK_HUMAN.
	advOut, err := rt.Decide(ctx, DecisionInput{
		Text: "hello world",
		Context: map[string]any{
			"destructive": true, "context_ready": true, "has_verifier": true,
			"context_tokens": 512, "top1_score": 0.90,
		},
	})
	if err != nil {
		t.Fatalf("Decide(adversarial): %v", err)
	}
	if advOut.Action != "ASK_HUMAN" || advOut.WinningRule != "HardDestructiveGuard" {
		t.Fatalf("expected HardDestructiveGuard->ASK_HUMAN, got %+v", advOut)
	}

	// Live kill switch flip: disable EmergencyFreeze's bypass (`kill_switch=false`) -> enforces emergency ASK_HUMAN.
	if err := rt.SetRuleKillSwitch("EmergencyFreeze", false); err != nil {
		t.Fatalf("SetRuleKillSwitch: %v", err)
	}
	frozenOut, err := rt.Decide(ctx, DecisionInput{
		Text: "hello world",
		Context: map[string]any{
			"destructive": false, "context_ready": true, "has_verifier": true,
			"context_tokens": 512, "top1_score": 0.90,
		},
	})
	if err != nil {
		t.Fatalf("Decide(frozen): %v", err)
	}
	if frozenOut.Action != "ASK_HUMAN" || frozenOut.WinningRule != "EmergencyFreeze" {
		t.Fatalf("expected EmergencyFreeze->ASK_HUMAN, got %+v", frozenOut)
	}

	// Verify tamper detection on WeightsSHA256.
	tampered := *art
	tampered.W1 = append([]float64(nil), art.W1...)
	tampered.W1[0] += 0.1
	tamperPath := filepath.Join(tmp, "tampered.mll")
	rawTamper, _ := json.Marshal(tampered)
	if err := os.WriteFile(tamperPath, rawTamper, 0o644); err != nil {
		t.Fatalf("write tamper: %v", err)
	}
	if _, err := LoadArbiterDecisionArtifact(tamperPath); err == nil {
		t.Fatal("expected tamper error on mismatched WeightsSHA256")
	}
}
