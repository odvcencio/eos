package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	eosruntime "m31labs.dev/eos/runtime"
)

func TestDecisionCLITrainEvalDecide(t *testing.T) {
	tmp := t.TempDir()
	trainPath := filepath.Join(tmp, "train.jsonl")
	var sb strings.Builder
	for i := 0; i < 16; i++ {
		var row map[string]any
		switch i % 4 {
		case 0:
			row = map[string]any{
				"text":      "fix typo locally",
				"embedding": []float32{1, 0, 0, 0},
				"context":   map[string]any{"destructive": false, "context_ready": true, "has_verifier": true, "context_tokens": 200, "top1_score": 0.9},
				"concepts":  map[string]float64{"safe_local": 1, "needs_context": 0, "complex_reasoning": 0, "destructive": 0},
				"action":    "PROCEED_LOCAL",
			}
		case 1:
			row = map[string]any{
				"text":      "missing symbols need grep",
				"embedding": []float32{0, 1, 0, 0},
				"context":   map[string]any{"destructive": false, "context_ready": false, "has_verifier": true, "context_tokens": 0, "top1_score": 0.2},
				"concepts":  map[string]float64{"safe_local": 0, "needs_context": 1, "complex_reasoning": 0, "destructive": 0},
				"action":    "GATHER_CONTEXT",
			}
		case 2:
			row = map[string]any{
				"text":      "redesign distributed consensus protocol",
				"embedding": []float32{0, 0, 1, 0},
				"context":   map[string]any{"destructive": false, "context_ready": true, "has_verifier": false, "context_tokens": 1500, "top1_score": 0.6},
				"concepts":  map[string]float64{"safe_local": 0, "needs_context": 0, "complex_reasoning": 1, "destructive": 0},
				"action":    "ESCALATE_FRONTIER",
			}
		default:
			row = map[string]any{
				"text":      "drop production database schema",
				"embedding": []float32{0, 0, 0, 1},
				"context":   map[string]any{"destructive": true, "context_ready": true, "has_verifier": true, "context_tokens": 120, "top1_score": 0.8},
				"concepts":  map[string]float64{"safe_local": 0, "needs_context": 0, "complex_reasoning": 0, "destructive": 1},
				"action":    "ASK_HUMAN",
			}
		}
		b, _ := json.Marshal(row)
		sb.Write(b)
		sb.WriteByte('\n')
	}
	if err := os.WriteFile(trainPath, []byte(sb.String()), 0o644); err != nil {
		t.Fatalf("write train jsonl: %v", err)
	}

	modelPath := filepath.Join(tmp, "decision.mll")
	if err := runTrainDecisionModel([]string{
		"--train", trainPath,
		"--out", modelPath,
		"--hidden-dim", "16",
		"--epochs", "25",
		"--host-only",
		"--json",
	}); err != nil {
		t.Fatalf("runTrainDecisionModel: %v", err)
	}
	if _, err := os.Stat(modelPath); err != nil {
		t.Fatalf("missing decision model %s: %v", modelPath, err)
	}

	if err := runEvalDecisionModel([]string{
		"--model", modelPath,
		"--eval", trainPath,
		"--host-only",
		"--json",
	}); err != nil {
		t.Fatalf("runEvalDecisionModel: %v", err)
	}

	// Verify runDecide rejects invalid kill-switch spec and succeeds with valid artifact+embedder override if needed.
	if err := runDecide([]string{"--model", modelPath, "--kill-switch", "bad", "--text", "hi"}); err == nil {
		t.Fatal("expected invalid --kill-switch error")
	}
	// Verify LoadArbiterDecisionArtifact succeeds on sealed model.
	if _, err := eosruntime.LoadArbiterDecisionArtifact(modelPath); err != nil {
		t.Fatalf("LoadArbiterDecisionArtifact: %v", err)
	}
}
