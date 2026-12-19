package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

func TestMoECLIShuffleEpochs(t *testing.T) {
	dir := buildMoETestCheckpoint(t)
	corpus := filepath.Join(dir, "train.jsonl")
	if err := os.WriteFile(corpus, []byte(`{"prompt":"aaa","completion":"x"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	args := []string{"train-lora", "--local", "--dir", dir, "--backend", "cpu",
		"--targets", "mlp_parallel", "--layers", "1", "--batch-size", "1", "--grad-accum", "1",
		"--lambda-kl", "0", "--skip-eval", "--json", "--corpus", corpus, "--out", filepath.Join(dir, "model.eosn")}
	parent := filepath.Join(dir, "parent.eosckpt")
	runMoECLICaptured(t, append(args, "--steps", "1", "--ckpt", parent)...)
	data, err := os.ReadFile(parent)
	if err != nil {
		t.Fatal(err)
	}
	digest := fmt.Sprintf("%x", sha256.Sum256(data))
	ckpt := filepath.Join(dir, "shuffled.eosckpt")
	out := runMoECLICaptured(t, append(args, "--steps", "2", "--ckpt", ckpt, "--resume", parent,
		"--shuffle-epochs", "--shuffle-parent-sha256", digest)...)
	var report struct {
		Shuffle    bool    `json:"shuffle_epochs"`
		Parent     string  `json:"shuffle_parent_sha256"`
		Supervised int     `json:"supervised_tokens"`
		Rate       float64 `json:"supervised_tokens_per_sec"`
		Total      float64 `json:"tokens_per_sec"`
	}
	if err := json.Unmarshal([]byte(out), &report); err != nil || !report.Shuffle || report.Parent != digest {
		t.Fatalf("shuffle report: %v, %s", err, out)
	}
	if report.Supervised != 1 || report.Rate <= 0 || report.Rate >= report.Total {
		t.Fatalf("expected one supervised token and a masked prompt: %+v", report)
	}
	data, err = os.ReadFile(ckpt)
	if err != nil || len(data) < 80 || binary.LittleEndian.Uint32(data[8:]) != 2 || binary.LittleEndian.Uint64(data[28:]) != 1 {
		t.Fatalf("expected a shuffled v2 checkpoint starting at step 1: %v", err)
	}
}
