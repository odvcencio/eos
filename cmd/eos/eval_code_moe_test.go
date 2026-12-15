package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestEvalCodeRecurrentFlagValidation(t *testing.T) {
	dir := t.TempDir()
	cfg := `{"model_type":"generic_text","hidden_size":1024,"num_hidden_layers":40,"hc_count":4,"linear_num_key_heads":16,"shared_expert_intermediate_size":1024,"layer_types":["linear_attention","indexed_attention"]}`
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfg), 0600); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		args []string
		want string
	}{
		{[]string{"--needle", "test.eosn"}, "require a LoopedMoE"},
		{[]string{"--speculative", "prompt"}, "require a LoopedMoE"},
		{[]string{"--kv-format", "q8"}, "GPU-resident"},
		{[]string{"--kv-format", "bad"}, "invalid --kv-format"},
		{[]string{"--recurrent-moe-expert-uva-banks", "2"}, "requires CUDA"},
		{[]string{"--recurrent-moe-ple-prefetch-workers", "9"}, "between 0 and 8"},
	} {
		args := append([]string{"--host-only", "--moe-dir", dir}, tc.args...)
		if err := runEvalCode(args); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%v: got %v, want %s", args, err, tc.want)
		}
	}
	if err := runServe([]string{"--moe-needle-infill-only"}); err == nil || !strings.Contains(err.Error(), "requires --moe-needle") {
		t.Fatalf("missing infill needle error = %v", err)
	}
}
