package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"m31labs.dev/eos/runtime/museglimmer"
)

type mockDrafter struct{}

func (mockDrafter) TargetLayerIDs() []int { return []int{1, 13, 25, 37, 49} }
func (mockDrafter) Propose([]float32, [][]float32, []int, int) []int {
	return []int{7}
}

func TestGeneratePromptFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "prompt")
	if s, err := resolvePromptText("inline", ""); err != nil || s != "inline" {
		t.Fatalf("inline: %q %v", s, err)
	}
	for _, content := range []string{"", "first\nsecond\n"} {
		if err := os.WriteFile(path, []byte(content), 0600); err != nil {
			t.Fatal(err)
		}
		s, err := resolvePromptText("ignored", path)
		if (err != nil) != (content == "") || s != content {
			t.Fatalf("file: %q %v", s, err)
		}
	}
	var out, diag bytes.Buffer
	if code := cmdGenerate([]string{"--model", dir, "--prompt-file", path + ".missing"}, &out, &diag); code != 1 || !strings.Contains(diag.String(), "read prompt file") {
		t.Fatalf("missing file: %d %s", code, diag.String())
	}
}

type drafterEngine struct {
	glimmerEngine
	got museglimmer.TokenDrafter
}

func (e *drafterEngine) SetDrafter(d museglimmer.TokenDrafter) { e.got = d }

func TestAttachDrafter(t *testing.T) {
	e := new(drafterEngine)
	d := new(mockDrafter)
	if !attachDrafter(e, d) || e.got != d {
		t.Fatal("drafter not attached")
	}
	if got := e.got.Propose(nil, nil, nil, 4); len(got) != 1 || got[0] != 7 {
		t.Fatalf("unexpected proposal %v", got)
	}
	if attachDrafter(struct{ glimmerEngine }{e}, d) {
		t.Fatal("unexpected setter")
	}
}

func TestPinSpillFlagOrder(t *testing.T) {
	for _, args := range [][]string{
		{"generate", "--pin-spill-mib", "3000", "--speculate", "--json"},
		{"serve", "--pin-spill-mib", "3000", "--slot-prefill", "--max-batch", "2"},
	} {
		var stdout, stderr bytes.Buffer
		code := run(args, &stdout, &stderr)
		if code != 2 || !strings.Contains(stderr.String(), "usage: eos-glimmer "+args[0]) {
			t.Fatalf("flags %v: %d %s", args, code, stderr.String())
		}
	}
}
