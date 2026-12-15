package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLegacyQwenCheckpoint(t *testing.T) {
	stock, err := legacyQwenCheckpoint("")
	if err != nil || stock.Alias != "qwen4-35b-a3b" {
		t.Fatal(stock, err)
	}
	alt, err := legacyQwenCheckpoint("obliterated")
	if err != nil || alt.Revision == stock.Revision {
		t.Fatal(alt, err)
	}
	root := t.TempDir()
	if dir := legacyQwenDir(root, stock.Revision); dir != filepath.Join(root, stock.Revision) {
		t.Fatal(dir)
	}
	if err := os.WriteFile(filepath.Join(root, "config.json"), []byte("{}"), 0600); err != nil {
		t.Fatal(err)
	}
	if dir := legacyQwenDir(root, stock.Revision); dir != root {
		t.Fatal(dir)
	}
	for _, args := range [][]string{
		{"qwen4", "prepare", "--checkpoint=unknown"},
		{"serve", "--qwen4-cache", root, "--qwen4-checkpoint=unknown", "--qwen4-device-readout"},
	} {
		if err := run(args); err == nil || !strings.Contains(err.Error(), "unknown Qwen4 checkpoint") {
			t.Fatalf("%v: %v", args, err)
		}
	}
}
func TestInvalidEmbeddingCacheBudget(t *testing.T) {
	for _, budget := range []string{"-1", "8796093022208"} {
		if err := runServe([]string{"--embedding-cache-mib", budget}); err == nil || !strings.Contains(err.Error(), "--embedding-cache-mib") {
			t.Fatal(err)
		}
	}
}
