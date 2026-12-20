package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestServeDailyPresetValidationAndOverrides(t *testing.T) {
	// Ensure --daily parses cleanly on both Mini/Max aliases and respects explicit overrides.
	// Using a missing dir fails only at open time, proving validation accepted the combined daily flags!
	missing := filepath.Join(t.TempDir(), "missing-qwen4")
	err := runServe([]string{
		"--daily",
		"--qwen4-cache", missing,
		"--qwen4-dflash-dir", missing,
		"--qwen4-dflash-format", "bf16",
		"--recurrent-moe-continuation-cache",
		"--recurrent-moe-max-batch", "1",
		"--warmup=false",
	})
	if err == nil {
		t.Fatal("expected missing cache error, got nil")
	}
	msg := err.Error()
	for _, rejected := range []string{
		"requires resident prefill",
		"DFlash off",
		"disabled prompt-state cache",
		"unknown flag",
	} {
		if strings.Contains(msg, rejected) {
			t.Fatalf("--daily validation rejected valid daily flags: %s", msg)
		}
	}

	// Verify prompt-lookup + prefix-cache is now accepted!
	err2 := runServe([]string{
		"--daily",
		"--qwen4-cache", missing,
		"--warmup=false",
	})
	if err2 == nil {
		t.Fatal("expected missing cache error, got nil")
	}
	if strings.Contains(err2.Error(), "disabled prompt-state cache") || strings.Contains(err2.Error(), "flag provided but not defined") {
		t.Fatalf("--daily prompt-lookup+prefix-cache failed validation: %s", err2.Error())
	}

	// Verify Mini --daily accepts theseus speculative override too.
	miniDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(miniDir, "config.json"), []byte(`{}`), 0600); err != nil {
		t.Fatal(err)
	}
	err3 := runServe([]string{
		"--daily",
		"--moe-dir", miniDir,
		"--moe-speculative", "theseus",
		"--warmup=false",
	})
	if err3 == nil {
		t.Fatal("expected incomplete mini dir error, got nil")
	}
	if strings.Contains(err3.Error(), "invalid speculative mode") || strings.Contains(err3.Error(), "unknown flag") {
		t.Fatalf("--daily mini+theseus failed validation: %s", err3.Error())
	}
}
