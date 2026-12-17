package main

import (
	"bytes"
	"strings"
	"testing"

	"m31labs.dev/eos/internal/eosfind"
)

func TestRunRejectsUnknownFlag(t *testing.T) {
	var out, diag bytes.Buffer
	err := eosfind.Run([]string{"--not-a-real-flag"}, &out, &diag)
	if err == nil || !strings.Contains(diag.String(), "flag provided but not defined") {
		t.Fatalf("err=%v diagnostics=%q", err, diag.String())
	}
}
