package main

import (
	"strings"
	"testing"
)

func TestRunValidation(t *testing.T) {
	for _, tc := range [][]string{{"--listen", "", "--unix", ""}, {"--batch-size", "0"}, {"--lm-upstream", "bad"}, {"--model", "x"}} {
		if err := run(tc); err == nil {
			t.Errorf("run(%v) expected error", tc)
		}
	}
}

func TestUsageAndHealth(t *testing.T) {
	if err := run([]string{"unexpected"}); err == nil || !strings.Contains(err.Error(), "usage") {
		t.Fatalf("usage error = %v", err)
	}
	err := run([]string{"--listen", "", "--lm-upstream", "x=http://127.0.0.1:8081", "--unix", "/path/that/cannot/be/created/eos.sock"})
	if err == nil {
		t.Fatal("expected invalid socket error")
	}
}
