package main

import (
	"strings"
	"testing"
)

func TestRunValidation(t *testing.T) {
	for _, tc := range []struct{ tokens, format, want string }{
		{"-1", "f32", "--model or --base-url is required"},
		{"1", "bad", "--model or --base-url is required"},
		{"1", "f32", "--model or --base-url is required"},
	} {
		err := run(tc.tokens, t.TempDir(), "", tc.format, "", "main", "")
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Fatalf("run(%q,%q): %v want %q", tc.tokens, tc.format, err, tc.want)
		}
	}
}
