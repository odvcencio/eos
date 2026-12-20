package metal

import (
	"strings"
	"testing"
)

func TestMuseGlimmerMMASource(t *testing.T) {
	source := MuseGlimmerMMASource
	if source == "" {
		t.Fatal("embedded MMA source is empty")
	}
	for _, required := range []string{
		"glimmer_nvfp4_gemm_mma", "glimmer_nvfp4_gate_up_swiglu_mma",
		"simdgroup_half8x8", "0.001953125f",
	} {
		if !strings.Contains(source, required) {
			t.Errorf("MMA source is missing %q", required)
		}
	}
	var braces, parens int
	for _, r := range source {
		switch r {
		case '{': braces++
		case '}': braces--; if braces < 0 { t.Fatal("unbalanced closing brace") }
		case '(': parens++
		case ')': parens--; if parens < 0 { t.Fatal("unbalanced closing parenthesis") }
		}
	}
	if braces != 0 || parens != 0 {
		t.Errorf("unbalanced delimiters: braces=%d parens=%d", braces, parens)
	}
}
