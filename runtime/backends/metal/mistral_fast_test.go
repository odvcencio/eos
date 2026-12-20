package metal

import (
	"os"
	"strings"
	"testing"
)

func TestMistralFastKernelSource(t *testing.T) {
	sourceBytes, err := os.ReadFile("mistral.metal")
	if err != nil { t.Fatal(err) }
	source := string(sourceBytes)
	for _, entry := range []string{"mistral_project", "mistral_gate_up_swiglu", "mistral_gemm", "mistral_gemm_mma"} {
		if !strings.Contains(source, "kernel void "+entry+"(") { t.Errorf("missing kernel entry %s", entry) }
	}
	if !strings.Contains(source, "float(sm) * exp2(-9.f)") && !strings.Contains(source, "float(s & 7u) * 0.001953125f") {
		t.Fatal("missing UE4M3 subnormal scale")
	}
	var braces, parens int
	for _, r := range source {
		switch r {
		case '{': braces++
		case '}': braces--; if braces < 0 { t.Fatal("unbalanced braces") }
		case '(': parens++
		case ')': parens--; if parens < 0 { t.Fatal("unbalanced parentheses") }
		}
	}
	if braces != 0 || parens != 0 { t.Fatalf("unbalanced source: braces=%d parens=%d", braces, parens) }
}
