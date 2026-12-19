package metal

import (
	"strings"
	"testing"
)

func TestMuseGlimmerMetalSource(t *testing.T) {
	source := MuseGlimmerMetalSource()
	if strings.TrimSpace(source) == "" {
		t.Fatal("empty source")
	}
	depth := 0
	for _, r := range source {
		switch r {
		case '{':
			depth++
		case '}':
			depth--
			if depth < 0 {
				t.Fatal("unbalanced braces")
			}
		}
	}
	if depth != 0 {
		t.Fatal("unbalanced braces")
	}
	for _, token := range []string{"__syncthreads", "__shfl_xor_sync", "__ldg", "__restrict__", "make_float2", "__expf", "rsqrtf"} {
		if strings.Contains(source, token) {
			t.Errorf("forbidden token %q", token)
		}
	}
	for _, spec := range MuseGlimmerMetalKernels() {
		if !strings.Contains(source, "kernel void "+spec.Name+"(") {
			t.Errorf("missing kernel %s", spec.Name)
		}
		h := spec.SourceHash()
		if len(h) != 64 || h != spec.SourceHash() {
			t.Errorf("invalid or non-deterministic hash for %s", spec.Name)
		}
	}
}
