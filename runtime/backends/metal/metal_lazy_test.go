package metal

import (
	"os"
	"strings"
	"testing"
)

func TestRecurrentMoELazyMetalSource(t *testing.T) {
	data, err := os.ReadFile("recurrent_moe_resident_darwin.go")
	if err != nil {
		t.Fatal(err)
	}
	source := string(data)
	for _, declaration := range []string{
		"eos_mtl_recurrentMoE_ensure_pipe(",
		"eos_mtl_recurrentMoE_begin_upload_batch(",
		"eos_mtl_recurrentMoE_end_upload_batch(",
	} {
		if !strings.Contains(source, declaration) {
			t.Errorf("missing declaration %q", declaration)
		}
	}
	if strings.Contains(source, "if (0) {") {
		t.Fatal("stray disabled C block")
	}
	// The Objective-C implementation is embedded in the Go preamble.
	start := strings.Index(source, "/*\n#cgo")
	end := strings.Index(source[start+2:], "\n*/")
	if start < 0 || end < 0 {
		t.Fatal("could not locate Objective-C preamble")
	}
	preamble := source[start : start+2+end]
	depth := 0
	for _, r := range preamble {
		switch r {
		case '{':
			depth++
		case '}':
			depth--
			if depth < 0 {
				t.Fatal("unbalanced closing brace in Objective-C preamble")
			}
		}
	}
	if depth != 0 {
		t.Fatalf("unbalanced braces in Objective-C preamble: depth %d", depth)
	}
}
