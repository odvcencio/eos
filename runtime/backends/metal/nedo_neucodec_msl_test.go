package metal

import (
	"regexp"
	"testing"
)

func TestNeDOMetalKernels(t *testing.T) {
	assertKernels(t, NeDOMetalKernels(), []string{
		"nedo_rms_reduce", "nedo_csr_aggregate", "nedo_mlp_relu", "nedo_direction_scale",
	})
}

func TestNeuCodecMetalKernels(t *testing.T) {
	assertKernels(t, NeuCodecMetalKernels(), []string{
		"neucodec_conv1d", "neucodec_snake_act", "neucodec_istft_overlap_add",
	})
}

func assertKernels(t *testing.T, specs []MetalKernelSpec, entries []string) {
	t.Helper()
	if len(specs) != len(entries) {
		t.Fatalf("got %d kernels, want %d", len(specs), len(entries))
	}
	for i, entry := range entries {
		spec := specs[i]
		if spec.Entry != entry {
			t.Errorf("kernel %d entry = %q, want %q", i, spec.Entry, entry)
		}
		if matched, _ := regexp.MatchString(`kernel\s+void\s+`+regexp.QuoteMeta(entry)+`\s*\(`, spec.Source); !matched {
			t.Errorf("source lacks kernel void signature for %s", entry)
		}
		if len(spec.SourceHash()) != 64 {
			t.Errorf("%s SHA256 length = %d, want 64", entry, len(spec.SourceHash()))
		}
	}
}
