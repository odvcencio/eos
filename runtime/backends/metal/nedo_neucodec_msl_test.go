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

func TestMetalKernelLookups(t *testing.T) {
	for _, tc := range []struct {
		name   string
		lookup func(string) (MetalKernelSpec, bool)
		want   string
	}{
		{"nedo_mlp_relu", LookupNeDOMetalKernel, "nedo_mlp_relu"},
		{"neucodec_conv1d", LookupNeuCodecMetalKernel, "neucodec_conv1d"},
	} {
		spec, ok := tc.lookup(tc.name)
		if !ok || spec.Name != tc.want || spec.Entry != tc.want {
			t.Errorf("lookup %q = (%+v, %v), want entry %q", tc.name, spec, ok, tc.want)
		}
		if _, ok := tc.lookup("missing"); ok {
			t.Errorf("lookup missing unexpectedly succeeded")
		}
	}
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
