package backend

import (
	"fmt"
	"strings"
	"testing"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/compiler"
)

func TestNativeBodyContracts(t *testing.T) {
	cases := []struct {
		name   string
		body   string
		second bool
		native bool
	}{
		{"normalize return", "return normalize(x)", false, true},
		{"let normalize return", "let n = normalize(x) return n", false, true},
		{"return x - y", "return x - y", true, true},
		{"normalize then gelu", "let n = normalize(x) return gelu(n)", false, false},
		{"return x after normalize", "let n = normalize(x) return x", false, false},
		{"return y - x", "return y - x", true, false},
		{"return x - x", "return x - x", true, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			inputs, call := "x: f32[T,D]", "x"
			if tc.second {
				inputs, call = "x: f32[T,D], y: f32[T,D]", "x, y"
			}
			src := fmt.Sprintf("kernel f(%s) -> f32[T,D] { %s }\npipeline p(%s) -> f32[T,D] { return f(%s) }\n", inputs, tc.body, inputs, call)
			bundle, err := compiler.Build([]byte(src), compiler.Options{ModuleName: "probe"})
			if err != nil {
				t.Fatalf("build: %v", err)
			}
			mod := bundle.Artifact
			if len(mod.Kernels) != 1 {
				t.Fatalf("kernels = %d, want 1", len(mod.Kernels))
			}
			for _, kind := range []eosartifact.BackendKind{eosartifact.BackendCUDA, eosartifact.BackendMetal} {
				_, native := ExpectedKernelLaunchContract(kind, mod.Kernels[0])
				if native != tc.native {
					t.Errorf("%s: native = %v, want %v", kind, native, tc.native)
				}
				var variant *eosartifact.KernelVariant
				for i := range mod.Kernels[0].Variants {
					if mod.Kernels[0].Variants[i].Backend == kind {
						variant = &mod.Kernels[0].Variants[i]
					}
				}
				if variant == nil {
					t.Fatalf("%s: variant not found", kind)
				}
				if fallback := strings.Contains(variant.Source, "// tile="); fallback == tc.native {
					t.Errorf("%s: fallback = %v, want %v", kind, fallback, !tc.native)
				}
			}
		})
	}
}
