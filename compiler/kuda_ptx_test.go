package compiler

import (
	"strings"
	"testing"

	eosartifact "m31labs.dev/eos/artifact/eos"
)

func TestKudaPTXRoundTrip(t *testing.T) {
	const src = `
pipeline maps(a: f32[T, D], b: f32[T, D]) -> f32[T, D] {
    let sum = a + b
    let diff = sum - b
    let product = diff * a
    return softmax(product / b)
}
`
	for _, on := range []bool{false, true} {
		bundle, err := Build([]byte(src), Options{ModuleName: "maps", KudaPTX: on})
		if err != nil {
			t.Fatal(err)
		}
		data, err := eosartifact.EncodeMLL(bundle.Artifact)
		if err != nil {
			t.Fatal(err)
		}
		mod, err := eosartifact.DecodeMLL(data)
		if err != nil {
			t.Fatal(err)
		}
		if err := mod.Validate(); err != nil {
			t.Fatal(err)
		}
		seen := map[string]bool{}
		for _, k := range mod.Kernels {
			op := k.DirectKernelOp()
			for _, v := range k.Variants {
				b := v.Binary
				if !on || v.Backend != eosartifact.BackendCUDA || op == "softmax" {
					if b != nil {
						t.Fatalf("unexpected offline binary for %s %s", v.Backend, op)
					}
					continue
				}
				if b == nil || b.Format != "ptx" || b.Toolchain != "kuda" || b.Arch != "75" || b.SourceSHA256 != v.ABI.SourceSHA256 {
					t.Fatalf("invalid Kuda image for %s", op)
				}
				code := string(b.Data)
				if strings.Count(code, ".visible .entry ") != 1 || !strings.Contains(code, ".visible .entry "+v.Entry+"(") || !strings.Contains(code, strings.TrimPrefix(op, "binary_")+".rn.f32 ") {
					t.Fatalf("wrong image for %s: %s", op, code)
				}
				seen[op] = true
			}
		}
		if on && len(seen) != 4 {
			t.Fatalf("sealed operations %v", seen)
		}
	}
}

func TestKudaPTXRejectsNoMatches(t *testing.T) {
	if _, err := Build([]byte("pipeline soft(x: f32[T,D]) -> f32[T,D] { return softmax(x) }"), Options{KudaPTX: true}); err == nil || !strings.Contains(err.Error(), "requires a direct") {
		t.Fatalf("expected explicit failure, got %v", err)
	}
}

func TestKudaPTXRequiresFloatMaps(t *testing.T) {
	const floats = "pipeline floats(x: f32[T, D], y: f32[T, D]) -> f32[T, D] { return x + y }\n"
	const ints = "pipeline ints(a: i32[T, D], b: i32[T, D]) -> i32[T, D] { return a + b }\n"
	for _, src := range []string{ints, floats + ints, ints + floats, strings.ReplaceAll(ints, "i32", "i64")} {
		if _, err := Build([]byte(src), Options{}); err != nil {
			t.Fatalf("default build: %v", err)
		}
		if _, err := Build([]byte(src), Options{KudaPTX: true}); err == nil || !strings.Contains(err.Error(), "Kuda PTX") {
			t.Fatalf("expected float-only diagnostic for %q, got %v", src, err)
		}
	}
	if _, err := Build([]byte(strings.ReplaceAll(floats, "f32", "f16")), Options{KudaPTX: true}); err != nil {
		t.Fatal(err)
	}
}

func TestKudaPTXNormalization(t *testing.T) {
	for _, op := range []string{"normalize", "rmsnorm", "layernorm"} {
		src := "pipeline norm(x: f32[T,D]) -> f32[T,D] {return " + op + "(x)}\n"
		b, err := Build([]byte(src), Options{KudaPTX: true})
		if err != nil {
			t.Fatal(err)
		}
		found := false
		for _, k := range b.Artifact.Kernels {
			for _, v := range k.Variants {
				if v.Backend != eosartifact.BackendCUDA {
					if v.Binary != nil {
						t.Fatal("non-CUDA variant changed")
					}
					continue
				}
				if v.Binary == nil || v.Binary.Toolchain != "kuda" || v.Binary.SourceSHA256 != v.ABI.SourceSHA256 || !strings.Contains(v.Source, "/* eos:warp_per_row */") {
					t.Fatalf("missing warp image for %s", op)
				}
				code := string(v.Binary.Data)
				if strings.Count(code, ".visible .entry ") != 1 || !strings.Contains(code, ".visible .entry "+v.Entry+"(") || !strings.Contains(code, "shfl.sync.bfly") || strings.Contains(code, "WEIGHT") {
					t.Fatalf("wrong row ABI for %s", op)
				}
				if strings.Contains(code, "0f3727c5ac") != (op == "layernorm") {
					t.Fatalf("wrong centering and epsilon for %s", op)
				}
				found = true
			}
		}
		if !found {
			t.Fatalf("no image for %s", op)
		}
		bad := strings.Replace(src, "pipeline norm", "pipeline bad", 1)
		if _, err := Build([]byte(strings.ReplaceAll(src, "[T,D]", "[B,T,D]")), Options{KudaPTX: true}); err != nil {
			t.Fatal(err)
		}
		for _, shape := range []string{"[D]", "[B,H,T,D]"} {
			other := strings.ReplaceAll(bad, "[T,D]", shape)
			for _, s := range []string{other, src + other, other + src} {
				if _, err := Build([]byte(s), Options{}); err != nil {
					t.Fatalf("default build: %v", err)
				}
				if _, err := Build([]byte(s), Options{KudaPTX: true}); err == nil || !strings.Contains(err.Error(), "rank-2 or rank-3") {
					t.Fatalf("expected rank rejection for %s, got %v", s, err)
				}
			}
		}
		invalid := strings.ReplaceAll(bad, "f32", "i32")
		for _, s := range []string{invalid, src + invalid, invalid + src} {
			if _, err := Build([]byte(s), Options{KudaPTX: true}); err == nil || !strings.Contains(err.Error(), "Kuda PTX") {
				t.Fatalf("expected integer rejection for %s, got %v", op, err)
			}
		}
	}
}

func TestKudaPTXGELU(t *testing.T) {
	const src = "pipeline act(x: f32[D]) -> f32[D] { return gelu(x) }\n"
	const half = "pipeline halfact(x: f16[B,T,D]) -> f16[B,T,D] { return gelu(x) }\n"
	for _, on := range []bool{false, true} {
		b, err := Build([]byte(src+half), Options{KudaPTX: on})
		if err != nil {
			t.Fatal(err)
		}
		found := false
		for _, k := range b.Artifact.Kernels {
			for _, v := range k.Variants {
				if !on || v.Backend != eosartifact.BackendCUDA {
					if v.Binary != nil {
						t.Fatalf("unexpected image: %s", v.Entry)
					}
					continue
				}
				if k.DirectKernelOp() != "gelu" || v.Binary == nil || v.Binary.Toolchain != "kuda" || v.Binary.SourceSHA256 != v.ABI.SourceSHA256 {
					t.Fatalf("missing GELU image %s", v.Entry)
				}
				code := string(v.Binary.Data)
				if !strings.HasPrefix(code, ".version 6.5\n.target sm_75\n") || strings.Count(code, ".visible .entry ") != 1 || !strings.Contains(code, ".visible .entry "+v.Entry+"(") || strings.Count(code, "ex2.approx.f32") != 1 || strings.Contains(code, ".param .u64 ptr2") {
					t.Fatalf("wrong GELU ABI for %s", v.Entry)
				}
				found = true
			}
		}
		if found != on {
			t.Fatalf("KudaPTX=%t found=%t", on, found)
		}
	}
	const ints = "pipeline integers(x: i32[D]) -> i32[D] { return gelu(x) }\n"
	for _, s := range []string{ints, src + ints, ints + src} {
		if _, err := Build([]byte(s), Options{KudaPTX: true}); err == nil || !strings.Contains(err.Error(), "Kuda PTX") {
			t.Fatalf("expected integer rejection, got %v", err)
		}
	}
}
