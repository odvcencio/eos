//go:build linux && cgo

package cuda

import (
	"context"
	"math"
	"testing"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/compiler"
	er "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/directml"
)

func TestNativeBodyCUDAExecution(t *testing.T) {
	single := "kernel f(x: f32[T,D]) -> f32[T,D] { let n = normalize(x) return n }\npipeline p(x: f32[T,D]) -> f32[T,D] { return f(x) }"
	combined := "kernel f(x: f32[T,D]) -> f32[T,D] { let n = normalize(x) return gelu(n) }\npipeline p(x: f32[T,D]) -> f32[T,D] { return f(x) }"
	split := "pipeline p(x: f32[T,D]) -> f32[T,D] { let n = normalize(x) return gelu(n) }"
	returnedX := "kernel f(x: f32[T,D]) -> f32[T,D] { let n = normalize(x) return x }\npipeline p(x: f32[T,D]) -> f32[T,D] { return f(x) }"

	cases := []struct {
		name         string
		src          string
		device, host int
		stale        bool
	}{
		{"single normalize", single, 1, 0, false},
		{"split pipeline", split, 2, 0, false},
		{"combined", combined, 0, 1, false},
		{"return input after normalize", returnedX, 0, 1, false},
		{"legacy normalize source", combined, 0, 1, true},
	}

	ctx := context.Background()
	build := func(t *testing.T, src string) *compiler.Bundle {
		bundle, err := compiler.Build([]byte(src), compiler.Options{ModuleName: "probe"})
		if err != nil {
			t.Fatalf("build: %v", err)
		}
		return bundle
	}
	singleMod := build(t, single).Artifact
	staleVariants := singleMod.Kernels[0].Variants

	run := func(t *testing.T, b backend.Backend, mod *eosartifact.Module) backend.Result {
		prog, err := er.New(b).Load(ctx, mod)
		if err != nil {
			t.Fatalf("load %s: %v", b.Kind(), err)
		}
		res, err := prog.Run(ctx, backend.Request{Entry: "p", Inputs: map[string]any{"x": backend.NewTensorF32([]int{2, 2}, []float32{3, 4, -1, 2})}})
		if err != nil {
			t.Fatalf("run %s: %v", b.Kind(), err)
		}
		return res
	}
	out := func(t *testing.T, res backend.Result) []float32 {
		tensor, ok := res.Outputs["result"].Data.(*backend.Tensor)
		if !ok || tensor == nil {
			t.Fatalf("result is %T", res.Outputs["result"].Data)
		}
		return tensor.F32
	}
	check := func(t *testing.T, name string, got, want []float32) {
		if len(got) != 4 || len(want) != 4 {
			t.Fatalf("%s: got %v want %v", name, got, want)
		}
		for i := range want {
			if !(math.Abs(float64(got[i]-want[i])) <= 1e-6) {
				t.Fatalf("%s[%d]: got %v want %v", name, i, got[i], want[i])
			}
		}
	}

	cudaBackend := defaultCUDABackend()
	if cudaBackend == nil {
		t.Skip("CUDA backend unavailable")
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mod := build(t, tc.src).Artifact
			if tc.stale {
				mod.Kernels[0].Variants = staleVariants
			}
			hostRes := run(t, directml.New(), mod)
			got := run(t, cudaBackend, mod)
			check(t, "output", out(t, got), out(t, hostRes))
			if got.Accounting.DeviceKernelLaunches != tc.device || got.Accounting.HostKernelLaunches != tc.host {
				t.Fatalf("launches device/host = %d/%d, want %d/%d", got.Accounting.DeviceKernelLaunches, got.Accounting.HostKernelLaunches, tc.device, tc.host)
			}
		})
	}
}
