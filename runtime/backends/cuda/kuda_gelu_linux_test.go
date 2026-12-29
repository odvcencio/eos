//go:build linux && cgo

package cuda

import (
	"context"
	"fmt"
	"math"
	"os"
	"testing"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/compiler"
	"m31labs.dev/eos/runtime/backend"
)

func TestKudaGELUBounds(t *testing.T) {
	k := new(FastKernels)
	for _, bf := range []bool{true, false} {
		for _, n := range []int{-1, 0, math.MaxInt32} {
			for _, err := range []error{k.GELUFwd(0, 0, 0, n, bf), k.GELUBwd(0, 0, 0, 0, n, bf)} {
				if (err != nil) != (n > 0) {
					t.Fatalf("GELU n=%d: %v", n, err)
				}
			}
		}
	}
	rt := new(deviceRuntime)
	kernel := eosartifact.Kernel{
		Inputs: []eosartifact.ValueBinding{{Name: "x"}}, Outputs: []eosartifact.ValueBinding{{Name: "y"}},
		Body: []eosartifact.KernelOp{
			{Kind: eosartifact.KernelOpPointwise, Op: "gelu", Inputs: []string{"x"}, Outputs: []string{"v"}},
			{Kind: eosartifact.KernelOpReturn, Op: "return", Outputs: []string{"v"}},
		},
	}
	for _, in := range []*backend.Tensor{
		backend.NewTensorI32([]int{2}, []int32{1, 2}),
		{DType: "f32", Shape: []int{-1, -1}, F32: []float32{0}},
		{DType: "f32", Shape: []int{3}, F32: []float32{0}},
		{DType: "f32", Shape: []int{65536, 65536}},
	} {
		if _, err := rt.runUnaryKernel(nil, kernel, nil, []*backend.Tensor{in}); err == nil {
			t.Fatalf("accepted %v %v", in.DType, in.Shape)
		}
	}
	empty := backend.NewTensorF32([]int{2, 0, 3}, nil)
	out, err := rt.runUnaryKernel(nil, kernel, nil, []*backend.Tensor{empty})
	if err != nil || len(out) != 1 || !empty.EqualShape(out[0]) {
		t.Fatalf("empty GELU: %v %v", out, err)
	}
}

func TestKudaGELUCUDAParity(t *testing.T) {
	cuda, kuda := kudaNormKernels(t, "0"), kudaNormKernels(t, "all")
	// Include both saturation regions, near-zero inputs, and a guard word.
	const n = 16387
	x, dy := make([]float32, n+1), make([]float32, n+1)
	for i := range n {
		x[i] = float32(i-8192) / 1024
		dy[i] = float32(i%29-14) / 8
	}
	x[n] = 17
	for _, bf := range []bool{false, true} {
		run := func(k *FastKernels) ([]float32, []float32) {
			a, g := normUpload(t, k, x, bf), normUpload(t, k, dy, bf)
			fwd, bwd := normUpload(t, k, x, bf), normUpload(t, k, x, bf)
			if err := k.GELUFwd(k.Stream(), a, fwd, n, bf); err != nil {
				t.Fatal(err)
			}
			if err := k.GELUBwd(k.Stream(), g, a, bwd, n, bf); err != nil {
				t.Fatal(err)
			}
			if err := k.Sync(); err != nil {
				t.Fatal(err)
			}
			read := func(ptr uint64) []float32 {
				if bf {
					return downloadFromBF16(t, k, ptr, n+1)
				}
				result := make([]float32, n+1)
				if err := k.DownloadF32(result, ptr); err != nil {
					t.Fatal(err)
				}
				return result
			}
			return read(fwd), read(bwd)
		}
		wantF, wantB := run(cuda)
		gotF, gotB := run(kuda)
		check := func(name string, got, want []float32) {
			t.Helper()
			if got[n] != 17 {
				t.Fatalf("%s wrote past end", name)
			}
			var maxDiff float64
			for i, v := range got[:n] {
				diff := math.Abs(float64(v - want[i]))
				// CUDA and Kuda evaluate tanh differently. When storing a BF16
				// result the two evaluations may straddle a rounding boundary.
				limit := 2e-6
				if bf {
					limit += math.Abs(float64(want[i])) / 128
				}
				if !(diff <= limit) {
					t.Fatalf("%s bf16=%t x=%g dy=%g got %g want %g (difference %g)", name, bf, x[i], dy[i], v, want[i], diff)
				}
				maxDiff = max(maxDiff, diff)
			}
			t.Logf("%s bf16=%t max absolute delta %g", name, bf, maxDiff)
		}
		check("forward", gotF, wantF)
		check("backward", gotB, wantB)
	}
}

func TestKudaMLLGELU(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on SM 75 or later")
	}
	t.Setenv("EOS_KUDA", "0")
	const src = `
pipeline activation(x: f32[D]) -> f32[D] {return gelu(x)}
pipeline halfact(x: f16[B,T,D]) -> f16[B,T,D] {return gelu(x)}
`
	b, err := compiler.Build([]byte(src), compiler.Options{KudaPTX: true})
	if err != nil {
		t.Fatal(err)
	}
	data, err := eosartifact.EncodeMLL(b.Artifact)
	if err != nil {
		t.Fatal(err)
	}
	mod, err := eosartifact.DecodeMLL(data)
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	exec, err := New().Load(ctx, mod, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer exec.(*executor).Close()
	for _, tc := range []struct {
		entry, dtype string
		shape        []int
	}{
		{"activation", "f32", []int{1026}}, {"halfact", "f16", []int{2, 3, 171}},
	} {
		x := make([]float32, 1026)
		for i := range x {
			x[i] = float32(i-512) / 64
		}
		r, err := exec.Run(ctx, backend.Request{Entry: tc.entry, Inputs: map[string]any{"x": backend.NewTensorF32(tc.shape, x)}})
		if err != nil {
			t.Fatal(err)
		}
		if len(r.Outputs) != 1 {
			t.Fatalf("outputs %d", len(r.Outputs))
		}
		for _, v := range r.Outputs {
			got := v.Data.(*backend.Tensor)
			if v.Metadata["launch_compiler"] != "offline_ptx" || v.Metadata["device_execution"] != true || got.DType != tc.dtype || len(got.F32) != len(x) {
				t.Fatalf("%s dtype=%s metadata=%v", tc.entry, got.DType, v.Metadata)
			}
			for i, val := range x {
				a := float64(val)
				want := 0.5 * a * (1 + math.Tanh(0.7978845608*(a+0.044715*a*a*a)))
				if diff := math.Abs(float64(got.F32[i]) - want); !(diff <= 2e-6) {
					t.Fatalf("%s[%d] got %g want %g", tc.entry, i, got.F32[i], want)
				}
			}
		}
	}
}

func BenchmarkKudaGELUTraining(b *testing.B) {
	for _, mode := range []string{"0", "all"} {
		b.Run(mode, func(b *testing.B) {
			k := kudaNormKernels(b, mode)
			for _, bf := range []bool{false, true} {
				const rows, cols = 128, 4096
				x, dy, _, out, _, _ := normFixture(b, k, rows, cols, bf)
				stream := k.Stream()
				for _, op := range []string{"forward", "backward"} {
					b.Run(fmt.Sprintf("bf16=%t/%s", bf, op), func(b *testing.B) {
						run := func() error {
							if op == "forward" {
								return k.GELUFwd(stream, x, out, rows*cols, bf)
							}
							return k.GELUBwd(stream, dy, x, out, rows*cols, bf)
						}
						if err := run(); err != nil {
							b.Fatal(err)
						}
						if err := k.Sync(); err != nil {
							b.Fatal(err)
						}
						b.ResetTimer()
						for range b.N {
							if err := run(); err != nil {
								b.Fatal(err)
							}
						}
						if err := k.Sync(); err != nil {
							b.Fatal(err)
						}
					})
				}
			}
		})
	}
}
