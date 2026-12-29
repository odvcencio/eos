//go:build linux && cgo

package cuda

import (
	"context"
	"math"
	"os"
	"testing"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/compiler"
	"m31labs.dev/eos/runtime/backend"
)

func TestKudaMLLArithmetic(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on a CUDA device")
	}
	// The sealed image must execute even with runtime Kuda overrides off.
	t.Setenv("EOS_KUDA", "0")
	const src = `
pipeline sum(a: f32[T, D], b: f32[T, D]) -> f32[T, D] { return a + b }
pipeline half(x: f16[T, D], y: f16[T, D]) -> f16[T, D] { return x + y }
pipeline diff(a: f32[T, D], b: f32[T, D]) -> f32[T, D] { return a - b }
pipeline product(a: f32[T, D], b: f32[T, D]) -> f32[T, D] { return a * b }
pipeline quotient(a: f32[T, D], b: f32[T, D]) -> f32[T, D] { return a / b }
`
	bundle, err := compiler.Build([]byte(src), compiler.Options{ModuleName: "arithmetic", KudaPTX: true})
	if err != nil {
		t.Fatal(err)
	}
	image, err := eosartifact.EncodeMLL(bundle.Artifact)
	if err != nil {
		t.Fatal(err)
	}
	mod, err := eosartifact.DecodeMLL(image)
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	exec, err := New().Load(ctx, mod, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer exec.(*executor).Close()
	const n = 513
	a, b := make([]float32, n), make([]float32, n)
	for i := range a {
		a[i] = float32(i-300) / 9
		b[i] = float32(1+i%13) / 7
	}
	for name, fn := range map[string]func(float32, float32) float32{
		"sum":      func(a, b float32) float32 { return a + b },
		"diff":     func(a, b float32) float32 { return a - b },
		"product":  func(a, b float32) float32 { return a * b },
		"quotient": func(a, b float32) float32 { return a / b },
	} {
		res, err := exec.Run(ctx, backend.Request{Entry: name, Inputs: map[string]any{
			"a": backend.NewTensorF32([]int{1, n}, a), "b": backend.NewTensorF32([]int{1, n}, b),
		}})
		if err != nil {
			t.Fatal(err)
		}
		if len(res.Outputs) != 1 {
			t.Fatalf("%s outputs %d", name, len(res.Outputs))
		}
		for _, v := range res.Outputs {
			if v.Metadata["device_execution"] != true || v.Metadata["launch_compiler"] != "offline_ptx" {
				t.Fatalf("%s did not launch offline PTX: %v", name, v.Metadata)
			}
			if typ := v.Data.(*backend.Tensor).DType; typ != "f32" {
				t.Fatalf("%s returned %s", name, typ)
			}
			got := v.Data.(*backend.Tensor).F32
			if len(got) != n {
				t.Fatalf("%s length %d", name, len(got))
			}
			for i, x := range got {
				if want := fn(a[i], b[i]); math.Float32bits(x) != math.Float32bits(want) {
					t.Fatalf("%s[%d] got %g want %g", name, i, x, want)
				}
			}
		}
	}
	// Half shares binary_add with sum. F16 parameters accept F32 buffers.
	for _, x := range []*backend.Tensor{backend.NewTensorF16([]int{1, 2}, []float32{1, 2}), backend.NewTensorF32([]int{1, 2}, []float32{1, 2})} {
		for _, y := range []*backend.Tensor{backend.NewTensorF16([]int{1, 2}, []float32{3, 4}), backend.NewTensorF32([]int{1, 2}, []float32{3, 4})} {
			res, err := exec.Run(ctx, backend.Request{Entry: "half", Inputs: map[string]any{"x": x, "y": y}})
			if err != nil {
				t.Fatal(err)
			}
			if len(res.Outputs) != 1 {
				t.Fatal("missing half output")
			}
			for _, v := range res.Outputs {
				out := v.Data.(*backend.Tensor)
				if v.Metadata["launch_compiler"] != "offline_ptx" || v.Type.Tensor.DType != "f16" || out.DType != "f16" || len(out.F32) != 2 || out.F32[0] != 4 || out.F32[1] != 6 {
					t.Fatalf("half(%s,%s) output: %+v", x.DType, y.DType, v)
				}
			}
		}
	}
}

func TestKudaResidualMaps(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on a CUDA device")
	}
	for _, mode := range []string{"0", "all"} {
		t.Run(mode, func(t *testing.T) {
			t.Setenv("EOS_KUDA", mode)
			k, err := NewFastKernels(nil)
			if err != nil {
				t.Fatal(err)
			}
			defer k.Close()
			wantKuda := mode == "all" && supportsKudaPTX(int(k.rt.ptr.major), int(k.rt.ptr.minor))
			if (k.maps != nil) != wantKuda {
				t.Fatalf("unexpected Kuda module selection: got maps=%v want=%v (sm_%d%d)", k.maps != nil, wantKuda, k.rt.ptr.major, k.rt.ptr.minor)
			}
			if k.maps != nil && (k.funcs[fkAddF32] != k.maps.funcs[0] || k.funcs[fkAddInplaceF32] != k.maps.funcs[1]) {
				t.Fatal("FP32 residuals still use NVRTC")
			}
			const n = 513
			a, b := make([]float32, n+1), make([]float32, n+1)
			for i := range a {
				a[i] = float32(i - 127)
				b[i] = float32(i+1) / 16
			}
			x, err := k.UploadF32(a)
			if err != nil {
				t.Fatal(err)
			}
			defer k.Free(x)
			y, err := k.UploadF32(b)
			if err != nil {
				t.Fatal(err)
			}
			defer k.Free(y)
			dst, err := k.UploadF32(a)
			if err != nil {
				t.Fatal(err)
			}
			defer k.Free(dst)
			if err := k.Add(k.Stream(), x, y, dst, n, false); err != nil {
				t.Fatal(err)
			}
			if err := k.AddInplace(k.Stream(), dst, y, n, false); err != nil {
				t.Fatal(err)
			}
			got := make([]float32, n+1)
			if err := k.DownloadF32(got, dst); err != nil {
				t.Fatal(err)
			}
			for i, v := range got {
				want := a[i]
				if i < n {
					want += 2 * b[i]
				}
				if v != want {
					t.Fatalf("residual[%d] = %g want %g", i, v, want)
				}
			}
		})
	}
}

func TestKudaMapRejectsInvalidStorageBeforeLaunch(t *testing.T) {
	a := backend.NewTensorI32([]int{1}, []int32{8})
	b := backend.NewTensorF32([]int{1}, []float32{9})
	rt := new(deviceRuntime)
	for _, inputs := range [][]*backend.Tensor{{a, b}, {b, a}, {a, a}} {
		if _, err := rt.runElementWiseKernel(nil, eosartifact.Kernel{}, nil, inputs); err == nil {
			t.Fatal("accepted missing float storage")
		}
	}
	empty := backend.NewTensorF32([]int{0, 2}, nil)
	got, err := rt.runElementWiseKernel(nil, eosartifact.Kernel{}, nil, []*backend.Tensor{empty, empty})
	if err != nil || len(got) != 1 || !empty.EqualShape(got[0]) {
		t.Fatalf("empty output: %v %v", got, err)
	}
	// Overflowing shape whose wrapped 64-bit product would equal 0 must fail.
	overflow := &backend.Tensor{DType: "f32", Shape: []int{1 << 32, 1 << 32}}
	if _, err := rt.runElementWiseKernel(nil, eosartifact.Kernel{}, nil, []*backend.Tensor{overflow, overflow}); err == nil {
		t.Fatal("accepted overflowing element-wise shape")
	}
	if overflow.Elements() != -1 {
		t.Fatalf("overflow.Elements() = %d, want -1", overflow.Elements())
	}
}

func TestSupportsKudaPTX(t *testing.T) {
	for _, tc := range []struct {
		major, minor int
		want         bool
	}{
		{6, 1, false},
		{7, 0, false},
		{7, 4, false},
		{7, 5, true},
		{8, 0, true},
		{9, 0, true},
	} {
		if got := supportsKudaPTX(tc.major, tc.minor); got != tc.want {
			t.Fatalf("supportsKudaPTX(%d, %d) = %v, want %v", tc.major, tc.minor, got, tc.want)
		}
	}
}
