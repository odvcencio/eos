package vulkan

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"testing"
	"time"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
)

func TestVulkanMatMul(t *testing.T) {
	accel, err := NewMatMulAccelerator()
	if err != nil {
		t.Fatal(err)
	}
	if accel == nil {
		if !MatMulCompiled {
			t.Skip("native Vulkan requires Linux or Windows with cgo")
		}
		t.Skip("no Vulkan 1.1 compute device available")
	}
	t.Cleanup(accel.Close)
	device := accel.(interface {
		DeviceName() string
		DeviceType() string
	})
	hardware := device.DeviceType() == "integrated_gpu" || device.DeviceType() == "discrete_gpu" || device.DeviceType() == "virtual_gpu"
	t.Logf("device: %s (%s)", device.DeviceName(), device.DeviceType())
	registered, kind, err := backend.NewPreferredMatMulAccelerator(eosartifact.BackendVulkan)
	if err != nil || registered == nil || kind != eosartifact.BackendVulkan {
		t.Fatalf("registered factory returned %v, %q, %v", registered, kind, err)
	}
	registered.Close()

	outType := eosartifact.ValueType{Tensor: &eosartifact.TensorType{DType: "f32"}}
	for _, tc := range []struct {
		name                 string
		m, k, n, batches     int
		batchedRight, tl, tr bool
	}{
		{"scalar", 1, 1, 1, 1, false, false, false},
		{"tile_edges", 37, 64, 53, 1, false, false, false},
		{"bert", 128, 384, 384, 1, false, false, false},
		{"left_transpose", 13, 19, 7, 1, false, true, false},
		{"right_transpose", 13, 19, 7, 1, false, false, true},
		{"both_transpose", 13, 19, 7, 1, false, true, true},
		{"broadcast_rhs", 9, 11, 7, 3, false, false, false},
		{"batched_transpose", 9, 11, 7, 3, true, true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(393))
			matrix := func(rows, cols, batch int, transpose bool) *backend.Tensor {
				if transpose {
					rows, cols = cols, rows
				}
				shape := []int{rows, cols}
				if batch > 1 {
					shape = []int{batch, rows, cols}
				}
				data := make([]float32, batch*rows*cols)
				for i := range data {
					data[i] = rng.Float32()*2 - 1
				}
				return backend.NewTensorF32(shape, data)
			}
			rb := 1
			if tc.batchedRight {
				rb = tc.batches
			}
			lhs := matrix(tc.m, tc.k, tc.batches, tc.tl)
			rhs := matrix(tc.k, tc.n, rb, tc.tr)
			at := func(tensor *backend.Tensor, b, i, j int, transpose bool) float64 {
				shape := tensor.Shape
				rows, cols := shape[len(shape)-2], shape[len(shape)-1]
				if len(shape) == 2 {
					b = 0
				}
				if transpose {
					i, j = j, i
				}
				return float64(tensor.F32[(b*rows+i)*cols+j])
			}
			want := make([]float64, tc.batches*tc.m*tc.n)
			for b := range tc.batches {
				for i := range tc.m {
					for j := range tc.n {
						var sum float64
						for k := range tc.k {
							sum += at(lhs, b, i, k, tc.tl) * at(rhs, b, k, j, tc.tr)
						}
						want[(b*tc.m+i)*tc.n+j] = sum
					}
				}
			}
			shape := []int{tc.m, tc.n}
			if tc.batches > 1 {
				shape = []int{tc.batches, tc.m, tc.n}
			}
			var res backend.StepDispatchResult
			var err error
			inputs := []*backend.Tensor{lhs, rhs}
			if tc.tl || tc.tr {
				res, err = accel.RunMatMulWithTranspose(inputs, outType, tc.tl, tc.tr)
			} else {
				res, err = accel.RunMatMul(inputs, outType)
			}
			if err != nil {
				t.Fatal(err)
			}
			if len(res.Outputs) != 1 || !slices.Equal(res.Outputs[0].Shape, shape) || res.Outputs[0].DType != "f32" || len(res.Outputs[0].F32) != len(want) || res.Metadata["device_execution"] != hardware {
				t.Fatalf("unexpected output for %v: %+v", shape, res)
			}
			var maxDiff float64
			for i, got := range res.Outputs[0].F32 {
				maxDiff = math.Max(maxDiff, math.Abs(float64(got)-want[i]))
			}
			t.Logf("max_abs_diff = %.8g", maxDiff)
			if !(maxDiff < 1e-4) {
				t.Fatalf("max_abs_diff = %g", maxDiff)
			}
		})
	}

	t.Run("bindings", func(t *testing.T) {
		m := backend.NewTensorF32([]int{1, 2}, []float32{2, 3})
		if err := accel.BindMatrix("w", m); err != nil {
			t.Fatal(err)
		}
		m.F32[0] = 5
		for _, left := range []bool{false, true} {
			var result backend.StepDispatchResult
			var err error
			if left {
				result, err = accel.RunMatMulWithBoundLeft("w", m, outType, false, true)
			} else {
				result, err = accel.RunMatMulWithBoundRight(m, "w", outType, false, true)
			}
			if err != nil || result.Outputs[0].F32[0] != 19 {
				t.Fatalf("bound left=%v: %v, %v", left, result, err)
			}
		}
		if err := accel.BindMatrix("w", m); err != nil {
			t.Fatal(err)
		}
		r, err := accel.RunMatMulWithBoundRight(m, "w", outType, false, true)
		if err != nil || r.Outputs[0].F32[0] != 34 {
			t.Fatalf("rebind: %v, %v", r, err)
		}
		if s := accel.Stats(); s.BoundMatrices != 1 || s.BoundLeftCalls != 1 || s.BoundRightCalls != 2 || s.UploadedBytes != 16 {
			t.Fatalf("stats: %+v", s)
		}
		if err := accel.UnbindMatrix("w"); err != nil {
			t.Fatal(err)
		}
		if _, err := accel.RunMatMulWithBoundRight(m, "w", outType, false, true); err == nil {
			t.Fatal("missing binding accepted")
		}
	})
	for _, tc := range []struct {
		dtype      string
		mid, small float32
	}{
		{"q8", 65.0 / 127, 5.0 / 127},
		{"q4", 4.0 / 7, 0},
	} {
		t.Run("bound_"+tc.dtype, func(t *testing.T) {
			// The second row distinguishes a matrix-wide scale from per-row scales.
			values := []float32{1, -0.51, 0.51, 0.04}
			w := backend.NewTensorF32([]int{2, 2}, values)
			w.DType = tc.dtype
			before := accel.Stats()
			if err := accel.BindMatrix("weight", w); err != nil {
				t.Fatal(err)
			}
			defer accel.UnbindMatrix("weight")
			if !slices.Equal(w.F32, values) {
				t.Fatalf("binding mutated source weights: %v", w.F32)
			}
			clear(w.F32)
			identity := backend.NewTensorF32([]int{2, 2}, []float32{1, 0, 0, 1})
			want := []float32{1, -tc.mid, tc.mid, tc.small}
			for _, left := range []bool{false, true} {
				var result backend.StepDispatchResult
				var err error
				if left {
					result, err = accel.RunMatMulWithBoundLeft("weight", identity, outType, false, false)
				} else {
					result, err = accel.RunMatMulWithBoundRight(identity, "weight", outType, false, false)
				}
				if err != nil {
					t.Fatal(err)
				}
				if result.Metadata["device_execution"] != hardware || len(result.Outputs) != 1 ||
					!slices.EqualFunc(result.Outputs[0].F32, want, func(a, b float32) bool {
						return math.Abs(float64(a-b)) < 1e-6
					}) {
					t.Fatalf("bound left=%v: got %+v, want %v on Vulkan", left, result, want)
				}
			}
			if after := accel.Stats(); after.QuantizePasses-before.QuantizePasses != 1 || after.QuantizedBytes-before.QuantizedBytes != 16 {
				t.Fatalf("quantization stats before %+v, after %+v", before, after)
			}
		})
	}
	t.Run("invalid_shapes", func(t *testing.T) {
		for i, shape := range [][]int{{2}, {2, 2}, {-1, 3}, {int(^uint(0) >> 1), 2}} {
			t.Run(fmt.Sprint(i), func(t *testing.T) {
				m := backend.NewTensorF32(shape, []float32{1})
				if _, err := accel.RunMatMul([]*backend.Tensor{m, m}, outType); err == nil {
					t.Fatal("invalid matrix accepted")
				}
			})
		}
	})
}

func TestVulkanMatMulTiledSpeedup(t *testing.T) {
	accel, err := NewMatMulAccelerator()
	if err != nil {
		t.Fatal(err)
	}
	if accel == nil {
		if !MatMulCompiled {
			t.Skip("native Vulkan requires Linux or Windows with cgo")
		}
		t.Skip("no Vulkan 1.1 compute device available")
	}
	t.Cleanup(accel.Close)

	type tiledBencher interface {
		DeviceName() string
		benchMatMulKernel(left, right []float32, m, k, n, iters int, tiled bool) ([]float32, time.Duration, error)
	}
	tb, ok := accel.(tiledBencher)
	if !ok {
		t.Skip("tiled benchmark requires native Vulkan accelerator")
	}
	t.Logf("device: %s", tb.DeviceName())

	for _, tc := range []struct {
		name         string
		m, k, n      int
		baseIters    int
		tiledIters   int
	}{
		{"1024x1024x1024", 1024, 1024, 1024, 3, 10},
		{"256x4096x4096", 256, 4096, 4096, 2, 10},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(42))
			left := make([]float32, tc.m*tc.k)
			right := make([]float32, tc.k*tc.n)
			for i := range left {
				left[i] = (rng.Float32()*2 - 1) * 0.25
			}
			for i := range right {
				right[i] = (rng.Float32()*2 - 1) * 0.25
			}
			baseOut, baseDur, err := tb.benchMatMulKernel(left, right, tc.m, tc.k, tc.n, tc.baseIters, false)
			if err != nil {
				t.Fatalf("baseline 8x8 failed: %v", err)
			}
			tiledOut, tiledDur, err := tb.benchMatMulKernel(left, right, tc.m, tc.k, tc.n, tc.tiledIters, true)
			if err != nil {
				t.Fatalf("tiled 64x64 failed: %v", err)
			}
			var maxAbs float64
			for i := range baseOut {
				d := math.Abs(float64(tiledOut[i] - baseOut[i]))
				if d > maxAbs {
					maxAbs = d
				}
			}
			flops := 2.0 * float64(tc.m) * float64(tc.k) * float64(tc.n)
			baseMS := float64(baseDur.Nanoseconds()) / 1e6
			tiledMS := float64(tiledDur.Nanoseconds()) / 1e6
			baseGFLOPS := flops / baseDur.Seconds() / 1e9
			tiledGFLOPS := flops / tiledDur.Seconds() / 1e9
			speedup := baseMS / tiledMS
			t.Logf("%s: 8x8=%.3f ms (%.1f GFLOPS) | 64x64=%.3f ms (%.1f GFLOPS) | speedup=%.2fx | max_abs=%.3e",
				tc.name, baseMS, baseGFLOPS, tiledMS, tiledGFLOPS, speedup, maxAbs)
			if !(maxAbs < 1e-4) {
				t.Fatalf("max_abs mismatch %g >= 1e-4", maxAbs)
			}
		})
	}
}
