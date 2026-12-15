//go:build darwin && cgo

package metal

import (
	"math"
	"testing"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
)

func TestMetalResidentProjection(t *testing.T) {
	accel, err := NewMatMulAccelerator()
	if err != nil {
		t.Fatal(err)
	}
	if accel == nil {
		t.Skip("no Metal device available")
	}
	defer accel.Close()
	weights := backend.NewTensorF32([]int{3, 2}, []float32{1, 2, 3, 4, 5, 6})
	query := backend.NewTensorF32([]int{1, 3}, []float32{1, 2, 3})
	outType := eosartifact.ValueType{Tensor: &eosartifact.TensorType{DType: "f32"}}
	if err := accel.BindMatrix("projection", weights); err != nil {
		t.Fatal(err)
	}
	clear(weights.F32)
	for range 3 {
		result, err := accel.RunMatMulWithBoundRight(query, "projection", outType, false, false)
		if err != nil {
			t.Fatal(err)
		}
		for i, want := range []float32{22, 28} {
			if got := result.Outputs[0].F32[i]; math.Abs(float64(got-want)) > 1e-5 {
				t.Fatalf("output[%d] = %g, want %g", i, got, want)
			}
		}
		if result.Metadata["rhs_residency"] != "device_resident" || result.Metadata["upload_bytes"] != int64(12) {
			t.Fatalf("unexpected residency record: %+v", result.Metadata)
		}
	}
	// Exercise a non-unit alpha through MPS, as used for attention scores.
	a := accel.(*matMulAccelerator)
	result, err := a.device.runMatMulWithBuffers([]*backend.Tensor{query, a.bound["projection"].tensor}, outType, false, false, nil, a.bound["projection"].buffer, 0.5)
	if err != nil || result.Outputs[0].F32[0] != 11 || result.Outputs[0].F32[1] != 14 {
		t.Fatalf("scaled resident projection = %+v, err = %v", result, err)
	}
	stats := accel.Stats()
	if stats.BindCalls != 1 || stats.UploadedBytes != 24 || stats.RunUploadedBytes != 36 || stats.RunDownloadedBytes != 24 {
		t.Fatalf("unexpected transfer totals: %+v", stats)
	}
	if err := accel.UnbindMatrix("projection"); err != nil {
		t.Fatal(err)
	}
	if _, err := accel.RunMatMulWithBoundRight(query, "projection", outType, false, false); err == nil {
		t.Fatal("unbound matrix could still be executed")
	}
	t.Logf("Metal projection uploaded %d weight bytes once and %d query bytes across three runs", stats.UploadedBytes, stats.RunUploadedBytes)
}

func BenchmarkMetalProjection(b *testing.B) {
	const cols = 768
	accel, err := NewMatMulAccelerator()
	if err != nil || accel == nil {
		b.Skipf("Metal unavailable: %v", err)
	}
	defer accel.Close()
	data := make([]float32, cols*cols)
	for i := range data {
		data[i] = float32(i%101-50) / 1000
	}
	weights := backend.NewTensorF32([]int{cols, cols}, data)
	query := backend.NewTensorF32([]int{1, cols}, data[:cols])
	outType := eosartifact.ValueType{Tensor: &eosartifact.TensorType{DType: "f32"}}
	if err := accel.BindMatrix("projection", weights); err != nil {
		b.Fatal(err)
	}
	b.Run("upload_weights", func(b *testing.B) {
		benchmarkMetalProjection(b, accel, func() (backend.StepDispatchResult, error) {
			return accel.RunMatMul([]*backend.Tensor{query, weights}, outType)
		})
	})
	b.Run("resident_weights", func(b *testing.B) {
		benchmarkMetalProjection(b, accel, func() (backend.StepDispatchResult, error) {
			return accel.RunMatMulWithBoundRight(query, "projection", outType, false, false)
		})
	})
}

func benchmarkMetalProjection(b *testing.B, accel backend.MatMulAccelerator, run func() (backend.StepDispatchResult, error)) {
	if _, err := run(); err != nil {
		b.Fatal(err)
	}
	before := accel.Stats()
	for b.Loop() {
		if _, err := run(); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(float64(accel.Stats().RunUploadedBytes-before.RunUploadedBytes)/float64(b.N), "upload-B/op")
}
