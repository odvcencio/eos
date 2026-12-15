package backends_test

import (
	"context"
	"math"
	"testing"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/compiler"
	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/internal/fallback"
	"m31labs.dev/eos/runtime/backends/metal"
	"m31labs.dev/eos/runtime/backends/vulkan"
)

func TestCrossPlatformCompiledGPUPlan(t *testing.T) {
	for _, tc := range []struct {
		kind   eosartifact.BackendKind
		probe  func() (backend.MatMulAccelerator, error)
		create func() backend.Backend
	}{
		{eosartifact.BackendMetal, metal.NewMatMulAccelerator, func() backend.Backend { return metal.New() }},
		{eosartifact.BackendVulkan, vulkan.NewMatMulAccelerator, func() backend.Backend { return vulkan.New() }},
	} {
		t.Run(string(tc.kind), func(t *testing.T) {
			accel, err := tc.probe()
			if err != nil {
				t.Fatal(err)
			}
			if accel == nil {
				t.Skip("compute device unavailable")
			}
			software := false
			if device, ok := accel.(interface {
				DeviceName() string
				DeviceType() string
				HardwareGPU() bool
			}); ok {
				software = !device.HardwareGPU()
				t.Logf("%s plan device: %s (%s)", tc.kind, device.DeviceName(), device.DeviceType())
			}
			accel.Close()
			checkPlan(t, tc.create(), software)
		})
	}
}

func checkPlan(t *testing.T, target backend.Backend, software bool) {
	bundle, err := compiler.Build([]byte(`
param weights: f32[67,67] @weight("weights")
pipeline project(x: f32[2,3,67]) -> f32[2,3,67] {
    let a = @scaled_attention_scores(x, weights)
    let b = rope(a)
    let c = layernorm(b)
    let d = rmsnorm(c)
    return softmax(d)
}
`), compiler.Options{})
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	load := func(engine backend.Backend) backend.Executor {
		t.Helper()
		weights := make([]float32, 67*67)
		for i := range weights {
			weights[i] = float32((i*i+3*i)%41-20) / 11
		}
		params := map[string]backend.WeightBinding{"weights": {Name: "weights", Data: backend.NewTensorF32([]int{67, 67}, weights)}}
		program, err := engine.Load(ctx, bundle.Artifact, params)
		if err != nil {
			t.Fatal(err)
		}
		return program
	}
	x := make([]float32, 2*3*67)
	for i := range x {
		x[i] = float32((i*13)%31-15) / 15
	}
	req := backend.Request{Entry: "project", Inputs: map[string]any{"x": backend.NewTensorF32([]int{2, 3, 67}, x)}}
	run := func(executor backend.Executor) backend.Result {
		t.Helper()
		result, err := executor.Run(ctx, req)
		if err != nil {
			t.Fatal(err)
		}
		return result
	}
	want := run(load(fallback.New(target.Kind(), "host reference")))
	got := run(load(target))
	if got.Accounting.TotalSteps != 6 || got.Accounting.SyncCount != 5 || got.Accounting.DownloadBytes != int64(5*len(x)*4) {
		t.Fatalf("expected five submissions with readback, got %+v", got.Accounting)
	}
	if software {
		if got.Accounting.DeviceSteps != 0 || got.Accounting.FallbackReasons["vulkan_non_gpu_device"] != 5 {
			t.Fatalf("software Vulkan counted as GPU: %+v", got.Accounting)
		}
	} else if got.Accounting.DeviceSteps != 5 || got.Accounting.HostSteps != 1 || got.Accounting.FallbackSteps != 0 {
		t.Fatalf("%s fell back during supported plan: %+v", target.Kind(), got.Accounting)
	}
	t.Logf("accounting: %+v", got.Accounting)
	for key, ref := range want.Outputs {
		a, b := floats(t, got.Outputs[key].Data), floats(t, ref.Data)
		if len(a) != len(b) || len(a) != len(x) {
			t.Fatalf("output %q has lengths %d and %d, expected %d", key, len(a), len(b), len(x))
		}
		max := 0.0
		for i := range a {
			err := math.Abs(float64(a[i] - b[i]))
			if math.IsNaN(err) || err > 2e-6 {
				t.Fatalf("output %q[%d] = %.8g, reference %.8g", key, i, a[i], b[i])
			}
			if err > max {
				max = err
			}
		}
		t.Logf("output %q max absolute delta %.3g", key, max)
	}
}

func floats(t *testing.T, data any) []float32 {
	t.Helper()
	switch value := data.(type) {
	case *backend.Tensor:
		return value.F32
	case []float32:
		return value
	default:
		t.Fatalf("unexpected tensor type %T", data)
		return nil
	}
}
