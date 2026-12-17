package fallback

import (
	"context"
	"errors"
	"os"
	"testing"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
)

func TestStrictFallbackDispatchRejectsKernelAndStep(t *testing.T) {
	for _, mode := range []string{"setter", "environment"} {
		t.Run(mode, func(t *testing.T) {
			t.Setenv("EOS_REQUIRE_DEVICE_EXECUTION", "")
			e := &executor{label: "test"}
			if mode == "setter" {
				e.requireDevice = true
			} else if err := os.Setenv("EOS_REQUIRE_DEVICE_EXECUTION", "1"); err != nil {
				t.Fatal(err)
			}
			if _, err := e.dispatchKernel(context.Background(), eosartifact.Kernel{}, nil); !errors.Is(err, ErrDeviceExecutionUnavailable) {
				t.Fatalf("kernel error = %v", err)
			}
			if _, _, err := e.dispatchStep(context.Background(), eosartifact.Step{}, eosartifact.ValueType{}, nil); !errors.Is(err, ErrDeviceExecutionUnavailable) {
				t.Fatalf("step error = %v", err)
			}
		})
	}
}

func TestFallbackDispatchMetadata(t *testing.T) {
	prog := backend.NativeKernelProgram{LaunchConfig: map[string]any{"device_execution": false, "execution_mode": "host_fallback"}, Fallback: func([]*backend.Tensor) ([]*backend.Tensor, error) { return nil, nil }}
	e := &executor{label: "test", native: map[string]backend.NativeKernelProgram{"k": prog}}
	got, err := e.dispatchKernel(context.Background(), eosartifact.Kernel{Name: "k"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got.Metadata["device_execution"] != false || got.Metadata["execution_mode"] != "host_fallback" {
		t.Fatalf("metadata = %#v", got.Metadata)
	}
}

func TestFallbackNewKind(t *testing.T) {
	if New("test", "test").Kind() != "test" {
		t.Fatal("wrong backend kind")
	}
}
