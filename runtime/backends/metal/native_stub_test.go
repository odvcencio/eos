//go:build !darwin || !cgo

package metal

import (
	"strings"
	"testing"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
)

func TestStubMatMulReportsUnavailable(t *testing.T) {
	rt := &deviceRuntime{}
	_, err := rt.runMatMulWithTranspose(nil, eosartifact.ValueType{}, false, false)
	if err == nil || !strings.Contains(err.Error(), "Metal device is unavailable") {
		t.Fatalf("error = %v", err)
	}
	if _, err := rt.bindMatMulBuffer(nil); err == nil {
		t.Fatal("bindMatMulBuffer unexpectedly succeeded")
	}
	_, err = rt.runMatMulWithBuffers(nil, eosartifact.ValueType{}, false, false, nil, nil, 1)
	if err == nil {
		t.Fatal("runMatMulWithBuffers unexpectedly succeeded")
	}
	_ = backend.StepDispatchResult{}
}
