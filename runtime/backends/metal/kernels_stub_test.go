//go:build !darwin || !cgo

package metal

import "testing"

func TestMetalMatMulStub(t *testing.T) {
	accel, err := NewMatMulAccelerator()
	if err != nil || accel != nil {
		t.Fatalf("stub factory returned %v, %v", accel, err)
	}
}
