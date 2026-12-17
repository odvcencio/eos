//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import "testing"

func TestCUDAFusedSwiGLURotateSelection(t *testing.T) {
	if got := selectSwiGLURotateKernel(true, 0, 0, true, true); got != swiGLURotatePlain {
		t.Fatalf("plain selection = %v", got)
	}
	if got := selectSwiGLURotateKernel(true, 2, 2, true, true); got != swiGLURotateSoftcap {
		t.Fatalf("softcap selection = %v", got)
	}
	if got := selectSwiGLURotateKernel(false, 0, 0, true, true); got != swiGLURotateNone {
		t.Fatalf("rotation-disabled selection = %v", got)
	}
	if got := selectSwiGLURotateKernel(true, 1, 0, true, false); got != swiGLURotateNone {
		t.Fatalf("missing softcap selection = %v", got)
	}
}

func TestNVFP4ReuseTracker(t *testing.T) {
	var tr nvfp4ReuseTracker
	tr.record(10, 16)
	if !tr.reusable(10, 16) || tr.reusable(10, 8) || tr.reusable(11, 16) {
		t.Fatal("reuse key mismatch")
	}
	tr.invalidate(10)
	if tr.reusable(10, 16) {
		t.Fatal("mutation failed to invalidate")
	}
	tr.record(10, 16)
	tr.endStep()
	if tr.reusable(10, 16) {
		t.Fatal("step end failed to invalidate")
	}
	tr.record(0, 16)
	if tr.reusable(0, 16) {
		t.Fatal("zero pointer must not be reused")
	}
}

var _ = testing.T{}
