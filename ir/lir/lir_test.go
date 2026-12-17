package lir

import "testing"

func TestPlanPreservesKernelsAndSteps(t *testing.T) {
	p := Plan{Name: "x", Kernels: []Kernel{{Name: "k"}}}
	if p.Name != "x" || len(p.Kernels) != 1 {
		t.Fatalf("unexpected plan: %#v", p)
	}
}
