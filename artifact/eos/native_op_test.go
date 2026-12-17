package eos

import "testing"

func TestDirectKernelOp(t *testing.T) {
	k := Kernel{Inputs: []ValueBinding{{Name: "x"}}, Outputs: []ValueBinding{{Name: "y"}}, Body: []KernelOp{{Kind: KernelOpPointwise, Op: "gelu", Inputs: []string{"x"}, Outputs: []string{"z"}}, {Kind: KernelOpReturn, Op: "return", Outputs: []string{"z"}}}}
	if got := k.DirectKernelOp(); got != "gelu" {
		t.Fatalf("got %q", got)
	}
	k.Body[1].Outputs = []string{"wrong"}
	if got := k.DirectKernelOp(); got != "" {
		t.Fatalf("invalid direct chain got %q", got)
	}
}
func TestFusedKernelPatterns(t *testing.T) {
	for _, tc := range []struct {
		pattern string
		inputs  []string
		ops     []KernelOp
	}{
		{"matmul_bias_act", []string{"a", "b"}, []KernelOp{{Op: "matmul", Inputs: []string{"a", "b"}, Outputs: []string{"m"}}, {Op: "bias_add", Inputs: []string{"m", "a"}, Outputs: []string{"biased"}}, {Op: "gelu", Inputs: []string{"biased"}, Outputs: []string{"out"}}}},
		{"residual_rmsnorm", []string{"a", "b"}, []KernelOp{{Op: "binary_add", Inputs: []string{"a", "b"}, Outputs: []string{"sum"}}, {Op: "rmsnorm", Inputs: []string{"sum"}, Outputs: []string{"out"}}}},
		{"dequant_matmul", []string{"q"}, []KernelOp{{Op: "dequant", Inputs: []string{"q"}, Outputs: []string{"dq"}}, {Op: "matmul", Inputs: []string{"dq", "q"}, Outputs: []string{"out"}}}},
	} {
		k := Kernel{Outputs: []ValueBinding{{Name: "out"}}}
		for _, n := range tc.inputs {
			k.Inputs = append(k.Inputs, ValueBinding{Name: n})
		}
		k.Body = append(tc.ops, KernelOp{Kind: KernelOpReturn, Op: "return", Outputs: []string{"out"}})
		if got := k.FusedKernelPattern(); got != tc.pattern {
			t.Errorf("%s: got %q", tc.pattern, got)
		}
	}
	k := Kernel{Inputs: []ValueBinding{{Name: "a"}, {Name: "b"}}, Outputs: []ValueBinding{{Name: "out"}}, Body: []KernelOp{{Op: "binary_add", Inputs: []string{"a", "b"}, Outputs: []string{"sum"}}, {Op: "rmsnorm", Inputs: []string{"missing"}, Outputs: []string{"out"}}, {Kind: KernelOpReturn, Op: "return", Outputs: []string{"out"}}}}
	if got := k.FusedKernelPattern(); got != "" {
		t.Fatalf("invalid chain accepted: %q", got)
	}
}
