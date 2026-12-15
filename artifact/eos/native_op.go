package eos

// DirectKernelOp returns the opcode of k's sole computation when k is a
// single-op kernel whose operands are its inputs, in order, and whose
// return statement returns the computation's output. It returns "" for
// any other kernel.
func (k Kernel) DirectKernelOp() string {
	if len(k.Body) != 2 || len(k.Outputs) != 1 || k.Outputs[0].Name == "" {
		return ""
	}

	computation := k.Body[0]
	ret := k.Body[1]

	switch computation.Kind {
	case KernelOpPointwise, KernelOpReduce, KernelOpBuiltin:
	default:
		return ""
	}
	if ret.Op != "return" || ret.Kind != KernelOpReturn {
		return ""
	}

	var arity int
	switch computation.Op {
	case "normalize", "rmsnorm", "layernorm", "softmax", "rope", "gelu", "dequant":
		arity = 1
	case "binary_add", "binary_sub", "binary_mul", "binary_div", "dot", "cosine", "l2_distance":
		arity = 2
	default:
		return ""
	}

	if len(k.Inputs) != arity || len(computation.Inputs) != arity {
		return ""
	}
	if arity == 2 && k.Inputs[0].Name == k.Inputs[1].Name {
		return ""
	}
	for i, input := range k.Inputs {
		if input.Name == "" || computation.Inputs[i] != input.Name {
			return ""
		}
	}

	if len(computation.Outputs) != 1 || computation.Outputs[0] == "" {
		return ""
	}
	// The returned identifier is the computation's output. It need not
	// match the public output name in k.Outputs.
	if len(ret.Inputs) != 0 || len(ret.Outputs) != 1 || ret.Outputs[0] != computation.Outputs[0] {
		return ""
	}

	return computation.Op
}
