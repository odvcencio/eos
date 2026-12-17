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

// FusedKernelPattern identifies a validated multi-operation fusion chain.
func (k Kernel) FusedKernelPattern() string {
	if len(k.Outputs) != 1 || k.Outputs[0].Name == "" || len(k.Body) < 3 {
		return ""
	}
	ops := k.Body[:len(k.Body)-1]
	ret := k.Body[len(k.Body)-1]
	if ret.Kind != KernelOpReturn || ret.Op != "return" || len(ret.Inputs) != 0 || len(ret.Outputs) != 1 || ret.Outputs[0] != k.Outputs[0].Name {
		return ""
	}
	for _, pattern := range []struct {
		name    string
		ops     []string
		arities []int
	}{
		{"matmul_bias_act", []string{"matmul", "bias_add", "gelu"}, []int{2, 2, 1}},
		{"residual_rmsnorm", []string{"binary_add", "rmsnorm"}, []int{2, 1}},
		{"dequant_matmul", []string{"dequant", "matmul"}, []int{1, 2}},
	} {
		if len(ops) != len(pattern.ops) || len(k.Inputs) != pattern.arities[0] {
			continue
		}
		valid := true
		available := map[string]bool{}
		for _, in := range k.Inputs {
			if in.Name == "" || available[in.Name] {
				valid = false
			}
			available[in.Name] = true
		}
		for i, op := range ops {
			if op.Op != pattern.ops[i] || len(op.Inputs) != pattern.arities[i] || len(op.Outputs) != 1 || op.Outputs[0] == "" {
				valid = false
				break
			}
			for _, in := range op.Inputs {
				if !available[in] {
					valid = false
				}
			}
			if available[op.Outputs[0]] {
				valid = false
			}
			available[op.Outputs[0]] = true
		}
		if valid && ops[len(ops)-1].Outputs[0] == ret.Outputs[0] {
			return pattern.name
		}
	}
	return ""
}
