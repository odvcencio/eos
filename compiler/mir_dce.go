package compiler

import "m31labs.dev/eos/ir/mir"

// eliminateDeadMIROps removes pure operations whose results are never consumed
// within a standalone operation sequence whose final op outputs act as roots.
func eliminateDeadMIROps(ops []mir.Op) []mir.Op {
	if len(ops) == 0 {
		return nil
	}
	return eliminateDeadMIROpsWithRoots(ops, ops[len(ops)-1].Outputs)
}

// eliminateDeadMIROpsWithRoots removes pure operations whose outputs do not reach
// any root value, side-effecting op, or unknown op kind.
func eliminateDeadMIROpsWithRoots(ops []mir.Op, roots []string) []mir.Op {
	if len(ops) == 0 {
		return nil
	}
	live := make(map[string]bool, len(roots))
	for _, root := range roots {
		if root != "" {
			live[root] = true
		}
	}
	keep := make([]bool, len(ops))
	for i := len(ops) - 1; i >= 0; i-- {
		op := ops[i]
		needed := len(op.Outputs) == 0
		for _, output := range op.Outputs {
			if live[output] {
				needed = true
				break
			}
		}
		if !isPureMIROp(op.Kind) || needed {
			keep[i] = true
			for _, output := range op.Outputs {
				delete(live, output)
			}
			for _, input := range op.Inputs {
				if input != "" {
					live[input] = true
				}
			}
		}
	}
	out := make([]mir.Op, 0, len(ops))
	for i, op := range ops {
		if keep[i] {
			out = append(out, op)
		}
	}
	return out
}

func isPureMIROp(kind mir.OpKind) bool {
	switch kind {
	case mir.OpGather, mir.OpDequant, mir.OpMatMul, mir.OpTopK, mir.OpPointwise,
		mir.OpReduce, mir.OpSoftmax, mir.OpRoPE, mir.OpScore, mir.OpKernel,
		mir.OpConv2D, mir.OpConv2DTrans, mir.OpGDN, mir.OpIGDN,
		mir.OpTurboQEncode, mir.OpTurboQDecode, mir.OpSparseAttention,
		mir.OpTurboSparseAttention, mir.OpCrossEntropy, mir.OpMSELoss, mir.OpMSSSIMLoss:
		return true
	default:
		return false
	}
}
