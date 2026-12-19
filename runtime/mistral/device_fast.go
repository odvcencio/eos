package mistral

import "math"

type gateUpSwiGLUDevice interface {
	GateUpSwiGLU(h1, h3 uint64, format, rows, cols int, m1, m3 float32, x []float32) ([]float32, error)
}

type matMulDevice interface {
	MatMul(h uint64, format, rows, cols, batch int, multiplier float32, x []float32) ([]float32, error)
}

func applyGateUpSwiGLU(dev Device, w1, w3 *gpuWeight, rows, cols int, x []float32) (out []float32, usedFast bool, err error) {
	fast, ok := dev.(gateUpSwiGLUDevice)
	if !ok || w1 == nil || w3 == nil || w1.format != w3.format {
		return nil, false, nil
	}
	out, err = fast.GateUpSwiGLU(w1.id, w3.id, w1.format, rows, cols, w1.gain, w3.gain, x)
	return out, true, err
}

func applyMatMul(dev Device, w *gpuWeight, rows, cols, batch int, x []float32) (out []float32, usedFast bool, err error) {
	fast, ok := dev.(matMulDevice)
	if !ok || w == nil || batch <= 1 {
		return nil, false, nil
	}
	out, err = fast.MatMul(w.id, w.format, rows, cols, batch, w.gain, x)
	return out, true, err
}

// referenceSwiGLU is the scalar reference used to compare accelerator fused
// gate/up implementations against separate projections.
func referenceSwiGLU(gate, up []float32) []float32 {
	if len(gate) != len(up) {
		return nil
	}
	out := make([]float32, len(gate))
	for i, g := range gate {
		out[i] = (g / (1 + float32(math.Exp(float64(-g))))) * up[i]
	}
	return out
}

// siluSwiGLU is an alias kept explicit for parity tests.
func siluSwiGLU(gate, up []float32) []float32 { return referenceSwiGLU(gate, up) }