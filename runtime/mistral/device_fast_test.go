package mistral

import (
	"math"
	"testing"
)

type fastTestDevice struct {
	Device
	gateCalls, matCalls int
	gateOut, matOut []float32
}

func (d *fastTestDevice) GateUpSwiGLU(h1, h3 uint64, format, rows, cols int, m1, m3 float32, x []float32) ([]float32, error) {
	d.gateCalls++
	return d.gateOut, nil
}
func (d *fastTestDevice) MatMul(h uint64, format, rows, cols, batch int, multiplier float32, x []float32) ([]float32, error) {
	d.matCalls++
	return d.matOut, nil
}

type baseFastDevice struct{}
func (baseFastDevice) Upload([]byte) (uint64, error) { return 0, nil }
func (baseFastDevice) Replace(uint64, []byte) error { return nil }
func (baseFastDevice) Free(uint64) error { return nil }
func (baseFastDevice) MatVec(uint64, int, int, int, int, float32, []float32) ([]float32, error) { return nil, nil }
func (baseFastDevice) Attention(int, int, int, int, int, int, float32, []float32, []float32, []float32, []int) ([]float32, error) { return nil, nil }
func (baseFastDevice) Delta(int, int, int, int, int, int, []float32, []float32, []float32, []float32, []float32) ([]float32, error) { return nil, nil }
func (baseFastDevice) Close() error { return nil }

func TestFastAdapters(t *testing.T) {
	out := []float32{1, 2}
	d := &fastTestDevice{Device: baseFastDevice{}, gateOut: out, matOut: out}
	w1, w3 := &gpuWeight{id: 4, format: 3, gain: 2}, &gpuWeight{id: 5, format: 3, gain: 7}
	got, used, err := applyGateUpSwiGLU(d, w1, w3, 2, 4, []float32{1})
	if err != nil || !used || len(got) != 2 || d.gateCalls != 1 { t.Fatalf("gate fast path: %v %v %v", got, used, err) }
	w3.format = 4
	if got, used, err = applyGateUpSwiGLU(d, w1, w3, 2, 4, nil); err != nil || used || got != nil { t.Fatalf("format mismatch: %v %v %v", got, used, err) }
	if got, used, err = applyMatMul(d, w1, 2, 4, 1, nil); err != nil || used || got != nil { t.Fatalf("single batch: %v %v %v", got, used, err) }
	if got, used, err = applyMatMul(d, w1, 2, 4, 3, nil); err != nil || !used || len(got) != 2 || d.matCalls != 1 { t.Fatalf("matmul fast path: %v %v %v", got, used, err) }
	plain := Device(baseFastDevice{})
	if got, used, err = applyMatMul(plain, w1, 2, 4, 2, nil); err != nil || used || got != nil { t.Fatalf("absent interface: %v %v %v", got, used, err) }
}

func TestReferenceSwiGLUParity(t *testing.T) {
	gate := []float32{-2, 0, 1, 3}
	up := []float32{4, -1, 2, 0.5}
	want := make([]float32, len(gate))
	for i, g := range gate { want[i] = (g / (1 + float32(math.Exp(float64(-g))))) * up[i] }
	got := referenceSwiGLU(gate, up)
	for i := range want { if diff := got[i]-want[i]; diff > 1e-6 || diff < -1e-6 { t.Fatalf("output[%d]=%g want %g", i, got[i], want[i]) } }
}
