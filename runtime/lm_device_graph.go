package eosruntime

import (
	"fmt"
	"math"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
)

// lmMatrix stores a row-major activation or parameter and its accumulated adjoint.
type lmMatrix struct {
	rows, cols int
	x, grad    []float32
}

func lmZeros(rows, cols int) *lmMatrix {
	return &lmMatrix{rows, cols, make([]float32, rows*cols), make([]float32, rows*cols)}
}

type lmTape struct {
	device   backend.MatMulAccelerator
	backward []func()
	training bool
	bindings map[*lmMatrix]string
	err      error
}

func (t *lmTape) record(f func()) {
	if t.training {
		t.backward = append(t.backward, f)
	}
}

func (t *lmTape) product(a, b []float32, ar, ac, br, bc int, ta, tb bool) []float32 {
	rows, cols := ar, bc
	if ta {
		rows = ac
	}
	if tb {
		cols = br
	}
	if t.err != nil {
		return nil
	}
	inputs := []*backend.Tensor{{Shape: []int{ar, ac}, DType: "f32", F32: a}, {Shape: []int{br, bc}, DType: "f32", F32: b}}
	out, err := t.device.RunMatMulWithTranspose(inputs, eosartifact.ValueType{Tensor: &eosartifact.TensorType{DType: "f32"}}, ta, tb)
	if err != nil {
		t.err = err
		return nil
	}
	if len(out.Outputs) != 1 || out.Outputs[0] == nil || len(out.Outputs[0].F32) != rows*cols {
		t.err = fmt.Errorf("training matmul returned an invalid %dx%d output", rows, cols)
		return nil
	}
	return out.Outputs[0].F32
}

func lmAccumulate(dst, src []float32) {
	for i, v := range src {
		dst[i] += v
	}
}

// linear computes X Wᵀ. Both input and weight gradients use the selected device.
func (t *lmTape) linear(x, w *lmMatrix) *lmMatrix {
	y := lmZeros(x.rows, w.rows)
	if t.err != nil {
		return y
	}
	name, found := t.bindings[w]
	if !found {
		name = fmt.Sprintf("lm-weight-%d", len(t.bindings))
		t.err = t.device.BindMatrix(name, &backend.Tensor{Shape: []int{w.rows, w.cols}, DType: "f32", F32: w.x})
		if t.err != nil {
			return y
		}
		t.bindings[w] = name
	}
	bound := func(lhs []float32, rows, cols, outCols int, transpose bool) []float32 {
		if t.err != nil {
			return nil
		}
		res, err := t.device.RunMatMulWithBoundRight(
			&backend.Tensor{Shape: []int{rows, cols}, DType: "f32", F32: lhs}, name,
			eosartifact.ValueType{Tensor: &eosartifact.TensorType{DType: "f32"}}, false, transpose)
		if err != nil {
			t.err = err
			return nil
		}
		if len(res.Outputs) != 1 || res.Outputs[0] == nil || len(res.Outputs[0].F32) != rows*outCols {
			t.err = fmt.Errorf("training matmul returned an invalid %dx%d output", rows, outCols)
			return nil
		}
		return res.Outputs[0].F32
	}
	copy(y.x, bound(x.x, x.rows, x.cols, w.rows, true))
	t.record(func() {
		lmAccumulate(x.grad, bound(y.grad, y.rows, y.cols, w.cols, false))
		lmAccumulate(w.grad, t.product(y.grad, x.x, y.rows, y.cols, x.rows, x.cols, true, false))
	})
	return y
}

func (t *lmTape) add(a, b *lmMatrix) *lmMatrix {
	y := lmZeros(a.rows, a.cols)
	for i := range y.x {
		y.x[i] = a.x[i] + b.x[i]
	}
	t.record(func() { lmAccumulate(a.grad, y.grad); lmAccumulate(b.grad, y.grad) })
	return y
}

func (t *lmTape) norm(x, w *lmMatrix, eps float32) *lmMatrix {
	y := lmZeros(x.rows, x.cols)
	inv := make([]float32, x.rows)
	for r := range x.rows {
		off := r * x.cols
		row := x.x[off : off+x.cols]
		inv[r] = float32(1 / math.Sqrt(float64(backend.DotF32(row, row)/float32(x.cols)+eps)))
		for j, v := range row {
			y.x[off+j] = v * inv[r] * w.x[j]
		}
	}
	t.record(func() {
		for r, s := range inv {
			off := r * x.cols
			var dot float32
			for j := range x.cols {
				i := off + j
				dot += y.grad[i] * w.x[j] * x.x[i]
			}
			correction := s * s * dot / float32(x.cols)
			for j := range x.cols {
				i := off + j
				x.grad[i] += s * (y.grad[i]*w.x[j] - x.x[i]*correction)
				w.grad[j] += y.grad[i] * x.x[i] * s
			}
		}
	})
	return y
}

func (t *lmTape) swiglu(x *lmMatrix) *lmMatrix {
	width := x.cols / 2
	y := lmZeros(x.rows, width)
	for r := range x.rows {
		for j := range width {
			i := r*x.cols + j
			gate := x.x[i]
			sig := float32(1 / (1 + math.Exp(-float64(gate))))
			y.x[r*width+j] = gate * sig * x.x[i+width]
		}
	}
	t.record(func() {
		for r := range x.rows {
			for j := range width {
				i := r*x.cols + j
				gate := x.x[i]
				sig := float32(1 / (1 + math.Exp(-float64(gate))))
				g := y.grad[r*width+j]
				x.grad[i] += g * x.x[i+width] * sig * (1 + gate*(1-sig))
				x.grad[i+width] += g * gate * sig
			}
		}
	})
	return y
}

func (t *lmTape) rotate(x *lmMatrix, head, seq int, base, scale float64) *lmMatrix {
	y := lmZeros(x.rows, x.cols)
	// RoPE is orthogonal, so its transpose applies the inverse rotation.
	apply := func(src, dst []float32, inverse bool) {
		for r := range x.rows {
			for j := range head / 2 {
				angle := float64(r%seq) / scale * math.Pow(base, -2*float64(j)/float64(head))
				if inverse {
					angle = -angle
				}
				sine, cosine := math.Sincos(angle)
				sn, cs := float32(sine), float32(cosine)
				for h := 0; h < x.cols; h += head {
					a := r*x.cols + h + j
					b := a + head/2
					dst[a] += cs*src[a] - sn*src[b]
					dst[b] += sn*src[a] + cs*src[b]
				}
			}
		}
	}
	apply(x.x, y.x, false)
	t.record(func() { apply(y.grad, x.grad, true) })
	return y
}

// attention shares K/V heads across their query groups and masks future tokens.
func (t *lmTape) attention(q, k, v *lmMatrix, seq, head int, docs []int32) *lmMatrix {
	y := lmZeros(q.rows, q.cols)
	group := q.cols / k.cols
	scale := float32(1 / math.Sqrt(float64(head)))
	for row := range q.rows {
		for h := range q.cols / head {
			start := row - row%seq
			qo := row*q.cols + h*head
			ko := (h / group) * head
			prob := make([]float32, row-start+1)
			peak := float32(math.Inf(-1))
			for j := range prob {
				ki := (start+j)*k.cols + ko
				p := scale * backend.DotF32(q.x[qo:qo+head], k.x[ki:ki+head])
				if len(docs) > 0 && docs[row] != docs[start+j] {
					p = float32(math.Inf(-1))
				}
				prob[j] = p
				peak = max(peak, p)
			}
			var sum float32
			for j, p := range prob {
				prob[j] = float32(math.Exp(float64(p - peak)))
				sum += prob[j]
			}
			for j := range prob {
				prob[j] /= sum
				vi := (start+j)*v.cols + ko
				for d := range head {
					y.x[qo+d] += prob[j] * v.x[vi+d]
				}
			}
			t.record(func() {
				dy := y.grad[qo : qo+head]
				center := backend.DotF32(dy, y.x[qo:qo+head])
				for j, p := range prob {
					i := (start+j)*v.cols + ko
					ds := p * scale * (backend.DotF32(dy, v.x[i:i+head]) - center)
					for d := range head {
						q.grad[qo+d] += ds * k.x[i+d]
						k.grad[i+d] += ds * q.x[qo+d]
						v.grad[i+d] += p * dy[d]
					}
				}
			})
		}
	}
	return y
}
