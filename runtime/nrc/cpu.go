package nrc

import (
	"math"
	"sync"

	"m31labs.dev/eos/internal/affine8"
)

// EncodeInput maps a 3D surface hit (position, outgoing/view direction, surface
// normal, roughness, diffuse albedo) into the canonical 48-element NRC feature
// vector matching the WebGPU `nrc_query_radiance` encoding:
//   - [0..35]:  6-band sinusoidal frequency encoding of pos (sin/cos per axis, freq = pi * 2^b)
//   - [36..38]: normalized viewDir (x, y, z)
//   - [39..41]: normalized surface normal (x, y, z)
//   - [42]:     clamped roughness r in [0, 1]
//   - [43]:     GGX alpha r*r
//   - [44]:     grazing cosine dot(n, v) in [-1, 1]
//   - [45..47]: diffuse albedo (r, g, b)
func EncodeInput(pos, viewDir, normal [3]float32, roughness float32, albedo [3]float32) [48]float32 {
	var out [48]float32
	idx := 0
	freq := float64(math.Pi)
	for b := 0; b < DefaultFreqBands; b++ {
		for a := 0; a < 3; a++ {
			angle := freq * float64(pos[a])
			out[idx] = float32(math.Sin(angle))
			out[idx+1] = float32(math.Cos(angle))
			idx += 2
		}
		freq *= 2.0
	}

	v := normalize3(viewDir)
	n := normalize3(normal)
	r := clampF32(roughness, 0, 1)
	ndotv := clampF32(n[0]*v[0]+n[1]*v[1]+n[2]*v[2], -1, 1)

	out[36] = v[0]
	out[37] = v[1]
	out[38] = v[2]
	out[39] = n[0]
	out[40] = n[1]
	out[41] = n[2]
	out[42] = r
	out[43] = r * r
	out[44] = ndotv
	out[45] = maxF32(albedo[0], 0)
	out[46] = maxF32(albedo[1], 0)
	out[47] = maxF32(albedo[2], 0)
	return out
}

var queryScratchPool = sync.Pool{New: func() any { return new([2][]float32) }}

// exact FP32, returning non-negative linear HDR indirect RGB radiance.
func QueryCPU(w *Weights, inputs [][48]float32) [][3]float32 {
	if w == nil || len(inputs) == 0 {
		return nil
	}
	h := w.Config.HiddenDim
	numLayers := w.Config.NumLayers
	useGELU := w.Config.Activation == ActivationGELU
	useSoftplus := w.Config.OutputAct != OutputActReLU

	out := make([][3]float32, len(inputs))
	first := 0
	if affine8.Available() && len(inputs) >= 8 {
		first = len(inputs) &^ 7
		queryBatches(w, inputs[:first], out[:first], useGELU, useSoftplus)
		if first == len(inputs) {
			return out
		}
	}
	scratch := queryScratchPool.Get().(*[2][]float32)
	bufA, bufB := scratch[0], scratch[1]
	if cap(bufA) < h {
		bufA = make([]float32, h)
	} else {
		bufA = bufA[:h]
	}
	if cap(bufB) < h {
		bufB = make([]float32, h)
	} else {
		bufB = bufB[:h]
	}
	scratch[0], scratch[1] = bufA, bufB
	defer queryScratchPool.Put(scratch)

	for offset, in := range inputs[first:] {
		s := first + offset
		// Hidden layer 0: InputDim -> H
		l0 := w.Hidden[0]
		inDim := w.Config.InputDim
		for o := 0; o < h; o++ {
			acc := l0.B[o]
			row := l0.W[o*inDim : (o+1)*inDim]
			for k := 0; k < inDim; k++ {
				acc += row[k] * in[k]
			}
			bufA[o] = hiddenAct(acc, useGELU)
		}

		// Hidden layers 1..numLayers-1: H -> H
		src, dst := bufA, bufB
		for l := 1; l < numLayers; l++ {
			layer := w.Hidden[l]
			for o := 0; o < h; o++ {
				acc := layer.B[o]
				row := layer.W[o*h : (o+1)*h]
				for k := 0; k < h; k++ {
					acc += row[k] * src[k]
				}
				dst[o] = hiddenAct(acc, useGELU)
			}
			src, dst = dst, src
		}

		// Output projection: H -> 3 + non-negative HDR activation
		for c := 0; c < DefaultOutputDim; c++ {
			acc := w.Out.B[c]
			row := w.Out.W[c*h : (c+1)*h]
			for k := 0; k < h; k++ {
				acc += row[k] * src[k]
			}
			if useSoftplus {
				out[s][c] = softplusF32(acc)
			} else {
				out[s][c] = maxF32(acc, 0)
			}
		}
	}
	return out
}

func queryBatches(w *Weights, inputs [][48]float32, out [][3]float32, gelu, softplus bool) {
	h, dim := w.Config.HiddenDim, w.Config.InputDim
	// The two feature buffers alternate between layers and batches.
	var a, b [8 * MaxHiddenDim]float32
	for i := 0; i < len(inputs); i += 8 {
		src, dst := a[:8*dim], b[:8*h]
		for lane := range 8 {
			for j, v := range inputs[i+lane][:dim] {
				src[8*j+lane] = v
			}
		}
		for l := range w.Config.NumLayers {
			layer := w.Hidden[l]
			if gelu {
				affine8.Apply(dst, layer.W, layer.B, src)
				for j, x := range dst {
					dst[j] = geluTanhF32(x)
				}
			} else {
				affine8.ApplyReLU(dst, layer.W, layer.B, src)
			}
			src, dst = dst, src[:8*h]
		}
		var rgb [8 * DefaultOutputDim]float32
		affine8.Apply(rgb[:], w.Out.W, w.Out.B, src)
		for c := range DefaultOutputDim {
			for lane := range 8 {
				x := rgb[8*c+lane]
				if softplus {
					out[i+lane][c] = softplusF32(x)
				} else {
					out[i+lane][c] = maxF32(x, 0)
				}
			}
		}
	}
}

// OnlineTrainStepCPU runs one exact online backpropagation + gradient-clipped
// Adam step (Müller et al. NRC) over a batch of encoded surface hits and their
// multi-bounce path-traced linear HDR target radiance, mutating w in place.
// Returns the pre-update batch MSE loss across all RGB channels.
func OnlineTrainStepCPU(w *Weights, inputs [][48]float32, targetRadiance [][3]float32, lr float32) float32 {
	n := len(inputs)
	if w == nil || n == 0 || len(targetRadiance) != n {
		return 0
	}
	if lr <= 0 {
		lr = w.Config.LearningRate
	}
	gradClip := w.Config.EffectiveGradClip()
	h := w.Config.HiddenDim
	inDim := w.Config.InputDim
	numLayers := w.Config.NumLayers
	useGELU := w.Config.Activation == ActivationGELU
	useSoftplus := w.Config.OutputAct != OutputActReLU

	totalParams := w.Config.ParamCount()
	if len(w.adamM) != totalParams || len(w.adamV) != totalParams {
		w.adamM = make([]float32, totalParams)
		w.adamV = make([]float32, totalParams)
		w.adamStep = 0
	}

	// Parameter gradient accumulators matching PackFlatWeights layout.
	gHiddenW := make([][]float32, numLayers)
	gHiddenB := make([][]float32, numLayers)
	for l := 0; l < numLayers; l++ {
		gHiddenW[l] = make([]float32, len(w.Hidden[l].W))
		gHiddenB[l] = make([]float32, len(w.Hidden[l].B))
	}
	gOutW := make([]float32, len(w.Out.W))
	gOutB := make([]float32, len(w.Out.B))

	// Per-sample scratch buffers for forward activations & backprop deltas.
	preActs := make([][]float32, numLayers)
	acts := make([][]float32, numLayers)
	for l := 0; l < numLayers; l++ {
		preActs[l] = make([]float32, h)
		acts[l] = make([]float32, h)
	}
	deltaCurr := make([]float32, h)
	deltaPrev := make([]float32, h)

	var totalLoss float64
	invScale := float32(2.0 / float64(n*DefaultOutputDim))

	for s := 0; s < n; s++ {
		in := inputs[s]
		tgt := targetRadiance[s]

		// Forward pass caching pre-activations and activations.
		for l := 0; l < numLayers; l++ {
			layer := w.Hidden[l]
			var prev []float32
			prevDim := h
			if l == 0 {
				prev = in[:inDim]
				prevDim = inDim
			} else {
				prev = acts[l-1]
			}
			for o := 0; o < h; o++ {
				acc := layer.B[o]
				row := layer.W[o*prevDim : (o+1)*prevDim]
				for k := 0; k < prevDim; k++ {
					acc += row[k] * prev[k]
				}
				preActs[l][o] = acc
				acts[l][o] = hiddenAct(acc, useGELU)
			}
		}

		// Output layer forward + loss + output gradient.
		lastAct := acts[numLayers-1]
		var dOut [DefaultOutputDim]float32
		for c := 0; c < DefaultOutputDim; c++ {
			acc := w.Out.B[c]
			row := w.Out.W[c*h : (c+1)*h]
			for k := 0; k < h; k++ {
				acc += row[k] * lastAct[k]
			}
			var pred, dAct float32
			if useSoftplus {
				pred = softplusF32(acc)
				dAct = sigmoidF32(acc)
			} else {
				pred = maxF32(acc, 0)
				if acc > 0 {
					dAct = 1
				}
			}
			tVal := maxF32(tgt[c], 0)
			diff := pred - tVal
			totalLoss += float64(diff * diff)
			dOut[c] = diff * invScale * dAct
		}

		// Accumulate output layer gradients and propagate to last hidden layer.
		for k := 0; k < h; k++ {
			deltaCurr[k] = 0
		}
		for c := 0; c < DefaultOutputDim; c++ {
			dc := dOut[c]
			gOutB[c] += dc
			gRow := gOutW[c*h : (c+1)*h]
			wRow := w.Out.W[c*h : (c+1)*h]
			for k := 0; k < h; k++ {
				gRow[k] += dc * lastAct[k]
				deltaCurr[k] += wRow[k] * dc
			}
		}

		// Backprop through hidden layers numLayers-1 .. 0.
		for l := numLayers - 1; l >= 0; l-- {
			layer := w.Hidden[l]
			var prev []float32
			prevDim := h
			if l == 0 {
				prev = in[:inDim]
				prevDim = inDim
			} else {
				prev = acts[l-1]
				for k := 0; k < h; k++ {
					deltaPrev[k] = 0
				}
			}
			for o := 0; o < h; o++ {
				dz := deltaCurr[o] * hiddenActDeriv(preActs[l][o], useGELU)
				gHiddenB[l][o] += dz
				gRow := gHiddenW[l][o*prevDim : (o+1)*prevDim]
				wRow := layer.W[o*prevDim : (o+1)*prevDim]
				if l > 0 {
					for k := 0; k < h; k++ {
						gRow[k] += dz * prev[k]
						deltaPrev[k] += wRow[k] * dz
					}
				} else {
					for k := 0; k < prevDim; k++ {
						gRow[k] += dz * prev[k]
					}
				}
			}
			if l > 0 {
				deltaCurr, deltaPrev = deltaPrev, deltaCurr
			}
		}
	}

	// Apply gradient-clipped Adam step across all parameters in flat order.
	w.adamStep++
	bc1 := float32(1.0 - math.Pow(float64(DefaultAdamBeta1), float64(w.adamStep)))
	bc2 := float32(1.0 - math.Pow(float64(DefaultAdamBeta2), float64(w.adamStep)))
	cursor := 0
	applyAdam := func(params, grads []float32) {
		for i, g := range grads {
			if g > gradClip {
				g = gradClip
			} else if g < -gradClip {
				g = -gradClip
			}
			idx := cursor + i
			m := DefaultAdamBeta1*w.adamM[idx] + (1.0-DefaultAdamBeta1)*g
			v := DefaultAdamBeta2*w.adamV[idx] + (1.0-DefaultAdamBeta2)*g*g
			w.adamM[idx] = m
			w.adamV[idx] = v
			mHat := m / bc1
			vHat := v / bc2
			params[i] -= lr * mHat / (float32(math.Sqrt(float64(vHat))) + DefaultAdamEps)
		}
		cursor += len(params)
	}

	for l := 0; l < numLayers; l++ {
		applyAdam(w.Hidden[l].W, gHiddenW[l])
		applyAdam(w.Hidden[l].B, gHiddenB[l])
	}
	applyAdam(w.Out.W, gOutW)
	applyAdam(w.Out.B, gOutB)

	return float32(totalLoss / float64(n*DefaultOutputDim))
}

func hiddenAct(x float32, useGELU bool) float32 {
	if !useGELU {
		if x > 0 {
			return x
		}
		return 0
	}
	return geluTanhF32(x)
}

func hiddenActDeriv(x float32, useGELU bool) float32 {
	if !useGELU {
		if x > 0 {
			return 1
		}
		return 0
	}
	// Exact derivative of tanh-approximated GELU.
	const c = 0.7978845608028654 // sqrt(2/pi)
	const k = 0.044715
	xf := float64(x)
	u := c * (xf + k*xf*xf*xf)
	if u > 15 {
		return 1
	}
	if u < -15 {
		return 0
	}
	th := math.Tanh(u)
	sech2 := 1.0 - th*th
	du := c * (1.0 + 3.0*k*xf*xf)
	return float32(0.5*(1.0+th) + 0.5*xf*sech2*du)
}

func geluTanhF32(x float32) float32 {
	const c = 0.7978845608028654
	xf := float64(x)
	u := c * (xf + 0.044715*xf*xf*xf)
	if u > 15 {
		u = 15
	} else if u < -15 {
		u = -15
	}
	return float32(0.5 * xf * (1.0 + math.Tanh(u)))
}

func softplusF32(x float32) float32 {
	if x > 20 {
		return x
	}
	if x < -20 {
		return float32(math.Exp(float64(x)))
	}
	return float32(math.Log1p(math.Exp(float64(x))))
}

func sigmoidF32(x float32) float32 {
	if x >= 0 {
		e := math.Exp(float64(-x))
		return float32(1.0 / (1.0 + e))
	}
	e := math.Exp(float64(x))
	return float32(e / (1.0 + e))
}

func normalize3(v [3]float32) [3]float32 {
	l2 := float64(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])
	if l2 < 1e-12 {
		return [3]float32{0, 0, 1}
	}
	inv := float32(1.0 / math.Sqrt(l2))
	return [3]float32{v[0] * inv, v[1] * inv, v[2] * inv}
}

func clampF32(v, lo, hi float32) float32 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func maxF32(a, b float32) float32 {
	if a > b {
		return a
	}
	return b
}
