package eosruntime

import (
	"math"
	"math/rand"
	"runtime"
	"sync"
)

func initDFlashBaseKernel(kernelSize, hidden int, bidirectional bool) []float32 {
	if kernelSize <= 0 || hidden <= 0 {
		return nil
	}
	center := kernelSize - 1
	if bidirectional {
		center = kernelSize / 2
	}
	out := make([]float32, 2*kernelSize*hidden)
	for side := 0; side < 2; side++ {
		off := (side*kernelSize + center) * hidden
		for d := 0; d < hidden; d++ {
			out[off+d] = 1.0
		}
	}
	return out
}

func initDFlashTapFusionTensors(hidden, numTaps int, rng *rand.Rand) (fcWeight, fcBias, normWeight, normBias, gate []float32) {
	inDim := numTaps * hidden
	fcWeight = make([]float32, hidden*inDim)
	if inDim > 0 {
		scale := float32(math.Sqrt(1.0 / float64(inDim)))
		for i := range fcWeight {
			if rng != nil {
				fcWeight[i] = (rng.Float32()*2 - 1) * scale
			} else {
				fcWeight[i] = scale * float32(math.Sin(float64(i*17+3)))
			}
		}
	}
	fcBias = make([]float32, hidden)
	normWeight = make([]float32, hidden)
	for i := range normWeight {
		normWeight[i] = 1.0
	}
	normBias = make([]float32, hidden)
	gate = make([]float32, hidden)
	return fcWeight, fcBias, normWeight, normBias, gate
}

// dflashConvForwardSide applies one side (0=input, 1=output) of the grouped
// dynamic token-mixing convolution, respecting attention masks and boundaries.
func dflashConvForwardSide(
	src, rawDelta []float32,
	mask []int32,
	batch, tokens, hidden, kernelSize, groupSize int,
	bidirectional bool,
	baseKernel []float32,
	side int,
) []float32 {
	numGroups := hidden / groupSize
	deltaStride := 2 * kernelSize * numGroups
	out := make([]float32, batch*tokens*hidden)
	center := kernelSize - 1
	if bidirectional {
		center = kernelSize / 2
	}
	hasMask := len(mask) == batch*tokens
	processBatchRange := func(startB, endB int) {
		acc := make([]float64, hidden)
		for b := startB; b < endB; b++ {
			maskOff := b * tokens
			for t := 0; t < tokens; t++ {
				if hasMask && mask[maskOff+t] == 0 {
					continue
				}
				for d := 0; d < hidden; d++ {
					acc[d] = 0
				}
				row := maskOff + t
				deltaRow := rawDelta[row*deltaStride : (row+1)*deltaStride]
				for k := 0; k < kernelSize; k++ {
					srcT := t + (k - center)
					if srcT < 0 || srcT >= tokens || (hasMask && mask[maskOff+srcT] == 0) {
						continue
					}
					srcVec := src[(maskOff+srcT)*hidden : (maskOff+srcT+1)*hidden]
					bkVec := baseKernel[(side*kernelSize+k)*hidden : (side*kernelSize+k+1)*hidden]
					deltaG := deltaRow[(side*kernelSize+k)*numGroups : (side*kernelSize+k+1)*numGroups]
					for g := 0; g < numGroups; g++ {
						dg := float64(deltaG[g])
						dStart := g * groupSize
						dEnd := dStart + groupSize
						for d := dStart; d < dEnd; d++ {
							acc[d] += (float64(bkVec[d]) + dg) * float64(srcVec[d])
						}
					}
				}
				dst := out[row*hidden : row*hidden+hidden]
				for d := 0; d < hidden; d++ {
					dst[d] = float32(acc[d])
				}
			}
		}
	}
	workers := runtime.GOMAXPROCS(0)
	if workers > batch {
		workers = batch
	}
	if workers <= 1 {
		processBatchRange(0, batch)
	} else {
		var wg sync.WaitGroup
		wg.Add(workers)
		for w := 0; w < workers; w++ {
			s := w * batch / workers
			e := (w + 1) * batch / workers
			go func(startB, endB int) {
				defer wg.Done()
				processBatchRange(startB, endB)
			}(s, e)
		}
		wg.Wait()
	}
	return out
}

// dflashConvBackwardSide computes gradSrc for side 0 or 1 and accumulates into
// gradBaseKernel ([2, K, H]) and gradRawDelta ([B*T, 2*K*(H/G)]).
func dflashConvBackwardSide(
	gradOut, src, rawDelta []float32,
	mask []int32,
	batch, tokens, hidden, kernelSize, groupSize int,
	bidirectional bool,
	baseKernel []float32,
	side int,
	gradBaseKernel, gradRawDelta []float32,
) []float32 {
	numGroups := hidden / groupSize
	deltaStride := 2 * kernelSize * numGroups
	gradSrc := make([]float32, batch*tokens*hidden)
	center := kernelSize - 1
	if bidirectional {
		center = kernelSize / 2
	}
	hasMask := len(mask) == batch*tokens
	processBatchRange := func(startB, endB int, localGB []float32) {
		for b := startB; b < endB; b++ {
			maskOff := b * tokens
			for t := 0; t < tokens; t++ {
				if hasMask && mask[maskOff+t] == 0 {
					continue
				}
				row := maskOff + t
				gOutRow := gradOut[row*hidden : row*hidden+hidden]
				deltaRow := rawDelta[row*deltaStride : (row+1)*deltaStride]
				gDeltaRow := gradRawDelta[row*deltaStride : (row+1)*deltaStride]
				for k := 0; k < kernelSize; k++ {
					srcT := t + (k - center)
					if srcT < 0 || srcT >= tokens || (hasMask && mask[maskOff+srcT] == 0) {
						continue
					}
					srcIdx := maskOff + srcT
					srcVec := src[srcIdx*hidden : srcIdx*hidden+hidden]
					gSrcVec := gradSrc[srcIdx*hidden : srcIdx*hidden+hidden]
					bkVec := baseKernel[(side*kernelSize+k)*hidden : (side*kernelSize+k+1)*hidden]
					gBkVec := localGB[(side*kernelSize+k)*hidden : (side*kernelSize+k+1)*hidden]
					deltaG := deltaRow[(side*kernelSize+k)*numGroups : (side*kernelSize+k+1)*numGroups]
					gDeltaG := gDeltaRow[(side*kernelSize+k)*numGroups : (side*kernelSize+k+1)*numGroups]
					for g := 0; g < numGroups; g++ {
						dg := float64(deltaG[g])
						var dgAcc float64
						dStart := g * groupSize
						dEnd := dStart + groupSize
						for d := dStart; d < dEnd; d++ {
							goVal := float64(gOutRow[d])
							svVal := float64(srcVec[d])
							wVal := float64(bkVec[d]) + dg
							gSrcVec[d] += float32(goVal * wVal)
							gBkVec[d] += float32(goVal * svVal)
							dgAcc += goVal * svVal
						}
						gDeltaG[g] += float32(dgAcc)
					}
				}
			}
		}
	}
	workers := runtime.GOMAXPROCS(0)
	if workers > batch {
		workers = batch
	}
	if workers <= 1 {
		processBatchRange(0, batch, gradBaseKernel)
	} else {
		locals := make([][]float32, workers)
		var wg sync.WaitGroup
		wg.Add(workers)
		for w := 0; w < workers; w++ {
			locals[w] = make([]float32, len(gradBaseKernel))
			s := w * batch / workers
			e := (w + 1) * batch / workers
			go func(idx, startB, endB int) {
				defer wg.Done()
				processBatchRange(startB, endB, locals[idx])
			}(w, s, e)
		}
		wg.Wait()
		for w := 0; w < workers; w++ {
			for i, v := range locals[w] {
				gradBaseKernel[i] += v
			}
		}
	}
	return gradSrc
}

type dflashTapFusionCache struct {
	concat   []float32
	xHat     []float32
	normed   []float32
	invStd   []float64
	tanhGate []float64
	numTaps  int
	eps      float64
}

// dflashTapFusionForward computes finalHidden + tanh(gate) * LayerNorm(FC(concat(tapped))).
// fcWeight uses [hidden, numTaps*hidden] row-major HF layout.
func dflashTapFusionForward(
	finalHidden []float32,
	tapped [][]float32,
	rows, hidden int,
	fcWeight, fcBias, normWeight, normBias, gate []float32,
	eps float64,
) ([]float32, dflashTapFusionCache) {
	numTaps := len(tapped)
	inDim := numTaps * hidden
	concat := make([]float32, rows*inDim)
	for r := 0; r < rows; r++ {
		dst := concat[r*inDim : (r+1)*inDim]
		srcOff := r * hidden
		for m, tap := range tapped {
			copy(dst[m*hidden:(m+1)*hidden], tap[srcOff:srcOff+hidden])
		}
	}
	proj := make([]float32, rows*hidden)
	for r := 0; r < rows; r++ {
		x := concat[r*inDim : (r+1)*inDim]
		y := proj[r*hidden : (r+1)*hidden]
		for d := 0; d < hidden; d++ {
			w := fcWeight[d*inDim : (d+1)*inDim]
			sum := float64(fcBias[d])
			for j := 0; j < inDim; j++ {
				sum += float64(x[j]) * float64(w[j])
			}
			y[d] = float32(sum)
		}
	}

	xHat := make([]float32, rows*hidden)
	normed := make([]float32, rows*hidden)
	invStd := make([]float64, rows)
	for r := 0; r < rows; r++ {
		base := r * hidden
		var mean float64
		for d := 0; d < hidden; d++ {
			mean += float64(proj[base+d])
		}
		mean /= float64(hidden)
		var variance float64
		for d := 0; d < hidden; d++ {
			diff := float64(proj[base+d]) - mean
			variance += diff * diff
		}
		variance /= float64(hidden)
		is := 1.0 / math.Sqrt(variance+eps)
		invStd[r] = is
		for d := 0; d < hidden; d++ {
			xh := (float64(proj[base+d]) - mean) * is
			xHat[base+d] = float32(xh)
			normed[base+d] = float32(xh*float64(normWeight[d]) + float64(normBias[d]))
		}
	}

	tanhGate := make([]float64, hidden)
	for d := 0; d < hidden; d++ {
		tanhGate[d] = math.Tanh(float64(gate[d]))
	}

	out := make([]float32, rows*hidden)
	for r := 0; r < rows; r++ {
		base := r * hidden
		for d := 0; d < hidden; d++ {
			out[base+d] = float32(float64(finalHidden[base+d]) + tanhGate[d]*float64(normed[base+d]))
		}
	}
	return out, dflashTapFusionCache{
		concat:   concat,
		xHat:     xHat,
		normed:   normed,
		invStd:   invStd,
		tanhGate: tanhGate,
		numTaps:  numTaps,
		eps:      eps,
	}
}

func dflashTapFusionBackward(
	gradOut []float32,
	cache dflashTapFusionCache,
	rows, hidden int,
	fcWeight, normWeight []float32,
	gradFCWeight, gradFCBias, gradNormWeight, gradNormBias, gradGate []float32,
) ([]float32, [][]float32) {
	gradFinal := make([]float32, rows*hidden)
	copy(gradFinal, gradOut)

	inDim := cache.numTaps * hidden
	gradNormed := make([]float32, rows*hidden)
	for r := 0; r < rows; r++ {
		base := r * hidden
		for d := 0; d < hidden; d++ {
			goVal := float64(gradOut[base+d])
			tg := cache.tanhGate[d]
			gradNormed[base+d] = float32(goVal * tg)
			gradGate[d] += float32(goVal * float64(cache.normed[base+d]) * (1.0 - tg*tg))
		}
	}

	gradProj := make([]float32, rows*hidden)
	dxHat := make([]float64, hidden)
	for r := 0; r < rows; r++ {
		base := r * hidden
		var meanDX, meanDXX float64
		for d := 0; d < hidden; d++ {
			gn := float64(gradNormed[base+d])
			xh := float64(cache.xHat[base+d])
			gradNormWeight[d] += float32(gn * xh)
			gradNormBias[d] += float32(gn)
			dx := gn * float64(normWeight[d])
			dxHat[d] = dx
			meanDX += dx
			meanDXX += dx * xh
		}
		meanDX /= float64(hidden)
		meanDXX /= float64(hidden)
		is := cache.invStd[r]
		for d := 0; d < hidden; d++ {
			xh := float64(cache.xHat[base+d])
			gradProj[base+d] = float32(is * (dxHat[d] - meanDX - xh*meanDXX))
		}
	}

	gradConcat := make([]float32, rows*inDim)
	for r := 0; r < rows; r++ {
		x := cache.concat[r*inDim : (r+1)*inDim]
		gx := gradConcat[r*inDim : (r+1)*inDim]
		gp := gradProj[r*hidden : (r+1)*hidden]
		for d := 0; d < hidden; d++ {
			gpVal := float64(gp[d])
			gradFCBias[d] += float32(gpVal)
			w := fcWeight[d*inDim : (d+1)*inDim]
			gw := gradFCWeight[d*inDim : (d+1)*inDim]
			for j := 0; j < inDim; j++ {
				gw[j] += float32(gpVal * float64(x[j]))
				gx[j] += float32(gpVal * float64(w[j]))
			}
		}
	}

	gradTaps := make([][]float32, cache.numTaps)
	for m := 0; m < cache.numTaps; m++ {
		gradTaps[m] = make([]float32, rows*hidden)
	}
	for r := 0; r < rows; r++ {
		src := gradConcat[r*inDim : (r+1)*inDim]
		dstOff := r * hidden
		for m := 0; m < cache.numTaps; m++ {
			copy(gradTaps[m][dstOff:dstOff+hidden], src[m*hidden:(m+1)*hidden])
		}
	}
	return gradFinal, gradTaps
}
