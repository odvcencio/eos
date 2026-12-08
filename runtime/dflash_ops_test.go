package eosruntime

import (
	"math"
	"math/rand"
	"testing"
)

func TestDFlashOpsConvGradCheck(t *testing.T) {
	rng := rand.New(rand.NewSource(101))
	const (
		batch      = 2
		tokens     = 5
		hidden     = 8
		kernelSize = 3
		groupSize  = 4
	)
	numGroups := hidden / groupSize
	mask := []int32{1, 1, 1, 0, 0, 1, 1, 1, 1, 1}

	for _, bidi := range []bool{true, false} {
		mode := "bidi"
		if !bidi {
			mode = "causal"
		}
		t.Run(mode, func(t *testing.T) {
			src := make([]float32, batch*tokens*hidden)
			rawDelta := make([]float32, batch*tokens*2*kernelSize*numGroups)
			baseKernel := make([]float32, 2*kernelSize*hidden)
			projW := make([]float32, len(src))
			for i := range src {
				src[i] = float32(rng.NormFloat64() * 0.5)
				projW[i] = float32(rng.NormFloat64() * 0.5)
			}
			for i := range rawDelta {
				rawDelta[i] = float32(rng.NormFloat64() * 0.25)
			}
			for i := range baseKernel {
				baseKernel[i] = float32(rng.NormFloat64() * 0.3)
			}

			lossFn := func(side int) float64 {
				out := dflashConvForwardSide(src, rawDelta, mask, batch, tokens, hidden, kernelSize, groupSize, bidi, baseKernel, side)
				var s float64
				for i := range out {
					s += float64(out[i]) * float64(projW[i])
				}
				return s
			}

			for side := 0; side < 2; side++ {
				gradOut := append([]float32(nil), projW...)
				gradBK := make([]float32, len(baseKernel))
				gradDelta := make([]float32, len(rawDelta))
				gradSrc := dflashConvBackwardSide(gradOut, src, rawDelta, mask, batch, tokens, hidden, kernelSize, groupSize, bidi, baseKernel, side, gradBK, gradDelta)

				const eps = 1e-3
				checkSlice := func(label string, arr []float32, grad []float32) {
					t.Helper()
					var maxErr float64
					for i := range arr {
						orig := arr[i]
						arr[i] = orig + eps
						lPos := lossFn(side)
						arr[i] = orig - eps
						lNeg := lossFn(side)
						arr[i] = orig
						num := (lPos - lNeg) / (2 * eps)
						err := math.Abs(num - float64(grad[i]))
						if err > maxErr {
							maxErr = err
						}
					}
					if maxErr > 1e-3 {
						t.Fatalf("%s side=%d max grad err = %g > 1e-3", label, side, maxErr)
					}
				}
				checkSlice("src", src, gradSrc)
				checkSlice("baseKernel", baseKernel, gradBK)
				checkSlice("rawDelta", rawDelta, gradDelta)
			}
		})
	}
}

func TestDFlashOpsTapFusionGradCheck(t *testing.T) {
	rng := rand.New(rand.NewSource(202))
	const (
		rows    = 4
		hidden  = 8
		numTaps = 3
		epsLN   = 1e-5
	)
	inDim := numTaps * hidden
	finalHidden := make([]float32, rows*hidden)
	taps := make([][]float32, numTaps)
	for m := 0; m < numTaps; m++ {
		taps[m] = make([]float32, rows*hidden)
		for i := range taps[m] {
			taps[m][i] = float32(rng.NormFloat64() * 0.4)
		}
	}
	fcW := make([]float32, hidden*inDim)
	fcB := make([]float32, hidden)
	normW := make([]float32, hidden)
	normB := make([]float32, hidden)
	gate := make([]float32, hidden)
	projW := make([]float32, rows*hidden)
	for i := range finalHidden {
		finalHidden[i] = float32(rng.NormFloat64() * 0.5)
		projW[i] = float32(rng.NormFloat64() * 0.5)
	}
	for i := range fcW {
		fcW[i] = float32(rng.NormFloat64() * 0.3)
	}
	for i := 0; i < hidden; i++ {
		fcB[i] = float32(rng.NormFloat64() * 0.1)
		normW[i] = 1.0 + float32(rng.NormFloat64()*0.1)
		normB[i] = float32(rng.NormFloat64() * 0.1)
		gate[i] = float32(rng.NormFloat64() * 0.4)
	}

	lossFn := func() float64 {
		out, _ := dflashTapFusionForward(finalHidden, taps, rows, hidden, fcW, fcB, normW, normB, gate, epsLN)
		var s float64
		for i := range out {
			s += float64(out[i]) * float64(projW[i])
		}
		return s
	}

	_, cache := dflashTapFusionForward(finalHidden, taps, rows, hidden, fcW, fcB, normW, normB, gate, epsLN)
	gFCW := make([]float32, len(fcW))
	gFCB := make([]float32, len(fcB))
	gNormW := make([]float32, len(normW))
	gNormB := make([]float32, len(normB))
	gGate := make([]float32, len(gate))
	gFinal, gTaps := dflashTapFusionBackward(projW, cache, rows, hidden, fcW, normW, gFCW, gFCB, gNormW, gNormB, gGate)

	const eps = 1e-3
	check := func(label string, arr []float32, grad []float32) {
		t.Helper()
		var maxErr float64
		for i := range arr {
			orig := arr[i]
			arr[i] = orig + eps
			lPos := lossFn()
			arr[i] = orig - eps
			lNeg := lossFn()
			arr[i] = orig
			num := (lPos - lNeg) / (2 * eps)
			err := math.Abs(num - float64(grad[i]))
			if err > maxErr {
				maxErr = err
			}
		}
		if maxErr > 1e-3 {
			t.Fatalf("%s max grad err = %g > 1e-3", label, maxErr)
		}
	}
	check("finalHidden", finalHidden, gFinal)
	for m := 0; m < numTaps; m++ {
		check("tap", taps[m], gTaps[m])
	}
	check("fcW", fcW, gFCW)
	check("fcB", fcB, gFCB)
	check("normW", normW, gNormW)
	check("normB", normB, gNormB)
	check("gate", gate, gGate)
}
