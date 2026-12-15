package nedotrain

import (
	"fmt"
	"math"
	"strings"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/nedo"
)

const geluSqrt2OverPi = 0.7978845608028654

// clamp32 clamps NaN-safe.
func clamp32(v, lo, hi float32) float32 {
	if v != v {
		if lo <= 0 && hi >= 0 {
			return 0
		}
		return lo
	}
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// tensorRef names one of the 22 canonical NeDO tensors inside a nedo.Weights.
type tensorRef struct {
	Name       string
	Data       *[]float32
	Rows, Cols int // Cols is 0 for 1D tensors
}

// tensorRefs lists the canonical tensors of w in TensorSpecs order.
func tensorRefs(w *nedo.Weights) []tensorRef {
	h := w.Config.LatentDim
	f := w.Config.InputDim
	aggIn := w.Config.AggInputDim()
	dirOut := w.Config.DirOutDim()
	refs := []tensorRef{
		{"enc.w1", &w.EncW1, h, f}, {"enc.b1", &w.EncB1, h, 0},
		{"enc.w2", &w.EncW2, h, h}, {"enc.b2", &w.EncB2, h, 0},
	}
	for l := 0; l < w.Config.EffectiveAggLayers(); l++ {
		lnW, lnB, w1, b1, w2, b2 := w.AggLayerPtrs(l)
		prefix := "agg."
		if l > 0 {
			prefix = fmt.Sprintf("agg.%d.", l)
		}
		refs = append(refs,
			tensorRef{prefix + "ln.weight", lnW, aggIn, 0},
			tensorRef{prefix + "ln.bias", lnB, aggIn, 0},
			tensorRef{prefix + "w1", w1, 4 * h, aggIn},
			tensorRef{prefix + "b1", b1, 4 * h, 0},
			tensorRef{prefix + "w2", w2, h, 4 * h},
			tensorRef{prefix + "b2", b2, h, 0},
		)
	}
	refs = append(refs,
		tensorRef{"dir.ln.weight", &w.DirLNWeight, h, 0}, tensorRef{"dir.ln.bias", &w.DirLNBias, h, 0},
		tensorRef{"dir.w1", &w.DirW1, h, h}, tensorRef{"dir.b1", &w.DirB1, h, 0},
		tensorRef{"dir.w2", &w.DirW2, dirOut, h}, tensorRef{"dir.b2", &w.DirB2, dirOut, 0},
		tensorRef{"scale.ln.weight", &w.ScaleLNWeight, h, 0}, tensorRef{"scale.ln.bias", &w.ScaleLNBias, h, 0},
		tensorRef{"scale.w1", &w.ScaleW1, h, h}, tensorRef{"scale.b1", &w.ScaleB1, h, 0},
		tensorRef{"scale.w2", &w.ScaleW2, 1, h}, tensorRef{"scale.b2", &w.ScaleB2, 1, 0},
	)
	return refs
}

func (t tensorRef) elements() int {
	if t.Cols == 0 {
		return t.Rows
	}
	return t.Rows * t.Cols
}

// NewZeroWeights returns weights of the given config with every tensor zero.
// The trainer uses it as a gradient accumulator.
func NewZeroWeights(cfg nedo.Config) *nedo.Weights {
	w := &nedo.Weights{Config: cfg}
	for _, t := range tensorRefs(w) {
		*t.Data = make([]float32, t.elements())
	}
	return w
}

// NewInitWeights returns freshly initialized trainable weights: Xavier-uniform
// matrices (gain 1, except agg.w2 0.5, dir.w2 0.2, scale.w2 0.05; under
// ResidualSkip dir.w2 0.02, scale.w2 0.005), zero
// biases, unit LayerNorm weights. This is the init of the Python NeDOv1.
func NewInitWeights(cfg nedo.Config, rng *RNG) (*nedo.Weights, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	w := NewZeroWeights(cfg)
	gain := map[string]float64{"dir.w2": 0.2, "scale.w2": 0.05}
	if cfg.ResidualSkip {
		gain["dir.w2"] = 0.02
		gain["scale.w2"] = 0.005
	}
	aggGain := 0.5 / math.Sqrt(float64(cfg.EffectiveAggLayers()))
	for _, t := range tensorRefs(w) {
		switch {
		case t.Cols > 0:
			g := 1.0
			if t.Name == "agg.w2" || (strings.HasPrefix(t.Name, "agg.") && strings.HasSuffix(t.Name, ".w2")) {
				g = aggGain
			} else if v, ok := gain[t.Name]; ok {
				g = v
			}
			bound := g * math.Sqrt(6/float64(t.Rows+t.Cols))
			for i := range *t.Data {
				(*t.Data)[i] = float32(rng.Uniform(-bound, bound))
			}
			if cfg.LocalScale && t.Name == "dir.w2" {
				end := 4 * cfg.LatentDim
				if cfg.ResidualSkip {
					end = 5 * cfg.LatentDim
				}
				for i := 3 * cfg.LatentDim; i < end && i < len(*t.Data); i++ {
					(*t.Data)[i] = 0
				}
			}
		case strings.HasSuffix(t.Name, "ln.weight"):
			for i := range *t.Data {
				(*t.Data)[i] = 1
			}
		}
	}
	return w, w.Validate()
}

// Model wraps trainable weights with the transposed matrices the backward
// pass needs. Call Sync after the weights change. A Model is read-only during
// Forward and Backward, so goroutines can share it with one Workspace each.
type Model struct {
	W *nedo.Weights

	encW2T, dirW1T, dirW2T []float32 // [in x out]
	aggW1T, aggW2T         [][]float32 // per aggregation layer [in x out]
}

// NewModel wraps w and prepares it for training.
func NewModel(w *nedo.Weights) (*Model, error) {
	if err := w.Validate(); err != nil {
		return nil, err
	}
	m := &Model{W: w}
	m.Sync()
	return m, nil
}

// Sync recomputes the transposed weight copies from the current weights.
func (m *Model) Sync() {
	h := m.W.Config.LatentDim
	aggIn := m.W.Config.AggInputDim()
	m.encW2T = transposeInto(m.encW2T, m.W.EncW2, h, h)
	layers := m.W.Config.EffectiveAggLayers()
	if len(m.aggW1T) != layers {
		m.aggW1T = make([][]float32, layers)
		m.aggW2T = make([][]float32, layers)
	}
	for l := 0; l < layers; l++ {
		_, _, w1, _, w2, _ := m.W.AggLayerPtrs(l)
		m.aggW1T[l] = transposeInto(m.aggW1T[l], *w1, 4*h, aggIn)
		m.aggW2T[l] = transposeInto(m.aggW2T[l], *w2, h, 4*h)
	}
	m.dirW1T = transposeInto(m.dirW1T, m.W.DirW1, h, h)
	m.dirW2T = transposeInto(m.dirW2T, m.W.DirW2, m.W.Config.DirOutDim(), h)
}

// transposeInto writes the transpose of the row-major [rows x cols] matrix a
// into dst as [cols x rows].
func transposeInto(dst, a []float32, rows, cols int) []float32 {
	if cap(dst) < rows*cols {
		dst = make([]float32, rows*cols)
	}
	dst = dst[:rows*cols]
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			dst[c*rows+r] = a[r*cols+c]
		}
	}
	return dst
}

// StepInput is the network input for one optimizer iteration on one mesh.
type StepInput struct {
	GradCurr  []float32 // [3N] dG/dX at the current iterate
	GradHist  []float32 // [K*3N] slot 0 (most recent) first
	DXHist    []float32 // [K*3N] slot 0 (most recent) first
	ScalePrev float32
	DiagH     []float32 // optional [N] curvature diagonal; empty defaults to 1.0
	RowPtr    []uint32 // 1-ring CSR graph
	ColIdx    []uint32
}

// aggLayerAct holds the saved activations of one aggregation layer.
type aggLayerAct struct {
	vIn    []float32 // [N x aggIn]
	xhat   []float32 // [N x aggIn]
	ln     []float32 // [N x aggIn]
	invStd []float32 // [N]
	h      []float32 // [N x 4H]
	d      []float32 // [N x 4H] GELU derivative
}

// Workspace holds the activations of one Forward call so Backward can reuse
// them. It is not safe for concurrent use; give each goroutine its own.
type Workspace struct {
	n int

	feat             []float32 // [N x F]
	encH, encD       []float32 // [N x H] activation and GELU derivative
	v0, v1           []float32 // [N x H] (legacy single-layer buffers)
	vCur, vNext      []float32 // [N x H] ping-pong latent across aggregation layers
	agg              []aggLayerAct
	vGlob            [][]float32 // per agg layer [H] global mean
	aggXhat, aggLN    []float32 // [N x H] (legacy)
	aggInvStd        []float32 // [N] (legacy)
	aggH, aggD       []float32 // [N x 4H] (legacy)
	dirXhat, dirLN   []float32 // [N x H]
	dirInvStd        []float32 // [N]
	dirH, dirD       []float32 // [N x H]
	d, dx             []float32 // d: [N x dirOut], dx: [N x 3]
	sXhat, sLN       []float32 // [H]
	sH, sD           []float32 // [H]
	sInvStd          float32
	lRaw, sRaw, sNew float32
	rms              float32
	rmsP             float32
	meanLogH         float32
	pCurr            []float32 // [3N] preconditioned gradient g/h
	logDiag          []float32 // [N]
	sqrtDiag         []float32 // [N]
	wSum             []float32 // [N] aggregation weight sums
	dFeat            []float32 // [N x F] feature gradient for unrolling
	dPrevDX0         []float32 // [3N] dL/d(DXHist slot 0)
	dScalePrev       float64   // dL/d(ScalePrev) of the last Backward
	dLdsExtra        float64   // extra dL/d(sNew) injected by unrolling

	// Backward scratch.
	gd         []float32 // [N x dirOut]
	dVCur      []float32 // [N x H] gradient w.r.t. current latent
	dVNext     []float32 // [N x H] gradient w.r.t. previous latent
	dAggIn     []float32 // [N x aggIn]
	dGlobMean  []float32 // [H] summed global-context gradient
	dA, dB     []float32 // [N x H]
	dWide      []float32 // [N x 4H]
	xT, yT     []float32 // transposed blocks for the weight-gradient products
	rowScratch []float32
}

func grow(buf []float32, n int) []float32 {
	if cap(buf) < n {
		return make([]float32, n)
	}
	return buf[:n]
}

func (ws *Workspace) ensure(n, h, f int) {
	ws.n = n
	h4 := 4 * h
	ws.feat = grow(ws.feat, n*f)
	ws.encH, ws.encD = grow(ws.encH, n*h), grow(ws.encD, n*h)
	ws.v0, ws.v1 = grow(ws.v0, n*h), grow(ws.v1, n*h)
	ws.aggXhat, ws.aggLN = grow(ws.aggXhat, n*h), grow(ws.aggLN, n*h)
	ws.aggInvStd = grow(ws.aggInvStd, n)
	ws.aggH, ws.aggD = grow(ws.aggH, n*h4), grow(ws.aggD, n*h4)
	ws.dirXhat, ws.dirLN = grow(ws.dirXhat, n*h), grow(ws.dirLN, n*h)
	ws.dirInvStd = grow(ws.dirInvStd, n)
	ws.dirH, ws.dirD = grow(ws.dirH, n*h), grow(ws.dirD, n*h)
	ws.d, ws.dx = grow(ws.d, 3*n), grow(ws.dx, 3*n)
	ws.sXhat, ws.sLN = grow(ws.sXhat, h), grow(ws.sLN, h)
	ws.sH, ws.sD = grow(ws.sH, h), grow(ws.sD, h)
	ws.gd = grow(ws.gd, 3*n)
	ws.pCurr = grow(ws.pCurr, 3*n)
	ws.logDiag, ws.sqrtDiag, ws.wSum = grow(ws.logDiag, n), grow(ws.sqrtDiag, n), grow(ws.wSum, n)
	ws.dFeat, ws.dPrevDX0 = grow(ws.dFeat, n*f), grow(ws.dPrevDX0, 3*n)
	ws.dA, ws.dB = grow(ws.dA, n*h), grow(ws.dB, n*h)
	ws.dWide = grow(ws.dWide, n*h4)
	ws.xT = grow(ws.xT, outerBlock*h4)
	ws.yT = grow(ws.yT, outerBlock*h4)
	ws.rowScratch = grow(ws.rowScratch, h4)
}

// ensureAgg sizes the multi-layer aggregation and direction buffers.
func (ws *Workspace) ensureAgg(n, h, aggIn, layers, dirOut int) {
	h4 := 4 * h
	ws.vCur = grow(ws.vCur, n*h)
	ws.vNext = grow(ws.vNext, n*h)
	if len(ws.agg) != layers {
		ws.agg = make([]aggLayerAct, layers)
	}
	for l := range ws.agg {
		act := &ws.agg[l]
		act.vIn = grow(act.vIn, n*aggIn)
		act.xhat = grow(act.xhat, n*aggIn)
		act.ln = grow(act.ln, n*aggIn)
		act.invStd = grow(act.invStd, n)
		act.h = grow(act.h, n*h4)
		act.d = grow(act.d, n*h4)
	}
	ws.d = grow(ws.d, n*dirOut)
	ws.gd = grow(ws.gd, n*dirOut)
	ws.dVCur = grow(ws.dVCur, n*h)
	ws.dVNext = grow(ws.dVNext, n*h)
	ws.dAggIn = grow(ws.dAggIn, n*aggIn)
	if len(ws.vGlob) != layers {
		ws.vGlob = make([][]float32, layers)
	}
	for l := range ws.vGlob {
		ws.vGlob[l] = grow(ws.vGlob[l], h)
	}
	ws.dGlobMean = grow(ws.dGlobMean, h)
}

// geluTanhGrad returns gelu_tanh(x) and its derivative.
func geluTanhGrad(x float32) (y, dy float32) {
	x2 := x * x
	inner := geluSqrt2OverPi * (x + 0.044715*x*x2)
	t := float32(math.Tanh(float64(inner)))
	y = 0.5 * x * (1 + t)
	dy = 0.5*(1+t) + 0.5*x*(1-t*t)*geluSqrt2OverPi*(1+3*0.044715*x2)
	return y, dy
}

// layerNormFwd writes xhat = (src - mean) / std and out = xhat * weight + bias,
// and returns 1 / std. It matches nedo's CPU LayerNorm (biased variance).
func layerNormFwd(xhat, out, src, weight, bias []float32, eps float32) float32 {
	n := len(src)
	var sum float32
	for _, v := range src {
		sum += v
	}
	mean := sum / float32(n)
	var varSum float32
	for _, v := range src {
		d := v - mean
		varSum += d * d
	}
	invStd := float32(1.0) / float32(math.Sqrt(float64(varSum/float32(n)+eps)))
	for i, v := range src {
		xh := (v - mean) * invStd
		xhat[i] = xh
		out[i] = xh*weight[i] + bias[i]
	}
	return invStd
}

// layerNormBwd accumulates the LayerNorm parameter gradients for one row and
// writes dL/d(src) into dSrc (which may alias dOut).
func layerNormBwd(dSrc, dOut, xhat, weight []float32, invStd float32, gWeight, gBias []float32) {
	n := len(dOut)
	var mean1, mean2 float32
	for i, dy := range dOut {
		gWeight[i] += dy * xhat[i]
		gBias[i] += dy
		dxh := dy * weight[i]
		mean1 += dxh
		mean2 += dxh * xhat[i]
	}
	mean1 /= float32(n)
	mean2 /= float32(n)
	for i, dy := range dOut {
		dSrc[i] = invStd * (dy*weight[i] - mean1 - xhat[i]*mean2)
	}
}

// buildFeatures writes the [N x F] feature matrix of one mesh into feat and
// returns the global gradient RMS (plus rms_eps) that normalizes it.
func buildFeatures(feat []float32, in StepInput, cfg nedo.Config) float32 {
	return buildFeaturesInto(feat, in, cfg, nil)
}

func buildFeaturesInto(feat []float32, in StepInput, cfg nedo.Config, ws *Workspace) float32 {
	f, k := cfg.InputDim, cfg.KHis
	n := len(in.GradCurr) / 3
	var sq float32
	for _, g := range in.GradCurr {
		sq += g * g
	}
	rms := float32(math.Sqrt(float64(sq/float32(3*n)))) + cfg.RMSEps
	rmsP := rms
	meanLogH := float32(0)
	hiAt := func(i int) float32 {
		hi := float32(1.0)
		if i < len(in.DiagH) {
			hi = in.DiagH[i]
			if hi < 1e-8 {
				hi = 1e-8
			}
		}
		return hi
	}
	if ws != nil {
		ws.pCurr = grow(ws.pCurr, 3*n)
		ws.logDiag = grow(ws.logDiag, n)
		ws.sqrtDiag = grow(ws.sqrtDiag, n)
	}
	if cfg.CurvaturePrecond || cfg.EdgeWeightAgg || cfg.ResidualSkip {
		var sqP64, logSum64 float64
		for i := 0; i < n; i++ {
			hi := hiAt(i)
			if cfg.EdgeWeightAgg && ws != nil {
				ws.sqrtDiag[i] = float32(math.Sqrt(float64(hi)))
			}
			if cfg.CurvaturePrecond {
				lg := float32(math.Log(float64(hi)))
				if ws != nil {
					ws.logDiag[i] = lg
				}
				logSum64 += float64(lg)
				for c := 0; c < 3; c++ {
					p := in.GradCurr[3*i+c] / hi
					if ws != nil {
						ws.pCurr[3*i+c] = p
					}
					sqP64 += float64(p) * float64(p)
				}
			} else if cfg.ResidualSkip && ws != nil {
				ws.logDiag[i] = 0
				copy(ws.pCurr[3*i:3*i+3], in.GradCurr[3*i:3*i+3])
			}
		}
		if cfg.CurvaturePrecond {
			meanLogH = float32(logSum64 / float64(n))
			var sqG64 float64
			for _, g := range in.GradCurr {
				sqG64 += float64(g) * float64(g)
			}
			rms = float32(math.Sqrt(sqG64/float64(3*n))) + cfg.RMSEps
			rmsP = float32(math.Sqrt(sqP64/float64(3*n))) + cfg.RMSEps
		}
	}
	if ws != nil {
		ws.rmsP = rmsP
		ws.meanLogH = meanLogH
	}
	if cfg.CurvaturePrecond {
		scalePrevNorm := in.ScalePrev*rmsP + cfg.RMSEps
		for i := 0; i < n; i++ {
			row := feat[i*f : (i+1)*f]
			hi := hiAt(i)
			for c := 0; c < 3; c++ {
				p := in.GradCurr[3*i+c] / hi
				if ws != nil && len(ws.pCurr) >= 3*n {
					p = ws.pCurr[3*i+c]
				}
				row[c] = p / rmsP
			}
			for slot := 0; slot < k; slot++ {
				hb := (slot*n + i) * 3
				gOff := 3 + 3*slot
				dOff := 3 + 3*k + 3*slot
				for c := 0; c < 3; c++ {
					row[gOff+c] = (in.GradHist[hb+c] / hi) / rmsP
					row[dOff+c] = in.DXHist[hb+c] / scalePrevNorm
				}
			}
			extraOff := 3 + 6*k
			for c := 0; c < 3; c++ {
				row[extraOff+c] = in.GradCurr[3*i+c] / rms
			}
			lg := float32(math.Log(float64(hi)))
			if ws != nil && i < len(ws.logDiag) {
				lg = ws.logDiag[i]
			}
			row[extraOff+3] = min(max(lg-meanLogH, -8), 8) / 4.0
		}
		return rms
	}
	for i := 0; i < n; i++ {
		row := feat[i*f : (i+1)*f]
		row[0] = in.GradCurr[3*i] / rms
		row[1] = in.GradCurr[3*i+1] / rms
		row[2] = in.GradCurr[3*i+2] / rms
		for slot := 0; slot < k; slot++ {
			hb := (slot*n + i) * 3
			gOff := 3 + 3*slot
			dOff := 3 + 3*k + 3*slot
			for c := 0; c < 3; c++ {
				row[gOff+c] = in.GradHist[hb+c] / rms
				row[dOff+c] = in.DXHist[hb+c] / in.ScalePrev
			}
		}
	}
	return rms
}

// scaleForward runs the global scale head on the mean latent vBar [H] and
// keeps its activations, lRaw, sRaw and sNew in ws.
func (m *Model) scaleForward(ws *Workspace, vBar []float32, scalePrev float32) {
	w := m.W
	cfg := w.Config
	h := cfg.LatentDim
	ws.sInvStd = layerNormFwd(ws.sXhat, ws.sLN, vBar, w.ScaleLNWeight, w.ScaleLNBias, cfg.LayerNormEps)
	lRaw := w.ScaleB2[0]
	for j := 0; j < h; j++ {
		pre := w.ScaleB1[j] + backend.DotF32(w.ScaleW1[j*h:(j+1)*h], ws.sLN)
		ws.sH[j], ws.sD[j] = geluTanhGrad(pre)
		lRaw += w.ScaleW2[j] * ws.sH[j]
	}
	ws.lRaw = lRaw
	l := clamp32(lRaw, -cfg.MaxLogScaleDelta, cfg.MaxLogScaleDelta)
	sMin, sMax := cfg.EffectiveScaleBounds()
	ws.sRaw = scalePrev * float32(math.Exp(float64(l)))
	ws.sNew = clamp32(ws.sRaw, sMin, sMax)
}

// scaleBackward accumulates the scale head's parameter gradients for
// dLds = dL/d(s_new) and returns the gradient that each of the mesh's n
// latent rows receives through the mean (a new [H] slice). Both clamps pass
// gradient only inside their range.
func (m *Model) scaleBackward(ws *Workspace, dLds float64, n int, grads *nedo.Weights) []float32 {
	w := m.W
	cfg := w.Config
	h := cfg.LatentDim
	sMin, sMax := cfg.EffectiveScaleBounds()
	var dLRaw float32
	if ws.sRaw >= sMin && ws.sRaw <= sMax && ws.lRaw >= -cfg.MaxLogScaleDelta && ws.lRaw <= cfg.MaxLogScaleDelta {
		dLRaw = float32(dLds * float64(ws.sNew))
	}
	dVBar := make([]float32, h)
	if dLRaw == 0 {
		return dVBar
	}
	grads.ScaleB2[0] += dLRaw
	dSLN := make([]float32, h)
	for j := 0; j < h; j++ {
		grads.ScaleW2[j] += dLRaw * ws.sH[j]
		dPre := dLRaw * w.ScaleW2[j] * ws.sD[j]
		grads.ScaleB1[j] += dPre
		wRow := w.ScaleW1[j*h : (j+1)*h]
		gRow := grads.ScaleW1[j*h : (j+1)*h]
		for c := 0; c < h; c++ {
			gRow[c] += dPre * ws.sLN[c]
			dSLN[c] += dPre * wRow[c]
		}
	}
	layerNormBwd(dVBar, dSLN, ws.sXhat, w.ScaleLNWeight, ws.sInvStd, grads.ScaleLNWeight, grads.ScaleLNBias)
	invN := float32(1.0) / float32(n)
	for c := range dVBar {
		dVBar[c] *= invN
	}
	return dVBar
}

// ensureScale sizes only the scale-head buffers of ws, for the accelerated
// path where the trunk runs on a TrunkEngine.
func (ws *Workspace) ensureScale(h int) {
	ws.sXhat, ws.sLN = grow(ws.sXhat, h), grow(ws.sLN, h)
	ws.sH, ws.sD = grow(ws.sH, h), grow(ws.sD, h)
}

// Forward runs the NeDO forward pass (v1 or v2) and keeps the activations
// in ws. It returns the candidate displacement dx [3N] (owned by ws, valid
// until the next Forward) and the new step scale. The math matches
// nedo.ForwardCPU.
func (m *Model) Forward(ws *Workspace, in StepInput) (dx []float32, sNew float32, err error) {
	w := m.W
	cfg := w.Config
	h, f, k := cfg.LatentDim, cfg.InputDim, cfg.KHis
	h4 := 4 * h
	if len(in.GradCurr) == 0 || len(in.GradCurr)%3 != 0 {
		return nil, 0, fmt.Errorf("nedotrain: GradCurr length %d must be a positive multiple of 3", len(in.GradCurr))
	}
	n := len(in.GradCurr) / 3
	if len(in.GradHist) != k*3*n || len(in.DXHist) != k*3*n {
		return nil, 0, fmt.Errorf("nedotrain: history lengths %d/%d != %d", len(in.GradHist), len(in.DXHist), k*3*n)
	}
	if len(in.RowPtr) != n+1 {
		return nil, 0, fmt.Errorf("nedotrain: RowPtr length %d != N+1 (%d)", len(in.RowPtr), n+1)
	}
	if len(in.DiagH) != 0 && len(in.DiagH) != n {
		return nil, 0, fmt.Errorf("nedotrain: DiagH length %d != N (%d)", len(in.DiagH), n)
	}
	if !(in.ScalePrev > 0) || math.IsInf(float64(in.ScalePrev), 0) {
		return nil, 0, fmt.Errorf("nedotrain: ScalePrev %v must be finite and > 0", in.ScalePrev)
	}
	ws.dLdsExtra = 0
	ws.ensure(n, h, f)
	aggIn := cfg.AggInputDim()
	layers := cfg.EffectiveAggLayers()
	dirOut := cfg.DirOutDim()
	ws.ensureAgg(n, h, aggIn, layers, dirOut)

	// 1. Global gradient RMS and the [N x F] feature matrix.
	ws.rms = buildFeaturesInto(ws.feat, in, cfg, ws)

	// 2. Encoder MLP: F -> H -> H.
	for i := 0; i < n; i++ {
		eh := ws.encH[i*h : (i+1)*h]
		ed := ws.encD[i*h : (i+1)*h]
		backend.MatVecF32(eh, w.EncW1, ws.feat[i*f:(i+1)*f], w.EncB1, h, f)
		for j, v := range eh {
			eh[j], ed[j] = geluTanhGrad(v)
		}
		backend.MatVecF32(ws.vCur[i*h:(i+1)*h], w.EncW2, eh, w.EncB2, h, h)
	}

	// 3. Aggregation layers: 1-ring (Laplacian) input, LayerNorm,
	// aggIn -> 4H -> H residual, ping-ponging vCur/vNext.
	for l := 0; l < layers; l++ {
		lnW, lnB, aggW1, aggB1, aggW2, aggB2 := w.AggLayerPtrs(l)
		act := &ws.agg[l]
		globOff := h
		if cfg.LaplacianAgg {
			globOff = 2 * h
		}
		if cfg.GlobalContext {
			glob := ws.vGlob[l]
			clear(glob)
			for i := 0; i < n; i++ {
				for c, v := range ws.vCur[i*h : (i+1)*h] {
					glob[c] += v
				}
			}
			invN := float32(1.0) / float32(n)
			for c := range glob {
				glob[c] *= invN
			}
		}
		for i := 0; i < n; i++ {
			vInRow := act.vIn[i*aggIn : (i+1)*aggIn]
			mean := vInRow[:h]
			clear(mean)
			start, end := in.RowPtr[i], in.RowPtr[i+1]
			deg := end - start
			if cfg.EdgeWeightAgg {
				var wSum float32
				if deg > 0 {
					for e := start; e < end; e++ {
						j := int(in.ColIdx[e])
						wgt := ws.sqrtDiag[j]
						wSum += wgt
						nb := ws.vCur[j*h : (j+1)*h]
						for c, v := range nb {
							mean[c] += wgt * v
						}
					}
					if wSum > 0 {
						invW := float32(1.0) / wSum
						for c := range mean {
							mean[c] *= invW
						}
					} else {
						copy(mean, ws.vCur[i*h:(i+1)*h])
					}
				} else {
					copy(mean, ws.vCur[i*h:(i+1)*h])
				}
				ws.wSum[i] = wSum
			} else if deg > 0 {
				for e := start; e < end; e++ {
					nb := ws.vCur[int(in.ColIdx[e])*h : (int(in.ColIdx[e])+1)*h]
					for c, v := range nb {
						mean[c] += v
					}
				}
				inv := float32(1.0) / float32(deg)
				for c := range mean {
					mean[c] *= inv
				}
			}
			if cfg.LaplacianAgg {
				for c := 0; c < h; c++ {
					vInRow[h+c] = ws.vCur[i*h+c] - mean[c]
				}
			}
			if cfg.GlobalContext {
				copy(vInRow[globOff:globOff+h], ws.vGlob[l])
			}
			act.invStd[i] = layerNormFwd(act.xhat[i*aggIn:(i+1)*aggIn], act.ln[i*aggIn:(i+1)*aggIn], vInRow, *lnW, *lnB, cfg.LayerNormEps)
			ah := act.h[i*h4 : (i+1)*h4]
			ad := act.d[i*h4 : (i+1)*h4]
			backend.MatVecF32(ah, *aggW1, act.ln[i*aggIn:(i+1)*aggIn], *aggB1, h4, aggIn)
			for j, v := range ah {
				ah[j], ad[j] = geluTanhGrad(v)
			}
			vNextRow := ws.vNext[i*h : (i+1)*h]
			backend.MatVecF32(vNextRow, *aggW2, ah, *aggB2, h, h4)
			for c := range vNextRow {
				vNextRow[c] += ws.vCur[i*h+c]
			}
		}
		ws.vCur, ws.vNext = ws.vNext, ws.vCur
	}

	// 4. Direction head: LayerNorm, H -> H -> dirOut.
	for i := 0; i < n; i++ {
		ws.dirInvStd[i] = layerNormFwd(ws.dirXhat[i*h:(i+1)*h], ws.dirLN[i*h:(i+1)*h], ws.vCur[i*h:(i+1)*h], w.DirLNWeight, w.DirLNBias, cfg.LayerNormEps)
		dh := ws.dirH[i*h : (i+1)*h]
		dd := ws.dirD[i*h : (i+1)*h]
		backend.MatVecF32(dh, w.DirW1, ws.dirLN[i*h:(i+1)*h], w.DirB1, h, h)
		for j, v := range dh {
			dh[j], dd[j] = geluTanhGrad(v)
		}
		for o := 0; o < dirOut; o++ {
			ws.d[dirOut*i+o] = w.DirB2[o] + backend.DotF32(w.DirW2[o*h:(o+1)*h], dh)
		}
	}

	// 5. Global scale head on the mean latent.
	vBar := ws.rowScratch[:h]
	clear(vBar)
	for i := 0; i < n; i++ {
		for c, v := range ws.vCur[i*h : (i+1)*h] {
			vBar[c] += v
		}
	}
	invN := float32(1.0) / float32(n)
	for c := range vBar {
		vBar[c] *= invN
	}
	m.scaleForward(ws, vBar, in.ScalePrev)

	// 6. dx = s_new * d, with optional per-vertex local scale exp(a).
	if cfg.ResidualSkip && cfg.LocalScale {
		beta := cfg.EffectiveLocalScaleMax()
		for i := 0; i < n; i++ {
			raw := ws.d[5*i : 5*i+5]
			a := clamp32(raw[3], -beta, beta)
			u := ws.sNew * float32(math.Exp(float64(a)))
			r4 := clamp32(raw[4], -12, 12)
			alpha := float32(0.5) / (1.0 + float32(math.Exp(float64(-r4))))
			for c := 0; c < 3; c++ {
				ws.dx[3*i+c] = u*ws.rmsP*raw[c] - alpha*ws.pCurr[3*i+c]
			}
		}
	} else if !cfg.LocalScale {
		for i, v := range ws.d {
			ws.dx[i] = ws.sNew * v
		}
	} else {
		for i := 0; i < n; i++ {
			aRaw := ws.d[4*i+3]
			a := clamp32(aRaw, -cfg.EffectiveLocalScaleMax(), cfg.EffectiveLocalScaleMax())
			eff := ws.sNew * float32(math.Exp(float64(a)))
			for c := 0; c < 3; c++ {
				ws.dx[3*i+c] = eff * ws.d[4*i+c]
			}
		}
	}
	return ws.dx, ws.sNew, nil
}

// LogScaleDelta returns the clamped log-scale increment of the last Forward.
func (ws *Workspace) LogScaleDelta(cfg nedo.Config) float32 {
	return clamp32(ws.lRaw, -cfg.MaxLogScaleDelta, cfg.MaxLogScaleDelta)
}

// outerBlock is the vertex block size of the weight-gradient products. It
// keeps rows*cols of each MatVecF32 call below the kernel's goroutine
// threshold, so the caller alone decides the parallelism.
const outerBlock = 256

// accumOuter adds dY^T X to gW, where dY is [n x out], X is [n x in], and gW
// is the row-major [out x in] weight gradient. It runs on the SIMD dot kernel
// by transposing blocks of vertices.
func (ws *Workspace) accumOuter(gW, dY, x []float32, n, out, in int) {
	tmp := ws.rowScratch[:in]
	for i0 := 0; i0 < n; i0 += outerBlock {
		bs := min(outerBlock, n-i0)
		xT := ws.xT[:in*bs]
		yT := ws.yT[:out*bs]
		for b := 0; b < bs; b++ {
			xr := x[(i0+b)*in : (i0+b+1)*in]
			for k, v := range xr {
				xT[k*bs+b] = v
			}
			yr := dY[(i0+b)*out : (i0+b+1)*out]
			for o, v := range yr {
				yT[o*bs+b] = v
			}
		}
		for o := 0; o < out; o++ {
			backend.MatVecF32(tmp, xT, yT[o*bs:(o+1)*bs], nil, in, bs)
			row := gW[o*in : (o+1)*in]
			for k, v := range tmp {
				row[k] += v
			}
		}
	}
}

// accumColSum adds the column sums of the [n x cols] matrix a to g.
func accumColSum(g, a []float32, n, cols int) {
	for i := 0; i < n; i++ {
		for c, v := range a[i*cols : (i+1)*cols] {
			g[c] += v
		}
	}
}

// Backward accumulates into grads the gradient of <upstream, dx> with respect
// to all tensors, for the activations of the last Forward on ws with the
// same input. upstream is dL/d(dx) [3N]; pass zeros on fixed vertices.
func (m *Model) Backward(ws *Workspace, in StepInput, upstream []float32, grads *nedo.Weights) error {
	w := m.W
	cfg := w.Config
	h, f := cfg.LatentDim, cfg.InputDim
	h4 := 4 * h
	aggIn := cfg.AggInputDim()
	layers := cfg.EffectiveAggLayers()
	dirOut := cfg.DirOutDim()
	n := ws.n
	if len(upstream) != 3*n {
		return fmt.Errorf("nedotrain: upstream length %d != 3N (%d)", len(upstream), 3*n)
	}

	// dx = s_new * exp(a) * d (a = 0 without local scale).
	var dLds float64
	if cfg.ResidualSkip && cfg.LocalScale {
		beta := cfg.EffectiveLocalScaleMax()
		for i := 0; i < n; i++ {
			raw := ws.d[5*i : 5*i+5]
			aClamped := clamp32(raw[3], -beta, beta)
			u := ws.sNew * float32(math.Exp(float64(aClamped)))
			r4raw := raw[4]
			r4 := clamp32(r4raw, -12, 12)
			alpha := float32(0.5) / (1.0 + float32(math.Exp(float64(-r4))))
			var dotUpP, dotUpNet float32
			for c := 0; c < 3; c++ {
				ws.gd[5*i+c] = u * ws.rmsP * upstream[3*i+c]
				dotUpP += upstream[3*i+c] * ws.pCurr[3*i+c]
				netC := u * ws.rmsP * raw[c]
				dotUpNet += upstream[3*i+c] * netC
			}
			if ws.sNew != 0 {
				dLds += float64(dotUpNet) / float64(ws.sNew)
			}
			if math.Abs(float64(raw[3])) < float64(beta) {
				ws.gd[5*i+3] = dotUpNet
			} else {
				ws.gd[5*i+3] = 0
			}
			if math.Abs(float64(r4raw)) < 12 {
				ws.gd[5*i+4] = -dotUpP * alpha * (1 - 2*alpha)
			} else {
				ws.gd[5*i+4] = 0
			}
		}
	} else if !cfg.LocalScale {
		for i, g := range upstream {
			dLds += float64(g) * float64(ws.d[i])
			ws.gd[i] = ws.sNew * g
		}
	} else {
		for i := 0; i < n; i++ {
			aClamped := clamp32(ws.d[4*i+3], -cfg.EffectiveLocalScaleMax(), cfg.EffectiveLocalScaleMax())
			factor := float32(math.Exp(float64(aClamped)))
			var dotDU float32
			for c := 0; c < 3; c++ {
				ws.gd[4*i+c] = ws.sNew * factor * upstream[3*i+c]
				dotDU += ws.d[4*i+c] * upstream[3*i+c]
			}
			dLds += float64(factor * dotDU)
			if math.Abs(float64(ws.d[4*i+3])) < float64(cfg.EffectiveLocalScaleMax()) {
				ws.gd[4*i+3] = ws.sNew * factor * dotDU
			} else {
				ws.gd[4*i+3] = 0
			}
		}
	}

	dLds += ws.dLdsExtra
	ws.dScalePrev = 0
	{
		sMin, sMax := cfg.EffectiveScaleBounds()
		if ws.sRaw >= sMin && ws.sRaw <= sMax && ws.lRaw >= -cfg.MaxLogScaleDelta && ws.lRaw <= cfg.MaxLogScaleDelta && in.ScalePrev > 0 {
			ws.dScalePrev = dLds * float64(ws.sNew) / float64(in.ScalePrev)
		}
	}
	dVBarCopy := m.scaleBackward(ws, dLds, n, grads)

	// Direction head: d = dirH W2^T + b2.
	dDirPre := ws.dA
	for i := 0; i < n; i++ {
		row := dDirPre[i*h : (i+1)*h]
		dd := ws.dirD[i*h : (i+1)*h]
		for j := 0; j < h; j++ {
			var s float32
			for o := 0; o < dirOut; o++ {
				s += ws.gd[dirOut*i+o] * w.DirW2[o*h+j]
			}
			row[j] = s * dd[j]
		}
		for o := 0; o < dirOut; o++ {
			grads.DirB2[o] += ws.gd[dirOut*i+o]
		}
	}
	ws.accumOuter(grads.DirW2, ws.gd, ws.dirH, n, dirOut, h)
	accumColSum(grads.DirB1, dDirPre, n, h)
	ws.accumOuter(grads.DirW1, dDirPre, ws.dirLN, n, h, h)

	// dVCur = LayerNorm backward of (dDirPre W1) plus the scale-head share:
	// gradient w.r.t. the latent after the last aggregation layer.
	dV1 := ws.dVCur
	for i := 0; i < n; i++ {
		row := dV1[i*h : (i+1)*h]
		backend.MatVecF32(row, m.dirW1T, dDirPre[i*h:(i+1)*h], nil, h, h)
		layerNormBwd(row, row, ws.dirXhat[i*h:(i+1)*h], w.DirLNWeight, ws.dirInvStd[i], grads.DirLNWeight, grads.DirLNBias)
		for c := range row {
			row[c] += dVBarCopy[c]
		}
	}

	// Aggregation backward, last layer first. At entry of each layer
	// dVCur holds dL/d(v_after_layer); the residual copy into dVNext
	// starts dL/d(v_before_layer), then the FFN/LayerNorm/neighbour
	// contributions scatter into it. Buffers swap per layer.
	for l := layers - 1; l >= 0; l-- {
		lnW, _, _, _, _, _ := w.AggLayerPtrs(l)
		gLnW, gLnB, gAggW1, gAggB1, gAggW2, gAggB2 := grads.AggLayerPtrs(l)
		act := &ws.agg[l]
		copy(ws.dVNext, ws.dVCur)
		accumColSum(*gAggB2, ws.dVCur, n, h)
		ws.accumOuter(*gAggW2, ws.dVCur, act.h, n, h, h4)
		dAggPre := ws.dWide
		for i := 0; i < n; i++ {
			row := dAggPre[i*h4 : (i+1)*h4]
			backend.MatVecF32(row, m.aggW2T[l], ws.dVCur[i*h:(i+1)*h], nil, h4, h)
			ad := act.d[i*h4 : (i+1)*h4]
			for j := range row {
				row[j] *= ad[j]
			}
		}
		accumColSum(*gAggB1, dAggPre, n, h4)
		ws.accumOuter(*gAggW1, dAggPre, act.ln, n, h4, aggIn)
		dAggIn := ws.dAggIn
		for i := 0; i < n; i++ {
			row := dAggIn[i*aggIn : (i+1)*aggIn]
			backend.MatVecF32(row, m.aggW1T[l], dAggPre[i*h4:(i+1)*h4], nil, aggIn, h4)
			layerNormBwd(row, row, act.xhat[i*aggIn:(i+1)*aggIn], *lnW, act.invStd[i], *gLnW, *gLnB)
		}
		if cfg.EdgeWeightAgg {
			for i := 0; i < n; i++ {
				start, end := in.RowPtr[i], in.RowPtr[i+1]
				deg := end - start
				var wSum float32
				if i < len(ws.wSum) {
					wSum = ws.wSum[i]
				}
				first := dAggIn[i*aggIn : i*aggIn+h]
				if deg == 0 || wSum <= 0 {
					for c := 0; c < h; c++ {
						ws.dVNext[i*h+c] += first[c]
					}
					continue
				}
				if cfg.LaplacianAgg {
					second := dAggIn[i*aggIn+h : i*aggIn+2*h]
					for c := 0; c < h; c++ {
						ws.dVNext[i*h+c] += second[c]
					}
					for e := start; e < end; e++ {
						j := int(in.ColIdx[e])
						coeff := ws.sqrtDiag[j] / wSum
						dst := ws.dVNext[j*h : (j+1)*h]
						for c := range dst {
							dst[c] += coeff * (first[c] - second[c])
						}
					}
				} else {
					for e := start; e < end; e++ {
						j := int(in.ColIdx[e])
						coeff := ws.sqrtDiag[j] / wSum
						dst := ws.dVNext[j*h : (j+1)*h]
						for c, v := range first {
							dst[c] += coeff * v
						}
					}
				}
			}
		} else if !cfg.LaplacianAgg {
			for i := 0; i < n; i++ {
				start, end := in.RowPtr[i], in.RowPtr[i+1]
				deg := end - start
				if deg == 0 {
					continue
				}
				inv := float32(1.0) / float32(deg)
				row := dAggIn[i*aggIn : i*aggIn+h]
				for e := start; e < end; e++ {
					dst := ws.dVNext[int(in.ColIdx[e])*h : (int(in.ColIdx[e])+1)*h]
					for c, v := range row {
						dst[c] += inv * v
					}
				}
			}
		} else {
			for i := 0; i < n; i++ {
				for c := 0; c < h; c++ {
					ws.dVNext[i*h+c] += dAggIn[i*aggIn+h+c]
				}
			}
			for i := 0; i < n; i++ {
				start, end := in.RowPtr[i], in.RowPtr[i+1]
				deg := end - start
				if deg == 0 {
					continue
				}
				inv := float32(1.0) / float32(deg)
				first := dAggIn[i*aggIn : i*aggIn+h]
				second := dAggIn[i*aggIn+h : i*aggIn+2*h]
				for e := start; e < end; e++ {
					dst := ws.dVNext[int(in.ColIdx[e])*h : (int(in.ColIdx[e])+1)*h]
					for c := range dst {
						dst[c] += inv * (first[c] - second[c])
					}
				}
			}
		}
		if cfg.GlobalContext {
			globOff := h
			if cfg.LaplacianAgg {
				globOff = 2 * h
			}
			if len(ws.dGlobMean) < h {
				ws.dGlobMean = grow(ws.dGlobMean, h)
			}
			dGlobMean := ws.dGlobMean[:h]
			clear(dGlobMean)
			for i := 0; i < n; i++ {
				for c := 0; c < h; c++ {
					dGlobMean[c] += dAggIn[i*aggIn+globOff+c]
				}
			}
			invN := float32(1.0) / float32(n)
			for i := 0; i < n; i++ {
				for c := 0; c < h; c++ {
					ws.dVNext[i*h+c] += dGlobMean[c] * invN
				}
			}
		}
		ws.dVCur, ws.dVNext = ws.dVNext, ws.dVCur
	}

	// Encoder: v0 = encH W2^T + b2, encH = gelu(F W1^T + b1). After the
	// layer swaps dVCur holds dL/d(v0).
	dV0 := ws.dVCur
	accumColSum(grads.EncB2, dV0, n, h)
	ws.accumOuter(grads.EncW2, dV0, ws.encH, n, h, h)
	dEncPre := ws.dA
	for i := 0; i < n; i++ {
		row := dEncPre[i*h : (i+1)*h]
		backend.MatVecF32(row, m.encW2T, dV0[i*h:(i+1)*h], nil, h, h)
		ed := ws.encD[i*h : (i+1)*h]
		for j := range row {
			row[j] *= ed[j]
		}
	}
	if len(ws.dFeat) < n*f {
		ws.dFeat = grow(ws.dFeat, n*f)
	}
	ws.dFeat = ws.dFeat[:n*f]
	for i := 0; i < n; i++ {
		row := ws.dFeat[i*f : (i+1)*f]
		clear(row)
		dpre := dEncPre[i*h : (i+1)*h]
		for j, hj := range dpre {
			if hj == 0 {
				continue
			}
			wrow := w.EncW1[j*f : (j+1)*f]
			for c := range row {
				row[c] += hj * wrow[c]
			}
		}
	}
	if len(ws.dPrevDX0) < 3*n {
		ws.dPrevDX0 = grow(ws.dPrevDX0, 3*n)
	}
	ws.dPrevDX0 = ws.dPrevDX0[:3*n]
	clear(ws.dPrevDX0)
	kk := cfg.KHis
	if cfg.CurvaturePrecond {
		denom := float64(in.ScalePrev*ws.rmsP + cfg.RMSEps)
		if denom != 0 {
			for i := 0; i < n; i++ {
				for c := 0; c < 3; c++ {
					idx := i*f + 3 + 3*kk + c
					ws.dPrevDX0[3*i+c] = ws.dFeat[idx] / float32(denom)
				}
			}
			rmsPf := float64(ws.rmsP)
			for slot := 0; slot < kk; slot++ {
				for i := 0; i < n; i++ {
					for c := 0; c < 3; c++ {
						idx := i*f + 3 + 3*kk + 3*slot + c
						hb := (slot*n + i) * 3 + c
						if hb < len(in.DXHist) {
							ws.dScalePrev += float64(ws.dFeat[idx]) * (-float64(in.DXHist[hb]) * rmsPf / (denom * denom))
						}
					}
				}
			}
		}
	} else if in.ScalePrev != 0 {
		sp := float64(in.ScalePrev)
		for i := 0; i < n; i++ {
			for c := 0; c < 3; c++ {
				idx := i*f + 3 + 3*kk + c
				if idx < len(ws.dFeat) {
					ws.dPrevDX0[3*i+c] = ws.dFeat[idx] / float32(sp)
				}
			}
		}
		for slot := 0; slot < kk; slot++ {
			for i := 0; i < n; i++ {
				for c := 0; c < 3; c++ {
					idx := i*f + 3 + 3*kk + 3*slot + c
					hb := (slot*n + i) * 3 + c
					if idx < len(ws.dFeat) && hb < len(in.DXHist) {
						ws.dScalePrev += float64(ws.dFeat[idx]) * (-float64(in.DXHist[hb]) / (sp * sp))
					}
				}
			}
		}
	}
	accumColSum(grads.EncB1, dEncPre, n, h)
	ws.accumOuter(grads.EncW1, dEncPre, ws.feat, n, h, f)
	return nil
}

// gradNorm returns the global L2 norm over all tensors of g.
func gradNorm(g *nedo.Weights) float64 {
	var sum float64
	for _, t := range tensorRefs(g) {
		for _, v := range *t.Data {
			sum += float64(v) * float64(v)
		}
	}
	return math.Sqrt(sum)
}

// zeroWeights sets every tensor of g to zero.
func zeroWeights(g *nedo.Weights) {
	for _, t := range tensorRefs(g) {
		clear(*t.Data)
	}
}

// axpyWeights adds alpha * src to dst, tensor by tensor.
func axpyWeights(dst, src *nedo.Weights, alpha float32) {
	d, s := tensorRefs(dst), tensorRefs(src)
	for i := range d {
		dd, ss := *d[i].Data, *s[i].Data
		for j, v := range ss {
			dd[j] += alpha * v
		}
	}
}
