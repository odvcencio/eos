package nedotrain

import (
	"fmt"
	"math"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/nedo"
)

const geluSqrt2OverPi = 0.7978845608028654

// tensorRef names one of the 22 canonical NeDO tensors inside a nedo.Weights.
type tensorRef struct {
	Name       string
	Data       *[]float32
	Rows, Cols int // Cols is 0 for 1D tensors
}

// tensorRefs lists the 22 canonical tensors of w in the canonical order.
func tensorRefs(w *nedo.Weights) []tensorRef {
	h := w.Config.LatentDim
	f := w.Config.InputDim
	return []tensorRef{
		{"enc.w1", &w.EncW1, h, f}, {"enc.b1", &w.EncB1, h, 0},
		{"enc.w2", &w.EncW2, h, h}, {"enc.b2", &w.EncB2, h, 0},
		{"agg.ln.weight", &w.AggLNWeight, h, 0}, {"agg.ln.bias", &w.AggLNBias, h, 0},
		{"agg.w1", &w.AggW1, 4 * h, h}, {"agg.b1", &w.AggB1, 4 * h, 0},
		{"agg.w2", &w.AggW2, h, 4 * h}, {"agg.b2", &w.AggB2, h, 0},
		{"dir.ln.weight", &w.DirLNWeight, h, 0}, {"dir.ln.bias", &w.DirLNBias, h, 0},
		{"dir.w1", &w.DirW1, h, h}, {"dir.b1", &w.DirB1, h, 0},
		{"dir.w2", &w.DirW2, 3, h}, {"dir.b2", &w.DirB2, 3, 0},
		{"scale.ln.weight", &w.ScaleLNWeight, h, 0}, {"scale.ln.bias", &w.ScaleLNBias, h, 0},
		{"scale.w1", &w.ScaleW1, h, h}, {"scale.b1", &w.ScaleB1, h, 0},
		{"scale.w2", &w.ScaleW2, 1, h}, {"scale.b2", &w.ScaleB2, 1, 0},
	}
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
// matrices (gain 1, except agg.w2 0.5, dir.w2 0.2, scale.w2 0.05), zero
// biases, unit LayerNorm weights. This is the init of the Python NeDOv1.
func NewInitWeights(cfg nedo.Config, rng *RNG) (*nedo.Weights, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	w := NewZeroWeights(cfg)
	gain := map[string]float64{"agg.w2": 0.5, "dir.w2": 0.2, "scale.w2": 0.05}
	for _, t := range tensorRefs(w) {
		switch {
		case t.Cols > 0:
			g := 1.0
			if v, ok := gain[t.Name]; ok {
				g = v
			}
			bound := g * math.Sqrt(6/float64(t.Rows+t.Cols))
			for i := range *t.Data {
				(*t.Data)[i] = float32(rng.Uniform(-bound, bound))
			}
		case t.Name == "agg.ln.weight" || t.Name == "dir.ln.weight" || t.Name == "scale.ln.weight":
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

	encW2T, aggW1T, aggW2T, dirW1T, dirW2T []float32 // [in x out]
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
	m.encW2T = transposeInto(m.encW2T, m.W.EncW2, h, h)
	m.aggW1T = transposeInto(m.aggW1T, m.W.AggW1, 4*h, h)
	m.aggW2T = transposeInto(m.aggW2T, m.W.AggW2, h, 4*h)
	m.dirW1T = transposeInto(m.dirW1T, m.W.DirW1, h, h)
	m.dirW2T = transposeInto(m.dirW2T, m.W.DirW2, 3, h)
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
	RowPtr    []uint32 // 1-ring CSR graph
	ColIdx    []uint32
}

// Workspace holds the activations of one Forward call so Backward can reuse
// them. It is not safe for concurrent use; give each goroutine its own.
type Workspace struct {
	n int

	feat             []float32 // [N x F]
	encH, encD       []float32 // [N x H] activation and GELU derivative
	v0, v1           []float32 // [N x H]
	aggXhat, aggLN   []float32 // [N x H]
	aggInvStd        []float32 // [N]
	aggH, aggD       []float32 // [N x 4H]
	dirXhat, dirLN   []float32 // [N x H]
	dirInvStd        []float32 // [N]
	dirH, dirD       []float32 // [N x H]
	d, dx            []float32 // [N x 3]
	sXhat, sLN       []float32 // [H]
	sH, sD           []float32 // [H]
	sInvStd          float32
	lRaw, sRaw, sNew float32
	rms              float32

	// Backward scratch.
	gd         []float32 // [N x 3]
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
	ws.dA, ws.dB = grow(ws.dA, n*h), grow(ws.dB, n*h)
	ws.dWide = grow(ws.dWide, n*h4)
	ws.xT = grow(ws.xT, outerBlock*h4)
	ws.yT = grow(ws.yT, outerBlock*h4)
	ws.rowScratch = grow(ws.rowScratch, h4)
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
	f, k := cfg.InputDim, cfg.KHis
	n := len(in.GradCurr) / 3
	var sq float32
	for _, g := range in.GradCurr {
		sq += g * g
	}
	rms := float32(math.Sqrt(float64(sq/float32(3*n)))) + cfg.RMSEps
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
	l := min(max(lRaw, -cfg.MaxLogScaleDelta), cfg.MaxLogScaleDelta)
	sMin, sMax := cfg.EffectiveScaleBounds()
	ws.sRaw = scalePrev * float32(math.Exp(float64(l)))
	ws.sNew = min(max(ws.sRaw, sMin), sMax)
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

// Forward runs the NeDO v1 forward pass and keeps the activations in ws. It
// returns the candidate displacement dx [3N] (owned by ws, valid until the
// next Forward) and the new step scale. The math matches nedo.ForwardCPU.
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
	if !(in.ScalePrev > 0) || math.IsInf(float64(in.ScalePrev), 0) {
		return nil, 0, fmt.Errorf("nedotrain: ScalePrev %v must be finite and > 0", in.ScalePrev)
	}
	ws.ensure(n, h, f)

	// 1. Global gradient RMS and the [N x F] feature matrix.
	ws.rms = buildFeatures(ws.feat, in, cfg)

	// 2. Encoder MLP: F -> H -> H.
	for i := 0; i < n; i++ {
		eh := ws.encH[i*h : (i+1)*h]
		ed := ws.encD[i*h : (i+1)*h]
		backend.MatVecF32(eh, w.EncW1, ws.feat[i*f:(i+1)*f], w.EncB1, h, f)
		for j, v := range eh {
			eh[j], ed[j] = geluTanhGrad(v)
		}
		backend.MatVecF32(ws.v0[i*h:(i+1)*h], w.EncW2, eh, w.EncB2, h, h)
	}

	// 3. 1-ring mean aggregation, LayerNorm, H -> 4H -> H residual.
	mean := ws.rowScratch[:h]
	for i := 0; i < n; i++ {
		clear(mean)
		start, end := in.RowPtr[i], in.RowPtr[i+1]
		if deg := end - start; deg > 0 {
			for e := start; e < end; e++ {
				nb := ws.v0[int(in.ColIdx[e])*h : (int(in.ColIdx[e])+1)*h]
				for c, v := range nb {
					mean[c] += v
				}
			}
			inv := float32(1.0) / float32(deg)
			for c := range mean {
				mean[c] *= inv
			}
		}
		ws.aggInvStd[i] = layerNormFwd(ws.aggXhat[i*h:(i+1)*h], ws.aggLN[i*h:(i+1)*h], mean, w.AggLNWeight, w.AggLNBias, cfg.LayerNormEps)
		ah := ws.aggH[i*h4 : (i+1)*h4]
		ad := ws.aggD[i*h4 : (i+1)*h4]
		backend.MatVecF32(ah, w.AggW1, ws.aggLN[i*h:(i+1)*h], w.AggB1, h4, h)
		for j, v := range ah {
			ah[j], ad[j] = geluTanhGrad(v)
		}
		v1 := ws.v1[i*h : (i+1)*h]
		backend.MatVecF32(v1, w.AggW2, ah, w.AggB2, h, h4)
		v0 := ws.v0[i*h : (i+1)*h]
		for c := range v1 {
			v1[c] += v0[c]
		}
	}

	// 4. Direction head: LayerNorm, H -> H -> 3.
	for i := 0; i < n; i++ {
		ws.dirInvStd[i] = layerNormFwd(ws.dirXhat[i*h:(i+1)*h], ws.dirLN[i*h:(i+1)*h], ws.v1[i*h:(i+1)*h], w.DirLNWeight, w.DirLNBias, cfg.LayerNormEps)
		dh := ws.dirH[i*h : (i+1)*h]
		dd := ws.dirD[i*h : (i+1)*h]
		backend.MatVecF32(dh, w.DirW1, ws.dirLN[i*h:(i+1)*h], w.DirB1, h, h)
		for j, v := range dh {
			dh[j], dd[j] = geluTanhGrad(v)
		}
		for o := 0; o < 3; o++ {
			ws.d[3*i+o] = w.DirB2[o] + backend.DotF32(w.DirW2[o*h:(o+1)*h], dh)
		}
	}

	// 5. Global scale head on the mean latent.
	vBar := ws.rowScratch[:h]
	clear(vBar)
	for i := 0; i < n; i++ {
		for c, v := range ws.v1[i*h : (i+1)*h] {
			vBar[c] += v
		}
	}
	invN := float32(1.0) / float32(n)
	for c := range vBar {
		vBar[c] *= invN
	}
	m.scaleForward(ws, vBar, in.ScalePrev)

	// 6. dx = s_new * d.
	for i, v := range ws.d {
		ws.dx[i] = ws.sNew * v
	}
	return ws.dx, ws.sNew, nil
}

// LogScaleDelta returns the clamped log-scale increment of the last Forward.
func (ws *Workspace) LogScaleDelta(cfg nedo.Config) float32 {
	return min(max(ws.lRaw, -cfg.MaxLogScaleDelta), cfg.MaxLogScaleDelta)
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
// to all 22 tensors, for the activations of the last Forward on ws with the
// same input. upstream is dL/d(dx) [3N]; pass zeros on fixed vertices.
func (m *Model) Backward(ws *Workspace, in StepInput, upstream []float32, grads *nedo.Weights) error {
	w := m.W
	cfg := w.Config
	h, f := cfg.LatentDim, cfg.InputDim
	h4 := 4 * h
	n := ws.n
	if len(upstream) != 3*n {
		return fmt.Errorf("nedotrain: upstream length %d != 3N (%d)", len(upstream), 3*n)
	}

	// dx = s_new * d.
	var dLds float64
	for i, g := range upstream {
		dLds += float64(g) * float64(ws.d[i])
		ws.gd[i] = ws.sNew * g
	}

	dVBarCopy := m.scaleBackward(ws, dLds, n, grads)

	// Direction head: d = dirH W2^T + b2.
	dDirPre := ws.dA
	for i := 0; i < n; i++ {
		g0, g1, g2 := ws.gd[3*i], ws.gd[3*i+1], ws.gd[3*i+2]
		grads.DirB2[0] += g0
		grads.DirB2[1] += g1
		grads.DirB2[2] += g2
		row := dDirPre[i*h : (i+1)*h]
		dd := ws.dirD[i*h : (i+1)*h]
		for j := 0; j < h; j++ {
			row[j] = (g0*w.DirW2[j] + g1*w.DirW2[h+j] + g2*w.DirW2[2*h+j]) * dd[j]
		}
	}
	ws.accumOuter(grads.DirW2, ws.gd, ws.dirH, n, 3, h)
	accumColSum(grads.DirB1, dDirPre, n, h)
	ws.accumOuter(grads.DirW1, dDirPre, ws.dirLN, n, h, h)

	// dV1 = LayerNorm backward of (dDirPre W1) plus the scale-head share.
	dV1 := ws.dB
	for i := 0; i < n; i++ {
		row := dV1[i*h : (i+1)*h]
		backend.MatVecF32(row, m.dirW1T, dDirPre[i*h:(i+1)*h], nil, h, h)
		layerNormBwd(row, row, ws.dirXhat[i*h:(i+1)*h], w.DirLNWeight, ws.dirInvStd[i], grads.DirLNWeight, grads.DirLNBias)
		for c := range row {
			row[c] += dVBarCopy[c]
		}
	}

	// Aggregation residual: v1 = v0 + aggH W2^T + b2.
	accumColSum(grads.AggB2, dV1, n, h)
	ws.accumOuter(grads.AggW2, dV1, ws.aggH, n, h, h4)
	dAggPre := ws.dWide
	for i := 0; i < n; i++ {
		row := dAggPre[i*h4 : (i+1)*h4]
		backend.MatVecF32(row, m.aggW2T, dV1[i*h:(i+1)*h], nil, h4, h)
		ad := ws.aggD[i*h4 : (i+1)*h4]
		for j := range row {
			row[j] *= ad[j]
		}
	}
	accumColSum(grads.AggB1, dAggPre, n, h4)
	ws.accumOuter(grads.AggW1, dAggPre, ws.aggLN, n, h4, h)

	// dV0 starts as the residual share dV1, then receives the scattered
	// LayerNorm backward of the neighbour mean.
	dV0 := dV1 // reuse: dV1 is not read again below
	dM := ws.dA
	for i := 0; i < n; i++ {
		row := dM[i*h : (i+1)*h]
		backend.MatVecF32(row, m.aggW1T, dAggPre[i*h4:(i+1)*h4], nil, h, h4)
		layerNormBwd(row, row, ws.aggXhat[i*h:(i+1)*h], w.AggLNWeight, ws.aggInvStd[i], grads.AggLNWeight, grads.AggLNBias)
	}
	for i := 0; i < n; i++ {
		start, end := in.RowPtr[i], in.RowPtr[i+1]
		deg := end - start
		if deg == 0 {
			continue
		}
		inv := float32(1.0) / float32(deg)
		row := dM[i*h : (i+1)*h]
		for e := start; e < end; e++ {
			dst := dV0[int(in.ColIdx[e])*h : (int(in.ColIdx[e])+1)*h]
			for c, v := range row {
				dst[c] += inv * v
			}
		}
	}

	// Encoder: v0 = encH W2^T + b2, encH = gelu(F W1^T + b1).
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
