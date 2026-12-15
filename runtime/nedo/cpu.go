package nedo

import (
	"encoding/json"
	"fmt"
	"math"
	"os"

	"m31labs.dev/eos/internal/affine8"
)

const geluSqrt2OverPi float32 = 0.7978845608

// HistoryState stores the per-vertex optimizer history ring and scalar step
// scale s carried across NeDO iterations.
//
// Memory layout matches the GPU resident buffers:
//   - GradHist: [KHis, NumVerts, 3], slot h (0 = most recent) at [h*3*N : (h+1)*3*N]
//   - DXHist:   [KHis, NumVerts, 3], slot h (0 = most recent) at [h*3*N : (h+1)*3*N]
type HistoryState struct {
	NumVerts int
	KHis     int
	GradHist []float32
	DXHist   []float32
	DiagH    []float32
	Scale    float32
	ScaleMin float32
	ScaleMax float32
	RMSEps   float32
}

// ForwardResult holds the outputs of one deterministic NeDO v1 forward pass.
type ForwardResult struct {
	DXPred        []float32
	ScaleNew      float32
	RMS           float32
	LogScaleDelta float32
}

// GoldenVector is a serializable JSON fixture for cross-runtime parity testing
// between the Colab PyTorch trainer, Eos CPU, and Eos WebGPU.
type GoldenVector struct {
	Config         *Config   `json:"config,omitempty"`
	NumVerts       int       `json:"num_verts"`
	GradCurr       []float32 `json:"grad_curr"`
	GradHist       []float32 `json:"grad_hist"`
	DXHist         []float32 `json:"dx_hist"`
	DiagH          []float32 `json:"diag_h,omitempty"`
	ScalePrev      float32   `json:"scale_prev"`
	CSRRowPtr      []uint32  `json:"csr_row_ptr"`
	CSRColIdx      []uint32  `json:"csr_col_idx"`
	ExpectedDXPred []float32 `json:"expected_dx_pred"`
	ExpectedScale  float32   `json:"expected_scale"`
	ExpectedRMS    *float32  `json:"expected_rms,omitempty"`
}

// GoldenReport summarizes the numerical deviation against a GoldenVector.
type GoldenReport struct {
	MaxAbsDiffDX float32 `json:"max_abs_diff_dx"`
	MaxRelDiffDX float32 `json:"max_rel_diff_dx"`
	ScaleDiff    float32 `json:"scale_diff"`
	RMSDiff      float32 `json:"rms_diff"`
	Tolerance    float32 `json:"tolerance"`
	Passed       bool    `json:"passed"`
}

// NewHistoryState allocates an initial zero-history NeDO optimizer state for
// numVerts vertices with Scale initialized to cfg.ScaleInit.
func NewHistoryState(numVerts int, cfg Config) (*HistoryState, error) {
	if numVerts <= 0 {
		return nil, fmt.Errorf("nedo: numVerts must be positive, got %d", numVerts)
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	sMin, sMax := cfg.EffectiveScaleBounds()
	histLen := cfg.KHis * 3 * numVerts
	return &HistoryState{
		NumVerts: numVerts,
		KHis:     cfg.KHis,
		GradHist: make([]float32, histLen),
		DXHist:   make([]float32, histLen),
		Scale:    cfg.ScaleInit,
		ScaleMin: sMin,
		ScaleMax: sMax,
		RMSEps:   cfg.RMSEps,
	}, nil
}

// Reset clears the gradient and displacement histories and restores Scale = cfg.ScaleInit.
func (s *HistoryState) Reset(cfg Config) {
	if s == nil {
		return
	}
	clear(s.GradHist)
	clear(s.DXHist)
	s.Scale = cfg.ScaleInit
	s.ScaleMin, s.ScaleMax = cfg.EffectiveScaleBounds()
	s.RMSEps = cfg.RMSEps
}

// UpdateAfterTruncation applies Displacement Adaptive Truncation (DAT) scale
// correction and shifts (gradCurr, dxActual) into slot 0 of the history buffers:
//
//	s <- s * clip(||dxActual|| / (||dxPred|| + eps), 0.1, 1.0)
func (s *HistoryState) UpdateAfterTruncation(gradCurr, dxPred, dxActual []float32) error {
	if s == nil {
		return fmt.Errorf("nedo: nil HistoryState")
	}
	wantLen := 3 * s.NumVerts
	if len(gradCurr) != wantLen {
		return fmt.Errorf("nedo: gradCurr len %d != 3*numVerts (%d)", len(gradCurr), wantLen)
	}
	if len(dxPred) != wantLen {
		return fmt.Errorf("nedo: dxPred len %d != 3*numVerts (%d)", len(dxPred), wantLen)
	}
	if len(dxActual) != wantLen {
		return fmt.Errorf("nedo: dxActual len %d != 3*numVerts (%d)", len(dxActual), wantLen)
	}

	var predSq, actualSq float64
	for i := 0; i < wantLen; i++ {
		p := float64(dxPred[i])
		a := float64(dxActual[i])
		predSq += p * p
		actualSq += a * a
	}
	eps := s.RMSEps
	if eps <= 0 {
		eps = DefaultRMSEps
	}
	normPred := float32(math.Sqrt(predSq))
	normActual := float32(math.Sqrt(actualSq))
	ratio := float32(1.0)
	if normPred > eps {
		ratio = clampF32(normActual/(normPred+eps), DATClipMin, DATClipMax)
	}

	sMin, sMax := s.ScaleMin, s.ScaleMax
	if sMin <= 0 {
		sMin = DefaultScaleMin
	}
	if sMax <= sMin {
		sMax = DefaultScaleMax
	}
	s.Scale = clampF32(s.Scale*ratio, sMin, sMax)

	if s.KHis > 0 {
		for h := s.KHis - 1; h >= 1; h-- {
			dstOff := h * wantLen
			srcOff := (h - 1) * wantLen
			copy(s.GradHist[dstOff:dstOff+wantLen], s.GradHist[srcOff:srcOff+wantLen])
			copy(s.DXHist[dstOff:dstOff+wantLen], s.DXHist[srcOff:srcOff+wantLen])
		}
		copy(s.GradHist[:wantLen], gradCurr)
		copy(s.DXHist[:wantLen], dxActual)
	}
	return nil
}

// StepCPU runs one deterministic FP32 NeDO v1 step using state, updates
// state.Scale to s_new, and returns the candidate displacement dxPred [3*N].
// Call state.UpdateAfterTruncation(gradCurr, dxPred, dxActual) after line
// search / CCD truncation to apply DAT scale correction and advance history.
func (w *Weights) StepCPU(state *HistoryState, gradCurr []float32, csrRowPtr, csrColIdx []uint32) ([]float32, error) {
	if state == nil {
		return nil, fmt.Errorf("nedo: nil HistoryState")
	}
	if state.KHis != w.Config.KHis {
		return nil, fmt.Errorf("nedo: state.KHis (%d) != weights.Config.KHis (%d)", state.KHis, w.Config.KHis)
	}
	res, err := w.ForwardCPUWithDiagH(gradCurr, state.GradHist, state.DXHist, state.Scale, csrRowPtr, csrColIdx, state.DiagH)
	if err != nil {
		return nil, err
	}
	state.Scale = res.ScaleNew
	return res.DXPred, nil
}

// ForwardCPU executes a pure, non-mutating FP32 NeDO v1 forward pass matching
// the canonical architecture and WebGPU compute shaders. The returned
// DXPred is freshly allocated and owned by the caller.
func (w *Weights) ForwardCPU(gradCurr, gradHist, dxHist []float32, scalePrev float32, csrRowPtr, csrColIdx []uint32) (ForwardResult, error) {
	return w.ForwardCPUWithDiagH(gradCurr, gradHist, dxHist, scalePrev, csrRowPtr, csrColIdx, nil)
}

// Runs forward with diagonal curvature.
func (w *Weights) ForwardCPUWithDiagH(gradCurr, gradHist, dxHist []float32, scalePrev float32, csrRowPtr, csrColIdx []uint32, diagH []float32) (ForwardResult, error) {
	// dst length is validated exactly in forwardCPUInto; allocate 3*N when
	// gradCurr has a plausible length, otherwise let it report the error.
	dst := make([]float32, len(gradCurr))
	var ws CPUWorkspace
	return w.forwardCPUInto(dst, gradCurr, gradHist, dxHist, scalePrev, csrRowPtr, csrColIdx, diagH, &ws)
}

// StepCPUInto writes 3*state.NumVerts displacements into dst and updates
// state.Scale like StepCPU. The destination must not overlap the inputs.
// Reuse a CPUWorkspace across steps to avoid allocating temporary tensors.
func (w *Weights) StepCPUInto(dst []float32, ws *CPUWorkspace, state *HistoryState, gradCurr []float32, csrRowPtr, csrColIdx []uint32) error {
	if w == nil {
		return fmt.Errorf("nedo: nil weights")
	}
	if state == nil {
		return fmt.Errorf("nedo: nil HistoryState")
	}
	if state.KHis != w.Config.KHis {
		return fmt.Errorf("nedo: state.KHis (%d) != weights.Config.KHis (%d)", state.KHis, w.Config.KHis)
	}
	res, err := w.forwardCPUInto(dst, gradCurr, state.GradHist, state.DXHist, state.Scale, csrRowPtr, csrColIdx, state.DiagH, ws)
	if err != nil {
		return err
	}
	state.Scale = res.ScaleNew
	return nil
}

// CPUWorkspace holds temporary tensors for one CPU inference at a time.
// Its zero value is ready for use. Give concurrent solves separate workspaces.
type CPUWorkspace struct {
	v0, v1                    []float32
	feat, encHidden           []float32
	aggMean, aggLN, aggHidden []float32
	aggBatch, aggWide         []float32
	dirLN, dirHidden          []float32
	vBar, vBarLN              []float32
	pCurr                     []float32
	logDiag                   []float32
	sqrtDiag                  []float32
}

func (ws *CPUWorkspace) ensure(n, h, f, aggIn int) {
	if len(ws.v0) == n*h && len(ws.v1) == n*h && len(ws.feat) == f &&
		len(ws.encHidden) == h && len(ws.aggMean) == aggIn && len(ws.aggLN) == aggIn &&
		len(ws.aggHidden) == 4*h && len(ws.dirLN) == h && len(ws.dirHidden) == h &&
		len(ws.vBar) == h && len(ws.vBarLN) == h && len(ws.pCurr) == 3*n &&
		len(ws.logDiag) == n && len(ws.sqrtDiag) == n {
		return
	}
	ws.v0 = make([]float32, n*h)
	ws.v1 = make([]float32, n*h)
	ws.feat = make([]float32, f)
	ws.encHidden = make([]float32, h)
	ws.aggMean = make([]float32, aggIn)
	ws.aggLN = make([]float32, aggIn)
	ws.aggHidden = make([]float32, 4*h)
	if n >= 8 && affine8.Available() {
		ws.aggBatch = make([]float32, 8*aggIn)
		ws.aggWide = make([]float32, 8*4*h)
	} else {
		ws.aggBatch, ws.aggWide = nil, nil
	}
	ws.dirLN = make([]float32, h)
	ws.dirHidden = make([]float32, h)
	ws.vBar = make([]float32, h)
	ws.vBarLN = make([]float32, h)
	ws.pCurr = make([]float32, 3*n)
	ws.logDiag = make([]float32, n)
	ws.sqrtDiag = make([]float32, n)
}

// affine evaluates one row-major layer. Independent output accumulators let
// the CPU overlap multiply-adds without changing any row's reduction order.
// The sim owns all outputs, so weights, input and destination never alias.
func affine(dst, weights, bias, input []float32) {
	width := len(input)
	for len(dst) >= 4 {
		a, b, c, d := bias[0], bias[1], bias[2], bias[3]
		r0, r1 := weights[:width], weights[width:2*width]
		r2, r3 := weights[2*width:3*width], weights[3*width:4*width]
		for k, x := range input {
			a += r0[k] * x
			b += r1[k] * x
			c += r2[k] * x
			d += r3[k] * x
		}
		dst[0], dst[1], dst[2], dst[3] = a, b, c, d
		dst, bias, weights = dst[4:], bias[4:], weights[4*width:]
	}
	for i := range dst {
		acc := bias[i]
		for k, x := range input {
			acc += weights[k] * x
		}
		dst[i] = acc
		weights = weights[width:]
	}
}

func affineGELU(dst, weights, bias, input []float32) {
	affine(dst, weights, bias, input)
	for i, x := range dst {
		dst[i] = geluTanh(x)
	}
}

// forwardCPUInto is the shared exact implementation behind ForwardCPU and
// the sim's zero-allocation inference path. It writes the candidate
// displacement directly into dst (len must be 3*N) and returns a
// ForwardResult whose DXPred aliases dst; callers needing ownership must
// pass a freshly allocated dst (ForwardCPU does).
func (w *Weights) forwardCPUInto(dst, gradCurr, gradHist, dxHist []float32, scalePrev float32, csrRowPtr, csrColIdx []uint32, diagH []float32, ws *CPUWorkspace) (ForwardResult, error) {
	if err := w.Validate(); err != nil {
		return ForwardResult{}, err
	}
	if len(gradCurr) == 0 || len(gradCurr)%3 != 0 {
		return ForwardResult{}, fmt.Errorf("nedo: gradCurr length %d must be a positive multiple of 3", len(gradCurr))
	}
	n := len(gradCurr) / 3
	cfg := w.Config
	h := cfg.LatentDim
	f := cfg.InputDim
	kHis := cfg.KHis
	if len(diagH) != 0 && len(diagH) != n {
		return ForwardResult{}, fmt.Errorf("nedo: diagH len %d != 0 and != N (%d)", len(diagH), n)
	}
	hasDiag := len(diagH) == n

	wantHistLen := kHis * 3 * n
	if len(gradHist) != wantHistLen {
		return ForwardResult{}, fmt.Errorf("nedo: gradHist len %d != %d (KHis*3*N)", len(gradHist), wantHistLen)
	}
	if len(dxHist) != wantHistLen {
		return ForwardResult{}, fmt.Errorf("nedo: dxHist len %d != %d (KHis*3*N)", len(dxHist), wantHistLen)
	}
	if !isFinitePositive(scalePrev) {
		return ForwardResult{}, fmt.Errorf("nedo: scalePrev %v must be finite and > 0", scalePrev)
	}
	if len(csrRowPtr) != n+1 {
		return ForwardResult{}, fmt.Errorf("nedo: csrRowPtr len %d != N+1 (%d)", len(csrRowPtr), n+1)
	}
	for i := 0; i < n; i++ {
		if csrRowPtr[i] > csrRowPtr[i+1] {
			return ForwardResult{}, fmt.Errorf("nedo: csrRowPtr not monotonic at vertex %d (%d > %d)", i, csrRowPtr[i], csrRowPtr[i+1])
		}
	}
	if int(csrRowPtr[n]) > len(csrColIdx) {
		return ForwardResult{}, fmt.Errorf("nedo: csrRowPtr[%d] (%d) exceeds csrColIdx len (%d)", n, csrRowPtr[n], len(csrColIdx))
	}
	for e := uint32(0); e < csrRowPtr[n]; e++ {
		if int(csrColIdx[e]) >= n {
			return ForwardResult{}, fmt.Errorf("nedo: csrColIdx[%d] (%d) out of range [0, %d)", e, csrColIdx[e], n)
		}
	}

	if len(dst) != 3*n {
		return ForwardResult{}, fmt.Errorf("nedo: dst len %d != 3*N (%d)", len(dst), 3*n)
	}
	if ws == nil {
		ws = &CPUWorkspace{}
	}
	ws.ensure(n, h, f, cfg.AggInputDim())

	// Stage 1: Global gradient RMS = sqrt((1 / (3*N)) * sum g_curr^2) + rms_eps
	var sqSum float32
	for _, g := range gradCurr {
		sqSum += g * g
	}
	rms := float32(math.Sqrt(float64(sqSum/float32(3*n)))) + cfg.RMSEps
	// v4 curvature preconditioning: p = g / h, rms_p from p. RMS sums use
	// float64 accumulation on this path for scale robustness; the legacy
	// float32 sum above is preserved bit-for-bit when curvature is off.
	rmsP := rms
	meanLogH := float32(0)
	if cfg.CurvaturePrecond || cfg.EdgeWeightAgg || cfg.ResidualSkip {
		var sqP64 float64
		var logSum64 float64
		for i := 0; i < n; i++ {
			hi := float32(1.0)
			if hasDiag {
				hi = diagH[i]
				if hi < 1e-8 {
					hi = 1e-8
				}
			}
			if cfg.EdgeWeightAgg {
				ws.sqrtDiag[i] = float32(math.Sqrt(float64(hi)))
			}
			if cfg.CurvaturePrecond {
				lg := float32(math.Log(float64(hi)))
				ws.logDiag[i] = lg
				logSum64 += float64(lg)
				for c := 0; c < 3; c++ {
					p := gradCurr[3*i+c] / hi
					ws.pCurr[3*i+c] = p
					sqP64 += float64(p) * float64(p)
				}
			} else if cfg.ResidualSkip {
				ws.logDiag[i] = 0
				copy(ws.pCurr[3*i:3*i+3], gradCurr[3*i:3*i+3])
			}
		}
		if cfg.CurvaturePrecond {
			meanLogH = float32(logSum64 / float64(n))
			var sqG64 float64
			for _, g := range gradCurr {
				sqG64 += float64(g) * float64(g)
			}
			rms = float32(math.Sqrt(sqG64/float64(3*n))) + cfg.RMSEps
			rmsP = float32(math.Sqrt(sqP64/float64(3*n))) + cfg.RMSEps
		}
	}

	// Stage 2: Per-vertex input packing + Encoder MLP (F -> H -> H) -> v0 [N, H]
	v0 := ws.v0
	feat := ws.feat
	encHidden := ws.encHidden
	for i := 0; i < n; i++ {
		base3 := 3 * i
		if cfg.CurvaturePrecond {
			hi := float32(1.0)
			if hasDiag {
				hi = diagH[i]
				if hi < 1e-8 {
					hi = 1e-8
				}
			}
			feat[0] = ws.pCurr[base3+0] / rmsP
			feat[1] = ws.pCurr[base3+1] / rmsP
			feat[2] = ws.pCurr[base3+2] / rmsP
			scalePrevNorm := scalePrev*rmsP + cfg.RMSEps
			for slot := 0; slot < kHis; slot++ {
				hBase := (slot*n + i) * 3
				gOff := 3 + 3*slot
				feat[gOff+0] = (gradHist[hBase+0] / hi) / rmsP
				feat[gOff+1] = (gradHist[hBase+1] / hi) / rmsP
				feat[gOff+2] = (gradHist[hBase+2] / hi) / rmsP
				dxOff := 3 + 3*kHis + 3*slot
				feat[dxOff+0] = dxHist[hBase+0] / scalePrevNorm
				feat[dxOff+1] = dxHist[hBase+1] / scalePrevNorm
				feat[dxOff+2] = dxHist[hBase+2] / scalePrevNorm
			}
			extraOff := 3 + 6*kHis
			feat[extraOff+0] = gradCurr[base3+0] / rms
			feat[extraOff+1] = gradCurr[base3+1] / rms
			feat[extraOff+2] = gradCurr[base3+2] / rms
			feat[extraOff+3] = clampF32(ws.logDiag[i]-meanLogH, -8, 8) / 4.0
		} else {
			feat[0] = gradCurr[base3+0] / rms
			feat[1] = gradCurr[base3+1] / rms
			feat[2] = gradCurr[base3+2] / rms
			for slot := 0; slot < kHis; slot++ {
				hBase := (slot*n + i) * 3
				gOff := 3 + 3*slot
				feat[gOff+0] = gradHist[hBase+0] / rms
				feat[gOff+1] = gradHist[hBase+1] / rms
				feat[gOff+2] = gradHist[hBase+2] / rms
				dxOff := 3 + 3*kHis + 3*slot
				feat[dxOff+0] = dxHist[hBase+0] / scalePrev
				feat[dxOff+1] = dxHist[hBase+1] / scalePrev
				feat[dxOff+2] = dxHist[hBase+2] / scalePrev
			}
		}

		affineGELU(encHidden, w.EncW1, w.EncB1, feat)
		affine(v0[i*h:(i+1)*h], w.EncW2, w.EncB2, encHidden)
	}

	// Stage 3: aggregation layers with residual connections.
	vCur := ws.v0
	vNext := ws.v1
	aggMean := ws.aggMean
	aggLN := ws.aggLN
	aggHidden := ws.aggHidden
	batched := 0
	if len(ws.aggBatch) != 0 {
		batched = n &^ 7
	}
	for l := 0; l < cfg.EffectiveAggLayers(); l++ {
		lnW, lnB, aggW1, aggB1, aggW2, aggB2 := w.AggLayerPtrs(l)
		if cfg.GlobalContext {
			clear(ws.vBar)
			for i := 0; i < n; i++ {
				base := i * h
				for c := 0; c < h; c++ {
					ws.vBar[c] += vCur[base+c]
				}
			}
			invN := float32(1.0) / float32(n)
			for c := 0; c < h; c++ {
				ws.vBar[c] *= invN
			}
		}
		for i := 0; i < n; i++ {
			clear(aggMean)
			start := csrRowPtr[i]
			end := csrRowPtr[i+1]
			deg := end - start
			if cfg.EdgeWeightAgg {
				if deg > 0 {
					var wSum float32
					for e := start; e < end; e++ {
						j := int(csrColIdx[e])
						wgt := ws.sqrtDiag[j]
						wSum += wgt
						nbBase := j * h
						for c := 0; c < h; c++ {
							aggMean[c] += wgt * vCur[nbBase+c]
						}
					}
					if wSum > 0 {
						invW := float32(1.0) / wSum
						for c := 0; c < h; c++ {
							aggMean[c] *= invW
						}
					} else {
						copy(aggMean[0:h], vCur[i*h:(i+1)*h])
					}
				} else {
					copy(aggMean[0:h], vCur[i*h:(i+1)*h])
				}
			} else if deg > 0 {
				for e := start; e < end; e++ {
					nbBase := int(csrColIdx[e]) * h
					for c := 0; c < h; c++ {
						aggMean[c] += vCur[nbBase+c]
					}
				}
				invDeg := float32(1.0) / float32(deg)
				for c := 0; c < h; c++ {
					aggMean[c] *= invDeg
				}
			}
			if cfg.LaplacianAgg {
				for c := 0; c < h; c++ {
					aggMean[h+c] = vCur[i*h+c] - aggMean[c]
				}
			}
			if cfg.GlobalContext {
				globOff := h
				if cfg.LaplacianAgg {
					globOff = 2 * h
				}
				copy(aggMean[globOff:globOff+h], ws.vBar)
			}
			layerNorm(aggLN, aggMean, *lnW, *lnB, cfg.LayerNormEps)
			if i < batched {
				// Graph reads all come from vCur, so each lane can advance a
				// different vertex without changing any neighbor reduction.
				lane := i & 7
				for j, x := range aggLN {
					ws.aggBatch[8*j+lane] = x
				}
				if lane == 7 {
					affine8.Apply(ws.aggWide, *aggW1, *aggB1, ws.aggBatch)
					for j, x := range ws.aggWide {
						ws.aggWide[j] = geluTanh(x)
					}
					rows := ws.aggBatch[:8*h]
					affine8.Apply(rows, *aggW2, *aggB2, ws.aggWide)
					for k := range 8 {
						base := (i - 7 + k) * h
						for j := range h {
							vNext[base+j] = vCur[base+j] + rows[8*j+k]
						}
					}
				}
				continue
			}
			affineGELU(aggHidden, *aggW1, *aggB1, aggLN)
			row := vNext[i*h : (i+1)*h]
			affine(row, *aggW2, *aggB2, aggHidden)
			for j := range row {
				row[j] = vCur[i*h+j] + row[j]
			}
		}
		vCur, vNext = vNext, vCur
	}

	// Scale head: mean of vCur, LayerNorm, (H -> H -> 1), clamp & exp.
	// Computed before direction head so per-vertex local scale reported
	// below can use the global scale; the heads share no mutable state.
	vBar := ws.vBar
	clear(vBar)
	for i := 0; i < n; i++ {
		vBase := i * h
		for c := 0; c < h; c++ {
			vBar[c] += vCur[vBase+c]
		}
	}
	invN := float32(1.0) / float32(n)
	for c := 0; c < h; c++ {
		vBar[c] *= invN
	}
	vBarLN := ws.vBarLN
	layerNorm(vBarLN, vBar, w.ScaleLNWeight, w.ScaleLNBias, cfg.LayerNormEps)
	rawL := w.ScaleB2[0]
	for j := 0; j < h; j++ {
		acc := w.ScaleB1[j]
		row := j * h
		for k := 0; k < h; k++ {
			acc += w.ScaleW1[row+k] * vBarLN[k]
		}
		rawL += w.ScaleW2[j] * geluTanh(acc)
	}
	logDelta := clampF32(rawL, -cfg.MaxLogScaleDelta, cfg.MaxLogScaleDelta)
	sMin, sMax := cfg.EffectiveScaleBounds()
	sNew := clampF32(scalePrev*float32(math.Exp(float64(logDelta))), sMin, sMax)

	// Direction head: LayerNorm + (H -> H -> dirOutDim) reading vCur.
	// Without local scale, output aliases dst and is scaled in place below.
	dirOut := dst
	dirOutDim := cfg.DirOutDim()
	dirLN := ws.dirLN
	dirHidden := ws.dirHidden
	for i := 0; i < n; i++ {
		vBase := i * h
		layerNorm(dirLN, vCur[vBase:vBase+h], w.DirLNWeight, w.DirLNBias, cfg.LayerNormEps)
		affineGELU(dirHidden, w.DirW1, w.DirB1, dirLN)
		outBase := 3 * i
		if cfg.LocalScale {
			var raw [5]float32
			for o := 0; o < dirOutDim; o++ {
				acc := w.DirB2[o]
				row := o * h
				for j := 0; j < h; j++ {
					acc += w.DirW2[row+j] * dirHidden[j]
				}
				raw[o] = acc
			}
			a := clampF32(raw[3], -cfg.EffectiveLocalScaleMax(), cfg.EffectiveLocalScaleMax())
			effScale := sNew * float32(math.Exp(float64(a)))
			if cfg.ResidualSkip {
				r4 := clampF32(raw[4], -12, 12)
				alpha := float32(0.5) / (1.0 + float32(math.Exp(float64(-r4))))
				for o := 0; o < 3; o++ {
					dst[outBase+o] = effScale*rmsP*raw[o] - alpha*ws.pCurr[outBase+o]
				}
			} else {
				for o := 0; o < 3; o++ {
					dst[outBase+o] = effScale * raw[o]
				}
			}
		} else {
			for o := 0; o < dirOutDim; o++ {
				acc := w.DirB2[o]
				row := o * h
				for j := 0; j < h; j++ {
					acc += w.DirW2[row+j] * dirHidden[j]
				}
				dirOut[outBase+o] = acc
			}
		}
	}

	if !cfg.LocalScale {
		for i, d := range dirOut {
			dst[i] = sNew * d
		}
	}

	return ForwardResult{
		DXPred:        dst,
		ScaleNew:      sNew,
		RMS:           rms,
		LogScaleDelta: logDelta,
	}, nil
}

// BuildGoldenVector runs ForwardCPU and packages inputs + expected outputs as a GoldenVector.
func (w *Weights) BuildGoldenVector(gradCurr, gradHist, dxHist []float32, scalePrev float32, csrRowPtr, csrColIdx []uint32) (GoldenVector, error) {
	return w.BuildGoldenVectorWithDiagH(gradCurr, gradHist, dxHist, scalePrev, csrRowPtr, csrColIdx, nil)
}

// Builds golden vector with curvature.
func (w *Weights) BuildGoldenVectorWithDiagH(gradCurr, gradHist, dxHist []float32, scalePrev float32, csrRowPtr, csrColIdx []uint32, diagH []float32) (GoldenVector, error) {
	res, err := w.ForwardCPUWithDiagH(gradCurr, gradHist, dxHist, scalePrev, csrRowPtr, csrColIdx, diagH)
	if err != nil {
		return GoldenVector{}, err
	}
	cfg := w.Config
	rms := res.RMS
	return GoldenVector{
		Config:         &cfg,
		NumVerts:       len(gradCurr) / 3,
		GradCurr:       append([]float32(nil), gradCurr...),
		GradHist:       append([]float32(nil), gradHist...),
		DXHist:         append([]float32(nil), dxHist...),
		DiagH:          append([]float32(nil), diagH...),
		ScalePrev:      scalePrev,
		CSRRowPtr:      append([]uint32(nil), csrRowPtr...),
		CSRColIdx:      append([]uint32(nil), csrColIdx...),
		ExpectedDXPred: res.DXPred,
		ExpectedScale:  res.ScaleNew,
		ExpectedRMS:    &rms,
	}, nil
}

// VerifyGoldenVector executes ForwardCPU against g and checks outputs within tol.
func (w *Weights) VerifyGoldenVector(g GoldenVector, tol float32) (GoldenReport, error) {
	if tol <= 0 {
		return GoldenReport{}, fmt.Errorf("nedo: tolerance must be positive, got %v", tol)
	}
	if g.NumVerts <= 0 {
		return GoldenReport{}, fmt.Errorf("nedo: golden num_verts must be positive, got %d", g.NumVerts)
	}
	if len(g.ExpectedDXPred) != 3*g.NumVerts {
		return GoldenReport{}, fmt.Errorf("nedo: golden expected_dx_pred len %d != %d", len(g.ExpectedDXPred), 3*g.NumVerts)
	}
	res, err := w.ForwardCPUWithDiagH(g.GradCurr, g.GradHist, g.DXHist, g.ScalePrev, g.CSRRowPtr, g.CSRColIdx, g.DiagH)
	if err != nil {
		return GoldenReport{}, err
	}
	var maxAbs, maxRel float32
	for i, want := range g.ExpectedDXPred {
		got := res.DXPred[i]
		diff := float32(math.Abs(float64(got - want)))
		if diff > maxAbs {
			maxAbs = diff
		}
		denom := float32(math.Max(math.Abs(float64(want)), 1e-6))
		if rel := diff / denom; rel > maxRel {
			maxRel = rel
		}
	}
	scaleDiff := float32(math.Abs(float64(res.ScaleNew - g.ExpectedScale)))
	var rmsDiff float32
	if g.ExpectedRMS != nil {
		rmsDiff = float32(math.Abs(float64(res.RMS - *g.ExpectedRMS)))
	}
	passed := maxAbs <= tol && scaleDiff <= tol && (g.ExpectedRMS == nil || rmsDiff <= tol)
	rep := GoldenReport{
		MaxAbsDiffDX: maxAbs,
		MaxRelDiffDX: maxRel,
		ScaleDiff:    scaleDiff,
		RMSDiff:      rmsDiff,
		Tolerance:    tol,
		Passed:       passed,
	}
	if !passed {
		return rep, fmt.Errorf("nedo: golden parity failed (max_abs_dx=%g, scale_diff=%g, rms_diff=%g, tol=%g)", maxAbs, scaleDiff, rmsDiff, tol)
	}
	return rep, nil
}

// LoadGoldenVector reads a GoldenVector JSON fixture from disk.
func LoadGoldenVector(path string) (GoldenVector, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return GoldenVector{}, fmt.Errorf("read golden vector %s: %w", path, err)
	}
	var g GoldenVector
	if err := json.Unmarshal(data, &g); err != nil {
		return GoldenVector{}, fmt.Errorf("parse golden vector %s: %w", path, err)
	}
	return g, nil
}

// SaveGoldenVector writes a GoldenVector JSON fixture to disk.
func SaveGoldenVector(path string, g GoldenVector) error {
	data, err := json.MarshalIndent(g, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}

func geluTanh(x float32) float32 {
	x3 := x * x * x
	inner := geluSqrt2OverPi * (x + 0.044715*x3)
	return 0.5 * x * (1.0 + float32(math.Tanh(float64(inner))))
}

func layerNorm(dst, src, weight, bias []float32, eps float32) {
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
		dst[i] = (v-mean)*invStd*weight[i] + bias[i]
	}
}

func clampF32(v, lo, hi float32) float32 {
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
