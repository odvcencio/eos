package nedotrain

import (
	"fmt"
	"math"
	"sync"
	"sync/atomic"

	"m31labs.dev/eos/runtime/nedo"
)

// TrunkEngine runs the NeDO v1 trunk (encoder, 1-ring aggregation, direction
// head) forward and backward for a batch of meshes on an accelerator. The
// Eos CUDA backend implements it (cuda.NeDOTrainEngine). The scale head, the
// cloth physics and the optimizer stay on the CPU.
//
// A batch is the vertices of all its meshes, concatenated. Mesh s owns rows
// [segStart[s], segStart[s+1]). rowPtr and colIdx are the CSR 1-ring graph of
// the concatenated batch with global row indices. The graph must be
// symmetric (BuildCSR graphs are): engines may compute the transpose of the
// neighbour mean from each row's own neighbour list.
type TrunkEngine interface {
	// Name identifies the engine in logs and reports, for example "eos-cuda".
	Name() string
	// SetWeights uploads the trunk tensors in canonical order.
	SetWeights(tensors [][]float32) error
	// Forward writes the unscaled direction d [M x DirOutDim] and the per-mesh
	// column sums of the latent, vSum [B x H].
	Forward(features []float32, segStart, rowPtr, colIdx []int32, d, vSum []float32) error
	// Backward takes dL/dd [M x DirOutDim] and the per-mesh latent gradient from the
	// scale head, dVBar [B x H], and writes one trunk gradient block per
	// mesh, grads [B x trunk parameters].
	Backward(gd, dVBar, grads []float32) error
	Close() error
}

// diagHSetter is an optional trunk extension for edge-weighted aggregation.
type diagHSetter interface {
	SetDiagH([]float32) error
}

// trunkTensorCount returns the number of leading tensors of tensorRefs
// that belong to the trunk; the remaining six are the scale head.
func trunkTensorCount(cfg nedo.Config) int { return len(tensorRefs(NewZeroWeights(cfg))) - 6 }

// trunkTensors returns the trunk tensors of w in canonical order.
func trunkTensors(w *nedo.Weights) [][]float32 {
	refs := tensorRefs(w)[:trunkTensorCount(w.Config)]
	out := make([][]float32, len(refs))
	for i, t := range refs {
		out[i] = *t.Data
	}
	return out
}

// trunkBatch holds the host buffers of the accelerated path. They grow to the
// largest batch seen and are reused.
type trunkBatch struct {
	params   int // trunk parameters per mesh
	feat     []float32
	segStart []int32
	nnzStart []int32
	rowPtr   []int32
	colIdx   []int32
	d, gd    []float32
	vSum     []float32
	dVBar    []float32
	grads    []float32
	scale    []Workspace // scale-head activations, one per batch slot
	inputs   []StepInput
	unrollSteps int
	diagH    []float32
	auxG0    [][]float32
	auxDX1   [][]float32
	auxX1    [][]float64
	auxG1    [][]float64
	auxS1    []float32
	auxDiag  [][]float32
	auxGH    [][]float32
	auxDXH   [][]float32
}

func newTrunkBatch(cfg nedo.Config, batch int) *trunkBatch {
	tb := &trunkBatch{scale: make([]Workspace, batch), inputs: make([]StepInput, batch)}
	for _, t := range tensorRefs(NewZeroWeights(cfg))[:trunkTensorCount(cfg)] {
		tb.params += t.elements()
	}
	return tb
}

func growI32(buf []int32, n int) []int32 {
	if cap(buf) < n {
		return make([]int32, n)
	}
	return buf[:n]
}

// parallelFor runs fn(0..n-1) on up to workers goroutines.
func parallelFor(n, workers int, fn func(i int)) {
	workers = max(1, min(workers, n))
	if workers == 1 {
		for i := 0; i < n; i++ {
			fn(i)
		}
		return
	}
	var next atomic.Int64
	var wg sync.WaitGroup
	for wk := 0; wk < workers; wk++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				i := int(next.Add(1)) - 1
				if i >= n {
					return
				}
				fn(i)
			}
		}()
	}
	wg.Wait()
}

func setTrunkDiagH(tb *trunkBatch, eng TrunkEngine, cfg nedo.Config) error {
	if !cfg.EdgeWeightAgg {
		return nil
	}
	batch := len(tb.segStart) - 1
	if batch < 0 {
		return nil
	}
	rows := int(tb.segStart[batch])
	tb.diagH = grow(tb.diagH, rows)
	for b := 0; b < batch; b++ {
		row0 := int(tb.segStart[b])
		n := int(tb.segStart[b+1]) - row0
		diag := tb.inputs[b].DiagH
		for i := 0; i < n; i++ {
			v := float32(1.0)
			if i < len(diag) {
				v = diag[i]
			}
			tb.diagH[row0+i] = v
		}
	}
	setter, ok := eng.(diagHSetter)
	if !ok {
		return nil
	}
	return setter.SetDiagH(tb.diagH[:rows])
}

// runBatchTrunk is the accelerated counterpart of runInstance for a whole
// batch: the trunk of all instances runs in one Forward and one Backward on
// eng, and the per-instance work (features, scale head, cloth energy) runs on
// the CPU workers. It fills results exactly as runInstance does.
func runBatchTrunk(model *Model, eng TrunkEngine, tb *trunkBatch, insts []*SimInstance, results []stepResult, workers int) error {
	cfg := model.W.Config
	h, f, k := cfg.LatentDim, cfg.InputDim, cfg.KHis
	dirOut := cfg.DirOutDim()
	batch := len(insts)

	// 1. Layout of the concatenated batch.
	tb.segStart = growI32(tb.segStart, batch+1)
	tb.nnzStart = growI32(tb.nnzStart, batch+1)
	tb.segStart[0], tb.nnzStart[0] = 0, 0
	for b, inst := range insts {
		n := inst.Mesh.N
		if n < 1 || len(inst.Mesh.RowPtr) != n+1 {
			return fmt.Errorf("nedotrain: instance %d has an invalid mesh (N %d, RowPtr %d)", b, n, len(inst.Mesh.RowPtr))
		}
		if len(inst.GHist) != k*3*n || len(inst.DXHist) != k*3*n {
			return fmt.Errorf("nedotrain: history lengths %d/%d != %d", len(inst.GHist), len(inst.DXHist), k*3*n)
		}
		if !(inst.SPrev > 0) || math.IsInf(float64(inst.SPrev), 0) {
			return fmt.Errorf("nedotrain: ScalePrev %v must be finite and > 0", inst.SPrev)
		}
		rows := int64(tb.segStart[b]) + int64(n)
		nnz := int64(tb.nnzStart[b]) + int64(len(inst.Mesh.ColIdx))
		if rows > math.MaxInt32 || nnz > math.MaxInt32 {
			return fmt.Errorf("nedotrain: batch is too large for the trunk engine (%d rows, %d edges)", rows, nnz)
		}
		tb.segStart[b+1], tb.nnzStart[b+1] = int32(rows), int32(nnz)
	}
	rows, nnz := int(tb.segStart[batch]), int(tb.nnzStart[batch])
	tb.feat = grow(tb.feat, rows*f)
	tb.rowPtr = growI32(tb.rowPtr, rows+1)
	tb.colIdx = growI32(tb.colIdx, nnz)
	tb.d, tb.gd = grow(tb.d, rows*dirOut), grow(tb.gd, rows*dirOut)
	tb.vSum, tb.dVBar = grow(tb.vSum, batch*h), grow(tb.dVBar, batch*h)
	tb.grads = grow(tb.grads, batch*tb.params)
	if tb.unrollSteps == 2 {
		if len(tb.auxG0) < batch {
			tb.auxG0 = make([][]float32, batch)
			tb.auxDX1 = make([][]float32, batch)
			tb.auxX1 = make([][]float64, batch)
			tb.auxG1 = make([][]float64, batch)
			tb.auxS1 = make([]float32, batch)
			tb.auxDiag = make([][]float32, batch)
			tb.auxGH = make([][]float32, batch)
			tb.auxDXH = make([][]float32, batch)
		}
	}
	tb.rowPtr[rows] = int32(nnz)

	// 2. Features and the CSR graph of every instance.
	parallelFor(batch, workers, func(b int) {
		inst, res := insts[b], &results[b]
		n := inst.Mesh.N
		res.err = nil
		res.g32 = make([]float32, 3*n)
		for i, v := range inst.GCurr {
			res.g32[i] = float32(v)
		}
		var diagH []float32
		if cfg.CurvaturePrecond || cfg.EdgeWeightAgg {
			inst.DiagH = instanceDiagH(inst, inst.XCurr, inst.DiagH)
			diagH = inst.DiagH
		}
		tb.inputs[b] = StepInput{
			GradCurr: res.g32, GradHist: inst.GHist, DXHist: inst.DXHist,
			ScalePrev: inst.SPrev, DiagH: diagH, RowPtr: inst.Mesh.RowPtr, ColIdx: inst.Mesh.ColIdx,
		}
		row0, nnz0 := int(tb.segStart[b]), tb.nnzStart[b]
		buildFeaturesInto(tb.feat[row0*f:(row0+n)*f], tb.inputs[b], cfg, &tb.scale[b])
		for i := 0; i < n; i++ {
			tb.rowPtr[row0+i] = nnz0 + int32(inst.Mesh.RowPtr[i])
		}
		cols := tb.colIdx[nnz0:tb.nnzStart[b+1]]
		for e, c := range inst.Mesh.ColIdx {
			cols[e] = int32(row0) + int32(c)
		}
	})

	// 3. Trunk forward on the engine.
	if err := setTrunkDiagH(tb, eng, cfg); err != nil {
		return err
	}
	if err := eng.Forward(tb.feat, tb.segStart, tb.rowPtr, tb.colIdx, tb.d, tb.vSum); err != nil {
		return err
	}

	// 4. Per instance: scale head, dx, energy and gradient at X + dX, and
	// the gradients that flow back into the trunk.
	parallelFor(batch, workers, func(b int) {
		inst, res := insts[b], &results[b]
		n := inst.Mesh.N
		row0 := int(tb.segStart[b])
		ws := &tb.scale[b]
		ws.ensureScale(h)
		vBar := tb.vSum[b*h : (b+1)*h]
		invN := float32(1.0) / float32(n)
		for c := range vBar {
			vBar[c] *= invN
		}
		model.scaleForward(ws, vBar, inst.SPrev)
		d := tb.d[dirOut*row0 : dirOut*(row0+n)]

		res.sNew = ws.sNew
		if tb.unrollSteps == 2 && b < len(tb.auxS1) {
			tb.auxS1[b] = ws.sNew
		}
		res.dx = grow(res.dx, 3*n)
		if cfg.ResidualSkip && cfg.LocalScale {
			beta := cfg.EffectiveLocalScaleMax()
			for i := 0; i < n; i++ {
				raw := d[5*i : 5*i+5]
				a := clamp32(raw[3], -beta, beta)
				u := ws.sNew * float32(math.Exp(float64(a)))
				r4 := clamp32(raw[4], -12, 12)
				alpha := float32(0.5) / (1.0 + float32(math.Exp(float64(-r4))))
				for c := 0; c < 3; c++ {
					res.dx[3*i+c] = u*ws.rmsP*raw[c] - alpha*ws.pCurr[3*i+c]
				}
			}
		} else if !cfg.LocalScale {
			for i, v := range d {
				res.dx[i] = ws.sNew * v
			}
		} else {
			for i := 0; i < n; i++ {
				aRaw := d[4*i+3]
				a := clamp32(aRaw, -cfg.EffectiveLocalScaleMax(), cfg.EffectiveLocalScaleMax())
				eff := ws.sNew * float32(math.Exp(float64(a)))
				for c := 0; c < 3; c++ {
					res.dx[3*i+c] = eff * d[4*i+c]
				}
			}
		}
		if err := finishInstanceStep(inst, res, cfg, true); err != nil {
			res.err = err
			return
		}
		if tb.unrollSteps == 2 {
			tb.auxG0[b] = append(tb.auxG0[b][:0], res.g32...)
			tb.auxDX1[b] = append(tb.auxDX1[b][:0], res.dx...)
			tb.auxX1[b] = append(tb.auxX1[b][:0], res.xNext...)
			tb.auxG1[b] = append(tb.auxG1[b][:0], res.gNext...)
			tb.auxS1[b] = res.sNew
			res.histPrevG = append(res.histPrevG[:0], res.g32...)
			res.histPrevDX = append(res.histPrevDX[:0], res.dx...)
			res.unrolled = true
			for i := range res.up {
				res.up[i] *= float32(0.35)
			}
		}

		// The scale just predicted by the network is the differentiable value.
		// res.sNew is the corrected scale carried to the next optimizer iteration.
		gd := tb.gd[dirOut*row0 : dirOut*(row0+n)]
		var dLds float64
		if cfg.ResidualSkip && cfg.LocalScale {
			beta := cfg.EffectiveLocalScaleMax()
			for i := 0; i < n; i++ {
				raw := d[5*i : 5*i+5]
				aClamped := clamp32(raw[3], -beta, beta)
				u := ws.sNew * float32(math.Exp(float64(aClamped)))
				r4raw := raw[4]
				r4 := clamp32(r4raw, -12, 12)
				alpha := float32(0.5) / (1.0 + float32(math.Exp(float64(-r4))))
				var dotUpP, dotUpNet float32
				for c := 0; c < 3; c++ {
					gd[5*i+c] = u * ws.rmsP * res.up[3*i+c]
					dotUpP += res.up[3*i+c] * ws.pCurr[3*i+c]
					netC := u * ws.rmsP * raw[c]
					dotUpNet += res.up[3*i+c] * netC
				}
				if ws.sNew != 0 {
					dLds += float64(dotUpNet) / float64(ws.sNew)
				}
				if math.Abs(float64(raw[3])) < float64(beta) {
					gd[5*i+3] = dotUpNet
				} else {
					gd[5*i+3] = 0
				}
				if math.Abs(float64(r4raw)) < 12 {
					gd[5*i+4] = -dotUpP * alpha * (1 - 2*alpha)
				} else {
					gd[5*i+4] = 0
				}
			}
		} else if !cfg.LocalScale {
			for i, g := range res.up {
				dLds += float64(g) * float64(d[i])
				gd[i] = ws.sNew * g
			}
		} else {
			for i := 0; i < n; i++ {
				aClamped := clamp32(d[4*i+3], -cfg.EffectiveLocalScaleMax(), cfg.EffectiveLocalScaleMax())
				factor := float32(math.Exp(float64(aClamped)))
				var dotDU float32
				for c := 0; c < 3; c++ {
					gd[4*i+c] = ws.sNew * factor * res.up[3*i+c]
					dotDU += d[4*i+c] * res.up[3*i+c]
				}
				dLds += float64(factor * dotDU)
				if math.Abs(float64(d[4*i+3])) < float64(cfg.EffectiveLocalScaleMax()) {
					gd[4*i+3] = ws.sNew * factor * dotDU
				} else {
					gd[4*i+3] = 0
				}
			}
		}
		zeroWeights(res.grads)
		copy(tb.dVBar[b*h:(b+1)*h], model.scaleBackward(ws, dLds, n, res.grads))
	})

	for _, res := range results[:batch] {
		if res.err != nil {
			return res.err
		}
	}

	// 5. Trunk backward on the engine, then the per-instance gradients.
	if err := eng.Backward(tb.gd, tb.dVBar, tb.grads); err != nil {
		return err
	}
	parallelFor(batch, workers, func(b int) {
		res := &results[b]
		block := tb.grads[b*tb.params : (b+1)*tb.params]
		for _, t := range tensorRefs(res.grads)[:trunkTensorCount(cfg)] {
			n := copy(*t.Data, block)
			block = block[n:]
		}
		res.gNorm = gradNorm(res.grads)
	})
	if tb.unrollSteps == 2 {
		parallelFor(batch, workers, func(b int) {
			inst, res := insts[b], &results[b]
			n := inst.Mesh.N
			n3 := 3 * n
			row0 := int(tb.segStart[b])
			res.err = nil
			res.g32 = make([]float32, n3)
			for i, v := range tb.auxG1[b] {
				if i < n3 {
					res.g32[i] = float32(v)
				}
			}
			if len(tb.auxGH[b]) < k*n3 {
				tb.auxGH[b] = make([]float32, k*n3)
			}
			if len(tb.auxDXH[b]) < k*n3 {
				tb.auxDXH[b] = make([]float32, k*n3)
			}
			gh := tb.auxGH[b][:k*n3]
			dxh := tb.auxDXH[b][:k*n3]
			if k > 0 {
				copy(gh[n3:], inst.GHist[:(k-1)*n3])
				copy(gh[:n3], tb.auxG0[b])
				copy(dxh[n3:], inst.DXHist[:(k-1)*n3])
				copy(dxh[:n3], tb.auxDX1[b])
			}
			var diagH []float32
			if cfg.CurvaturePrecond || cfg.EdgeWeightAgg {
				tb.auxDiag[b] = instanceDiagH(inst, tb.auxX1[b], tb.auxDiag[b])
				inst.DiagH = tb.auxDiag[b]
				diagH = tb.auxDiag[b]
			}
			tb.inputs[b] = StepInput{
				GradCurr: res.g32, GradHist: gh, DXHist: dxh,
				ScalePrev: tb.auxS1[b], DiagH: diagH, RowPtr: inst.Mesh.RowPtr, ColIdx: inst.Mesh.ColIdx,
			}
			buildFeaturesInto(tb.feat[row0*f:(row0+n)*f], tb.inputs[b], cfg, &tb.scale[b])
		})
		if err := setTrunkDiagH(tb, eng, cfg); err != nil {
			return err
		}
		if err := eng.Forward(tb.feat, tb.segStart, tb.rowPtr, tb.colIdx, tb.d, tb.vSum); err != nil {
			return err
		}
		parallelFor(batch, workers, func(b int) {
			inst, res := insts[b], &results[b]
			n := inst.Mesh.N
			row0 := int(tb.segStart[b])
			ws := &tb.scale[b]
			ws.ensureScale(h)
			vBar := tb.vSum[b*h : (b+1)*h]
			invN := float32(1.0) / float32(n)
			for c := range vBar {
				vBar[c] *= invN
			}
			model.scaleForward(ws, vBar, tb.auxS1[b])
			d := tb.d[dirOut*row0 : dirOut*(row0+n)]
			res.sNew = ws.sNew
			res.dx = grow(res.dx, 3*n)
			if cfg.ResidualSkip && cfg.LocalScale {
				beta := cfg.EffectiveLocalScaleMax()
				for i := 0; i < n; i++ {
					raw := d[5*i : 5*i+5]
					a := clamp32(raw[3], -beta, beta)
					u := ws.sNew * float32(math.Exp(float64(a)))
					r4 := clamp32(raw[4], -12, 12)
					alpha := float32(0.5) / (1.0 + float32(math.Exp(float64(-r4))))
					for c := 0; c < 3; c++ {
						res.dx[3*i+c] = u*ws.rmsP*raw[c] - alpha*ws.pCurr[3*i+c]
					}
				}
			} else if !cfg.LocalScale {
				for i, v := range d {
					res.dx[i] = ws.sNew * v
				}
			} else {
				for i := 0; i < n; i++ {
					aRaw := d[4*i+3]
					a := clamp32(aRaw, -cfg.EffectiveLocalScaleMax(), cfg.EffectiveLocalScaleMax())
					eff := ws.sNew * float32(math.Exp(float64(a)))
					for c := 0; c < 3; c++ {
						res.dx[3*i+c] = eff * d[4*i+c]
					}
				}
			}
			inst2 := *inst
			inst2.XCurr = tb.auxX1[b]
			inst2.GCurr = tb.auxG1[b]
			if cfg.CurvaturePrecond || cfg.EdgeWeightAgg {
				inst2.DiagH = tb.auxDiag[b]
			}
			if err := finishInstanceStep(&inst2, res, cfg, true); err != nil {
				res.err = err
				return
			}
			for i := range res.up {
				res.up[i] *= float32(0.65)
			}
			gd := tb.gd[dirOut*row0 : dirOut*(row0+n)]
			var dLds float64
			if cfg.ResidualSkip && cfg.LocalScale {
				beta := cfg.EffectiveLocalScaleMax()
				for i := 0; i < n; i++ {
					raw := d[5*i : 5*i+5]
					aClamped := clamp32(raw[3], -beta, beta)
					u := ws.sNew * float32(math.Exp(float64(aClamped)))
					r4raw := raw[4]
					r4 := clamp32(r4raw, -12, 12)
					alpha := float32(0.5) / (1.0 + float32(math.Exp(float64(-r4))))
					var dotUpP, dotUpNet float32
					for c := 0; c < 3; c++ {
						gd[5*i+c] = u * ws.rmsP * res.up[3*i+c]
						dotUpP += res.up[3*i+c] * ws.pCurr[3*i+c]
						netC := u * ws.rmsP * raw[c]
						dotUpNet += res.up[3*i+c] * netC
					}
					if ws.sNew != 0 {
						dLds += float64(dotUpNet) / float64(ws.sNew)
					}
					if math.Abs(float64(raw[3])) < float64(beta) {
						gd[5*i+3] = dotUpNet
					} else {
						gd[5*i+3] = 0
					}
					if math.Abs(float64(r4raw)) < 12 {
						gd[5*i+4] = -dotUpP * alpha * (1 - 2*alpha)
					} else {
						gd[5*i+4] = 0
					}
				}
			} else if !cfg.LocalScale {
				for i, g := range res.up {
					dLds += float64(g) * float64(d[i])
					gd[i] = ws.sNew * g
				}
			} else {
				for i := 0; i < n; i++ {
					aClamped := clamp32(d[4*i+3], -cfg.EffectiveLocalScaleMax(), cfg.EffectiveLocalScaleMax())
					factor := float32(math.Exp(float64(aClamped)))
					var dotDU float32
					for c := 0; c < 3; c++ {
						gd[4*i+c] = ws.sNew * factor * res.up[3*i+c]
						dotDU += d[4*i+c] * res.up[3*i+c]
					}
					dLds += float64(factor * dotDU)
					if math.Abs(float64(d[4*i+3])) < float64(cfg.EffectiveLocalScaleMax()) {
						gd[4*i+3] = ws.sNew * factor * dotDU
					} else {
						gd[4*i+3] = 0
					}
				}
			}
			copy(tb.dVBar[b*h:(b+1)*h], model.scaleBackward(ws, dLds, n, res.grads))
		})
		for _, res := range results[:batch] {
			if res.err != nil {
				return res.err
			}
		}
		if err := eng.Backward(tb.gd, tb.dVBar, tb.grads); err != nil {
			return err
		}
		parallelFor(batch, workers, func(b int) {
			res := &results[b]
			block := tb.grads[b*tb.params : (b+1)*tb.params]
			for _, t := range tensorRefs(res.grads)[:trunkTensorCount(cfg)] {
				data := *t.Data
				for i := range data {
					data[i] += block[i]
				}
				block = block[len(data):]
			}
			res.gNorm = gradNorm(res.grads)
		})
	}
	return nil
}
