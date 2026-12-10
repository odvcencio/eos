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
	// SetWeights uploads the 16 trunk tensors in canonical order.
	SetWeights(tensors [][]float32) error
	// Forward writes the unscaled direction d [M x 3] and the per-mesh
	// column sums of the latent, vSum [B x H].
	Forward(features []float32, segStart, rowPtr, colIdx []int32, d, vSum []float32) error
	// Backward takes dL/dd [M x 3] and the per-mesh latent gradient from the
	// scale head, dVBar [B x H], and writes one trunk gradient block per
	// mesh, grads [B x trunk parameters].
	Backward(gd, dVBar, grads []float32) error
	Close() error
}

// trunkTensorCount is the number of leading tensors of tensorRefs that belong
// to the trunk; the remaining six are the scale head.
const trunkTensorCount = 16

// trunkTensors returns the trunk tensors of w in canonical order.
func trunkTensors(w *nedo.Weights) [][]float32 {
	refs := tensorRefs(w)[:trunkTensorCount]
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
}

func newTrunkBatch(cfg nedo.Config, batch int) *trunkBatch {
	tb := &trunkBatch{scale: make([]Workspace, batch), inputs: make([]StepInput, batch)}
	for _, t := range tensorRefs(NewZeroWeights(cfg))[:trunkTensorCount] {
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

// runBatchTrunk is the accelerated counterpart of runInstance for a whole
// batch: the trunk of all instances runs in one Forward and one Backward on
// eng, and the per-instance work (features, scale head, cloth energy) runs on
// the CPU workers. It fills results exactly as runInstance does.
func runBatchTrunk(model *Model, eng TrunkEngine, tb *trunkBatch, insts []*SimInstance, results []stepResult, workers int) error {
	cfg := model.W.Config
	h, f, k := cfg.LatentDim, cfg.InputDim, cfg.KHis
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
	tb.d, tb.gd = grow(tb.d, rows*3), grow(tb.gd, rows*3)
	tb.vSum, tb.dVBar = grow(tb.vSum, batch*h), grow(tb.dVBar, batch*h)
	tb.grads = grow(tb.grads, batch*tb.params)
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
		tb.inputs[b] = StepInput{
			GradCurr: res.g32, GradHist: inst.GHist, DXHist: inst.DXHist,
			ScalePrev: inst.SPrev, RowPtr: inst.Mesh.RowPtr, ColIdx: inst.Mesh.ColIdx,
		}
		row0, nnz0 := int(tb.segStart[b]), tb.nnzStart[b]
		buildFeatures(tb.feat[row0*f:(row0+n)*f], tb.inputs[b], cfg)
		for i := 0; i < n; i++ {
			tb.rowPtr[row0+i] = nnz0 + int32(inst.Mesh.RowPtr[i])
		}
		cols := tb.colIdx[nnz0:tb.nnzStart[b+1]]
		for e, c := range inst.Mesh.ColIdx {
			cols[e] = int32(row0) + int32(c)
		}
	})

	// 3. Trunk forward on the engine.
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
		d := tb.d[3*row0 : 3*(row0+n)]

		res.sNew = ws.sNew
		res.dx = grow(res.dx, 3*n)
		for i, v := range d {
			res.dx[i] = ws.sNew * v
		}
		if err := finishInstanceStep(inst, res, cfg, true); err != nil {
			res.err = err
			return
		}

		// The scale just predicted by the network is the differentiable value.
		// res.sNew is the corrected scale carried to the next optimizer iteration.
		gd := tb.gd[3*row0 : 3*(row0+n)]
		var dLds float64
		for i, g := range res.up {
			dLds += float64(g) * float64(d[i])
			gd[i] = ws.sNew * g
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
		for _, t := range tensorRefs(res.grads)[:trunkTensorCount] {
			n := copy(*t.Data, block)
			block = block[n:]
		}
		res.gNorm = gradNorm(res.grads)
	})
	return nil
}
