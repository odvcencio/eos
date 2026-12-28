//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"math"
	"unsafe"
)

// The grouped entry takes a fixed-size array by value. Match the five
// slots in kuda/generate.go, including when fewer projections are active.
// Each descriptor has four device addresses and two u32 dimensions.
type kudaQ4Projection struct {
	codes, scales, input, output uint64
	rows, words                  uint32
}

func kudaQ4Args(weight, x, dst uint64, rows, cols int) (kudaQ4Projection, bool) {
	// Each lane reads an aligned pair of float4 values per packed word.
	// Unsupported layouts retain the original dispatch.
	if rows <= 0 || rows > math.MaxInt32 || cols <= 0 || cols > math.MaxInt32 || cols%64 != 0 ||
		weight == 0 || x == 0 || dst == 0 || weight%4 != 0 || x%16 != 0 || dst%4 != 0 {
		return kudaQ4Projection{}, false
	}
	offset := uint64(rows) * uint64(cols/2)
	if weight > math.MaxUint64-offset {
		return kudaQ4Projection{}, false
	}
	return kudaQ4Projection{weight, weight + offset, x, dst, uint32(rows), uint32(cols / 8)}, true
}

// The five base projections read normalized inputs and write distinct
// scratch buffers. Leave adapter updates, clipping, convolution and cache
// operations in their original order. Missing or float projections keep
// their normal dispatch, including zero fill for missing weights.
type kudaAttentionResults struct{ q, k, v, gate, rel bool }

func (ld *residentLoopedDevice) kudaProjectAttention(layer *loopedLayerDev, in loopedAttentionInputs) (kudaAttentionResults, error) {
	r := ld.model.r
	fn := r.kuda.q4Group
	if fn == 0 {
		return kudaAttentionResults{}, nil
	}
	var done kudaAttentionResults
	var jobs [5]kudaQ4Projection
	count, maxRows := 0, 0
	add := func(p loopedProjDev, x, out uint64) bool {
		if !p.valid || !p.isQ4 {
			return false
		}
		job, ok := kudaQ4Args(p.ptr, x, out, p.rows, p.cols)
		if !ok {
			return false
		}
		jobs[count] = job
		count++
		maxRows = max(maxRows, p.rows)
		return true
	}
	done.q = add(layer.wq, in.q, ld.qBuf)
	done.k = add(layer.wk, in.k, ld.kProj)
	done.v = add(layer.wv, in.v, ld.vProj)
	done.gate = add(layer.gateAttn, in.q, ld.gateBuf)
	done.rel = layer.dRel > 0 && add(layer.wr, in.q, ld.relBuf)
	if count < 2 {
		return kudaAttentionResults{}, nil
	}
	if err := r.gpuLaunch(fn, (maxRows+3)/4, count, 128, unsafe.Pointer(&jobs)); err != nil {
		return kudaAttentionResults{}, err
	}
	r.stats.KudaGroupedQ4 = true
	return done, nil
}

// Single projections are separately opt-in because the relative cost
// of a stand-alone matvec depends on the shape and device.
func (r *RoutedQ4) kudaQ4Matvec(a kudaQ4Projection) error {
	err := r.gpuLaunch(r.kuda.q4, (int(a.rows)+3)/4, 1, 128, unsafe.Pointer(&a.codes), unsafe.Pointer(&a.scales), unsafe.Pointer(&a.input), unsafe.Pointer(&a.output), unsafe.Pointer(&a.rows), unsafe.Pointer(&a.words))
	if err == nil {
		r.stats.KudaQ4Matvec = true
	}
	return err
}

// Match --ptx-batch-rows=4 in kuda/generate.go. A warp reads and
// unpacks each word once for up to four consecutive draft positions.
func (r *RoutedQ4) kudaQ4Batch(a kudaQ4Projection, batch int) error {
	const width = 4
	count := uint32(batch)
	err := r.gpuLaunch(r.kuda.q4Batch, (int(a.rows)+3)/4, (batch+width-1)/width, 128,
		unsafe.Pointer(&a.codes), unsafe.Pointer(&a.scales), unsafe.Pointer(&a.input), unsafe.Pointer(&a.output),
		unsafe.Pointer(&a.rows), unsafe.Pointer(&a.words), unsafe.Pointer(&count))
	if err == nil {
		r.stats.KudaVerifyQ4 = true
	}
	return err
}

func (r *RoutedQ4) kudaF32Matvec(a kudaF32Projection) error {
	err := r.gpuLaunch(r.kuda.f32, (int(a.rows)+3)/4, 1, 128, unsafe.Pointer(&a.weights), unsafe.Pointer(&a.input), unsafe.Pointer(&a.output), unsafe.Pointer(&a.rows), unsafe.Pointer(&a.blocks))
	if err == nil {
		r.stats.KudaF32Matvec = true
	}
	return err
}

// Full attention needs two small FP32 matrices to produce per-head
// convolution weights. An optional attention sink uses the query input.
// Their inputs are ready together and the outputs are independent.
type kudaF32Projection struct {
	weights, input, output uint64
	rows, blocks           uint32
}

func kudaF32Args(w, x, y uint64, rows, cols int) (kudaF32Projection, bool) {
	if rows <= 0 || rows > math.MaxInt32 || cols <= 0 || cols > math.MaxInt32 || cols%4 != 0 ||
		w == 0 || x == 0 || y == 0 || (w|x)%16 != 0 || y%4 != 0 || y == w || y == x {
		return kudaF32Projection{}, false
	}
	return kudaF32Projection{w, x, y, uint32(rows), uint32(cols / 4)}, true
}

// Try the group before either convolution. Keep the existing serial path
// for sliding attention, incomplete pairs, and unsupported layouts.
func (ld *residentLoopedDevice) kudaProjectControls(layer *loopedLayerDev, in loopedAttentionInputs) (bool, error) {
	r := ld.model.r
	if r.kuda.f32Group == 0 || layer.sliding || ld.dynV == 0 || ld.dynV == ld.dynBuf ||
		layer.kWeightProj.rows > ld.maxDyn || layer.vWeightProj.rows > ld.maxDyn ||
		(layer.sink.valid && (layer.sink.rows > ld.maxHeads || ld.sinksBuf == ld.dynBuf || ld.sinksBuf == ld.dynV)) {
		return false, nil
	}
	var jobs [5]kudaF32Projection
	count, maxRows := 0, 0
	add := func(p loopedProjDev, x, dst uint64) bool {
		if !p.valid || p.isQ4 {
			return false
		}
		job, ok := kudaF32Args(p.ptr, x, dst, p.rows, p.cols)
		if !ok {
			return false
		}
		jobs[count] = job
		count++
		maxRows = max(maxRows, p.rows)
		return true
	}
	if !add(layer.kWeightProj, in.k, ld.dynBuf) || !add(layer.vWeightProj, in.v, ld.dynV) ||
		(layer.sink.valid && !add(layer.sink, in.q, ld.sinksBuf)) {
		return false, nil
	}
	if err := r.gpuLaunch(r.kuda.f32Group, (maxRows+3)/4, count, 128, unsafe.Pointer(&jobs)); err != nil {
		return false, err
	}
	r.stats.KudaGroupedF32 = true
	return true, nil
}
