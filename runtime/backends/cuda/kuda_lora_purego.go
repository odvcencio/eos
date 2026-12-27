//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"math"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

const (
	kudaLoRAMaxRank     = 256
	kudaLoRAProjections = 4 // query, key, value and attention gate
)

// The first product uses one block per rank component. The second walks
// rank in order and adds the scaled result to the existing output.
type kudaLoRAInput struct {
	a, x, tmp  uint64
	rank, cols uint32
}

type kudaLoRAOutput struct {
	b, tmp, out     uint64
	scale           float32
	rows, rank, pad uint32
}

type kudaLoRAKernels struct{ input, output uintptr }

type kudaLoRABatch struct {
	kernels                 kudaLoRAKernels
	weightMask              uint64
	inputs                  [5]kudaLoRAInput
	outputs                 [5]kudaLoRAOutput
	count, maxRank, maxRows int
}

func (k *kudaLooped) loraBatch(bf16 bool) *kudaLoRABatch {
	kernels, align := k.loraF32, uint64(4)
	if bf16 {
		kernels, align = k.loraBF16, 2
	}
	if kernels.input == 0 || kernels.output == 0 {
		return nil
	}
	return &kudaLoRABatch{kernels: kernels, weightMask: align - 1}
}

func (batch *kudaLoRABatch) grouped() bool {
	return batch != nil && batch.count >= 2
}

func (batch *kudaLoRABatch) add(scratch, x, a, b, dst uint64, inDim, outDim, rank int, scale float32) bool {
	if batch == nil || batch.count >= kudaLoRAProjections || rank < 1 || rank > kudaLoRAMaxRank || inDim < 1 || inDim > math.MaxInt32 || outDim < 1 || outDim > math.MaxInt32 {
		return false
	}
	if scratch == 0 || x == 0 || a == 0 || b == 0 || dst == 0 || (scratch|x|dst)%4 != 0 || (a|b)&batch.weightMask != 0 {
		return false
	}
	tmp := scratch + uint64(batch.count*kudaLoRAMaxRank*4)
	batch.inputs[batch.count] = kudaLoRAInput{a, x, tmp, uint32(rank), uint32(inDim)}
	batch.outputs[batch.count] = kudaLoRAOutput{b, tmp, dst, scale, uint32(outDim), uint32(rank), 0}
	batch.count++
	batch.maxRank = max(batch.maxRank, rank)
	batch.maxRows = max(batch.maxRows, outDim)
	return true
}

func (batch *kudaLoRABatch) launch(r *RoutedQ4) error {
	if err := r.gpuLaunch(batch.kernels.input, batch.maxRank, batch.count, 256, unsafe.Pointer(&batch.inputs)); err != nil {
		return err
	}
	if err := r.gpuLaunch(batch.kernels.output, (batch.maxRows+127)/128, batch.count, 128, unsafe.Pointer(&batch.outputs)); err != nil {
		return err
	}
	if batch.count > 1 {
		r.stats.KudaGroupedLoRA = true
	} else {
		r.stats.KudaLoRA = true
	}
	return nil
}

// Only move an adapter update forward when its base projection is ready
// and its destination is independent of all other attention results.
// Keep per-projection bias additions and unsupported formats on the
// ordinary path, which also reports incompatible adapter dimensions.
func (ld *residentLoopedDevice) kudaAdaptAttention(li int, layer *loopedLayerDev, in loopedAttentionInputs, ready kudaAttentionResults) (kudaAttentionResults, error) {
	r := ld.model.r
	if ld.active == nil || ld.active.released || ld.loraSlots < kudaLoRAProjections {
		return kudaAttentionResults{}, nil
	}
	var f32, bf16 *kudaLoRABatch
	add := func(available bool, target backend.MoENeedleTarget, x, dst uint64, rows int) *kudaLoRABatch {
		if !available {
			return nil
		}
		p := ld.findLoRA(li, target)
		if p == nil || p.hasBias || p.inDim != ld.hidden || p.outDim != rows {
			return nil
		}
		group := &f32
		if p.isBF16 {
			group = &bf16
		}
		if *group == nil {
			*group = r.kuda.loraBatch(p.isBF16)
		}
		if !(*group).add(ld.loraTmp, x, p.aPtr, p.bPtr, dst, p.inDim, p.outDim, p.rank, p.scale) {
			return nil
		}
		return *group
	}
	qRows, kvRows := layer.heads*layer.headDim, layer.kvHeads*layer.headDim
	q := add(ready.q, backend.MoETargetAttnQ, in.q, ld.qBuf, qRows)
	k := add(ready.k, backend.MoETargetAttnK, in.k, ld.kProj, kvRows)
	v := add(ready.v, backend.MoETargetAttnV, in.v, ld.vProj, kvRows)
	gate := add(ready.gate, backend.MoETargetAttnGate, in.q, ld.gateBuf, qRows)

	// Both products of a group finish on the same stream before the next
	// group reuses the scratch. A singleton still needs its ordinary update.
	for _, batch := range []*kudaLoRABatch{f32, bf16} {
		if batch.grouped() {
			if err := batch.launch(r); err != nil {
				return kudaAttentionResults{}, err
			}
		}
	}
	return kudaAttentionResults{q: q.grouped(), k: k.grouped(), v: v.grouped(), gate: gate.grouped()}, nil
}

func (ld *residentLoopedDevice) kudaSingleLoRA(x, a, b, dst uint64, inDim, outDim, rank int, scale float32, bf16 bool) (bool, error) {
	r := ld.model.r
	if !r.kuda.standalone {
		return false, nil
	}
	batch := r.kuda.loraBatch(bf16)
	if !batch.add(ld.loraTmp, x, a, b, dst, inDim, outDim, rank, scale) {
		return false, nil
	}
	return true, batch.launch(r)
}
