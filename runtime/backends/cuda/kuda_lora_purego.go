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

type kudaLoRABatch struct {
	inputs                  [5]kudaLoRAInput
	outputs                 [5]kudaLoRAOutput
	count, maxRank, maxRows int
}

func (batch *kudaLoRABatch) add(scratch, x, a, b, dst uint64, inDim, outDim, rank int, scale float32) bool {
	if batch.count >= kudaLoRAProjections || rank < 1 || rank > kudaLoRAMaxRank || inDim < 1 || inDim > math.MaxInt32 || outDim < 1 || outDim > math.MaxInt32 {
		return false
	}
	if scratch == 0 || x == 0 || a == 0 || b == 0 || dst == 0 || (scratch|x|a|b|dst)%4 != 0 {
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
	if err := r.gpuLaunch(r.kuda.loraInput, batch.maxRank, batch.count, 256, unsafe.Pointer(&batch.inputs)); err != nil {
		return err
	}
	if err := r.gpuLaunch(r.kuda.loraOutput, (batch.maxRows+127)/128, batch.count, 128, unsafe.Pointer(&batch.outputs)); err != nil {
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
	if ld.active == nil || ld.active.released || ld.loraSlots < kudaLoRAProjections || r.kuda.loraInput == 0 || r.kuda.loraOutput == 0 {
		return kudaAttentionResults{}, nil
	}
	var batch kudaLoRABatch
	add := func(available bool, target backend.MoENeedleTarget, x, dst uint64, rows int) bool {
		if !available {
			return false
		}
		p := ld.findLoRA(li, target)
		if p == nil || p.isBF16 || p.hasBias || p.inDim != ld.hidden || p.outDim != rows {
			return false
		}
		return batch.add(ld.loraTmp, x, p.aPtr, p.bPtr, dst, p.inDim, p.outDim, p.rank, p.scale)
	}
	q, kv := layer.heads*layer.headDim, layer.kvHeads*layer.headDim
	done := kudaAttentionResults{
		q:    add(ready.q, backend.MoETargetAttnQ, in.q, ld.qBuf, q),
		k:    add(ready.k, backend.MoETargetAttnK, in.k, ld.kProj, kv),
		v:    add(ready.v, backend.MoETargetAttnV, in.v, ld.vProj, kv),
		gate: add(ready.gate, backend.MoETargetAttnGate, in.q, ld.gateBuf, q),
	}
	if batch.count < 2 {
		return kudaAttentionResults{}, nil
	}
	return done, batch.launch(r)
}

func (ld *residentLoopedDevice) kudaSingleLoRA(x, a, b, dst uint64, inDim, outDim, rank int, scale float32) (bool, error) {
	r := ld.model.r
	if !r.kuda.standalone || r.kuda.loraInput == 0 || r.kuda.loraOutput == 0 {
		return false, nil
	}
	var batch kudaLoRABatch
	if !batch.add(ld.loraTmp, x, a, b, dst, inDim, outDim, rank, scale) {
		return false, nil
	}
	return true, batch.launch(r)
}
