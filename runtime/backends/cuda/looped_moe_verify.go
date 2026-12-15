//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"errors"
	"fmt"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

var _ backend.LoopedMoEDraftExecutor = (*ResidentExperts)(nil)

type loopedDraftWorkspace struct {
	inputs, logits, ids uint64
	backup              uint64
	backupBytes         int
	epoch               uint64
}

// Reserve the largest permitted block once, including a full write set
// for the case where every KV ring has wrapped.
func (ld *residentLoopedDevice) reserveVerifierLocked() error {
	if ld.verify.inputs != 0 {
		return nil
	}
	const limit = backend.MaxLoopedVerifyTokens
	backup := 0
	for i := range ld.slots {
		s := &ld.slots[i]
		backup += 8 * (s.kvDim*s.histS + ld.hidden*s.histC)
		kvBytes := 8 * s.kvDim
		if ld.kvFormat == 1 {
			kvBytes = s.kvDim + 8*s.kvHeads
		}
		backup += min(s.maxLen, limit) * kvBytes
	}
	rows := ld.model.vocabRows
	ptr, err := ld.allocBytes(4*limit*(ld.hidden+rows+1) + backup)
	if err != nil {
		return err
	}
	v := &ld.verify
	v.inputs = ptr
	v.logits = ptr + uint64(4*limit*ld.hidden)
	v.ids = v.logits + uint64(4*limit*rows)
	v.backup = v.ids + 4*limit
	v.backupBytes = backup
	return nil
}

// VerifyLoopedDraftGPU returns full-model predictions for the candidate
// inputs. The host must ignore predictions past the first mismatch and
// rewind any unconsumed suffix before advancing the decoder again.
func (m *ResidentExperts) VerifyLoopedDraftGPU(embedRows [][]float32, predictions []int32) (func() error, error) {
	if n := len(embedRows); n < 2 || n > backend.MaxLoopedVerifyTokens || len(predictions) != n {
		return nil, fmt.Errorf("invalid looped verification block: %d inputs and %d outputs", n, len(predictions))
	}
	rewind, err := m.loopedGraphRows(embedRows, 0, predictions)
	if errors.Is(err, errLoopedGraphFallback) {
		// Decline only before any graph executes.
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return rewind, nil
}

// The batched projection uses exactly the same warp reduction as the
// scalar Q4 projection. Keep per-row LoRA, softcap and tie-breaking in
// the same order, and read all choices back in one transfer.
func (ld *residentLoopedDevice) predictLoopedRowsLocked(predictions []int32) error {
	m := ld.model
	r := m.r
	v := &ld.verify
	var bias uint64
	rows, cols, accum := int32(m.vocabRows), int32(ld.hidden), int32(0)
	if err := r.gpuLaunch(ld.kQ4MMatvec, (m.vocabRows+3)/4, len(predictions), 128,
		unsafe.Pointer(&m.vocabWeights), unsafe.Pointer(&v.inputs), unsafe.Pointer(&v.logits),
		unsafe.Pointer(&bias), unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&accum)); err != nil {
		return err
	}
	for i := range predictions {
		x, logits := v.inputs+uint64(i*ld.hidden*4), v.logits+uint64(i*m.vocabRows*4)
		if err := ld.applyLoRA(-1, backend.MoETargetVocabHead, x, logits, ld.hidden, m.vocabRows); err != nil {
			return err
		}
		if ld.finalSoftcap > 0 {
			if err := ld.launchSoftcap(logits, m.vocabRows, ld.finalSoftcap); err != nil {
				return err
			}
		}
		if err := ld.launchArgmax(logits, m.vocabRows); err != nil {
			return err
		}
		if err := ld.copyBytes(v.ids+uint64(i*4), ld.argmaxOut, 4); err != nil {
			return err
		}
	}
	return routedCUDAError("download looped verification tokens", r.d.download(unsafe.Pointer(&predictions[0]), v.ids, uintptr(len(predictions)*4)))
}
