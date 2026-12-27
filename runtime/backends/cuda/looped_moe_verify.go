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
	partValues, partIDs uint64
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
		if ld.model.r.kuda.copyGroup != 0 {
			kvBytes += 4 // The grouped copy also saves each overwritten position.
		}
		backup += min(s.maxLen, limit) * kvBytes
	}
	r := ld.model.r
	if err := r.loadKudaSelection(); err != nil {
		return err
	}
	rows := ld.model.vocabRows
	var partBytes int
	if r.selection.rows != 0 && splitKudaArgmax(limit, rows) {
		partBytes = 4 * limit * kudaArgmaxParts
	}
	ptr, err := ld.allocBytes(4*limit*(ld.hidden+rows+1) + 2*partBytes + backup)
	if err != nil {
		return err
	}
	v := &ld.verify
	v.inputs = ptr
	v.logits = ptr + uint64(4*limit*ld.hidden)
	v.ids = v.logits + uint64(4*limit*rows)
	v.backup = v.ids + 4*limit
	if partBytes != 0 {
		v.partValues = v.backup
		v.partIDs = v.partValues + uint64(partBytes)
		v.backup = v.partIDs + uint64(partBytes)
	}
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

// The batched projection dispatches through launchQ4BatchLocked (Tensor Core Q4
// on sm_80+ for batch >= 8 and aligned shapes, scalar warp Q4 fallback otherwise).
// Keep per-row LoRA, softcap and tie-breaking in the same order, and read all
// choices back in one transfer.
func (ld *residentLoopedDevice) predictLoopedRowsLocked(predictions []int32) error {
	m := ld.model
	r := m.r
	v := &ld.verify
	if err := ld.launchQ4BatchLocked(m.vocabWeights, v.inputs, v.logits, 0, m.vocabRows, ld.hidden, len(predictions), 0); err != nil {
		return err
	}
	for i := range predictions {
		x, logits := v.inputs+uint64(i*ld.hidden*4), v.logits+uint64(i*m.vocabRows*4)
		if err := ld.applyLoRA(-1, backend.MoETargetVocabHead, x, logits, ld.hidden, m.vocabRows); err != nil {
			return err
		}
		if r.selection.rows != 0 {
			// Finish every independent adapter update before reducing the batch.
			continue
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
	if r.selection.rows != 0 {
		// The dense score rows are contiguous. Apply the same elementwise
		// softcap once and write winners directly into the download buffer.
		if ld.finalSoftcap > 0 {
			if err := ld.launchSoftcap(v.logits, m.vocabRows*len(predictions), ld.finalSoftcap); err != nil {
				return err
			}
		}
		if err := r.launchKudaArgmax(v.logits, v.ids, v.partValues, v.partIDs, len(predictions), m.vocabRows); err != nil {
			return err
		}
	}
	return routedCUDAError("download looped verification tokens", r.d.download(unsafe.Pointer(&predictions[0]), v.ids, uintptr(len(predictions)*4)))
}
