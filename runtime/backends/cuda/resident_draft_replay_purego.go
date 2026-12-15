//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import "unsafe"

// residentDraftWork holds the token-local inputs needed to rebuild the
// accepted recurrent and PLE boundary after a speculative rejection.
type residentDraftWork struct {
	base                 uint64
	saveDelta, savePLE   uintptr
	deltaWords, pleWords int
	deltaSlot            []int
	deltaCount           int
}

func (m *ResidentExperts) newResidentDraftWork(state []uint64) residentDraftWork {
	shape := m.delta.shape
	slots := make([]int, len(m.banks))
	count := 0
	for layer := range slots {
		if layer < len(state) && state[layer] != 0 {
			slots[layer] = count
			count++
		} else {
			slots[layer] = -1
		}
	}
	work := residentDraftWork{
		deltaWords: residentVerifyLimit * (2*shape.qkvRows() + shape.keyHeads + 2*shape.valueHeads),
		deltaSlot:  slots,
		deltaCount: count,
	}
	if m.ple != nil {
		work.pleWords = residentVerifyLimit * m.ple.shape.width()
	}
	return work
}

func (s *deltaNetDecodeSession) draftDeltaWork(layer int) uint64 {
	work := s.draft.work
	return work.base + uint64(4*work.deltaWords*work.deltaSlot[layer])
}

func (s *deltaNetDecodeSession) draftPLEWork(slot int) uint64 {
	work := s.draft.work
	return work.base + uint64(4*(work.deltaWords*work.deltaCount+work.pleWords*slot))
}

func (s *deltaNetDecodeSession) saveDraftDeltaWork(layer, tokens int) error {
	m, v := s.model, s.draft
	d := m.delta
	shape := d.shape
	raw, keys, heads := int32(shape.qkvRows()*tokens), int32(shape.keyHeads*tokens), int32(shape.valueHeads*tokens)
	words := int(2*raw + keys + 2*heads)
	dst := s.draftDeltaWork(layer)
	const threads = 128
	return m.r.gpuLaunch(v.work.saveDelta, (words+threads-1)/threads, 1, threads,
		unsafe.Pointer(&d.qkv), unsafe.Pointer(&d.convOut), unsafe.Pointer(&d.dot), unsafe.Pointer(&d.decay), unsafe.Pointer(&d.beta),
		unsafe.Pointer(&dst), unsafe.Pointer(&raw), unsafe.Pointer(&keys), unsafe.Pointer(&heads))
}

func (s *deltaNetDecodeSession) saveDraftPLEWork(slot, tokens int) error {
	m, v := s.model, s.draft
	words := int32(m.ple.shape.width() * tokens)
	src, dst := m.residual.input, s.draftPLEWork(slot)
	const threads = 128
	return m.r.gpuLaunch(v.work.savePLE, (int(words)+threads-1)/threads, 1, threads,
		unsafe.Pointer(&src), unsafe.Pointer(&dst), unsafe.Pointer(&words))
}

func (s *deltaNetDecodeSession) restoreDraftPrefix(tokens, committed int) error {
	m := s.model
	r, d, shape := m.r, m.delta, m.delta.shape
	const threads = 128
	count, rows, keys, heads := int32(committed), int32(shape.qkvRows()), int32(shape.keyHeads), int32(shape.valueHeads)
	for layer, conv := range s.state {
		if conv == 0 {
			continue
		}
		qkv := s.draftDeltaWork(layer)
		convolved := qkv + uint64(4*int(rows)*tokens)
		dot := convolved + uint64(4*int(rows)*tokens)
		decay := dot + uint64(4*int(keys)*tokens)
		beta := decay + uint64(4*int(heads)*tokens)
		recurrent := conv + uint64(4*shape.historySize())
		if err := r.gpuLaunch(d.history, (int(rows)+threads-1)/threads, 1, threads,
			unsafe.Pointer(&qkv), unsafe.Pointer(&conv), unsafe.Pointer(&rows), unsafe.Pointer(&count)); err != nil {
			return err
		}
		recurKernel := d.recurrent
		if s.fp16Delta {
			recurKernel = d.recurrentFP16
		}
		if err := r.gpuLaunch(recurKernel, shape.valueHeads*4, 1, 64, unsafe.Pointer(&convolved), unsafe.Pointer(&dot),
			unsafe.Pointer(&decay), unsafe.Pointer(&beta), unsafe.Pointer(&recurrent), unsafe.Pointer(&d.gated),
			unsafe.Pointer(&keys), unsafe.Pointer(&heads), unsafe.Pointer(&rows), unsafe.Pointer(&count)); err != nil {
			return err
		}
	}
	return s.restoreDraftPLEPrefix(committed)
}

func (s *deltaNetDecodeSession) restoreDraftPrefixBankPath(tokens, committed int, packedNodes, bankFlag uint64) error {
	m, v := s.model, s.draft
	r, d, shape := m.r, m.delta, m.delta.shape
	const threads = 128
	count, rows, keys, heads := int32(committed), int32(shape.qkvRows()), int32(shape.keyHeads), int32(shape.valueHeads)
	histBytes := uint64(4 * shape.historySize())
	for layer, conv0 := range s.state {
		if conv0 == 0 {
			continue
		}
		conv1 := v.shadowConv[layer]
		recur0 := conv0 + histBytes
		recur1 := v.shadowRecurrent[layer]
		qkv := s.draftDeltaWork(layer)
		convolved := qkv + uint64(4*int(rows)*tokens)
		dot := convolved + uint64(4*int(rows)*tokens)
		decay := dot + uint64(4*int(keys)*tokens)
		beta := decay + uint64(4*int(heads)*tokens)
		if err := r.gpuLaunch(d.historyBankPath, (int(rows)+threads-1)/threads, 1, threads,
			unsafe.Pointer(&qkv), unsafe.Pointer(&conv0), unsafe.Pointer(&conv1), unsafe.Pointer(&bankFlag),
			unsafe.Pointer(&packedNodes), unsafe.Pointer(&rows), unsafe.Pointer(&count)); err != nil {
			return err
		}
		recurKernel := d.recurrentBankPath
		if s.fp16Delta {
			recurKernel = d.recurrentBankPathFP16
		}
		if err := r.gpuLaunch(recurKernel, shape.valueHeads*4, 1, 64, unsafe.Pointer(&convolved), unsafe.Pointer(&dot),
			unsafe.Pointer(&decay), unsafe.Pointer(&beta), unsafe.Pointer(&recur0), unsafe.Pointer(&recur1),
			unsafe.Pointer(&bankFlag), unsafe.Pointer(&packedNodes), unsafe.Pointer(&d.gated),
			unsafe.Pointer(&keys), unsafe.Pointer(&heads), unsafe.Pointer(&rows), unsafe.Pointer(&count)); err != nil {
			return err
		}
	}
	return s.restoreDraftPLEPrefixPath(committed, packedNodes)
}

func (s *deltaNetDecodeSession) restoreDraftPLEPrefix(committed int) error {
	const linearPackedNodes uint64 = 0x0706050403020100
	return s.restoreDraftPLEPrefixPath(committed, linearPackedNodes)
}

func (s *deltaNetDecodeSession) restoreDraftPLEPrefixPath(committed int, packedNodes uint64) error {
	m := s.model
	if m.ple == nil {
		return nil
	}
	r := m.r
	const threads = 128
	count := int32(committed)
	p := m.ple.shape
	width, historyWidth := int32(p.width()), int32((p.kernel-1)*p.ngram)
	for slot, layer := range m.routedDecode.pleLayers {
		src, history := s.draftPLEWork(slot), s.routed.history[layer]
		if history == 0 {
			continue
		}
		if m.prefillStack.pleHistoryPath != 0 {
			if err := r.gpuLaunch(m.prefillStack.pleHistoryPath, (int(width)+threads-1)/threads, 1, threads,
				unsafe.Pointer(&src), unsafe.Pointer(&history), unsafe.Pointer(&packedNodes),
				unsafe.Pointer(&width), unsafe.Pointer(&historyWidth), unsafe.Pointer(&count)); err != nil {
				return err
			}
			continue
		}
		if err := r.gpuLaunch(m.prefillStack.pleHistory, (int(width)+threads-1)/threads, 1, threads,
			unsafe.Pointer(&src), unsafe.Pointer(&history), unsafe.Pointer(&width), unsafe.Pointer(&historyWidth), unsafe.Pointer(&count)); err != nil {
			return err
		}
	}
	return nil
}
