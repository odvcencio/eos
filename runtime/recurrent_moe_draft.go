package eosruntime

import (
	"errors"
	"fmt"
	"io/fs"
	"slices"
	"sync"

	"m31labs.dev/eos/runtime/backend"
)

func recurrentMoEPromptDraft(history []int32, limit int) []int32 {
	for width := min(8, len(history)-1); width >= 3; width-- {
		suffix := history[len(history)-width:]
		for start := len(history) - width - 1; start >= 0; start-- {
			end := start + width
			if slices.Equal(history[start:end], suffix) {
				return history[end:min(len(history), end+limit)]
			}
		}
	}
	return nil
}

type recurrentMoEDraftPrefetch struct {
	tokens   []int32
	position int
	embeds   [][]float32
	ple      [][][]float32 // [tokenSlot][pleLayerIdx][]float32
	errs     [][]error     // [tokenSlot][pleLayerIdx]error (disjoint per slot -> race-free)
	wg       sync.WaitGroup
}

func (p *recurrentMoEDraftPrefetch) wait() {
	if p != nil {
		p.wg.Wait()
	}
}

func (m *RecurrentMoETextModel) draftPLEReader() RecurrentMoETensorReader {
	if m.preparedPLERead != nil {
		return m.preparedPLERead
	}
	return m.draftRead
}

func (m *RecurrentMoETextModel) startDraftPrefetch(token int32, embed []float32, state *RecurrentMoETextState, device *recurrentMoEDeviceDecode) *recurrentMoEDraftPrefetch {
	pre := &recurrentMoEDraftPrefetch{
		tokens:   []int32{token},
		position: state.position,
		embeds:   [][]float32{embed},
	}
	if len(device.pleLayers) == 0 {
		return pre
	}
	layerBufs := make([][]float32, len(device.pleLayers))
	slotErrs := make([]error, len(device.pleLayers))
	pre.ple = [][][]float32{layerBufs}
	pre.errs = [][]error{slotErrs}
	read := m.draftPLEReader()
	batch := m.preparedPLEBatch
	for i, layer := range device.pleLayers {
		p := m.layers[layer].ple
		prev := slices.Clone(state.layers[layer].ple.tokens)
		buf := make([]float32, p.embedWidth)
		layerBufs[i] = buf
		pre.wg.Go(func() {
			if batch != nil {
				if err := p.readEmbeddingsBatch(batch, buf, int(token), prev); err == nil {
					return
				} else if !errors.Is(err, fs.ErrNotExist) {
					slotErrs[i] = err
					return
				}
			}
			if err := p.readEmbeddingsParallel(read, buf, int(token), prev); err != nil {
				slotErrs[i] = err
			}
		})
	}
	return pre
}

// startDraftPrefetchNext overlaps the next draft candidate's 16 PLE reads with step >= 1 GPU MTP draft.
func (m *RecurrentMoETextModel) startDraftPrefetchNext(pre *recurrentMoEDraftPrefetch, token int32, embed []float32, state *RecurrentMoETextState, device *recurrentMoEDeviceDecode) {
	if pre == nil {
		return
	}
	slot := len(pre.tokens)
	pre.tokens = append(pre.tokens, token)
	pre.embeds = append(pre.embeds, embed)
	if len(device.pleLayers) == 0 {
		return
	}
	layerBufs := make([][]float32, len(device.pleLayers))
	slotErrs := make([]error, len(device.pleLayers))
	pre.ple = append(pre.ple, layerBufs)
	pre.errs = append(pre.errs, slotErrs)
	read := m.draftPLEReader()
	batch := m.preparedPLEBatch
	for i, layer := range device.pleLayers {
		p := m.layers[layer].ple
		history := recurrentMoEPLEState{tokens: slices.Clone(state.layers[layer].ple.tokens)}
		for prevIdx := 0; prevIdx < slot; prevIdx++ {
			p.recordToken(&history, int(pre.tokens[prevIdx]))
		}
		prev := history.tokens
		buf := make([]float32, p.embedWidth)
		layerBufs[i] = buf
		pre.wg.Go(func() {
			if batch != nil {
				if err := p.readEmbeddingsBatch(batch, buf, int(token), prev); err == nil {
					return
				} else if !errors.Is(err, fs.ErrNotExist) {
					slotErrs[i] = err
					return
				}
			}
			if err := p.readEmbeddingsParallel(read, buf, int(token), prev); err != nil {
				slotErrs[i] = err
			}
		})
	}
}

func (m *RecurrentMoETextModel) preparePromptDraftInputs(current int32, draft []int32, state *RecurrentMoETextState,
	device *recurrentMoEDeviceDecode) (tokens []int32, input []float32, rotary []float32, embeddings [][]float32, err error) {
	pre := state.draftPre
	state.draftPre = nil
	n := 1 + len(draft)
	if n > backend.RecurrentMoEMaxDraftTokens+1 {
		n = backend.RecurrentMoEMaxDraftTokens + 1
	}
	tokens = make([]int32, n)
	tokens[0] = current
	copy(tokens[1:], draft)
	matchedPre := 0
	if pre != nil && pre.position == state.position {
		for matchedPre < len(pre.tokens) && matchedPre < n && pre.tokens[matchedPre] == tokens[matchedPre] {
			matchedPre++
		}
		if matchedPre == 0 {
			pre.wait()
			pre = nil
		}
	} else if pre != nil {
		pre.wait()
		pre = nil
	}
	if pleCount := len(device.pleLayers); pleCount != 0 {
		if cap(device.verifyPLE) < pleCount {
			device.verifyPLE = make([][]float32, pleCount)
		}
		embeddings = device.verifyPLE[:pleCount]
	}
	var inputErr error
	var wg sync.WaitGroup
	wg.Go(func() {
		rows := make(map[int32][]float32, n)
		for k := range matchedPre {
			if len(pre.embeds[k]) == m.cfg.HiddenSize {
				rows[pre.tokens[k]] = pre.embeds[k]
			}
		}
		input, inputErr = m.gatherPrefillEmbeddings(m.draftRead, tokens, rows)
	})
	var pleErrs []error
	if len(device.pleLayers) != 0 {
		read := m.draftPLEReader()
		type pleTask struct {
			layerIdx int
			p        *recurrentMoEPLE
			dst      []float32
			row      RecurrentMoETensorRow
			width    int
		}
		var tasks []pleTask
		totalPLEFloats := 0
		for _, layer := range device.pleLayers {
			totalPLEFloats += n * m.layers[layer].ple.embedWidth
		}
		if cap(device.verifyPLEFlat) < totalPLEFloats {
			device.verifyPLEFlat = make([]float32, totalPLEFloats)
		}
		pleFlat := device.verifyPLEFlat[:totalPLEFloats]
		flatOff := 0
		for i, layer := range device.pleLayers {
			p := m.layers[layer].ple
			width := p.embedWidth
			buf := pleFlat[flatOff : flatOff+n*width]
			flatOff += n * width
			embeddings[i] = buf
			if matchedPre >= n {
				continue
			}
			history := recurrentMoEPLEState{tokens: slices.Clone(state.layers[layer].ple.tokens)}
			for t := 0; t < matchedPre; t++ {
				p.recordToken(&history, int(tokens[t]))
			}
			headWidth := width / len(p.sizes)
			for t := matchedPre; t < n; t++ {
				rows := p.rows(int(tokens[t]), history.tokens)
				for h, r := range rows {
					off := t*width + h*headWidth
					tasks = append(tasks, pleTask{
						layerIdx: i, p: p, dst: buf[off : off+headWidth],
						row: p.embeddingRow(r), width: headWidth,
					})
				}
				p.recordToken(&history, int(tokens[t]))
			}
		}
		if len(tasks) > 0 {
			if batch := m.preparedPLEBatch; batch != nil {
				pleErrs = make([]error, 1)
				wg.Go(func() {
					reqs := make([]RecurrentMoETensorRow, len(tasks))
					for idx, task := range tasks {
						reqs[idx] = task.row
					}
					fetched, err := batch(reqs)
					if err == nil {
						for idx, data := range fetched {
							task := tasks[idx]
							if !slices.Equal(data.Shape, []int64{int64(task.width)}) {
								pleErrs[0] = fmt.Errorf("RecurrentMoE tensor %q shape %v, want [%d]", task.row.Tensor, data.Shape, task.width)
								return
							}
							if err := decodeSafeTensorFloat32Into(task.dst, data); err != nil {
								pleErrs[0] = err
								return
							}
						}
						return
					}
					if !errors.Is(err, fs.ErrNotExist) {
						pleErrs[0] = err
						return
					}
					for _, task := range tasks {
						if err := recurrentMoETensorInto(task.dst, read, task.row.Tensor, &task.row.Index, int64(task.width)); err != nil {
							pleErrs[0] = err
							return
						}
					}
				})
			} else {
				const maxWorkers = 16
				workers := min(maxWorkers, len(tasks))
				pleErrs = make([]error, workers)
				for worker := range workers {
					wg.Go(func() {
						for idx := worker; idx < len(tasks); idx += workers {
							task := tasks[idx]
							if err := recurrentMoETensorInto(task.dst, read, task.row.Tensor, &task.row.Index, int64(task.width)); err != nil {
								pleErrs[worker] = err
								return
							}
						}
					})
				}
			}
		}
	}
	var rotaryBuf []float32
	if a := device.rotary; a != nil {
		rotStep := 2 * len(a.invFrequency)
		needRot := n * rotStep
		if cap(device.verifyRotary) < needRot {
			device.verifyRotary = make([]float32, needRot)
		}
		rotaryBuf = device.verifyRotary[:0]
		for t := range n {
			sine, cosine := a.rotary(state.position + t)
			rotaryBuf = append(rotaryBuf, sine...)
			rotaryBuf = append(rotaryBuf, cosine...)
		}
	}
	wg.Wait()
	if pre != nil {
		pre.wait()
		for t := range matchedPre {
			if t >= len(pre.errs) {
				break
			}
			for _, err := range pre.errs[t] {
				if err != nil {
					if errors.Is(err, fs.ErrNotExist) {
						return nil, nil, nil, nil, nil
					}
					return nil, nil, nil, nil, err
				}
			}
		}
		for i, layer := range device.pleLayers {
			width := m.layers[layer].ple.embedWidth
			for t := range matchedPre {
				if t >= len(pre.ple) {
					break
				}
				copy(embeddings[i][t*width:(t+1)*width], pre.ple[t][i])
			}
		}
	}
	if errors.Is(inputErr, fs.ErrNotExist) {
		return nil, nil, nil, nil, nil
	}
	if inputErr != nil {
		return nil, nil, nil, nil, inputErr
	}
	for _, err := range pleErrs {
		if errors.Is(err, fs.ErrNotExist) {
			return nil, nil, nil, nil, nil
		}
		if err != nil {
			return nil, nil, nil, nil, err
		}
	}
	return tokens, input, rotaryBuf, embeddings, nil
}

func (m *RecurrentMoETextModel) verifyPromptDraft(current int32, draft []int32, state *RecurrentMoETextState,
	device *recurrentMoEDeviceDecode, verifier backend.RecurrentMoEDraftSession) ([]int32, error) {
	tokens, input, rotary, embeddings, err := m.preparePromptDraftInputs(current, draft, state, device)
	if err != nil || len(tokens) == 0 {
		return nil, err
	}
	reply, err := verifier.VerifyResidentDraft(input, rotary, embeddings, draft)
	if err != nil || len(reply) == 0 {
		return nil, err
	}
	m.advanceRoutedTextState(state, device, tokens[:len(reply)])
	state.position += len(reply)
	return reply, nil
}

func (m *RecurrentMoETextModel) verifyPromptDraftTree(tree backend.RecurrentMoEDraftTree, state *RecurrentMoETextState,
	device *recurrentMoEDeviceDecode, verifier backend.RecurrentMoEDraftTreeSession) ([]int32, error) {
	pre := state.draftPre
	state.draftPre = nil
	n := len(tree.Tokens)
	if n < 2 {
		if pre != nil {
			pre.wait()
		}
		return nil, nil
	}
	matchedRoot := pre != nil && pre.position == state.position && len(pre.tokens) > 0 && pre.tokens[0] == tree.Tokens[0]
	if !matchedRoot && pre != nil {
		pre.wait()
		pre = nil
	}
	var embeddings [][]float32
	if pleCount := len(device.pleLayers); pleCount != 0 {
		if cap(device.verifyPLE) < pleCount {
			device.verifyPLE = make([][]float32, pleCount)
		}
		embeddings = device.verifyPLE[:pleCount]
	}
	var input []float32
	var inputErr error
	var wg sync.WaitGroup
	wg.Go(func() {
		var rows map[int32][]float32
		if matchedRoot && len(pre.embeds[0]) == m.cfg.HiddenSize {
			rows = map[int32][]float32{pre.tokens[0]: pre.embeds[0]}
		}
		input, inputErr = m.gatherPrefillEmbeddings(m.draftRead, tree.Tokens, rows)
	})
	var pleErrs []error
	if len(device.pleLayers) != 0 {
		read := m.draftPLEReader()
		type pleTask struct {
			p     *recurrentMoEPLE
			dst   []float32
			row   RecurrentMoETensorRow
			width int
		}
		var tasks []pleTask
		totalPLEFloats := 0
		for _, layer := range device.pleLayers {
			totalPLEFloats += n * m.layers[layer].ple.embedWidth
		}
		if cap(device.verifyPLEFlat) < totalPLEFloats {
			device.verifyPLEFlat = make([]float32, totalPLEFloats)
		}
		pleFlat := device.verifyPLEFlat[:totalPLEFloats]
		flatOff := 0
		nodeHist := make([]recurrentMoEPLEState, n)
		startNode := 0
		if matchedRoot {
			startNode = 1
		}
		for i, layer := range device.pleLayers {
			p := m.layers[layer].ple
			width := p.embedWidth
			buf := pleFlat[flatOff : flatOff+n*width]
			flatOff += n * width
			embeddings[i] = buf
			nodeHist[0] = recurrentMoEPLEState{tokens: slices.Clone(state.layers[layer].ple.tokens)}
			headWidth := width / len(p.sizes)
			for t := range n {
				if t > 0 {
					nodeHist[t] = recurrentMoEPLEState{tokens: slices.Clone(nodeHist[tree.Parents[t]].tokens)}
				}
				if t >= startNode {
					rows := p.rows(int(tree.Tokens[t]), nodeHist[t].tokens)
					for h, r := range rows {
						off := t*width + h*headWidth
						tasks = append(tasks, pleTask{p: p, dst: buf[off : off+headWidth], row: p.embeddingRow(r), width: headWidth})
					}
				}
				p.recordToken(&nodeHist[t], int(tree.Tokens[t]))
			}
		}
		if len(tasks) > 0 {
			if batch := m.preparedPLEBatch; batch != nil {
				pleErrs = make([]error, 1)
				wg.Go(func() {
					reqs := make([]RecurrentMoETensorRow, len(tasks))
					for idx, task := range tasks {
						reqs[idx] = task.row
					}
					fetched, err := batch(reqs)
					if err == nil {
						for idx, data := range fetched {
							task := tasks[idx]
							if !slices.Equal(data.Shape, []int64{int64(task.width)}) {
								pleErrs[0] = fmt.Errorf("RecurrentMoE tensor %q shape %v, want [%d]", task.row.Tensor, data.Shape, task.width)
								return
							}
							if err := decodeSafeTensorFloat32Into(task.dst, data); err != nil {
								pleErrs[0] = err
								return
							}
						}
						return
					}
					if !errors.Is(err, fs.ErrNotExist) {
						pleErrs[0] = err
						return
					}
					for _, task := range tasks {
						if err := recurrentMoETensorInto(task.dst, read, task.row.Tensor, &task.row.Index, int64(task.width)); err != nil {
							pleErrs[0] = err
							return
						}
					}
				})
			} else {
				const maxWorkers = 16
				workers := min(maxWorkers, len(tasks))
				pleErrs = make([]error, workers)
				for worker := range workers {
					wg.Go(func() {
						for idx := worker; idx < len(tasks); idx += workers {
							task := tasks[idx]
							if err := recurrentMoETensorInto(task.dst, read, task.row.Tensor, &task.row.Index, int64(task.width)); err != nil {
								pleErrs[worker] = err
								return
							}
						}
					})
				}
			}
		}
	}
	var rotary []float32
	if a := device.rotary; a != nil {
		needRot := n * 2 * len(a.invFrequency)
		if cap(device.verifyRotary) < needRot {
			device.verifyRotary = make([]float32, needRot)
		}
		rotary = device.verifyRotary[:0]
		for t := range n {
			sine, cosine := a.rotary(state.position + int(tree.Depths[t]))
			rotary = append(rotary, sine...)
			rotary = append(rotary, cosine...)
		}
	}
	wg.Wait()
	if matchedRoot {
		pre.wait()
		if len(pre.errs) > 0 {
			for _, err := range pre.errs[0] {
				if err != nil {
					if errors.Is(err, fs.ErrNotExist) {
						return nil, nil
					}
					return nil, err
				}
			}
		}
		if len(pre.ple) > 0 {
			for i, layer := range device.pleLayers {
				width := m.layers[layer].ple.embedWidth
				copy(embeddings[i][:width], pre.ple[0][i])
			}
		}
	}
	if errors.Is(inputErr, fs.ErrNotExist) {
		return nil, nil
	}
	if inputErr != nil {
		return nil, inputErr
	}
	for _, err := range pleErrs {
		if errors.Is(err, fs.ErrNotExist) {
			return nil, nil
		}
		if err != nil {
			return nil, err
		}
	}
	reply, err := verifier.VerifyResidentDraftTree(input, rotary, embeddings, tree)
	if err != nil || len(reply) == 0 {
		return nil, err
	}
	var consumedBuf [backend.RecurrentMoEMaxDraftTokens + 1]int32
	consumedBuf[0] = tree.Tokens[0]
	copy(consumedBuf[1:], reply[:len(reply)-1])
	m.advanceRoutedTextState(state, device, consumedBuf[:len(reply)])
	state.position += len(reply)
	return reply, nil
}
