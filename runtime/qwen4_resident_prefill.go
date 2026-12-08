package eosruntime

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"slices"
	"sync"

	"m31labs.dev/eos/runtime/backend"
)

func (m *Qwen4TextModel) residentSessionBytes(capacity int) int {
	// Estimate device state footprint (KV + FP16 sparse indexer keys + DeltaNet recurrent)
	// so --qwen4-prefix-cache-mib budgets GPU prefix snapshots accurately.
	kvHeadDim := m.cfg.HeadWidth
	if kvHeadDim <= 0 && m.cfg.AttentionHeads > 0 {
		kvHeadDim = m.cfg.HiddenSize / m.cfg.AttentionHeads
	}
	kvHeads := max(1, m.cfg.KVHeads)
	attnLayers, linearLayers := 0, 0
	for _, layer := range m.layers {
		if layer.attention != nil {
			attnLayers++
		} else if layer.linear != nil {
			linearLayers++
		}
	}
	headBytes := m.gpuKVFormat().HeadBytes(kvHeadDim)
	kvBytes := attnLayers * 2 * kvHeads * headBytes * capacity
	idxBytes := 0
	if m.supportsGPUSparseIndexer() && m.cfg.IndexerBlock > 0 && m.cfg.IndexerWidth > 0 {
		blocks := (capacity + m.cfg.IndexerBlock - 1) / m.cfg.IndexerBlock
		idxBytes = attnLayers * blocks * m.cfg.IndexerWidth * 2 // FP16 block keys
	}
	deltaBytes := linearLayers * max(1, m.cfg.HiddenSize) * 192
	return max(1, kvBytes+idxBytes+deltaBytes)
}

func nextResidentKVCap(reqCap, maxCap int) int {
	if reqCap >= maxCap {
		return maxCap
	}
	// Grow geometrically starting at 4096 so short chats use ~25 MiB while
	// long sessions scale cleanly up to 1,048,576 without over-allocating upfront.
	c := 4096
	for c < reqCap && c < maxCap {
		c *= 2
	}
	return min(c, maxCap)
}

func (m *Qwen4TextModel) residentMaxAttnLimit() int {
	maxCap := m.cfg.MaxPositions
	for _, layer := range m.layers {
		if a := layer.attention; a != nil {
			maxCap = min(maxCap, m.residentAttentionLimit(a))
		}
	}
	return maxCap
}

func (m *Qwen4TextModel) residentPrefixAllocCap(reqCap int, cache *qwen4PromptCache) int {
	maxCap := m.residentMaxAttnLimit()
	if cache == nil || cache.limit <= 0 {
		return min(reqCap, maxCap)
	}
	// If the backend supports GrowKV, start compact (next power of two >= reqCap)
	// and grow dynamically on multi-turn expansion instead of pre-allocating 1M upfront.
	if m.supportsGPUSparseIndexer() {
		return nextResidentKVCap(reqCap, maxCap)
	}
	if maxCap <= reqCap {
		return reqCap
	}
	allocCap := maxCap
	for allocCap > reqCap && m.residentSessionBytes(allocCap) > cache.limit {
		allocCap = max(reqCap, allocCap/2)
	}
	return allocCap
}

func (m *Qwen4TextModel) prepareResidentPrompt(ctx context.Context, prompt []int32, capacity int, enableMTP bool) (
	*Qwen4TextState, []float32, *qwen4DeviceDecode, error) {
	state, logits, device, _, err := m.prepareResidentPromptWithCache(ctx, prompt, capacity, enableMTP, nil)
	return state, logits, device, err
}

func (m *Qwen4TextModel) prepareResidentPromptWithCache(ctx context.Context, prompt []int32, capacity int, enableMTP bool,
	cache *qwen4PromptCache) (*Qwen4TextState, []float32, *qwen4DeviceDecode, int, error) {
	for _, layer := range m.layers {
		if a := layer.attention; a != nil && capacity > m.residentAttentionLimit(a) {
			return nil, nil, nil, 0, nil
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, nil, nil, 0, err
	}
	var state *Qwen4TextState
	var device *qwen4DeviceDecode
	var stack backend.Qwen4ResidentPrefillSession
	start := 0
	allocCap := capacity
	maxAttn := m.residentMaxAttnLimit()
	if !enableMTP && cache != nil && cache.limit > 0 {
		if resume := cache.matchResident(prompt, capacity, true); resume != nil {
			clonedDev, cloneErr := cloneDeviceDecode(resume.device, m)
			if cloneErr == nil {
				growOK := true
				targetCap := resume.capacity
				if capacity > targetCap {
					if growable, ok := clonedDev.delta.(backend.Qwen4GrowableKVSession); ok {
						newCap := nextResidentKVCap(capacity, maxAttn)
						if err := growable.GrowKV(newCap); err == nil {
							targetCap = newCap
						} else {
							growOK = false
						}
					} else {
						growOK = false
					}
				}
				if growOK {
					if st, ok := clonedDev.routed.(backend.Qwen4ResidentPrefillSession); ok {
						state = resume.state.clonePromptState()
						device = clonedDev
						stack = st
						start = len(resume.tokens)
						allocCap = targetCap
						if start == len(prompt) && len(resume.logits) != 0 {
							if m.dflashSelector != nil {
								if df, ok := device.delta.(backend.Qwen4DFlashSession); ok {
									if ready, dfErr := df.StartResidentDFlash(); dfErr == nil && ready {
										device.dflash = df
									}
								}
							}
							return state, slices.Clone(resume.logits), device, allocCap, nil
						}
						ready, err := stack.StartResidentPrefill()
						if err != nil {
							return nil, nil, device, 0, err
						}
						if !ready {
							_ = device.delta.Close()
							state, device, stack, start = nil, nil, nil, 0
						} else if m.dflashSelector != nil {
							if df, ok := device.delta.(backend.Qwen4DFlashSession); ok {
								if dfReady, dfErr := df.StartResidentDFlash(); dfErr == nil && dfReady {
									device.dflash = df
								}
							}
						}
					} else {
						_ = clonedDev.delta.Close()
					}
				} else {
					_ = clonedDev.delta.Close()
				}
			}
		}
	}
	if device == nil {
		allocCap = m.residentPrefixAllocCap(capacity, cache)
		zero, _ := m.denseDecode.(backend.DeltaNetZeroDecodeExecutor)
		state = m.newTextState(zero != nil)
		var err error
		device, err = m.startDeviceDecode(state, allocCap, zero)
		if err != nil {
			return nil, nil, nil, 0, fmt.Errorf("start Qwen4 resident prompt state: %w", err)
		}
		var ok bool
		stack, ok = device.routed.(backend.Qwen4ResidentPrefillSession)
		if !ok {
			return nil, nil, nil, 0, device.delta.Close()
		}
		ready, err := stack.StartResidentPrefill()
		if err != nil {
			return nil, nil, device, 0, err
		}
		if !ready {
			return nil, nil, nil, 0, device.delta.Close()
		}
		if enableMTP {
			mtp, ok := device.delta.(backend.Qwen4MTPSession)
			if !ok {
				return nil, nil, device, 0, fmt.Errorf("device session cannot run resident MTP")
			}
			ready, err := mtp.StartResidentMTP(allocCap)
			if err != nil {
				return nil, nil, device, 0, err
			}
			if ready {
				device.mtp = mtp
			}
		} else if m.dflashSelector != nil {
			if df, ok := device.delta.(backend.Qwen4DFlashSession); ok {
				ready, err := df.StartResidentDFlash()
				if err != nil {
					return nil, nil, device, 0, err
				}
				if ready {
					device.dflash = df
				}
			}
		}
	}

	lastStreams := make([]float32, m.cfg.HiddenSize*m.cfg.ResidualStreams)
	wordRows := make(map[int32][]float32)
	ngramRows := make([]map[int64][]float32, len(device.pleLayers))
	for i := range ngramRows {
		ngramRows[i] = make(map[int64][]float32)
	}
	type prefillPreparedBlock struct {
		start, end int
		input      []float32
		rotary     []float32
		ple        [][]float32
		err        error
	}
	prepareBlock := func(blkStart, blkEnd int) prefillPreparedBlock {
		res := prefillPreparedBlock{start: blkStart, end: blkEnd}
		if err := ctx.Err(); err != nil {
			res.err = err
			return res
		}
		if len(wordRows) > 8192 {
			clear(wordRows)
		}
		for i := range ngramRows {
			if len(ngramRows[i]) > 8192 {
				clear(ngramRows[i])
			}
		}
		tokens := prompt[blkStart:blkEnd]
		if m.prefetchPLE != nil {
			if err := m.stageResidentPrefillPLE(tokens, state, device.pleLayers); err != nil {
				res.err = fmt.Errorf("prefetch Qwen4 prompt n-gram rows: %w", err)
				return res
			}
		}
		var input []float32
		var inputErr error
		var rotary []float32
		var preWg sync.WaitGroup
		preWg.Go(func() {
			input, inputErr = m.gatherPrefillEmbeddings(m.read, tokens, wordRows)
		})
		if a := device.rotary; a != nil {
			rotary = make([]float32, 0, len(tokens)*2*len(a.invFrequency))
			for pos := blkStart; pos < blkEnd; pos++ {
				sine, cosine := a.rotary(pos)
				rotary = append(rotary, sine...)
				rotary = append(rotary, cosine...)
			}
		}
		ple := make([][]float32, len(device.pleLayers))
		var pleErr error
		for i, layer := range device.pleLayers {
			p, boundary := m.layers[layer].ple, &state.layers[layer].ple
			width := p.embedWidth
			ple[i] = make([]float32, len(tokens)*width)
			if (m.preparedPLEBatch != nil || m.preparedPLERead != nil) && len(tokens) >= 64 {
				err := gatherResidentPLEBatch(ctx, m.preparedPLEBatch, m.preparedPLERead, p, boundary, tokens, ple[i])
				if err == nil {
					continue
				}
				if !errors.Is(err, fs.ErrNotExist) {
					pleErr = fmt.Errorf("Qwen4 layer %d prefill embedding: %w", layer, err)
					break
				}
			}
			for t, token := range tokens {
				if err := p.readEmbeddingsCached(ple[i][t*width:(t+1)*width], int(token), boundary.tokens, ngramRows[i]); err != nil {
					pleErr = fmt.Errorf("Qwen4 layer %d prefill embedding: %w", layer, err)
					break
				}
				p.recordToken(boundary, int(token))
			}
			if pleErr != nil {
				break
			}
		}
		preWg.Wait()
		if inputErr != nil {
			res.err = inputErr
			return res
		}
		if pleErr != nil {
			res.err = pleErr
			return res
		}
		res.input = input
		res.rotary = rotary
		res.ple = ple
		return res
	}
	if start < len(prompt) {
		cur := prepareBlock(start, min(start+m.prefillBlockSize, len(prompt)))
		for {
			if cur.err != nil {
				return nil, nil, device, 0, cur.err
			}
			var nextCh chan prefillPreparedBlock
			if cur.end < len(prompt) {
				nextStart := cur.end
				nextEnd := min(nextStart+m.prefillBlockSize, len(prompt))
				nextCh = make(chan prefillPreparedBlock, 1)
				go func() {
					nextCh <- prepareBlock(nextStart, nextEnd)
				}()
			}
			var blockLast []float32
			if cur.end == len(prompt) {
				blockLast = lastStreams
			}
			gpuErr := stack.ForwardResidentPrefill(blockLast, cur.input, cur.rotary, cur.ple)
			if gpuErr != nil {
				if nextCh != nil {
					<-nextCh
				}
				return nil, nil, device, 0, fmt.Errorf("Qwen4 resident prefill at token %d: %w", cur.start, gpuErr)
			}
			if nextCh == nil {
				break
			}
			cur = <-nextCh
		}
	}
	state.position = len(prompt)
	for i := range state.layers {
		if l := state.layers[i].linear; l != nil {
			l.position = state.position
		} else {
			state.layers[i].attention.position = state.position
		}
	}
	logits := make([]float32, m.cfg.VocabSize)
	if err := m.projectLogits(logits, lastStreams, make([]float32, m.cfg.HiddenSize)); err != nil {
		return nil, nil, device, 0, err
	}
	return state, logits, device, allocCap, nil
}

func gatherResidentPLE(ctx context.Context, read Qwen4TensorReader, p *qwen4PLE, boundary *qwen4PLEState, tokens []int32, output []float32) error {
	return gatherResidentPLEBatch(ctx, nil, read, p, boundary, tokens, output)
}

func gatherResidentPLEBatch(ctx context.Context, batch Qwen4TensorBatchReader, read Qwen4TensorReader, p *qwen4PLE, boundary *qwen4PLEState, tokens []int32, output []float32) error {
	past := len(boundary.tokens)
	positions := make([]int, past+len(tokens))
	copy(positions, boundary.tokens)
	for i, token := range tokens {
		positions[past+i] = int(token)
	}
	heads := len(p.sizes)
	headWidth := p.embedWidth / heads
	totalTasks := len(tokens) * heads

	// Deduplicate repeated (bigram/trigram) row IDs across the block so each
	// unique row is read and decoded once, then copied to any duplicate slots.
	type dupCopy struct {
		dstOff int
		srcOff int
	}
	seen := make(map[int64]int, totalTasks)
	uniqueReqs := make([]Qwen4TensorRow, 0, totalTasks)
	uniqueOffs := make([]int, 0, totalTasks)
	var dups []dupCopy
	for t := range tokens {
		i := past + t
		prev := positions[max(0, i+1-p.ngram):i]
		rows := p.rows(positions[i], prev)
		baseOff := t * p.embedWidth
		for h, rowID := range rows {
			off := baseOff + h*headWidth
			if srcOff, ok := seen[rowID]; ok {
				dups = append(dups, dupCopy{dstOff: off, srcOff: srcOff})
			} else {
				seen[rowID] = off
				uniqueReqs = append(uniqueReqs, p.embeddingRow(rowID))
				uniqueOffs = append(uniqueOffs, off)
			}
		}
	}

	if err := ctx.Err(); err != nil {
		return err
	}
	if batch != nil {
		fetched, err := batch(uniqueReqs)
		if err != nil {
			return err
		}
		wantShape := []int64{int64(headWidth)}
		for i, data := range fetched {
			if !slices.Equal(data.Shape, wantShape) {
				return fmt.Errorf("Qwen4 tensor %q shape %v, want %v", uniqueReqs[i].Tensor, data.Shape, wantShape)
			}
			off := uniqueOffs[i]
			if err := decodeSafeTensorFloat32Into(output[off:off+headWidth], data); err != nil {
				return err
			}
		}
	} else {
		// Empirically optimal worker count for parallel pread without thread thrashing.
		const maxWorkers = 16
		workers := min(maxWorkers, len(uniqueReqs))
		var failures [maxWorkers]error
		var group sync.WaitGroup
		for worker := range workers {
			group.Go(func() {
				for idx := worker; idx < len(uniqueReqs); idx += workers {
					if err := ctx.Err(); err != nil {
						failures[worker] = err
						return
					}
					req := uniqueReqs[idx]
					off := uniqueOffs[idx]
					if err := qwen4TensorInto(output[off:off+headWidth], read, req.Tensor, &req.Index, int64(headWidth)); err != nil {
						failures[worker] = err
						return
					}
				}
			})
		}
		group.Wait()
		for _, err := range failures {
			if err != nil {
				return err
			}
		}
	}
	for _, d := range dups {
		copy(output[d.dstOff:d.dstOff+headWidth], output[d.srcOff:d.srcOff+headWidth])
	}
	boundary.tokens = append(boundary.tokens[:0], positions[max(0, len(positions)+1-p.ngram):]...)
	return nil
}

func (m *Qwen4TextModel) stageResidentPrefillPLE(tokens []int32, state *Qwen4TextState, layers []int) error {
	var rows []Qwen4TensorRow
	for _, layer := range layers {
		p := m.layers[layer].ple
		// Advance a copy of the token history. The actual device inputs still
		// use the decoder's original history below.
		history := qwen4PLEState{tokens: slices.Clone(state.layers[layer].ple.tokens)}
		for _, token := range tokens {
			for _, row := range p.rows(int(token), history.tokens) {
				rows = append(rows, p.embeddingRow(row))
			}
			p.recordToken(&history, int(token))
		}
	}
	return m.prefetchPLE(rows)
}

func (m *Qwen4TextModel) gatherPrefillEmbeddings(read Qwen4TensorReader, tokens []int32, rows map[int32][]float32) ([]float32, error) {
	hidden := m.cfg.HiddenSize
	var missing []int32
	seenMissing := make(map[int32]struct{})
	for _, token := range tokens {
		if token < 0 || int(token) >= m.cfg.VocabSize {
			return nil, fmt.Errorf("invalid Qwen4 prompt token %d", token)
		}
		if _, ok := rows[token]; !ok {
			if _, dup := seenMissing[token]; !dup {
				seenMissing[token] = struct{}{}
				missing = append(missing, token)
			}
		}
	}
	if len(missing) >= 8 && m.preparedPLEBatch != nil {
		reqs := make([]Qwen4TensorRow, len(missing))
		for idx, token := range missing {
			reqs[idx] = Qwen4TensorRow{Tensor: qwen4LanguageModel + "embed_tokens.weight", Index: int64(token)}
		}
		fetched, err := m.preparedPLEBatch(reqs)
		if err == nil {
			wantShape := []int64{int64(hidden)}
			for idx, data := range fetched {
				if !slices.Equal(data.Shape, wantShape) {
					return nil, fmt.Errorf("Qwen4 tensor %q shape %v, want %v", reqs[idx].Tensor, data.Shape, wantShape)
				}
				values, err := decodeSafeTensorFloat32Values(data)
				if err != nil {
					return nil, err
				}
				rows[missing[idx]] = values
			}
			missing = nil
		} else if !errors.Is(err, fs.ErrNotExist) {
			return nil, err
		}
	}
	if len(missing) >= 8 {
		fetched := make([][]float32, len(missing))
		const maxWorkers = 16
		workers := min(maxWorkers, len(missing))
		var failures [maxWorkers]error
		var wg sync.WaitGroup
		for worker := range workers {
			wg.Go(func() {
				for idx := worker; idx < len(missing); idx += workers {
					row := int64(missing[idx])
					values, err := qwen4Tensor(read, qwen4LanguageModel+"embed_tokens.weight", &row, int64(hidden))
					if err != nil {
						failures[worker] = err
						return
					}
					fetched[idx] = values
				}
			})
		}
		wg.Wait()
		for _, err := range failures {
			if err != nil {
				return nil, err
			}
		}
		for idx, token := range missing {
			rows[token] = fetched[idx]
		}
	} else {
		for _, token := range missing {
			row := int64(token)
			values, err := qwen4Tensor(read, qwen4LanguageModel+"embed_tokens.weight", &row, int64(hidden))
			if err != nil {
				return nil, err
			}
			rows[token] = values
		}
	}
	input := make([]float32, len(tokens)*hidden)
	for i, token := range tokens {
		copy(input[i*hidden:], rows[token])
	}
	return input, nil
}
