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

func (m *RecurrentMoETextModel) residentSessionBytes(capacity int) int {
	// Estimate device state footprint (KV + FP16 sparse indexer keys + DeltaNet recurrent)
	// so --recurrent-moe-prefix-cache-mib budgets GPU prefix snapshots accurately.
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

func (m *RecurrentMoETextModel) residentMaxAttnLimit() int {
	maxCap := m.cfg.MaxPositions
	for _, layer := range m.layers {
		if a := layer.attention; a != nil {
			maxCap = min(maxCap, m.residentAttentionLimit(a))
		}
	}
	return maxCap
}

func (m *RecurrentMoETextModel) residentPrefixAllocCap(reqCap int, cache *recurrentMoEPromptCache) int {
	maxCap := m.residentMaxAttnLimit()
	if cache == nil || cache.limit <= 0 {
		return min(reqCap, maxCap)
	}
	// If the backend supports GrowKV, start compact (next power of two >= reqCap)
	// and grow dynamically on multi-turn expansion instead of pre-allocating 1M upfront.
	if m.supportsGPUSparseIndexer() {
		target := nextResidentKVCap(reqCap, maxCap)
		if m.residentSessionBytes(target) > cache.limit {
			return min(reqCap, maxCap)
		}
		return target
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

func (m *RecurrentMoETextModel) prepareResidentPrompt(ctx context.Context, prompt []int32, capacity int, enableMTP bool) (
	*RecurrentMoETextState, []float32, *recurrentMoEDeviceDecode, error) {
	state, logits, device, _, err := m.prepareResidentPromptWithCache(ctx, prompt, capacity, enableMTP, nil)
	return state, logits, device, err
}

func (m *RecurrentMoETextModel) prepareResidentPromptWithCache(ctx context.Context, prompt []int32, capacity int, enableMTP bool,
	cache *recurrentMoEPromptCache) (*RecurrentMoETextState, []float32, *recurrentMoEDeviceDecode, int, error) {
	return m.prepareResidentPromptInterleaved(ctx, prompt, capacity, enableMTP, cache, nil)
}

func (m *RecurrentMoETextModel) prepareResidentPromptInterleaved(ctx context.Context, prompt []int32, capacity int, enableMTP bool,
	cache *recurrentMoEPromptCache, betweenBlocks func()) (*RecurrentMoETextState, []float32, *recurrentMoEDeviceDecode, int, error) {
	return m.prepareResidentReadout(ctx, prompt, capacity, enableMTP, cache, betweenBlocks, nil)
}

// Single-stream greedy serving can return just the device's first choice.
// Sampling, constraints, scoring and cloneable caches still need all logits.
func (m *RecurrentMoETextModel) prepareResidentReadout(ctx context.Context, prompt []int32, capacity int, enableMTP bool,
	cache *recurrentMoEPromptCache, betweenBlocks func(), first *int32) (*RecurrentMoETextState, []float32, *recurrentMoEDeviceDecode, int, error) {
	for _, layer := range m.layers {
		if a := layer.attention; a != nil && capacity > m.residentAttentionLimit(a) {
			return nil, nil, nil, 0, nil
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, nil, nil, 0, err
	}
	var state *RecurrentMoETextState
	var device *recurrentMoEDeviceDecode
	var stack backend.RecurrentMoEResidentPrefillSession
	start := 0
	retry := false
	allocCap := capacity
	maxAttn := m.residentMaxAttnLimit()
	archiveCut := 0
	if cache != nil && cache.shared != nil && cache.archiveTokens > 0 && cache.archiveTokens < len(prompt) {
		align := max(1, m.cfg.IndexerBlock)
		archiveCut = cache.archiveTokens / align * align
	}
	if !enableMTP && cache != nil && cache.moveOnly {
		cache.resumed = 0
		if cache.shared != nil {
			resume, err := cache.shared.resumeAt(prompt, capacity, archiveCut, m.prefillBlockSize)
			if err != nil {
				return nil, nil, nil, 0, err
			}
			if resume != nil {
				device, state = resume.device, resume.state
				stack = device.routed.(backend.RecurrentMoEResidentPrefillSession)
				ready, err := stack.StartResidentPrefill()
				if err != nil {
					return nil, nil, device, 0, err
				}
				if !ready {
					return nil, nil, device, 0, fmt.Errorf("shared RecurrentMoE prefill unavailable")
				}
				start, allocCap = len(resume.tokens), resume.capacity
				cache.resumed = start
			}
		} else {
			cache.growForPrompt(m, prompt, capacity)
			if resume := cache.takeResident(prompt, capacity); resume != nil {
				st, ok := resume.device.routed.(backend.RecurrentMoEResidentPrefillSession)
				if !ok {
					resume.close()
				} else {
					ready, err := st.StartResidentPrefill()
					if err != nil {
						return nil, nil, resume.device, 0, err
					}
					if !ready {
						resume.close()
					} else {
						state, device, stack = resume.state, resume.device, st
						start, allocCap = len(resume.tokens), resume.capacity
						retry = start == len(prompt) && resume.promptEnd
						cache.resumed = start
					}
				}
			}
		}
	} else if !enableMTP && cache != nil && cache.limit > 0 {
		cache.resumed = 0
		if resume := cache.matchResident(prompt, capacity, true); resume != nil {
			clonedDev, cloneErr := cloneDeviceDecode(resume.device, m)
			if cloneErr == nil {
				growOK := true
				targetCap := resume.capacity
				if capacity > targetCap {
					if growable, ok := clonedDev.delta.(backend.RecurrentMoEGrowableKVSession); ok {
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
					if st, ok := clonedDev.routed.(backend.RecurrentMoEResidentPrefillSession); ok {
						state = resume.state.clonePromptState()
						device = clonedDev
						stack = st
						start = len(resume.tokens)
						cache.resumed = start
						allocCap = targetCap
						if start == len(prompt) && len(resume.logits) != 0 {
							if m.dflashSelector != nil {
								if df, ok := device.delta.(backend.RecurrentMoEDFlashSession); ok {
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
							cache.resumed = 0
						} else if m.dflashSelector != nil {
							if df, ok := device.delta.(backend.RecurrentMoEDFlashSession); ok {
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
			return nil, nil, nil, 0, fmt.Errorf("start RecurrentMoE resident prompt state: %w", err)
		}
		var ok bool
		stack, ok = device.routed.(backend.RecurrentMoEResidentPrefillSession)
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
			mtp, ok := device.delta.(backend.RecurrentMoEMTPSession)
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
			if df, ok := device.delta.(backend.RecurrentMoEDFlashSession); ok {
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
	// Quantized reductions can change if a partial block is replayed.
	// Use full blocks unless the cold run explicitly splits at the archive.
	cut := 0
	cp, canRewind := device.delta.(recurrentMoEPromptCheckpointer)
	if canRewind && cache != nil && (cache.shared == nil || start == 0) && cache.moveOnly && m.residentSessionBytes(allocCap) <= cache.limit {
		cut = len(prompt) / m.prefillBlockSize * m.prefillBlockSize
		if cache.shared == nil {
			// Avoid a full recurrent-state transfer for one-off short
			// requests. A repeated partial block is safe for exact retries
			// only, since extending it changes the quantized reductions.
			if cut == 0 {
				if slices.Equal(cache.lastShort, prompt) {
					cut = len(prompt)
				} else {
					cache.lastShort = slices.Clone(prompt)
				}
			} else {
				cache.lastShort = nil
			}
		}
		if archiveCut > 0 {
			cut = archiveCut
		}
	}
	checkpoint := func(boundary *RecurrentMoETextState) error {
		var restore func() error
		var err error
		if cache.shared != nil {
			branch, ok := device.delta.(recurrentMoEBranchCheckpointer)
			if !ok {
				return fmt.Errorf("shared RecurrentMoE prefix requires branch checkpoint support")
			}
			restore, err = branch.CheckpointResidentBranch(boundary.position)
		} else if retries, ok := device.delta.(recurrentMoERetryCheckpointer); ok && boundary.position == len(prompt) {
			if retry && device.promptRestore != nil {
				// The previous rewind left this same session at this exact
				// boundary. Only the host-side prompt state needs a fresh copy.
				device.promptBoundary = boundary
				return nil
			}
			restore, device.retryBytes, err = retries.CheckpointResidentRetry(boundary.position)
		} else {
			restore, err = cp.CheckpointResidentPrompt()
		}
		if err != nil {
			return fmt.Errorf("checkpoint RecurrentMoE prompt: %w", err)
		}
		device.promptRestore, device.promptBoundary = restore, boundary
		return nil
	}
	type prefillPreparedBlock struct {
		boundary   *RecurrentMoETextState
		start, end int
		input      []float32
		rotary     []float32
		ple        [][]float32
		err        error
	}
	var pleScratch residentPLEScratch
	prepareBlock := func(slot prefillPreparedBlock, blkStart, blkEnd int) prefillPreparedBlock {
		res := slot
		res.start, res.end, res.boundary, res.err = blkStart, blkEnd, nil, nil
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
		// Lookahead advances host n-gram history. Capture it before that
		// mutation and hand it to the GPU loop along with the final block.
		if cut > 0 && blkStart == cut {
			res.boundary = state.clonePromptState()
			setResidentPosition(res.boundary, cut)
		}
		tokens := prompt[blkStart:blkEnd]
		if m.prefetchPLE != nil {
			if err := m.stageResidentPrefillPLE(tokens, state, device.pleLayers); err != nil {
				res.err = fmt.Errorf("prefetch RecurrentMoE prompt n-gram rows: %w", err)
				return res
			}
		}
		var input []float32
		var inputErr error
		var preWg sync.WaitGroup
		preWg.Go(func() {
			input, inputErr = m.gatherPrefillEmbeddingsInto(m.read, tokens, wordRows, res.input)
		})
		if a := device.rotary; a != nil {
			half := len(a.invFrequency)
			res.rotary = resizePrefillFloats(res.rotary, len(tokens)*2*half)
			for t := range tokens {
				off := t * 2 * half
				a.rotaryInto(blkStart+t, res.rotary[off:off+half], res.rotary[off+half:off+2*half])
			}
		}
		ple := res.ple
		if ple == nil {
			ple = make([][]float32, len(device.pleLayers))
		}
		var pleErr error
		for i, layer := range device.pleLayers {
			p, boundary := m.layers[layer].ple, &state.layers[layer].ple
			width := p.embedWidth
			ple[i] = resizePrefillFloats(ple[i], len(tokens)*width)
			if (m.preparedPLEBatch != nil || m.preparedPLERead != nil) && len(tokens) >= 64 {
				err := pleScratch.gather(ctx, m.preparedPLEBatch, m.preparedPLERead, p, boundary, tokens, ple[i])
				if err == nil {
					continue
				}
				if !errors.Is(err, fs.ErrNotExist) {
					pleErr = fmt.Errorf("RecurrentMoE layer %d prefill embedding: %w", layer, err)
					break
				}
			}
			for t, token := range tokens {
				if err := p.readEmbeddingsCached(ple[i][t*width:(t+1)*width], int(token), boundary.tokens, ngramRows[i]); err != nil {
					pleErr = fmt.Errorf("RecurrentMoE layer %d prefill embedding: %w", layer, err)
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
		res.ple = ple
		return res
	}
	// Split cold blocks precisely at cut so the cold partition matches
	// a warm resume at archiveCut, even beyond one prefill block.
	blockEnd := func(from int) int {
		end := min(from+m.prefillBlockSize, len(prompt))
		if cut > from && cut < end {
			end = cut
		}
		return end
	}
	if start < len(prompt) {
		// Prepare one block ahead. Only recycle a slot after ForwardResidentPrefill
		// returns and the preparation goroutine has handed back the other slot.
		var cur, spare prefillPreparedBlock
		cur = prepareBlock(cur, start, blockEnd(start))
		for {
			if cur.err != nil {
				return nil, nil, device, 0, cur.err
			}
			if cur.boundary != nil {
				if err := checkpoint(cur.boundary); err != nil {
					return nil, nil, device, 0, err
				}
			}
			var nextCh chan prefillPreparedBlock
			if cur.end < len(prompt) {
				nextStart := cur.end
				nextEnd := blockEnd(nextStart)
				nextCh = make(chan prefillPreparedBlock, 1)
				go func(s prefillPreparedBlock) {
					nextCh <- prepareBlock(s, nextStart, nextEnd)
				}(spare)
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
				return nil, nil, device, 0, fmt.Errorf("RecurrentMoE resident prefill at token %d: %w", cur.start, gpuErr)
			}
			if nextCh == nil {
				break
			}
			spare, cur = cur, <-nextCh
			if err := ctx.Err(); err != nil {
				return nil, nil, device, 0, err
			}
			if betweenBlocks != nil && cur.err == nil {
				betweenBlocks()
				if err := ctx.Err(); err != nil {
					return nil, nil, device, 0, err
				}
			}
		}
	}
	setResidentPosition(state, len(prompt))
	if cut == len(prompt) && cut > 0 {
		if err := checkpoint(state.clonePromptState()); err != nil {
			return nil, nil, device, 0, err
		}
	}
	if !retry {
		// A shared device may prefill another question before this request
		// finishes. Each readout keeps its own immutable prompt state.
		device.promptMixed = make([]float32, m.cfg.HiddenSize)
		m.mixer.mix(lastStreams, device.promptMixed, nil)
	}
	if first != nil {
		id, err := m.vocabHead.(recurrentMoEGreedyVocabHead).ForwardGreedyVocabHead(device.promptMixed)
		if err != nil {
			return nil, nil, device, 0, fmt.Errorf("select RecurrentMoE prompt token: %w", err)
		}
		if id < 0 || int(id) >= m.cfg.VocabSize {
			return nil, nil, device, 0, fmt.Errorf("invalid RecurrentMoE prompt token %d", id)
		}
		*first = id
		return state, nil, device, allocCap, nil
	}
	logits := make([]float32, m.cfg.VocabSize)
	if err := m.projectMixed(logits, device.promptMixed); err != nil {
		return nil, nil, device, 0, err
	}
	return state, logits, device, allocCap, nil
}

func gatherResidentPLE(ctx context.Context, read RecurrentMoETensorReader, p *recurrentMoEPLE, boundary *recurrentMoEPLEState, tokens []int32, output []float32) error {
	return gatherResidentPLEBatch(ctx, nil, read, p, boundary, tokens, output)
}

type residentPLEDup struct {
	dstOff int
	srcOff int
}

// residentPLEScratch is request-local working storage for
// gatherResidentPLEBatch. It is used serially across layers and blocks,
// including for lookahead, and is never handed to the GPU.
type residentPLEScratch struct {
	positions  []int
	rowIDs     []int64
	seen       map[int64]int
	uniqueReqs []RecurrentMoETensorRow
	uniqueOffs []int
	dups       []residentPLEDup
}

func gatherResidentPLEBatch(ctx context.Context, batch RecurrentMoETensorBatchReader, read RecurrentMoETensorReader, p *recurrentMoEPLE, boundary *recurrentMoEPLEState, tokens []int32, output []float32) error {
	var scratch residentPLEScratch
	return scratch.gather(ctx, batch, read, p, boundary, tokens, output)
}

func (s *residentPLEScratch) gather(ctx context.Context, batch RecurrentMoETensorBatchReader, read RecurrentMoETensorReader, p *recurrentMoEPLE, boundary *recurrentMoEPLEState, tokens []int32, output []float32) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	past := len(boundary.tokens)
	heads := len(p.sizes)
	headWidth := p.embedWidth / heads
	totalTasks := len(tokens) * heads

	needPositions := past + len(tokens)
	s.positions = slices.Grow(s.positions[:0], needPositions)[:needPositions]
	copy(s.positions, boundary.tokens)
	for i, token := range tokens {
		s.positions[past+i] = int(token)
	}

	s.rowIDs = slices.Grow(s.rowIDs[:0], heads)[:heads]
	clear(s.uniqueReqs)
	s.uniqueReqs = slices.Grow(s.uniqueReqs[:0], totalTasks)
	s.uniqueOffs = slices.Grow(s.uniqueOffs[:0], totalTasks)
	s.dups = slices.Grow(s.dups[:0], totalTasks)
	if s.seen == nil {
		s.seen = make(map[int64]int, totalTasks)
	} else {
		clear(s.seen)
	}

	// Deduplicate repeated (bigram/trigram) row IDs across the block so each
	// unique row is read and decoded once, then copied to any duplicate slots.
	for t := range tokens {
		i := past + t
		prev := s.positions[max(0, i+1-p.ngram):i]
		rows := s.rowIDs
		p.rowsInto(rows, s.positions[i], prev)
		baseOff := t * p.embedWidth
		for h, rowID := range rows {
			off := baseOff + h*headWidth
			if srcOff, ok := s.seen[rowID]; ok {
				s.dups = append(s.dups, residentPLEDup{dstOff: off, srcOff: srcOff})
			} else {
				s.seen[rowID] = off
				s.uniqueReqs = append(s.uniqueReqs, p.embeddingRow(rowID))
				s.uniqueOffs = append(s.uniqueOffs, off)
			}
		}
	}

	if err := ctx.Err(); err != nil {
		return err
	}
	if batch != nil {
		fetched, err := batch(s.uniqueReqs)
		if err != nil {
			return err
		}
		if len(fetched) != len(s.uniqueReqs) {
			return fmt.Errorf("RecurrentMoE PLE batch returned %d rows, want %d", len(fetched), len(s.uniqueReqs))
		}
		wantShape := []int64{int64(headWidth)}
		for i, data := range fetched {
			if !slices.Equal(data.Shape, wantShape) {
				return fmt.Errorf("RecurrentMoE tensor %q shape %v, want %v", s.uniqueReqs[i].Tensor, data.Shape, wantShape)
			}
			off := s.uniqueOffs[i]
			if err := decodeSafeTensorFloat32Into(output[off:off+headWidth], data); err != nil {
				return err
			}
		}
	} else {
		// Empirically optimal worker count for parallel pread without thread thrashing.
		const maxWorkers = 16
		workers := min(maxWorkers, len(s.uniqueReqs))
		var failures [maxWorkers]error
		var group sync.WaitGroup
		for worker := range workers {
			group.Go(func() {
				for idx := worker; idx < len(s.uniqueReqs); idx += workers {
					if err := ctx.Err(); err != nil {
						failures[worker] = err
						return
					}
					req := s.uniqueReqs[idx]
					off := s.uniqueOffs[idx]
					if err := recurrentMoETensorInto(output[off:off+headWidth], read, req.Tensor, &req.Index, int64(headWidth)); err != nil {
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
	for _, d := range s.dups {
		copy(output[d.dstOff:d.dstOff+headWidth], output[d.srcOff:d.srcOff+headWidth])
	}
	boundary.tokens = append(boundary.tokens[:0], s.positions[max(0, len(s.positions)+1-p.ngram):]...)
	return nil
}

func (m *RecurrentMoETextModel) stageResidentPrefillPLE(tokens []int32, state *RecurrentMoETextState, layers []int) error {
	var rows []RecurrentMoETensorRow
	for _, layer := range layers {
		p := m.layers[layer].ple
		// Advance a copy of the token history. The actual device inputs still
		// use the decoder's original history below.
		history := recurrentMoEPLEState{tokens: slices.Clone(state.layers[layer].ple.tokens)}
		for _, token := range tokens {
			for _, row := range p.rows(int(token), history.tokens) {
				rows = append(rows, p.embeddingRow(row))
			}
			p.recordToken(&history, int(token))
		}
	}
	return m.prefetchPLE(rows)
}

func resizePrefillFloats(buf []float32, n int) []float32 {
	if cap(buf) >= n {
		return buf[:n]
	}
	return make([]float32, n)
}

func (m *RecurrentMoETextModel) gatherPrefillEmbeddings(read RecurrentMoETensorReader, tokens []int32, rows map[int32][]float32) ([]float32, error) {
	return m.gatherPrefillEmbeddingsInto(read, tokens, rows, nil)
}

func (m *RecurrentMoETextModel) gatherPrefillEmbeddingsInto(read RecurrentMoETensorReader, tokens []int32, rows map[int32][]float32, dst []float32) ([]float32, error) {
	hidden := m.cfg.HiddenSize
	var missing []int32
	seenMissing := make(map[int32]struct{})
	for _, token := range tokens {
		if token < 0 || int(token) >= m.cfg.VocabSize {
			return nil, fmt.Errorf("invalid RecurrentMoE prompt token %d", token)
		}
		if _, ok := rows[token]; !ok {
			if _, dup := seenMissing[token]; !dup {
				seenMissing[token] = struct{}{}
				missing = append(missing, token)
			}
		}
	}
	if len(missing) >= 8 && m.preparedPLEBatch != nil {
		reqs := make([]RecurrentMoETensorRow, len(missing))
		for idx, token := range missing {
			reqs[idx] = RecurrentMoETensorRow{Tensor: m.embedTensorName(), Index: int64(token)}
		}
		fetched, err := m.preparedPLEBatch(reqs)
		if err == nil {
			if len(fetched) != len(reqs) {
				return nil, fmt.Errorf("RecurrentMoE embed_tokens batch size %d, want %d", len(fetched), len(reqs))
			}
			wantShape := []int64{int64(hidden)}
			for idx, data := range fetched {
				if !slices.Equal(data.Shape, wantShape) {
					return nil, fmt.Errorf("RecurrentMoE tensor %q shape %v, want %v", reqs[idx].Tensor, data.Shape, wantShape)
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
					values, err := recurrentMoETensor(read, m.embedTensorName(), &row, int64(hidden))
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
			values, err := recurrentMoETensor(read, m.embedTensorName(), &row, int64(hidden))
			if err != nil {
				return nil, err
			}
			rows[token] = values
		}
	}
	input := resizePrefillFloats(dst, len(tokens)*hidden)
	for i, token := range tokens {
		copy(input[i*hidden:], rows[token])
	}
	return input, nil
}

func setResidentPosition(state *RecurrentMoETextState, position int) {
	state.position = position
	for i := range state.layers {
		if l := state.layers[i].linear; l != nil {
			l.position = state.position
		} else {
			state.layers[i].attention.position = state.position
		}
	}
}
