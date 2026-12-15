//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"errors"
	"fmt"
	"math"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

type indexedAttentionShape struct {
	hidden, heads, kvHeads, width, rotaryHalf, maxVisible int
}

func (s indexedAttentionShape) stride() int { return s.kvHeads * s.width }
func (s indexedAttentionShape) output() int { return s.heads * s.width }

type residentIndexedLayer struct {
	q, k, v, output, queryNorm, keyNorm uint64
	idxQK, idxQNorm, idxKNorm           uint64
	epsilon                             float32
}

const (
	indexedAttentionDecodeSplits = 8
	indexerPrefillQueriesPerTile = 8
	indexerPrefillKeysPerTile    = 32
	indexerPrefillMinBlocks      = 4096
	indexerPrefillScoreRows      = 96
	indexerCompactGridRows       = 128
	indexerCompactGridMaxBlocks  = 98304
	q4PrefillHeadsPerBlock       = 4
)

type residentIndexedAttention struct {
	idxBounds                                                                                                                                        indexerBoundScratch
	idxBoundPackQuery, idxBoundPackKey, idxBoundTensor, idxBoundFilter, idxBoundRescore, idxBoundTopK, idxBoundHistogramSplit, idxBoundFilterSharded uintptr

	residentQ4Projector
	shape                                                                                                                                  indexedAttentionShape
	tokens                                                                                                                                 int
	layers                                                                                                                                 []residentIndexedLayer
	normRoPE, prepareDecode, prepareDecodeFP16, prepareBatch, prepareBatchFP16                                                             uintptr
	attend, attendFP16, attendTree, attendTreeFP16, attendSplitK, attendSplitKFP16, attendSplitKBatch, attendSplitKBatchFP16, attendReduce uintptr
	kvCompactPath                                                                                                                          uintptr
	appendDecodeKV, appendDecodeKVFP16                                                                                                     uintptr
	idxProject, idxUpdateSingle, idxUpdateBatch, idxUpdateAligned                                                                          uintptr
	idxScoreSingle, idxScoreBatch, idxTopK                                                                                                 uintptr
	idxScorePrefill, idxScorePrefillWide, idxTopKPrefill                                                                                   uintptr
	kvPrepSingle, kvPrepBatch, sparseAttendSingle, sparseAttendTree, sparseAttendBatch                                                     uintptr
	sparseAttendGroupedQ4, sparseAttendQ4GQA8                                                                                              uintptr
	projectQKV                                                                                                                             [3]uintptr
	projectQKVBatch, projectQKVTC8                                                                                                         uintptr
	input, query, rotary, intermediate, output                                                                                             uint64
	offsets, positions                                                                                                                     uint64
	kv, values                                                                                                                             uint64
	nextKey, nextValue                                                                                                                     uint64
	idxSplitMeta                                                                                                                           uint64
	invFreqDev                                                                                                                             uint64
	idxQKOut, idxSelBlocks, idxScores                                                                                                      uint64
	idxScoresBorrowed                                                                                                                      bool
	idxBoundAux                                                                                                                            uint64
	idxScoreCap, idxScoreRows                                                                                                              int
	sparseIndexer                                                                                                                          bool
	idxHeads, idxWidth, idxBlock, idxBudget                                                                                                int
	kvElements                                                                                                                             int
	positionsElements                                                                                                                      int
	intermediateWords                                                                                                                      int
	enableGQA8                                                                                                                             bool
}

func (m *ResidentExperts) newIndexedAttention(shape indexedAttentionShape) (*residentIndexedAttention, error) {
	r := m.r
	a := &residentIndexedAttention{shape: shape, tokens: m.prefill.tokens, layers: make([]residentIndexedLayer, len(m.banks))}
	if err := r.loadPrefillKernels(prefillKernel{"eos_rmoe_attention_norm_rope", &a.normRoPE},
		prefillKernel{"eos_rmoe_attention_prepare_decode", &a.prepareDecode},
		prefillKernel{"eos_rmoe_attention_prepare_decode_fp16", &a.prepareDecodeFP16},
		prefillKernel{"eos_rmoe_attention_prepare_batch", &a.prepareBatch},
		prefillKernel{"eos_rmoe_attention_prepare_batch_fp16", &a.prepareBatchFP16},
		prefillKernel{"eos_rmoe_attention_qkv_one", &a.projectQKV[0]},
		prefillKernel{"eos_rmoe_attention_qkv_pair", &a.projectQKV[1]},
		prefillKernel{"eos_rmoe_attention_qkv_triple", &a.projectQKV[2]},
		prefillKernel{"eos_rmoe_attention_qkv_batch", &a.projectQKVBatch},
		prefillKernel{"eos_rmoe_attention_qkv_tc8", &a.projectQKVTC8},
		prefillKernel{"eos_rmoe_indexed_attention", &a.attend},
		prefillKernel{"eos_rmoe_indexed_attention_fp16", &a.attendFP16},
		prefillKernel{"eos_rmoe_indexed_attention_tree", &a.attendTree},
		prefillKernel{"eos_rmoe_indexed_attention_tree_fp16", &a.attendTreeFP16},
		prefillKernel{"eos_rmoe_kv_compact_path", &a.kvCompactPath},
		prefillKernel{"eos_rmoe_indexed_attention_splitk", &a.attendSplitK},
		prefillKernel{"eos_rmoe_indexed_attention_splitk_fp16", &a.attendSplitKFP16},
		prefillKernel{"eos_rmoe_indexed_attention_splitk_batch", &a.attendSplitKBatch},
		prefillKernel{"eos_rmoe_indexed_attention_splitk_batch_fp16", &a.attendSplitKBatchFP16},
		prefillKernel{"eos_rmoe_indexed_attention_reduce", &a.attendReduce},
		prefillKernel{"eos_rmoe_indexed_append_decode_kv", &a.appendDecodeKV},
		prefillKernel{"eos_rmoe_indexed_append_decode_kv_fp16", &a.appendDecodeKVFP16},
		prefillKernel{"eos_rmoe_indexer_project", &a.idxProject},
		prefillKernel{"eos_rmoe_indexer_update_single", &a.idxUpdateSingle},
		prefillKernel{"eos_rmoe_indexer_update_aligned_prefill", &a.idxUpdateAligned},
		prefillKernel{"eos_rmoe_indexer_update_batch", &a.idxUpdateBatch},
		prefillKernel{"eos_rmoe_indexer_score_single", &a.idxScoreSingle},
		prefillKernel{"eos_rmoe_indexer_score_batch", &a.idxScoreBatch},
		prefillKernel{"eos_rmoe_indexer_score_prefill", &a.idxScorePrefill},
		prefillKernel{"eos_rmoe_indexer_score_prefill_wide", &a.idxScorePrefillWide},
		prefillKernel{"eos_rmoe_indexer_topk", &a.idxTopK},
		prefillKernel{"eos_rmoe_indexer_topk_prefill", &a.idxTopKPrefill},
		prefillKernel{"eos_rmoe_kv_prep_single", &a.kvPrepSingle},
		prefillKernel{"eos_rmoe_kv_prep_batch", &a.kvPrepBatch},
		prefillKernel{"eos_rmoe_sparse_attend_splitk_single", &a.sparseAttendSingle},
		prefillKernel{"eos_rmoe_sparse_attend_grouped_q4", &a.sparseAttendGroupedQ4},
		prefillKernel{"eos_rmoe_sparse_attend_q4_gqa8_prefill", &a.sparseAttendQ4GQA8},
		prefillKernel{"eos_rmoe_sparse_attend_splitk_tree", &a.sparseAttendTree},
		prefillKernel{"eos_rmoe_sparse_attend_splitk_batch", &a.sparseAttendBatch}); err != nil {
		return nil, err
	}
	a.enableGQA8 = enableResidentGQA8(r.smMajor, r.smMinor)
	if a.tokens >= 1024 && enableResidentIndexBounds(r.smMajor, r.smMinor, r.densePrefillSM80) {
		if err := a.loadIndexerBoundKernels(r); err != nil {
			return nil, err
		}
	}
	if err := a.residentQ4Projector.load(r); err != nil {
		return nil, err
	}
	activationElements := a.tokens * max(shape.hidden, shape.output())
	buffers := []prefillBuffer{
		{&a.rotary, a.tokens * 2 * shape.rotaryHalf},
		{&a.nextKey, min(a.tokens, max(backend.RecurrentMoEMaxDraftTokens+1, residentBatchMaxTokens)) * shape.stride()},
		{&a.nextValue, min(a.tokens, max(backend.RecurrentMoEMaxDraftTokens+1, residentBatchMaxTokens)) * shape.stride()},
		{&a.offsets, a.tokens + 1},
		{&a.idxSplitMeta, a.tokens * shape.heads * 2},
	}
	if m.residual != nil && m.residual.quantized != 0 && m.residual.tokens >= a.tokens &&
		m.residual.tokens*max(m.residual.hidden*m.residual.streams, m.residual.rank) >= activationElements {
		a.quantized = m.residual.quantized
		a.inputScales = m.residual.inputScales
	} else {
		buffers = append(buffers, prefillBuffer{&a.quantized, activationElements / 4},
			prefillBuffer{&a.inputScales, activationElements / backend.RoutedQ4GroupSize})
	}
	if m.prefill != nil && m.prefill.input != 0 && m.prefill.tokens >= a.tokens {
		a.input = m.prefill.input
	} else {
		buffers = append(buffers, prefillBuffer{&a.input, a.tokens * shape.hidden})
	}
	if m.prefill != nil && m.prefill.out != 0 && m.prefill.tokens >= a.tokens {
		a.output = m.prefill.out
	} else {
		buffers = append(buffers, prefillBuffer{&a.output, a.tokens * shape.hidden})
	}
	interWords := a.tokens * shape.output()
	maxBatchInter := min(a.tokens, residentBatchMaxTokens) * shape.heads * indexedAttentionDecodeSplits * (shape.width + 2)
	if maxBatchInter > interWords && m.prefill != nil && a.tokens*2*shape.output()+maxBatchInter <= m.prefill.scratchWords {
		interWords = maxBatchInter
	}
	a.intermediateWords = interWords
	scratch := []prefillBuffer{{&a.query, a.tokens * 2 * shape.output()}, {&a.intermediate, interWords}}
	if !m.prefill.reuseScratch(scratch...) {
		buffers = append(buffers, scratch...)
	}
	if err := r.allocatePrefillBuffers(buffers...); err != nil {
		return nil, err
	}
	return a, nil
}

func (m *ResidentExperts) LoadIndexedAttention(layer int, weights backend.IndexedAttentionWeights) error {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 || m.prefill == nil || layer < 0 || layer >= len(m.banks) {
		return fmt.Errorf("indexed attention requires an open CUDA block workspace and valid layer")
	}
	s := indexedAttentionShape{r.hidden, weights.Heads, weights.KVHeads, weights.Width, weights.RotaryHalf, weights.MaxVisible}
	if s.heads < 1 || s.heads > 128 || s.kvHeads < 1 || s.heads%s.kvHeads != 0 || s.width < 1 ||
		s.width > 512 || s.width%backend.RoutedQ4GroupSize != 0 || s.rotaryHalf < 1 || s.rotaryHalf > s.width/2 ||
		s.maxVisible < 1 || s.maxVisible > 1048576 || !validPrefillEpsilon(weights.Epsilon) ||
		len(weights.QueryNorm) != s.width || len(weights.KeyNorm) != s.width {
		return fmt.Errorf("invalid CUDA indexed attention geometry")
	}
	return r.withContext(func() error {
		if m.indexed == nil {
			var err error
			m.indexed, err = m.newIndexedAttention(s)
			if err != nil {
				return err
			}
		}
		if m.indexed.shape != s || m.indexed.layers[layer].q != 0 {
			return fmt.Errorf("indexed attention already loaded or has different geometry")
		}
		data := residentIndexedLayer{epsilon: weights.Epsilon}
		bytes, err := r.loadPrefillWeights([]prefillMatrix{
			{&data.q, weights.Q, 2 * s.output(), s.hidden}, {&data.k, weights.K, s.stride(), s.hidden},
			{&data.v, weights.V, s.stride(), s.hidden}, {&data.output, weights.Output, s.hidden, s.output()},
		}, prefillVector{&data.queryNorm, weights.QueryNorm}, prefillVector{&data.keyNorm, weights.KeyNorm})
		if err != nil {
			return err
		}
		if len(weights.IndexQK) > 0 && weights.IndexHeads > 0 && weights.IndexWidth > 0 &&
			weights.IndexBlock > 0 && weights.IndexBudget >= weights.IndexBlock && weights.IndexBudget%weights.IndexBlock == 0 {
			wantQK := (weights.IndexHeads + 1) * weights.IndexWidth * s.hidden
			if len(weights.IndexQK) != wantQK || len(weights.IndexQueryNorm) != weights.IndexWidth ||
				len(weights.IndexKeyNorm) != weights.IndexWidth || len(weights.RotaryInvFreq) < s.rotaryHalf {
				return fmt.Errorf("invalid CUDA sparse indexer shape layer %d", layer)
			}
			halfQK := float32SliceToFP16(weights.IndexQK)
			qkBytes := 2 * len(halfQK)
			if err := r.allocate(&data.idxQK, qkBytes, false); err != nil {
				return err
			}
			if err := routedCUDAError("upload CUDA sparse indexer QK", r.d.upload(data.idxQK, unsafe.Pointer(&halfQK[0]), uintptr(qkBytes))); err != nil {
				return err
			}
			normBytes, err := r.loadPrefillWeights(nil,
				prefillVector{&data.idxQNorm, weights.IndexQueryNorm},
				prefillVector{&data.idxKNorm, weights.IndexKeyNorm})
			if err != nil {
				return err
			}
			bytes += uint64(qkBytes) + normBytes
			a := m.indexed
			if !a.sparseIndexer {
				a.idxHeads = weights.IndexHeads
				a.idxWidth = weights.IndexWidth
				a.idxBlock = weights.IndexBlock
				a.idxBudget = weights.IndexBudget
				invBytes := 8 * s.rotaryHalf
				if err := r.allocate(&a.invFreqDev, invBytes, false); err != nil {
					return err
				}
				if err := routedCUDAError("upload CUDA indexer invFreq", r.d.upload(a.invFreqDev, unsafe.Pointer(&weights.RotaryInvFreq[0]), uintptr(invBytes))); err != nil {
					return err
				}
				budgetBlocks := a.idxBudget / a.idxBlock
				if err := r.allocatePrefillBuffers(
					prefillBuffer{&a.idxQKOut, a.tokens * (a.idxHeads + 1) * a.idxWidth},
					prefillBuffer{&a.idxSelBlocks, a.tokens * budgetBlocks},
				); err != nil {
					return err
				}
				a.sparseIndexer = true
				a.borrowIndexScores(m.prefill, m.residual)
				if err := a.ensureIdxScores(r, max(4096, budgetBlocks*2)); err != nil {
					a.sparseIndexer = false
					return err
				}
			}
		}
		r.stats.ResidentIndexedAttentionBytes += bytes
		m.indexed.layers[layer] = data
		return nil
	})
}

func (a *residentIndexedAttention) ensureIdxScores(r *RoutedQ4, needBlocks int) error {
	return a.ensureIdxScoresForPrefill(r, needBlocks, 0)
}

// borrowIndexScores moves the live query to the completed residual mix's
// normalization buffer. On the same stream, KV staging finishes before scoring,
// and attention reuses intermediate only after top-k has consumed the scores.
// Keep the borrowed stride fixed because decode graphs capture it by value.
func (a *residentIndexedAttention) borrowIndexScores(b *residentPrefill, mix *residentResidualMix) bool {
	const blocks = 131072
	if b == nil || mix == nil || !a.sparseIndexer || a.idxScores != 0 || a.tokens != 1024 || b.tokens != a.tokens ||
		a.idxWidth != 128 || a.idxHeads != 4 || a.idxBlock != 4 || b.partial == 0 || b.scratchWords < indexerCompactGridRows*blocks ||
		mix.input == 0 || mix.tokens < a.tokens || mix.hidden*mix.streams < 2*a.shape.output() ||
		a.query != b.partial || a.intermediate != b.partial+uint64(8*a.tokens*a.shape.output()) {
		return false
	}
	// The activation buffer immediately precedes partial in the same allocation.
	if b.act != 0 && b.act < b.partial && b.partial-b.act >= indexerBoundAuxBytes {
		a.idxBoundAux = b.act
	}
	a.query = mix.input
	a.idxScores = b.partial
	a.idxScoreCap = blocks
	a.idxScoreRows = indexerCompactGridRows
	a.idxScoresBorrowed = true
	return true
}

func (a *residentIndexedAttention) ensureIdxScoresForPrefill(r *RoutedQ4, needBlocks, prefillTokens int) error {
	if !a.sparseIndexer {
		return nil
	}
	baseRows := max(1, min(a.tokens, residentBatchMaxTokens))
	scoreRows := max(baseRows, a.idxScoreRows)
	if needBlocks >= indexerPrefillMinBlocks && a.idxHeads == 4 && a.idxWidth == 128 {
		batchRows := indexerPrefillScoreRows
		if r.smMajor >= 12 && prefillTokens >= 1024 && needBlocks < indexerCompactGridMaxBlocks {
			batchRows = indexerCompactGridRows
		}
		scoreRows = max(scoreRows, min(prefillTokens, a.tokens, batchRows))
	}
	haveCapacity := a.idxScores != 0 && needBlocks <= a.idxScoreCap
	if haveCapacity && scoreRows == a.idxScoreRows {
		return nil
	}
	capBlocks := max(4096, a.idxScoreCap)
	for capBlocks < needBlocks {
		capBlocks *= 2
	}
	if a.idxScores != 0 && !haveCapacity && !a.idxScoresBorrowed {
		oldBytes := 4 * a.idxScoreRows * a.idxScoreCap
		if err := r.freePrefillBuffer(a.idxScores, oldBytes); err != nil {
			return err
		}
		a.idxScores = 0
		a.idxScoreRows = 0
		a.idxScoreCap = 0
	}
	if scoreRows > baseRows {
		// Wider prefill launches use optional scratch space.
		var free, total uintptr
		if r.d.memInfo(&free, &total) == 0 && free < uintptr(4*scoreRows*capBlocks) {
			if haveCapacity {
				return nil
			}
			if minRows := max(baseRows, min(indexerPrefillScoreRows, scoreRows)); free >= uintptr(4*minRows*capBlocks) {
				scoreRows = minRows
			} else {
				scoreRows = baseRows
			}
		}
	}
	newBytes := 4 * scoreRows * capBlocks
	var newBuf uint64
	if err := r.allocate(&newBuf, newBytes, true); err != nil {
		return err
	}
	if a.idxScores != 0 && !a.idxScoresBorrowed {
		oldBytes := 4 * a.idxScoreRows * a.idxScoreCap
		if err := r.freePrefillBuffer(a.idxScores, oldBytes); err != nil {
			return errors.Join(err, r.freePrefillBuffer(newBuf, newBytes))
		}
	}
	a.idxScores = newBuf
	a.idxScoreCap = capBlocks
	a.idxScoreRows = scoreRows
	a.idxScoresBorrowed = false
	return nil
}

// The host cache is authoritative. Reuse this staging allocation at each
// layer and grow it only when the request has a longer context.
func (a *residentIndexedAttention) reserveKV(r *RoutedQ4, elements int) error {
	if elements <= a.kvElements {
		return nil
	}
	if a.kv != 0 {
		if err := r.freePrefillBuffer(a.kv, a.kvElements*8); err != nil {
			return err
		}
		a.kv, a.values, a.kvElements = 0, 0, 0
	}
	if err := r.allocate(&a.kv, elements*8, true); err != nil {
		return err
	}
	a.values = a.kv + uint64(elements*4)
	a.kvElements = elements
	return nil
}

func (a *residentIndexedAttention) reservePositions(r *RoutedQ4, elements int) error {
	if elements <= a.positionsElements {
		return nil
	}
	if a.positions != 0 {
		if err := r.freePrefillBuffer(a.positions, a.positionsElements*4); err != nil {
			return err
		}
		a.positions, a.positionsElements = 0, 0
	}
	if err := r.allocate(&a.positions, elements*4, true); err != nil {
		return err
	}
	a.positionsElements = elements
	return nil
}

func (m *ResidentExperts) ForwardIndexedAttention(layer int, dst, input, keys, values, rotary []float32, offsets, positions []int32) error {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	a := m.indexed
	if r.lib == 0 || a == nil || layer < 0 || layer >= len(a.layers) || a.layers[layer].q == 0 {
		return fmt.Errorf("CUDA indexed attention layer is unavailable")
	}
	s := a.shape
	tokens := len(input) / s.hidden
	past := len(keys)/s.stride() - tokens
	if tokens < 1 || tokens > a.tokens || len(input) != tokens*s.hidden || len(dst) != len(input) || past < 0 ||
		len(keys) != (past+tokens)*s.stride() || len(values) != len(keys) || len(rotary) != tokens*2*s.rotaryHalf {
		return fmt.Errorf("invalid CUDA indexed attention block buffers")
	}
	if err := a.validateSelection(past, tokens, offsets, positions); err != nil {
		return err
	}
	started := time.Now()
	if err := r.withContext(func() error {
		if err := a.reserveKV(r, len(keys)); err != nil {
			return err
		}
		prior := past * s.stride()
		if err := r.uploadPrefillVectors(prefillVector{&a.input, input}, prefillVector{&a.kv, keys[:prior]},
			prefillVector{&a.values, values[:prior]}, prefillVector{&a.rotary, rotary}); err != nil {
			return err
		}
		var selection uint64
		if len(offsets) != 0 {
			selection = a.offsets
			if err := routedCUDAError("upload attention offsets", r.d.upload(a.offsets, unsafe.Pointer(&offsets[0]), uintptr(4*len(offsets)))); err != nil {
				return err
			}
			if len(positions) > 0 {
				if err := a.reservePositions(r, len(positions)); err != nil {
					return err
				}
				if err := routedCUDAError("upload attention positions", r.d.upload(a.positions, unsafe.Pointer(&positions[0]), uintptr(4*len(positions)))); err != nil {
					return err
				}
			}
		}
		newKeys, newValues := a.kv+uint64(4*prior), a.values+uint64(4*prior)
		if err := a.forward(r, a.layers[layer], a.input, a.rotary, a.kv, a.values, selection, 0, past, tokens); err != nil {
			return err
		}
		return r.readPrefillVectors(prefillVector{&a.output, dst}, prefillVector{&newKeys, keys[prior:]}, prefillVector{&newValues, values[prior:]})
	}); err != nil {
		return err
	}
	r.stats.IndexedAttentionBlocks++
	r.stats.IndexedAttentionTokens += uint64(tokens)
	r.stats.IndexedAttentionNanos += uint64(time.Since(started))
	return nil
}

func (a *residentIndexedAttention) validateSelection(past, tokens int, offsets, positions []int32) error {
	if len(offsets) == 0 {
		if len(positions) == 0 && past+tokens <= a.shape.maxVisible {
			return nil
		}
		return fmt.Errorf("indexed attention block exceeds the dense visibility budget")
	}
	if len(offsets) != tokens+1 || offsets[0] != 0 || int(offsets[tokens]) != len(positions) {
		return fmt.Errorf("invalid indexed attention selection offsets")
	}
	for token := range tokens {
		lo, hi := int(offsets[token]), int(offsets[token+1])
		if lo < 0 || hi < lo || hi > len(positions) || hi-lo > a.shape.maxVisible || (hi == lo && past+token+1 > a.shape.maxVisible) {
			return fmt.Errorf("invalid indexed attention visible token count")
		}
		previous := int32(-1)
		for _, pos := range positions[lo:hi] {
			if pos <= previous || int(pos) > past+token {
				return fmt.Errorf("indexed attention positions must be sorted and causal")
			}
			previous = pos
		}
	}
	return nil
}

func (a *residentIndexedAttention) projectInputs(r *RoutedQ4, layer residentIndexedLayer,
	input, newKeys, newValues uint64, tokens int) error {
	s := a.shape
	quantized, err := a.quantizeInput(r, input, s.hidden, tokens)
	if err != nil {
		return err
	}
	shortDown := s.stride() <= 256 && s.hidden >= 4096 && s.hidden <= 16384
	if quantized && tokens >= 2 && tokens <= residentBatchMaxTokens && !shortDown &&
		a.projectQKVTC8 != 0 && (layer.q|layer.k|layer.v)&7 == 0 && a.quantized&15 == 0 {
		queryRows, kvRows, cols, tokCount := int32(2*s.output()), int32(s.stride()), int32(s.hidden), int32(tokens)
		const tcRowsPerBlock = 16
		tcBlocks := (int(queryRows)+tcRowsPerBlock-1)/tcRowsPerBlock + 2*((int(kvRows)+tcRowsPerBlock-1)/tcRowsPerBlock)
		return r.gpuLaunch(a.projectQKVTC8, tcBlocks, (tokens+7)/8, 128, unsafe.Pointer(&a.quantized), unsafe.Pointer(&a.inputScales),
			unsafe.Pointer(&layer.q), unsafe.Pointer(&layer.k), unsafe.Pointer(&layer.v),
			unsafe.Pointer(&a.query), unsafe.Pointer(&newKeys), unsafe.Pointer(&newValues),
			unsafe.Pointer(&queryRows), unsafe.Pointer(&kvRows), unsafe.Pointer(&cols), unsafe.Pointer(&tokCount))
	}
	if quantized && (tokens == 1 || (tokens <= 8 && !shortDown)) {
		const rowsPerBlock = 4
		queryRows, kvRows, cols := int32(2*s.output()), int32(s.stride()), int32(s.hidden)
		blocks := (int(queryRows)+rowsPerBlock-1)/rowsPerBlock + 2*((int(kvRows)+rowsPerBlock-1)/rowsPerBlock)
		if tokens <= len(a.projectQKV) {
			return r.gpuLaunch(a.projectQKV[tokens-1], blocks, 1, 128, unsafe.Pointer(&a.quantized), unsafe.Pointer(&a.inputScales),
				unsafe.Pointer(&layer.q), unsafe.Pointer(&layer.k), unsafe.Pointer(&layer.v),
				unsafe.Pointer(&a.query), unsafe.Pointer(&newKeys), unsafe.Pointer(&newValues),
				unsafe.Pointer(&queryRows), unsafe.Pointer(&kvRows), unsafe.Pointer(&cols))
		}
		tokCount := int32(tokens)
		return r.gpuLaunch(a.projectQKVBatch, blocks, 1, 128, unsafe.Pointer(&a.quantized), unsafe.Pointer(&a.inputScales),
			unsafe.Pointer(&layer.q), unsafe.Pointer(&layer.k), unsafe.Pointer(&layer.v),
			unsafe.Pointer(&a.query), unsafe.Pointer(&newKeys), unsafe.Pointer(&newValues),
			unsafe.Pointer(&queryRows), unsafe.Pointer(&kvRows), unsafe.Pointer(&cols), unsafe.Pointer(&tokCount))
	}
	for _, p := range []struct {
		weight, dst uint64
		rows        int
	}{{layer.q, a.query, 2 * s.output()}, {layer.k, newKeys, s.stride()}, {layer.v, newValues, s.stride()}} {
		if err := a.project(r, p.weight, input, p.dst, p.rows, s.hidden, tokens, quantized); err != nil {
			return err
		}
	}
	return nil
}

func (a *residentIndexedAttention) prepareInputs(r *RoutedQ4, layer residentIndexedLayer,
	rotary, keys, values, newKeys, newValues, devicePosition uint64, past, tokens int, fp16KV bool) error {
	s := a.shape
	const threads = 256
	width, half := int32(s.width), int32(s.rotaryHalf)
	past32 := int32(past)
	if tokens <= 3 {
		heads, kvHeads := int32(s.heads), int32(s.kvHeads)
		if fp16KV {
			return r.gpuLaunch(a.prepareDecodeFP16, s.heads+s.kvHeads, tokens, threads,
				unsafe.Pointer(&a.query), unsafe.Pointer(&newKeys), unsafe.Pointer(&newValues),
				unsafe.Pointer(&layer.queryNorm), unsafe.Pointer(&layer.keyNorm), unsafe.Pointer(&rotary),
				unsafe.Pointer(&keys), unsafe.Pointer(&values), unsafe.Pointer(&devicePosition), unsafe.Pointer(&past32),
				unsafe.Pointer(&heads), unsafe.Pointer(&kvHeads), unsafe.Pointer(&width), unsafe.Pointer(&half), unsafe.Pointer(&layer.epsilon))
		}
		return r.gpuLaunch(a.prepareDecode, s.heads+s.kvHeads, tokens, threads,
			unsafe.Pointer(&a.query), unsafe.Pointer(&newKeys), unsafe.Pointer(&newValues),
			unsafe.Pointer(&layer.queryNorm), unsafe.Pointer(&layer.keyNorm), unsafe.Pointer(&rotary),
			unsafe.Pointer(&keys), unsafe.Pointer(&values), unsafe.Pointer(&devicePosition),
			unsafe.Pointer(&heads), unsafe.Pointer(&kvHeads), unsafe.Pointer(&width), unsafe.Pointer(&half), unsafe.Pointer(&layer.epsilon))
	}
	for _, p := range []struct {
		data, norm uint64
		heads      int
		stride     int32
	}{{a.query, layer.queryNorm, s.heads, 2 * width}, {newKeys, layer.keyNorm, s.kvHeads, width}} {
		if err := r.gpuLaunch(a.normRoPE, p.heads, tokens, threads, unsafe.Pointer(&p.data), unsafe.Pointer(&p.norm),
			unsafe.Pointer(&rotary), unsafe.Pointer(&width), unsafe.Pointer(&half), unsafe.Pointer(&p.stride), unsafe.Pointer(&layer.epsilon)); err != nil {
			return err
		}
	}
	if fp16KV {
		const appendThreads = 128
		stride := int32(s.stride())
		return r.gpuLaunch(a.appendDecodeKVFP16, (int(stride)+appendThreads-1)/appendThreads, tokens, appendThreads,
			unsafe.Pointer(&keys), unsafe.Pointer(&values), unsafe.Pointer(&newKeys), unsafe.Pointer(&newValues),
			unsafe.Pointer(&devicePosition), unsafe.Pointer(&past32), unsafe.Pointer(&stride))
	}
	if devicePosition != 0 {
		const appendThreads = 128
		stride := int32(s.stride())
		return r.gpuLaunch(a.appendDecodeKV, (int(stride)+appendThreads-1)/appendThreads, tokens, appendThreads,
			unsafe.Pointer(&keys), unsafe.Pointer(&values), unsafe.Pointer(&newKeys), unsafe.Pointer(&newValues),
			unsafe.Pointer(&devicePosition), unsafe.Pointer(&stride))
	}
	return nil
}

func (a *residentIndexedAttention) forward(r *RoutedQ4, layer residentIndexedLayer,
	input, rotary, keys, values, selection, devicePosition uint64, past, tokens int) error {
	return a.forwardWithPrecision(r, layer, input, rotary, keys, values, selection, devicePosition, past, tokens, false)
}

func (a *residentIndexedAttention) forwardWithPrecision(r *RoutedQ4, layer residentIndexedLayer,
	input, rotary, keys, values, selection, devicePosition uint64, past, tokens int, fp16KV bool) error {
	kvFmt := backend.RecurrentMoEKVFP32
	if fp16KV {
		kvFmt = backend.RecurrentMoEKVFP16
	}
	return a.forwardWithFormat(r, layer, input, rotary, keys, values, 0, 0, selection, devicePosition, past, tokens, kvFmt)
}

func (a *residentIndexedAttention) forwardWithFormat(r *RoutedQ4, layer residentIndexedLayer,
	input, rotary, keys, values, idxKeys, idxSum, selection, devicePosition uint64, past, tokens int, kvFmt backend.RecurrentMoEKVFormat) error {
	s := a.shape
	if kvFmt == "" {
		kvFmt = backend.RecurrentMoEKVFP32
	}
	fp16KV := kvFmt == backend.RecurrentMoEKVFP16
	hasIndexer := layer.idxQK != 0 && idxKeys != 0 && idxSum != 0 && a.sparseIndexer
	fuseQuant := s.width == 256 && backend.Q4MatVecQuantizesInput(s.output(), backend.RoutedQ4GroupSize)
	useUnified := selection == 0 && fuseQuant && (kvFmt == backend.RecurrentMoEKVQ8 || kvFmt == backend.RecurrentMoEKVQ4 || hasIndexer || past+tokens > 12288)
	if useUnified {
		return a.forwardSparseQuant(r, layer, input, rotary, keys, values, idxKeys, idxSum, devicePosition, past, tokens, kvFmt, hasIndexer)
	}
	var newKeys, newValues uint64
	if fp16KV {
		if devicePosition != 0 || tokens <= max(backend.RecurrentMoEMaxDraftTokens+1, residentBatchMaxTokens) {
			newKeys, newValues = a.nextKey, a.nextValue
		} else {
			if 2*tokens*s.stride() > a.tokens*s.output() {
				return fmt.Errorf("CUDA FP16 indexed attention staging exceeds intermediate scratch")
			}
			newKeys = a.intermediate
			newValues = a.intermediate + uint64(4*tokens*s.stride())
		}
	} else {
		next := uint64(4 * past * s.stride())
		newKeys, newValues = keys+next, values+next
		if devicePosition != 0 {
			newKeys, newValues = a.nextKey, a.nextValue
		}
	}
	if err := a.projectInputs(r, layer, input, newKeys, newValues, tokens); err != nil {
		return err
	}
	if err := a.prepareInputs(r, layer, rotary, keys, values, newKeys, newValues, devicePosition, past, tokens, fp16KV); err != nil {
		return err
	}
	const threads = 256
	previous, heads, kvHeads := int32(past), int32(s.heads), int32(s.kvHeads)
	width := int32(s.width)
	mode, scale := prefillAVXMode(s.width), float32(1/math.Sqrt(float64(s.width)))
	scoreBytes := 4 * min(s.maxVisible, past+tokens)
	var qOut, qScales uint64
	if fuseQuant {
		qOut, qScales = a.quantized, a.inputScales
	}
	const splits = indexedAttentionDecodeSplits
	splitOutWords := tokens * s.heads * splits * s.width
	splitMetaWords := tokens * s.heads * splits * 2
	if selection == 0 && fuseQuant && tokens <= 3 && splitOutWords+splitMetaWords <= a.tokens*s.output() {
		maxN := (min(s.maxVisible, past+tokens) + splits - 1) / splits
		splitScoreBytes := 4 * maxN
		splitMeta := a.intermediate + uint64(4*splitOutWords)
		splits32 := int32(splits)
		splitKernel := a.attendSplitK
		if fp16KV {
			splitKernel = a.attendSplitKFP16
		}
		if err := r.gpuLaunchShared(splitKernel, s.heads*splits, tokens, threads, splitScoreBytes,
			unsafe.Pointer(&a.query), unsafe.Pointer(&keys), unsafe.Pointer(&values),
			unsafe.Pointer(&a.intermediate), unsafe.Pointer(&splitMeta),
			unsafe.Pointer(&previous), unsafe.Pointer(&heads), unsafe.Pointer(&kvHeads),
			unsafe.Pointer(&splits32), unsafe.Pointer(&scale), unsafe.Pointer(&mode), unsafe.Pointer(&devicePosition)); err != nil {
			return err
		}
		if err := r.gpuLaunch(a.attendReduce, s.heads, tokens, threads,
			unsafe.Pointer(&a.query), unsafe.Pointer(&a.intermediate), unsafe.Pointer(&splitMeta),
			unsafe.Pointer(&qOut), unsafe.Pointer(&qScales),
			unsafe.Pointer(&heads), unsafe.Pointer(&splits32)); err != nil {
			return err
		}
	} else {
		attendKernel := a.attend
		if fp16KV {
			attendKernel = a.attendFP16
		}
		if err := r.gpuLaunchShared(attendKernel, s.heads, tokens, threads, scoreBytes,
			unsafe.Pointer(&a.query), unsafe.Pointer(&keys), unsafe.Pointer(&values), unsafe.Pointer(&selection),
			unsafe.Pointer(&a.positions), unsafe.Pointer(&a.intermediate), unsafe.Pointer(&qOut), unsafe.Pointer(&qScales),
			unsafe.Pointer(&previous), unsafe.Pointer(&width), unsafe.Pointer(&heads), unsafe.Pointer(&kvHeads),
			unsafe.Pointer(&scale), unsafe.Pointer(&mode), unsafe.Pointer(&devicePosition)); err != nil {
			return err
		}
	}
	quantized := fuseQuant
	if !quantized {
		var err error
		quantized, err = a.quantizeInput(r, a.intermediate, s.output(), tokens)
		if err != nil {
			return err
		}
	}
	return a.project(r, layer.output, a.intermediate, a.output, s.hidden, s.output(), tokens, quantized)
}

func (a *residentIndexedAttention) forwardSparseQuant(r *RoutedQ4, layer residentIndexedLayer,
	input, rotary, keys, values, idxKeys, idxSum, devicePosition uint64, past, tokens int,
	kvFmt backend.RecurrentMoEKVFormat, hasIndexer bool) error {
	s := a.shape
	var newKeys, newValues uint64
	if devicePosition != 0 || tokens <= max(backend.RecurrentMoEMaxDraftTokens+1, residentBatchMaxTokens) {
		newKeys, newValues = a.nextKey, a.nextValue
	} else {
		if 2*tokens*s.stride() > a.intermediateWords {
			return fmt.Errorf("CUDA sparse/quant KV staging exceeds intermediate scratch")
		}
		newKeys = a.intermediate
		newValues = a.intermediate + uint64(4*tokens*s.stride())
	}
	if err := a.projectInputs(r, layer, input, newKeys, newValues, tokens); err != nil {
		return err
	}
	heads32, kvHeads32, width32, half32 := int32(s.heads), int32(s.kvHeads), int32(s.width), int32(s.rotaryHalf)
	past32, tokens32 := int32(past), int32(tokens)
	kvMode := cudaKVMode(kvFmt)
	kvHeadBytes := int32(kvFmt.HeadBytes(s.width))

	if err := r.gpuLaunch(a.kvPrepSingle, s.heads+s.kvHeads, tokens, 256,
		unsafe.Pointer(&a.query), unsafe.Pointer(&newKeys), unsafe.Pointer(&newValues),
		unsafe.Pointer(&layer.queryNorm), unsafe.Pointer(&layer.keyNorm), unsafe.Pointer(&rotary),
		unsafe.Pointer(&keys), unsafe.Pointer(&values),
		unsafe.Pointer(&devicePosition), unsafe.Pointer(&past32),
		unsafe.Pointer(&heads32), unsafe.Pointer(&kvHeads32), unsafe.Pointer(&width32), unsafe.Pointer(&half32),
		unsafe.Pointer(&layer.epsilon), unsafe.Pointer(&kvMode), unsafe.Pointer(&kvHeadBytes)); err != nil {
		return err
	}

	var sparseFlag, idxBudget32, idxBlock32, idxBudgetBlocks32 int32
	if hasIndexer {
		idxHeads32, idxWidth32 := int32(a.idxHeads), int32(a.idxWidth)
		idxBlock32, idxBudget32 = int32(a.idxBlock), int32(a.idxBudget)
		idxBudgetBlocks32 = int32(a.idxBudget / a.idxBlock)
		outRows := int32((a.idxHeads + 1) * a.idxWidth)
		hidden32 := int32(s.hidden)
		if err := r.gpuLaunch(a.idxProject, (int(outRows)+3)/4, tokens, 128,
			unsafe.Pointer(&layer.idxQK), unsafe.Pointer(&input), unsafe.Pointer(&a.idxQKOut),
			unsafe.Pointer(&outRows), unsafe.Pointer(&hidden32)); err != nil {
			return err
		}
		if devicePosition == 0 && tokens >= 64 && a.idxHeads == 4 && a.idxWidth == 128 && a.idxBlock == 4 &&
			past%a.idxBlock == 0 && tokens%a.idxBlock == 0 {
			if err := r.gpuLaunch(a.idxUpdateAligned, tokens*a.idxHeads+tokens/a.idxBlock, 1, 128,
				unsafe.Pointer(&a.idxQKOut), unsafe.Pointer(&layer.idxQNorm), unsafe.Pointer(&layer.idxKNorm),
				unsafe.Pointer(&rotary), unsafe.Pointer(&a.invFreqDev), unsafe.Pointer(&idxKeys), unsafe.Pointer(&idxSum),
				unsafe.Pointer(&past32), unsafe.Pointer(&tokens32), unsafe.Pointer(&half32),
				unsafe.Pointer(&idxBudgetBlocks32), unsafe.Pointer(&layer.epsilon)); err != nil {
				return err
			}
		} else if err := r.gpuLaunch(a.idxUpdateSingle, 1, 1, 128,
			unsafe.Pointer(&a.idxQKOut), unsafe.Pointer(&layer.idxQNorm), unsafe.Pointer(&layer.idxKNorm),
			unsafe.Pointer(&rotary), unsafe.Pointer(&a.invFreqDev), unsafe.Pointer(&idxKeys), unsafe.Pointer(&idxSum),
			unsafe.Pointer(&devicePosition), unsafe.Pointer(&past32), unsafe.Pointer(&tokens32),
			unsafe.Pointer(&idxHeads32), unsafe.Pointer(&idxWidth32), unsafe.Pointer(&half32),
			unsafe.Pointer(&idxBlock32), unsafe.Pointer(&idxBudgetBlocks32), unsafe.Pointer(&layer.epsilon)); err != nil {
			return err
		}
		needSparse := devicePosition != 0 || (past+tokens)/a.idxBlock > int(idxBudgetBlocks32)
		if needSparse {
			sparseFlag = 1
			bounded := false
			if devicePosition == 0 {
				var err error
				bounded, err = a.selectBoundedPrefill(r, idxKeys, past, tokens)
				if err != nil {
					return err
				}
			}
			if !bounded {
				scoreStride32 := int32(a.idxScoreCap)
				var nullPtr uint64
				scoreChunk := max(1, min(a.idxScoreRows, residentBatchMaxTokens))
				compactGrid := devicePosition == 0 && r.smMajor >= 12 && tokens >= 1024 &&
					(past+tokens)/a.idxBlock < indexerCompactGridMaxBlocks
				if devicePosition == 0 {
					limit := indexerPrefillScoreRows
					if compactGrid {
						limit = indexerCompactGridRows
					}
					scoreChunk = max(1, min(limit, a.idxScoreRows))
				}
				for off := 0; off < tokens; off += scoreChunk {
					chunk := min(scoreChunk, tokens-off)
					seqOff32 := int32(off)
					gridX := 64
					maxBlocks := 0
					if devicePosition == 0 {
						maxBlocks = (past + off + chunk) / a.idxBlock
						gridX = min(128, max(1, (maxBlocks+255)/256))
					}
					largePrefill := tokens > 1 && maxBlocks >= indexerPrefillMinBlocks
					if largePrefill && chunk >= 4 && a.idxHeads == 4 && a.idxWidth == 128 {
						chunk32 := int32(chunk)
						fn, rows, keysPerTile, threads := a.idxScorePrefill, indexerPrefillQueriesPerTile, indexerPrefillKeysPerTile, 256
						if r.smMajor >= 12 && chunk >= 16 {
							fn, rows, keysPerTile, threads = a.idxScorePrefillWide, 16, 32, 512
						}
						gridCap := 512
						if compactGrid && rows == 16 {
							gridCap = 128
						}
						tileGridX := min(gridCap, (maxBlocks+keysPerTile-1)/keysPerTile)
						tileGridY := (chunk + rows - 1) / rows
						if err := r.gpuLaunch(fn, tileGridX, tileGridY, threads,
							unsafe.Pointer(&a.idxQKOut), unsafe.Pointer(&idxKeys), unsafe.Pointer(&a.idxScores),
							unsafe.Pointer(&past32), unsafe.Pointer(&seqOff32), unsafe.Pointer(&chunk32),
							unsafe.Pointer(&idxBlock32), unsafe.Pointer(&idxBudgetBlocks32), unsafe.Pointer(&scoreStride32)); err != nil {
							return err
						}
					} else if err := r.gpuLaunch(a.idxScoreSingle, gridX, chunk, 256,
						unsafe.Pointer(&a.idxQKOut), unsafe.Pointer(&idxKeys), unsafe.Pointer(&devicePosition),
						unsafe.Pointer(&past32), unsafe.Pointer(&seqOff32), unsafe.Pointer(&a.idxScores),
						unsafe.Pointer(&idxHeads32), unsafe.Pointer(&idxWidth32),
						unsafe.Pointer(&idxBlock32), unsafe.Pointer(&idxBudgetBlocks32), unsafe.Pointer(&scoreStride32)); err != nil {
						return err
					}
					topK := a.idxTopK
					if largePrefill {
						topK = a.idxTopKPrefill
					}
					if err := r.gpuLaunch(topK, 1, chunk, 256,
						unsafe.Pointer(&a.idxScores), unsafe.Pointer(&nullPtr), unsafe.Pointer(&devicePosition),
						unsafe.Pointer(&past32), unsafe.Pointer(&seqOff32), unsafe.Pointer(&a.idxSelBlocks),
						unsafe.Pointer(&idxBlock32), unsafe.Pointer(&idxBudgetBlocks32), unsafe.Pointer(&scoreStride32)); err != nil {
						return err
					}
				}
			}
		}
	}

	splits := 1
	splitMeta := a.idxSplitMeta
	if tokens <= residentBatchMaxTokens && tokens*s.heads*indexedAttentionDecodeSplits*(s.width+2) <= a.intermediateWords {
		splits = indexedAttentionDecodeSplits
		splitMeta = a.intermediate + uint64(4*tokens*s.heads*splits*s.width)
	}
	splits32 := int32(splits)
	scale := float32(1 / math.Sqrt(float64(s.width)))
	attend, gridX := a.sparseAttendSingle, s.heads*splits
	if devicePosition == 0 && tokens > residentBatchMaxTokens && kvFmt == backend.RecurrentMoEKVQ4 &&
		s.width == 256 && s.heads/s.kvHeads%q4PrefillHeadsPerBlock == 0 {
		attend, gridX = a.sparseAttendGroupedQ4, s.heads/q4PrefillHeadsPerBlock
		if a.enableGQA8 && s.heads == 16 && s.kvHeads == 2 && kvHeadBytes == 144 &&
			(sparseFlag == 0 || a.idxBlock == 4) {
			attend, gridX = a.sparseAttendQ4GQA8, s.heads/4
		}
	}
	if err := r.gpuLaunch(attend, gridX, tokens, 256,
		unsafe.Pointer(&a.query), unsafe.Pointer(&keys), unsafe.Pointer(&values), unsafe.Pointer(&a.idxSelBlocks),
		unsafe.Pointer(&a.intermediate), unsafe.Pointer(&splitMeta),
		unsafe.Pointer(&devicePosition), unsafe.Pointer(&past32),
		unsafe.Pointer(&heads32), unsafe.Pointer(&kvHeads32), unsafe.Pointer(&splits32), unsafe.Pointer(&scale),
		unsafe.Pointer(&kvMode), unsafe.Pointer(&kvHeadBytes),
		unsafe.Pointer(&sparseFlag), unsafe.Pointer(&idxBudget32), unsafe.Pointer(&idxBlock32), unsafe.Pointer(&idxBudgetBlocks32)); err != nil {
		return err
	}
	if err := r.gpuLaunch(a.attendReduce, s.heads, tokens, 256,
		unsafe.Pointer(&a.query), unsafe.Pointer(&a.intermediate), unsafe.Pointer(&splitMeta),
		unsafe.Pointer(&a.quantized), unsafe.Pointer(&a.inputScales),
		unsafe.Pointer(&heads32), unsafe.Pointer(&splits32)); err != nil {
		return err
	}
	return a.project(r, layer.output, a.intermediate, a.output, s.hidden, s.output(), tokens, true)
}

func (a *residentIndexedAttention) compactKVPath(r *RoutedQ4, buf, packedNodes uint64, basePast, committed, rowBytes int) error {
	if buf == 0 || committed <= 1 || rowBytes <= 0 {
		return nil
	}
	const threads = 256
	past32, comm32, bytes32 := int32(basePast), int32(committed), int32(rowBytes)
	items := rowBytes
	if rowBytes%4 == 0 && buf%4 == 0 {
		items = rowBytes / 4
	}
	blocks := max(1, (items+threads-1)/threads)
	return r.gpuLaunch(a.kvCompactPath, blocks, 1, threads,
		unsafe.Pointer(&buf), unsafe.Pointer(&packedNodes),
		unsafe.Pointer(&past32), unsafe.Pointer(&comm32), unsafe.Pointer(&bytes32))
}

func (a *residentIndexedAttention) forwardTreeWithFormat(r *RoutedQ4, layer residentIndexedLayer,
	input, rotary, keys, values, devicePosition uint64, past, tokens int, treeMask uint64, kvFmt backend.RecurrentMoEKVFormat) error {
	s := a.shape
	if kvFmt == "" {
		kvFmt = backend.RecurrentMoEKVFP32
	}
	fp16KV := kvFmt == backend.RecurrentMoEKVFP16
	fuseQuant := s.width == 256 && backend.Q4MatVecQuantizesInput(s.output(), backend.RoutedQ4GroupSize)
	useUnified := fuseQuant && (kvFmt == backend.RecurrentMoEKVQ8 || kvFmt == backend.RecurrentMoEKVQ4 || past+tokens > 12288)
	if useUnified {
		var newKeys, newValues uint64
		if 2*tokens*s.stride() <= a.tokens*s.output() {
			newKeys = a.intermediate
			newValues = a.intermediate + uint64(4*tokens*s.stride())
		} else {
			newKeys, newValues = a.nextKey, a.nextValue
		}
		if err := a.projectInputs(r, layer, input, newKeys, newValues, tokens); err != nil {
			return err
		}
		heads32, kvHeads32, width32, half32 := int32(s.heads), int32(s.kvHeads), int32(s.width), int32(s.rotaryHalf)
		past32, treeToks32 := int32(past), int32(tokens)
		kvMode := cudaKVMode(kvFmt)
		kvHeadBytes := int32(kvFmt.HeadBytes(s.width))
		if err := r.gpuLaunch(a.kvPrepSingle, s.heads+s.kvHeads, tokens, 256,
			unsafe.Pointer(&a.query), unsafe.Pointer(&newKeys), unsafe.Pointer(&newValues),
			unsafe.Pointer(&layer.queryNorm), unsafe.Pointer(&layer.keyNorm), unsafe.Pointer(&rotary),
			unsafe.Pointer(&keys), unsafe.Pointer(&values),
			unsafe.Pointer(&devicePosition), unsafe.Pointer(&past32),
			unsafe.Pointer(&heads32), unsafe.Pointer(&kvHeads32), unsafe.Pointer(&width32), unsafe.Pointer(&half32),
			unsafe.Pointer(&layer.epsilon), unsafe.Pointer(&kvMode), unsafe.Pointer(&kvHeadBytes)); err != nil {
			return err
		}
		splits := 1
		splitMeta := a.idxSplitMeta
		if tokens <= residentBatchMaxTokens && tokens*s.heads*indexedAttentionDecodeSplits*(s.width+2) <= a.intermediateWords {
			splits = indexedAttentionDecodeSplits
			splitMeta = a.intermediate + uint64(4*tokens*s.heads*splits*s.width)
		}
		splits32 := int32(splits)
		scale := float32(1 / math.Sqrt(float64(s.width)))
		var sparseFlag, idxBudget32, idxBlock32, idxBudgetBlocks32 int32
		if err := r.gpuLaunch(a.sparseAttendTree, s.heads*splits, tokens, 256,
			unsafe.Pointer(&a.query), unsafe.Pointer(&keys), unsafe.Pointer(&values), unsafe.Pointer(&a.idxSelBlocks),
			unsafe.Pointer(&a.intermediate), unsafe.Pointer(&splitMeta),
			unsafe.Pointer(&devicePosition), unsafe.Pointer(&past32), unsafe.Pointer(&treeToks32), unsafe.Pointer(&treeMask),
			unsafe.Pointer(&heads32), unsafe.Pointer(&kvHeads32), unsafe.Pointer(&splits32), unsafe.Pointer(&scale),
			unsafe.Pointer(&kvMode), unsafe.Pointer(&kvHeadBytes),
			unsafe.Pointer(&sparseFlag), unsafe.Pointer(&idxBudget32), unsafe.Pointer(&idxBlock32), unsafe.Pointer(&idxBudgetBlocks32)); err != nil {
			return err
		}
		if err := r.gpuLaunch(a.attendReduce, s.heads, tokens, 256,
			unsafe.Pointer(&a.query), unsafe.Pointer(&a.intermediate), unsafe.Pointer(&splitMeta),
			unsafe.Pointer(&a.quantized), unsafe.Pointer(&a.inputScales),
			unsafe.Pointer(&heads32), unsafe.Pointer(&splits32)); err != nil {
			return err
		}
		return a.project(r, layer.output, a.intermediate, a.output, s.hidden, s.output(), tokens, true)
	}
	var newKeys, newValues uint64
	if fp16KV {
		newKeys, newValues = a.nextKey, a.nextValue
	} else {
		newKeys, newValues = a.nextKey, a.nextValue
		if devicePosition == 0 {
			next := uint64(4 * past * s.stride())
			newKeys, newValues = keys+next, values+next
		}
	}
	if err := a.projectInputs(r, layer, input, newKeys, newValues, tokens); err != nil {
		return err
	}
	if err := a.prepareInputs(r, layer, rotary, keys, values, newKeys, newValues, devicePosition, past, tokens, fp16KV); err != nil {
		return err
	}
	const threads = 256
	previous, treeToks32, heads, kvHeads := int32(past), int32(tokens), int32(s.heads), int32(s.kvHeads)
	width := int32(s.width)
	mode, scale := prefillAVXMode(s.width), float32(1/math.Sqrt(float64(s.width)))
	scoreBytes := 4 * min(s.maxVisible, past+tokens)
	var qOut, qScales uint64
	if fuseQuant {
		qOut, qScales = a.quantized, a.inputScales
	}
	attendKernel := a.attendTree
	if fp16KV {
		attendKernel = a.attendTreeFP16
	}
	if err := r.gpuLaunchShared(attendKernel, s.heads, tokens, threads, scoreBytes,
		unsafe.Pointer(&a.query), unsafe.Pointer(&keys), unsafe.Pointer(&values),
		unsafe.Pointer(&a.intermediate), unsafe.Pointer(&qOut), unsafe.Pointer(&qScales),
		unsafe.Pointer(&treeMask), unsafe.Pointer(&previous), unsafe.Pointer(&treeToks32),
		unsafe.Pointer(&width), unsafe.Pointer(&heads), unsafe.Pointer(&kvHeads),
		unsafe.Pointer(&scale), unsafe.Pointer(&mode), unsafe.Pointer(&devicePosition)); err != nil {
		return err
	}
	quantized := fuseQuant
	if !quantized {
		var err error
		quantized, err = a.quantizeInput(r, a.intermediate, s.output(), tokens)
		if err != nil {
			return err
		}
	}
	return a.project(r, layer.output, a.intermediate, a.output, s.hidden, s.output(), tokens, quantized)
}

// forwardBatch executes one dense decode step per sequence across `batch` independent sequences in parallel.
func (a *residentIndexedAttention) forwardBatch(r *RoutedQ4, layer residentIndexedLayer,
	input, rotary, keysPtrs, valuesPtrs, positions uint64, maxCapacity, batch int) error {
	return a.forwardBatchWithPrecision(r, layer, input, rotary, keysPtrs, valuesPtrs, positions, maxCapacity, batch, false)
}

func (a *residentIndexedAttention) forwardBatchWithPrecision(r *RoutedQ4, layer residentIndexedLayer,
	input, rotary, keysPtrs, valuesPtrs, positions uint64, maxCapacity, batch int, fp16KV bool) error {
	kvFmt := backend.RecurrentMoEKVFP32
	if fp16KV {
		kvFmt = backend.RecurrentMoEKVFP16
	}
	return a.forwardBatchWithFormat(r, layer, input, rotary, keysPtrs, valuesPtrs, 0, 0, positions, maxCapacity, batch, kvFmt)
}

func (a *residentIndexedAttention) forwardBatchWithFormat(r *RoutedQ4, layer residentIndexedLayer,
	input, rotary, keysPtrs, valuesPtrs, idxKeysPtrs, idxSumPtrs, positions uint64, maxCapacity, batch int,
	kvFmt backend.RecurrentMoEKVFormat) error {
	s := a.shape
	if kvFmt == "" {
		kvFmt = backend.RecurrentMoEKVFP32
	}
	fp16KV := kvFmt == backend.RecurrentMoEKVFP16
	hasIndexer := layer.idxQK != 0 && idxKeysPtrs != 0 && idxSumPtrs != 0 && a.sparseIndexer
	useUnified := kvFmt == backend.RecurrentMoEKVQ8 || kvFmt == backend.RecurrentMoEKVQ4 || hasIndexer || maxCapacity > 12288

	if err := a.projectInputs(r, layer, input, a.nextKey, a.nextValue, batch); err != nil {
		return err
	}
	const threads = 256
	heads, kvHeads, width, half := int32(s.heads), int32(s.kvHeads), int32(s.width), int32(s.rotaryHalf)
	const splits = indexedAttentionDecodeSplits
	splitOutWords := batch * s.heads * splits * s.width
	splitMetaWords := batch * s.heads * splits * 2
	if s.width != 256 || !backend.Q4MatVecQuantizesInput(s.output(), backend.RoutedQ4GroupSize) || splitOutWords+splitMetaWords > a.intermediateWords {
		return fmt.Errorf("CUDA batched attention requires width=256 and split-K scratch capacity")
	}
	splitMeta := a.intermediate + uint64(4*splitOutWords)
	splits32 := int32(splits)
	scale := float32(1 / math.Sqrt(float64(s.width)))

	if useUnified {
		kvMode := cudaKVMode(kvFmt)
		kvHeadBytes := int32(kvFmt.HeadBytes(s.width))
		if err := r.gpuLaunch(a.kvPrepBatch, s.heads+s.kvHeads, batch, threads,
			unsafe.Pointer(&a.query), unsafe.Pointer(&a.nextKey), unsafe.Pointer(&a.nextValue),
			unsafe.Pointer(&layer.queryNorm), unsafe.Pointer(&layer.keyNorm), unsafe.Pointer(&rotary),
			unsafe.Pointer(&keysPtrs), unsafe.Pointer(&valuesPtrs), unsafe.Pointer(&positions),
			unsafe.Pointer(&heads), unsafe.Pointer(&kvHeads), unsafe.Pointer(&width), unsafe.Pointer(&half),
			unsafe.Pointer(&layer.epsilon), unsafe.Pointer(&kvMode), unsafe.Pointer(&kvHeadBytes)); err != nil {
			return err
		}
		var sparseFlag, idxBudget32, idxBlock32, idxBudgetBlocks32 int32
		if hasIndexer {
			sparseFlag = 1
			idxHeads32, idxWidth32 := int32(a.idxHeads), int32(a.idxWidth)
			idxBlock32, idxBudget32 = int32(a.idxBlock), int32(a.idxBudget)
			idxBudgetBlocks32 = int32(a.idxBudget / a.idxBlock)
			outRows := int32((a.idxHeads + 1) * a.idxWidth)
			hidden32 := int32(s.hidden)
			scoreStride32 := int32(a.idxScoreCap)
			var nullPtr uint64
			var zero32 int32
			if err := r.gpuLaunch(a.idxProject, (int(outRows)+3)/4, batch, 128,
				unsafe.Pointer(&layer.idxQK), unsafe.Pointer(&input), unsafe.Pointer(&a.idxQKOut),
				unsafe.Pointer(&outRows), unsafe.Pointer(&hidden32)); err != nil {
				return err
			}
			if err := r.gpuLaunch(a.idxUpdateBatch, 1, batch, 128,
				unsafe.Pointer(&a.idxQKOut), unsafe.Pointer(&layer.idxQNorm), unsafe.Pointer(&layer.idxKNorm),
				unsafe.Pointer(&rotary), unsafe.Pointer(&a.invFreqDev),
				unsafe.Pointer(&idxKeysPtrs), unsafe.Pointer(&idxSumPtrs), unsafe.Pointer(&positions),
				unsafe.Pointer(&idxHeads32), unsafe.Pointer(&idxWidth32), unsafe.Pointer(&half),
				unsafe.Pointer(&idxBlock32), unsafe.Pointer(&idxBudgetBlocks32), unsafe.Pointer(&layer.epsilon)); err != nil {
				return err
			}
			if err := r.gpuLaunch(a.idxScoreBatch, 64, batch, 256,
				unsafe.Pointer(&a.idxQKOut), unsafe.Pointer(&idxKeysPtrs), unsafe.Pointer(&positions),
				unsafe.Pointer(&a.idxScores),
				unsafe.Pointer(&idxHeads32), unsafe.Pointer(&idxWidth32),
				unsafe.Pointer(&idxBlock32), unsafe.Pointer(&idxBudgetBlocks32), unsafe.Pointer(&scoreStride32)); err != nil {
				return err
			}
			if err := r.gpuLaunch(a.idxTopK, 1, batch, 256,
				unsafe.Pointer(&a.idxScores), unsafe.Pointer(&positions), unsafe.Pointer(&nullPtr),
				unsafe.Pointer(&zero32), unsafe.Pointer(&zero32), unsafe.Pointer(&a.idxSelBlocks),
				unsafe.Pointer(&idxBlock32), unsafe.Pointer(&idxBudgetBlocks32), unsafe.Pointer(&scoreStride32)); err != nil {
				return err
			}
		}
		if err := r.gpuLaunch(a.sparseAttendBatch, s.heads*splits, batch, threads,
			unsafe.Pointer(&a.query), unsafe.Pointer(&keysPtrs), unsafe.Pointer(&valuesPtrs),
			unsafe.Pointer(&positions), unsafe.Pointer(&a.idxSelBlocks),
			unsafe.Pointer(&a.intermediate), unsafe.Pointer(&splitMeta),
			unsafe.Pointer(&heads), unsafe.Pointer(&kvHeads), unsafe.Pointer(&splits32), unsafe.Pointer(&scale),
			unsafe.Pointer(&kvMode), unsafe.Pointer(&kvHeadBytes),
			unsafe.Pointer(&sparseFlag), unsafe.Pointer(&idxBudget32), unsafe.Pointer(&idxBlock32), unsafe.Pointer(&idxBudgetBlocks32)); err != nil {
			return err
		}
		if err := r.gpuLaunch(a.attendReduce, s.heads, batch, threads,
			unsafe.Pointer(&a.query), unsafe.Pointer(&a.intermediate), unsafe.Pointer(&splitMeta),
			unsafe.Pointer(&a.quantized), unsafe.Pointer(&a.inputScales),
			unsafe.Pointer(&heads), unsafe.Pointer(&splits32)); err != nil {
			return err
		}
		return a.project(r, layer.output, a.intermediate, a.output, s.hidden, s.output(), batch, true)
	}

	prepKernel := a.prepareBatch
	if fp16KV {
		prepKernel = a.prepareBatchFP16
	}
	if err := r.gpuLaunch(prepKernel, s.heads+s.kvHeads, batch, threads,
		unsafe.Pointer(&a.query), unsafe.Pointer(&a.nextKey), unsafe.Pointer(&a.nextValue),
		unsafe.Pointer(&layer.queryNorm), unsafe.Pointer(&layer.keyNorm), unsafe.Pointer(&rotary),
		unsafe.Pointer(&keysPtrs), unsafe.Pointer(&valuesPtrs), unsafe.Pointer(&positions),
		unsafe.Pointer(&heads), unsafe.Pointer(&kvHeads), unsafe.Pointer(&width), unsafe.Pointer(&half), unsafe.Pointer(&layer.epsilon)); err != nil {
		return err
	}
	mode := prefillAVXMode(s.width)
	maxN := (min(s.maxVisible, maxCapacity) + splits - 1) / splits
	splitScoreBytes := 4 * maxN
	splitKernel := a.attendSplitKBatch
	if fp16KV {
		splitKernel = a.attendSplitKBatchFP16
	}
	if err := r.gpuLaunchShared(splitKernel, s.heads*splits, batch, threads, splitScoreBytes,
		unsafe.Pointer(&a.query), unsafe.Pointer(&keysPtrs), unsafe.Pointer(&valuesPtrs), unsafe.Pointer(&positions),
		unsafe.Pointer(&a.intermediate), unsafe.Pointer(&splitMeta),
		unsafe.Pointer(&heads), unsafe.Pointer(&kvHeads),
		unsafe.Pointer(&splits32), unsafe.Pointer(&scale), unsafe.Pointer(&mode)); err != nil {
		return err
	}
	if err := r.gpuLaunch(a.attendReduce, s.heads, batch, threads,
		unsafe.Pointer(&a.query), unsafe.Pointer(&a.intermediate), unsafe.Pointer(&splitMeta),
		unsafe.Pointer(&a.quantized), unsafe.Pointer(&a.inputScales),
		unsafe.Pointer(&heads), unsafe.Pointer(&splits32)); err != nil {
		return err
	}
	return a.project(r, layer.output, a.intermediate, a.output, s.hidden, s.output(), batch, true)
}

func (a *residentIndexedAttention) prime(r *RoutedQ4, layer residentIndexedLayer,
	input, rotary, keys, values uint64, past, tokens int) error {
	return a.primeWithPosition(r, layer, input, rotary, keys, values, past, tokens, 0)
}

func (a *residentIndexedAttention) primeWithPosition(r *RoutedQ4, layer residentIndexedLayer,
	input, rotary, keys, values uint64, past, tokens int, devicePosition uint64) error {
	s := a.shape
	quantized, err := a.quantizeInput(r, input, s.hidden, tokens)
	if err != nil {
		return err
	}
	var newKeys, newValues uint64
	if devicePosition != 0 {
		newKeys, newValues = a.nextKey, a.nextValue
	} else {
		offset := uint64(4 * past * s.stride())
		newKeys, newValues = keys+offset, values+offset
	}
	if err := a.project(r, layer.k, input, newKeys, s.stride(), s.hidden, tokens, quantized); err != nil {
		return err
	}
	if err := a.project(r, layer.v, input, newValues, s.stride(), s.hidden, tokens, quantized); err != nil {
		return err
	}
	width, half := int32(s.width), int32(s.rotaryHalf)
	if err := r.gpuLaunch(a.normRoPE, s.kvHeads, tokens, 256, unsafe.Pointer(&newKeys), unsafe.Pointer(&layer.keyNorm),
		unsafe.Pointer(&rotary), unsafe.Pointer(&width), unsafe.Pointer(&half), unsafe.Pointer(&width), unsafe.Pointer(&layer.epsilon)); err != nil {
		return err
	}
	if devicePosition != 0 {
		const threads = 128
		stride := int32(s.stride())
		return r.gpuLaunch(a.appendDecodeKV, (int(stride)+threads-1)/threads, tokens, threads,
			unsafe.Pointer(&keys), unsafe.Pointer(&values), unsafe.Pointer(&newKeys), unsafe.Pointer(&newValues),
			unsafe.Pointer(&devicePosition), unsafe.Pointer(&stride))
	}
	return nil
}
