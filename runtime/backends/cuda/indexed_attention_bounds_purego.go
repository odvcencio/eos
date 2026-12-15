//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"unsafe"
)

const (
	indexerBoundKeyTile    = 64
	indexerBoundQueryRows  = 128
	indexerBoundCandidates = 8192
	indexerBoundMinKeys    = 16384
	indexerBoundMaxKeys    = 262144
)

type indexerBoundScratch struct {
	allocation                                 uint64
	keyCapacity, bytes                         int
	queryCodes, queryNorms, keyCodes, keyNorms uint64
	candidates, counts                         uint64
}

const indexerBoundAuxBytes = 16 << 20

// Reserve scratch only for the optional tensor-core path. The packed
// intervals and the compact FP32 scores reuse the existing score buffer.
func (a *residentIndexedAttention) ensureIndexerBounds(r *RoutedQ4, keys int) (bool, error) {
	if a.idxBounds.keyCapacity >= keys {
		return true, nil
	}
	queryCapacity := (a.tokens + 15) &^ 15
	keyCapacity := max((keys+indexerBoundKeyTile-1)&^(indexerBoundKeyTile-1), a.idxScoreCap)
	if a.idxScoresBorrowed {
		// The fixed score stride is not the number of keys packed so far.
		keyCapacity = indexerBoundMinKeys
		for keyCapacity < keys {
			keyCapacity *= 2
		}
	}
	queryCodesBytes := queryCapacity * 4 * 256
	queryNormsBytes := queryCapacity * 4 * 16
	keyCodesBytes := keyCapacity * 256
	keyNormsBytes := keyCapacity * 16
	candidatesBytes := indexerBoundQueryRows * indexerBoundCandidates * 4
	countsBytes := indexerBoundQueryRows * 4

	auxBytes := queryCodesBytes + queryNormsBytes + keyNormsBytes + candidatesBytes + countsBytes
	useAux := a.idxBoundAux != 0 && auxBytes <= indexerBoundAuxBytes
	bytes := keyCodesBytes
	if !useAux {
		bytes += auxBytes
	}
	if prev := a.idxBounds; prev.allocation != 0 {
		// In aux mode prev.bytes/prev.allocation describe only the
		// keyCodes allocation; the aux buffer is borrowed and is
		// never freed or overwritten here.
		if err := r.freePrefillBuffer(prev.allocation, prev.bytes); err != nil {
			return false, err
		}
		a.idxBounds = indexerBoundScratch{}
	}
	var address uint64
	const cudaOutOfMemory = 2
	code := r.d.alloc(&address, uintptr(bytes))
	if code == cudaOutOfMemory {
		return false, nil
	}
	if err := routedCUDAError("allocate bounded indexer workspace", code); err != nil {
		return false, err
	}
	r.allocations = append(r.allocations, address)
	r.stats.TotalDeviceBufferBytes += uint64(bytes)
	s := indexerBoundScratch{allocation: address, keyCapacity: keyCapacity, bytes: bytes}
	// All planes are multiples of 16 bytes. Only the allocation beginning at
	// address is owned here. Expert activations are dead throughout selection.
	s.queryCodes = address
	if useAux {
		s.queryCodes = a.idxBoundAux
	}
	s.queryNorms = s.queryCodes + uint64(queryCodesBytes)
	s.keyNorms = s.queryNorms + uint64(queryNormsBytes)
	s.keyCodes = address
	if !useAux {
		s.keyCodes = s.keyNorms
		s.keyNorms += uint64(keyCodesBytes)
	}
	s.candidates = s.keyNorms + uint64(keyNormsBytes)
	s.counts = s.candidates + uint64(candidatesBytes)
	a.idxBounds = s
	return true, nil
}

func (a *residentIndexedAttention) selectBoundedPrefill(r *RoutedQ4, idxKeys uint64, past, tokens int) (bool, error) {
	if a.idxBoundPackQuery == 0 || tokens < 1024 || a.idxHeads != 4 || a.idxWidth != 128 || a.idxBlock != 4 ||
		a.idxScoreRows < 96 {
		return false, nil
	}
	keys := (past + tokens) / a.idxBlock
	if keys < indexerBoundMinKeys || keys > indexerBoundMaxKeys {
		return false, nil
	}
	ok, err := a.ensureIndexerBounds(r, keys)
	if err != nil || !ok {
		return false, err
	}
	s := &a.idxBounds
	tokens32, keys32 := int32(tokens), int32(keys)
	paddedQ, paddedK := (tokens32+15)&^15, (keys32+indexerBoundKeyTile-1)&^(indexerBoundKeyTile-1)
	if err := r.gpuLaunch(a.idxBoundPackQuery, int(paddedQ)/2, 1, 256, unsafe.Pointer(&a.idxQKOut),
		unsafe.Pointer(&s.queryCodes), unsafe.Pointer(&s.queryNorms), unsafe.Pointer(&tokens32), unsafe.Pointer(&paddedQ)); err != nil {
		return false, err
	}
	if err := r.gpuLaunch(a.idxBoundPackKey, int(paddedK)/8, 1, 256, unsafe.Pointer(&idxKeys),
		unsafe.Pointer(&s.keyCodes), unsafe.Pointer(&s.keyNorms), unsafe.Pointer(&keys32), unsafe.Pointer(&paddedK)); err != nil {
		return false, err
	}
	limit := indexerPrefillScoreRows
	if keys < indexerCompactGridMaxBlocks {
		limit = indexerBoundQueryRows
	}
	rows := min(limit, a.idxScoreRows) &^ 15
	past32, idxBlock32 := int32(past), int32(a.idxBlock)
	topK, stride, capacity := int32(a.idxBudget/a.idxBlock), int32(a.idxScoreCap), int32(indexerBoundCandidates)
	for off := 0; off < tokens; off += rows {
		chunk := min(rows, tokens-off)
		off32, chunk32 := int32(off), int32(chunk)
		maxBlocks := (past + off + chunk) / a.idxBlock
		gridX := min(256, (maxBlocks+indexerBoundKeyTile-1)/indexerBoundKeyTile)
		if err := r.gpuLaunch(a.idxBoundTensor, gridX, (chunk+15)/16, 128,
			unsafe.Pointer(&s.queryCodes), unsafe.Pointer(&s.keyCodes), unsafe.Pointer(&s.queryNorms), unsafe.Pointer(&s.keyNorms),
			unsafe.Pointer(&a.idxScores),
			unsafe.Pointer(&past32), unsafe.Pointer(&off32), unsafe.Pointer(&chunk32), unsafe.Pointer(&idxBlock32),
			unsafe.Pointer(&topK), unsafe.Pointer(&stride)); err != nil {
			return false, err
		}
		if keys >= indexerCompactGridMaxBlocks {
			if err := r.gpuLaunch(a.idxBoundHistogramSplit, 8, chunk, 128,
				unsafe.Pointer(&a.idxScores), unsafe.Pointer(&s.candidates),
				unsafe.Pointer(&past32), unsafe.Pointer(&off32), unsafe.Pointer(&idxBlock32),
				unsafe.Pointer(&topK), unsafe.Pointer(&stride), unsafe.Pointer(&capacity)); err != nil {
				return false, err
			}
			if err := r.gpuLaunch(a.idxBoundFilterSharded, 1, chunk, 256, unsafe.Pointer(&a.idxScores),
				unsafe.Pointer(&s.candidates), unsafe.Pointer(&s.counts),
				unsafe.Pointer(&past32), unsafe.Pointer(&off32), unsafe.Pointer(&idxBlock32),
				unsafe.Pointer(&topK), unsafe.Pointer(&stride), unsafe.Pointer(&capacity)); err != nil {
				return false, err
			}
		} else if err := r.gpuLaunch(a.idxBoundFilter, 1, chunk, 256, unsafe.Pointer(&a.idxScores),
			unsafe.Pointer(&s.candidates), unsafe.Pointer(&s.counts),
			unsafe.Pointer(&past32), unsafe.Pointer(&off32), unsafe.Pointer(&idxBlock32),
			unsafe.Pointer(&topK), unsafe.Pointer(&stride), unsafe.Pointer(&capacity)); err != nil {
			return false, err
		}
		if err := r.gpuLaunch(a.idxBoundRescore, 16, chunk, 256, unsafe.Pointer(&a.idxQKOut), unsafe.Pointer(&idxKeys),
			unsafe.Pointer(&a.idxScores), unsafe.Pointer(&s.candidates), unsafe.Pointer(&s.counts),
			unsafe.Pointer(&past32), unsafe.Pointer(&off32), unsafe.Pointer(&idxBlock32),
			unsafe.Pointer(&topK), unsafe.Pointer(&stride), unsafe.Pointer(&capacity)); err != nil {
			return false, err
		}
		if err := r.gpuLaunch(a.idxBoundTopK, 1, chunk, 256, unsafe.Pointer(&a.idxScores),
			unsafe.Pointer(&s.candidates), unsafe.Pointer(&s.counts), unsafe.Pointer(&past32), unsafe.Pointer(&off32),
			unsafe.Pointer(&a.idxSelBlocks), unsafe.Pointer(&idxBlock32), unsafe.Pointer(&topK), unsafe.Pointer(&stride),
			unsafe.Pointer(&capacity)); err != nil {
			return false, err
		}
	}
	return true, nil
}

func (a *residentIndexedAttention) loadIndexerBoundKernels(r *RoutedQ4) error {
	return r.loadPrefillKernels(
		prefillKernel{"eos_index_bound_pack_query", &a.idxBoundPackQuery},
		prefillKernel{"eos_index_bound_pack_key", &a.idxBoundPackKey},
		prefillKernel{"eos_index_bound_tensor", &a.idxBoundTensor},
		prefillKernel{"eos_index_bound_filter", &a.idxBoundFilter},
		prefillKernel{"eos_index_bound_histogram_split", &a.idxBoundHistogramSplit},
		prefillKernel{"eos_index_bound_filter_split_sharded", &a.idxBoundFilterSharded},
		prefillKernel{"eos_index_bound_rescore", &a.idxBoundRescore},
		prefillKernel{"eos_index_bound_topk", &a.idxBoundTopK},
	)
}
