package eosruntime

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"unicode"

	"m31labs.dev/turboquant"
)

const (
	needleIndexMagic       = "EOSI"
	needleIndexVersion     = uint32(1)
	needleIndexHeaderLen   = 12 // 4 magic + 4 version + 4 metaLen
	needleEmbedBatchSize   = 64
	defaultRouteTopK       = 5
	defaultRouteTemp       = 0.1
	defaultNeedleTQSeed    = int64(0x454f535f4e444c31)
	parallelRouteThreshold = 2048
	fastScanTileBlocks     = 32 // 32 * 32 = 1024 vectors per L1-resident stack tile
)

// NeedleEmbedFormat selects how L2-normalized needle embeddings are stored in NeedleIndex.
type NeedleEmbedFormat string

const (
	NeedleEmbedFormatF32   NeedleEmbedFormat = "f32"    // Dense float32 (4 B/dim, lossless)
	NeedleEmbedFormatQ8    NeedleEmbedFormat = "q8"     // Symmetric int8 + FP16 scale (~1 B/dim)
	NeedleEmbedFormatTQ4   NeedleEmbedFormat = "tq4"    // 4-bit TurboQuant SRHT FastScan (~0.62 B/dim)
	NeedleEmbedFormatTQ3   NeedleEmbedFormat = "tq3"    // 3-bit TurboQuant SRHT FastScan (~0.38 B/dim)
	NeedleEmbedFormatTQMRL NeedleEmbedFormat = "tq_mrl" // Block-FWHT Matryoshka [4,4,2,2] FastScan (~0.44 B/dim)
)

// ParseNeedleEmbedFormat normalizes an embedding storage format string.
func ParseNeedleEmbedFormat(raw string) (NeedleEmbedFormat, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", "f32", "float32", "dense":
		return NeedleEmbedFormatF32, nil
	case "q8", "int8":
		return NeedleEmbedFormatQ8, nil
	case "tq4", "tq", "turboquant":
		return NeedleEmbedFormatTQ4, nil
	case "tq3":
		return NeedleEmbedFormatTQ3, nil
	case "tq_mrl", "tqmrl", "matryoshka":
		return NeedleEmbedFormatTQMRL, nil
	default:
		return "", fmt.Errorf("unsupported needle embedding format %q (want f32, q8, tq4, tq3, or tq_mrl)", raw)
	}
}

// NeedleIndexEntry stores indexed metadata, optional float32 embedding vector, and lexical terms for one needle.
type NeedleIndexEntry struct {
	Spec         NeedleSpec `json:"spec"`
	Path         string     `json:"path,omitempty"`
	FileBytes    int64      `json:"file_bytes,omitempty"`
	Embedding    []float32  `json:"embedding,omitempty"`
	LexicalTerms []string   `json:"lexical_terms,omitempty"`
}

// NeedleIndex holds a searchable collection of LoRA needles with fast hybrid
// dense/quantized-vector + inverted-lexical + language routing.
type NeedleIndex struct {
	Version         int                `json:"version"`
	EmbedderSpaceID string             `json:"embedder_space_id,omitempty"`
	EmbedDim        int                `json:"embed_dim"`
	EmbeddingFormat NeedleEmbedFormat  `json:"embedding_format,omitempty"`
	TQSeed          int64              `json:"tq_seed,omitempty"`
	Entries         []NeedleIndexEntry `json:"entries"`

	mu               sync.RWMutex
	idToIndex        map[string]int
	inverted         map[string][]int32
	hasEmbeddingBits []uint64
	langIntern       map[string]uint8
	entryLangMask    []uint64
	overflowLangs    map[int]map[string]struct{}

	// Active vector backing store (only one format is populated at a time):
	flatEmbeddings   []float32
	flatEmbeddingsQ8 []int8
	scalesQ8         []float32
	tqQuant          *turboquant.IPQuantizer
	tqCorpus         *turboquant.FastScanCorpus
	tqMRLQuant       *turboquant.MatryoshkaIPQuantizer
	tqMRLBands       []*turboquant.FastScanCorpus
	tqOverrides      map[int][]float32
}

type routeScratch struct {
	lexHits []uint16
	qInt8   []int8
}

var routeScratchPool = sync.Pool{
	New: func() any {
		return &routeScratch{}
	},
}

func defaultMRLSpecForDim(dim int) (turboquant.MatryoshkaSpec, error) {
	switch {
	case dim == 384:
		return turboquant.MatryoshkaSpec{
			BandDims: []int{64, 64, 128, 128},
			BandBits: []int{4, 4, 2, 2},
			Rounds:   turboquant.DefaultHadamardRounds,
		}, nil
	case dim == 256:
		return turboquant.MatryoshkaSpec{
			BandDims: []int{64, 64, 128},
			BandBits: []int{4, 4, 2},
			Rounds:   turboquant.DefaultHadamardRounds,
		}, nil
	case dim >= 8 && dim%4 == 0:
		q := dim / 4
		rem := dim - 3*q
		return turboquant.MatryoshkaSpec{
			BandDims: []int{q, q, q, rem},
			BandBits: []int{4, 4, 2, 2},
			Rounds:   turboquant.DefaultHadamardRounds,
		}, nil
	default:
		return turboquant.MatryoshkaSpec{}, fmt.Errorf("matryoshka needle index requires embed_dim >= 8 divisible by 4, got %d", dim)
	}
}

func (idx *NeedleIndex) effectiveFormatLocked() NeedleEmbedFormat {
	fmtNorm, err := ParseNeedleEmbedFormat(string(idx.EmbeddingFormat))
	if err != nil {
		return NeedleEmbedFormatF32
	}
	return fmtNorm
}

func (idx *NeedleIndex) effectiveSeedLocked() int64 {
	if idx.TQSeed != 0 {
		return idx.TQSeed
	}
	return defaultNeedleTQSeed
}

func (idx *NeedleIndex) hasEmbeddingAtLocked(i int) bool {
	word := i >> 6
	if word < 0 || word >= len(idx.hasEmbeddingBits) {
		return false
	}
	return (idx.hasEmbeddingBits[word] & (uint64(1) << uint(i&63))) != 0
}

func (idx *NeedleIndex) setHasEmbeddingLocked(i int, has bool) {
	needWords := (i >> 6) + 1
	if len(idx.hasEmbeddingBits) < needWords {
		grown := make([]uint64, needWords)
		copy(grown, idx.hasEmbeddingBits)
		idx.hasEmbeddingBits = grown
	}
	mask := uint64(1) << uint(i&63)
	if has {
		idx.hasEmbeddingBits[i>>6] |= mask
	} else {
		idx.hasEmbeddingBits[i>>6] &^= mask
	}
}

func (idx *NeedleIndex) encodeEntryLangsLocked(entryIdx int, langs []string) uint64 {
	if idx.langIntern == nil {
		idx.langIntern = make(map[string]uint8, 16)
	}
	var mask uint64
	for _, lang := range langs {
		norm := strings.ToLower(strings.TrimSpace(lang))
		if norm == "" {
			continue
		}
		bitIdx, ok := idx.langIntern[norm]
		if !ok {
			if len(idx.langIntern) < 64 {
				bitIdx = uint8(len(idx.langIntern))
				idx.langIntern[norm] = bitIdx
				ok = true
			}
		}
		if ok {
			mask |= uint64(1) << bitIdx
		} else {
			if idx.overflowLangs == nil {
				idx.overflowLangs = make(map[int]map[string]struct{})
			}
			set := idx.overflowLangs[entryIdx]
			if set == nil {
				set = make(map[string]struct{})
				idx.overflowLangs[entryIdx] = set
			}
			set[norm] = struct{}{}
		}
	}
	return mask
}

func (idx *NeedleIndex) lookupLangFilterLocked(queryLang string) (mask uint64, checkOverflow bool, normLang string) {
	normLang = strings.ToLower(strings.TrimSpace(queryLang))
	if normLang == "" {
		return 0, false, ""
	}
	if idx.langIntern != nil {
		if bitIdx, ok := idx.langIntern[normLang]; ok {
			return uint64(1) << bitIdx, false, normLang
		}
	}
	return 0, len(idx.overflowLangs) > 0, normLang
}

// VectorMemoryBytes returns the allocated byte footprint of the active dense or quantized vector store.
func (idx *NeedleIndex) VectorMemoryBytes() int64 {
	if idx == nil {
		return 0
	}
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	return idx.vectorMemoryBytesLocked()
}

func (idx *NeedleIndex) vectorMemoryBytesLocked() int64 {
	switch idx.effectiveFormatLocked() {
	case NeedleEmbedFormatQ8:
		return int64(len(idx.flatEmbeddingsQ8)) + int64(len(idx.scalesQ8))*4
	case NeedleEmbedFormatTQ4, NeedleEmbedFormatTQ3:
		var total int64
		if idx.tqCorpus != nil {
			total += int64(idx.tqCorpus.BytesAllocated())
		}
		for _, ov := range idx.tqOverrides {
			total += int64(len(ov)) * 4
		}
		return total
	case NeedleEmbedFormatTQMRL:
		var total int64
		for _, bc := range idx.tqMRLBands {
			if bc != nil {
				total += int64(bc.BytesAllocated())
			}
		}
		for _, ov := range idx.tqOverrides {
			total += int64(len(ov)) * 4
		}
		return total
	default:
		return int64(len(idx.flatEmbeddings)) * 4
	}
}

// RouterMemoryBytes returns the combined memory footprint in bytes of the active vector store,
// language bitmasks, embedding presence bitset, and inverted lexical posting slices.
func (idx *NeedleIndex) RouterMemoryBytes() int64 {
	if idx == nil {
		return 0
	}
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	total := idx.vectorMemoryBytesLocked()
	total += int64(len(idx.hasEmbeddingBits)) * 8
	total += int64(len(idx.entryLangMask)) * 8
	for _, postings := range idx.inverted {
		total += int64(len(postings)) * 4
	}
	return total
}

func (idx *NeedleIndex) clearVectorStoresLocked() {
	idx.flatEmbeddings = nil
	idx.flatEmbeddingsQ8 = nil
	idx.scalesQ8 = nil
	idx.tqQuant = nil
	idx.tqCorpus = nil
	idx.tqMRLQuant = nil
	idx.tqMRLBands = nil
	idx.tqOverrides = nil
}

// QuantizeEmbeddings converts the index's vector store in place to the requested format
// ("q8", "tq4", "tq3", "tq_mrl", or "f32") and releases redundant per-entry float32 slices
// when quantized so 100K-needle indices stay compact in memory.
func (idx *NeedleIndex) QuantizeEmbeddings(format NeedleEmbedFormat) error {
	if idx == nil {
		return fmt.Errorf("nil needle index")
	}
	targetFmt, err := ParseNeedleEmbedFormat(string(format))
	if err != nil {
		return err
	}

	idx.mu.Lock()
	defer idx.mu.Unlock()
	return idx.quantizeLocked(targetFmt)
}

func (idx *NeedleIndex) quantizeLocked(targetFmt NeedleEmbedFormat) error {
	if idx.idToIndex == nil || idx.inverted == nil {
		idx.rebuildMetadataLocked()
	}
	n := len(idx.Entries)
	dim := idx.EmbedDim
	if dim == 0 {
		for i := range idx.Entries {
			if len(idx.Entries[i].Embedding) > 0 {
				dim = len(idx.Entries[i].Embedding)
				idx.EmbedDim = dim
				break
			}
		}
	}
	if dim <= 0 || n == 0 {
		idx.clearVectorStoresLocked()
		idx.EmbeddingFormat = targetFmt
		return nil
	}

	curFmt := idx.effectiveFormatLocked()
	if curFmt == targetFmt && idx.hasPopulatedStoreForFormatLocked(targetFmt) {
		if targetFmt != NeedleEmbedFormatF32 {
			for i := range idx.Entries {
				idx.Entries[i].Embedding = nil
			}
		}
		return nil
	}

	var reconCols [][]float32
	if (curFmt == NeedleEmbedFormatTQ4 || curFmt == NeedleEmbedFormatTQ3 || curFmt == NeedleEmbedFormatTQMRL) &&
		len(idx.flatEmbeddings) == 0 && len(idx.flatEmbeddingsQ8) == 0 {
		reconCols = idx.reconstructTQColumnsLocked()
	}

	readVecInto := func(i int, dst []float32) bool {
		if len(idx.Entries[i].Embedding) == dim {
			copy(dst, idx.Entries[i].Embedding)
			l2NormalizeInPlace(dst)
			return true
		}
		if !idx.hasEmbeddingAtLocked(i) {
			return false
		}
		if ov, ok := idx.tqOverrides[i]; ok && len(ov) == dim {
			copy(dst, ov)
			return true
		}
		switch curFmt {
		case NeedleEmbedFormatF32:
			if len(idx.flatEmbeddings) >= (i+1)*dim {
				copy(dst, idx.flatEmbeddings[i*dim:(i+1)*dim])
				return true
			}
		case NeedleEmbedFormatQ8:
			if len(idx.flatEmbeddingsQ8) >= (i+1)*dim && len(idx.scalesQ8) > i {
				dequantizeRowQ8(dst, idx.flatEmbeddingsQ8[i*dim:(i+1)*dim], idx.scalesQ8[i])
				l2NormalizeInPlace(dst)
				return true
			}
		case NeedleEmbedFormatTQ4, NeedleEmbedFormatTQ3, NeedleEmbedFormatTQMRL:
			if len(reconCols) == dim {
				for d := 0; d < dim; d++ {
					dst[d] = reconCols[d][i]
				}
				l2NormalizeInPlace(dst)
				return true
			}
		}
		return false
	}

	seed := idx.effectiveSeedLocked()
	idx.TQSeed = seed
	workers := min(runtime.GOMAXPROCS(0), 16)
	if workers < 1 {
		workers = 1
	}

	switch targetFmt {
	case NeedleEmbedFormatF32:
		newFlat := make([]float32, n*dim)
		newBits := make([]uint64, (n+63)>>6)
		for i := 0; i < n; i++ {
			dst := newFlat[i*dim : (i+1)*dim]
			if readVecInto(i, dst) {
				idx.Entries[i].Embedding = dst
				newBits[i>>6] |= uint64(1) << uint(i&63)
			} else {
				idx.Entries[i].Embedding = nil
			}
		}
		idx.clearVectorStoresLocked()
		idx.flatEmbeddings = newFlat
		idx.hasEmbeddingBits = newBits
		idx.EmbeddingFormat = NeedleEmbedFormatF32
		return nil

	case NeedleEmbedFormatQ8:
		newQ8 := make([]int8, n*dim)
		newScales := make([]float32, n)
		has := make([]bool, n)
		if n < 1024 || workers == 1 {
			vBuf := make([]float32, dim)
			for i := 0; i < n; i++ {
				if readVecInto(i, vBuf) {
					newScales[i] = quantizeRowQ8(newQ8[i*dim:(i+1)*dim], vBuf)
					has[i] = true
				}
			}
		} else {
			chunk := (n + workers - 1) / workers
			var wg sync.WaitGroup
			for w := 0; w < workers; w++ {
				s := w * chunk
				if s >= n {
					break
				}
				e := min(s+chunk, n)
				wg.Add(1)
				go func(start, end int) {
					defer wg.Done()
					vBuf := make([]float32, dim)
					for i := start; i < end; i++ {
						if readVecInto(i, vBuf) {
							newScales[i] = quantizeRowQ8(newQ8[i*dim:(i+1)*dim], vBuf)
							has[i] = true
						}
					}
				}(s, e)
			}
			wg.Wait()
		}
		newBits := make([]uint64, (n+63)>>6)
		for i := 0; i < n; i++ {
			if has[i] {
				newBits[i>>6] |= uint64(1) << uint(i&63)
			}
			idx.Entries[i].Embedding = nil
		}
		idx.clearVectorStoresLocked()
		idx.flatEmbeddingsQ8 = newQ8
		idx.scalesQ8 = newScales
		idx.hasEmbeddingBits = newBits
		idx.EmbeddingFormat = NeedleEmbedFormatQ8
		return nil

	case NeedleEmbedFormatTQ4, NeedleEmbedFormatTQ3:
		if dim < 2 {
			return fmt.Errorf("turboquant needle index requires embed_dim >= 2, got %d", dim)
		}
		bits := 4
		if targetFmt == NeedleEmbedFormatTQ3 {
			bits = 3
		}
		q := turboquant.NewIPSRHTWithSeed(dim, bits, seed)
		corpus := turboquant.NewFastScanCorpusCap(q, n)
		newBits := make([]uint64, (n+63)>>6)
		const batchSize = 4096
		batchQX := make([]turboquant.IPQuantized, min(n, batchSize))
		batchHas := make([]bool, min(n, batchSize))
		for k := range batchQX {
			batchQX[k] = turboquant.AllocIPQuantized(dim, bits)
		}
		zeroQX := turboquant.AllocIPQuantized(dim, bits)
		zeroQX.Norm = 0
		zeroQX.ResNorm = 0

		for base := 0; base < n; base += batchSize {
			cnt := min(batchSize, n-base)
			if cnt < 256 || workers == 1 {
				vBuf := make([]float32, dim)
				for k := 0; k < cnt; k++ {
					if readVecInto(base+k, vBuf) {
						q.QuantizeTo(&batchQX[k], vBuf)
						batchHas[k] = true
					} else {
						batchHas[k] = false
					}
				}
			} else {
				subChunk := (cnt + workers - 1) / workers
				var wg sync.WaitGroup
				for w := 0; w < workers; w++ {
					s := w * subChunk
					if s >= cnt {
						break
					}
					e := min(s+subChunk, cnt)
					wg.Add(1)
					go func(start, end int) {
						defer wg.Done()
						vBuf := make([]float32, dim)
						for k := start; k < end; k++ {
							if readVecInto(base+k, vBuf) {
								q.QuantizeTo(&batchQX[k], vBuf)
								batchHas[k] = true
							} else {
								batchHas[k] = false
							}
						}
					}(s, e)
				}
				wg.Wait()
			}
			for k := 0; k < cnt; k++ {
				i := base + k
				if batchHas[k] {
					corpus.Append(batchQX[k])
					newBits[i>>6] |= uint64(1) << uint(i&63)
				} else {
					corpus.Append(zeroQX)
				}
				idx.Entries[i].Embedding = nil
			}
		}
		idx.clearVectorStoresLocked()
		idx.tqQuant = q
		idx.tqCorpus = corpus
		idx.hasEmbeddingBits = newBits
		idx.EmbeddingFormat = targetFmt
		return nil

	case NeedleEmbedFormatTQMRL:
		spec, err := defaultMRLSpecForDim(dim)
		if err != nil {
			return err
		}
		mq := turboquant.NewMatryoshkaIPWithSeed(spec, seed)
		numBands := len(spec.BandDims)
		bands := make([]*turboquant.FastScanCorpus, numBands)
		zeroBands := make([]turboquant.IPQuantized, numBands)
		for b := 0; b < numBands; b++ {
			bSeed := turboquant.MatryoshkaBandSeed(seed, b)
			bq := turboquant.NewIPSRHTWithSeed(spec.BandDims[b], spec.BandBits[b], bSeed)
			bands[b] = turboquant.NewFastScanCorpusCap(bq, n)
			zb := turboquant.AllocIPQuantized(spec.BandDims[b], spec.BandBits[b])
			zb.Norm = 0
			zb.ResNorm = 0
			zeroBands[b] = zb
		}
		newBits := make([]uint64, (n+63)>>6)
		const batchSize = 4096
		batchMQX := make([]turboquant.MatryoshkaIPQuantized, min(n, batchSize))
		batchHas := make([]bool, min(n, batchSize))
		for k := range batchMQX {
			batchMQX[k] = mq.AllocQuantized()
		}
		for base := 0; base < n; base += batchSize {
			cnt := min(batchSize, n-base)
			if cnt < 256 || workers == 1 {
				vBuf := make([]float32, dim)
				for k := 0; k < cnt; k++ {
					if readVecInto(base+k, vBuf) {
						mq.QuantizeTo(&batchMQX[k], vBuf)
						batchHas[k] = true
					} else {
						batchHas[k] = false
					}
				}
			} else {
				subChunk := (cnt + workers - 1) / workers
				var wg sync.WaitGroup
				for w := 0; w < workers; w++ {
					s := w * subChunk
					if s >= cnt {
						break
					}
					e := min(s+subChunk, cnt)
					wg.Add(1)
					go func(start, end int) {
						defer wg.Done()
						vBuf := make([]float32, dim)
						for k := start; k < end; k++ {
							if readVecInto(base+k, vBuf) {
								mq.QuantizeTo(&batchMQX[k], vBuf)
								batchHas[k] = true
							} else {
								batchHas[k] = false
							}
						}
					}(s, e)
				}
				wg.Wait()
			}
			for k := 0; k < cnt; k++ {
				i := base + k
				if batchHas[k] {
					for b := 0; b < numBands; b++ {
						bands[b].Append(batchMQX[k].Bands[b])
					}
					newBits[i>>6] |= uint64(1) << uint(i&63)
				} else {
					for b := 0; b < numBands; b++ {
						bands[b].Append(zeroBands[b])
					}
				}
				idx.Entries[i].Embedding = nil
			}
		}
		idx.clearVectorStoresLocked()
		idx.tqMRLQuant = mq
		idx.tqMRLBands = bands
		idx.hasEmbeddingBits = newBits
		idx.EmbeddingFormat = NeedleEmbedFormatTQMRL
		return nil
	}
	return fmt.Errorf("unsupported needle embedding format %q", targetFmt)
}

func (idx *NeedleIndex) hasPopulatedStoreForFormatLocked(fmtNorm NeedleEmbedFormat) bool {
	n := len(idx.Entries)
	dim := idx.EmbedDim
	switch fmtNorm {
	case NeedleEmbedFormatF32:
		return len(idx.flatEmbeddings) == n*dim
	case NeedleEmbedFormatQ8:
		return len(idx.flatEmbeddingsQ8) == n*dim && len(idx.scalesQ8) == n
	case NeedleEmbedFormatTQ4, NeedleEmbedFormatTQ3:
		return idx.tqCorpus != nil && idx.tqCorpus.Len() == n
	case NeedleEmbedFormatTQMRL:
		return len(idx.tqMRLBands) > 0 && idx.tqMRLBands[0].Len() == n
	default:
		return false
	}
}

func (idx *NeedleIndex) reconstructTQColumnsLocked() [][]float32 {
	n := len(idx.Entries)
	dim := idx.EmbedDim
	if n == 0 || dim <= 0 {
		return nil
	}
	cols := make([][]float32, dim)
	basis := make([]float32, dim)
	switch idx.effectiveFormatLocked() {
	case NeedleEmbedFormatTQ4, NeedleEmbedFormatTQ3:
		if idx.tqCorpus == nil || idx.tqCorpus.Len() != n {
			return nil
		}
		for d := 0; d < dim; d++ {
			basis[d] = 1
			col := make([]float32, n)
			idx.tqCorpus.ScoreQueryTo(col, basis)
			basis[d] = 0
			cols[d] = col
		}
	case NeedleEmbedFormatTQMRL:
		if idx.tqMRLQuant == nil || len(idx.tqMRLBands) == 0 || idx.tqMRLBands[0].Len() != n {
			return nil
		}
		tmp := make([]float32, n)
		for d := 0; d < dim; d++ {
			basis[d] = 1
			mpq := idx.tqMRLQuant.PrepareQuery(basis)
			col := make([]float32, n)
			idx.tqMRLBands[0].ScorePreparedTo(col, mpq.BandFast[0])
			for b := 1; b < len(idx.tqMRLBands); b++ {
				idx.tqMRLBands[b].ScorePreparedTo(tmp, mpq.BandFast[b])
				for i := 0; i < n; i++ {
					col[i] += tmp[i]
				}
			}
			basis[d] = 0
			cols[d] = col
		}
	}
	return cols
}

// RebuildLookup reconstructs the internal ID map, inverted lexical index,
// language bitmasks, and vector store for the index's configured EmbeddingFormat.
func (idx *NeedleIndex) RebuildLookup() {
	if idx == nil {
		return
	}
	idx.mu.Lock()
	defer idx.mu.Unlock()
	idx.rebuildLookupLocked()
}

func (idx *NeedleIndex) rebuildMetadataLocked() {
	n := len(idx.Entries)
	if idx.Version <= 0 {
		idx.Version = int(needleIndexVersion)
	}
	if idx.EmbedDim == 0 {
		for i := range idx.Entries {
			if len(idx.Entries[i].Embedding) > 0 {
				idx.EmbedDim = len(idx.Entries[i].Embedding)
				break
			}
		}
	}
	idx.idToIndex = make(map[string]int, n)
	idx.inverted = make(map[string][]int32, min(n*2+16, 65536))
	idx.langIntern = make(map[string]uint8, 16)
	idx.overflowLangs = nil
	idx.entryLangMask = make([]uint64, n)

	for i := range idx.Entries {
		e := &idx.Entries[i]
		if e.Spec.ID != "" {
			idx.idToIndex[e.Spec.ID] = i
		}
		if len(e.LexicalTerms) == 0 {
			e.LexicalTerms = extractNeedleLexicalTerms(e.Spec)
		} else {
			e.LexicalTerms = normalizeLexicalTerms(e.LexicalTerms)
		}
		for _, term := range e.LexicalTerms {
			idx.inverted[term] = append(idx.inverted[term], int32(i))
		}
		idx.entryLangMask[i] = idx.encodeEntryLangsLocked(i, e.Spec.Languages)
	}
}

func (idx *NeedleIndex) rebuildLookupLocked() {
	idx.rebuildMetadataLocked()
	n := len(idx.Entries)
	fmtNorm := idx.effectiveFormatLocked()
	if idx.hasPopulatedStoreForFormatLocked(fmtNorm) {
		anyInline := false
		for i := range idx.Entries {
			if len(idx.Entries[i].Embedding) == idx.EmbedDim && idx.EmbedDim > 0 {
				anyInline = true
				break
			}
		}
		if !anyInline && fmtNorm != NeedleEmbedFormatF32 {
			return
		}
	}

	idx.hasEmbeddingBits = make([]uint64, (n+63)>>6)
	if idx.EmbedDim <= 0 || n == 0 {
		idx.clearVectorStoresLocked()
		return
	}

	if fmtNorm == NeedleEmbedFormatF32 {
		idx.clearVectorStoresLocked()
		idx.flatEmbeddings = make([]float32, n*idx.EmbedDim)
		for i := range idx.Entries {
			e := &idx.Entries[i]
			if len(e.Embedding) == idx.EmbedDim {
				dst := idx.flatEmbeddings[i*idx.EmbedDim : (i+1)*idx.EmbedDim]
				copy(dst, e.Embedding)
				l2NormalizeInPlace(dst)
				e.Embedding = dst
				idx.hasEmbeddingBits[i>>6] |= uint64(1) << uint(i&63)
			}
		}
		return
	}

	// Quantize directly from Entries[i].Embedding in parallel without allocating a temporary float32 slab.
	idx.clearVectorStoresLocked()
	idx.EmbeddingFormat = NeedleEmbedFormatF32
	_ = idx.quantizeLocked(fmtNorm)
}

// Upsert inserts or updates a NeedleIndexEntry in place without rebuilding the entire index.
func (idx *NeedleIndex) Upsert(entry NeedleIndexEntry) {
	if idx == nil {
		return
	}
	idx.mu.Lock()
	defer idx.mu.Unlock()

	if idx.Version <= 0 {
		idx.Version = int(needleIndexVersion)
	}
	if idx.idToIndex == nil || idx.inverted == nil {
		idx.rebuildLookupLocked()
	}

	if len(entry.LexicalTerms) == 0 {
		entry.LexicalTerms = extractNeedleLexicalTerms(entry.Spec)
	} else {
		entry.LexicalTerms = normalizeLexicalTerms(entry.LexicalTerms)
	}

	fmtNorm := idx.effectiveFormatLocked()
	if idx.EmbedDim == 0 && len(entry.Embedding) > 0 {
		idx.EmbedDim = len(entry.Embedding)
		if len(idx.Entries) > 0 && fmtNorm == NeedleEmbedFormatF32 {
			idx.flatEmbeddings = make([]float32, len(idx.Entries)*idx.EmbedDim)
		}
	}

	var normEmb []float32
	hasEmb := false
	if idx.EmbedDim > 0 && len(entry.Embedding) == idx.EmbedDim {
		normEmb = make([]float32, idx.EmbedDim)
		copy(normEmb, entry.Embedding)
		l2NormalizeInPlace(normEmb)
		hasEmb = true
	}

	if existingIdx, ok := idx.idToIndex[entry.Spec.ID]; ok && entry.Spec.ID != "" {
		oldTerms := idx.Entries[existingIdx].LexicalTerms
		removeInvertedTerms(idx.inverted, int32(existingIdx), oldTerms, entry.LexicalTerms)
		addInvertedTerms(idx.inverted, int32(existingIdx), oldTerms, entry.LexicalTerms)

		if idx.overflowLangs != nil {
			delete(idx.overflowLangs, existingIdx)
		}
		idx.entryLangMask[existingIdx] = idx.encodeEntryLangsLocked(existingIdx, entry.Spec.Languages)
		idx.setHasEmbeddingLocked(existingIdx, hasEmb)

		if fmtNorm != NeedleEmbedFormatF32 {
			entry.Embedding = nil
		}
		idx.Entries[existingIdx] = entry

		if idx.EmbedDim > 0 {
			switch fmtNorm {
			case NeedleEmbedFormatF32:
				dst := idx.flatEmbeddings[existingIdx*idx.EmbedDim : (existingIdx+1)*idx.EmbedDim]
				if hasEmb {
					copy(dst, normEmb)
					idx.Entries[existingIdx].Embedding = dst
				} else {
					clear(dst)
					idx.Entries[existingIdx].Embedding = nil
				}
			case NeedleEmbedFormatQ8:
				dst := idx.flatEmbeddingsQ8[existingIdx*idx.EmbedDim : (existingIdx+1)*idx.EmbedDim]
				if hasEmb {
					idx.scalesQ8[existingIdx] = quantizeRowQ8(dst, normEmb)
				} else {
					clear(dst)
					idx.scalesQ8[existingIdx] = 0
				}
			case NeedleEmbedFormatTQ4, NeedleEmbedFormatTQ3, NeedleEmbedFormatTQMRL:
				if idx.tqOverrides == nil {
					idx.tqOverrides = make(map[int][]float32)
				}
				if hasEmb {
					idx.tqOverrides[existingIdx] = normEmb
				} else {
					delete(idx.tqOverrides, existingIdx)
				}
			}
		}
		return
	}

	newIdx := len(idx.Entries)
	if fmtNorm != NeedleEmbedFormatF32 {
		entry.Embedding = nil
	}
	idx.Entries = append(idx.Entries, entry)
	idx.setHasEmbeddingLocked(newIdx, hasEmb)
	idx.entryLangMask = append(idx.entryLangMask, idx.encodeEntryLangsLocked(newIdx, entry.Spec.Languages))
	if entry.Spec.ID != "" {
		idx.idToIndex[entry.Spec.ID] = newIdx
	}
	for _, term := range entry.LexicalTerms {
		idx.inverted[term] = append(idx.inverted[term], int32(newIdx))
	}

	if idx.EmbedDim > 0 {
		switch fmtNorm {
		case NeedleEmbedFormatF32:
			oldLen := len(idx.flatEmbeddings)
			idx.flatEmbeddings = append(idx.flatEmbeddings, make([]float32, idx.EmbedDim)...)
			if hasEmb {
				dst := idx.flatEmbeddings[oldLen : oldLen+idx.EmbedDim]
				copy(dst, normEmb)
				idx.Entries[newIdx].Embedding = dst
			}
		case NeedleEmbedFormatQ8:
			oldLen := len(idx.flatEmbeddingsQ8)
			idx.flatEmbeddingsQ8 = append(idx.flatEmbeddingsQ8, make([]int8, idx.EmbedDim)...)
			var sc float32
			if hasEmb {
				sc = quantizeRowQ8(idx.flatEmbeddingsQ8[oldLen:oldLen+idx.EmbedDim], normEmb)
			}
			idx.scalesQ8 = append(idx.scalesQ8, sc)
		case NeedleEmbedFormatTQ4, NeedleEmbedFormatTQ3:
			bits := 4
			if fmtNorm == NeedleEmbedFormatTQ3 {
				bits = 3
			}
			if idx.tqQuant == nil {
				idx.tqQuant = turboquant.NewIPSRHTWithSeed(idx.EmbedDim, bits, idx.effectiveSeedLocked())
			}
			if idx.tqCorpus == nil {
				idx.tqCorpus = turboquant.NewFastScanCorpusCap(idx.tqQuant, newIdx+1)
			}
			qx := turboquant.AllocIPQuantized(idx.EmbedDim, bits)
			if hasEmb {
				idx.tqQuant.QuantizeTo(&qx, normEmb)
			} else {
				qx.Norm = 0
				qx.ResNorm = 0
			}
			idx.tqCorpus.Append(qx)
		case NeedleEmbedFormatTQMRL:
			if idx.tqMRLQuant == nil {
				spec, err := defaultMRLSpecForDim(idx.EmbedDim)
				if err == nil {
					seed := idx.effectiveSeedLocked()
					idx.tqMRLQuant = turboquant.NewMatryoshkaIPWithSeed(spec, seed)
					idx.tqMRLBands = make([]*turboquant.FastScanCorpus, len(spec.BandDims))
					for b := range spec.BandDims {
						bq := turboquant.NewIPSRHTWithSeed(spec.BandDims[b], spec.BandBits[b], turboquant.MatryoshkaBandSeed(seed, b))
						idx.tqMRLBands[b] = turboquant.NewFastScanCorpusCap(bq, newIdx+1)
					}
				}
			}
			if idx.tqMRLQuant != nil {
				if hasEmb {
					mqx := idx.tqMRLQuant.Quantize(normEmb)
					for b := range idx.tqMRLBands {
						idx.tqMRLBands[b].Append(mqx.Bands[b])
					}
				} else {
					for b := range idx.tqMRLBands {
						zb := turboquant.AllocIPQuantized(idx.tqMRLBands[b].Dim(), idx.tqMRLBands[b].BitWidth())
						zb.Norm = 0
						zb.ResNorm = 0
						idx.tqMRLBands[b].Append(zb)
					}
				}
			}
		}
	}
}

func removeInvertedTerms(inv map[string][]int32, docIdx int32, oldTerms, newTerms []string) {
	newSet := make(map[string]struct{}, len(newTerms))
	for _, t := range newTerms {
		newSet[t] = struct{}{}
	}
	for _, t := range oldTerms {
		if _, keep := newSet[t]; keep {
			continue
		}
		postings := inv[t]
		for i, id := range postings {
			if id == docIdx {
				postings[i] = postings[len(postings)-1]
				postings = postings[:len(postings)-1]
				break
			}
		}
		if len(postings) == 0 {
			delete(inv, t)
		} else {
			inv[t] = postings
		}
	}
}

func addInvertedTerms(inv map[string][]int32, docIdx int32, oldTerms, newTerms []string) {
	oldSet := make(map[string]struct{}, len(oldTerms))
	for _, t := range oldTerms {
		oldSet[t] = struct{}{}
	}
	for _, t := range newTerms {
		if _, had := oldSet[t]; had {
			continue
		}
		inv[t] = append(inv[t], docIdx)
	}
}

// BuildNeedleIndex walks pathsOrDirs for `.needle` and `.eosn` files, loads each package manifest+spec,
// embeds canonical needle cards in batches of 64 if emb != nil, and returns a searchable NeedleIndex.
func BuildNeedleIndex(ctx context.Context, pathsOrDirs []string, emb Embedder) (*NeedleIndex, error) {
	return BuildNeedleIndexWithFormat(ctx, pathsOrDirs, emb, NeedleEmbedFormatF32)
}

func loadNeedleSpecAndBytes(path string) (NeedleSpec, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return NeedleSpec{}, 0, err
	}
	var hdr [8]byte
	n, readErr := f.Read(hdr[:])
	_ = f.Close()
	if readErr == nil && n == 8 && string(hdr[0:4]) == needleFileMagic && binary.LittleEndian.Uint32(hdr[4:8]) == needleV2FileVersion {
		v2, err := LoadRecurrentMoENeedleV2(path)
		if err != nil {
			return NeedleSpec{}, 0, err
		}
		return v2.Spec.NeedleSpec, v2.FileBytes, nil
	}
	pkg, err := LoadNeedleFile(path)
	if err != nil {
		return NeedleSpec{}, 0, err
	}
	return pkg.Spec, pkg.FileBytes, nil
}

// BuildNeedleIndexWithFormat walks pathsOrDirs for `.needle` files and builds a searchable
// NeedleIndex streaming batches directly into the requested embedding storage format.
func BuildNeedleIndexWithFormat(ctx context.Context, pathsOrDirs []string, emb Embedder, format NeedleEmbedFormat) (*NeedleIndex, error) {
	fmtNorm, err := ParseNeedleEmbedFormat(string(format))
	if err != nil {
		return nil, err
	}

	var needleFiles []string
	seen := make(map[string]struct{})

	for _, root := range pathsOrDirs {
		if strings.TrimSpace(root) == "" {
			continue
		}
		cleanRoot := filepath.Clean(root)
		info, err := os.Stat(cleanRoot)
		if err != nil {
			return nil, fmt.Errorf("stat needle path %q: %w", root, err)
		}
		if !info.IsDir() {
			if _, ok := seen[cleanRoot]; !ok {
				seen[cleanRoot] = struct{}{}
				needleFiles = append(needleFiles, cleanRoot)
			}
			continue
		}
		err = filepath.WalkDir(cleanRoot, func(p string, d os.DirEntry, walkErr error) error {
			if walkErr != nil {
				return walkErr
			}
			if d.IsDir() {
				return nil
			}
			ext := strings.ToLower(filepath.Ext(p))
			if ext == ".needle" || ext == ".eosn" {
				cp := filepath.Clean(p)
				if _, ok := seen[cp]; !ok {
					seen[cp] = struct{}{}
					needleFiles = append(needleFiles, cp)
				}
			}
			return nil
		})
		if err != nil {
			return nil, fmt.Errorf("walk needle dir %q: %w", root, err)
		}
	}

	sort.Strings(needleFiles)

	entries := make([]NeedleIndexEntry, 0, len(needleFiles))
	cards := make([]string, 0, len(needleFiles))
	for _, p := range needleFiles {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		spec, fileBytes, err := loadNeedleSpecAndBytes(p)
		if err != nil {
			return nil, fmt.Errorf("load needle %q: %w", p, err)
		}
		entries = append(entries, NeedleIndexEntry{
			Spec:         spec,
			Path:         p,
			FileBytes:    fileBytes,
			LexicalTerms: extractNeedleLexicalTerms(spec),
		})
		cards = append(cards, formatNeedleCardText(spec))
	}

	idx := &NeedleIndex{
		Version:         int(needleIndexVersion),
		EmbeddingFormat: fmtNorm,
		TQSeed:          defaultNeedleTQSeed,
		Entries:         entries,
	}

	if emb == nil || len(cards) == 0 {
		idx.RebuildLookup()
		return idx, nil
	}

	id := emb.Identity()
	idx.EmbedderSpaceID = id.EmbeddingSpaceID
	idx.EmbedDim = emb.Dim()
	n := len(entries)
	idx.rebuildMetadataLocked()
	idx.hasEmbeddingBits = make([]uint64, (n+63)>>6)

	var tqBits int
	var qx turboquant.IPQuantized
	var mqx turboquant.MatryoshkaIPQuantized

	initStore := func(dim int) error {
		idx.EmbedDim = dim
		switch fmtNorm {
		case NeedleEmbedFormatF32:
			idx.flatEmbeddings = make([]float32, n*dim)
		case NeedleEmbedFormatQ8:
			idx.flatEmbeddingsQ8 = make([]int8, n*dim)
			idx.scalesQ8 = make([]float32, n)
		case NeedleEmbedFormatTQ4, NeedleEmbedFormatTQ3:
			tqBits = 4
			if fmtNorm == NeedleEmbedFormatTQ3 {
				tqBits = 3
			}
			idx.tqQuant = turboquant.NewIPSRHTWithSeed(dim, tqBits, idx.TQSeed)
			idx.tqCorpus = turboquant.NewFastScanCorpusCap(idx.tqQuant, n)
			qx = turboquant.AllocIPQuantized(dim, tqBits)
		case NeedleEmbedFormatTQMRL:
			spec, err := defaultMRLSpecForDim(dim)
			if err != nil {
				return err
			}
			idx.tqMRLQuant = turboquant.NewMatryoshkaIPWithSeed(spec, idx.TQSeed)
			mqx = idx.tqMRLQuant.AllocQuantized()
			idx.tqMRLBands = make([]*turboquant.FastScanCorpus, len(spec.BandDims))
			for b := range spec.BandDims {
				bq := turboquant.NewIPSRHTWithSeed(spec.BandDims[b], spec.BandBits[b], turboquant.MatryoshkaBandSeed(idx.TQSeed, b))
				idx.tqMRLBands[b] = turboquant.NewFastScanCorpusCap(bq, n)
			}
		}
		return nil
	}
	if idx.EmbedDim > 0 {
		if err := initStore(idx.EmbedDim); err != nil {
			return nil, err
		}
	}

	normBuf := make([]float32, max(1, idx.EmbedDim))
	for start := 0; start < len(cards); start += needleEmbedBatchSize {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		end := min(start+needleEmbedBatchSize, len(cards))
		vecs, err := emb.EmbedBatch(ctx, "document", cards[start:end])
		if err != nil {
			return nil, fmt.Errorf("embed needle batch [%d:%d]: %w", start, end, err)
		}
		if len(vecs) != end-start {
			return nil, fmt.Errorf("embedder returned %d vectors for batch of %d", len(vecs), end-start)
		}
		for j, v := range vecs {
			if idx.EmbedDim == 0 && len(v) > 0 {
				if err := initStore(len(v)); err != nil {
					return nil, err
				}
				normBuf = make([]float32, idx.EmbedDim)
			}
			if idx.EmbedDim > 0 && len(v) != idx.EmbedDim {
				return nil, fmt.Errorf("embedding dim mismatch at entry %d: got %d, want %d", start+j, len(v), idx.EmbedDim)
			}
			rowIdx := start + j
			copy(normBuf, v)
			l2NormalizeInPlace(normBuf)
			idx.hasEmbeddingBits[rowIdx>>6] |= uint64(1) << uint(rowIdx&63)

			switch fmtNorm {
			case NeedleEmbedFormatF32:
				dst := idx.flatEmbeddings[rowIdx*idx.EmbedDim : (rowIdx+1)*idx.EmbedDim]
				copy(dst, normBuf)
				idx.Entries[rowIdx].Embedding = dst
			case NeedleEmbedFormatQ8:
				idx.scalesQ8[rowIdx] = quantizeRowQ8(idx.flatEmbeddingsQ8[rowIdx*idx.EmbedDim:(rowIdx+1)*idx.EmbedDim], normBuf)
			case NeedleEmbedFormatTQ4, NeedleEmbedFormatTQ3:
				idx.tqQuant.QuantizeTo(&qx, normBuf)
				idx.tqCorpus.Append(qx)
			case NeedleEmbedFormatTQMRL:
				idx.tqMRLQuant.QuantizeTo(&mqx, normBuf)
				for b := range idx.tqMRLBands {
					idx.tqMRLBands[b].Append(mqx.Bands[b])
				}
			}
		}
	}

	return idx, nil
}

type needleIndexFileEntryMeta struct {
	Spec         NeedleSpec `json:"spec"`
	Path         string     `json:"path,omitempty"`
	FileBytes    int64      `json:"file_bytes,omitempty"`
	LexicalTerms []string   `json:"lexical_terms,omitempty"`
	HasEmbedding bool       `json:"has_embedding,omitempty"`
}

type needleIndexFileMeta struct {
	Version         int                        `json:"version"`
	EmbedderSpaceID string                     `json:"embedder_space_id,omitempty"`
	EmbedDim        int                        `json:"embed_dim"`
	EmbeddingFormat string                     `json:"embedding_format,omitempty"`
	TQSeed          int64                      `json:"tq_seed,omitempty"`
	Entries         []needleIndexFileEntryMeta `json:"entries"`
}

// SaveNeedleIndex serializes idx to a compact binary EOSI index file using idx.EmbeddingFormat
// (defaulting to "f32" for byte-compatibility with EOSI v1).
func SaveNeedleIndex(path string, idx *NeedleIndex) error {
	if idx == nil {
		return fmt.Errorf("nil needle index")
	}
	idx.mu.RLock()
	fmtNorm := idx.effectiveFormatLocked()
	idx.mu.RUnlock()
	return SaveNeedleIndexWithFormat(path, idx, fmtNorm)
}

// SaveNeedleIndexWithFormat serializes idx to a compact binary EOSI index file in the requested format.
func SaveNeedleIndexWithFormat(path string, idx *NeedleIndex, format NeedleEmbedFormat) error {
	if strings.TrimSpace(path) == "" {
		return fmt.Errorf("needle index path is required")
	}
	if idx == nil {
		return fmt.Errorf("nil needle index")
	}
	targetFmt, err := ParseNeedleEmbedFormat(string(format))
	if err != nil {
		return err
	}

	idx.mu.RLock()
	version := idx.Version
	if version <= 0 {
		version = int(needleIndexVersion)
	}
	embedDim := idx.EmbedDim
	spaceID := idx.EmbedderSpaceID
	curFmt := idx.effectiveFormatLocked()
	seed := idx.effectiveSeedLocked()
	n := len(idx.Entries)

	var reconCols [][]float32
	if (curFmt == NeedleEmbedFormatTQ4 || curFmt == NeedleEmbedFormatTQ3 || curFmt == NeedleEmbedFormatTQMRL) &&
		len(idx.flatEmbeddings) == 0 && len(idx.flatEmbeddingsQ8) == 0 {
		reconCols = idx.reconstructTQColumnsLocked()
	}

	vecBuf := make([]float32, max(1, embedDim))
	getEntryVec := func(i int) ([]float32, bool) {
		if embedDim <= 0 {
			return nil, false
		}
		if len(idx.Entries[i].Embedding) == embedDim {
			copy(vecBuf, idx.Entries[i].Embedding)
			l2NormalizeInPlace(vecBuf)
			return vecBuf, true
		}
		if !idx.hasEmbeddingAtLocked(i) {
			return nil, false
		}
		if ov, ok := idx.tqOverrides[i]; ok && len(ov) == embedDim {
			copy(vecBuf, ov)
			return vecBuf, true
		}
		switch curFmt {
		case NeedleEmbedFormatF32:
			if len(idx.flatEmbeddings) >= (i+1)*embedDim {
				return idx.flatEmbeddings[i*embedDim : (i+1)*embedDim], true
			}
		case NeedleEmbedFormatQ8:
			if len(idx.flatEmbeddingsQ8) >= (i+1)*embedDim && len(idx.scalesQ8) > i {
				dequantizeRowQ8(vecBuf, idx.flatEmbeddingsQ8[i*embedDim:(i+1)*embedDim], idx.scalesQ8[i])
				l2NormalizeInPlace(vecBuf)
				return vecBuf, true
			}
		case NeedleEmbedFormatTQ4, NeedleEmbedFormatTQ3, NeedleEmbedFormatTQMRL:
			if len(reconCols) == embedDim {
				for d := 0; d < embedDim; d++ {
					vecBuf[d] = reconCols[d][i]
				}
				l2NormalizeInPlace(vecBuf)
				return vecBuf, true
			}
		}
		return nil, false
	}

	metaEntries := make([]needleIndexFileEntryMeta, n)
	embCount := 0
	for i := 0; i < n; i++ {
		e := &idx.Entries[i]
		hasEmb := embedDim > 0 && (len(e.Embedding) == embedDim || idx.hasEmbeddingAtLocked(i))
		if hasEmb {
			embCount++
		}
		metaEntries[i] = needleIndexFileEntryMeta{
			Spec:         e.Spec,
			Path:         e.Path,
			FileBytes:    e.FileBytes,
			LexicalTerms: e.LexicalTerms,
			HasEmbedding: hasEmb,
		}
	}

	meta := needleIndexFileMeta{
		Version:         version,
		EmbedderSpaceID: spaceID,
		EmbedDim:        embedDim,
		Entries:         metaEntries,
	}
	if targetFmt != NeedleEmbedFormatF32 {
		meta.EmbeddingFormat = string(targetFmt)
		if targetFmt == NeedleEmbedFormatTQ4 || targetFmt == NeedleEmbedFormatTQ3 || targetFmt == NeedleEmbedFormatTQMRL {
			meta.TQSeed = seed
		}
	}

	var perEmbBytes int
	var tqSaveQ *turboquant.IPQuantizer
	var tqMSEBytes, tqSignBytes int
	var mrlSaveQ *turboquant.MatryoshkaIPQuantizer
	switch targetFmt {
	case NeedleEmbedFormatF32:
		perEmbBytes = embedDim * 4
	case NeedleEmbedFormatQ8:
		perEmbBytes = 2 + embedDim
	case NeedleEmbedFormatTQ4, NeedleEmbedFormatTQ3:
		if embedDim > 0 {
			bits := 4
			if targetFmt == NeedleEmbedFormatTQ3 {
				bits = 3
			}
			tqSaveQ = turboquant.NewIPSRHTWithSeed(embedDim, bits, seed)
			tqMSEBytes, tqSignBytes = turboquant.IPQuantizedSizes(embedDim, bits)
			perEmbBytes = tqMSEBytes + tqSignBytes + 8
		}
	case NeedleEmbedFormatTQMRL:
		if embedDim > 0 {
			spec, specErr := defaultMRLSpecForDim(embedDim)
			if specErr != nil {
				idx.mu.RUnlock()
				return specErr
			}
			mrlSaveQ = turboquant.NewMatryoshkaIPWithSeed(spec, seed)
			sample := mrlSaveQ.Encode(mrlSaveQ.Quantize(make([]float32, embedDim)))
			perEmbBytes = len(sample)
		}
	}

	metaBytes, err := json.Marshal(meta)
	if err != nil {
		idx.mu.RUnlock()
		return fmt.Errorf("marshal needle index metadata: %w", err)
	}

	embBytes := embCount * perEmbBytes
	totalLen := needleIndexHeaderLen + len(metaBytes) + embBytes
	out := make([]byte, totalLen)
	copy(out[0:4], needleIndexMagic)
	binary.LittleEndian.PutUint32(out[4:8], needleIndexVersion)
	binary.LittleEndian.PutUint32(out[8:12], uint32(len(metaBytes)))
	copy(out[12:12+len(metaBytes)], metaBytes)

	if embBytes > 0 {
		dst := out[12+len(metaBytes):]
		off := 0
		var qx turboquant.IPQuantized
		if tqSaveQ != nil {
			qx = turboquant.AllocIPQuantized(embedDim, tqSaveQ.BitWidth())
		}
		var mqx turboquant.MatryoshkaIPQuantized
		if mrlSaveQ != nil {
			mqx = mrlSaveQ.AllocQuantized()
		}
		q8Tmp := make([]int8, embedDim)

		for i := 0; i < n; i++ {
			if !metaEntries[i].HasEmbedding {
				continue
			}
			switch targetFmt {
			case NeedleEmbedFormatF32:
				vec, _ := getEntryVec(i)
				for _, v := range vec {
					binary.LittleEndian.PutUint32(dst[off:], math.Float32bits(v))
					off += 4
				}
			case NeedleEmbedFormatQ8:
				if curFmt == NeedleEmbedFormatQ8 && len(idx.flatEmbeddingsQ8) >= (i+1)*embedDim && len(idx.scalesQ8) > i {
					binary.LittleEndian.PutUint16(dst[off:], float32ToFP16(idx.scalesQ8[i]))
					off += 2
					row := idx.flatEmbeddingsQ8[i*embedDim : (i+1)*embedDim]
					for d := 0; d < embedDim; d++ {
						dst[off+d] = byte(row[d])
					}
					off += embedDim
				} else {
					vec, _ := getEntryVec(i)
					sc := quantizeRowQ8(q8Tmp, vec)
					binary.LittleEndian.PutUint16(dst[off:], float32ToFP16(sc))
					off += 2
					for d := 0; d < embedDim; d++ {
						dst[off+d] = byte(q8Tmp[d])
					}
					off += embedDim
				}
			case NeedleEmbedFormatTQ4, NeedleEmbedFormatTQ3:
				vec, _ := getEntryVec(i)
				tqSaveQ.QuantizeTo(&qx, vec)
				copy(dst[off:off+tqMSEBytes], qx.MSE)
				off += tqMSEBytes
				copy(dst[off:off+tqSignBytes], qx.Signs)
				off += tqSignBytes
				binary.LittleEndian.PutUint32(dst[off:], math.Float32bits(qx.ResNorm))
				off += 4
				binary.LittleEndian.PutUint32(dst[off:], math.Float32bits(qx.Norm))
				off += 4
			case NeedleEmbedFormatTQMRL:
				vec, _ := getEntryVec(i)
				mrlSaveQ.QuantizeTo(&mqx, vec)
				mrlSaveQ.EncodeTo(dst[off:off+perEmbBytes], mqx)
				off += perEmbBytes
			}
		}
	}
	idx.mu.RUnlock()

	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("create needle index dir: %w", err)
	}
	tmpFile, err := os.CreateTemp(dir, ".needle-index-*.tmp")
	if err != nil {
		return fmt.Errorf("create temp needle index: %w", err)
	}
	tmpName := tmpFile.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpName)
		}
	}()
	if _, err := tmpFile.Write(out); err != nil {
		_ = tmpFile.Close()
		return fmt.Errorf("write needle index: %w", err)
	}
	if err := tmpFile.Close(); err != nil {
		return fmt.Errorf("close needle index: %w", err)
	}
	if err := os.Rename(tmpName, path); err != nil {
		return fmt.Errorf("rename needle index: %w", err)
	}
	cleanup = false
	return nil
}

// LoadNeedleIndex loads a compact binary EOSI needle index from path and builds fast lookup tables.
func LoadNeedleIndex(path string) (*NeedleIndex, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read needle index: %w", err)
	}
	if len(raw) < needleIndexHeaderLen {
		return nil, fmt.Errorf("needle index %q truncated (%d bytes)", path, len(raw))
	}
	if string(raw[0:4]) != needleIndexMagic {
		return nil, fmt.Errorf("needle index %q bad magic %q (want %q)", path, string(raw[0:4]), needleIndexMagic)
	}
	version := binary.LittleEndian.Uint32(raw[4:8])
	if version != needleIndexVersion {
		return nil, fmt.Errorf("needle index %q unsupported version %d (want %d)", path, version, needleIndexVersion)
	}
	metaLen := binary.LittleEndian.Uint32(raw[8:12])
	if metaLen == 0 || uint64(needleIndexHeaderLen)+uint64(metaLen) > uint64(len(raw)) {
		return nil, fmt.Errorf("needle index %q invalid metadata length %d", path, metaLen)
	}

	metaEnd := needleIndexHeaderLen + int(metaLen)
	var meta needleIndexFileMeta
	if err := json.Unmarshal(raw[needleIndexHeaderLen:metaEnd], &meta); err != nil {
		return nil, fmt.Errorf("parse needle index metadata %q: %w", path, err)
	}
	if meta.EmbedDim < 0 {
		return nil, fmt.Errorf("needle index %q negative embed_dim %d", path, meta.EmbedDim)
	}
	fmtNorm, err := ParseNeedleEmbedFormat(meta.EmbeddingFormat)
	if err != nil {
		return nil, fmt.Errorf("needle index %q: %w", path, err)
	}
	seed := meta.TQSeed
	if seed == 0 {
		seed = defaultNeedleTQSeed
	}

	embPayload := raw[metaEnd:]
	embCount := 0
	for i := range meta.Entries {
		if meta.Entries[i].HasEmbedding {
			embCount++
		}
	}

	n := len(meta.Entries)
	entries := make([]NeedleIndexEntry, n)
	hasBits := make([]uint64, (n+63)>>6)
	for i := range meta.Entries {
		me := &meta.Entries[i]
		entries[i] = NeedleIndexEntry{
			Spec:         me.Spec,
			Path:         me.Path,
			FileBytes:    me.FileBytes,
			LexicalTerms: me.LexicalTerms,
		}
		if me.HasEmbedding && meta.EmbedDim > 0 {
			hasBits[i>>6] |= uint64(1) << uint(i&63)
		}
	}

	idx := &NeedleIndex{
		Version:          meta.Version,
		EmbedderSpaceID:  meta.EmbedderSpaceID,
		EmbedDim:         meta.EmbedDim,
		EmbeddingFormat:  fmtNorm,
		TQSeed:           seed,
		Entries:          entries,
		hasEmbeddingBits: hasBits,
	}

	dim := meta.EmbedDim
	srcOff := 0
	switch fmtNorm {
	case NeedleEmbedFormatF32:
		expected := embCount * dim * 4
		if len(embPayload) != expected {
			return nil, fmt.Errorf("needle index %q f32 payload len=%d, want %d", path, len(embPayload), expected)
		}
		if dim > 0 && n > 0 {
			flat := make([]float32, n*dim)
			for i := range meta.Entries {
				if !meta.Entries[i].HasEmbedding {
					continue
				}
				dst := flat[i*dim : (i+1)*dim]
				for d := 0; d < dim; d++ {
					dst[d] = math.Float32frombits(binary.LittleEndian.Uint32(embPayload[srcOff:]))
					srcOff += 4
				}
				l2NormalizeInPlace(dst)
				idx.Entries[i].Embedding = dst
			}
			idx.flatEmbeddings = flat
		}

	case NeedleEmbedFormatQ8:
		perVec := 0
		if dim > 0 {
			perVec = 2 + dim
		}
		expected := embCount * perVec
		if len(embPayload) != expected {
			return nil, fmt.Errorf("needle index %q q8 payload len=%d, want %d", path, len(embPayload), expected)
		}
		if dim > 0 && n > 0 {
			flatQ8 := make([]int8, n*dim)
			scales := make([]float32, n)
			for i := range meta.Entries {
				if !meta.Entries[i].HasEmbedding {
					continue
				}
				scales[i] = fp16ToFloat32(binary.LittleEndian.Uint16(embPayload[srcOff:]))
				srcOff += 2
				row := flatQ8[i*dim : (i+1)*dim]
				for d := 0; d < dim; d++ {
					row[d] = int8(embPayload[srcOff+d])
				}
				srcOff += dim
			}
			idx.flatEmbeddingsQ8 = flatQ8
			idx.scalesQ8 = scales
		}

	case NeedleEmbedFormatTQ4, NeedleEmbedFormatTQ3:
		bits := 4
		if fmtNorm == NeedleEmbedFormatTQ3 {
			bits = 3
		}
		var mseBytes, signBytes, perVec int
		if dim > 0 {
			mseBytes, signBytes = turboquant.IPQuantizedSizes(dim, bits)
			perVec = mseBytes + signBytes + 8
		}
		expected := embCount * perVec
		if len(embPayload) != expected {
			return nil, fmt.Errorf("needle index %q %s payload len=%d, want %d", path, fmtNorm, len(embPayload), expected)
		}
		if dim > 0 && n > 0 {
			q := turboquant.NewIPSRHTWithSeed(dim, bits, seed)
			corpus := turboquant.NewFastScanCorpusCap(q, n)
			zeroQX := turboquant.AllocIPQuantized(dim, bits)
			zeroQX.Norm = 0
			zeroQX.ResNorm = 0
			for i := range meta.Entries {
				if !meta.Entries[i].HasEmbedding {
					corpus.Append(zeroQX)
					continue
				}
				qx := turboquant.IPQuantized{
					MSE:     embPayload[srcOff : srcOff+mseBytes],
					Signs:   embPayload[srcOff+mseBytes : srcOff+mseBytes+signBytes],
					ResNorm: math.Float32frombits(binary.LittleEndian.Uint32(embPayload[srcOff+mseBytes+signBytes:])),
					Norm:    math.Float32frombits(binary.LittleEndian.Uint32(embPayload[srcOff+mseBytes+signBytes+4:])),
				}
				srcOff += perVec
				corpus.Append(qx)
			}
			idx.tqQuant = q
			idx.tqCorpus = corpus
		}

	case NeedleEmbedFormatTQMRL:
		if dim > 0 && n > 0 {
			spec, specErr := defaultMRLSpecForDim(dim)
			if specErr != nil {
				return nil, fmt.Errorf("needle index %q: %w", path, specErr)
			}
			mq := turboquant.NewMatryoshkaIPWithSeed(spec, seed)
			perVec := len(mq.Encode(mq.Quantize(make([]float32, dim))))
			expected := embCount * perVec
			if len(embPayload) != expected {
				return nil, fmt.Errorf("needle index %q tq_mrl payload len=%d, want %d", path, len(embPayload), expected)
			}
			bands := make([]*turboquant.FastScanCorpus, len(spec.BandDims))
			zeroBands := make([]turboquant.IPQuantized, len(spec.BandDims))
			for b := range spec.BandDims {
				bq := turboquant.NewIPSRHTWithSeed(spec.BandDims[b], spec.BandBits[b], turboquant.MatryoshkaBandSeed(seed, b))
				bands[b] = turboquant.NewFastScanCorpusCap(bq, n)
				zb := turboquant.AllocIPQuantized(spec.BandDims[b], spec.BandBits[b])
				zb.Norm = 0
				zb.ResNorm = 0
				zeroBands[b] = zb
			}
			mqx := mq.AllocQuantized()
			for i := range meta.Entries {
				if !meta.Entries[i].HasEmbedding {
					for b := range bands {
						bands[b].Append(zeroBands[b])
					}
					continue
				}
				if err := mq.DecodeTo(&mqx, embPayload[srcOff:srcOff+perVec]); err != nil {
					return nil, fmt.Errorf("needle index %q decode entry %d: %w", path, i, err)
				}
				srcOff += perVec
				for b := range bands {
					bands[b].Append(mqx.Bands[b])
				}
			}
			idx.tqMRLQuant = mq
			idx.tqMRLBands = bands
		} else if len(embPayload) != 0 {
			return nil, fmt.Errorf("needle index %q unexpected tq_mrl payload len=%d", path, len(embPayload))
		}
	}

	idx.rebuildMetadataLocked()
	return idx, nil
}

// NeedleRouteQuery specifies routing context and scoring parameters for NeedleIndex.Route.
type NeedleRouteQuery struct {
	Task           string    `json:"task,omitempty"`
	Language       string    `json:"language,omitempty"`
	ASTKinds       []string  `json:"ast_kinds,omitempty"`
	RepoCtx        string    `json:"repo_ctx,omitempty"`
	QueryEmbedding []float32 `json:"query_embedding,omitempty"`
	TopK           int       `json:"top_k,omitempty"`
	MinScore       float64   `json:"min_score,omitempty"`
	Temperature    float64   `json:"temperature,omitempty"`
}

// RoutedNeedle represents a scored and softmax-weighted needle match returned by Route.
type RoutedNeedle struct {
	Entry        NeedleIndexEntry `json:"entry"`
	Score        float64          `json:"score"`
	Weight       float32          `json:"weight"`
	DenseScore   float64          `json:"dense_score"`
	LexicalScore float64          `json:"lexical_score"`
	LangBoost    float64          `json:"lang_boost"`
}

type routeCandidate struct {
	index        int
	score        float64
	denseScore   float64
	lexicalScore float64
	langBoost    float64
}

func insertRouteCandidate(top []routeCandidate, topK int, cand routeCandidate, entries []NeedleIndexEntry) ([]routeCandidate, float64) {
	pos := len(top)
	for pos > 0 {
		prev := top[pos-1]
		if cand.score < prev.score || (cand.score == prev.score && entries[cand.index].Spec.ID >= entries[prev.index].Spec.ID) {
			break
		}
		pos--
	}
	if len(top) < topK {
		top = append(top, cand)
	}
	if pos < len(top) {
		copy(top[pos+1:], top[pos:])
		top[pos] = cand
	}
	minTop := math.Inf(-1)
	if len(top) == topK {
		minTop = top[topK-1].score
	}
	return top, minTop
}

// Route performs hybrid dense/quantized-cosine + inverted-lexical + language routing across all
// indexed needles and returns the top-K matches with softmax composition weights summing to 1.0.
func (idx *NeedleIndex) Route(ctx context.Context, emb Embedder, q NeedleRouteQuery) ([]RoutedNeedle, error) {
	if idx == nil {
		return nil, fmt.Errorf("nil needle index")
	}

	idx.mu.RLock()
	defer idx.mu.RUnlock()

	n := len(idx.Entries)
	if n == 0 {
		return nil, nil
	}
	if idx.idToIndex == nil || idx.inverted == nil {
		idx.mu.RUnlock()
		idx.RebuildLookup()
		idx.mu.RLock()
		n = len(idx.Entries)
	}

	topK := q.TopK
	if topK <= 0 {
		topK = defaultRouteTopK
	}
	if topK > n {
		topK = n
	}
	temp := q.Temperature
	if temp <= 0 {
		temp = defaultRouteTemp
	}

	var queryVec []float32
	if len(q.QueryEmbedding) > 0 {
		if idx.EmbedDim > 0 && len(q.QueryEmbedding) != idx.EmbedDim {
			return nil, fmt.Errorf("query embedding dim=%d, want %d", len(q.QueryEmbedding), idx.EmbedDim)
		}
		queryVec = make([]float32, len(q.QueryEmbedding))
		copy(queryVec, q.QueryEmbedding)
		l2NormalizeInPlace(queryVec)
	} else if emb != nil && idx.EmbedDim > 0 {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		rawVec, err := emb.Embed(ctx, "query", formatNeedleQueryText(q))
		if err != nil {
			return nil, fmt.Errorf("embed needle route query: %w", err)
		}
		if len(rawVec) != idx.EmbedDim {
			return nil, fmt.Errorf("embedder query dim=%d, want %d", len(rawVec), idx.EmbedDim)
		}
		queryVec = make([]float32, len(rawVec))
		copy(queryVec, rawVec)
		l2NormalizeInPlace(queryVec)
	}

	scratch := routeScratchPool.Get().(*routeScratch)
	defer routeScratchPool.Put(scratch)

	queryTokens := extractQueryTokens(q)
	var lexHits []uint16
	if len(queryTokens) > 0 {
		if cap(scratch.lexHits) < n {
			scratch.lexHits = make([]uint16, n)
		} else {
			scratch.lexHits = scratch.lexHits[:n]
			clear(scratch.lexHits)
		}
		lexHits = scratch.lexHits
		for _, tok := range queryTokens {
			for _, docIdx := range idx.inverted[tok] {
				lexHits[docIdx]++
			}
		}
	}

	langBit, checkOverflowLang, normLang := idx.lookupLangFilterLocked(q.Language)
	hasQueryLang := normLang != ""

	fmtNorm := idx.effectiveFormatLocked()
	dim := idx.EmbedDim
	useDense := len(queryVec) > 0 && len(queryVec) == dim && idx.hasPopulatedStoreForFormatLocked(fmtNorm)

	var qInt8 []int8
	var qScale float64
	var fq turboquant.FastScanQuery
	var mpq turboquant.MatryoshkaPreparedQuery
	if useDense {
		switch fmtNorm {
		case NeedleEmbedFormatQ8:
			if cap(scratch.qInt8) < dim {
				scratch.qInt8 = make([]int8, dim)
			} else {
				scratch.qInt8 = scratch.qInt8[:dim]
			}
			qInt8 = scratch.qInt8
			qScale = float64(quantizeRowQ8(qInt8, queryVec))
		case NeedleEmbedFormatTQ4, NeedleEmbedFormatTQ3:
			fq = idx.tqQuant.PrepareFastScanQuery(queryVec)
		case NeedleEmbedFormatTQMRL:
			mpq = idx.tqMRLQuant.PrepareQuery(queryVec)
		}
	}

	invQueryTokLen := 0.0
	if len(queryTokens) > 0 {
		invQueryTokLen = 1.0 / float64(len(queryTokens))
	}
	hasMinScore := q.MinScore != 0
	minScore := q.MinScore
	hasOverrides := len(idx.tqOverrides) > 0

	scoreRange := func(startIdx, endIdx int) []routeCandidate {
		localTop := make([]routeCandidate, 0, topK+1)
		localMin := math.Inf(-1)

		evalCandidate := func(i int, dense float64) {
			var lex float64
			if len(lexHits) > 0 {
				if h := lexHits[i]; h > 0 {
					lex = float64(h) * invQueryTokLen
					if lex > 1.0 {
						lex = 1.0
					}
				}
			}
			var langBoost float64
			if hasQueryLang {
				if langBit != 0 && (idx.entryLangMask[i]&langBit) != 0 {
					langBoost = 1.0
				} else if checkOverflowLang {
					if set := idx.overflowLangs[i]; set != nil {
						if _, ok := set[normLang]; ok {
							langBoost = 1.0
						}
					}
				}
			}
			var score float64
			if useDense {
				score = 0.65*dense + 0.25*lex + 0.10*langBoost
			} else {
				score = 0.75*lex + 0.25*langBoost
			}
			if hasMinScore && score < minScore {
				return
			}
			if len(localTop) < topK || score > localMin ||
				(score == localMin && idx.Entries[i].Spec.ID < idx.Entries[localTop[len(localTop)-1].index].Spec.ID) {
				localTop, localMin = insertRouteCandidate(localTop, topK, routeCandidate{
					index:        i,
					score:        score,
					denseScore:   dense,
					lexicalScore: lex,
					langBoost:    langBoost,
				}, idx.Entries)
			}
		}

		if useDense && (fmtNorm == NeedleEmbedFormatTQ4 || fmtNorm == NeedleEmbedFormatTQ3) {
			var tileScores [fastScanTileBlocks * turboquant.FastScanBlockSize]float32
			startBlock := startIdx / turboquant.FastScanBlockSize
			endBlock := (endIdx + turboquant.FastScanBlockSize - 1) / turboquant.FastScanBlockSize
			for sb := startBlock; sb < endBlock; sb += fastScanTileBlocks {
				eb := min(sb+fastScanTileBlocks, endBlock)
				tStart := sb * turboquant.FastScanBlockSize
				tEnd := min(eb*turboquant.FastScanBlockSize, endIdx)
				tLen := tEnd - tStart
				idx.tqCorpus.ScoreRangeTo(tileScores[:tLen], fq, sb, eb)
				for off := 0; off < tLen; off++ {
					i := tStart + off
					var dense float64
					if idx.hasEmbeddingAtLocked(i) {
						if hasOverrides {
							if ov, ok := idx.tqOverrides[i]; ok {
								dense = dotProductF32(queryVec, ov)
							} else {
								dense = float64(tileScores[off])
							}
						} else {
							dense = float64(tileScores[off])
						}
					}
					evalCandidate(i, dense)
				}
			}
			return localTop
		}

		if useDense && fmtNorm == NeedleEmbedFormatTQMRL {
			var tileScores [fastScanTileBlocks * turboquant.FastScanBlockSize]float32
			shortlistK := max(topK*8, 64)
			shortlist := make([]routeCandidate, 0, shortlistK+1)
			shortMin := math.Inf(-1)

			startBlock := startIdx / turboquant.FastScanBlockSize
			endBlock := (endIdx + turboquant.FastScanBlockSize - 1) / turboquant.FastScanBlockSize
			// Stage 1: scan only B0 (64d prefix) + lexical + language across the shard.
			for sb := startBlock; sb < endBlock; sb += fastScanTileBlocks {
				eb := min(sb+fastScanTileBlocks, endBlock)
				tStart := sb * turboquant.FastScanBlockSize
				tEnd := min(eb*turboquant.FastScanBlockSize, endIdx)
				tLen := tEnd - tStart
				idx.tqMRLBands[0].ScoreRangeTo(tileScores[:tLen], mpq.BandFast[0], sb, eb)
				for off := 0; off < tLen; off++ {
					i := tStart + off
					var b0 float64
					if idx.hasEmbeddingAtLocked(i) {
						if hasOverrides {
							if ov, ok := idx.tqOverrides[i]; ok {
								b0 = dotProductF32(queryVec, ov)
							} else {
								b0 = float64(tileScores[off])
							}
						} else {
							b0 = float64(tileScores[off])
						}
					}
					var lex float64
					if len(lexHits) > 0 {
						if h := lexHits[i]; h > 0 {
							lex = float64(h) * invQueryTokLen
							if lex > 1.0 {
								lex = 1.0
							}
						}
					}
					var langBoost float64
					if hasQueryLang {
						if langBit != 0 && (idx.entryLangMask[i]&langBit) != 0 {
							langBoost = 1.0
						} else if checkOverflowLang {
							if set := idx.overflowLangs[i]; set != nil {
								if _, ok := set[normLang]; ok {
									langBoost = 1.0
								}
							}
						}
					}
					preScore := 0.65*b0 + 0.25*lex + 0.10*langBoost
					if len(shortlist) < shortlistK || preScore > shortMin {
						shortlist, shortMin = insertRouteCandidate(shortlist, shortlistK, routeCandidate{
							index:      i,
							score:      preScore,
							denseScore: b0,
						}, idx.Entries)
					}
				}
			}

			// Stage 2: expand only shortlisted candidates across remaining bands B1..Bm.
			var blockBuf [turboquant.FastScanBlockSize]float32
			for _, sc := range shortlist {
				i := sc.index
				dense := sc.denseScore
				if idx.hasEmbeddingAtLocked(i) {
					isOv := false
					if hasOverrides {
						_, isOv = idx.tqOverrides[i]
					}
					if !isOv {
						blk := i / turboquant.FastScanBlockSize
						lane := i % turboquant.FastScanBlockSize
						bLen := min((blk+1)*turboquant.FastScanBlockSize, n) - blk*turboquant.FastScanBlockSize
						for b := 1; b < len(idx.tqMRLBands); b++ {
							idx.tqMRLBands[b].ScoreRangeTo(blockBuf[:bLen], mpq.BandFast[b], blk, blk+1)
							dense += float64(blockBuf[lane])
						}
					}
				}
				evalCandidate(i, dense)
			}
			return localTop
		}

		for i := startIdx; i < endIdx; i++ {
			var dense float64
			if useDense && idx.hasEmbeddingAtLocked(i) {
				base := i * dim
				switch fmtNorm {
				case NeedleEmbedFormatQ8:
					dense = float64(dotProductInt8(qInt8, idx.flatEmbeddingsQ8[base:base+dim])) * qScale * float64(idx.scalesQ8[i])
				default:
					dense = dotProductF32(queryVec, idx.flatEmbeddings[base:base+dim])
				}
			}
			evalCandidate(i, dense)
		}
		return localTop
	}

	var top []routeCandidate
	workers := min(runtime.GOMAXPROCS(0), 16)
	totalBlocks := (n + turboquant.FastScanBlockSize - 1) / turboquant.FastScanBlockSize
	if n < parallelRouteThreshold || workers <= 1 || totalBlocks <= 1 {
		top = scoreRange(0, n)
	} else {
		if workers > totalBlocks {
			workers = totalBlocks
		}
		blocksPerWorker := (totalBlocks + workers - 1) / workers
		shardTops := make([][]routeCandidate, workers)
		var wg sync.WaitGroup
		for w := 0; w < workers; w++ {
			bStart := w * blocksPerWorker
			if bStart >= totalBlocks {
				break
			}
			bEnd := min(bStart+blocksPerWorker, totalBlocks)
			sIdx := bStart * turboquant.FastScanBlockSize
			eIdx := min(bEnd*turboquant.FastScanBlockSize, n)
			wg.Add(1)
			go func(slot, s, e int) {
				defer wg.Done()
				shardTops[slot] = scoreRange(s, e)
			}(w, sIdx, eIdx)
		}
		wg.Wait()
		top = make([]routeCandidate, 0, topK+1)
		minTop := math.Inf(-1)
		for _, shard := range shardTops {
			for _, c := range shard {
				if len(top) < topK || c.score > minTop ||
					(c.score == minTop && idx.Entries[c.index].Spec.ID < idx.Entries[top[len(top)-1].index].Spec.ID) {
					top, minTop = insertRouteCandidate(top, topK, c, idx.Entries)
				}
			}
		}
	}

	if len(top) == 0 {
		return nil, nil
	}

	maxScore := top[0].score
	expScores := make([]float64, len(top))
	var sumExp float64
	for i, c := range top {
		e := math.Exp((c.score - maxScore) / temp)
		expScores[i] = e
		sumExp += e
	}

	results := make([]RoutedNeedle, len(top))
	for i, c := range top {
		w := float32(expScores[i] / sumExp)
		results[i] = RoutedNeedle{
			Entry:        idx.Entries[c.index],
			Score:        c.score,
			Weight:       w,
			DenseScore:   c.denseScore,
			LexicalScore: c.lexicalScore,
			LangBoost:    c.langBoost,
		}
	}
	return results, nil
}

func quantizeRowQ8(dst []int8, src []float32) float32 {
	var maxAbs float32
	for _, v := range src {
		av := v
		if av < 0 {
			av = -av
		}
		if av > maxAbs {
			maxAbs = av
		}
	}
	if maxAbs <= 0 {
		clear(dst)
		return 0
	}
	scale := maxAbs / 127.0
	hScale := float32ToFP16(scale)
	actualScale := fp16ToFloat32(hScale)
	if actualScale <= 0 {
		clear(dst)
		return 0
	}
	inv := 1.0 / actualScale
	for i, v := range src {
		q := int(math.Round(float64(v * inv)))
		if q > 127 {
			q = 127
		} else if q < -127 {
			q = -127
		}
		dst[i] = int8(q)
	}
	return actualScale
}

func dequantizeRowQ8(dst []float32, src []int8, scale float32) {
	for i, q := range src {
		dst[i] = float32(q) * scale
	}
}

func dotProductInt8Scalar(a, b []int8) int32 {
	n := len(a)
	if n == 0 || len(b) != n {
		return 0
	}
	b = b[:n]
	var s0, s1, s2, s3 int32
	i := 0
	for ; i+15 < n; i += 16 {
		s0 += int32(a[i])*int32(b[i]) + int32(a[i+1])*int32(b[i+1]) + int32(a[i+2])*int32(b[i+2]) + int32(a[i+3])*int32(b[i+3])
		s1 += int32(a[i+4])*int32(b[i+4]) + int32(a[i+5])*int32(b[i+5]) + int32(a[i+6])*int32(b[i+6]) + int32(a[i+7])*int32(b[i+7])
		s2 += int32(a[i+8])*int32(b[i+8]) + int32(a[i+9])*int32(b[i+9]) + int32(a[i+10])*int32(b[i+10]) + int32(a[i+11])*int32(b[i+11])
		s3 += int32(a[i+12])*int32(b[i+12]) + int32(a[i+13])*int32(b[i+13]) + int32(a[i+14])*int32(b[i+14]) + int32(a[i+15])*int32(b[i+15])
	}
	sum := (s0 + s1) + (s2 + s3)
	for ; i < n; i++ {
		sum += int32(a[i]) * int32(b[i])
	}
	return sum
}

func float32ToFP16(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16((b >> 16) & 0x8000)
	exp := int((b>>23)&0xFF) - 127 + 15
	mant := b & 0x7FFFFF
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		mant |= 0x800000
		shift := uint(14 - exp)
		halfMant := uint16(mant >> shift)
		if (mant>>(shift-1))&1 != 0 {
			halfMant++
		}
		return sign | halfMant
	}
	if exp >= 31 {
		return sign | 0x7C00
	}
	half := sign | uint16(exp<<10) | uint16(mant>>13)
	if (mant>>12)&1 != 0 {
		half++
	}
	return half
}

func fp16ToFloat32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32((h >> 10) & 0x1F)
	mant := uint32(h & 0x03FF)
	if exp == 0 {
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		exp = 1
		for (mant & 0x0400) == 0 {
			mant <<= 1
			exp--
		}
		mant &= 0x03FF
		return math.Float32frombits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
	}
	if exp == 31 {
		return math.Float32frombits(sign | 0x7F800000 | (mant << 13))
	}
	return math.Float32frombits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
}

func formatNeedleCardText(spec NeedleSpec) string {
	var b strings.Builder
	if spec.ID != "" {
		b.WriteString(spec.ID)
		b.WriteByte('\n')
	}
	if spec.Name != "" && spec.Name != spec.ID {
		b.WriteString(spec.Name)
		b.WriteByte('\n')
	}
	if spec.Description != "" {
		b.WriteString(spec.Description)
		b.WriteByte('\n')
	}
	if spec.Category != "" {
		b.WriteString("category: ")
		b.WriteString(spec.Category)
		b.WriteByte('\n')
	}
	if len(spec.Languages) > 0 {
		b.WriteString("languages: ")
		b.WriteString(strings.Join(spec.Languages, ", "))
		b.WriteByte('\n')
	}
	if len(spec.Tags) > 0 {
		b.WriteString("tags: ")
		b.WriteString(strings.Join(spec.Tags, ", "))
	}
	return strings.TrimSpace(b.String())
}

func formatNeedleQueryText(q NeedleRouteQuery) string {
	var b strings.Builder
	if q.Task != "" {
		b.WriteString(q.Task)
	}
	if q.Language != "" {
		if b.Len() > 0 {
			b.WriteByte('\n')
		}
		b.WriteString("language: ")
		b.WriteString(q.Language)
	}
	if len(q.ASTKinds) > 0 {
		if b.Len() > 0 {
			b.WriteByte('\n')
		}
		b.WriteString("ast: ")
		b.WriteString(strings.Join(q.ASTKinds, " "))
	}
	if q.RepoCtx != "" {
		if b.Len() > 0 {
			b.WriteByte('\n')
		}
		b.WriteString(q.RepoCtx)
	}
	return b.String()
}

func extractNeedleLexicalTerms(spec NeedleSpec) []string {
	parts := make([]string, 0, 6+len(spec.Languages)+len(spec.Tags)+len(spec.Targets))
	parts = append(parts, spec.ID, spec.Name, spec.Description, spec.Category)
	parts = append(parts, spec.Languages...)
	parts = append(parts, spec.Tags...)
	parts = append(parts, spec.Targets...)
	return tokenizeUniqueTerms(parts...)
}

func extractQueryTokens(q NeedleRouteQuery) []string {
	parts := make([]string, 0, 3+len(q.ASTKinds))
	parts = append(parts, q.Task, q.Language, q.RepoCtx)
	parts = append(parts, q.ASTKinds...)
	return tokenizeUniqueTerms(parts...)
}

func normalizeLexicalTerms(terms []string) []string {
	return tokenizeUniqueTerms(terms...)
}

func tokenizeUniqueTerms(texts ...string) []string {
	seen := make(map[string]struct{}, 16)
	var out []string
	for _, s := range texts {
		if s == "" {
			continue
		}
		fields := strings.FieldsFunc(s, func(r rune) bool {
			return !unicode.IsLetter(r) && !unicode.IsDigit(r)
		})
		for _, tok := range fields {
			low := strings.ToLower(tok)
			if len(low) == 0 {
				continue
			}
			if _, ok := seen[low]; !ok {
				seen[low] = struct{}{}
				out = append(out, low)
			}
			splitCamelTokens(tok, seen, &out)
		}
	}
	sort.Strings(out)
	return out
}

func splitCamelTokens(tok string, seen map[string]struct{}, out *[]string) {
	runes := []rune(tok)
	if len(runes) < 2 {
		return
	}
	start := 0
	for i := 1; i < len(runes); i++ {
		if unicode.IsUpper(runes[i]) && unicode.IsLower(runes[i-1]) {
			sub := strings.ToLower(string(runes[start:i]))
			if sub != "" {
				if _, ok := seen[sub]; !ok {
					seen[sub] = struct{}{}
					*out = append(*out, sub)
				}
			}
			start = i
		}
	}
	if start > 0 && start < len(runes) {
		sub := strings.ToLower(string(runes[start:]))
		if sub != "" {
			if _, ok := seen[sub]; !ok {
				seen[sub] = struct{}{}
				*out = append(*out, sub)
			}
		}
	}
}

func l2NormalizeInPlace(v []float32) {
	if len(v) == 0 {
		return
	}
	var sum float64
	for _, x := range v {
		fx := float64(x)
		sum += fx * fx
	}
	if sum <= 0 {
		return
	}
	inv := float32(1.0 / math.Sqrt(sum))
	for i := range v {
		v[i] *= inv
	}
}

func dotProductF32(a, b []float32) float64 {
	n := len(a)
	if n == 0 || len(b) != n {
		return 0
	}
	var s0, s1, s2, s3 float64
	i := 0
	for ; i+3 < n; i += 4 {
		s0 += float64(a[i] * b[i])
		s1 += float64(a[i+1] * b[i+1])
		s2 += float64(a[i+2] * b[i+2])
		s3 += float64(a[i+3] * b[i+3])
	}
	sum := (s0 + s1) + (s2 + s3)
	for ; i < n; i++ {
		sum += float64(a[i] * b[i])
	}
	return sum
}
