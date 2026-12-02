package eosruntime

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"sort"
	"strings"
	"sync"
	"unicode/utf8"
)

// ByteBPETrainConfig configures training of a GPT-2/Qwen-style byte-level BPE
// tokenizer serialized as Hugging Face tokenizer.json.
type ByteBPETrainConfig struct {
	// CorpusPaths lists optional raw text or .jsonl files. For .jsonl files,
	// lines that are JSON objects containing a string "text" field contribute
	// that field; other non-empty lines are ingested as raw text.
	CorpusPaths []string
	// Texts lists optional inline training texts ingested alongside CorpusPaths.
	Texts []string
	// VocabSize is the target total vocabulary size, including SpecialTokens
	// and all 256 byte-level base tokens.
	VocabSize int
	// MinFreq is the minimum pair frequency required to accept a BPE merge
	// (defaults to 2 when <= 0).
	MinFreq int
	// SpecialTokens lists reserved special tokens added as atomic tokens in
	// added_tokens and model.vocab (defaults to DefaultCodeSpecialTokens() when empty).
	SpecialTokens []string
	// Workers sets parallel worker concurrency for pretokenization, initial pair
	// scanning, and heavy merge rounds (<= 0 uses ResolveTokenizerTrainWorkers).
	// Tie-breaking is strictly deterministic so output is byte-identical for any Workers.
	Workers int
}

// DefaultCodeSpecialTokens returns the default code/FIM special tokens used by
// Eos native code tokenizers.
func DefaultCodeSpecialTokens() []string {
	return []string{
		"<|endoftext|>",
		"<|pad|>",
		"<|mask|>",
		"<|file|>",
		"<|repo_ctx|>",
		"<|fim_prefix|>",
		"<|fim_suffix|>",
		"<|fim_middle|>",
		"<|before|>",
		"<|task|>",
		"<|edit|>",
		"<|needle_spec|>",
		"<|fim_end|>",
	}
}

type byteBPEPreTokenizerJSON struct {
	Type           string `json:"type"`
	AddPrefixSpace bool   `json:"add_prefix_space"`
	TrimOffsets    bool   `json:"trim_offsets"`
	UseRegex       bool   `json:"use_regex"`
}

type byteBPEDecoderJSON struct {
	Type           string `json:"type"`
	AddPrefixSpace bool   `json:"add_prefix_space"`
	TrimOffsets    bool   `json:"trim_offsets"`
	UseRegex       bool   `json:"use_regex"`
}

type byteBPEModelJSON struct {
	Type                    string           `json:"type"`
	Dropout                 any              `json:"dropout"`
	UnkToken                *string          `json:"unk_token"`
	ContinuingSubwordPrefix *string          `json:"continuing_subword_prefix"`
	EndOfWordSuffix         *string          `json:"end_of_word_suffix"`
	FuseUnk                 bool             `json:"fuse_unk"`
	ByteFallback            bool             `json:"byte_fallback"`
	Vocab                   map[string]int32 `json:"vocab"`
	Merges                  []string         `json:"merges"`
}

type byteBPETokenizerJSON struct {
	Version       string                   `json:"version"`
	Truncation    any                      `json:"truncation"`
	Padding       any                      `json:"padding"`
	AddedTokens   []hfBPEAddedToken        `json:"added_tokens"`
	Normalizer    any                      `json:"normalizer"`
	PreTokenizer  *byteBPEPreTokenizerJSON `json:"pre_tokenizer"`
	PostProcessor any                      `json:"post_processor"`
	Decoder       *byteBPEDecoderJSON      `json:"decoder"`
	Model         byteBPEModelJSON         `json:"model"`
}

// LoadByteBPECorpusTexts reads training texts from raw text and .jsonl files.
// For .jsonl paths, JSON object lines with a string "text" field yield that
// field; non-JSON lines or JSON objects without "text" are kept as raw text.
func LoadByteBPECorpusTexts(paths []string) ([]string, error) {
	var out []string
	for _, p := range paths {
		if strings.TrimSpace(p) == "" {
			return nil, fmt.Errorf("corpus path cannot be empty")
		}
		if err := streamByteBPECorpusFile(p, false, func(text string) {
			out = append(out, text)
		}); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// TrainByteBPETokenizer trains a deterministic byte-level BPE tokenizer from
// CorpusPaths and/or Texts and returns the serialized Hugging Face
// tokenizer.json bytes along with the loaded *HFBPETokenizer.
func TrainByteBPETokenizer(cfg ByteBPETrainConfig) ([]byte, *HFBPETokenizer, error) {
	specials, err := normalizeSpecialTokens(cfg.SpecialTokens)
	if err != nil {
		return nil, nil, err
	}
	minVocab := len(specials) + 256
	if cfg.VocabSize <= 0 {
		return nil, nil, fmt.Errorf("byte BPE vocab size must be positive")
	}
	if cfg.VocabSize < minVocab {
		return nil, nil, fmt.Errorf("byte BPE vocab size %d is too small for %d special tokens + 256 byte tokens (minimum %d)", cfg.VocabSize, len(specials), minVocab)
	}
	if len(cfg.CorpusPaths) == 0 && len(cfg.Texts) == 0 {
		return nil, nil, fmt.Errorf("at least one corpus path or training text is required")
	}
	minFreq := cfg.MinFreq
	if minFreq <= 0 {
		minFreq = 2
	}
	workers := ResolveTokenizerTrainWorkers(cfg.Workers)

	pieceCounts, totalBytes, err := collectByteBPEPieceCounts(cfg.CorpusPaths, cfg.Texts, specials, workers)
	if err != nil {
		return nil, nil, err
	}
	if totalBytes == 0 {
		return nil, nil, fmt.Errorf("corpus contains no training text")
	}

	b2u, _ := buildGPT2ByteToUnicode()
	interner := newTokenInterner()
	// Pre-intern all 256 byte-to-unicode symbols at IDs 0..255 so converting
	// any pre-tokenized byte sequence to initial IDs is a direct cast int32(b).
	for b := 0; b < 256; b++ {
		interner.intern(string(b2u[b]))
	}

	vocab := make(map[string]int32, cfg.VocabSize)
	addedTokens := make([]hfBPEAddedToken, 0, len(specials))
	nextID := int32(0)
	for _, sp := range specials {
		id := nextID
		nextID++
		vocab[sp] = id
		addedTokens = append(addedTokens, hfBPEAddedToken{
			ID:         id,
			Content:    sp,
			SingleWord: false,
			LStrip:     false,
			RStrip:     false,
			Normalized: false,
			Special:    true,
		})
	}
	for b := 0; b < 256; b++ {
		sym := interner.String(int32(b))
		if _, exists := vocab[sym]; !exists {
			vocab[sym] = nextID
			nextID++
		}
	}

	// Only pieces of length >= 2 can ever contain an adjacent pair to merge.
	mergeablePieces := make([]string, 0, len(pieceCounts))
	for piece := range pieceCounts {
		if len(piece) >= 2 {
			mergeablePieces = append(mergeablePieces, piece)
		}
	}
	sort.Strings(mergeablePieces)

	entries := make([]*wordEntry, len(mergeablePieces))
	for i, piece := range mergeablePieces {
		ids := make([]int32, len(piece))
		for j := 0; j < len(piece); j++ {
			ids[j] = int32(piece[j])
		}
		entries[i] = &wordEntry{
			ids:  ids,
			freq: int(pieceCounts[piece]),
		}
	}

	merges := make([]string, 0, max(0, cfg.VocabSize-len(vocab)))
	if len(entries) > 0 && len(vocab) < cfg.VocabSize {
		scanWorkers := workers
		if scanWorkers > len(entries) {
			scanWorkers = len(entries)
		}
		if scanWorkers < 1 {
			scanWorkers = 1
		}
		shards := shardWordEntries(entries, scanWorkers)
		pairFreqs, pairIndex := scanWordEntryPairsParallel(shards)
		pq := newPairHeap(pairFreqs, interner)

		for len(vocab) < cfg.VocabSize {
			bestPair, _, found := popBestPair(pq, pairFreqs, minFreq)
			if !found {
				break
			}
			affectedSet := pairIndex[bestPair]
			if len(affectedSet) == 0 {
				return nil, nil, fmt.Errorf("byte BPE trainer invariant violation: pair (%d,%d) has live frequency %d with empty index", bestPair.left, bestPair.right, pairFreqs[bestPair])
			}
			affected := make([]*wordEntry, 0, len(affectedSet))
			for entry := range affectedSet {
				affected = append(affected, entry)
			}

			leftStr, rightStr := interner.String(bestPair.left), interner.String(bestPair.right)
			mergedStr := leftStr + rightStr
			mergedID := interner.intern(mergedStr)

			if _, exists := vocab[mergedStr]; !exists {
				vocab[mergedStr] = nextID
				nextID++
			}
			merges = append(merges, leftStr+" "+rightStr)

			delta := applyByteBPEMergeParallel(affected, workers, bestPair.left, bestPair.right, mergedID)
			applyMergeDelta(pairFreqs, pairIndex, pq, delta)
		}
	}

	doc := byteBPETokenizerJSON{
		Version:       "1.0",
		Truncation:    nil,
		Padding:       nil,
		AddedTokens:   addedTokens,
		Normalizer:    nil,
		PreTokenizer:  &byteBPEPreTokenizerJSON{Type: "ByteLevel", AddPrefixSpace: false, TrimOffsets: true, UseRegex: true},
		PostProcessor: nil,
		Decoder:       &byteBPEDecoderJSON{Type: "ByteLevel", AddPrefixSpace: true, TrimOffsets: true, UseRegex: true},
		Model: byteBPEModelJSON{
			Type:         "BPE",
			ByteFallback: false,
			Vocab:        vocab,
			Merges:       merges,
		},
	}

	rawJSON, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return nil, nil, fmt.Errorf("marshal tokenizer.json: %w", err)
	}
	tok, err := LoadHFBPETokenizerFromBytes(rawJSON)
	if err != nil {
		return nil, nil, fmt.Errorf("validate trained tokenizer.json: %w", err)
	}
	return rawJSON, tok, nil
}

func normalizeSpecialTokens(requested []string) ([]string, error) {
	if len(requested) == 0 {
		return DefaultCodeSpecialTokens(), nil
	}
	seen := make(map[string]bool, len(requested))
	out := make([]string, 0, len(requested))
	for _, sp := range requested {
		if sp == "" {
			return nil, fmt.Errorf("special token cannot be empty")
		}
		if seen[sp] {
			continue
		}
		seen[sp] = true
		out = append(out, sp)
	}
	return out, nil
}

type specialSplitter struct {
	sortedLongestFirst []string
	firstByteMask      [256]bool
	singleFirstByte    int
	hasNewline         bool
}

func newSpecialSplitter(specials []string) specialSplitter {
	sorted := append([]string(nil), specials...)
	sort.Slice(sorted, func(i, j int) bool {
		if len(sorted[i]) != len(sorted[j]) {
			return len(sorted[i]) > len(sorted[j])
		}
		return sorted[i] < sorted[j]
	})
	var mask [256]bool
	distinctFirst := 0
	lastFirst := 0
	hasNewline := false
	for _, sp := range sorted {
		b := sp[0]
		if !mask[b] {
			mask[b] = true
			distinctFirst++
			lastFirst = int(b)
		}
		if strings.IndexByte(sp, '\n') >= 0 || strings.IndexByte(sp, '\r') >= 0 {
			hasNewline = true
		}
	}
	single := -1
	if distinctFirst == 1 {
		single = lastFirst
	}
	return specialSplitter{
		sortedLongestFirst: sorted,
		firstByteMask:      mask,
		singleFirstByte:    single,
		hasNewline:         hasNewline,
	}
}

func (s *specialSplitter) forEachPlainSegment(text string, fn func(string)) {
	if len(s.sortedLongestFirst) == 0 {
		if text != "" {
			fn(text)
		}
		return
	}
	pos := 0
	plainStart := 0
	for pos < len(text) {
		if s.singleFirstByte >= 0 {
			idx := strings.IndexByte(text[pos:], byte(s.singleFirstByte))
			if idx < 0 {
				break
			}
			pos += idx
		} else {
			for pos < len(text) && !s.firstByteMask[text[pos]] {
				pos++
			}
			if pos >= len(text) {
				break
			}
		}
		matched := ""
		for _, cand := range s.sortedLongestFirst {
			if strings.HasPrefix(text[pos:], cand) {
				matched = cand
				break
			}
		}
		if matched == "" {
			_, size := utf8.DecodeRuneInString(text[pos:])
			if size <= 0 {
				size = 1
			}
			pos += size
			continue
		}
		if pos > plainStart {
			fn(text[plainStart:pos])
		}
		pos += len(matched)
		plainStart = pos
	}
	if plainStart < len(text) {
		fn(text[plainStart:])
	}
}

func collectByteBPEPieceCounts(corpusPaths []string, texts []string, specials []string, workers int) (map[string]int64, int64, error) {
	splitter := newSpecialSplitter(specials)
	if workers < 1 {
		workers = 1
	}

	const batchTargetBytes = 128 * 1024
	jobs := make(chan []string, workers*4)
	partials := make([]map[string]int64, workers)
	byteTotals := make([]int64, workers)

	var wg sync.WaitGroup
	wg.Add(workers)
	for w := 0; w < workers; w++ {
		go func(workerID int) {
			defer wg.Done()
			counts := make(map[string]int64, 4096)
			var total int64
			for batch := range jobs {
				for _, text := range batch {
					if text == "" {
						continue
					}
					total += int64(len(text))
					splitter.forEachPlainSegment(text, func(seg string) {
						for _, piece := range pretokenizeByteLevel(seg) {
							if _, ok := counts[piece]; ok {
								counts[piece]++
							} else {
								// Clone so raw corpus chunk buffers can be reclaimed by GC.
								counts[strings.Clone(piece)] = 1
							}
						}
					})
				}
			}
			partials[workerID] = counts
			byteTotals[workerID] = total
		}(w)
	}

	var batch []string
	batchBytes := 0
	flushBatch := func() {
		if len(batch) == 0 {
			return
		}
		jobs <- batch
		batch = nil
		batchBytes = 0
	}
	enqueueText := func(text string) {
		if text == "" {
			return
		}
		if !splitter.hasNewline && len(text) > batchTargetBytes*2 {
			for _, chunk := range splitTextAtSafeNewlines(text, batchTargetBytes) {
				jobs <- []string{chunk}
			}
			return
		}
		batch = append(batch, text)
		batchBytes += len(text)
		if batchBytes >= batchTargetBytes {
			flushBatch()
		}
	}

	for _, text := range texts {
		enqueueText(text)
	}
	var readErr error
	for _, p := range corpusPaths {
		if strings.TrimSpace(p) == "" {
			readErr = fmt.Errorf("corpus path cannot be empty")
			break
		}
		if err := streamByteBPECorpusFile(p, !splitter.hasNewline, enqueueText); err != nil {
			readErr = err
			break
		}
	}
	flushBatch()
	close(jobs)
	wg.Wait()

	if readErr != nil {
		return nil, 0, readErr
	}

	merged := make(map[string]int64, len(partials[0]))
	var totalBytes int64
	for i, counts := range partials {
		totalBytes += byteTotals[i]
		for piece, c := range counts {
			merged[piece] += c
		}
	}
	return merged, totalBytes, nil
}

func streamByteBPECorpusFile(path string, allowChunkSplit bool, emit func(string)) error {
	isJSONL := strings.HasSuffix(strings.ToLower(path), ".jsonl")
	if !isJSONL && !allowChunkSplit {
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		if len(data) > 0 {
			emit(string(data))
		}
		return nil
	}

	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()

	reader := bufio.NewReaderSize(f, 256*1024)
	if isJSONL {
		type jsonlTextRecord struct {
			Text *string `json:"text"`
		}
		for {
			line, readErr := reader.ReadString('\n')
			if line != "" {
				trimmed := strings.TrimSpace(line)
				if trimmed != "" {
					if trimmed[0] == '{' {
						var rec jsonlTextRecord
						if err := json.Unmarshal([]byte(trimmed), &rec); err == nil && rec.Text != nil {
							if *rec.Text != "" {
								emit(*rec.Text)
							}
						} else {
							emit(line)
						}
					} else {
						emit(line)
					}
				}
			}
			if readErr == io.EOF {
				return nil
			}
			if readErr != nil {
				return readErr
			}
		}
	}

	// Raw text file streaming: accumulate ~128KB chunks and split only after a
	// newline whose next byte is neither '\r' nor '\n', preserving [\r\n]+ runs
	// identically to whole-file pretokenization.
	const chunkLimit = 128 * 1024
	var buf strings.Builder
	buf.Grow(chunkLimit + 4096)
	for {
		line, readErr := reader.ReadString('\n')
		if line != "" {
			buf.WriteString(line)
			if buf.Len() >= chunkLimit && strings.HasSuffix(line, "\n") {
				next, peekErr := reader.Peek(1)
				if peekErr == nil && next[0] != '\r' && next[0] != '\n' {
					emit(buf.String())
					buf.Reset()
				}
			}
		}
		if readErr == io.EOF {
			if buf.Len() > 0 {
				emit(buf.String())
			}
			return nil
		}
		if readErr != nil {
			return readErr
		}
	}
}

func splitTextAtSafeNewlines(text string, targetSize int) []string {
	if len(text) <= targetSize {
		return []string{text}
	}
	var chunks []string
	start := 0
	for len(text)-start > targetSize {
		searchFrom := start + targetSize
		rel := strings.IndexByte(text[searchFrom:], '\n')
		if rel < 0 {
			break
		}
		splitAt := searchFrom + rel + 1
		// Advance past any [\r\n]+ run so consecutive newlines stay together.
		for splitAt < len(text) && (text[splitAt] == '\r' || text[splitAt] == '\n') {
			splitAt++
		}
		chunks = append(chunks, text[start:splitAt])
		start = splitAt
	}
	if start < len(text) {
		chunks = append(chunks, text[start:])
	}
	return chunks
}

const byteBPEParallelMergeThreshold = 256

func applyByteBPEMergeParallel(affected []*wordEntry, workers int, left, right, merged int32) *shardMergeDelta {
	if workers <= 1 || len(affected) < byteBPEParallelMergeThreshold {
		return applyByteBPEMergeShard(affected, left, right, merged)
	}
	effWorkers := len(affected) / 128
	if effWorkers > workers {
		effWorkers = workers
	}
	if effWorkers <= 1 {
		return applyByteBPEMergeShard(affected, left, right, merged)
	}
	shards := shardWordEntries(affected, effWorkers)
	if len(shards) == 1 {
		return applyByteBPEMergeShard(shards[0], left, right, merged)
	}

	partials := make([]*shardMergeDelta, len(shards))
	var wg sync.WaitGroup
	wg.Add(len(shards))
	for i, shard := range shards {
		go func(i int, shard []*wordEntry) {
			defer wg.Done()
			partials[i] = applyByteBPEMergeShard(shard, left, right, merged)
		}(i, shard)
	}
	wg.Wait()

	combined := newShardMergeDelta()
	for _, p := range partials {
		for pair, f := range p.freq {
			combined.freq[pair] += f
		}
		for pair, es := range p.add {
			combined.add[pair] = append(combined.add[pair], es...)
		}
		for pair, es := range p.remove {
			combined.remove[pair] = append(combined.remove[pair], es...)
		}
	}
	return combined
}

func applyByteBPEMergeShard(entries []*wordEntry, left, right, merged int32) *shardMergeDelta {
	d := newShardMergeDelta()
	oldBuf := make([]wordPairEntry, 0, 32)
	newBuf := make([]wordPairEntry, 0, 32)
	var scratchMap map[tokenizerBPEPairID]int

	for _, entry := range entries {
		oldCounts, updatedMap := collectWordPairCounts(entry.ids, oldBuf, scratchMap)
		scratchMap = updatedMap
		oldBuf = oldCounts

		entry.ids = applyMergeIDs(entry.ids, left, right, merged)

		newCounts, updatedMap2 := collectWordPairCounts(entry.ids, newBuf, scratchMap)
		scratchMap = updatedMap2
		newBuf = newCounts

		freqWeight := entry.freq
		for _, oc := range oldCounts {
			d.freq[oc.pair] -= oc.count * freqWeight
			if !wordPairCountsContain(newCounts, oc.pair) {
				d.remove[oc.pair] = append(d.remove[oc.pair], entry)
			}
		}
		for _, nc := range newCounts {
			d.freq[nc.pair] += nc.count * freqWeight
			if !wordPairCountsContain(oldCounts, nc.pair) {
				d.add[nc.pair] = append(d.add[nc.pair], entry)
			}
		}
	}
	return d
}

// collectWordPairCounts accumulates adjacent pair counts for ids into dst[:0].
// It uses linear scan for typical short BPE sequences and falls back to a
// reusable map for long sequences to stay O(N).
func collectWordPairCounts(ids []int32, dst []wordPairEntry, scratchMap map[tokenizerBPEPairID]int) ([]wordPairEntry, map[tokenizerBPEPairID]int) {
	dst = dst[:0]
	if len(ids) < 2 {
		return dst, scratchMap
	}
	if len(ids) <= 32 {
		for i := 0; i < len(ids)-1; i++ {
			pair := tokenizerBPEPairID{left: ids[i], right: ids[i+1]}
			found := false
			for j := range dst {
				if dst[j].pair == pair {
					dst[j].count++
					found = true
					break
				}
			}
			if !found {
				dst = append(dst, wordPairEntry{pair: pair, count: 1})
			}
		}
		return dst, scratchMap
	}

	if scratchMap == nil {
		scratchMap = make(map[tokenizerBPEPairID]int, len(ids))
	} else {
		clear(scratchMap)
	}
	for i := 0; i < len(ids)-1; i++ {
		pair := tokenizerBPEPairID{left: ids[i], right: ids[i+1]}
		scratchMap[pair]++
	}
	for pair, count := range scratchMap {
		dst = append(dst, wordPairEntry{pair: pair, count: count})
	}
	return dst, scratchMap
}
