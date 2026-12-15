package eosruntime

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

// CorpusFilterConfig configures quality filtering, SHA-256 exact deduplication,
// and MinHash LSH near-duplicate removal for pretraining code corpora.
type CorpusFilterConfig struct {
	MinChars         int     `json:"min_chars"`          // minimum character count (default 64)
	MaxChars         int     `json:"max_chars"`          // maximum character count (default 500000)
	MaxLineLen       int     `json:"max_line_len"`       // maximum single-line length in bytes/chars before treating as minified (default 500)
	MinAlphaFrac     float64 `json:"min_alpha_frac"`     // minimum alphanumeric rune fraction (default 0.25)
	KeepGenerated    bool    `json:"keep_generated"`     // when false (default), drops auto-generated files
	JaccardThreshold float64 `json:"jaccard_threshold"`  // MinHash near-duplicate Jaccard threshold (default 0.80)
	NumHashes        int     `json:"num_hashes"`         // MinHash signature length (default 64)
	NumBands         int     `json:"num_bands"`          // LSH band count dividing NumHashes (default 16 -> 4 rows/band)
	ShingleSize      int     `json:"shingle_size"`       // character n-gram shingle width (default 5)
	SkipNearDedup    bool    `json:"skip_near_dedup"`    // when true, disables MinHash LSH near-dedup
}

// DefaultCorpusFilterConfig returns production defaults for code pretraining corpus cleaning.
func DefaultCorpusFilterConfig() CorpusFilterConfig {
	return CorpusFilterConfig{
		MinChars:         64,
		MaxChars:         500000,
		MaxLineLen:       500,
		MinAlphaFrac:     0.25,
		KeepGenerated:    false,
		JaccardThreshold: 0.80,
		NumHashes:        64,
		NumBands:         16,
		ShingleSize:      5,
	}
}

func (c CorpusFilterConfig) normalized() (CorpusFilterConfig, error) {
	out := c
	if out.MinChars <= 0 {
		out.MinChars = 64
	}
	if out.MaxChars <= 0 {
		out.MaxChars = 500000
	}
	if out.MaxLineLen <= 0 {
		out.MaxLineLen = 500
	}
	if out.MinAlphaFrac <= 0 {
		out.MinAlphaFrac = 0.25
	}
	if out.MinAlphaFrac > 1.0 {
		return CorpusFilterConfig{}, fmt.Errorf("MinAlphaFrac %.3f must be in (0, 1]", out.MinAlphaFrac)
	}
	if out.JaccardThreshold <= 0 {
		out.JaccardThreshold = 0.80
	}
	if out.JaccardThreshold > 1.0 {
		return CorpusFilterConfig{}, fmt.Errorf("JaccardThreshold %.3f must be in (0, 1]", out.JaccardThreshold)
	}
	if out.NumHashes <= 0 {
		out.NumHashes = 64
	}
	if out.NumBands <= 0 {
		out.NumBands = 16
	}
	if out.NumBands > out.NumHashes {
		out.NumBands = out.NumHashes
	}
	// Ensure NumHashes is divisible by NumBands so every band has equal rows.
	if out.NumHashes%out.NumBands != 0 {
		rows := out.NumHashes / out.NumBands
		if rows < 1 {
			rows = 1
		}
		out.NumHashes = rows * out.NumBands
	}
	if out.ShingleSize <= 0 {
		out.ShingleSize = 5
	}
	return out, nil
}

// CorpusFilterReport summarizes streaming corpus cleaning and deduplication statistics.
type CorpusFilterReport struct {
	Status            string  `json:"status"`
	InputFiles        int     `json:"input_files"`
	OutputPath        string  `json:"output_path"`
	TotalRecords      int     `json:"total_records"`
	KeptRecords       int     `json:"kept_records"`
	DroppedShort      int     `json:"dropped_short"`
	DroppedMinified   int     `json:"dropped_minified"`
	DroppedLowQuality int     `json:"dropped_low_quality"`
	DroppedGenerated  int     `json:"dropped_generated"`
	DroppedExactDup   int     `json:"dropped_exact_dup"`
	DroppedNearDup    int     `json:"dropped_near_dup"`
	DroppedMalformed  int     `json:"dropped_malformed,omitempty"`
	InputBytes        int64   `json:"input_bytes"`
	OutputBytes       int64   `json:"output_bytes"`
	BytesSaved        int64   `json:"bytes_saved"`
	CompressionRatio  float64 `json:"compression_ratio"`
	JaccardThreshold  float64 `json:"jaccard_threshold"`
	NumHashes         int     `json:"num_hashes"`
	NumBands          int     `json:"num_bands"`
	ElapsedSeconds    float64 `json:"elapsed_seconds"`
}

// FilterAndDedupCorpus streams JSONL records from inPaths (supporting {"text":...},
// {"content":...}, {"code":...}, and Eos ast-fim fields), applies quality filters,
// SHA-256 exact deduplication, and MinHash LSH near-duplicate detection, and writes
// clean JSONL to outPath.
func FilterAndDedupCorpus(inPaths []string, outPath string, cfg CorpusFilterConfig) (CorpusFilterReport, error) {
	started := time.Now()
	if len(inPaths) == 0 {
		return CorpusFilterReport{}, fmt.Errorf("at least one input JSONL path is required")
	}
	if strings.TrimSpace(outPath) == "" {
		return CorpusFilterReport{}, fmt.Errorf("outPath is required")
	}
	normCfg, err := cfg.normalized()
	if err != nil {
		return CorpusFilterReport{}, err
	}

	cleanedPaths := make([]string, 0, len(inPaths))
	for _, p := range inPaths {
		p = strings.TrimSpace(p)
		if p != "" {
			cleanedPaths = append(cleanedPaths, p)
		}
	}
	if len(cleanedPaths) == 0 {
		return CorpusFilterReport{}, fmt.Errorf("at least one non-empty input path is required")
	}

	if dir := filepath.Dir(outPath); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return CorpusFilterReport{}, fmt.Errorf("create output directory %q: %w", dir, err)
		}
	}

	outFile, err := os.Create(outPath)
	if err != nil {
		return CorpusFilterReport{}, fmt.Errorf("create output file %q: %w", outPath, err)
	}
	outWriter := bufio.NewWriterSize(outFile, 256*1024)
	closeOut := func(commit bool) error {
		flushErr := outWriter.Flush()
		closeErr := outFile.Close()
		if !commit {
			_ = os.Remove(outPath)
		}
		if flushErr != nil {
			return flushErr
		}
		return closeErr
	}

	exactSeen := make(map[[32]byte]struct{}, 4096)
	var lsh *minHashLSH
	if !normCfg.SkipNearDedup {
		lsh = newMinHashLSH(normCfg.NumHashes, normCfg.NumBands, normCfg.ShingleSize, normCfg.JaccardThreshold)
	}

	rep := CorpusFilterReport{
		Status:           "ok",
		InputFiles:       len(cleanedPaths),
		OutputPath:       outPath,
		JaccardThreshold: normCfg.JaccardThreshold,
		NumHashes:        normCfg.NumHashes,
		NumBands:         normCfg.NumBands,
	}

	for _, inPath := range cleanedPaths {
		f, err := os.Open(inPath)
		if err != nil {
			_ = closeOut(false)
			return CorpusFilterReport{}, fmt.Errorf("open input %q: %w", inPath, err)
		}
		reader := bufio.NewReaderSize(f, 256*1024)
		for {
			lineBytes, readErr := reader.ReadBytes('\n')
			if len(lineBytes) > 0 {
				rep.InputBytes += int64(len(lineBytes))
				trimmed := bytes.TrimSpace(lineBytes)
				if len(trimmed) > 0 {
					rep.TotalRecords++
					text, ok := extractCorpusRecordText(trimmed)
					if !ok {
						rep.DroppedMalformed++
					} else {
						switch reason := classifyCorpusQuality(text, normCfg); reason {
						case qualityOK:
							exactKey := canonicalExactHash(text)
							if _, dup := exactSeen[exactKey]; dup {
								rep.DroppedExactDup++
							} else if lsh != nil && lsh.checkAndInsert(text) {
								rep.DroppedNearDup++
							} else {
								exactSeen[exactKey] = struct{}{}
								if _, wErr := outWriter.Write(trimmed); wErr != nil {
									_ = f.Close()
									_ = closeOut(false)
									return CorpusFilterReport{}, fmt.Errorf("write output: %w", wErr)
								}
								if wErr := outWriter.WriteByte('\n'); wErr != nil {
									_ = f.Close()
									_ = closeOut(false)
									return CorpusFilterReport{}, fmt.Errorf("write output newline: %w", wErr)
								}
								rep.OutputBytes += int64(len(trimmed) + 1)
								rep.KeptRecords++
							}
						case qualityShort:
							rep.DroppedShort++
						case qualityMinified:
							rep.DroppedMinified++
						case qualityLowAlpha:
							rep.DroppedLowQuality++
						case qualityGenerated:
							rep.DroppedGenerated++
						}
					}
				}
			}
			if readErr == io.EOF {
				break
			}
			if readErr != nil {
				_ = f.Close()
				_ = closeOut(false)
				return CorpusFilterReport{}, fmt.Errorf("read input %q: %w", inPath, readErr)
			}
		}
		if err := f.Close(); err != nil {
			_ = closeOut(false)
			return CorpusFilterReport{}, fmt.Errorf("close input %q: %w", inPath, err)
		}
	}

	if err := closeOut(true); err != nil {
		return CorpusFilterReport{}, fmt.Errorf("flush/close output %q: %w", outPath, err)
	}

	rep.BytesSaved = rep.InputBytes - rep.OutputBytes
	if rep.BytesSaved < 0 {
		rep.BytesSaved = 0
	}
	if rep.OutputBytes > 0 {
		rep.CompressionRatio = float64(rep.InputBytes) / float64(rep.OutputBytes)
	}
	rep.ElapsedSeconds = time.Since(started).Seconds()
	return rep, nil
}

type corpusJSONLRecord struct {
	Text      string `json:"text"`
	Content   string `json:"content"`
	Code      string `json:"code"`
	RepoCtx   string `json:"repo_ctx"`
	FIMPrefix string `json:"fim_prefix"`
	FIMSuffix string `json:"fim_suffix"`
	FIMMiddle string `json:"fim_middle"`
}

func extractCorpusRecordText(line []byte) (string, bool) {
	var rec corpusJSONLRecord
	if err := json.Unmarshal(line, &rec); err != nil {
		return "", false
	}
	if rec.Text != "" {
		return rec.Text, true
	}
	if rec.Content != "" {
		return rec.Content, true
	}
	if rec.Code != "" {
		return rec.Code, true
	}
	if rec.FIMPrefix != "" || rec.FIMMiddle != "" || rec.FIMSuffix != "" {
		return rec.RepoCtx + "\n" + rec.FIMPrefix + rec.FIMMiddle + rec.FIMSuffix, true
	}
	return "", true
}

type qualityVerdict uint8

const (
	qualityOK qualityVerdict = iota
	qualityShort
	qualityMinified
	qualityLowAlpha
	qualityGenerated
)

func classifyCorpusQuality(text string, cfg CorpusFilterConfig) qualityVerdict {
	trimmed := strings.TrimSpace(text)
	if len(trimmed) == 0 {
		return qualityShort
	}
	runeCount := utf8.RuneCountInString(trimmed)
	if runeCount < cfg.MinChars {
		return qualityShort
	}
	if runeCount > cfg.MaxChars {
		return qualityMinified
	}

	// Reject binary NUL bytes or excessive non-whitespace control characters.
	if strings.IndexByte(text, 0) >= 0 {
		return qualityLowAlpha
	}

	// Check maximum line length for minified JS/CSS/data blobs.
	if maxLineLenBytes(text) > cfg.MaxLineLen {
		return qualityMinified
	}

	// Check alphanumeric fraction and invalid control ratio.
	alnum := 0
	ctrl := 0
	total := 0
	for _, r := range trimmed {
		total++
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			alnum++
		} else if r == utf8.RuneError || (unicode.IsControl(r) && r != '\n' && r != '\r' && r != '\t') {
			ctrl++
		}
	}
	if total == 0 || float64(alnum)/float64(total) < cfg.MinAlphaFrac {
		return qualityLowAlpha
	}
	if float64(ctrl)/float64(total) > 0.05 {
		return qualityLowAlpha
	}

	if !cfg.KeepGenerated && hasAutoGeneratedHeader(text) {
		return qualityGenerated
	}
	return qualityOK
}

func maxLineLenBytes(s string) int {
	maxLen := 0
	start := 0
	for i := 0; i < len(s); i++ {
		if s[i] == '\n' {
			lineLen := i - start
			if lineLen > 0 && s[i-1] == '\r' {
				lineLen--
			}
			if lineLen > maxLen {
				maxLen = lineLen
			}
			start = i + 1
		}
	}
	tail := len(s) - start
	if tail > 0 && s[len(s)-1] == '\r' {
		tail--
	}
	if tail > maxLen {
		maxLen = tail
	}
	return maxLen
}

var autoGeneratedHeaderMarkers = []string{
	"// code generated",
	"# code generated",
	"do not edit",
	"do not modify",
	"auto-generated",
	"autogenerated",
	"automatically generated",
	"@generated",
	"generated by protoc",
	"generated by protobuf",
	"generated by mockgen",
	"generated by swagger",
	"generated by openapi",
	"generated by sqlc",
	"generated by gqlgen",
	"generated by ent",
	"this file was automatically generated",
	"this file is generated",
}

func hasAutoGeneratedHeader(text string) bool {
	// Inspect only the file header (first 1024 bytes / first 15 lines) so normal code
	// mentioning these strings inside tests or filters isn't falsely dropped.
	header := text
	if len(header) > 1024 {
		header = header[:1024]
	}
	lines := strings.SplitN(header, "\n", 16)
	if len(lines) > 15 {
		lines = lines[:15]
	}
	lowerHeader := strings.ToLower(strings.Join(lines, "\n"))
	for _, marker := range autoGeneratedHeaderMarkers {
		if strings.Contains(lowerHeader, marker) {
			return true
		}
	}
	return false
}

func canonicalExactHash(text string) [32]byte {
	norm := strings.ReplaceAll(text, "\r\n", "\n")
	norm = strings.TrimSpace(norm)
	return sha256.Sum256([]byte(norm))
}

// minHashLSH implements zero-dependency MinHash + banded LSH near-duplicate detection
// over whitespace-normalized character n-gram shingles.
type minHashLSH struct {
	numHashes   int
	numBands    int
	rowsPerBand int
	shingleSize int
	threshold   float64
	coeffA      []uint64
	coeffB      []uint64
	buckets     []map[uint64][]int
	sigs        [][]uint64
}

func newMinHashLSH(numHashes, numBands, shingleSize int, threshold float64) *minHashLSH {
	rows := numHashes / numBands
	coeffA := make([]uint64, numHashes)
	coeffB := make([]uint64, numHashes)
	// Deterministic SplitMix64 seed sequence for independent universal hash permutations.
	state := uint64(0x9e3779b97f4a7c15)
	nextU64 := func() uint64 {
		state += 0x9e3779b97f4a7c15
		z := state
		z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
		z = (z ^ (z >> 27)) * 0x94d049bb133111eb
		return z ^ (z >> 31)
	}
	for i := 0; i < numHashes; i++ {
		coeffA[i] = nextU64() | 1 // odd multiplier -> bijection mod 2^64
		coeffB[i] = nextU64()
	}

	buckets := make([]map[uint64][]int, numBands)
	for b := 0; b < numBands; b++ {
		buckets[b] = make(map[uint64][]int, 256)
	}

	return &minHashLSH{
		numHashes:   numHashes,
		numBands:    numBands,
		rowsPerBand: rows,
		shingleSize: shingleSize,
		threshold:   threshold,
		coeffA:      coeffA,
		coeffB:      coeffB,
		buckets:     buckets,
	}
}

// checkAndInsert computes the MinHash signature for text, checks LSH candidate buckets
// for any existing document with estimated Jaccard >= threshold, and inserts the signature
// only if it is NOT a near-duplicate. Returns true when text is a near-duplicate.
func (m *minHashLSH) checkAndInsert(text string) bool {
	sig := m.signature(text)
	bandKeys := make([]uint64, m.numBands)
	checked := make(map[int]struct{}, 8)

	for b := 0; b < m.numBands; b++ {
		key := m.bandKey(sig, b)
		bandKeys[b] = key
		for _, candID := range m.buckets[b][key] {
			if _, seen := checked[candID]; seen {
				continue
			}
			checked[candID] = struct{}{}
			if minHashSignatureSimilarity(sig, m.sigs[candID]) >= m.threshold {
				return true
			}
		}
	}

	docID := len(m.sigs)
	m.sigs = append(m.sigs, sig)
	for b := 0; b < m.numBands; b++ {
		key := bandKeys[b]
		m.buckets[b][key] = append(m.buckets[b][key], docID)
	}
	return false
}

func (m *minHashLSH) signature(text string) []uint64 {
	norm := normalizeForShingling(text)
	sig := make([]uint64, m.numHashes)
	for i := range sig {
		sig[i] = math.MaxUint64
	}

	n := len(norm)
	k := m.shingleSize
	if n == 0 {
		return sig
	}
	if n <= k {
		h := fnv1a64String(norm)
		m.updateSig(sig, h)
		return sig
	}

	// Deduplicate repeated shingles per document isn't strictly required for MinHash
	// (min over multiset equals min over set!), which makes streaming O(n) with zero allocations.
	for i := 0; i <= n-k; i++ {
		h := fnv1a64String(norm[i : i+k])
		m.updateSig(sig, h)
	}
	return sig
}

func (m *minHashLSH) updateSig(sig []uint64, shingleHash uint64) {
	for i := 0; i < m.numHashes; i++ {
		v := m.coeffA[i]*shingleHash + m.coeffB[i]
		v ^= v >> 30
		v *= 0xbf58476d1ce4e5b9
		v ^= v >> 27
		if v < sig[i] {
			sig[i] = v
		}
	}
}

func (m *minHashLSH) bandKey(sig []uint64, band int) uint64 {
	const (
		offset64 = uint64(14695981039346656037)
		prime64  = uint64(1099511628211)
	)
	h := offset64 ^ uint64(band)*0x9e3779b97f4a7c15
	start := band * m.rowsPerBand
	end := start + m.rowsPerBand
	for i := start; i < end; i++ {
		v := sig[i]
		for shift := 0; shift < 64; shift += 8 {
			h ^= (v >> shift) & 0xff
			h *= prime64
		}
	}
	return h
}

func minHashSignatureSimilarity(a, b []uint64) float64 {
	if len(a) == 0 || len(a) != len(b) {
		return 0
	}
	matches := 0
	for i := range a {
		if a[i] == b[i] {
			matches++
		}
	}
	return float64(matches) / float64(len(a))
}

func normalizeForShingling(text string) string {
	var b strings.Builder
	b.Grow(len(text))
	inSpace := true
	for i := 0; i < len(text); i++ {
		c := text[i]
		if c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v' {
			if !inSpace {
				b.WriteByte(' ')
				inSpace = true
			}
			continue
		}
		if c >= 'A' && c <= 'Z' {
			c += 'a' - 'A'
		}
		b.WriteByte(c)
		inSpace = false
	}
	out := b.String()
	return strings.TrimSuffix(out, " ")
}

func fnv1a64String(s string) uint64 {
	const (
		offset64 = uint64(14695981039346656037)
		prime64  = uint64(1099511628211)
	)
	h := offset64
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= prime64
	}
	// Final avalanche mix so short 5-byte shingles spread uniformly across 64 bits.
	h ^= h >> 33
	h *= 0xff51afd7ed558ccd
	h ^= h >> 33
	return h
}
