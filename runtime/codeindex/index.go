package codeindex

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/gob"
	"encoding/hex"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
	"unicode"

	"github.com/odvcencio/gotreesitter/grammars"
	eosruntime "m31labs.dev/eos/runtime"
	"m31labs.dev/turboquant"
)

const (
	codeIndexSchemaVersion = 1
	defaultCodeIndexTQSeed = int64(20261130)
	defaultMaxChunkChars   = 2000
	defaultRRFK            = 60.0
)

// CodeChunk represents one indexed symbol or file chunk with optional TurboQuant
// or float32 vector payload.
type CodeChunk struct {
	File      string
	Language  string
	Kind      string
	Symbol    string
	Signature string
	Docstring string
	StartLine int
	EndLine   int
	Text      string
	TQ        turboquant.IPQuantized
	VectorF32 []float32
}

// IndexedFile records a parsed file's content hash and chunks for incremental updates.
type IndexedFile struct {
	FileSHA256 string
	Chunks     []CodeChunk
}

// Index is a persisted incremental semantic+BM25 code index keyed by EmbeddingSpaceID.
type Index struct {
	Version          int
	EmbeddingSpaceID string
	ModelName        string
	Dim              int
	TQBits           int
	CreatedAtUTC     time.Time
	UpdatedAtUTC     time.Time
	Files            map[string]IndexedFile
}

// BuildOptions controls BuildOrLoadIndex.
type BuildOptions struct {
	Dir           string
	MaxFileBytes  int64
	TQBits        int  // 0 (f32), 4, 5 (default), or 8
	ForceRebuild  bool
	Langs         map[string]bool
	ExtraSkipDirs map[string]bool
}

// BuildStats reports incremental cache reuse vs re-embedded chunks.
type BuildStats struct {
	IndexPath        string `json:"index_path"`
	CacheHit         bool   `json:"cache_hit"`
	FilesScanned     int    `json:"files_scanned"`
	FilesReused      int    `json:"files_reused"`
	FilesReindexed   int    `json:"files_reindexed"`
	FilesRemoved     int    `json:"files_removed"`
	ChunksTotal      int    `json:"chunks_total"`
	ChunksEmbedded   int    `json:"chunks_embedded"`
	ElapsedSeconds   float64 `json:"elapsed_seconds"`
}

// SearchOptions configures (*Index).Search.
type SearchOptions struct {
	TopK        int
	Mode        string // "hybrid" (default), "dense", "bm25"
	Language    string // optional filter
	PathPrefix  string // optional prefix filter
	DocRole     string // internal metadata
	QueryRole   string // default "query"
}

// SearchResult describes one matching code symbol or chunk.
type SearchResult struct {
	Rank       int     `json:"rank"`
	File       string  `json:"file"`
	StartLine  int     `json:"start_line"`
	EndLine    int     `json:"end_line"`
	Language   string  `json:"language"`
	Kind       string  `json:"kind"`
	Symbol     string  `json:"symbol"`
	Signature  string  `json:"signature,omitempty"`
	Score      float64 `json:"score"`
	DenseScore float64 `json:"dense_score"`
	BM25Score  float64 `json:"bm25_score"`
	Snippet    string  `json:"snippet,omitempty"`
}

// DefaultIndexPath returns the incremental index path inside <dir>/.eos-index/.
func DefaultIndexPath(dir, embeddingSpaceID string, tqBits int) string {
	shortID := embeddingSpaceID
	if len(shortID) > 16 {
		shortID = shortID[:16]
	}
	if shortID == "" {
		shortID = "bm25"
	}
	return filepath.Join(dir, ".eos-index", fmt.Sprintf("%s-tq%d.gob", shortID, tqBits))
}

// DefaultSearchSkipDirs returns the default repository directories skipped during code search indexing.
func DefaultSearchSkipDirs() map[string]bool {
	return map[string]bool{
		"runs":     true,
		"tmp":      true,
		"bin":      true,
		"datasets": true,
	}
}

// BuildOrLoadIndex walks dir, reuses cached file embeddings whose SHA-256 matches,
// embeds only newly added or modified code symbols, and atomically persists the index.
func BuildOrLoadIndex(ctx context.Context, emb eosruntime.Embedder, opts BuildOptions) (*Index, BuildStats, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if emb == nil {
		return nil, BuildStats{}, fmt.Errorf("embedder is required")
	}
	absDir, err := filepath.Abs(strings.TrimSpace(opts.Dir))
	if err != nil {
		return nil, BuildStats{}, err
	}
	tqBits := opts.TQBits
	switch tqBits {
	case 0, 4, 5, 8:
	default:
		return nil, BuildStats{}, fmt.Errorf("unsupported turboquant bits %d (want 0, 4, 5, or 8)", tqBits)
	}
	start := time.Now()
	id := emb.Identity()
	idxPath := DefaultIndexPath(absDir, id.EmbeddingSpaceID, tqBits)

	var idx *Index
	cacheLoaded := false
	if !opts.ForceRebuild {
		if loaded, loadErr := LoadIndexFile(idxPath); loadErr == nil {
			if loaded.Version == codeIndexSchemaVersion &&
				loaded.EmbeddingSpaceID == id.EmbeddingSpaceID &&
				loaded.Dim == id.Dim &&
				loaded.TQBits == tqBits {
				idx = loaded
				cacheLoaded = true
			}
		}
	}
	if idx == nil {
		idx = &Index{
			Version:          codeIndexSchemaVersion,
			EmbeddingSpaceID: id.EmbeddingSpaceID,
			ModelName:        id.ModelName,
			Dim:              id.Dim,
			TQBits:           tqBits,
			CreatedAtUTC:     time.Now().UTC(),
			Files:            map[string]IndexedFile{},
		}
	}

	skipDirs := DefaultSearchSkipDirs()
	for k, v := range opts.ExtraSkipDirs {
		skipDirs[k] = v
	}

	maxBytes := opts.MaxFileBytes
	if maxBytes <= 0 {
		maxBytes = 512 * 1024
	}
	candidates, err := WalkRepoFiles(ctx, []string{absDir}, maxBytes, skipDirs)
	if err != nil {
		return nil, BuildStats{}, err
	}

	stats := BuildStats{
		IndexPath: idxPath,
		CacheHit:  cacheLoaded,
	}

	seenRel := make(map[string]bool, len(candidates))
	type pendingChunkRef struct {
		relPath string
		chunk   CodeChunk
		text    string
	}
	var pending []pendingChunkRef
	pendingFileSHA := map[string]string{}
	parsedEmptyFiles := map[string]bool{}

	for _, cand := range candidates {
		if err := ctx.Err(); err != nil {
			return nil, BuildStats{}, err
		}
		src, err := os.ReadFile(cand.AbsPath)
		if err != nil || len(src) == 0 || IsGeneratedSource(cand.AbsPath, src) {
			continue
		}
		entry := DetectLanguage(cand.AbsPath, src)
		if entry == nil {
			continue
		}
		langName := NormalizeLangName(entry.Name)
		if len(opts.Langs) > 0 && !opts.Langs[langName] && !opts.Langs[entry.Name] {
			continue
		}

		stats.FilesScanned++
		seenRel[cand.RelPath] = true
		sum := sha256.Sum256(src)
		fileSHA := hex.EncodeToString(sum[:])

		if existing, ok := idx.Files[cand.RelPath]; ok && existing.FileSHA256 == fileSHA {
			stats.FilesReused++
			continue
		}

		stats.FilesReindexed++
		chunks := extractSourceChunks(cand.RelPath, langName, entry, src)
		pendingFileSHA[cand.RelPath] = fileSHA
		if len(chunks) == 0 {
			parsedEmptyFiles[cand.RelPath] = true
			continue
		}
		for _, ch := range chunks {
			pending = append(pending, pendingChunkRef{
				relPath: cand.RelPath,
				chunk:   ch.chunk,
				text:    ch.embedText,
			})
		}
	}

	for rel := range idx.Files {
		if !seenRel[rel] {
			delete(idx.Files, rel)
			stats.FilesRemoved++
		}
	}

	if len(pending) > 0 {
		texts := make([]string, len(pending))
		for i := range pending {
			texts[i] = pending[i].text
		}
		docRole := eosruntime.EmbeddingRoleRaw
		if id.DocumentPrefix != "" {
			docRole = eosruntime.EmbeddingRoleDocument
		}
		vecs, err := emb.EmbedBatch(ctx, docRole, texts)
		if err != nil {
			return nil, BuildStats{}, fmt.Errorf("embed %d code chunks: %w", len(texts), err)
		}
		var q *turboquant.IPQuantizer
		if tqBits > 0 {
			q = turboquant.NewIPWithSeed(id.Dim, tqBits, defaultCodeIndexTQSeed)
		}

		perFile := map[string][]CodeChunk{}
		for i, ref := range pending {
			ch := ref.chunk
			if q != nil {
				ch.TQ = q.Quantize(vecs[i])
			} else {
				ch.VectorF32 = append([]float32(nil), vecs[i]...)
			}
			perFile[ref.relPath] = append(perFile[ref.relPath], ch)
		}
		for rel, sha := range pendingFileSHA {
			idx.Files[rel] = IndexedFile{
				FileSHA256: sha,
				Chunks:     perFile[rel],
			}
		}
		stats.ChunksEmbedded = len(pending)
	} else {
		for rel, sha := range pendingFileSHA {
			if parsedEmptyFiles[rel] {
				idx.Files[rel] = IndexedFile{FileSHA256: sha}
			}
		}
	}

	for _, f := range idx.Files {
		stats.ChunksTotal += len(f.Chunks)
	}

	if stats.FilesReindexed > 0 || stats.FilesRemoved > 0 || !cacheLoaded {
		idx.UpdatedAtUTC = time.Now().UTC()
		if err := SaveIndexFile(idxPath, idx); err != nil {
			return nil, BuildStats{}, err
		}
	}
	stats.ElapsedSeconds = time.Since(start).Seconds()
	return idx, stats, nil
}

type extractedChunkWithText struct {
	chunk     CodeChunk
	embedText string
}

// ExtractFileCodeChunks parses one source file and returns structured CodeChunk
// entries (using Go's stdlib go/parser for Go files and gotreesitter for others).
func ExtractFileCodeChunks(relPath, langName string, langEntry *grammars.LangEntry, src []byte) []CodeChunk {
	extracted := extractSourceChunks(relPath, langName, langEntry, src)
	if len(extracted) == 0 {
		return nil
	}
	chunks := make([]CodeChunk, len(extracted))
	for i := range extracted {
		chunks[i] = extracted[i].chunk
	}
	return chunks
}

func extractSourceChunks(relPath, langName string, langEntry *grammars.LangEntry, src []byte) []extractedChunkWithText {
	if langEntry == nil && NormalizeLangName(langName) != "go" {
		return nil
	}
	var syms FileSymbols
	if NormalizeLangName(langName) == "go" {
		if goSyms, ok := ExtractGoFileSymbols("", relPath, src); ok {
			syms = goSyms
		}
	} else {
		bt, err := ParseWithEntry(src, langEntry)
		if err == nil && bt != nil {
			defer bt.Release()
			if !HasSyntaxError(bt.RootNode()) {
				syms = ExtractFileSymbols("", relPath, langName, bt, nil)
			}
		}
	}

	var out []extractedChunkWithText
	for _, fn := range syms.Functions {
		snippet := strings.TrimSpace(fn.FullText)
		if len(snippet) > defaultMaxChunkChars {
			snippet = snippet[:defaultMaxChunkChars]
		}
		embedText := fmt.Sprintf("%s %s %s %s\n%s\n%s", langName, relPath, fn.Kind, fn.Name, fn.Docstring, snippet)
		out = append(out, extractedChunkWithText{
			chunk: CodeChunk{
				File:      relPath,
				Language:  langName,
				Kind:      fn.Kind,
				Symbol:    fn.Name,
				Signature: fn.Signature,
				Docstring: fn.Docstring,
				StartLine: fn.StartLine,
				EndLine:   fn.EndLine,
				Text:      snippet,
			},
			embedText: embedText,
		})
	}
	for _, tp := range syms.Types {
		snippet := strings.TrimSpace(tp.FullText)
		if len(snippet) > defaultMaxChunkChars {
			snippet = snippet[:defaultMaxChunkChars]
		}
		embedText := fmt.Sprintf("%s %s %s %s\n%s", langName, relPath, tp.Kind, tp.Name, snippet)
		out = append(out, extractedChunkWithText{
			chunk: CodeChunk{
				File:      relPath,
				Language:  langName,
				Kind:      tp.Kind,
				Symbol:    tp.Name,
				Signature: tp.Signature,
				StartLine: tp.StartLine,
				EndLine:   tp.EndLine,
				Text:      snippet,
			},
			embedText: embedText,
		})
	}
	if len(out) == 0 && len(src) > 0 {
		// Fallback file chunk for files with top-level statements or syntax unsupported by AST symbol walk.
		raw := strings.TrimSpace(string(src))
		if len(raw) > defaultMaxChunkChars {
			raw = raw[:defaultMaxChunkChars]
		}
		if raw != "" {
			lines := 1 + bytes.Count(src, []byte{'\n'})
			out = append(out, extractedChunkWithText{
				chunk: CodeChunk{
					File:      relPath,
					Language:  langName,
					Kind:      "file",
					Symbol:    filepath.Base(relPath),
					StartLine: 1,
					EndLine:   lines,
					Text:      raw,
				},
				embedText: fmt.Sprintf("%s %s\n%s", langName, relPath, raw),
			})
		}
	}
	return out
}

// SaveIndexFile atomically persists idx using encoding/gob.
func SaveIndexFile(path string, idx *Index) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp := fmt.Sprintf("%s.tmp.%d", path, time.Now().UnixNano())
	f, err := os.OpenFile(tmp, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return err
	}
	enc := gob.NewEncoder(f)
	encodeErr := enc.Encode(idx)
	closeErr := f.Close()
	if encodeErr != nil {
		_ = os.Remove(tmp)
		return encodeErr
	}
	if closeErr != nil {
		_ = os.Remove(tmp)
		return closeErr
	}
	return os.Rename(tmp, path)
}

// LoadIndexFile loads a persisted gob code index.
func LoadIndexFile(path string) (*Index, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var idx Index
	if err := gob.NewDecoder(f).Decode(&idx); err != nil {
		return nil, err
	}
	if idx.Files == nil {
		idx.Files = map[string]IndexedFile{}
	}
	return &idx, nil
}

// Search queries the index in hybrid (RRF), dense, or bm25 mode.
func (idx *Index) Search(ctx context.Context, emb eosruntime.Embedder, query string, opts SearchOptions) ([]SearchResult, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	query = strings.TrimSpace(query)
	if query == "" {
		return nil, fmt.Errorf("search query must not be empty")
	}
	mode := strings.ToLower(strings.TrimSpace(opts.Mode))
	if mode == "" {
		mode = "hybrid"
	}
	switch mode {
	case "hybrid", "dense", "bm25":
	default:
		return nil, fmt.Errorf("unsupported search mode %q; want hybrid, dense, or bm25", opts.Mode)
	}
	topK := opts.TopK
	if topK <= 0 {
		topK = 10
	}

	// Collect filtered chunks in deterministic sorted order.
	var fileKeys []string
	for rel := range idx.Files {
		if opts.PathPrefix != "" && !strings.HasPrefix(rel, opts.PathPrefix) {
			continue
		}
		fileKeys = append(fileKeys, rel)
	}
	sort.Strings(fileKeys)

	var chunks []CodeChunk
	for _, rel := range fileKeys {
		for _, ch := range idx.Files[rel].Chunks {
			if opts.Language != "" && !strings.EqualFold(ch.Language, opts.Language) {
				continue
			}
			chunks = append(chunks, ch)
		}
	}
	if len(chunks) == 0 {
		return nil, nil
	}

	denseScores := make([]float64, len(chunks))
	if mode == "hybrid" || mode == "dense" {
		if emb == nil {
			return nil, fmt.Errorf("embedder is required for %s search", mode)
		}
		role := opts.QueryRole
		if role == "" {
			if emb.Identity().QueryPrefix != "" {
				role = eosruntime.EmbeddingRoleQuery
			} else {
				role = eosruntime.EmbeddingRoleRaw
			}
		}
		qVec, err := emb.Embed(ctx, role, query)
		if err != nil {
			return nil, fmt.Errorf("embed search query: %w", err)
		}
		if idx.TQBits > 0 {
			quant := turboquant.NewIPWithSeed(idx.Dim, idx.TQBits, defaultCodeIndexTQSeed)
			pq := quant.PrepareQuery(qVec)
			for i := range chunks {
				denseScores[i] = float64(quant.InnerProductPrepared(chunks[i].TQ, pq))
			}
		} else {
			for i := range chunks {
				denseScores[i] = dotFloat32(qVec, chunks[i].VectorF32)
			}
		}
	}

	bm25Scores := make([]float64, len(chunks))
	if mode == "hybrid" || mode == "bm25" {
		bm25Scores = scoreCodeBM25(chunks, query)
	}

	finalScores := make([]float64, len(chunks))
	switch mode {
	case "dense":
		copy(finalScores, denseScores)
	case "bm25":
		copy(finalScores, bm25Scores)
	case "hybrid":
		denseOrder := sortedIndicesDesc(denseScores)
		bm25Order := sortedIndicesDesc(bm25Scores)
		for rank, i := range denseOrder {
			finalScores[i] += 1.0 / (defaultRRFK + float64(rank+1))
		}
		for rank, i := range bm25Order {
			if bm25Scores[i] > 0 {
				finalScores[i] += 1.0 / (defaultRRFK + float64(rank+1))
			}
		}
	}

	order := sortedIndicesDesc(finalScores)
	if topK > len(order) {
		topK = len(order)
	}
	results := make([]SearchResult, topK)
	for r := 0; r < topK; r++ {
		i := order[r]
		ch := chunks[i]
		snippet := ch.Text
		if len(snippet) > 300 {
			snippet = snippet[:300] + "..."
		}
		results[r] = SearchResult{
			Rank:       r + 1,
			File:       ch.File,
			StartLine:  ch.StartLine,
			EndLine:    ch.EndLine,
			Language:   ch.Language,
			Kind:       ch.Kind,
			Symbol:     ch.Symbol,
			Signature:  ch.Signature,
			Score:      finalScores[i],
			DenseScore: denseScores[i],
			BM25Score:  bm25Scores[i],
			Snippet:    snippet,
		}
	}
	return results, nil
}

func dotFloat32(a, b []float32) float64 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	var sum float64
	for i := 0; i < n; i++ {
		sum += float64(a[i]) * float64(b[i])
	}
	return sum
}

func sortedIndicesDesc(scores []float64) []int {
	order := make([]int, len(scores))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(i, j int) bool {
		return scores[order[i]] > scores[order[j]]
	})
	return order
}

func tokenizeCodeText(s string) []string {
	var tokens []string
	var cur []rune
	flush := func() {
		if len(cur) > 0 {
			tokens = append(tokens, strings.ToLower(string(cur)))
			cur = cur[:0]
		}
	}
	for _, r := range s {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			if unicode.IsUpper(r) && len(cur) > 0 && unicode.IsLower(cur[len(cur)-1]) {
				flush()
			}
			cur = append(cur, r)
		} else {
			flush()
		}
	}
	flush()
	return tokens
}

func scoreCodeBM25(chunks []CodeChunk, query string) []float64 {
	qToks := tokenizeCodeText(query)
	scores := make([]float64, len(chunks))
	if len(qToks) == 0 || len(chunks) == 0 {
		return scores
	}
	docTF := make([]map[string]int, len(chunks))
	docLen := make([]int, len(chunks))
	df := map[string]int{}
	totalLen := 0
	for i, ch := range chunks {
		toks := tokenizeCodeText(ch.Symbol + " " + ch.Signature + " " + ch.File + " " + ch.Text)
		tf := make(map[string]int, len(toks))
		for _, tok := range toks {
			tf[tok]++
		}
		docTF[i] = tf
		docLen[i] = len(toks)
		totalLen += len(toks)
		for tok := range tf {
			df[tok]++
		}
	}
	avgLen := float64(totalLen) / float64(len(chunks))
	if avgLen <= 0 {
		avgLen = 1
	}
	const k1 = 1.5
	const b = 0.75
	nDocs := float64(len(chunks))
	qSet := map[string]struct{}{}
	for _, qt := range qToks {
		qSet[qt] = struct{}{}
	}
	for qt := range qSet {
		docFreq := df[qt]
		if docFreq == 0 {
			continue
		}
		idf := math.Log(1.0 + (nDocs-float64(docFreq)+0.5)/(float64(docFreq)+0.5))
		for i := range chunks {
			tf := float64(docTF[i][qt])
			if tf == 0 {
				continue
			}
			denom := tf + k1*(1.0-b+b*(float64(docLen[i])/avgLen))
			scores[i] += idf * (tf * (k1 + 1.0)) / denom
		}
	}
	return scores
}
