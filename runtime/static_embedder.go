package eosruntime

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"unicode"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
	mll "m31labs.dev/mll"
)

const (
	// StaticEmbedderVersion identifies the serialized static / Model2Vec-style embedder schema.
	StaticEmbedderVersion = "manta/static-embedder/v0alpha1"

	staticEmbedderTokenTableName   = "token_embeddings"
	staticEmbedderTokenWeightsName = "token_weights"
	staticEmbedderProjectionName   = "projection"
)

var tagXSTE = [4]byte{'X', 'S', 'T', 'E'}

// StaticEmbedderConfig configures a deterministic static token-table embedder
// compatible with Model2Vec-style vocab embeddings, optional per-token weights,
// optional linear projection, and Matryoshka prefix truncation.
type StaticEmbedderConfig struct {
	Version          string                     `json:"version"`
	ModelName        string                     `json:"model_name,omitempty"`
	VocabSize        int                        `json:"vocab_size"`
	TokenDim         int                        `json:"token_dim"`
	ProjDim          int                        `json:"proj_dim,omitempty"`
	OutputDim        int                        `json:"output_dim,omitempty"`
	Pooling          string                     `json:"pooling,omitempty"`
	WeightDType      string                     `json:"weight_dtype,omitempty"`
	DisableNormalize bool                       `json:"disable_normalize,omitempty"`
	TokenizerConfig  HFWordPieceTokenizerConfig `json:"tokenizer_config"`
}

func (c StaticEmbedderConfig) normalized() (StaticEmbedderConfig, error) {
	out := c
	if out.Version == "" {
		out.Version = StaticEmbedderVersion
	}
	if out.Version != StaticEmbedderVersion {
		return StaticEmbedderConfig{}, fmt.Errorf("static embedder version %q is not supported, want %q", out.Version, StaticEmbedderVersion)
	}
	if out.VocabSize <= 0 {
		return StaticEmbedderConfig{}, fmt.Errorf("static embedder vocab_size must be positive, got %d", out.VocabSize)
	}
	if out.TokenDim <= 0 {
		return StaticEmbedderConfig{}, fmt.Errorf("static embedder token_dim must be positive, got %d", out.TokenDim)
	}
	if out.ProjDim < 0 {
		return StaticEmbedderConfig{}, fmt.Errorf("static embedder proj_dim must be non-negative, got %d", out.ProjDim)
	}
	maxDim := out.TokenDim
	if out.ProjDim > 0 {
		maxDim = out.ProjDim
	}
	if out.OutputDim < 0 {
		return StaticEmbedderConfig{}, fmt.Errorf("static embedder output_dim must be non-negative, got %d", out.OutputDim)
	}
	if out.OutputDim > maxDim {
		return StaticEmbedderConfig{}, fmt.Errorf("static embedder output_dim %d exceeds embedding dim %d", out.OutputDim, maxDim)
	}
	switch strings.ToLower(strings.TrimSpace(out.Pooling)) {
	case "", "mean":
		out.Pooling = "mean"
	case "sum":
		out.Pooling = "sum"
	default:
		return StaticEmbedderConfig{}, fmt.Errorf("static embedder unsupported pooling %q; want mean or sum", out.Pooling)
	}
	weightDType, err := normalizePretrainedBERTWeightDType(out.WeightDType)
	if err != nil {
		return StaticEmbedderConfig{}, fmt.Errorf("static embedder: %w", err)
	}
	out.WeightDType = weightDType
	if out.TokenizerConfig.ContinuationPrefix == "" {
		out.TokenizerConfig.ContinuationPrefix = "##"
	}
	if out.TokenizerConfig.MaxInputCharsPerWord <= 0 {
		out.TokenizerConfig.MaxInputCharsPerWord = defaultWordPieceMaxInputCharsPerWord
	}
	return out, nil
}

// Validate checks the static embedder configuration contract.
func (c StaticEmbedderConfig) Validate() error {
	_, err := c.normalized()
	return err
}

// StaticEmbedder executes deterministic pure-Go static token-table embeddings
// and supports sealing/loading from a single .mll container.
type StaticEmbedder struct {
	config          StaticEmbedderConfig
	vocab           []string
	tokenToID       map[string]int32
	unkID           int32
	hasUnk          bool
	byteLevelBPE    bool
	byteToUnicode   [256]rune
	tokenEmbeddings *backend.Tensor
	tokenWeights    *backend.Tensor
	projection      *backend.Tensor
}

type staticEmbedderMLLSection struct {
	Version            string               `json:"version"`
	Config             StaticEmbedderConfig `json:"config"`
	Vocab              []string             `json:"vocab"`
	LogicalTensorDType map[string]string    `json:"logical_tensor_dtypes,omitempty"`
	TensorScales       map[string]float32   `json:"tensor_scales,omitempty"`
}

// NewStaticEmbedder constructs and validates a deterministic StaticEmbedder.
func NewStaticEmbedder(
	cfg StaticEmbedderConfig,
	vocab []string,
	tokenEmbeddings *backend.Tensor,
	tokenWeights *backend.Tensor,
	projection *backend.Tensor,
) (*StaticEmbedder, error) {
	if cfg.WeightDType == "" && tokenEmbeddings != nil && (tokenEmbeddings.DType == "q8" || tokenEmbeddings.DType == "q4") {
		cfg.WeightDType = tokenEmbeddings.DType
	}
	normCfg, err := cfg.normalized()
	if err != nil {
		return nil, err
	}
	if len(vocab) != normCfg.VocabSize {
		return nil, fmt.Errorf("static embedder vocab length %d does not match vocab_size %d", len(vocab), normCfg.VocabSize)
	}
	tokenToID := make(map[string]int32, len(vocab))
	for i, tok := range vocab {
		if tok == "" {
			return nil, fmt.Errorf("static embedder vocab token %d is empty", i)
		}
		if _, exists := tokenToID[tok]; exists {
			return nil, fmt.Errorf("static embedder duplicate vocab token %q", tok)
		}
		tokenToID[tok] = int32(i)
	}

	if tokenEmbeddings == nil {
		return nil, fmt.Errorf("static embedder token_embeddings is required")
	}
	if len(tokenEmbeddings.Shape) != 2 || tokenEmbeddings.Shape[0] != normCfg.VocabSize || tokenEmbeddings.Shape[1] != normCfg.TokenDim {
		return nil, fmt.Errorf("static embedder token_embeddings shape %v, want [%d,%d]", tokenEmbeddings.Shape, normCfg.VocabSize, normCfg.TokenDim)
	}
	if tokenEmbeddings.Elements() != len(tokenEmbeddings.F32) {
		return nil, fmt.Errorf("static embedder token_embeddings backing length %d does not match shape %v", len(tokenEmbeddings.F32), tokenEmbeddings.Shape)
	}
	tableClone, err := prepareStaticEmbedderMatrix(tokenEmbeddings, normCfg.WeightDType, "token_embeddings")
	if err != nil {
		return nil, err
	}

	var weightsClone *backend.Tensor
	if tokenWeights != nil {
		if tokenWeights.DType != "f32" {
			return nil, fmt.Errorf("static embedder token_weights dtype %q is not f32", tokenWeights.DType)
		}
		if len(tokenWeights.Shape) != 1 || tokenWeights.Shape[0] != normCfg.VocabSize || len(tokenWeights.F32) != normCfg.VocabSize {
			return nil, fmt.Errorf("static embedder token_weights shape %v/len %d, want [%d]", tokenWeights.Shape, len(tokenWeights.F32), normCfg.VocabSize)
		}
		weightsClone = tokenWeights.Clone()
	}

	var projClone *backend.Tensor
	if projection != nil {
		if len(projection.Shape) != 2 || projection.Shape[0] != normCfg.TokenDim {
			return nil, fmt.Errorf("static embedder projection shape %v must be [%d, E]", projection.Shape, normCfg.TokenDim)
		}
		if normCfg.ProjDim == 0 {
			normCfg.ProjDim = projection.Shape[1]
		} else if projection.Shape[1] != normCfg.ProjDim {
			return nil, fmt.Errorf("static embedder projection shape %v, want [%d,%d]", projection.Shape, normCfg.TokenDim, normCfg.ProjDim)
		}
		if projection.Shape[1] <= 0 || projection.Elements() != len(projection.F32) {
			return nil, fmt.Errorf("static embedder projection backing length %d does not match shape %v", len(projection.F32), projection.Shape)
		}
		if normCfg.OutputDim > normCfg.ProjDim {
			return nil, fmt.Errorf("static embedder output_dim %d exceeds proj_dim %d", normCfg.OutputDim, normCfg.ProjDim)
		}
		projClone, err = prepareStaticEmbedderMatrix(projection, projection.DType, "projection")
		if err != nil {
			return nil, err
		}
	} else if normCfg.ProjDim > 0 {
		return nil, fmt.Errorf("static embedder proj_dim=%d specified without projection tensor", normCfg.ProjDim)
	}

	var unkID int32
	var hasUnk bool
	for _, candidate := range []string{normCfg.TokenizerConfig.UnknownToken, "[UNK]", "<unk>", "<|unk|>"} {
		if candidate == "" {
			continue
		}
		if id, ok := tokenToID[candidate]; ok {
			unkID = id
			hasUnk = true
			break
		}
	}

	byteLevelBPE := detectStaticByteLevelBPEVocab(vocab, normCfg.TokenizerConfig.ContinuationPrefix)
	var b2u [256]rune
	if byteLevelBPE {
		b2u, _ = buildGPT2ByteToUnicode()
	}

	return &StaticEmbedder{
		config:          normCfg,
		vocab:           append([]string(nil), vocab...),
		tokenToID:       tokenToID,
		unkID:           unkID,
		hasUnk:          hasUnk,
		byteLevelBPE:    byteLevelBPE,
		byteToUnicode:   b2u,
		tokenEmbeddings: tableClone,
		tokenWeights:    weightsClone,
		projection:      projClone,
	}, nil
}

func detectStaticByteLevelBPEVocab(vocab []string, contPrefix string) bool {
	const byteLevelSpace = "\u0120" // 'Ġ'
	var gWordCount int
	var wpContCount int
	for _, tok := range vocab {
		if strings.HasPrefix(tok, byteLevelSpace) && len(tok) > len(byteLevelSpace) {
			gWordCount++
		}
		if contPrefix != "" && strings.HasPrefix(tok, contPrefix) && len(tok) > len(contPrefix) {
			wpContCount++
		}
	}
	return gWordCount > 0 && gWordCount > wpContCount
}

// IsByteLevelBPE reports whether the StaticEmbedder auto-detected a GPT-2/Qwen
// ByteLevel BPE ('Ġ'-prefixed) vocabulary.
func (s *StaticEmbedder) IsByteLevelBPE() bool {
	return s != nil && s.byteLevelBPE
}

func prepareStaticEmbedderMatrix(t *backend.Tensor, targetDType, label string) (*backend.Tensor, error) {
	switch t.DType {
	case "f32", "q8", "q4":
	default:
		return nil, fmt.Errorf("static embedder %s dtype %q is unsupported (want f32, q8, or q4)", label, t.DType)
	}
	values := append([]float32(nil), t.F32...)
	effective := targetDType
	if effective == "" {
		effective = t.DType
	}
	switch effective {
	case "f32":
		return backend.NewTensorF32(t.Shape, values), nil
	case "q8":
		fakeQuantizeDataInPlace(values, 8)
		return backend.NewTensorQ8(t.Shape, values), nil
	case "q4":
		fakeQuantizeDataInPlace(values, 4)
		return backend.NewTensorQ4(t.Shape, values), nil
	default:
		return nil, fmt.Errorf("static embedder %s target dtype %q is unsupported", label, effective)
	}
}

// Config returns a copy of the embedder configuration.
func (s *StaticEmbedder) Config() StaticEmbedderConfig {
	if s == nil {
		return StaticEmbedderConfig{}
	}
	return s.config
}

// OutputDim returns the configured embedding output dimension.
func (s *StaticEmbedder) OutputDim() int {
	if s == nil {
		return 0
	}
	if s.config.OutputDim > 0 {
		return s.config.OutputDim
	}
	if s.config.ProjDim > 0 {
		return s.config.ProjDim
	}
	return s.config.TokenDim
}

func (s *StaticEmbedder) maxOutputDim() int {
	if s.config.ProjDim > 0 {
		return s.config.ProjDim
	}
	return s.config.TokenDim
}

// WithOutputDim returns a shallow view of the embedder truncated to the given
// Matryoshka output prefix dimension (1 <= dim <= maxOutputDim).
func (s *StaticEmbedder) WithOutputDim(dim int) (*StaticEmbedder, error) {
	if s == nil {
		return nil, fmt.Errorf("nil static embedder")
	}
	if dim <= 0 || dim > s.maxOutputDim() {
		return nil, fmt.Errorf("static embedder output_dim %d outside [1,%d]", dim, s.maxOutputDim())
	}
	cp := *s
	cp.config.OutputDim = dim
	return &cp, nil
}

// WeightFile returns a WeightFile containing the embedder's tensors.
func (s *StaticEmbedder) WeightFile() WeightFile {
	if s == nil {
		return WeightFile{}
	}
	weights := map[string]*backend.Tensor{
		staticEmbedderTokenTableName: s.tokenEmbeddings.Clone(),
	}
	if s.tokenWeights != nil {
		weights[staticEmbedderTokenWeightsName] = s.tokenWeights.Clone()
	}
	if s.projection != nil {
		weights[staticEmbedderProjectionName] = s.projection.Clone()
	}
	return NewWeightFile(weights)
}

// Tokenize converts raw UTF-8 text into vocabulary token IDs, automatically
// using ByteLevel BPE ('Ġ' word-initial space mapping + subword segmentation)
// for GPT-2/Qwen-style vocabularies and WordPiece normalization/segmentation
// for BERT-style vocabularies.
func (s *StaticEmbedder) Tokenize(text string) []int32 {
	if s == nil || text == "" {
		return nil
	}
	if s.byteLevelBPE {
		return s.tokenizeByteLevelBPE(text)
	}
	basic := basicWordPieceTokens(text, s.config.TokenizerConfig)
	if len(basic) == 0 {
		return nil
	}
	ids := make([]int32, 0, len(basic))
	for _, word := range basic {
		if id, ok := s.tokenToID[word]; ok {
			ids = append(ids, id)
			continue
		}
		if len([]rune(word)) > s.config.TokenizerConfig.MaxInputCharsPerWord {
			if s.hasUnk {
				ids = append(ids, s.unkID)
			}
			continue
		}
		runes := []rune(word)
		matchedAll := true
		wordIDs := make([]int32, 0, 2)
		for start := 0; start < len(runes); {
			end := len(runes)
			var matchedID int32
			var found bool
			for start < end {
				sub := string(runes[start:end])
				if start > 0 {
					sub = s.config.TokenizerConfig.ContinuationPrefix + sub
				}
				if id, ok := s.tokenToID[sub]; ok {
					matchedID = id
					found = true
					break
				}
				end--
			}
			if !found {
				matchedAll = false
				break
			}
			wordIDs = append(wordIDs, matchedID)
			start = end
		}
		if matchedAll {
			ids = append(ids, wordIDs...)
		} else if s.hasUnk {
			ids = append(ids, s.unkID)
		}
	}
	return ids
}

func (s *StaticEmbedder) tokenizeByteLevelBPE(text string) []int32 {
	if strings.TrimSpace(text) == "" {
		return nil
	}
	pieces := pretokenizeByteLevel(text)
	if len(pieces) == 0 {
		return nil
	}
	ids := make([]int32, 0, len(pieces))
	for _, piece := range pieces {
		if piece == "" {
			continue
		}
		pureSpace := isAllUnicodeSpace(piece)
		bpeStr := encodeStaticByteLevelPiece(piece, &s.byteToUnicode)

		// Fast path 1: exact whole-piece match (e.g. "func", "Ġworld", "(").
		if id, ok := s.tokenToID[bpeStr]; ok {
			ids = append(ids, id)
			continue
		}
		// Fast path 2: word-initial piece at position 0 (without leading space)
		// whose 'Ġ'-prefixed form exists as a single whole-word token in vocab,
		// avoiding unnecessary fragmentation of the first word in a query/doc.
		if !pureSpace && !strings.HasPrefix(bpeStr, "\u0120") {
			if id, ok := s.tokenToID["\u0120"+bpeStr]; ok {
				ids = append(ids, id)
				continue
			}
		}

		if pureSpace {
			if segIDs, ok := s.greedySegmentByteLevelBPE(bpeStr); ok {
				ids = append(ids, segIDs...)
			}
			continue
		}

		if segIDs, ok := s.segmentByteLevelWithFallbacks(piece, bpeStr); ok {
			ids = append(ids, segIDs...)
		} else if s.hasUnk {
			ids = append(ids, s.unkID)
		}
	}
	return ids
}

func (s *StaticEmbedder) segmentByteLevelWithFallbacks(rawPiece, bpeStr string) ([]int32, bool) {
	if segIDs, ok := s.greedySegmentByteLevelBPE(bpeStr); ok {
		return segIDs, true
	}
	if !strings.HasPrefix(bpeStr, "\u0120") {
		if segIDs, ok := s.greedySegmentByteLevelBPE("\u0120" + bpeStr); ok {
			return segIDs, true
		}
	}
	if s.config.TokenizerConfig.DoLowerCase {
		lowerPiece := strings.ToLower(rawPiece)
		if lowerPiece != rawPiece {
			lowerBPE := encodeStaticByteLevelPiece(lowerPiece, &s.byteToUnicode)
			if id, ok := s.tokenToID[lowerBPE]; ok {
				return []int32{id}, true
			}
			if !strings.HasPrefix(lowerBPE, "\u0120") {
				if id, ok := s.tokenToID["\u0120"+lowerBPE]; ok {
					return []int32{id}, true
				}
			}
			if segIDs, ok := s.greedySegmentByteLevelBPE(lowerBPE); ok {
				return segIDs, true
			}
			if !strings.HasPrefix(lowerBPE, "\u0120") {
				if segIDs, ok := s.greedySegmentByteLevelBPE("\u0120" + lowerBPE); ok {
					return segIDs, true
				}
			}
		}
	}
	return nil, false
}

func (s *StaticEmbedder) greedySegmentByteLevelBPE(bpeStr string) ([]int32, bool) {
	runes := []rune(bpeStr)
	maxChars := max(s.config.TokenizerConfig.MaxInputCharsPerWord, 256)
	if len(runes) > maxChars {
		return nil, false
	}
	out := make([]int32, 0, 2)
	for start := 0; start < len(runes); {
		var matchedID int32
		found := false
		for end := len(runes); end > start; end-- {
			if id, ok := s.tokenToID[string(runes[start:end])]; ok {
				matchedID = id
				found = true
				out = append(out, matchedID)
				start = end
				break
			}
		}
		if !found {
			return nil, false
		}
	}
	return out, true
}

func encodeStaticByteLevelPiece(piece string, b2u *[256]rune) string {
	var b strings.Builder
	b.Grow(len(piece) * 2)
	for i := 0; i < len(piece); i++ {
		b.WriteRune(b2u[piece[i]])
	}
	return b.String()
}

func isAllUnicodeSpace(s string) bool {
	for _, r := range s {
		if !unicode.IsSpace(r) {
			return false
		}
	}
	return s != ""
}

// EmbedTokens computes the deterministic static embedding for a token ID sequence
// using the configured output dimension.
func (s *StaticEmbedder) EmbedTokens(tokenIDs []int32) ([]float32, error) {
	if s == nil {
		return nil, fmt.Errorf("nil static embedder")
	}
	return s.EmbedTokensWithDim(tokenIDs, s.OutputDim())
}

// EmbedTokensWithDim computes the deterministic static embedding for a token ID
// sequence truncated to outputDim (Matryoshka prefix slicing) before L2 norm.
// All arithmetic uses explicit float32(...) rounding boundaries so amd64,
// arm64, and wasm produce identical IEEE-754 results.
func (s *StaticEmbedder) EmbedTokensWithDim(tokenIDs []int32, outputDim int) ([]float32, error) {
	if s == nil {
		return nil, fmt.Errorf("nil static embedder")
	}
	if outputDim == 0 {
		outputDim = s.OutputDim()
	}
	if outputDim <= 0 || outputDim > s.maxOutputDim() {
		return nil, fmt.Errorf("static embedder output_dim %d outside [1,%d]", outputDim, s.maxOutputDim())
	}

	V := s.config.VocabSize
	D := s.config.TokenDim
	table := s.tokenEmbeddings.F32
	var weights []float32
	hasWeights := s.tokenWeights != nil
	if hasWeights {
		weights = s.tokenWeights.F32
	}

	pooled := make([]float32, D)
	validCount := 0
	for _, id := range tokenIDs {
		if id < 0 || int(id) >= V {
			continue
		}
		validCount++
		row := table[int(id)*D : (int(id)+1)*D]
		if hasWeights {
			w := weights[id]
			for d := 0; d < D; d++ {
				prod := float32(row[d] * w)
				pooled[d] = float32(pooled[d] + prod)
			}
		} else {
			for d := 0; d < D; d++ {
				pooled[d] = float32(pooled[d] + row[d])
			}
		}
	}

	if validCount == 0 {
		return make([]float32, outputDim), nil
	}

	if s.config.Pooling == "mean" {
		denom := float32(validCount)
		for d := 0; d < D; d++ {
			pooled[d] = float32(pooled[d] / denom)
		}
	}

	out := make([]float32, outputDim)
	if s.projection != nil {
		E := s.config.ProjDim
		proj := s.projection.F32
		for e := 0; e < outputDim; e++ {
			var acc float32
			for d := 0; d < D; d++ {
				prod := float32(pooled[d] * proj[d*E+e])
				acc = float32(acc + prod)
			}
			out[e] = acc
		}
	} else {
		copy(out, pooled[:outputDim])
	}

	if !s.config.DisableNormalize {
		var normSq float32
		for i := 0; i < outputDim; i++ {
			sq := float32(out[i] * out[i])
			normSq = float32(normSq + sq)
		}
		if normSq > 0 {
			norm := float32(math.Sqrt(float64(normSq)))
			for i := 0; i < outputDim; i++ {
				out[i] = float32(out[i] / norm)
			}
		}
	}
	return out, nil
}

// EmbedText tokenizes text and computes its static embedding.
func (s *StaticEmbedder) EmbedText(text string) ([]float32, error) {
	if s == nil {
		return nil, fmt.Errorf("nil static embedder")
	}
	return s.EmbedTokens(s.Tokenize(text))
}

// EmbedTextWithDim tokenizes text and computes its static embedding at outputDim.
func (s *StaticEmbedder) EmbedTextWithDim(text string, outputDim int) ([]float32, error) {
	if s == nil {
		return nil, fmt.Errorf("nil static embedder")
	}
	return s.EmbedTokensWithDim(s.Tokenize(text), outputDim)
}

// EmbedBatch embeds a slice of texts deterministically in input order.
func (s *StaticEmbedder) EmbedBatch(texts []string) ([][]float32, error) {
	if s == nil {
		return nil, fmt.Errorf("nil static embedder")
	}
	return s.EmbedBatchWithDim(texts, s.OutputDim())
}

// EmbedBatchWithDim embeds a slice of texts at outputDim in input order.
func (s *StaticEmbedder) EmbedBatchWithDim(texts []string, outputDim int) ([][]float32, error) {
	if s == nil {
		return nil, fmt.Errorf("nil static embedder")
	}
	out := make([][]float32, len(texts))
	for i, text := range texts {
		vec, err := s.EmbedTextWithDim(text, outputDim)
		if err != nil {
			return nil, fmt.Errorf("static embedder batch[%d]: %w", i, err)
		}
		out[i] = vec
	}
	return out, nil
}

// WriteFile seals the StaticEmbedder (config, embedded vocab, and packed
// WeightFile tensors) into a single .mll container on disk.
func (s *StaticEmbedder) WriteFile(path string) error {
	if path == "" {
		return fmt.Errorf("static embedder output path is required")
	}
	data, err := s.SealToBytes()
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}

// SealToBytes encodes the StaticEmbedder into a single sealed MLL container
// containing TNSR (packed q8/q4/f32 weights) and custom section XSTE.
func (s *StaticEmbedder) SealToBytes() ([]byte, error) {
	if s == nil {
		return nil, fmt.Errorf("nil static embedder")
	}
	wf := s.WeightFile()
	if err := wf.Validate(); err != nil {
		return nil, err
	}
	packQuantized := s.config.WeightDType == "q8" || s.config.WeightDType == "q4"

	strg := mll.NewStringTableBuilder()
	strg.Intern("")
	var (
		dimsBuilder mll.DimsBuilder
		typeBuilder = mll.NewTypeBuilder()
		parmBuilder mll.ParmBuilder
		entrBuilder mll.EntrBuilder
		tnsrBuilder mll.TnsrBuilder
	)

	logicalDTypes := map[string]string{}
	tensorScales := map[string]float32{}

	names := make([]string, 0, len(wf.Weights))
	for name := range wf.Weights {
		names = append(names, name)
	}
	sort.Strings(names)

	for _, name := range names {
		tensor := wf.Weights[name]
		if tensor == nil {
			continue
		}
		shape, err := intShapeToMLLShape(strg, tensor.Shape)
		if err != nil {
			return nil, fmt.Errorf("static embedder tensor %q shape: %w", name, err)
		}
		var storageDType mll.DType
		var raw []byte
		if (packQuantized || tensor.DType == "q8" || tensor.DType == "q4") && (tensor.DType == "q8" || tensor.DType == "q4") {
			var scale float32
			storageDType, raw, scale, err = packQuantizedTensorStorage(tensor)
			if err != nil {
				return nil, fmt.Errorf("static embedder tensor %q pack: %w", name, err)
			}
			logicalDTypes[name] = tensor.DType
			tensorScales[name] = scale
		} else {
			var widened bool
			storageDType, raw, widened, err = encodeTensorStorage(tensor)
			if err != nil {
				return nil, fmt.Errorf("static embedder tensor %q encode: %w", name, err)
			}
			if widened {
				logicalDTypes[name] = tensor.DType
			}
		}
		nameIdx := strg.Intern(name)
		typeIndex := typeBuilder.AddTensorType(nameIdx, storageDType, shape)
		parmBuilder.Add(mll.ParmDecl{
			NameIdx: nameIdx,
			TypeRef: mll.Ref{Tag: mll.TagTYPE, Index: typeIndex},
		})
		shape64 := make([]uint64, len(tensor.Shape))
		for i, dim := range tensor.Shape {
			shape64[i] = uint64(dim)
		}
		tnsrBuilder.Add(mll.TensorEntry{
			NameIdx: nameIdx,
			DType:   storageDType,
			Shape:   shape64,
			Data:    raw,
		})
	}

	xsteBody, err := json.Marshal(staticEmbedderMLLSection{
		Version:            StaticEmbedderVersion,
		Config:             s.config,
		Vocab:              s.vocab,
		LogicalTensorDType: logicalDTypes,
		TensorScales:       tensorScales,
	})
	if err != nil {
		return nil, err
	}

	head := mll.HeadSection{
		Name:        strg.Intern("manta-static-embedder"),
		Description: strg.Intern("Eos deterministic static embedder"),
		Metadata: []mll.HeadMetadataEntry{
			headStringMeta(strg, "static_embedder_version", StaticEmbedderVersion),
			headStringMeta(strg, "model_name", s.config.ModelName),
			headStringMeta(strg, "weight_dtype", s.config.WeightDType),
			headStringMeta(strg, "pooling", s.config.Pooling),
			headIntMeta(strg, "vocab_size", int64(s.config.VocabSize)),
			headIntMeta(strg, "token_dim", int64(s.config.TokenDim)),
			headIntMeta(strg, "proj_dim", int64(s.config.ProjDim)),
			headIntMeta(strg, "output_dim", int64(s.OutputDim())),
		},
	}

	sections := make([]mll.SectionInput, 0, 8)
	if body, digestBody, err := encodeHeadSection(head, mll.ProfileSealed); err != nil {
		return nil, err
	} else {
		sections = append(sections, mll.SectionInput{
			Tag:           mll.TagHEAD,
			Body:          body,
			DigestBody:    digestBody,
			Flags:         mll.SectionFlagRequired,
			SchemaVersion: 1,
		})
	}
	if body, err := encodeSection(strg.Write); err != nil {
		return nil, err
	} else {
		sections = append(sections, mll.SectionInput{Tag: mll.TagSTRG, Body: body, Flags: mll.SectionFlagRequired, SchemaVersion: 1})
	}
	if body, err := encodeSection(dimsBuilder.Write); err != nil {
		return nil, err
	} else {
		sections = append(sections, mll.SectionInput{Tag: mll.TagDIMS, Body: body, Flags: mll.SectionFlagRequired, SchemaVersion: 1})
	}
	if body, err := encodeSection(typeBuilder.Write); err != nil {
		return nil, err
	} else {
		sections = append(sections, mll.SectionInput{Tag: mll.TagTYPE, Body: body, SchemaVersion: 1})
	}
	if body, err := encodeSection(parmBuilder.Write); err != nil {
		return nil, err
	} else {
		sections = append(sections, mll.SectionInput{Tag: mll.TagPARM, Body: body, Flags: mll.SectionFlagRequired, SchemaVersion: 1})
	}
	if body, err := encodeSection(entrBuilder.Write); err != nil {
		return nil, err
	} else {
		sections = append(sections, mll.SectionInput{Tag: mll.TagENTR, Body: body, Flags: mll.SectionFlagRequired, SchemaVersion: 1})
	}
	if body, err := encodeSection(tnsrBuilder.Write); err != nil {
		return nil, err
	} else {
		sections = append(sections, mll.SectionInput{Tag: mll.TagTNSR, Body: body, Flags: mll.SectionFlagRequired | mll.SectionFlagAligned, SchemaVersion: 1})
	}
	sections = append(sections, mll.SectionInput{
		Tag:           tagXSTE,
		Body:          xsteBody,
		Flags:         mll.SectionFlagSkippable | mll.SectionFlagSchemaless,
		SchemaVersion: 1,
	})
	return mll.WriteToBytes(mll.ProfileSealed, mll.V1_0, sections)
}

// LoadStaticEmbedder loads and verifies a sealed StaticEmbedder from a .mll file.
func LoadStaticEmbedder(path string) (*StaticEmbedder, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if !eosartifact.IsMLLBytes(data) {
		return nil, fmt.Errorf("static embedder %q is not an MLL file", path)
	}
	return DecodeStaticEmbedderMLL(data)
}

// DecodeStaticEmbedderMLL decodes and verifies a sealed StaticEmbedder from MLL bytes.
func DecodeStaticEmbedderMLL(data []byte) (*StaticEmbedder, error) {
	if !eosartifact.IsMLLBytes(data) {
		return nil, fmt.Errorf("static embedder payload is not an MLL file")
	}
	reader, err := mll.ReadBytes(data, mll.WithDigestVerification())
	if err != nil {
		return nil, err
	}
	if reader.Profile() != mll.ProfileSealed {
		return nil, fmt.Errorf("static embedder profile = %d, want %d", reader.Profile(), mll.ProfileSealed)
	}
	xsteBody, ok := reader.Section(tagXSTE)
	if !ok {
		return nil, fmt.Errorf("static embedder MLL missing XSTE section")
	}
	var sec staticEmbedderMLLSection
	if err := json.Unmarshal(xsteBody, &sec); err != nil {
		return nil, fmt.Errorf("decode XSTE section: %w", err)
	}
	if sec.Version != StaticEmbedderVersion {
		return nil, fmt.Errorf("static embedder section version %q is not supported, want %q", sec.Version, StaticEmbedderVersion)
	}
	weights, err := decodeWeightFileFromMLLReader(reader, WeightFileVersion, sec.LogicalTensorDType, sec.TensorScales)
	if err != nil {
		return nil, fmt.Errorf("decode static embedder weights: %w", err)
	}
	return NewStaticEmbedder(
		sec.Config,
		sec.Vocab,
		weights.Weights[staticEmbedderTokenTableName],
		weights.Weights[staticEmbedderTokenWeightsName],
		weights.Weights[staticEmbedderProjectionName],
	)
}

// IdentityHash returns a deterministic SHA-256 digest of the sealed embedder bytes.
func (s *StaticEmbedder) IdentityHash() (string, error) {
	data, err := s.SealToBytes()
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:]), nil
}
