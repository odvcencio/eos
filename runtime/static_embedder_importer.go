package eosruntime

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"m31labs.dev/eos/runtime/backend"
)

const (
	// StaticEmbedderFormatModel2Vec identifies public Hugging Face Model2Vec directories
	// (model.safetensors with "embeddings", tokenizer.json, config.json).
	StaticEmbedderFormatModel2Vec = "model2vec"
	// StaticEmbedderFormatEosColabStatic identifies Eos Colab Foundry static distillation
	// exports (eos_static_embedder.safetensors, vocab.json, eos_static_embedder_weights.json).
	StaticEmbedderFormatEosColabStatic = "eos_colab_static"
)

// StaticEmbedderImportOptions configures importing a static embedder directory
// into a sealed Eos .mll container.
type StaticEmbedderImportOptions struct {
	SourceDir   string `json:"source_dir"`
	OutPath     string `json:"out_path"`
	ModelName   string `json:"model_name,omitempty"`
	WeightDType string `json:"weight_dtype,omitempty"`
	OutputDim   int    `json:"output_dim,omitempty"`
	Pooling     string `json:"pooling,omitempty"`
}

// StaticEmbedderImportReport describes the result of importing and verifying a
// sealed StaticEmbedder .mll package.
type StaticEmbedderImportReport struct {
	Status           string `json:"status"`
	Format           string `json:"format"`
	SourceDir        string `json:"source_dir"`
	OutputPath       string `json:"output_path"`
	ModelName        string `json:"model_name,omitempty"`
	VocabSize        int    `json:"vocab_size"`
	TokenDim         int    `json:"token_dim"`
	ProjDim          int    `json:"proj_dim,omitempty"`
	OutputDim        int    `json:"output_dim"`
	Pooling          string `json:"pooling"`
	WeightDType      string `json:"weight_dtype"`
	DisableNormalize bool   `json:"disable_normalize,omitempty"`
	HasTokenWeights  bool   `json:"has_token_weights"`
	HasProjection    bool   `json:"has_projection"`
	PackageSHA256    string `json:"package_sha256"`
	PackageBytes     int64  `json:"package_bytes"`
}

type loadedStaticEmbedderSource struct {
	Format           string
	DefaultModelName string
	Vocab            []string
	TokenEmbeddings  *backend.Tensor
	TokenWeights     *backend.Tensor
	Projection       *backend.Tensor
	DefaultPooling   string
	DisableNormalize bool
	TokenizerConfig  HFWordPieceTokenizerConfig
}

// ImportStaticEmbedderFromDir imports a Hugging Face Model2Vec or Eos Colab Foundry
// static embedder directory, seals it into a .mll file, reloads it, and verifies
// both SHA-256 integrity and deterministic embedding round-trip parity.
func ImportStaticEmbedderFromDir(opts StaticEmbedderImportOptions) (StaticEmbedderImportReport, error) {
	if strings.TrimSpace(opts.SourceDir) == "" {
		return StaticEmbedderImportReport{}, fmt.Errorf("static embedder source dir is required")
	}
	if strings.TrimSpace(opts.OutPath) == "" {
		return StaticEmbedderImportReport{}, fmt.Errorf("static embedder output path is required")
	}
	weightDType, err := normalizePretrainedBERTWeightDType(opts.WeightDType)
	if err != nil {
		return StaticEmbedderImportReport{}, err
	}
	if opts.OutputDim < 0 {
		return StaticEmbedderImportReport{}, fmt.Errorf("static embedder output_dim must be non-negative, got %d", opts.OutputDim)
	}

	var src loadedStaticEmbedderSource
	colabSTPath := filepath.Join(opts.SourceDir, "eos_static_embedder.safetensors")
	if _, statErr := os.Stat(colabSTPath); statErr == nil {
		src, err = loadEosColabStaticSource(opts.SourceDir, colabSTPath)
	} else if !os.IsNotExist(statErr) {
		return StaticEmbedderImportReport{}, statErr
	} else {
		src, err = loadModel2VecStaticSource(opts.SourceDir)
	}
	if err != nil {
		return StaticEmbedderImportReport{}, err
	}

	modelName := strings.TrimSpace(opts.ModelName)
	if modelName == "" {
		modelName = src.DefaultModelName
	}
	if modelName == "" {
		modelName = filepath.Base(filepath.Clean(opts.SourceDir))
	}

	pooling := strings.TrimSpace(opts.Pooling)
	if pooling == "" {
		pooling = src.DefaultPooling
	}
	if pooling == "" {
		pooling = "mean"
	}

	vocabSize := src.TokenEmbeddings.Shape[0]
	tokenDim := src.TokenEmbeddings.Shape[1]
	projDim := 0
	if src.Projection != nil {
		projDim = src.Projection.Shape[1]
	}

	cfg := StaticEmbedderConfig{
		Version:          StaticEmbedderVersion,
		ModelName:        modelName,
		VocabSize:        vocabSize,
		TokenDim:         tokenDim,
		ProjDim:          projDim,
		OutputDim:        opts.OutputDim,
		Pooling:          pooling,
		WeightDType:      weightDType,
		DisableNormalize: src.DisableNormalize,
		TokenizerConfig:  src.TokenizerConfig,
	}

	se, err := NewStaticEmbedder(cfg, src.Vocab, src.TokenEmbeddings, src.TokenWeights, src.Projection)
	if err != nil {
		return StaticEmbedderImportReport{}, err
	}
	if err := se.WriteFile(opts.OutPath); err != nil {
		return StaticEmbedderImportReport{}, err
	}

	data, err := os.ReadFile(opts.OutPath)
	if err != nil {
		return StaticEmbedderImportReport{}, fmt.Errorf("read sealed static embedder %q: %w", opts.OutPath, err)
	}
	sum := sha256.Sum256(data)
	pkgSHA := hex.EncodeToString(sum[:])

	reloaded, err := LoadStaticEmbedder(opts.OutPath)
	if err != nil {
		return StaticEmbedderImportReport{}, fmt.Errorf("verify reloaded static embedder: %w", err)
	}
	if err := verifyStaticEmbedderRoundTrip(se, reloaded, src.Vocab); err != nil {
		return StaticEmbedderImportReport{}, err
	}

	finalCfg := reloaded.Config()
	return StaticEmbedderImportReport{
		Status:           "ok",
		Format:           src.Format,
		SourceDir:        opts.SourceDir,
		OutputPath:       opts.OutPath,
		ModelName:        finalCfg.ModelName,
		VocabSize:        finalCfg.VocabSize,
		TokenDim:         finalCfg.TokenDim,
		ProjDim:          finalCfg.ProjDim,
		OutputDim:        reloaded.OutputDim(),
		Pooling:          finalCfg.Pooling,
		WeightDType:      finalCfg.WeightDType,
		DisableNormalize: finalCfg.DisableNormalize,
		HasTokenWeights:  src.TokenWeights != nil,
		HasProjection:    src.Projection != nil,
		PackageSHA256:    pkgSHA,
		PackageBytes:     int64(len(data)),
	}, nil
}

func verifyStaticEmbedderRoundTrip(expected, reloaded *StaticEmbedder, vocab []string) error {
	if expected.OutputDim() != reloaded.OutputDim() {
		return fmt.Errorf("round-trip output_dim mismatch: %d vs %d", expected.OutputDim(), reloaded.OutputDim())
	}
	if expected.Config().VocabSize != reloaded.Config().VocabSize {
		return fmt.Errorf("round-trip vocab_size mismatch: %d vs %d", expected.Config().VocabSize, reloaded.Config().VocabSize)
	}
	probe := pickStaticEmbedderProbeText(vocab)
	wantVec, err := expected.EmbedText(probe)
	if err != nil {
		return fmt.Errorf("round-trip probe embed (in-memory): %w", err)
	}
	gotVec, err := reloaded.EmbedText(probe)
	if err != nil {
		return fmt.Errorf("round-trip probe embed (reloaded): %w", err)
	}
	if len(wantVec) != len(gotVec) {
		return fmt.Errorf("round-trip embedding length mismatch: %d vs %d", len(wantVec), len(gotVec))
	}
	for i := range wantVec {
		if math.Float32bits(wantVec[i]) != math.Float32bits(gotVec[i]) {
			return fmt.Errorf("round-trip embedding mismatch at dim %d: %v != %v", i, wantVec[i], gotVec[i])
		}
	}
	return nil
}

func pickStaticEmbedderProbeText(vocab []string) string {
	var words []string
	for _, tok := range vocab {
		if tok == "" || strings.HasPrefix(tok, "[") || strings.HasPrefix(tok, "<") || strings.HasPrefix(tok, "##") {
			continue
		}
		words = append(words, tok)
		if len(words) >= 3 {
			break
		}
	}
	if len(words) == 0 {
		return "hello world"
	}
	return strings.Join(words, " ")
}

func loadModel2VecStaticSource(dir string) (loadedStaticEmbedderSource, error) {
	collection, err := ReadSafeTensorsCollectionFromDir(dir)
	if err != nil {
		return loadedStaticEmbedderSource{}, fmt.Errorf("model2vec safetensors: %w", err)
	}
	if _, ok := collection.Tensors["embeddings"]; !ok {
		return loadedStaticEmbedderSource{}, fmt.Errorf("model2vec safetensors missing tensor \"embeddings\"")
	}
	names := []string{"embeddings"}
	if _, ok := collection.Tensors[staticEmbedderTokenWeightsName]; ok {
		names = append(names, staticEmbedderTokenWeightsName)
	}
	if _, ok := collection.Tensors[staticEmbedderProjectionName]; ok {
		names = append(names, staticEmbedderProjectionName)
	}
	tensors, err := LoadSafeTensorFloat32Data(collection, filepath.Dir(collection.Path), names)
	if err != nil {
		return loadedStaticEmbedderSource{}, err
	}
	embData := tensors["embeddings"]
	if len(embData.Shape) != 2 || embData.Shape[0] <= 0 || embData.Shape[1] <= 0 {
		return loadedStaticEmbedderSource{}, fmt.Errorf("model2vec embeddings shape %v must be 2D [V, D] with positive dimensions", embData.Shape)
	}
	vocabSize := int(embData.Shape[0])
	tokenDim := int(embData.Shape[1])

	normalize := true
	var defaultModelName string
	configPath := filepath.Join(dir, "config.json")
	if cfgBytes, err := os.ReadFile(configPath); err == nil {
		var cfg struct {
			ModelType  string `json:"model_type"`
			HiddenDim  int    `json:"hidden_dim"`
			HiddenSize int    `json:"hidden_size"`
			Normalize  *bool  `json:"normalize"`
			ModelName  string `json:"model_name"`
			NameOrPath string `json:"_name_or_path"`
		}
		if err := json.Unmarshal(cfgBytes, &cfg); err != nil {
			return loadedStaticEmbedderSource{}, fmt.Errorf("parse %s: %w", configPath, err)
		}
		if cfg.ModelType != "" && cfg.ModelType != "model2vec" {
			return loadedStaticEmbedderSource{}, fmt.Errorf("unsupported static model_type %q in %s, want \"model2vec\"", cfg.ModelType, configPath)
		}
		if cfg.HiddenDim > 0 && cfg.HiddenDim != tokenDim {
			return loadedStaticEmbedderSource{}, fmt.Errorf("config.json hidden_dim=%d does not match embeddings shape[1]=%d", cfg.HiddenDim, tokenDim)
		}
		if cfg.HiddenSize > 0 && cfg.HiddenSize != tokenDim {
			return loadedStaticEmbedderSource{}, fmt.Errorf("config.json hidden_size=%d does not match embeddings shape[1]=%d", cfg.HiddenSize, tokenDim)
		}
		if cfg.Normalize != nil {
			normalize = *cfg.Normalize
		}
		defaultModelName = firstNonEmptyString(cfg.ModelName, cfg.NameOrPath)
	} else if !os.IsNotExist(err) {
		return loadedStaticEmbedderSource{}, err
	}

	tokCfg := DefaultHFWordPieceTokenizerConfig()
	if err := applyHFTokenizerConfig(filepath.Join(dir, "tokenizer_config.json"), &tokCfg); err != nil {
		return loadedStaticEmbedderSource{}, err
	}
	if err := applyHFSpecialTokensMap(filepath.Join(dir, "special_tokens_map.json"), &tokCfg); err != nil {
		return loadedStaticEmbedderSource{}, err
	}

	vocab, err := loadStaticEmbedderVocabFromDir(dir, vocabSize, &tokCfg, false)
	if err != nil {
		return loadedStaticEmbedderSource{}, err
	}

	var tokenWeights *backend.Tensor
	if tw, ok := tensors[staticEmbedderTokenWeightsName]; ok {
		if len(tw.Shape) != 1 || int(tw.Shape[0]) != vocabSize {
			return loadedStaticEmbedderSource{}, fmt.Errorf("token_weights shape %v does not match vocab_size %d", tw.Shape, vocabSize)
		}
		tokenWeights = backend.NewTensorF32([]int{vocabSize}, tw.Values)
	}
	var projection *backend.Tensor
	if pr, ok := tensors[staticEmbedderProjectionName]; ok {
		if len(pr.Shape) != 2 || int(pr.Shape[0]) != tokenDim || pr.Shape[1] <= 0 {
			return loadedStaticEmbedderSource{}, fmt.Errorf("projection shape %v must be [%d, E]", pr.Shape, tokenDim)
		}
		projection = backend.NewTensorF32([]int{int(pr.Shape[0]), int(pr.Shape[1])}, pr.Values)
	}

	return loadedStaticEmbedderSource{
		Format:           StaticEmbedderFormatModel2Vec,
		DefaultModelName: defaultModelName,
		Vocab:            vocab,
		TokenEmbeddings:  backend.NewTensorF32([]int{vocabSize, tokenDim}, embData.Values),
		TokenWeights:     tokenWeights,
		Projection:       projection,
		DefaultPooling:   "mean",
		DisableNormalize: !normalize,
		TokenizerConfig:  tokCfg,
	}, nil
}

func loadEosColabStaticSource(dir, stPath string) (loadedStaticEmbedderSource, error) {
	meta, err := ReadSafeTensorsMetadata(stPath)
	if err != nil {
		return loadedStaticEmbedderSource{}, err
	}
	collection := SafeTensorsCollection{
		Path:     stPath,
		Metadata: cloneSafeTensorsStringMap(meta.Metadata),
		Files:    []string{filepath.Base(stPath)},
		Tensors:  cloneSafeTensorInfoMap(meta.Tensors),
		Shards:   map[string]SafeTensorsMetadata{filepath.Base(stPath): meta},
	}

	embKey := ""
	switch {
	case hasSafeTensor(collection, staticEmbedderTokenTableName):
		embKey = staticEmbedderTokenTableName
	case hasSafeTensor(collection, staticEmbedderTokenTableName+".weight"):
		embKey = staticEmbedderTokenTableName + ".weight"
	default:
		return loadedStaticEmbedderSource{}, fmt.Errorf("%s missing tensor %q (or %q)", stPath, staticEmbedderTokenTableName, staticEmbedderTokenTableName+".weight")
	}

	names := []string{embKey}
	weightKey := ""
	switch {
	case hasSafeTensor(collection, staticEmbedderTokenWeightsName):
		weightKey = staticEmbedderTokenWeightsName
		names = append(names, weightKey)
	case hasSafeTensor(collection, staticEmbedderTokenWeightsName+".weight"):
		weightKey = staticEmbedderTokenWeightsName + ".weight"
		names = append(names, weightKey)
	}
	projKey := ""
	switch {
	case hasSafeTensor(collection, staticEmbedderProjectionName):
		projKey = staticEmbedderProjectionName
		names = append(names, projKey)
	case hasSafeTensor(collection, staticEmbedderProjectionName+".weight"):
		projKey = staticEmbedderProjectionName + ".weight"
		names = append(names, projKey)
	}

	tensors, err := LoadSafeTensorFloat32Data(collection, dir, names)
	if err != nil {
		return loadedStaticEmbedderSource{}, err
	}
	embData := tensors[embKey]
	if len(embData.Shape) != 2 || embData.Shape[0] <= 0 || embData.Shape[1] <= 0 {
		return loadedStaticEmbedderSource{}, fmt.Errorf("%s %q shape %v must be 2D [V, D]", stPath, embKey, embData.Shape)
	}
	vocabSize := int(embData.Shape[0])
	tokenDim := int(embData.Shape[1])

	defaultPooling := "mean"
	disableNormalize := false
	var defaultModelName string

	weightsMetaPath := filepath.Join(dir, "eos_static_embedder_weights.json")
	if metaBytes, err := os.ReadFile(weightsMetaPath); err == nil {
		var wmeta struct {
			Schema            string `json:"schema"`
			ModelName         string `json:"model_name"`
			VocabSize         int    `json:"vocab_size"`
			EmbeddingDim      int    `json:"embedding_dim"`
			Pooling           string `json:"pooling"`
			Normalization     string `json:"normalization"`
			SafetensorsSHA256 string `json:"safetensors_sha256"`
			VocabFile         string `json:"vocab_file"`
			VocabSHA256       string `json:"vocab_sha256"`
		}
		if err := json.Unmarshal(metaBytes, &wmeta); err != nil {
			return loadedStaticEmbedderSource{}, fmt.Errorf("parse %s: %w", weightsMetaPath, err)
		}
		if wmeta.VocabSize > 0 && wmeta.VocabSize != vocabSize {
			return loadedStaticEmbedderSource{}, fmt.Errorf("%s vocab_size=%d does not match %s shape[0]=%d", weightsMetaPath, wmeta.VocabSize, embKey, vocabSize)
		}
		if wmeta.EmbeddingDim > 0 && wmeta.EmbeddingDim != tokenDim {
			return loadedStaticEmbedderSource{}, fmt.Errorf("%s embedding_dim=%d does not match %s shape[1]=%d", weightsMetaPath, wmeta.EmbeddingDim, embKey, tokenDim)
		}
		if wmeta.SafetensorsSHA256 != "" {
			gotSHA, err := sha256FileHex(stPath)
			if err != nil {
				return loadedStaticEmbedderSource{}, err
			}
			if !strings.EqualFold(gotSHA, wmeta.SafetensorsSHA256) {
				return loadedStaticEmbedderSource{}, fmt.Errorf("%s safetensors_sha256 mismatch: got %s, want %s", stPath, gotSHA, wmeta.SafetensorsSHA256)
			}
		}
		if wmeta.VocabSHA256 != "" {
			vocabFile := firstNonEmptyString(wmeta.VocabFile, "vocab.json")
			gotSHA, err := sha256FileHex(filepath.Join(dir, vocabFile))
			if err != nil {
				return loadedStaticEmbedderSource{}, err
			}
			if !strings.EqualFold(gotSHA, wmeta.VocabSHA256) {
				return loadedStaticEmbedderSource{}, fmt.Errorf("%s vocab_sha256 mismatch: got %s, want %s", vocabFile, gotSHA, wmeta.VocabSHA256)
			}
		}
		switch strings.ToLower(strings.TrimSpace(wmeta.Pooling)) {
		case "", "mean", "sif_weighted_mean", "weighted_mean":
			defaultPooling = "mean"
		case "sum":
			defaultPooling = "sum"
		default:
			return loadedStaticEmbedderSource{}, fmt.Errorf("%s unsupported pooling %q", weightsMetaPath, wmeta.Pooling)
		}
		switch strings.ToLower(strings.TrimSpace(wmeta.Normalization)) {
		case "", "l2":
			disableNormalize = false
		case "none", "false":
			disableNormalize = true
		default:
			return loadedStaticEmbedderSource{}, fmt.Errorf("%s unsupported normalization %q", weightsMetaPath, wmeta.Normalization)
		}
		defaultModelName = wmeta.ModelName
	} else if !os.IsNotExist(err) {
		return loadedStaticEmbedderSource{}, err
	}

	tokCfg := DefaultHFWordPieceTokenizerConfig()
	if err := applyHFTokenizerConfig(filepath.Join(dir, "tokenizer_config.json"), &tokCfg); err != nil {
		return loadedStaticEmbedderSource{}, err
	}
	if err := applyHFSpecialTokensMap(filepath.Join(dir, "special_tokens_map.json"), &tokCfg); err != nil {
		return loadedStaticEmbedderSource{}, err
	}

	vocab, err := loadStaticEmbedderVocabFromDir(dir, vocabSize, &tokCfg, true)
	if err != nil {
		return loadedStaticEmbedderSource{}, err
	}

	var tokenWeights *backend.Tensor
	if weightKey != "" {
		tw := tensors[weightKey]
		if len(tw.Shape) != 1 || int(tw.Shape[0]) != vocabSize {
			return loadedStaticEmbedderSource{}, fmt.Errorf("%s %q shape %v does not match vocab_size %d", stPath, weightKey, tw.Shape, vocabSize)
		}
		tokenWeights = backend.NewTensorF32([]int{vocabSize}, tw.Values)
	}
	var projection *backend.Tensor
	if projKey != "" {
		pr := tensors[projKey]
		if len(pr.Shape) != 2 || int(pr.Shape[0]) != tokenDim || pr.Shape[1] <= 0 {
			return loadedStaticEmbedderSource{}, fmt.Errorf("%s %q shape %v must be [%d, E]", stPath, projKey, pr.Shape, tokenDim)
		}
		projection = backend.NewTensorF32([]int{int(pr.Shape[0]), int(pr.Shape[1])}, pr.Values)
	}

	return loadedStaticEmbedderSource{
		Format:           StaticEmbedderFormatEosColabStatic,
		DefaultModelName: defaultModelName,
		Vocab:            vocab,
		TokenEmbeddings:  backend.NewTensorF32([]int{vocabSize, tokenDim}, embData.Values),
		TokenWeights:     tokenWeights,
		Projection:       projection,
		DefaultPooling:   defaultPooling,
		DisableNormalize: disableNormalize,
		TokenizerConfig:  tokCfg,
	}, nil
}

func hasSafeTensor(collection SafeTensorsCollection, name string) bool {
	_, ok := collection.Tensors[name]
	return ok
}

func loadStaticEmbedderVocabFromDir(dir string, wantSize int, tokCfg *HFWordPieceTokenizerConfig, preferVocabJSON bool) ([]string, error) {
	var reasons []string

	if preferVocabJSON {
		vocabJSONPath := filepath.Join(dir, "vocab.json")
		if data, err := os.ReadFile(vocabJSONPath); err == nil {
			vocab, err := parseVocabJSONBytes(vocabJSONPath, data, wantSize)
			if err == nil {
				// Still apply tokenizer.json normalizer/model config if present alongside vocab.json.
				if tjBytes, tjErr := os.ReadFile(filepath.Join(dir, "tokenizer.json")); tjErr == nil {
					_, _ = parseHFTokenizerJSONVocab(filepath.Join(dir, "tokenizer.json"), tjBytes, wantSize, tokCfg)
				}
				return vocab, nil
			}
			return nil, err
		} else if !os.IsNotExist(err) {
			return nil, err
		} else {
			reasons = append(reasons, "vocab.json not found")
		}
	}

	tokJSONPath := filepath.Join(dir, "tokenizer.json")
	if data, err := os.ReadFile(tokJSONPath); err == nil {
		vocab, err := parseHFTokenizerJSONVocab(tokJSONPath, data, wantSize, tokCfg)
		if err == nil {
			return vocab, nil
		}
		reasons = append(reasons, err.Error())
	} else if !os.IsNotExist(err) {
		return nil, err
	} else {
		reasons = append(reasons, "tokenizer.json not found")
	}

	vocabTxtPath := filepath.Join(dir, "vocab.txt")
	if data, err := os.ReadFile(vocabTxtPath); err == nil {
		vocab, err := parseVocabTxtBytes(vocabTxtPath, data, wantSize)
		if err == nil {
			return vocab, nil
		}
		reasons = append(reasons, err.Error())
	} else if !os.IsNotExist(err) {
		return nil, err
	} else {
		reasons = append(reasons, "vocab.txt not found")
	}

	return nil, fmt.Errorf("could not load static embedder vocabulary of size %d from %s (%s)", wantSize, dir, strings.Join(reasons, "; "))
}

type hfTokenizerJSONDocument struct {
	Model struct {
		Type                    string          `json:"type"`
		UnkToken                string          `json:"unk_token"`
		ContinuingSubwordPrefix string          `json:"continuing_subword_prefix"`
		MaxInputCharsPerWord    int             `json:"max_input_chars_per_word"`
		Vocab                   json.RawMessage `json:"vocab"`
	} `json:"model"`
	Normalizer  json.RawMessage `json:"normalizer"`
	AddedTokens []struct {
		ID      int    `json:"id"`
		Content string `json:"content"`
		Special bool   `json:"special"`
	} `json:"added_tokens"`
}

func parseHFTokenizerJSONVocab(source string, data []byte, wantSize int, tokCfg *HFWordPieceTokenizerConfig) ([]string, error) {
	var doc hfTokenizerJSONDocument
	if err := json.Unmarshal(data, &doc); err != nil {
		return nil, fmt.Errorf("parse %s: %w", source, err)
	}
	if tokCfg != nil {
		if doc.Model.UnkToken != "" {
			tokCfg.UnknownToken = doc.Model.UnkToken
		}
		if doc.Model.ContinuingSubwordPrefix != "" {
			tokCfg.ContinuationPrefix = doc.Model.ContinuingSubwordPrefix
		}
		if doc.Model.MaxInputCharsPerWord > 0 {
			tokCfg.MaxInputCharsPerWord = doc.Model.MaxInputCharsPerWord
		}
		if len(doc.Normalizer) > 0 && string(doc.Normalizer) != "null" {
			applyHFTokenizerNormalizerJSON(doc.Normalizer, tokCfg)
		}
	}

	trimmed := bytes.TrimSpace(doc.Model.Vocab)
	if len(trimmed) == 0 || string(trimmed) == "null" {
		return nil, fmt.Errorf("%s missing model.vocab", source)
	}

	if trimmed[0] == '[' {
		var entries [][]json.RawMessage
		if err := json.Unmarshal(trimmed, &entries); err != nil {
			return nil, fmt.Errorf("parse %s model.vocab list: %w", source, err)
		}
		if len(entries) != wantSize {
			return nil, fmt.Errorf("%s model.vocab has %d entries, want %d", source, len(entries), wantSize)
		}
		vocab := make([]string, wantSize)
		for i, entry := range entries {
			if len(entry) == 0 {
				return nil, fmt.Errorf("%s model.vocab[%d] is empty", source, i)
			}
			var tok string
			if err := json.Unmarshal(entry[0], &tok); err != nil || tok == "" {
				return nil, fmt.Errorf("%s model.vocab[%d] token is invalid", source, i)
			}
			vocab[i] = tok
		}
		return vocab, nil
	}

	var tokenMap map[string]int
	if err := json.Unmarshal(trimmed, &tokenMap); err != nil {
		return nil, fmt.Errorf("parse %s model.vocab map: %w", source, err)
	}
	if len(tokenMap) < wantSize && len(doc.AddedTokens) > 0 {
		usedIDs := make(map[int]bool, len(tokenMap))
		for _, id := range tokenMap {
			usedIDs[id] = true
		}
		for _, added := range doc.AddedTokens {
			if added.Content == "" || added.ID < 0 || added.ID >= wantSize {
				continue
			}
			if _, exists := tokenMap[added.Content]; !exists && !usedIDs[added.ID] {
				tokenMap[added.Content] = added.ID
				usedIDs[added.ID] = true
			}
		}
	}
	return sortedVocabFromTokenIDMap(source, tokenMap, wantSize)
}

func applyHFTokenizerNormalizerJSON(raw json.RawMessage, cfg *HFWordPieceTokenizerConfig) {
	if cfg == nil {
		return
	}
	var node struct {
		Type               string            `json:"type"`
		Lowercase          *bool             `json:"lowercase"`
		StripAccents       *bool             `json:"strip_accents"`
		HandleChineseChars *bool             `json:"handle_chinese_chars"`
		Normalizers        []json.RawMessage `json:"normalizers"`
	}
	if err := json.Unmarshal(raw, &node); err != nil {
		return
	}
	if node.Lowercase != nil {
		cfg.DoLowerCase = *node.Lowercase
	}
	if node.StripAccents != nil {
		cfg.StripAccents = *node.StripAccents
	}
	if node.HandleChineseChars != nil {
		cfg.TokenizeChineseChar = *node.HandleChineseChars
	}
	if strings.EqualFold(node.Type, "Lowercase") && node.Lowercase == nil {
		cfg.DoLowerCase = true
	}
	for _, child := range node.Normalizers {
		applyHFTokenizerNormalizerJSON(child, cfg)
	}
}

func parseVocabJSONBytes(source string, data []byte, wantSize int) ([]string, error) {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 {
		return nil, fmt.Errorf("%s is empty", source)
	}
	if trimmed[0] == '[' {
		var list []string
		if err := json.Unmarshal(trimmed, &list); err != nil {
			return nil, fmt.Errorf("parse %s list: %w", source, err)
		}
		if len(list) != wantSize {
			return nil, fmt.Errorf("%s has %d tokens, want %d", source, len(list), wantSize)
		}
		for i, tok := range list {
			if tok == "" {
				return nil, fmt.Errorf("%s contains empty token at index %d", source, i)
			}
		}
		return list, nil
	}
	var tokenMap map[string]int
	if err := json.Unmarshal(trimmed, &tokenMap); err != nil {
		return nil, fmt.Errorf("parse %s map: %w", source, err)
	}
	return sortedVocabFromTokenIDMap(source, tokenMap, wantSize)
}

func sortedVocabFromTokenIDMap(source string, tokenMap map[string]int, wantSize int) ([]string, error) {
	if len(tokenMap) != wantSize {
		return nil, fmt.Errorf("%s vocab has %d entries, want %d", source, len(tokenMap), wantSize)
	}
	type pair struct {
		id    int
		token string
	}
	pairs := make([]pair, 0, len(tokenMap))
	for tok, id := range tokenMap {
		if tok == "" {
			return nil, fmt.Errorf("%s contains empty token for id %d", source, id)
		}
		pairs = append(pairs, pair{id: id, token: tok})
	}
	sort.Slice(pairs, func(i, j int) bool {
		if pairs[i].id != pairs[j].id {
			return pairs[i].id < pairs[j].id
		}
		return pairs[i].token < pairs[j].token
	})
	vocab := make([]string, wantSize)
	for i, p := range pairs {
		if p.id != i {
			return nil, fmt.Errorf("%s vocab IDs must be contiguous [0..%d], got id %d for token %q at sorted position %d", source, wantSize-1, p.id, p.token, i)
		}
		vocab[i] = p.token
	}
	return vocab, nil
}

func parseVocabTxtBytes(source string, data []byte, wantSize int) ([]string, error) {
	scanner := bufio.NewScanner(bytes.NewReader(data))
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)
	var vocab []string
	for scanner.Scan() {
		tok := strings.TrimRight(scanner.Text(), "\r")
		if tok == "" {
			return nil, fmt.Errorf("%s contains empty token at line %d", source, len(vocab)+1)
		}
		vocab = append(vocab, tok)
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("read %s: %w", source, err)
	}
	if len(vocab) != wantSize {
		return nil, fmt.Errorf("%s has %d tokens, want %d", source, len(vocab), wantSize)
	}
	return vocab, nil
}
