package eosruntime

import (
	"cmp"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"

	"m31labs.dev/eos/runtime/backend"
	mll "m31labs.dev/mll"
)

const pretrainedBERTRerankerArchitecture = "BertForSequenceClassification"
const pretrainedBERTRerankerPackageVersion = "manta/pretrained-bert-reranker/v1"

var tagXBRK = [4]byte{'X', 'B', 'R', 'K'}

type pretrainedBERTRerankerMetadata struct {
	Version         string `json:"version"`
	Config          []byte `json:"config"`
	Vocab           []byte `json:"vocab"`
	TokenizerConfig []byte `json:"tokenizer_config,omitempty"`
	SpecialTokens   []byte `json:"special_tokens_map,omitempty"`
}

// PretrainedBERTReranker scores query and document pairs with a BERT classifier.
type PretrainedBERTReranker struct {
	config    PretrainedBERTConfig
	tokenizer *HFWordPieceTokenizer
	weights   map[string]*backend.Tensor
}

// RerankResult associates a score and positive-class probability with an input document.
type RerankResult struct {
	Index       int
	Document    string
	Score       float64
	Probability float64
}

// ExportPretrainedBERTRerankerPackageFromDir packages a Hugging Face BERT
// classifier with safetensors weights and a WordPiece vocab. Weight dtype is
// f32 (the default), q8, or q4. Biases and normalization vectors stay in f32.
func ExportPretrainedBERTRerankerPackageFromDir(dir, outPath, weightDType string) error {
	if dir == "" || outPath == "" {
		return fmt.Errorf("BERT reranker requires a source directory and package output path")
	}
	dtype, err := normalizePretrainedBERTWeightDType(weightDType)
	if err != nil {
		return err
	}
	meta := pretrainedBERTRerankerMetadata{Version: pretrainedBERTRerankerPackageVersion}
	meta.Config, err = readRequiredPretrainedBERTPackageFile(dir, "config.json")
	if err != nil {
		return err
	}
	plan, err := planPretrainedBERTReranker(meta.Config)
	if err != nil {
		return err
	}
	meta.Vocab, err = readRequiredPretrainedBERTPackageFile(dir, "vocab.txt")
	if err != nil {
		return err
	}
	meta.TokenizerConfig, err = readOptionalPretrainedBERTPackageFile(dir, "tokenizer_config.json")
	if err != nil {
		return err
	}
	meta.SpecialTokens, err = readOptionalPretrainedBERTPackageFile(dir, "special_tokens_map.json")
	if err != nil {
		return err
	}
	if _, err := meta.tokenizer(plan.Config.VocabSize); err != nil {
		return err
	}
	decoded, _, err := LoadPretrainedBERTDecodedWeightsFromDir(dir, plan)
	if err != nil {
		return err
	}
	weights, _, err := BuildPretrainedBERTWeightFileFromDecodedWithOptions(decoded, dtype)
	if err != nil {
		return err
	}
	if err := validatePretrainedBERTRerankerWeights(plan, weights); err != nil {
		return err
	}
	packed := dtype != string(PretrainedBERTWeightDTypeF32)
	data, err := encodeWeightFileMLLWithOptions(weights, WeightFileWriteOptions{
		PackQuantizedWeights: packed,
		PerRowScales:         packed,
	})
	if err != nil {
		return err
	}
	return writePretrainedBERTRerankerPackage(outPath, meta, data)
}

func writePretrainedBERTRerankerPackage(path string, meta pretrainedBERTRerankerMetadata, weights []byte) error {
	reader, err := mll.ReadBytes(weights)
	if err != nil {
		return err
	}
	metadata, err := json.Marshal(meta)
	if err != nil {
		return err
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	file, err := os.CreateTemp(dir, ".bert-reranker-*.mll")
	if err != nil {
		return err
	}
	defer os.Remove(file.Name())
	defer file.Close()
	writer := mll.NewWriter(file, reader.Profile(), reader.Version())
	writer.AddSection(mll.SectionInput{
		Tag:           tagXBRK,
		Body:          metadata,
		Flags:         mll.SectionFlagSkippable | mll.SectionFlagSchemaless,
		SchemaVersion: 1,
	})
	for _, entry := range reader.DirectoryEntries() {
		body, _ := reader.Section(entry.Tag)
		section := mll.SectionInput{Tag: entry.Tag, Body: body, Flags: entry.Flags, SchemaVersion: entry.SchemaVersion}
		if entry.Tag == mll.TagHEAD {
			head, err := mll.ReadHeadSection(body)
			if err != nil {
				return err
			}
			section.DigestBody = head.DigestBody(reader.Profile())
		}
		writer.AddSection(section)
	}
	if err := writer.Finish(); err != nil {
		return err
	}
	if err := file.Close(); err != nil {
		return err
	}
	return os.Rename(file.Name(), path)
}

// LoadPretrainedBERTRerankerPackage loads a self-contained reranker MLL file.
func LoadPretrainedBERTRerankerPackage(path string) (*PretrainedBERTReranker, error) {
	reader, err := mll.ReadFile(path, mll.WithDigestVerification())
	if err != nil {
		return nil, err
	}
	if reader.Profile() != mll.ProfileWeightsOnly {
		return nil, fmt.Errorf("BERT reranker package profile = %d, want %d", reader.Profile(), mll.ProfileWeightsOnly)
	}
	body, ok := reader.Section(tagXBRK)
	if !ok {
		return nil, fmt.Errorf("BERT reranker package missing XBRK metadata")
	}
	var meta pretrainedBERTRerankerMetadata
	if err := json.Unmarshal(body, &meta); err != nil {
		return nil, fmt.Errorf("parse BERT reranker metadata: %w", err)
	}
	if meta.Version != pretrainedBERTRerankerPackageVersion {
		return nil, fmt.Errorf("unsupported BERT reranker package version %q", meta.Version)
	}
	plan, err := planPretrainedBERTReranker(meta.Config)
	if err != nil {
		return nil, err
	}
	tokenizer, err := meta.tokenizer(plan.Config.VocabSize)
	if err != nil {
		return nil, err
	}
	weightMeta := weightFileMLLMetadata{Version: WeightFileVersion}
	if body, ok := reader.Section(tagXWGT); ok {
		if err := json.Unmarshal(body, &weightMeta); err != nil {
			return nil, fmt.Errorf("parse BERT reranker weight metadata: %w", err)
		}
	}
	weights, err := decodeWeightFileFromMLLReader(reader, weightMeta.Version, weightMeta.LogicalTensorDType, weightMeta.TensorScales, weightMeta.TensorRowScales)
	if err != nil {
		return nil, err
	}
	if err := validatePretrainedBERTRerankerWeights(plan, weights); err != nil {
		return nil, err
	}
	// The weight reader dequantizes packed matrices into their F32 data.
	for _, tensor := range weights.Weights {
		if tensor.DType == "q8" || tensor.DType == "q4" {
			tensor.DType = "f32"
		}
	}
	return &PretrainedBERTReranker{config: plan.Config, tokenizer: tokenizer, weights: weights.Weights}, nil
}

func (m pretrainedBERTRerankerMetadata) tokenizer(vocabSize int) (*HFWordPieceTokenizer, error) {
	tokenizer, err := LoadHFWordPieceTokenizerFromBytes(m.Vocab, m.TokenizerConfig, m.SpecialTokens)
	if err != nil {
		return nil, err
	}
	if tokenizer.VocabSize() > vocabSize {
		return nil, fmt.Errorf("BERT reranker vocabulary has %d entries for %d embedding rows", tokenizer.VocabSize(), vocabSize)
	}
	return tokenizer, nil
}

func planPretrainedBERTReranker(data []byte) (PretrainedBERTImportPlan, error) {
	cfg, err := parsePretrainedBERTPackageConfig(data)
	if err != nil {
		return PretrainedBERTImportPlan{}, err
	}
	if len(cfg.Architectures) != 0 && !slices.Contains(cfg.Architectures, pretrainedBERTRerankerArchitecture) {
		return PretrainedBERTImportPlan{}, fmt.Errorf("BERT reranker expects %s, got %v", pretrainedBERTRerankerArchitecture, cfg.Architectures)
	}
	if cfg.MaxPositionEmbeddings < 3 || cfg.TypeVocabSize < 2 {
		return PretrainedBERTImportPlan{}, fmt.Errorf("BERT reranker requires max_position_embeddings >= 3 and type_vocab_size >= 2")
	}
	if cfg.LayerNormEps < 0 {
		return PretrainedBERTImportPlan{}, fmt.Errorf("BERT reranker layer_norm_eps must be non-negative")
	}
	if cfg.HiddenAct != "" && cfg.HiddenAct != "gelu" {
		return PretrainedBERTImportPlan{}, fmt.Errorf("BERT reranker unsupported hidden_act %q; want gelu", cfg.HiddenAct)
	}
	var classifier struct {
		NumLabels *int           `json:"num_labels"`
		IDToLabel map[int]string `json:"id2label"`
	}
	if err := json.Unmarshal(data, &classifier); err != nil {
		return PretrainedBERTImportPlan{}, fmt.Errorf("parse BERT reranker classifier config: %w", err)
	}
	// Hugging Face can serialize the label map in place of num_labels.
	numLabels := 2
	if classifier.IDToLabel != nil {
		numLabels = len(classifier.IDToLabel)
	}
	if classifier.NumLabels != nil {
		numLabels = *classifier.NumLabels
		if classifier.IDToLabel != nil && len(classifier.IDToLabel) != numLabels {
			return PretrainedBERTImportPlan{}, fmt.Errorf("BERT reranker num_labels does not match id2label")
		}
	}
	if numLabels != 1 && numLabels != 2 {
		return PretrainedBERTImportPlan{}, fmt.Errorf("BERT reranker num_labels = %d, want 1 or 2", numLabels)
	}

	// Import the common encoder as BertModel, then add the task-specific head.
	encoderCfg := cfg
	encoderCfg.Architectures = []string{"BertModel"}
	plan, err := PlanPretrainedBERTImport(encoderCfg, "")
	if err != nil {
		return PretrainedBERTImportPlan{}, err
	}
	plan.Config = cfg
	plan.Architecture = pretrainedBERTRerankerArchitecture
	plan.Tensors = append(plan.Tensors,
		requiredBERTTensor("classifier.weight", "classifier_weight", numLabels, cfg.HiddenSize),
		requiredBERTTensor("classifier.bias", "classifier_bias", numLabels),
	)
	return plan, nil
}

func validatePretrainedBERTRerankerWeights(plan PretrainedBERTImportPlan, weights WeightFile) error {
	for _, param := range plan.Tensors {
		tensor := weights.Weights[param.Role]
		if tensor == nil {
			if param.Required {
				return fmt.Errorf("BERT reranker missing %s", param.Name)
			}
			continue
		}
		if !slices.Equal(tensor.Shape, param.Shape) || tensor.Elements() != len(tensor.F32) {
			return fmt.Errorf("BERT reranker %s shape %v with %d values, want %v", param.Name, tensor.Shape, len(tensor.F32), param.Shape)
		}
		quantizedMatrix := len(param.Shape) == 2 && (tensor.DType == "q8" || tensor.DType == "q4")
		if tensor.DType != "f32" && !quantizedMatrix {
			return fmt.Errorf("BERT reranker %s has unsupported dtype %q", param.Name, tensor.DType)
		}
	}
	if (weights.Weights["pooler_weight"] == nil) != (weights.Weights["pooler_bias"] == nil) {
		return fmt.Errorf("BERT reranker pooler requires both pooler.dense.weight and pooler.dense.bias")
	}
	return nil
}

func (r *PretrainedBERTReranker) encodePair(query, document string) (HFWordPieceEncoding, error) {
	// A nonempty document string selects pair mode. Whitespace yields no pieces.
	if document == "" {
		document = " "
	}
	return r.tokenizer.EncodePair(query, document, HFWordPieceEncodeOptions{MaxLength: r.config.MaxPositionEmbeddings})
}

// Score returns the raw logit for a one-label classifier or the positive logit
// minus the negative logit for a two-label classifier (label 1 is positive).
func (r *PretrainedBERTReranker) Score(query, doc string) (float64, error) {
	if r == nil || r.tokenizer == nil {
		return 0, fmt.Errorf("BERT reranker is not loaded")
	}
	encoding, err := r.encodePair(query, doc)
	if err != nil {
		return 0, err
	}
	shape := []int{1, len(encoding.IDs)}
	positions := make([]int32, len(encoding.IDs))
	for i := range positions {
		positions[i] = int32(i)
	}
	inputIDs := backend.NewTensorI32(shape, encoding.IDs)
	positionIDs := backend.NewTensorI32(shape, positions)
	tokenTypeIDs := backend.NewTensorI32(shape, encoding.TokenTypeIDs)
	attentionMask := backend.NewTensorI32(shape, encoding.AttentionMask)
	epsilon := r.config.LayerNormEps
	if epsilon == 0 {
		epsilon = 1e-12
	}
	w := r.weights
	hidden, err := backend.BERTEmbeddingsReference(
		w["token_embeddings"], w["position_embeddings"], w["token_type_embeddings"],
		w["embedding_layernorm_weight"], w["embedding_layernorm_bias"], inputIDs, positionIDs, tokenTypeIDs, epsilon,
	)
	if err != nil {
		return 0, fmt.Errorf("BERT reranker embeddings: %w", err)
	}
	for layer := 0; layer < r.config.NumHiddenLayers; layer++ {
		prefix := fmt.Sprintf("encoder_layer_%d_", layer)
		hidden, err = backend.BERTEncoderLayerReference(hidden, attentionMask,
			w[prefix+"attention_query_weight"], w[prefix+"attention_query_bias"],
			w[prefix+"attention_key_weight"], w[prefix+"attention_key_bias"],
			w[prefix+"attention_value_weight"], w[prefix+"attention_value_bias"],
			w[prefix+"attention_output_weight"], w[prefix+"attention_output_bias"],
			w[prefix+"attention_layernorm_weight"], w[prefix+"attention_layernorm_bias"],
			w[prefix+"intermediate_weight"], w[prefix+"intermediate_bias"],
			w[prefix+"output_weight"], w[prefix+"output_bias"],
			w[prefix+"output_layernorm_weight"], w[prefix+"output_layernorm_bias"],
			r.config.NumAttentionHeads, epsilon, r.config.HiddenAct,
		)
		if err != nil {
			return 0, fmt.Errorf("BERT reranker encoder layer %d: %w", layer, err)
		}
	}
	cls := hidden.F32[:r.config.HiddenSize]
	if pooler := w["pooler_weight"]; pooler != nil {
		pooled := make([]float32, len(cls))
		for row := range pooled {
			pooled[row] = float32(math.Tanh(float64(bertRerankerLinearRow(cls, pooler, w["pooler_bias"], row))))
		}
		cls = pooled
	}
	classifier, bias := w["classifier_weight"], w["classifier_bias"]
	score := float64(bertRerankerLinearRow(cls, classifier, bias, 0))
	if classifier.Shape[0] == 2 {
		score = float64(bertRerankerLinearRow(cls, classifier, bias, 1)) - score
	}
	if math.IsNaN(score) || math.IsInf(score, 0) {
		return 0, fmt.Errorf("BERT reranker produced a non-finite score")
	}
	return score, nil
}

func bertRerankerLinearRow(input []float32, weight, bias *backend.Tensor, row int) float32 {
	sum := bias.F32[row]
	start := row * len(input)
	for col, value := range input {
		sum += value * weight.F32[start+col]
	}
	return sum
}

// ScoreWithProbability also returns the sigmoid of the single logit or the
// positive-class softmax probability for two logits.
func (r *PretrainedBERTReranker) ScoreWithProbability(query, doc string) (score, probability float64, err error) {
	score, err = r.Score(query, doc)
	if err != nil {
		return 0, 0, err
	}
	// The sigmoid of a logit difference is the two-class softmax.
	exp := math.Exp(-math.Abs(score))
	if score < 0 {
		return score, exp / (1 + exp), nil
	}
	return score, 1 / (1 + exp), nil
}

// Rerank scores every document and sorts by descending score. Ties preserve input order.
func (r *PretrainedBERTReranker) Rerank(query string, docs []string) ([]RerankResult, error) {
	results := make([]RerankResult, len(docs))
	for i, doc := range docs {
		score, probability, err := r.ScoreWithProbability(query, doc)
		if err != nil {
			return nil, fmt.Errorf("score document %d: %w", i, err)
		}
		results[i] = RerankResult{Index: i, Document: doc, Score: score, Probability: probability}
	}
	slices.SortStableFunc(results, func(a, b RerankResult) int {
		return cmp.Compare(b.Score, a.Score)
	})
	return results, nil
}
