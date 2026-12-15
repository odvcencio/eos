package eosruntime

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io/fs"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"m31labs.dev/eos/runtime/backend"
)

// MaskByteSpan identifies a semantic AST byte range within a CorpusSample.Text
// for AST-aware Masked Language Modeling (ast-mlm).
type MaskByteSpan struct {
	StartByte uint32 `json:"start_byte"`
	EndByte   uint32 `json:"end_byte"`
	Kind      string `json:"kind,omitempty"`
}

// CorpusSample holds one parsed training document from eos-code-corpus JSONL or raw text.
type CorpusSample struct {
	Text      string         `json:"text"`
	Language  string         `json:"language,omitempty"`
	MaskSpans []MaskByteSpan `json:"mask_spans,omitempty"`
	RepoCtx   string         `json:"repo_ctx,omitempty"`
	FIMPrefix string         `json:"fim_prefix,omitempty"`
	FIMSuffix string         `json:"fim_suffix,omitempty"`
	FIMMiddle string         `json:"fim_middle,omitempty"`
	File      string         `json:"file,omitempty"`
	Before    string         `json:"before,omitempty"`
	Task      string         `json:"task,omitempty"`
	Edit      string         `json:"edit,omitempty"`
}

// EmbedPairSample holds a query/positive training pair for contrastive embedder training.
type EmbedPairSample struct {
	Query         string  `json:"query"`
	Positive      string  `json:"positive"`
	TeacherMargin float32 `json:"teacher_margin,omitempty"`
	HasMargin     bool    `json:"-"`
}

// TrainedWeightsBundle stores reusable FP32 backbone weights, architecture metadata,
// and the embedded tokenizer.json for MLM -> Embedder transfer or offline export.
type TrainedWeightsBundle struct {
	Version       string               `json:"version"`
	Kind          string               `json:"kind"`
	Config        map[string]any       `json:"config"`
	TokenizerJSON []byte               `json:"tokenizer_json,omitempty"`
	Weights       map[string][]float32 `json:"weights"`
}

// NativeLMTrainConfig configures native Go+CUDA causal / Looped+SWA TLM training.
type NativeLMTrainConfig struct {
	Device                  string // cuda (default), metal or vulkan
	CorpusPaths             []string
	TokenizerPath           string
	InitHFDir               string
	OutPath                 string
	OutQ4Path               string
	OutHFDir                string
	ModelName               string
	Architecture            string
	WeightFormat            WeightQuantFormat
	GroupSize               int
	VocabSize               int
	Steps                   int
	WarmupSteps             int
	BatchSize               int
	GradAccumSteps          int
	SeqLen                  int
	ModelDim                int
	FFNDim                  int
	NumLayers               int
	NumQHeads               int
	NumKVHeads              int
	LoopStart               int
	LoopEnd                 int
	LoopPasses              int
	SlidingWindowSize       int
	GlobalLayerStride       int
	FinalLogitSoftcap       float64
	UseQKNorm               bool
	QATBits                 int
	QATGroupSize            int
	UseDocMask              bool
	RoPEScale               float64
	LRSchedule              string
	WSDDecayFrac            float64
	ValCorpusPaths          []string
	EvalEvery               int
	EvalBatches             int
	LearningRate            float32
	MinLearningRate         float32
	WeightDecay             float32
	MaxGradNorm             float32
	UseBF16                 bool
	ActivationCheckpointing bool
	UseCUDAGraph            bool
	TieEmbeddings           bool
	MaskPrompt              bool
	CheckpointOut           string
	ResumePath              string
	ResumeSchedule          bool
	TotalSteps              int
	CheckpointEvery         int
	Seed                    int64
}

// NativeLMTrainReport summarizes a completed TLM training run and sealed .mll exports.
type NativeLMTrainReport struct {
	Device              string  `json:"device"`
	MatMulCalls         int64   `json:"matmul_calls,omitempty"`
	MatMulBoundCalls    int64   `json:"matmul_bound_calls,omitempty"`
	MatMulUploadBytes   int64   `json:"matmul_upload_bytes,omitempty"`
	MatMulDownloadBytes int64   `json:"matmul_download_bytes,omitempty"`
	MatMulSeconds       float64 `json:"matmul_seconds,omitempty"`
	DeviceName          string  `json:"device_name,omitempty"`
	DeviceType          string  `json:"device_type,omitempty"`

	Status                  string                    `json:"status"`
	Steps                   int                       `json:"steps"`
	GlobalStep              int                       `json:"global_step"`
	ResumeCursor            int64                     `json:"resume_cursor,omitempty"`
	TokensProcessed         int64                     `json:"tokens_processed"`
	SessionSupervisedTokens int64                     `json:"session_supervised_tokens"`
	SupervisedTokensPerSec  float64                   `json:"supervised_tokens_per_sec"`
	SessionTokens           int64                     `json:"session_tokens,omitempty"`
	TokensPerSec            float64                   `json:"tokens_per_sec,omitempty"`
	InitialLoss             float32                   `json:"initial_loss"`
	FinalLoss               float32                   `json:"final_loss"`
	FinalValLoss            float32                   `json:"final_val_loss,omitempty"`
	FinalValPPL             float64                   `json:"final_val_ppl,omitempty"`
	BestValLoss             float32                   `json:"best_val_loss,omitempty"`
	FinalLR                 float32                   `json:"final_lr"`
	LRSchedule              string                    `json:"lr_schedule,omitempty"`
	UseQKNorm               bool                      `json:"use_qk_norm,omitempty"`
	QATBits                 int                       `json:"qat_bits,omitempty"`
	UseDocMask              bool                      `json:"use_doc_mask,omitempty"`
	VocabSize               int                       `json:"vocab_size"`
	LogicalLayers           int                       `json:"logical_layers"`
	PackedSequences         int                       `json:"packed_sequences"`
	OutputPath              string                    `json:"output_path"`
	OutputQ4Path            string                    `json:"output_q4_path,omitempty"`
	HFExportDir             string                    `json:"hf_export_dir,omitempty"`
	CheckpointPath          string                    `json:"checkpoint_path,omitempty"`
	ImportReport            PretrainedLMImportReport  `json:"import_report"`
	Q4ImportReport          *PretrainedLMImportReport `json:"q4_import_report,omitempty"`
	HFExportReport          *ExportHFReport           `json:"hf_export_report,omitempty"`
	ElapsedSeconds          float64                   `json:"elapsed_seconds"`
}

// NativeMLMTrainConfig configures bidirectional Masked Language Model pretraining on CUDA.
type NativeMLMTrainConfig struct {
	CorpusPaths             []string
	TokenizerPath           string
	OutCheckpoint           string
	OutWeightsPath          string
	OutHFDir                string
	VocabSize               int
	Steps                   int
	WarmupSteps             int
	BatchSize               int
	GradAccumSteps          int
	SeqLen                  int
	ModelDim                int
	FFNDim                  int
	NumLayers               int
	NumQHeads               int
	NumKVHeads              int
	LoopStart               int
	LoopEnd                 int
	LoopPasses              int
	SlidingWindowSize       int
	GlobalLayerStride       int
	UseRMSNorm              bool
	UseSwiGLU               bool
	UseBF16                 bool
	ActivationCheckpointing bool
	UseCUDAGraph            bool
	MaskProb                float64
	LearningRate            float32
	MinLearningRate         float32
	WeightDecay             float32
	MaxGradNorm             float32
	ResumePath              string
	Seed                    int64
}

// NativeMLMTrainReport summarizes a completed bidirectional MLM pretraining run.
type NativeMLMTrainReport struct {
	Status          string  `json:"status"`
	Steps           int     `json:"steps"`
	TokensProcessed int64   `json:"tokens_processed"`
	MaskedTokens    int64   `json:"masked_tokens"`
	ASTSpanSamples  int     `json:"ast_span_samples"`
	InitialLoss     float32 `json:"initial_loss"`
	FinalLoss       float32 `json:"final_loss"`
	FinalLR         float32 `json:"final_lr"`
	VocabSize       int     `json:"vocab_size"`
	LogicalLayers   int     `json:"logical_layers"`
	CheckpointPath  string  `json:"checkpoint_path,omitempty"`
	WeightsPath     string  `json:"weights_path,omitempty"`
	HFExportDir     string  `json:"hf_export_dir,omitempty"`
	ElapsedSeconds  float64 `json:"elapsed_seconds"`
}

// NativeEmbedFastTrainConfig configures contrastive Matryoshka/TurboQuant embedder training
// with optional warm-start transfer from an MLM checkpoint/weights bundle.
type NativeEmbedFastTrainConfig struct {
	PairPaths               []string
	TokenizerPath           string
	InitMLMPath             string
	OutPath                 string
	VocabSize               int
	Steps                   int
	BatchSize               int
	SeqLen                  int
	ModelDim                int
	FFNDim                  int
	NumLayers               int
	NumHeads                int
	NumKVHeads              int
	UseRMSNorm              bool
	UseSwiGLU               bool
	UseBF16                 bool
	ActivationCheckpointing bool
	Pooling                 string
	Temperature             float32
	MatryoshkaDims          []int
	TurboQuantNoiseBits     int
	LearningRate            float32
	WeightDecay             float32
	GradClip                float32
	Seed                    int64
}

// NativeEmbedFastTrainReport summarizes a completed FastEmbedderTrainer contrastive run.
type NativeEmbedFastTrainReport struct {
	Status             string  `json:"status"`
	Steps              int     `json:"steps"`
	PairsProcessed     int64   `json:"pairs_processed"`
	TokensProcessed    int64   `json:"tokens_processed"`
	TransferredTensors int     `json:"transferred_tensors"`
	InitialLoss        float32 `json:"initial_loss"`
	FinalLoss          float32 `json:"final_loss"`
	MeanPosCosine      float32 `json:"mean_pos_cosine"`
	MeanNegCosine      float32 `json:"mean_neg_cosine"`
	CosineSeparation   float32 `json:"cosine_separation"`
	OutputPath         string  `json:"output_path,omitempty"`
	ElapsedSeconds     float64 `json:"elapsed_seconds"`
}

// LoadCorpusSamples ingests eos-code-corpus JSONL files (ast-fim, repo-pack, git-edits, ast-mlm),
// generic {"text":...} JSONL, or raw source/text files and directories.
func LoadCorpusSamples(paths []string) ([]CorpusSample, error) {
	if len(paths) == 0 {
		return nil, fmt.Errorf("at least one corpus path is required")
	}
	var resolvedFiles []string
	for _, raw := range paths {
		p := strings.TrimSpace(raw)
		if p == "" {
			continue
		}
		info, err := os.Stat(p)
		if err != nil {
			return nil, fmt.Errorf("stat corpus %q: %w", p, err)
		}
		if !info.IsDir() {
			resolvedFiles = append(resolvedFiles, p)
			continue
		}
		err = filepath.WalkDir(p, func(sub string, d fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				return walkErr
			}
			if d.IsDir() {
				name := d.Name()
				if strings.HasPrefix(name, ".") && sub != p {
					return filepath.SkipDir
				}
				return nil
			}
			resolvedFiles = append(resolvedFiles, sub)
			return nil
		})
		if err != nil {
			return nil, fmt.Errorf("walk corpus dir %q: %w", p, err)
		}
	}
	sort.Strings(resolvedFiles)

	var samples []CorpusSample
	for _, filePath := range resolvedFiles {
		lower := strings.ToLower(filePath)
		if strings.HasSuffix(lower, ".jsonl") {
			recs, err := readJSONLCorpusFile(filePath)
			if err != nil {
				return nil, err
			}
			samples = append(samples, recs...)
			continue
		}
		raw, err := os.ReadFile(filePath)
		if err != nil {
			return nil, fmt.Errorf("read corpus file %q: %w", filePath, err)
		}
		text := string(raw)
		if strings.TrimSpace(text) != "" {
			samples = append(samples, CorpusSample{Text: text, File: filePath})
		}
	}
	if len(samples) == 0 {
		return nil, fmt.Errorf("no training samples loaded from %v", paths)
	}
	return samples, nil
}

func readJSONLCorpusFile(path string) ([]CorpusSample, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open corpus JSONL %q: %w", path, err)
	}
	defer f.Close()

	var out []CorpusSample
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 64*1024), 32*1024*1024)
	lineNo := 0
	for scanner.Scan() {
		lineNo++
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		if !strings.HasPrefix(line, "{") {
			out = append(out, CorpusSample{Text: line})
			continue
		}
		var rec CorpusSample
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			return nil, fmt.Errorf("%s:%d: parse JSONL record: %w", path, lineNo, err)
		}
		if rec.Text == "" {
			if rec.FIMPrefix != "" || rec.FIMSuffix != "" || rec.FIMMiddle != "" {
				rec.Text = fmt.Sprintf("<|repo_ctx|>%s\n<|fim_prefix|>%s<|fim_suffix|>%s<|fim_middle|>%s",
					rec.RepoCtx, rec.FIMPrefix, rec.FIMSuffix, rec.FIMMiddle)
			} else if rec.Before != "" || rec.Edit != "" {
				rec.Text = fmt.Sprintf("<|repo_ctx|>%s\n<|file|>%s\n<|before|>%s\n<|task|>%s\n<|edit|>%s",
					rec.RepoCtx, rec.File, rec.Before, rec.Task, rec.Edit)
			}
		}
		if strings.TrimSpace(rec.Text) != "" {
			out = append(out, rec)
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("scan corpus JSONL %q: %w", path, err)
	}
	return out, nil
}

// LoadEmbedPairSamples loads contrastive query/positive pairs from JSONL files.
func LoadEmbedPairSamples(paths []string) ([]EmbedPairSample, error) {
	if len(paths) == 0 {
		return nil, fmt.Errorf("at least one pairs JSONL path is required")
	}
	var out []EmbedPairSample
	for _, p := range paths {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		f, err := os.Open(p)
		if err != nil {
			return nil, fmt.Errorf("open pairs JSONL %q: %w", p, err)
		}
		scanner := bufio.NewScanner(f)
		scanner.Buffer(make([]byte, 0, 64*1024), 16*1024*1024)
		lineNo := 0
		for scanner.Scan() {
			lineNo++
			line := strings.TrimSpace(scanner.Text())
			if line == "" {
				continue
			}
			var raw struct {
				Query         string   `json:"query"`
				Anchor        string   `json:"anchor"`
				TextA         string   `json:"text_a"`
				Positive      string   `json:"positive"`
				Pos           string   `json:"pos"`
				TextB         string   `json:"text_b"`
				TeacherMargin *float32 `json:"teacher_margin"`
				Margin        *float32 `json:"margin"`
			}
			if err := json.Unmarshal([]byte(line), &raw); err != nil {
				f.Close()
				return nil, fmt.Errorf("%s:%d: parse pair JSONL: %w", p, lineNo, err)
			}
			q := firstNonEmpty(raw.Query, raw.Anchor, raw.TextA)
			pos := firstNonEmpty(raw.Positive, raw.Pos, raw.TextB)
			if strings.TrimSpace(q) == "" || strings.TrimSpace(pos) == "" {
				continue
			}
			sample := EmbedPairSample{Query: q, Positive: pos}
			if raw.TeacherMargin != nil {
				sample.TeacherMargin = *raw.TeacherMargin
				sample.HasMargin = true
			} else if raw.Margin != nil {
				sample.TeacherMargin = *raw.Margin
				sample.HasMargin = true
			}
			out = append(out, sample)
		}
		if err := scanner.Err(); err != nil {
			f.Close()
			return nil, fmt.Errorf("scan pairs JSONL %q: %w", p, err)
		}
		_ = f.Close()
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no valid query/positive pairs found in %v", paths)
	}
	return out, nil
}

func resolveOrTrainTokenizer(tokenizerPath string, texts []string, vocabSize int) ([]byte, *HFBPETokenizer, error) {
	if strings.TrimSpace(tokenizerPath) != "" {
		raw, err := os.ReadFile(tokenizerPath)
		if err != nil {
			return nil, nil, fmt.Errorf("read tokenizer %q: %w", tokenizerPath, err)
		}
		tok, err := LoadHFBPETokenizerFromBytes(raw)
		if err != nil {
			return nil, nil, fmt.Errorf("load tokenizer %q: %w", tokenizerPath, err)
		}
		return raw, tok, nil
	}
	if vocabSize <= 0 {
		vocabSize = 8192
	}
	minBase := 256 + len(DefaultCodeSpecialTokens())
	if vocabSize < minBase {
		vocabSize = minBase
	}
	return TrainByteBPETokenizer(ByteBPETrainConfig{
		Texts:         texts,
		VocabSize:     vocabSize,
		MinFreq:       2,
		SpecialTokens: DefaultCodeSpecialTokens(),
	})
}

func resolveSpecialTokenIDs(tok *HFBPETokenizer) (eosID, padID, maskID int32) {
	if id, ok := tok.EOSTokenID(); ok {
		eosID = id
	} else if id, ok := tok.TokenID("<|endoftext|>"); ok {
		eosID = id
	}
	if id, ok := tok.TokenID("<|pad|>"); ok {
		padID = id
	} else {
		padID = eosID
	}
	if id, ok := tok.TokenID("<|mask|>"); ok {
		maskID = id
	} else if id, ok := tok.TokenID("[MASK]"); ok {
		maskID = id
	} else {
		maskID = padID
	}
	return eosID, padID, maskID
}

var tlmPromptMarkers = []string{"<|im_start|>assistant\n", "<|fim_middle|>", "<|edit|>"}

func encodeTLMCorpusSample(
	s CorpusSample,
	tok *HFBPETokenizer,
	maskPrompt bool,
	eosID, fimMiddleID int32,
	hasFIMMiddle bool,
	editID int32,
	hasEdit bool,
) ([]int32, int) {
	if strings.TrimSpace(s.Text) == "" {
		return nil, -1
	}
	var ids []int32
	promptBoundary := -1

	if maskPrompt {
		markerIdx := -1
		markerLen := 0
		for _, m := range tlmPromptMarkers {
			if idx := strings.LastIndex(s.Text, m); idx >= 0 && idx+len(m) < len(s.Text) {
				markerIdx = idx
				markerLen = len(m)
				break
			}
		}
		if markerIdx >= 0 {
			splitAt := markerIdx + markerLen
			promptIDs := tok.Encode(s.Text[:splitAt])
			compIDs := tok.Encode(s.Text[splitAt:])
			if len(compIDs) == 0 || compIDs[len(compIDs)-1] != eosID {
				compIDs = append(compIDs, eosID)
			}
			ids = append(ids, promptIDs...)
			ids = append(ids, compIDs...)
			if len(promptIDs) > 0 {
				promptBoundary = len(promptIDs) - 1
			}
		}
	}

	if len(ids) == 0 {
		ids = tok.Encode(s.Text)
		if len(ids) == 0 {
			return nil, -1
		}
		if ids[len(ids)-1] != eosID {
			ids = append(ids, eosID)
		}
		if maskPrompt {
			for i := len(ids) - 1; i >= 0; i-- {
				if (hasFIMMiddle && ids[i] == fimMiddleID) || (hasEdit && ids[i] == editID) {
					promptBoundary = i
					break
				}
			}
		}
	}

	if maskPrompt && promptBoundary >= len(ids)-1 {
		promptBoundary = -1
	}
	return ids, promptBoundary
}

// packTLMSequences tokenizes samples, masks optional FIM/edit prompt prefixes with target=-100,
// and packs documents into fixed [numSeqs, seqLen] input/target sequences.
func packTLMSequences(samples []CorpusSample, tok *HFBPETokenizer, seqLen int, maskPrompt bool) ([]int32, []int32, int, error) {
	if seqLen <= 0 {
		return nil, nil, 0, fmt.Errorf("seqLen must be > 0, got %d", seqLen)
	}
	eosID, padID, _ := resolveSpecialTokenIDs(tok)
	fimMiddleID, hasFIMMiddle := tok.TokenID("<|fim_middle|>")
	editID, hasEdit := tok.TokenID("<|edit|>")

	encodeSample := func(s CorpusSample) ([]int32, int) {
		return encodeTLMCorpusSample(s, tok, maskPrompt, eosID, fimMiddleID, hasFIMMiddle, editID, hasEdit)
	}

	encoded := make([][]int32, len(samples))
	boundaries := make([]int, len(samples))
	if len(samples) >= 32 {
		workers := max(1, min(runtime.NumCPU(), len(samples)))
		var wg sync.WaitGroup
		wg.Add(workers)
		for w := 0; w < workers; w++ {
			go func(workerID int) {
				defer wg.Done()
				for i := workerID; i < len(samples); i += workers {
					encoded[i], boundaries[i] = encodeSample(samples[i])
				}
			}(w)
		}
		wg.Wait()
	} else {
		for i, s := range samples {
			encoded[i], boundaries[i] = encodeSample(s)
		}
	}

	var streamIn []int32
	var streamTgt []int32
	for idx, ids := range encoded {
		if len(ids) == 0 {
			continue
		}
		promptBoundary := boundaries[idx]
		for i := 0; i < len(ids); i++ {
			streamIn = append(streamIn, ids[i])
			var tgt int32 = -100
			if i+1 < len(ids) {
				if !maskPrompt || promptBoundary < 0 || (i+1) > promptBoundary {
					tgt = ids[i+1]
				}
			}
			streamTgt = append(streamTgt, tgt)
		}
	}

	if len(streamIn) == 0 {
		return nil, nil, 0, fmt.Errorf("corpus produced zero tokens")
	}

	var packedIn []int32
	var packedTgt []int32
	numSeqs := 0

	for off := 0; off < len(streamIn); off += seqLen {
		end := off + seqLen
		if end > len(streamIn) {
			end = len(streamIn)
		}
		chunkLen := end - off
		hasValid := false
		for i := off; i < end; i++ {
			if streamTgt[i] >= 0 {
				hasValid = true
				break
			}
		}
		if !hasValid && numSeqs > 0 {
			continue
		}
		blockIn := make([]int32, seqLen)
		blockTgt := make([]int32, seqLen)
		for i := range blockIn {
			blockIn[i] = padID
			blockTgt[i] = -100
		}
		copy(blockIn, streamIn[off:end])
		copy(blockTgt, streamTgt[off:end])
		// Fallback for degenerate 1-token corpus: keep at least one supervised target.
		if !hasValid && chunkLen >= 2 {
			blockTgt[0] = blockIn[1]
		}
		packedIn = append(packedIn, blockIn...)
		packedTgt = append(packedTgt, blockTgt...)
		numSeqs++
	}
	if numSeqs == 0 {
		return nil, nil, 0, fmt.Errorf("failed to pack any valid TLM sequences")
	}
	return packedIn, packedTgt, numSeqs, nil
}

func gatherBatchSlice(packedIn, packedTgt []int32, numSeqs, seqLen, cursor, batchSize int) (tokens, targets []int32, nextCursor int) {
	tokens = make([]int32, batchSize*seqLen)
	targets = make([]int32, batchSize*seqLen)
	for b := 0; b < batchSize; b++ {
		idx := (cursor + b) % numSeqs
		srcOff := idx * seqLen
		dstOff := b * seqLen
		copy(tokens[dstOff:dstOff+seqLen], packedIn[srcOff:srcOff+seqLen])
		copy(targets[dstOff:dstOff+seqLen], packedTgt[srcOff:srcOff+seqLen])
	}
	return tokens, targets, (cursor + batchSize) % numSeqs
}

func collectNonSpecialTokenIDs(tok *HFBPETokenizer) []int32 {
	vocabSize := tok.VocabSize()
	special := make(map[int32]bool)
	for _, s := range DefaultCodeSpecialTokens() {
		if id, ok := tok.TokenID(s); ok {
			special[id] = true
		}
	}
	for _, at := range tok.addedTokens {
		if at.Special {
			special[at.ID] = true
		}
	}
	out := make([]int32, 0, vocabSize)
	for id := int32(0); int(id) < vocabSize; id++ {
		if _, ok := tok.TokenString(id); !ok {
			continue
		}
		if !special[id] {
			out = append(out, id)
		}
	}
	if len(out) == 0 {
		for id := int32(0); int(id) < vocabSize; id++ {
			out = append(out, id)
		}
	}
	return out
}

// encodeWithASTMaskSpans encodes sample.Text and marks token positions originating from
// AST MaskSpans so MLM can preferentially mask semantic AST spans.
func encodeWithASTMaskSpans(sample CorpusSample, tok *HFBPETokenizer) ([]int32, []bool) {
	if len(sample.MaskSpans) == 0 {
		ids := tok.Encode(sample.Text)
		return ids, make([]bool, len(ids))
	}
	nBytes := len(sample.Text)
	spans := make([]MaskByteSpan, 0, len(sample.MaskSpans))
	for _, sp := range sample.MaskSpans {
		if int(sp.StartByte) < 0 || int(sp.EndByte) > nBytes || sp.StartByte >= sp.EndByte {
			continue
		}
		if !utf8.ValidString(sample.Text[sp.StartByte:sp.EndByte]) {
			continue
		}
		spans = append(spans, sp)
	}
	if len(spans) == 0 {
		ids := tok.Encode(sample.Text)
		return ids, make([]bool, len(ids))
	}
	sort.Slice(spans, func(i, j int) bool {
		if spans[i].StartByte != spans[j].StartByte {
			return spans[i].StartByte < spans[j].StartByte
		}
		return spans[i].EndByte < spans[j].EndByte
	})

	var ids []int32
	var inSpan []bool
	pos := 0
	for _, sp := range spans {
		s := int(sp.StartByte)
		e := int(sp.EndByte)
		if s < pos {
			continue
		}
		if s > pos {
			segIDs := tok.Encode(sample.Text[pos:s])
			ids = append(ids, segIDs...)
			for range segIDs {
				inSpan = append(inSpan, false)
			}
		}
		spanIDs := tok.Encode(sample.Text[s:e])
		ids = append(ids, spanIDs...)
		for range spanIDs {
			inSpan = append(inSpan, true)
		}
		pos = e
	}
	if pos < nBytes {
		tailIDs := tok.Encode(sample.Text[pos:])
		ids = append(ids, tailIDs...)
		for range tailIDs {
			inSpan = append(inSpan, false)
		}
	}
	return ids, inSpan
}

func buildMLMBatch(
	samples []CorpusSample,
	cursor int,
	batchSize, seqLen int,
	tok *HFBPETokenizer,
	nonSpecialIDs []int32,
	maskProb float64,
	rng *rand.Rand,
) (tokens, targets []int32, maskedCount, nextCursor int) {
	_, padID, maskID := resolveSpecialTokenIDs(tok)
	tokens = make([]int32, batchSize*seqLen)
	targets = make([]int32, batchSize*seqLen)
	for i := range tokens {
		tokens[i] = padID
		targets[i] = -100
	}

	for b := 0; b < batchSize; b++ {
		sample := samples[(cursor+b)%len(samples)]
		ids, inSpan := encodeWithASTMaskSpans(sample, tok)
		if len(ids) == 0 {
			continue
		}
		if len(ids) > seqLen {
			ids = ids[:seqLen]
			inSpan = inSpan[:seqLen]
		}
		validLen := len(ids)
		off := b * seqLen
		copy(tokens[off:off+validLen], ids)

		targetMasks := int(math.Round(float64(validLen) * maskProb))
		if targetMasks < 1 {
			targetMasks = 1
		}
		if targetMasks > validLen {
			targetMasks = validLen
		}

		var spanIndices []int
		var otherIndices []int
		for i := 0; i < validLen; i++ {
			if inSpan[i] {
				spanIndices = append(spanIndices, i)
			} else {
				otherIndices = append(otherIndices, i)
			}
		}
		rng.Shuffle(len(spanIndices), func(i, j int) { spanIndices[i], spanIndices[j] = spanIndices[j], spanIndices[i] })
		rng.Shuffle(len(otherIndices), func(i, j int) { otherIndices[i], otherIndices[j] = otherIndices[j], otherIndices[i] })

		candidates := append(spanIndices, otherIndices...)
		chosen := candidates[:targetMasks]

		for _, pos := range chosen {
			orig := ids[pos]
			targets[off+pos] = orig
			maskedCount++
			r := rng.Float64()
			switch {
			case r < 0.8:
				tokens[off+pos] = maskID
			case r < 0.9:
				tokens[off+pos] = nonSpecialIDs[rng.Intn(len(nonSpecialIDs))]
			default:
				tokens[off+pos] = orig
			}
		}
	}
	return tokens, targets, maskedCount, (cursor + batchSize) % len(samples)
}

func cosineWarmupLR(baseLR, minLR float32, step, warmupSteps, totalSteps int) float32 {
	if baseLR <= 0 {
		return 1e-4
	}
	if minLR < 0 {
		minLR = 0
	}
	if totalSteps <= 1 {
		return baseLR
	}
	if warmupSteps > 0 && step < warmupSteps {
		return baseLR * float32(step+1) / float32(warmupSteps)
	}
	decaySteps := totalSteps - warmupSteps
	if decaySteps <= 0 {
		return baseLR
	}
	progress := float64(step-warmupSteps) / float64(decaySteps)
	if progress < 0 {
		progress = 0
	}
	if progress > 1 {
		progress = 1
	}
	coeff := 0.5 * (1.0 + math.Cos(math.Pi*progress))
	return minLR + (baseLR-minLR)*float32(coeff)
}

// scheduledLR computes either standard cosine-with-warmup ("cosine") or
// Warmup-Stable-Decay ("wsd") learning rate. WSD holds baseLR on a flat plateau
// after warmup and decays smoothly over the final wsdDecayFrac of totalSteps,
// making multi-session Colab runs and Q4-QAT cooldown branching effortless.
func scheduledLR(schedule string, baseLR, minLR float32, step, warmupSteps, totalSteps int, wsdDecayFrac float64) float32 {
	if strings.EqualFold(strings.TrimSpace(schedule), "wsd") {
		if baseLR <= 0 {
			return 1e-4
		}
		if minLR < 0 {
			minLR = 0
		}
		if totalSteps <= 1 {
			return baseLR
		}
		if warmupSteps > 0 && step < warmupSteps {
			return baseLR * float32(step+1) / float32(warmupSteps)
		}
		if wsdDecayFrac < 0 {
			wsdDecayFrac = 0
		}
		if wsdDecayFrac > 1 {
			wsdDecayFrac = 1
		}
		decaySteps := int(math.Round(float64(totalSteps) * wsdDecayFrac))
		maxDecay := totalSteps - warmupSteps
		if decaySteps > maxDecay {
			decaySteps = maxDecay
		}
		if decaySteps <= 0 {
			return baseLR
		}
		decayStart := totalSteps - decaySteps
		if step < decayStart {
			return baseLR
		}
		var progress float64
		if decaySteps <= 1 {
			progress = 1.0
		} else {
			progress = float64(step-decayStart) / float64(decaySteps-1)
		}
		if progress < 0 {
			progress = 0
		}
		if progress > 1 {
			progress = 1
		}
		coeff := 0.5 * (1.0 + math.Cos(math.Pi*progress))
		return minLR + (baseLR-minLR)*float32(coeff)
	}
	return cosineWarmupLR(baseLR, minLR, step, warmupSteps, totalSteps)
}

func computeBatchDocIDs(tokens []int32, batchSize, seqLen int, eosID int32) []int32 {
	docIDs := make([]int32, batchSize*seqLen)
	for b := 0; b < batchSize; b++ {
		off := b * seqLen
		var doc int32
		for i := 0; i < seqLen; i++ {
			docIDs[off+i] = doc
			if tokens[off+i] == eosID {
				doc++
			}
		}
	}
	return docIDs
}

type prefetchedLMBatch struct {
	tokens     []int32
	targets    []int32
	docIDs     []int32
	nextCursor int64
	err        error
}

type lmBatchPrefetcher struct {
	ch     chan prefetchedLMBatch
	stopCh chan struct{}
	doneCh chan struct{}
}

func startLMBatchPrefetcher(
	startCursor int64,
	batchSize, seqLen int,
	useDocMask bool,
	eosID int32,
	readFn func(cursor int64) ([]int32, []int32, int64, error),
) *lmBatchPrefetcher {
	p := &lmBatchPrefetcher{
		ch:     make(chan prefetchedLMBatch, 2),
		stopCh: make(chan struct{}),
		doneCh: make(chan struct{}),
	}
	go func() {
		defer close(p.doneCh)
		cur := startCursor
		for {
			toks, tgts, nextCur, err := readFn(cur)
			var docs []int32
			if err == nil && useDocMask {
				docs = computeBatchDocIDs(toks, batchSize, seqLen, eosID)
			}
			item := prefetchedLMBatch{
				tokens:     toks,
				targets:    tgts,
				docIDs:     docs,
				nextCursor: nextCur,
				err:        err,
			}
			select {
			case p.ch <- item:
				if err != nil {
					return
				}
				cur = nextCur
			case <-p.stopCh:
				return
			}
		}
	}()
	return p
}

func (p *lmBatchPrefetcher) Next() (prefetchedLMBatch, error) {
	item := <-p.ch
	return item, item.err
}

func (p *lmBatchPrefetcher) Close() {
	if p == nil {
		return
	}
	close(p.stopCh)
	<-p.doneCh
}

func computeLogicalLayers(numLayers, loopStart, loopEnd, loopPasses int) int {
	if loopPasses <= 1 || loopEnd <= loopStart {
		return numLayers
	}
	return loopStart + (loopEnd-loopStart)*loopPasses + (numLayers - loopEnd)
}

// RunNativeLMTraining runs native Go+CUDA causal/Looped+SWA TLM training on eos-code-corpus
// or raw text, and seals the resulting model into an XPLM .mll package.
func RunNativeLMTraining(cfg NativeLMTrainConfig) (NativeLMTrainReport, error) {
	started := time.Now()
	if cfg.OutPath == "" {
		return NativeLMTrainReport{}, fmt.Errorf("OutPath is required")
	}
	if cfg.Steps <= 0 {
		cfg.Steps = 100
	}
	if cfg.BatchSize <= 0 {
		cfg.BatchSize = 4
	}
	if cfg.GradAccumSteps <= 0 {
		cfg.GradAccumSteps = 1
	}
	if cfg.SeqLen <= 0 {
		cfg.SeqLen = 256
	}
	if cfg.ModelDim <= 0 {
		cfg.ModelDim = 256
	}
	if cfg.FFNDim <= 0 {
		cfg.FFNDim = cfg.ModelDim * 4
	}
	if cfg.NumLayers <= 0 {
		cfg.NumLayers = 4
	}
	if cfg.NumQHeads <= 0 {
		cfg.NumQHeads = 4
	}
	if cfg.NumKVHeads <= 0 {
		cfg.NumKVHeads = cfg.NumQHeads
	}
	if cfg.LearningRate <= 0 {
		cfg.LearningRate = 3e-4
	}
	if cfg.MinLearningRate <= 0 {
		cfg.MinLearningRate = cfg.LearningRate * 0.1
	}
	if cfg.MaxGradNorm < 0 {
		cfg.MaxGradNorm = 0
	} else if cfg.MaxGradNorm == 0 {
		cfg.MaxGradNorm = 1.0
	}
	if cfg.WeightFormat == "" {
		cfg.WeightFormat = WeightFormatQ8
	}
	if cfg.GroupSize <= 0 {
		cfg.GroupSize = defaultLinearWeightGroupSize
	}
	if cfg.WarmupSteps <= 0 && cfg.Steps >= 10 {
		cfg.WarmupSteps = max(1, cfg.Steps/10)
	}
	lrSchedule := strings.ToLower(strings.TrimSpace(cfg.LRSchedule))
	if lrSchedule == "" {
		lrSchedule = "cosine"
	}
	if lrSchedule != "cosine" && lrSchedule != "wsd" {
		return NativeLMTrainReport{}, fmt.Errorf("unsupported lr_schedule %q (supported: cosine, wsd)", cfg.LRSchedule)
	}
	wsdDecayFrac := cfg.WSDDecayFrac
	if lrSchedule == "wsd" && wsdDecayFrac < 0 {
		wsdDecayFrac = 0.15
	}
	if cfg.QATBits != 0 && cfg.QATBits != 4 {
		return NativeLMTrainReport{}, fmt.Errorf("unsupported qat_bits %d (supported: 0 or 4)", cfg.QATBits)
	}
	qatGroupSize := cfg.QATGroupSize
	if cfg.QATBits == 4 && qatGroupSize <= 0 {
		qatGroupSize = cfg.GroupSize
	}
	scheduleTotalSteps := cfg.TotalSteps
	if scheduleTotalSteps <= 0 {
		scheduleTotalSteps = cfg.Steps
	} else if cfg.Steps > scheduleTotalSteps {
		scheduleTotalSteps = cfg.Steps
	}

	tokPath := cfg.TokenizerPath
	if strings.TrimSpace(tokPath) == "" && strings.TrimSpace(cfg.InitHFDir) != "" {
		cand := filepath.Join(cfg.InitHFDir, "tokenizer.json")
		if _, statErr := os.Stat(cand); statErr == nil {
			tokPath = cand
		}
	}

	var (
		tokBytes  []byte
		tok       *HFBPETokenizer
		vocabSize int
		shardDS   *TokenShardDataset
		packedIn  []int32
		packedTgt []int32
		numSeqs   int
	)
	logicalLayers := computeLogicalLayers(cfg.NumLayers, cfg.LoopStart, cfg.LoopEnd, cfg.LoopPasses)
	shuffleSeed := cfg.Seed
	if shuffleSeed == 0 {
		shuffleSeed = 42
	}

	if IsTokenShardCorpus(cfg.CorpusPaths) {
		if strings.TrimSpace(tokPath) == "" {
			return NativeLMTrainReport{}, fmt.Errorf("--tokenizer is required when training from .etok token shard corpus")
		}
		var err error
		tokBytes, tok, err = resolveOrTrainTokenizer(tokPath, nil, cfg.VocabSize)
		if err != nil {
			return NativeLMTrainReport{}, err
		}
		vocabSize = tok.VocabSize()
		shardDS, err = OpenTokenShardDataset(cfg.CorpusPaths, cfg.SeqLen, shuffleSeed)
		if err != nil {
			return NativeLMTrainReport{}, err
		}
		defer shardDS.Close()
		if shardDS.VocabSize() != vocabSize {
			return NativeLMTrainReport{}, fmt.Errorf("shard vocab_size=%d mismatches tokenizer vocab_size=%d", shardDS.VocabSize(), vocabSize)
		}
		if shardDS.TotalSequences() > int64(math.MaxInt32) {
			numSeqs = math.MaxInt32
		} else {
			numSeqs = int(shardDS.TotalSequences())
		}
		fmt.Fprintf(os.Stderr, "[train-lm] streaming %d .etok shards (%d tokens, %d sequences, seq_len=%d, vocab=%d, logical_layers=%d)\n",
			shardDS.ShardCount(), shardDS.TotalTokens(), shardDS.TotalSequences(), cfg.SeqLen, vocabSize, logicalLayers)
	} else {
		samples, err := LoadCorpusSamples(cfg.CorpusPaths)
		if err != nil {
			return NativeLMTrainReport{}, err
		}
		texts := make([]string, len(samples))
		for i, s := range samples {
			texts[i] = s.Text
		}
		tokBytes, tok, err = resolveOrTrainTokenizer(tokPath, texts, cfg.VocabSize)
		if err != nil {
			return NativeLMTrainReport{}, err
		}
		vocabSize = tok.VocabSize()

		packedIn, packedTgt, numSeqs, err = packTLMSequences(samples, tok, cfg.SeqLen, cfg.MaskPrompt)
		if err != nil {
			return NativeLMTrainReport{}, err
		}
		if numSeqs > 1 {
			seqRng := rand.New(rand.NewSource(shuffleSeed))
			tmpIn := make([]int32, cfg.SeqLen)
			tmpTgt := make([]int32, cfg.SeqLen)
			for i := numSeqs - 1; i > 0; i-- {
				j := seqRng.Intn(i + 1)
				if i == j {
					continue
				}
				iOff := i * cfg.SeqLen
				jOff := j * cfg.SeqLen
				copy(tmpIn, packedIn[iOff:iOff+cfg.SeqLen])
				copy(packedIn[iOff:iOff+cfg.SeqLen], packedIn[jOff:jOff+cfg.SeqLen])
				copy(packedIn[jOff:jOff+cfg.SeqLen], tmpIn)
				copy(tmpTgt, packedTgt[iOff:iOff+cfg.SeqLen])
				copy(packedTgt[iOff:iOff+cfg.SeqLen], packedTgt[jOff:jOff+cfg.SeqLen])
				copy(packedTgt[jOff:jOff+cfg.SeqLen], tmpTgt)
			}
		}
		fmt.Fprintf(os.Stderr, "[train-lm] packed %d sequences (seq_len=%d, vocab=%d, logical_layers=%d, mask_prompt=%v) in %s\n",
			numSeqs, cfg.SeqLen, vocabSize, logicalLayers, cfg.MaskPrompt, time.Since(started).Round(time.Millisecond))
	}

	normEps := 1e-6
	ropeBase := 1000000.0
	if strings.TrimSpace(cfg.InitHFDir) != "" {
		if hfCfg, err := readOptionalHFInitParams(cfg.InitHFDir); err == nil {
			if hfCfg.RMSNormEps > 0 {
				normEps = hfCfg.RMSNormEps
			}
			if hfCfg.RopeTheta > 0 {
				ropeBase = hfCfg.RopeTheta
			}
		}
	}

	engCfg := backend.FastTransformerConfig{
		VocabSize:               vocabSize,
		MaxSeqLen:               cfg.SeqLen,
		MaxBatchSize:            cfg.BatchSize,
		ModelDim:                cfg.ModelDim,
		FFNDim:                  cfg.FFNDim,
		NumLayers:               cfg.NumLayers,
		NumQHeads:               cfg.NumQHeads,
		NumKVHeads:              cfg.NumKVHeads,
		LoopStart:               cfg.LoopStart,
		LoopEnd:                 cfg.LoopEnd,
		LoopPasses:              cfg.LoopPasses,
		SlidingWindowSize:       cfg.SlidingWindowSize,
		GlobalLayerStride:       cfg.GlobalLayerStride,
		FinalLogitSoftcap:       float32(cfg.FinalLogitSoftcap),
		UseQKNorm:               cfg.UseQKNorm,
		QATBits:                 cfg.QATBits,
		QATGroupSize:            qatGroupSize,
		UseDocMask:              cfg.UseDocMask,
		Causal:                  true,
		UseRMSNorm:              true,
		UseSwiGLU:               true,
		UseBF16:                 cfg.UseBF16,
		ActivationCheckpointing: cfg.ActivationCheckpointing,
		UseCUDAGraph:            cfg.UseCUDAGraph,
		TieEmbeddings:           cfg.TieEmbeddings,
		NormEps:                 float32(normEps),
		RoPEBase:                float32(ropeBase),
		RoPEScale:               float32(cfg.RoPEScale),
		LearningRate:            cfg.LearningRate,
		WeightDecay:             cfg.WeightDecay,
		Beta1:                   0.9,
		Beta2:                   0.95,
		AdamEps:                 1e-8,
		MaxGradNorm:             cfg.MaxGradNorm,
	}

	device := cfg.Device
	if device == "" {
		device = "cuda"
	}
	engine, err := openCausalTrainEngine(device, engCfg, shuffleSeed)
	if err != nil {
		return NativeLMTrainReport{}, fmt.Errorf("init FastTransformerEngine: %w", err)
	}
	defer engine.Close()

	if strings.TrimSpace(cfg.InitHFDir) != "" {
		hfWeights, err := loadHFSafeTensorsForEngine(cfg.InitHFDir, engCfg)
		if err != nil {
			return NativeLMTrainReport{}, fmt.Errorf("load --init-hf %q: %w", cfg.InitHFDir, err)
		}
		if err := engine.LoadWeightsF32(hfWeights); err != nil {
			return NativeLMTrainReport{}, fmt.Errorf("LoadWeightsF32 from --init-hf %q: %w", cfg.InitHFDir, err)
		}
	}

	startStep := 0
	var cursor int64
	var tokensProcessed int64
	if cfg.ResumePath != "" {
		if err := engine.LoadCheckpoint(cfg.ResumePath); err != nil {
			return NativeLMTrainReport{}, fmt.Errorf("resume checkpoint %q: %w", cfg.ResumePath, err)
		}
		if cfg.ResumeSchedule {
			if st, ok, stateErr := readLMCheckpointState(cfg.ResumePath); stateErr != nil {
				return NativeLMTrainReport{}, stateErr
			} else if ok {
				startStep = st.GlobalStep
				cursor = st.Cursor
				tokensProcessed = st.TokensProcessed
				if st.TotalSteps > scheduleTotalSteps {
					scheduleTotalSteps = st.TotalSteps
				}
				fmt.Fprintf(os.Stderr, "[train-lm] resumed schedule at step=%d/%d cursor=%d tokens=%d\n",
					startStep, scheduleTotalSteps, cursor, tokensProcessed)
			}
		}
	}

	eosID, _, _ := resolveSpecialTokenIDs(tok)

	// Optional held-out validation dataset for periodic EvalLoss checks.
	var (
		valShardDS   *TokenShardDataset
		valPackedIn  []int32
		valPackedTgt []int32
		valNumSeqs   int
	)
	if len(cfg.ValCorpusPaths) > 0 {
		if IsTokenShardCorpus(cfg.ValCorpusPaths) {
			var valErr error
			valShardDS, valErr = OpenTokenShardDataset(cfg.ValCorpusPaths, cfg.SeqLen, shuffleSeed+1009)
			if valErr != nil {
				return NativeLMTrainReport{}, fmt.Errorf("open val shard corpus: %w", valErr)
			}
			defer valShardDS.Close()
			if valShardDS.VocabSize() != vocabSize {
				return NativeLMTrainReport{}, fmt.Errorf("val shard vocab_size=%d mismatches tokenizer vocab_size=%d", valShardDS.VocabSize(), vocabSize)
			}
			valNumSeqs = int(min(valShardDS.TotalSequences(), int64(math.MaxInt32)))
		} else {
			valSamples, valErr := LoadCorpusSamples(cfg.ValCorpusPaths)
			if valErr != nil {
				return NativeLMTrainReport{}, fmt.Errorf("load val corpus: %w", valErr)
			}
			valPackedIn, valPackedTgt, valNumSeqs, valErr = packTLMSequences(valSamples, tok, cfg.SeqLen, cfg.MaskPrompt)
			if valErr != nil {
				return NativeLMTrainReport{}, fmt.Errorf("pack val corpus: %w", valErr)
			}
		}
	}
	evalBatches := cfg.EvalBatches
	if evalBatches <= 0 {
		evalBatches = 8
	}
	runValEval := func() (float32, float64, error) {
		if valShardDS == nil && valNumSeqs == 0 {
			return 0, 0, nil
		}
		var vCur int64
		var lossSum float64
		var validSum int
		for eb := 0; eb < evalBatches; eb++ {
			var bTok, bTgt []int32
			if valShardDS != nil {
				var err error
				bTok, bTgt, vCur, err = valShardDS.ReadBatch(vCur, cfg.BatchSize)
				if err != nil {
					return 0, 0, err
				}
			} else {
				var nextC int
				bTok, bTgt, nextC = gatherBatchSlice(valPackedIn, valPackedTgt, valNumSeqs, cfg.SeqLen, int(vCur), cfg.BatchSize)
				vCur = int64(nextC)
			}
			if cfg.UseDocMask {
				docs := computeBatchDocIDs(bTok, cfg.BatchSize, cfg.SeqLen, eosID)
				if err := engine.SetDocIDs(docs, cfg.BatchSize, cfg.SeqLen); err != nil {
					return 0, 0, err
				}
			}
			bloss, vcnt, err := engine.EvalLoss(bTok, bTgt, cfg.BatchSize, cfg.SeqLen)
			if err != nil {
				return 0, 0, err
			}
			if vcnt > 0 {
				lossSum += float64(bloss) * float64(vcnt)
				validSum += vcnt
			}
		}
		if validSum == 0 {
			return 0, 0, nil
		}
		meanNLL := lossSum / float64(validSum)
		ppl := math.Exp(math.Min(meanNLL, 20.0))
		return float32(meanNLL), ppl, nil
	}

	prefetcher := startLMBatchPrefetcher(cursor, cfg.BatchSize, cfg.SeqLen, cfg.UseDocMask, eosID, func(c int64) ([]int32, []int32, int64, error) {
		if shardDS != nil {
			return shardDS.ReadBatch(c, cfg.BatchSize)
		}
		bTok, bTgt, nextCur := gatherBatchSlice(packedIn, packedTgt, numSeqs, cfg.SeqLen, int(c), cfg.BatchSize)
		return bTok, bTgt, int64(nextCur), nil
	})
	defer prefetcher.Close()

	var initialLoss, finalLoss, finalLR float32
	var finalValLoss, bestValLoss float32
	var finalValPPL float64
	hasValResult := false
	trainStarted := time.Now()
	stepsExecuted := 0
	var sessionTokens, sessionSupervisedTokens int64
	lastCompletedStep := startStep

	for step := startStep; step < cfg.Steps; step++ {
		lr := scheduledLR(lrSchedule, cfg.LearningRate, cfg.MinLearningRate, step, cfg.WarmupSteps, scheduleTotalSteps, wsdDecayFrac)
		finalLR = lr
		if err := engine.SetLearningRate(lr); err != nil {
			return NativeLMTrainReport{}, fmt.Errorf("step %d SetLearningRate: %w", step, err)
		}

		var stepLoss float32
		if engCfg.UseCUDAGraph && cfg.GradAccumSteps == 1 {
			batch, batchErr := prefetcher.Next()
			if batchErr != nil {
				return NativeLMTrainReport{}, fmt.Errorf("step %d batch: %w", step, batchErr)
			}
			cursor = batch.nextCursor
			if cfg.UseDocMask {
				if err := engine.SetDocIDs(batch.docIDs, cfg.BatchSize, cfg.SeqLen); err != nil {
					return NativeLMTrainReport{}, fmt.Errorf("step %d SetDocIDs: %w", step, err)
				}
			}
			res, err := engine.TrainStep(batch.tokens, batch.targets, cfg.BatchSize, cfg.SeqLen)
			if err != nil {
				return NativeLMTrainReport{}, fmt.Errorf("step %d TrainStep: %w", step, err)
			}
			stepLoss = res.Loss
			for _, target := range batch.targets {
				if target >= 0 {
					sessionSupervisedTokens++
				}
			}
			tokDelta := int64(cfg.BatchSize * cfg.SeqLen)
			tokensProcessed += tokDelta
			sessionTokens += tokDelta
		} else {
			if err := engine.ZeroGrads(); err != nil {
				return NativeLMTrainReport{}, fmt.Errorf("step %d ZeroGrads: %w", step, err)
			}
			var lossSum float64
			var validSum int
			for acc := 0; acc < cfg.GradAccumSteps; acc++ {
				batch, batchErr := prefetcher.Next()
				if batchErr != nil {
					return NativeLMTrainReport{}, fmt.Errorf("step %d accum %d batch: %w", step, acc, batchErr)
				}
				cursor = batch.nextCursor
				if cfg.UseDocMask {
					if err := engine.SetDocIDs(batch.docIDs, cfg.BatchSize, cfg.SeqLen); err != nil {
						return NativeLMTrainReport{}, fmt.Errorf("step %d accum %d SetDocIDs: %w", step, acc, err)
					}
				}
				microLoss, validCnt, err := engine.AccumulateGradients(batch.tokens, batch.targets, cfg.BatchSize, cfg.SeqLen)
				if err != nil {
					return NativeLMTrainReport{}, fmt.Errorf("step %d accum %d: %w", step, acc, err)
				}
				lossSum += float64(microLoss) * float64(max(1, validCnt))
				validSum += validCnt
				sessionSupervisedTokens += int64(validCnt)
				tokDelta := int64(cfg.BatchSize * cfg.SeqLen)
				tokensProcessed += tokDelta
				sessionTokens += tokDelta
			}
			gradScale := float32(1.0) / float32(cfg.GradAccumSteps)
			if _, err := engine.StepOptimizer(gradScale); err != nil {
				return NativeLMTrainReport{}, fmt.Errorf("step %d StepOptimizer: %w", step, err)
			}
			if validSum > 0 {
				stepLoss = float32(lossSum / float64(validSum))
			}
		}

		if stepsExecuted == 0 {
			initialLoss = stepLoss
		}
		finalLoss = stepLoss
		stepsExecuted++
		lastCompletedStep = step + 1

		if step == startStep || (step+1)%25 == 0 || step == cfg.Steps-1 {
			elapsed := time.Since(trainStarted)
			tokPerSec := 0.0
			if elapsed.Seconds() > 0 {
				tokPerSec = float64(sessionTokens) / elapsed.Seconds()
			}
			fmt.Fprintf(os.Stderr, "[train-lm] step %d/%d loss=%.4f lr=%.2e tok/s=%.0f elapsed=%s\n",
				step+1, scheduleTotalSteps, stepLoss, lr, tokPerSec, elapsed.Round(time.Millisecond))
		}

		if (valShardDS != nil || valNumSeqs > 0) && (step == cfg.Steps-1 || (cfg.EvalEvery > 0 && (step+1)%cfg.EvalEvery == 0)) {
			vLoss, vPPL, valErr := runValEval()
			if valErr != nil {
				return NativeLMTrainReport{}, fmt.Errorf("step %d EvalLoss: %w", step, valErr)
			}
			finalValLoss = vLoss
			finalValPPL = vPPL
			if !hasValResult || vLoss < bestValLoss {
				bestValLoss = vLoss
				hasValResult = true
			}
			fmt.Fprintf(os.Stderr, "[train-lm] eval step %d/%d val_loss=%.4f val_ppl=%.2f best_val_loss=%.4f\n",
				step+1, scheduleTotalSteps, vLoss, vPPL, bestValLoss)
		}

		if cfg.CheckpointOut != "" && cfg.CheckpointEvery > 0 && (step+1)%cfg.CheckpointEvery == 0 {
			if err := engine.ExportCheckpoint(cfg.CheckpointOut); err != nil {
				return NativeLMTrainReport{}, fmt.Errorf("step %d ExportCheckpoint: %w", step, err)
			}
			if err := writeLMCheckpointState(cfg.CheckpointOut, lmTrainCheckpointState{
				GlobalStep:      step + 1,
				Cursor:          cursor,
				TokensProcessed: tokensProcessed,
				TotalSteps:      scheduleTotalSteps,
				SeqLen:          cfg.SeqLen,
				BatchSize:       cfg.BatchSize,
				GradAccumSteps:  cfg.GradAccumSteps,
				Seed:            shuffleSeed,
				ShardDataset:    shardDS != nil,
			}); err != nil {
				return NativeLMTrainReport{}, fmt.Errorf("step %d writeLMCheckpointState: %w", step, err)
			}
			fmt.Fprintf(os.Stderr, "[train-lm] saved checkpoint %s at step %d\n", cfg.CheckpointOut, step+1)
		}
	}

	if cfg.CheckpointOut != "" {
		if err := os.MkdirAll(filepath.Dir(cfg.CheckpointOut), 0o755); err != nil {
			return NativeLMTrainReport{}, err
		}
		if err := engine.ExportCheckpoint(cfg.CheckpointOut); err != nil {
			return NativeLMTrainReport{}, fmt.Errorf("final ExportCheckpoint: %w", err)
		}
		if err := writeLMCheckpointState(cfg.CheckpointOut, lmTrainCheckpointState{
			GlobalStep:      lastCompletedStep,
			Cursor:          cursor,
			TokensProcessed: tokensProcessed,
			TotalSteps:      scheduleTotalSteps,
			SeqLen:          cfg.SeqLen,
			BatchSize:       cfg.BatchSize,
			GradAccumSteps:  cfg.GradAccumSteps,
			Seed:            shuffleSeed,
			ShardDataset:    shardDS != nil,
		}); err != nil {
			return NativeLMTrainReport{}, fmt.Errorf("final writeLMCheckpointState: %w", err)
		}
	}

	weights, err := engine.ExportWeightsF32()
	if err != nil {
		return NativeLMTrainReport{}, fmt.Errorf("ExportWeightsF32: %w", err)
	}

	decCfg := DecoderConfig{
		ModelType:             "eos_tlm",
		VocabSize:             vocabSize,
		HiddenSize:            cfg.ModelDim,
		IntermediateSize:      cfg.FFNDim,
		NumHiddenLayers:       cfg.NumLayers,
		NumAttentionHeads:     cfg.NumQHeads,
		NumKeyValueHeads:      cfg.NumKVHeads,
		HeadDim:               cfg.ModelDim / cfg.NumQHeads,
		MaxPositionEmbeddings: max(cfg.SeqLen, 2048),
		RMSNormEps:            normEps,
		RopeTheta:             ropeBase,
		TieWordEmbeddings:     cfg.TieEmbeddings,
		UseQKNorm:             cfg.UseQKNorm,
		EOSTokenID:            &eosID,
		EOSTokenIDs:           []int32{eosID},
		LoopStart:             cfg.LoopStart,
		LoopEnd:               cfg.LoopEnd,
		LoopPasses:            cfg.LoopPasses,
		SlidingWindowSize:     cfg.SlidingWindowSize,
		GlobalLayerStride:     cfg.GlobalLayerStride,
		FinalLogitSoftcap:     cfg.FinalLogitSoftcap,
	}

	importReport, err := ExportDecoderModelToMLL(ExportDecoderMLLOptions{
		OutPath:       cfg.OutPath,
		ModelName:     cfg.ModelName,
		Architecture:  cfg.Architecture,
		Config:        decCfg,
		Weights:       weights,
		TokenizerJSON: tokBytes,
		WeightFormat:  cfg.WeightFormat,
		GroupSize:     cfg.GroupSize,
	})
	if err != nil {
		return NativeLMTrainReport{}, fmt.Errorf("ExportDecoderModelToMLL: %w", err)
	}

	var q4Report *PretrainedLMImportReport
	if cfg.OutQ4Path != "" {
		rep, err := ExportDecoderModelToMLL(ExportDecoderMLLOptions{
			OutPath:       cfg.OutQ4Path,
			ModelName:     cfg.ModelName,
			Architecture:  cfg.Architecture,
			Config:        decCfg,
			Weights:       weights,
			TokenizerJSON: tokBytes,
			WeightFormat:  WeightFormatQ4,
			GroupSize:     cfg.GroupSize,
		})
		if err != nil {
			return NativeLMTrainReport{}, fmt.Errorf("ExportDecoderModelToMLL q4: %w", err)
		}
		q4Report = &rep
	}

	var hfReport *ExportHFReport
	if strings.TrimSpace(cfg.OutHFDir) != "" {
		rep, err := ExportMLLToHuggingFace(ExportHFOptions{
			ModelPath: cfg.OutPath,
			OutDir:    cfg.OutHFDir,
			DType:     "bf16",
			License:   "apache-2.0",
		})
		if err != nil {
			return NativeLMTrainReport{}, fmt.Errorf("ExportMLLToHuggingFace: %w", err)
		}
		hfReport = &rep
	}

	sessionElapsed := time.Since(trainStarted).Seconds()
	sessionTokPerSec := 0.0
	if sessionElapsed > 0 {
		sessionTokPerSec = float64(sessionTokens) / sessionElapsed
	}

	var calls, boundCalls, uploadBytes, downloadBytes int64
	var matmulSeconds float64
	var deviceName, deviceType string
	if portable, ok := engine.(*deviceLM); ok {
		stats := portable.device.Stats()
		calls = stats.RunCalls
		boundCalls = stats.BoundRightCalls + stats.BoundLeftCalls
		uploadBytes = stats.UploadedBytes + stats.RunUploadedBytes
		downloadBytes = stats.RunDownloadedBytes
		matmulSeconds = float64(stats.RunNanos+stats.BindNanos) / 1e9
		if id, ok := portable.device.(interface{ DeviceName() string }); ok {
			deviceName = id.DeviceName()
		}
		if id, ok := portable.device.(interface{ DeviceType() string }); ok {
			deviceType = id.DeviceType()
		}
	}
	return NativeLMTrainReport{
		Device: device, MatMulCalls: calls, MatMulBoundCalls: boundCalls,
		MatMulUploadBytes: uploadBytes, MatMulDownloadBytes: downloadBytes, MatMulSeconds: matmulSeconds,
		DeviceName: deviceName, DeviceType: deviceType,
		SessionSupervisedTokens: sessionSupervisedTokens,
		SupervisedTokensPerSec:  float64(sessionSupervisedTokens) / math.Max(sessionElapsed, 1e-9),
		Status:                  "ok",
		Steps:                   stepsExecuted,
		GlobalStep:              lastCompletedStep,
		ResumeCursor:            cursor,
		TokensProcessed:         tokensProcessed,
		SessionTokens:           sessionTokens,
		TokensPerSec:            sessionTokPerSec,
		InitialLoss:             initialLoss,
		FinalLoss:               finalLoss,
		FinalValLoss:            finalValLoss,
		FinalValPPL:             finalValPPL,
		BestValLoss:             bestValLoss,
		FinalLR:                 finalLR,
		LRSchedule:              lrSchedule,
		UseQKNorm:               cfg.UseQKNorm,
		QATBits:                 cfg.QATBits,
		UseDocMask:              cfg.UseDocMask,
		VocabSize:               vocabSize,
		LogicalLayers:           computeLogicalLayers(cfg.NumLayers, cfg.LoopStart, cfg.LoopEnd, cfg.LoopPasses),
		PackedSequences:         numSeqs,
		OutputPath:              cfg.OutPath,
		OutputQ4Path:            cfg.OutQ4Path,
		HFExportDir:             cfg.OutHFDir,
		CheckpointPath:          cfg.CheckpointOut,
		ImportReport:            importReport,
		Q4ImportReport:          q4Report,
		HFExportReport:          hfReport,
		ElapsedSeconds:          time.Since(started).Seconds(),
	}, nil
}

type hfInitConfigParams struct {
	RMSNormEps float64 `json:"rms_norm_eps"`
	RopeTheta  float64 `json:"rope_theta"`
}

func readOptionalHFInitParams(dir string) (hfInitConfigParams, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return hfInitConfigParams{}, err
	}
	var out hfInitConfigParams
	if err := json.Unmarshal(raw, &out); err != nil {
		return hfInitConfigParams{}, err
	}
	return out, nil
}

// loadHFSafeTensorsForEngine loads Hugging Face safetensors weights from dir into
// the FP32 parameter map expected by FastTransformerEngine.LoadWeightsF32.
func loadHFSafeTensorsForEngine(dir string, cfg backend.FastTransformerConfig) (map[string][]float32, error) {
	collection, err := readLMSafeTensorsCollectionFromDir(dir)
	if err != nil {
		return nil, fmt.Errorf("read safetensors in %q: %w", dir, err)
	}
	tensorDir := filepath.Dir(collection.Path)

	d := cfg.ModelDim
	ffn := cfg.FFNDim
	if cfg.NumQHeads <= 0 || d%cfg.NumQHeads != 0 {
		return nil, fmt.Errorf("invalid ModelDim=%d NumQHeads=%d", d, cfg.NumQHeads)
	}
	headDim := d / cfg.NumQHeads
	qDim := cfg.NumQHeads * headDim
	kvDim := cfg.NumKVHeads * headDim

	requested := make([]string, 0, 3+cfg.NumLayers*9)
	requested = append(requested, "model.embed_tokens.weight", "model.norm.weight")
	hasLMHead := false
	if !cfg.TieEmbeddings {
		if _, ok := collection.Tensors["lm_head.weight"]; ok {
			requested = append(requested, "lm_head.weight")
			hasLMHead = true
		}
	}
	for l := 0; l < cfg.NumLayers; l++ {
		prefix := fmt.Sprintf("model.layers.%d.", l)
		requested = append(requested,
			prefix+"input_layernorm.weight",
			prefix+"post_attention_layernorm.weight",
			prefix+"self_attn.q_proj.weight",
			prefix+"self_attn.k_proj.weight",
			prefix+"self_attn.v_proj.weight",
			prefix+"self_attn.o_proj.weight",
			prefix+"mlp.down_proj.weight",
		)
		if cfg.UseQKNorm {
			requested = append(requested, prefix+"self_attn.q_norm.weight", prefix+"self_attn.k_norm.weight")
		}
		if _, ok := collection.Tensors[prefix+"mlp.gate_up_proj.weight"]; ok {
			requested = append(requested, prefix+"mlp.gate_up_proj.weight")
		} else {
			requested = append(requested, prefix+"mlp.gate_proj.weight", prefix+"mlp.up_proj.weight")
		}
	}

	loaded, err := LoadSafeTensorFloat32Data(collection, tensorDir, requested)
	if err != nil {
		return nil, err
	}

	checkTensor := func(name string, wantShape ...int) ([]float32, error) {
		td, ok := loaded[name]
		if !ok {
			return nil, fmt.Errorf("missing HF tensor %q", name)
		}
		if len(td.Shape) != len(wantShape) {
			return nil, fmt.Errorf("HF tensor %q rank = %d (%v), want %v", name, len(td.Shape), td.Shape, wantShape)
		}
		wantLen := 1
		for i, dim := range wantShape {
			if int(td.Shape[i]) != dim {
				return nil, fmt.Errorf("HF tensor %q shape = %v, want %v", name, td.Shape, wantShape)
			}
			wantLen *= dim
		}
		if len(td.Values) != wantLen {
			return nil, fmt.Errorf("HF tensor %q len = %d, want %d", name, len(td.Values), wantLen)
		}
		return td.Values, nil
	}

	weights := make(map[string][]float32, 3+cfg.NumLayers*8)
	tokEmbed, err := checkTensor("model.embed_tokens.weight", cfg.VocabSize, d)
	if err != nil {
		return nil, err
	}
	weights["tok_embed"] = tokEmbed

	finalNorm, err := checkTensor("model.norm.weight", d)
	if err != nil {
		return nil, err
	}
	weights["final_norm_w"] = finalNorm

	if !cfg.TieEmbeddings {
		if hasLMHead {
			lmHead, err := checkTensor("lm_head.weight", cfg.VocabSize, d)
			if err != nil {
				return nil, err
			}
			weights["lm_head"] = lmHead
		} else {
			weights["lm_head"] = append([]float32(nil), tokEmbed...)
		}
	}

	for l := 0; l < cfg.NumLayers; l++ {
		hfPrefix := fmt.Sprintf("model.layers.%d.", l)
		engPrefix := fmt.Sprintf("layer.%d.", l)

		if weights[engPrefix+"norm1_w"], err = checkTensor(hfPrefix+"input_layernorm.weight", d); err != nil {
			return nil, err
		}
		if weights[engPrefix+"norm2_w"], err = checkTensor(hfPrefix+"post_attention_layernorm.weight", d); err != nil {
			return nil, err
		}
		if weights[engPrefix+"wq"], err = checkTensor(hfPrefix+"self_attn.q_proj.weight", qDim, d); err != nil {
			return nil, err
		}
		if weights[engPrefix+"wk"], err = checkTensor(hfPrefix+"self_attn.k_proj.weight", kvDim, d); err != nil {
			return nil, err
		}
		if weights[engPrefix+"wv"], err = checkTensor(hfPrefix+"self_attn.v_proj.weight", kvDim, d); err != nil {
			return nil, err
		}
		if weights[engPrefix+"wo"], err = checkTensor(hfPrefix+"self_attn.o_proj.weight", d, qDim); err != nil {
			return nil, err
		}
		if weights[engPrefix+"wdown"], err = checkTensor(hfPrefix+"mlp.down_proj.weight", d, ffn); err != nil {
			return nil, err
		}
		if cfg.UseQKNorm {
			if weights[engPrefix+"q_norm"], err = checkTensor(hfPrefix+"self_attn.q_norm.weight", headDim); err != nil {
				return nil, err
			}
			if weights[engPrefix+"k_norm"], err = checkTensor(hfPrefix+"self_attn.k_norm.weight", headDim); err != nil {
				return nil, err
			}
		}

		if _, hasFused := loaded[hfPrefix+"mlp.gate_up_proj.weight"]; hasFused {
			fused, err := checkTensor(hfPrefix+"mlp.gate_up_proj.weight", 2*ffn, d)
			if err != nil {
				return nil, err
			}
			weights[engPrefix+"wgate_up"] = fused
		} else {
			gate, err := checkTensor(hfPrefix+"mlp.gate_proj.weight", ffn, d)
			if err != nil {
				return nil, err
			}
			up, err := checkTensor(hfPrefix+"mlp.up_proj.weight", ffn, d)
			if err != nil {
				return nil, err
			}
			fused := make([]float32, 2*ffn*d)
			copy(fused[:ffn*d], gate)
			copy(fused[ffn*d:], up)
			weights[engPrefix+"wgate_up"] = fused
		}
	}

	return weights, nil
}

// RunNativeMLMTraining runs bidirectional Masked Language Model training on CUDA with
// random or AST-span masking (ast-mlm MaskSpans) and saves reusable backbone weights.
func RunNativeMLMTraining(cfg NativeMLMTrainConfig) (NativeMLMTrainReport, error) {
	started := time.Now()
	if cfg.OutCheckpoint == "" && cfg.OutWeightsPath == "" && cfg.OutHFDir == "" {
		return NativeMLMTrainReport{}, fmt.Errorf("OutCheckpoint, OutWeightsPath, or OutHFDir is required")
	}
	if cfg.Steps <= 0 {
		cfg.Steps = 100
	}
	if cfg.BatchSize <= 0 {
		cfg.BatchSize = 4
	}
	if cfg.GradAccumSteps <= 0 {
		cfg.GradAccumSteps = 1
	}
	if cfg.SeqLen <= 0 {
		cfg.SeqLen = 256
	}
	if cfg.ModelDim <= 0 {
		cfg.ModelDim = 256
	}
	if cfg.FFNDim <= 0 {
		cfg.FFNDim = cfg.ModelDim * 4
	}
	if cfg.NumLayers <= 0 {
		cfg.NumLayers = 4
	}
	if cfg.NumQHeads <= 0 {
		cfg.NumQHeads = 4
	}
	if cfg.NumKVHeads <= 0 {
		cfg.NumKVHeads = cfg.NumQHeads
	}
	if cfg.MaskProb <= 0 || cfg.MaskProb >= 1 {
		cfg.MaskProb = 0.15
	}
	if cfg.LearningRate <= 0 {
		cfg.LearningRate = 3e-4
	}
	if cfg.MinLearningRate <= 0 {
		cfg.MinLearningRate = cfg.LearningRate * 0.1
	}
	if cfg.MaxGradNorm == 0 {
		cfg.MaxGradNorm = 1.0
	}
	if cfg.WarmupSteps <= 0 && cfg.Steps >= 10 {
		cfg.WarmupSteps = max(1, cfg.Steps/10)
	}
	seed := cfg.Seed
	if seed == 0 {
		seed = 42
	}

	samples, err := LoadCorpusSamples(cfg.CorpusPaths)
	if err != nil {
		return NativeMLMTrainReport{}, err
	}
	astSpanSamples := 0
	texts := make([]string, len(samples))
	for i, s := range samples {
		texts[i] = s.Text
		if len(s.MaskSpans) > 0 {
			astSpanSamples++
		}
	}
	tokBytes, tok, err := resolveOrTrainTokenizer(cfg.TokenizerPath, texts, cfg.VocabSize)
	if err != nil {
		return NativeMLMTrainReport{}, err
	}
	vocabSize := tok.VocabSize()
	nonSpecialIDs := collectNonSpecialTokenIDs(tok)

	engCfg := backend.FastTransformerConfig{
		VocabSize:               vocabSize,
		MaxSeqLen:               cfg.SeqLen,
		MaxBatchSize:            cfg.BatchSize,
		ModelDim:                cfg.ModelDim,
		FFNDim:                  cfg.FFNDim,
		NumLayers:               cfg.NumLayers,
		NumQHeads:               cfg.NumQHeads,
		NumKVHeads:              cfg.NumKVHeads,
		LoopStart:               cfg.LoopStart,
		LoopEnd:                 cfg.LoopEnd,
		LoopPasses:              cfg.LoopPasses,
		SlidingWindowSize:       cfg.SlidingWindowSize,
		GlobalLayerStride:       cfg.GlobalLayerStride,
		Causal:                  false,
		UseRMSNorm:              cfg.UseRMSNorm,
		UseSwiGLU:               cfg.UseSwiGLU,
		UseBF16:                 cfg.UseBF16,
		ActivationCheckpointing: cfg.ActivationCheckpointing,
		UseCUDAGraph:            cfg.UseCUDAGraph && cfg.GradAccumSteps == 1,
		TieEmbeddings:           true,
		NormEps:                 1e-5,
		RoPEBase:                10000.0,
		LearningRate:            cfg.LearningRate,
		WeightDecay:             cfg.WeightDecay,
		Beta1:                   0.9,
		Beta2:                   0.999,
		AdamEps:                 1e-8,
		MaxGradNorm:             cfg.MaxGradNorm,
	}

	engine, err := backend.NewFastTransformerEngine(engCfg)
	if err != nil {
		return NativeMLMTrainReport{}, fmt.Errorf("init FastTransformerEngine (MLM): %w", err)
	}
	defer engine.Close()

	if cfg.ResumePath != "" {
		if err := engine.LoadCheckpoint(cfg.ResumePath); err != nil {
			return NativeMLMTrainReport{}, fmt.Errorf("resume MLM checkpoint %q: %w", cfg.ResumePath, err)
		}
	}

	rng := rand.New(rand.NewSource(seed))
	cursor := 0
	var initialLoss, finalLoss, finalLR float32
	var tokensProcessed, totalMasked int64

	for step := 0; step < cfg.Steps; step++ {
		lr := cosineWarmupLR(cfg.LearningRate, cfg.MinLearningRate, step, cfg.WarmupSteps, cfg.Steps)
		finalLR = lr
		if err := engine.SetLearningRate(lr); err != nil {
			return NativeMLMTrainReport{}, fmt.Errorf("step %d SetLearningRate: %w", step, err)
		}

		var stepLoss float32
		if engCfg.UseCUDAGraph && cfg.GradAccumSteps == 1 {
			bTok, bTgt, masked, nextCur := buildMLMBatch(samples, cursor, cfg.BatchSize, cfg.SeqLen, tok, nonSpecialIDs, cfg.MaskProb, rng)
			cursor = nextCur
			totalMasked += int64(masked)
			res, err := engine.TrainStep(bTok, bTgt, cfg.BatchSize, cfg.SeqLen)
			if err != nil {
				return NativeMLMTrainReport{}, fmt.Errorf("step %d TrainStep: %w", step, err)
			}
			stepLoss = res.Loss
			tokensProcessed += int64(cfg.BatchSize * cfg.SeqLen)
		} else {
			if err := engine.ZeroGrads(); err != nil {
				return NativeMLMTrainReport{}, fmt.Errorf("step %d ZeroGrads: %w", step, err)
			}
			var lossSum float64
			var validSum int
			for acc := 0; acc < cfg.GradAccumSteps; acc++ {
				bTok, bTgt, masked, nextCur := buildMLMBatch(samples, cursor, cfg.BatchSize, cfg.SeqLen, tok, nonSpecialIDs, cfg.MaskProb, rng)
				cursor = nextCur
				totalMasked += int64(masked)
				microLoss, validCnt, err := engine.AccumulateGradients(bTok, bTgt, cfg.BatchSize, cfg.SeqLen)
				if err != nil {
					return NativeMLMTrainReport{}, fmt.Errorf("step %d accum %d: %w", step, acc, err)
				}
				lossSum += float64(microLoss) * float64(max(1, validCnt))
				validSum += validCnt
				tokensProcessed += int64(cfg.BatchSize * cfg.SeqLen)
			}
			gradScale := float32(1.0) / float32(cfg.GradAccumSteps)
			if _, err := engine.StepOptimizer(gradScale); err != nil {
				return NativeMLMTrainReport{}, fmt.Errorf("step %d StepOptimizer: %w", step, err)
			}
			if validSum > 0 {
				stepLoss = float32(lossSum / float64(validSum))
			}
		}
		if step == 0 {
			initialLoss = stepLoss
		}
		finalLoss = stepLoss
		if step == 0 || (step+1)%50 == 0 || step == cfg.Steps-1 {
			fmt.Fprintf(os.Stderr, "[train-mlm] step %d/%d loss=%.4f lr=%.2e elapsed=%s\n",
				step+1, cfg.Steps, stepLoss, lr, time.Since(started).Round(time.Millisecond))
		}
	}

	if cfg.OutCheckpoint != "" {
		if err := os.MkdirAll(filepath.Dir(cfg.OutCheckpoint), 0o755); err != nil {
			return NativeMLMTrainReport{}, err
		}
		if err := engine.ExportCheckpoint(cfg.OutCheckpoint); err != nil {
			return NativeMLMTrainReport{}, fmt.Errorf("ExportCheckpoint: %w", err)
		}
	}

	weights, err := engine.ExportWeightsF32()
	if err != nil {
		return NativeMLMTrainReport{}, fmt.Errorf("ExportWeightsF32: %w", err)
	}

	weightsOutPath := cfg.OutWeightsPath
	if weightsOutPath == "" && cfg.OutCheckpoint != "" {
		weightsOutPath = cfg.OutCheckpoint + ".weights.json"
	}
	if weightsOutPath != "" {
		bundle := TrainedWeightsBundle{
			Version: "eos/trained-weights/v1",
			Kind:    "mlm",
			Config: map[string]any{
				"vocab_size":          vocabSize,
				"max_seq_len":         cfg.SeqLen,
				"model_dim":           cfg.ModelDim,
				"ffn_dim":             cfg.FFNDim,
				"num_layers":          cfg.NumLayers,
				"num_q_heads":         cfg.NumQHeads,
				"num_kv_heads":        cfg.NumKVHeads,
				"use_rms_norm":        cfg.UseRMSNorm,
				"use_swiglu":          cfg.UseSwiGLU,
				"loop_start":          cfg.LoopStart,
				"loop_end":            cfg.LoopEnd,
				"loop_passes":         cfg.LoopPasses,
				"sliding_window_size": cfg.SlidingWindowSize,
				"global_layer_stride": cfg.GlobalLayerStride,
			},
			TokenizerJSON: tokBytes,
			Weights:       weights,
		}
		if err := writeTrainedWeightsBundle(weightsOutPath, bundle); err != nil {
			return NativeMLMTrainReport{}, err
		}
	}

	if cfg.OutHFDir != "" {
		if err := exportMLMToHFDir(cfg.OutHFDir, engCfg, tokBytes, weights); err != nil {
			return NativeMLMTrainReport{}, err
		}
	}

	return NativeMLMTrainReport{
		Status:          "ok",
		Steps:           cfg.Steps,
		TokensProcessed: tokensProcessed,
		MaskedTokens:    totalMasked,
		ASTSpanSamples:  astSpanSamples,
		InitialLoss:     initialLoss,
		FinalLoss:       finalLoss,
		FinalLR:         finalLR,
		VocabSize:       vocabSize,
		LogicalLayers:   computeLogicalLayers(cfg.NumLayers, cfg.LoopStart, cfg.LoopEnd, cfg.LoopPasses),
		CheckpointPath:  cfg.OutCheckpoint,
		WeightsPath:     weightsOutPath,
		HFExportDir:     cfg.OutHFDir,
		ElapsedSeconds:  time.Since(started).Seconds(),
	}, nil
}

// RunNativeEmbedFastTraining trains a contrastive Matryoshka/TurboQuant embedder using
// FastEmbedderTrainer, optionally warm-starting matching backbone weights from an MLM checkpoint.
func RunNativeEmbedFastTraining(cfg NativeEmbedFastTrainConfig) (NativeEmbedFastTrainReport, error) {
	started := time.Now()
	if cfg.Steps <= 0 {
		cfg.Steps = 100
	}
	if cfg.BatchSize <= 0 {
		cfg.BatchSize = 8
	}
	if cfg.SeqLen <= 0 {
		cfg.SeqLen = 128
	}
	if cfg.ModelDim <= 0 {
		cfg.ModelDim = 256
	}
	if cfg.FFNDim <= 0 {
		cfg.FFNDim = cfg.ModelDim * 4
	}
	if cfg.NumLayers <= 0 {
		cfg.NumLayers = 4
	}
	if cfg.NumHeads <= 0 {
		cfg.NumHeads = 4
	}
	if cfg.NumKVHeads <= 0 {
		cfg.NumKVHeads = cfg.NumHeads
	}
	if cfg.Pooling == "" {
		cfg.Pooling = "masked_mean"
	}
	if cfg.Temperature <= 0 {
		cfg.Temperature = 0.05
	}
	if cfg.LearningRate <= 0 {
		cfg.LearningRate = 5e-4
	}
	if cfg.GradClip <= 0 {
		cfg.GradClip = 1.0
	}
	if len(cfg.MatryoshkaDims) == 0 {
		cfg.MatryoshkaDims = []int{cfg.ModelDim}
	}

	pairs, err := LoadEmbedPairSamples(cfg.PairPaths)
	if err != nil {
		return NativeEmbedFastTrainReport{}, err
	}

	var mlmBundle *TrainedWeightsBundle
	if cfg.InitMLMPath != "" {
		bundle, err := loadMLMWeightsForTransfer(cfg.InitMLMPath, cfg)
		if err != nil {
			return NativeEmbedFastTrainReport{}, fmt.Errorf("load --init-mlm %q: %w", cfg.InitMLMPath, err)
		}
		mlmBundle = bundle
	}

	var tokBytes []byte
	var tok *HFBPETokenizer
	if cfg.TokenizerPath != "" {
		tokBytes, tok, err = resolveOrTrainTokenizer(cfg.TokenizerPath, nil, cfg.VocabSize)
		if err != nil {
			return NativeEmbedFastTrainReport{}, err
		}
	} else if mlmBundle != nil && len(mlmBundle.TokenizerJSON) > 0 {
		tokBytes = mlmBundle.TokenizerJSON
		tok, err = LoadHFBPETokenizerFromBytes(tokBytes)
		if err != nil {
			return NativeEmbedFastTrainReport{}, fmt.Errorf("load tokenizer from MLM bundle: %w", err)
		}
	} else {
		texts := make([]string, 0, len(pairs)*2)
		for _, p := range pairs {
			texts = append(texts, p.Query, p.Positive)
		}
		tokBytes, tok, err = resolveOrTrainTokenizer("", texts, cfg.VocabSize)
		if err != nil {
			return NativeEmbedFastTrainReport{}, err
		}
	}
	vocabSize := tok.VocabSize()

	trainerCfg := backend.FastEmbedderTrainConfig{
		VocabSize:               vocabSize,
		MaxSeqLen:               cfg.SeqLen,
		MaxBatchSize:            cfg.BatchSize,
		ModelDim:                cfg.ModelDim,
		FFNDim:                  cfg.FFNDim,
		NumLayers:               cfg.NumLayers,
		NumHeads:                cfg.NumHeads,
		NumKVHeads:              cfg.NumKVHeads,
		UseBF16:                 cfg.UseBF16,
		UseRMSNorm:              cfg.UseRMSNorm,
		UseSwiGLU:               cfg.UseSwiGLU,
		ActivationCheckpointing: cfg.ActivationCheckpointing,
		NormEps:                 1e-5,
		RoPEBase:                10000.0,
		Pooling:                 cfg.Pooling,
		Temperature:             cfg.Temperature,
		MatryoshkaDims:          cfg.MatryoshkaDims,
		TurboQuantNoiseBits:     cfg.TurboQuantNoiseBits,
		LearningRate:            cfg.LearningRate,
		WeightDecay:             cfg.WeightDecay,
		GradClip:                cfg.GradClip,
		InitSeed:                cfg.Seed,
	}

	trainer, err := backend.NewFastEmbedderTrainer(trainerCfg)
	if err != nil {
		return NativeEmbedFastTrainReport{}, fmt.Errorf("init FastEmbedderTrainer: %w", err)
	}
	defer trainer.Close()

	transferred := 0
	if mlmBundle != nil {
		dstWeights, err := trainer.ExportWeightsF32()
		if err != nil {
			return NativeEmbedFastTrainReport{}, fmt.Errorf("ExportWeightsF32 before transfer: %w", err)
		}
		for k, dst := range dstWeights {
			if src, ok := mlmBundle.Weights[k]; ok && len(src) == len(dst) {
				copy(dst, src)
				transferred++
			}
		}
		if transferred == 0 {
			return NativeEmbedFastTrainReport{}, fmt.Errorf("no matching backbone weights transferred from %q (check --dim, --ffn, --layers, --use-rms-norm, --use-swiglu)", cfg.InitMLMPath)
		}
		if err := trainer.LoadWeightsF32(dstWeights); err != nil {
			return NativeEmbedFastTrainReport{}, fmt.Errorf("LoadWeightsF32 after MLM transfer: %w", err)
		}
	}

	_, padID, _ := resolveSpecialTokenIDs(tok)
	cursor := 0
	var initialLoss, finalLoss, lastPosCos, lastNegCos float32
	var pairsProcessed, tokensProcessed int64

	for step := 0; step < cfg.Steps; step++ {
		qTok, qMask, pTok, pMask, margins, nextCur := buildEmbedPairBatch(pairs, cursor, cfg.BatchSize, cfg.SeqLen, tok, padID)
		cursor = nextCur

		metrics, err := trainer.StepContrastive(qTok, qMask, pTok, pMask, cfg.BatchSize, cfg.SeqLen, margins)
		if err != nil {
			return NativeEmbedFastTrainReport{}, fmt.Errorf("step %d StepContrastive: %w", step, err)
		}
		if step == 0 {
			initialLoss = metrics.Loss
		}
		finalLoss = metrics.Loss
		lastPosCos = metrics.MeanPosCosine
		lastNegCos = metrics.MeanNegCosine
		pairsProcessed += int64(metrics.PairsProcessed)
		tokensProcessed += int64(metrics.TokensProcessed)
		if step == 0 || (step+1)%50 == 0 || step == cfg.Steps-1 {
			fmt.Fprintf(os.Stderr, "[train-embed-fast] step %d/%d loss=%.4f pos=%.3f neg=%.3f sep=%.3f elapsed=%s\n",
				step+1, cfg.Steps, metrics.Loss, metrics.MeanPosCosine, metrics.MeanNegCosine,
				metrics.MeanPosCosine-metrics.MeanNegCosine, time.Since(started).Round(time.Millisecond))
		}
	}

	if cfg.OutPath != "" {
		weights, err := trainer.ExportWeightsF32()
		if err != nil {
			return NativeEmbedFastTrainReport{}, fmt.Errorf("ExportWeightsF32: %w", err)
		}
		bundle := TrainedWeightsBundle{
			Version: "eos/trained-weights/v1",
			Kind:    "embedder",
			Config: map[string]any{
				"vocab_size":            vocabSize,
				"max_seq_len":           cfg.SeqLen,
				"model_dim":             cfg.ModelDim,
				"ffn_dim":               cfg.FFNDim,
				"num_layers":            cfg.NumLayers,
				"num_heads":             cfg.NumHeads,
				"num_kv_heads":          cfg.NumKVHeads,
				"use_rms_norm":          cfg.UseRMSNorm,
				"use_swiglu":            cfg.UseSwiGLU,
				"pooling":               cfg.Pooling,
				"matryoshka_dims":       cfg.MatryoshkaDims,
				"turboquant_noise_bits": cfg.TurboQuantNoiseBits,
			},
			TokenizerJSON: tokBytes,
			Weights:       weights,
		}
		if err := writeTrainedWeightsBundle(cfg.OutPath, bundle); err != nil {
			return NativeEmbedFastTrainReport{}, err
		}
	}

	return NativeEmbedFastTrainReport{
		Status:             "ok",
		Steps:              cfg.Steps,
		PairsProcessed:     pairsProcessed,
		TokensProcessed:    tokensProcessed,
		TransferredTensors: transferred,
		InitialLoss:        initialLoss,
		FinalLoss:          finalLoss,
		MeanPosCosine:      lastPosCos,
		MeanNegCosine:      lastNegCos,
		CosineSeparation:   lastPosCos - lastNegCos,
		OutputPath:         cfg.OutPath,
		ElapsedSeconds:     time.Since(started).Seconds(),
	}, nil
}

func buildEmbedPairBatch(
	pairs []EmbedPairSample,
	cursor, batchSize, seqLen int,
	tok *HFBPETokenizer,
	padID int32,
) (qTok, qMask, pTok, pMask []int32, margins []float32, nextCursor int) {
	n := batchSize * seqLen
	qTok = make([]int32, n)
	qMask = make([]int32, n)
	pTok = make([]int32, n)
	pMask = make([]int32, n)
	for i := 0; i < n; i++ {
		qTok[i] = padID
		pTok[i] = padID
	}

	hasAllMargins := true
	margins = make([]float32, batchSize)

	encodeInto := func(text string, dstTok, dstMask []int32, rowOff int) {
		ids := tok.Encode(text)
		if len(ids) > seqLen {
			ids = ids[:seqLen]
		}
		for i, id := range ids {
			dstTok[rowOff+i] = id
			dstMask[rowOff+i] = 1
		}
		if len(ids) == 0 {
			dstMask[rowOff] = 1
		}
	}

	for b := 0; b < batchSize; b++ {
		pair := pairs[(cursor+b)%len(pairs)]
		off := b * seqLen
		encodeInto(pair.Query, qTok, qMask, off)
		encodeInto(pair.Positive, pTok, pMask, off)
		if pair.HasMargin {
			margins[b] = pair.TeacherMargin
		} else {
			hasAllMargins = false
		}
	}
	if !hasAllMargins {
		margins = nil
	}
	return qTok, qMask, pTok, pMask, margins, (cursor + batchSize) % len(pairs)
}

func writeTrainedWeightsBundle(path string, bundle TrainedWeightsBundle) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	data, err := json.Marshal(bundle)
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}

func readTrainedWeightsBundle(path string) (*TrainedWeightsBundle, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var bundle TrainedWeightsBundle
	if err := json.Unmarshal(raw, &bundle); err != nil {
		return nil, err
	}
	if len(bundle.Weights) == 0 {
		return nil, fmt.Errorf("weights bundle %q has no weights", path)
	}
	return &bundle, nil
}

func loadMLMWeightsForTransfer(path string, cfg NativeEmbedFastTrainConfig) (*TrainedWeightsBundle, error) {
	// 1. Direct TrainedWeightsBundle JSON.
	if bundle, err := readTrainedWeightsBundle(path); err == nil {
		return bundle, nil
	}
	// 2. Direct FastTransformerEngine checkpoint file.
	var bundleTok []byte
	if comp, err := readTrainedWeightsBundle(path + ".weights.json"); err == nil {
		bundleTok = comp.TokenizerJSON
	}
	if _, ckptWeights, err := backend.LoadFastTransformerCheckpointWeights(path); err == nil && len(ckptWeights) > 0 {
		return &TrainedWeightsBundle{
			Version:       "eos/trained-weights/v1",
			Kind:          "mlm",
			TokenizerJSON: bundleTok,
			Weights:       ckptWeights,
		}, nil
	}
	// 3. Companion "<ckpt>.weights.json" emitted by RunNativeMLMTraining.
	if bundle, err := readTrainedWeightsBundle(path + ".weights.json"); err == nil {
		return bundle, nil
	}
	return nil, fmt.Errorf("unable to load MLM weights from %q (neither weights JSON nor FastTransformer checkpoint)", path)
}

func exportMLMToHFDir(dir string, cfg backend.FastTransformerConfig, tokBytes []byte, weights map[string][]float32) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	if len(tokBytes) > 0 {
		if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), tokBytes, 0o644); err != nil {
			return err
		}
	}
	cfgPayload := map[string]any{
		"architectures":           []string{"EosMLMModel"},
		"model_type":              "eos_mlm",
		"vocab_size":              cfg.VocabSize,
		"hidden_size":             cfg.ModelDim,
		"intermediate_size":       cfg.FFNDim,
		"num_hidden_layers":       cfg.NumLayers,
		"num_attention_heads":     cfg.NumQHeads,
		"num_key_value_heads":     cfg.NumKVHeads,
		"max_position_embeddings": cfg.MaxSeqLen,
		"use_rms_norm":            cfg.UseRMSNorm,
		"use_swiglu":              cfg.UseSwiGLU,
		"loop_start":              cfg.LoopStart,
		"loop_end":                cfg.LoopEnd,
		"loop_passes":             cfg.LoopPasses,
		"sliding_window_size":     cfg.SlidingWindowSize,
		"global_layer_stride":     cfg.GlobalLayerStride,
	}
	cfgBytes, err := json.MarshalIndent(cfgPayload, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfgBytes, 0o644); err != nil {
		return err
	}
	return writeSafeTensorsF32(filepath.Join(dir, "model.safetensors"), cfg, weights)
}

func writeSafeTensorsF32(path string, cfg backend.FastTransformerConfig, weights map[string][]float32) error {
	type entry struct {
		shape []int
		data  []float32
	}
	entries := make(map[string]entry, len(weights))
	d := cfg.ModelDim
	ffn := cfg.FFNDim
	headDim := d / cfg.NumQHeads
	qDim := cfg.NumQHeads * headDim
	kvDim := cfg.NumKVHeads * headDim

	shapeFor := func(name string, length int) []int {
		switch {
		case name == "tok_embed" || name == "lm_head":
			return []int{cfg.VocabSize, d}
		case name == "final_norm_w" || name == "final_norm_b":
			return []int{d}
		case strings.HasSuffix(name, ".wq"):
			return []int{qDim, d}
		case strings.HasSuffix(name, ".wk") || strings.HasSuffix(name, ".wv"):
			return []int{kvDim, d}
		case strings.HasSuffix(name, ".wo"):
			return []int{d, qDim}
		case strings.HasSuffix(name, ".wgate_up"):
			return []int{2 * ffn, d}
		case strings.HasSuffix(name, ".w1"):
			return []int{ffn, d}
		case strings.HasSuffix(name, ".wdown"):
			return []int{d, ffn}
		default:
			return []int{length}
		}
	}

	names := make([]string, 0, len(weights))
	for name, vals := range weights {
		names = append(names, name)
		entries[name] = entry{shape: shapeFor(name, len(vals)), data: vals}
	}
	sort.Strings(names)

	var payload bytes.Buffer
	headerMap := make(map[string]map[string]any, len(names))
	for _, name := range names {
		ent := entries[name]
		start := payload.Len()
		for _, v := range ent.data {
			_ = binary.Write(&payload, binary.LittleEndian, math.Float32bits(v))
		}
		end := payload.Len()
		headerMap[name] = map[string]any{
			"dtype":        "F32",
			"shape":        ent.shape,
			"data_offsets": []int{start, end},
		}
	}
	headerBytes, err := json.Marshal(headerMap)
	if err != nil {
		return err
	}
	var out bytes.Buffer
	_ = binary.Write(&out, binary.LittleEndian, uint64(len(headerBytes)))
	out.Write(headerBytes)
	out.Write(payload.Bytes())
	return os.WriteFile(path, out.Bytes(), 0o644)
}
