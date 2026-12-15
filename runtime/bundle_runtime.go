package eosruntime

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	goruntime "runtime"
	"strings"
	"sync"
	"time"
)

const (
	defaultBenchPromptTokens = 64
	defaultBenchGenTokens    = 24
	defaultEscalationTimeout = 30 * time.Second
	maxEscalationErrBody     = 4096
)

// RequantizePretrainedLMOptions configures offline re-quantization of a sealed causal LM .mll package.
type RequantizePretrainedLMOptions struct {
	InPath       string            `json:"in_path"`
	OutPath      string            `json:"out_path"`
	ModelName    string            `json:"model_name,omitempty"`
	WeightFormat WeightQuantFormat `json:"weight_format"`
	GroupSize    int               `json:"group_size"`
}

// RequantizePretrainedLMReport summarizes a completed offline .mll re-quantization run.
type RequantizePretrainedLMReport struct {
	Status           string            `json:"status"`
	InPath           string            `json:"in_path"`
	OutPath          string            `json:"out_path"`
	ModelName        string            `json:"model_name,omitempty"`
	Architecture     string            `json:"architecture,omitempty"`
	SourceFormat     WeightQuantFormat `json:"source_format"`
	SourceGroupSize  int               `json:"source_group_size"`
	TargetFormat     WeightQuantFormat `json:"target_format"`
	TargetGroupSize  int               `json:"target_group_size"`
	SourceBytes      int64             `json:"source_bytes"`
	OutputBytes      int64             `json:"output_bytes"`
	CompressionRatio float64           `json:"compression_ratio"`
	TensorCount      int               `json:"tensor_count"`
	IdentitySHA256   string            `json:"identity_sha256"`
	WeightsSHA256    string            `json:"weights_sha256"`
	GeometryHash     string            `json:"geometry_hash"`
	Config           DecoderConfig     `json:"config"`
}

// RequantizePretrainedLM loads any existing sealed causal LM .mll package (f32, q8, or q4),
// dequantizes every 2D linear weight and 1D norm/bias (including q_norm/k_norm) to FP32,
// and re-exports a sealed .mll in the requested WeightQuantFormat and GroupSize while
// preserving tokenizer, UseQKNorm, FinalLogitSoftcap, LoopPasses, and SlidingWindowSize.
func RequantizePretrainedLM(opts RequantizePretrainedLMOptions) (RequantizePretrainedLMReport, error) {
	inPath := strings.TrimSpace(opts.InPath)
	outPath := strings.TrimSpace(opts.OutPath)
	if inPath == "" {
		return RequantizePretrainedLMReport{}, fmt.Errorf("input .mll path is required")
	}
	if outPath == "" {
		return RequantizePretrainedLMReport{}, fmt.Errorf("output .mll path is required")
	}
	if strings.TrimSpace(string(opts.WeightFormat)) == "" {
		return RequantizePretrainedLMReport{}, fmt.Errorf("target weight format is required (want f32, q8, or q4)")
	}
	targetFmt, err := ParseWeightQuantFormat(string(opts.WeightFormat))
	if err != nil {
		return RequantizePretrainedLMReport{}, err
	}
	groupSize := opts.GroupSize
	if groupSize <= 0 {
		groupSize = defaultLinearWeightGroupSize
	}

	st, err := os.Stat(inPath)
	if err != nil {
		return RequantizePretrainedLMReport{}, fmt.Errorf("stat input .mll %q: %w", inPath, err)
	}
	sourceBytes := st.Size()

	pkg, err := LoadPretrainedLMPackage(inPath)
	if err != nil {
		return RequantizePretrainedLMReport{}, fmt.Errorf("load input .mll %q: %w", inPath, err)
	}
	if pkg.Model != nil {
		defer pkg.Model.Close()
	}

	weightsF32, err := dequantizeDecoderModelToF32Map(pkg.Model)
	if err != nil {
		return RequantizePretrainedLMReport{}, fmt.Errorf("dequantize source model weights: %w", err)
	}

	modelName := strings.TrimSpace(opts.ModelName)
	if modelName == "" {
		modelName = pkg.ModelName
	}

	// Write atomically via a temporary sibling file so in-place requantization is crash-safe.
	absOut, err := filepath.Abs(outPath)
	if err != nil {
		return RequantizePretrainedLMReport{}, err
	}
	if err := os.MkdirAll(filepath.Dir(absOut), 0o755); err != nil {
		return RequantizePretrainedLMReport{}, err
	}
	tmpPath := fmt.Sprintf("%s.requant.%d.tmp", absOut, time.Now().UnixNano())
	defer func() {
		if tmpPath != "" {
			_ = os.Remove(tmpPath)
		}
	}()

	expRep, err := ExportDecoderModelToMLL(ExportDecoderMLLOptions{
		OutPath:       tmpPath,
		ModelName:     modelName,
		Architecture:  pkg.Architecture,
		Config:        pkg.Config,
		Weights:       weightsF32,
		TokenizerJSON: pkg.TokenizerJSON,
		WeightFormat:  targetFmt,
		GroupSize:     groupSize,
	})
	if err != nil {
		return RequantizePretrainedLMReport{}, fmt.Errorf("export requantized .mll: %w", err)
	}
	if err := os.Rename(tmpPath, absOut); err != nil {
		return RequantizePretrainedLMReport{}, fmt.Errorf("commit requantized .mll %q: %w", absOut, err)
	}
	tmpPath = ""

	compRatio := 1.0
	if expRep.PackageBytes > 0 {
		compRatio = float64(sourceBytes) / float64(expRep.PackageBytes)
	}

	return RequantizePretrainedLMReport{
		Status:           "ok",
		InPath:           inPath,
		OutPath:          outPath,
		ModelName:        expRep.ModelName,
		Architecture:     expRep.Architecture,
		SourceFormat:     pkg.WeightFormat,
		SourceGroupSize:  pkg.GroupSize,
		TargetFormat:     expRep.WeightFormat,
		TargetGroupSize:  expRep.GroupSize,
		SourceBytes:      sourceBytes,
		OutputBytes:      expRep.PackageBytes,
		CompressionRatio: round2(compRatio),
		TensorCount:      expRep.TensorCount,
		IdentitySHA256:   expRep.IdentitySHA256,
		WeightsSHA256:    expRep.WeightsSHA256,
		GeometryHash:     DecoderConfigGeometryHash(expRep.Config),
		Config:           expRep.Config,
	}, nil
}

// dequantizeDecoderModelToF32Map reconstructs a full HF-named FP32 weight map from
// any DecoderModel regardless of whether its 2D LinearWeights are stored in f32, q8, or q4.
func dequantizeDecoderModelToF32Map(model *DecoderModel) (map[string][]float32, error) {
	if model == nil {
		return nil, fmt.Errorf("nil decoder model")
	}
	cfg := model.Config
	out := make(map[string][]float32, 2+cfg.NumHiddenLayers*16)

	add2D := func(name string, w *LinearWeight) error {
		vals, err := dequantizeLinearWeightF32(w)
		if err != nil {
			return fmt.Errorf("dequantize %q: %w", name, err)
		}
		out[name] = vals
		return nil
	}
	add1D := func(name string, vals []float32) {
		out[name] = append([]float32(nil), vals...)
	}

	if err := add2D("model.embed_tokens.weight", model.EmbedTokens); err != nil {
		return nil, err
	}

	for l := 0; l < cfg.NumHiddenLayers; l++ {
		lw := model.Layers[l]
		prefix := fmt.Sprintf("model.layers.%d.", l)

		add1D(prefix+"input_layernorm.weight", lw.InputLayernorm)
		if err := add2D(prefix+"self_attn.q_proj.weight", lw.QProj); err != nil {
			return nil, err
		}
		if err := add2D(prefix+"self_attn.k_proj.weight", lw.KProj); err != nil {
			return nil, err
		}
		if err := add2D(prefix+"self_attn.v_proj.weight", lw.VProj); err != nil {
			return nil, err
		}
		if err := add2D(prefix+"self_attn.o_proj.weight", lw.OProj); err != nil {
			return nil, err
		}
		if len(lw.QBias) > 0 {
			add1D(prefix+"self_attn.q_proj.bias", lw.QBias)
		}
		if len(lw.KBias) > 0 {
			add1D(prefix+"self_attn.k_proj.bias", lw.KBias)
		}
		if len(lw.VBias) > 0 {
			add1D(prefix+"self_attn.v_proj.bias", lw.VBias)
		}
		if len(lw.OBias) > 0 {
			add1D(prefix+"self_attn.o_proj.bias", lw.OBias)
		}
		if len(lw.QNorm) > 0 {
			add1D(prefix+"self_attn.q_norm.weight", lw.QNorm)
		}
		if len(lw.KNorm) > 0 {
			add1D(prefix+"self_attn.k_norm.weight", lw.KNorm)
		}
		add1D(prefix+"post_attention_layernorm.weight", lw.PostAttentionLayernorm)
		if err := add2D(prefix+"mlp.gate_proj.weight", lw.GateProj); err != nil {
			return nil, err
		}
		if err := add2D(prefix+"mlp.up_proj.weight", lw.UpProj); err != nil {
			return nil, err
		}
		if err := add2D(prefix+"mlp.down_proj.weight", lw.DownProj); err != nil {
			return nil, err
		}
	}

	add1D("model.norm.weight", model.Norm)
	if model.LMHead != nil && (!cfg.TieWordEmbeddings || model.LMHead != model.EmbedTokens) {
		if err := add2D("lm_head.weight", model.LMHead); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// BenchmarkConsumerBundleOptions configures live consumer hardware benchmarking of a bundle.
type BenchmarkConsumerBundleOptions struct {
	BundlePath   string
	PromptTokens int
	GenTokens    int
	HostOnly     bool
	SkipVerify   bool
}

// BenchmarkConsumerBundleReport captures live load latency, prefill/decode throughput,
// live KV cache compression, heap/VRAM footprint, and profile budget compliance.
type BenchmarkConsumerBundleReport struct {
	Status              string            `json:"status"`
	BundleDir           string            `json:"bundle_dir"`
	Name                string            `json:"name"`
	Profile             string            `json:"profile"`
	Backend             string            `json:"backend"`
	WeightFormat        WeightQuantFormat `json:"weight_format"`
	KVMode              KVCacheMode       `json:"kv_mode"`
	KVBits              int               `json:"kv_bits"`
	PhysicalLayers      int               `json:"physical_layers"`
	LogicalLayers       int               `json:"logical_layers"`
	PromptTokens        int               `json:"prompt_tokens"`
	GenTokens           int               `json:"gen_tokens"`
	Verified            bool              `json:"verified"`
	LoadMs              float64           `json:"load_ms"`
	PrefillMs           float64           `json:"prefill_ms"`
	PrefillTokPerSec    float64           `json:"prefill_tok_per_sec"`
	DecodeMs            float64           `json:"decode_ms"`
	DecodeTokPerSec     float64           `json:"decode_tok_per_sec"`
	KVLiveBytes         uint64            `json:"kv_live_bytes"`
	KVStorageBytes      uint64            `json:"kv_storage_bytes"`
	KVDenseEquivBytes   uint64            `json:"kv_dense_equiv_bytes"`
	KVCompressionRatio  float64           `json:"kv_compression_ratio"`
	MemAllocMiB         float64           `json:"mem_alloc_mib"`
	MemSysMiB           float64           `json:"mem_sys_mib"`
	WeightVRAMMiB       float64           `json:"weight_vram_mib,omitempty"`
	EstimatedWorkingMiB float64           `json:"estimated_working_mib"`
	BudgetKind          string            `json:"budget_kind"`
	BudgetMiB           int64             `json:"budget_mib"`
	BudgetPassed        bool              `json:"budget_passed"`
	Warnings            []string          `json:"warnings,omitempty"`
}

// BenchmarkConsumerBundle verifies a consumer bundle, measures cold model load latency,
// runs live prefill and autoregressive decode using the bundle's configured KV mode
// (dense vs TurboQuant 4-bit), records Go heap/Sys & KV memory, and checks against
// the bundle's HardwareProfile memory budget.
func BenchmarkConsumerBundle(opts BenchmarkConsumerBundleOptions) (BenchmarkConsumerBundleReport, error) {
	if strings.TrimSpace(opts.BundlePath) == "" {
		return BenchmarkConsumerBundleReport{}, fmt.Errorf("bundle path is required")
	}

	lb, err := LoadConsumerBundle(opts.BundlePath)
	if err != nil {
		return BenchmarkConsumerBundleReport{}, err
	}

	verified := false
	if !opts.SkipVerify {
		if _, err := VerifyConsumerBundle(opts.BundlePath); err != nil {
			return BenchmarkConsumerBundleReport{}, fmt.Errorf("verify bundle before benchmark: %w", err)
		}
		verified = true
	}

	promptTokens := opts.PromptTokens
	if promptTokens <= 0 {
		promptTokens = defaultBenchPromptTokens
	}
	genTokens := opts.GenTokens
	if genTokens <= 0 {
		genTokens = defaultBenchGenTokens
	}

	var warnings []string
	maxCtx := lb.Manifest.BaseConfig.MaxPositionEmbeddings
	if lb.Manifest.Runtime.ContextLen > 0 && (maxCtx == 0 || lb.Manifest.Runtime.ContextLen < maxCtx) {
		maxCtx = lb.Manifest.Runtime.ContextLen
	}
	if maxCtx > 0 && promptTokens+genTokens > maxCtx {
		if maxCtx < 2 {
			return BenchmarkConsumerBundleReport{}, fmt.Errorf("bundle max context %d is too small to benchmark", maxCtx)
		}
		origPrompt, origGen := promptTokens, genTokens
		if promptTokens >= maxCtx {
			promptTokens = maxCtx / 2
			if promptTokens < 1 {
				promptTokens = 1
			}
		}
		if promptTokens+genTokens > maxCtx {
			genTokens = maxCtx - promptTokens
			if genTokens < 1 {
				genTokens = 1
				promptTokens = maxCtx - 1
			}
		}
		warnings = append(warnings, fmt.Sprintf("clamped benchmark tokens from %d+%d to %d+%d to fit context_len=%d",
			origPrompt, origGen, promptTokens, genTokens, maxCtx))
	}

	kvMode := lb.Manifest.Runtime.KVMode
	if kvMode == "" {
		kvMode = lb.Manifest.Profile.RecommendedKVMode
	}
	if kvMode == "" {
		kvMode = KVCacheModeTurboQuant
	}
	kvBits := lb.Manifest.Runtime.KVBits
	if kvMode == KVCacheModeTurboQuant && kvBits <= 0 {
		kvBits = lb.Manifest.Profile.RecommendedKVBits
		if kvBits <= 0 {
			kvBits = 4
		}
	}

	goruntime.GC()
	loadStart := time.Now()
	pkg, err := LoadPretrainedLMPackage(lb.BaseModelPath)
	if err != nil {
		return BenchmarkConsumerBundleReport{}, fmt.Errorf("load bundled base model: %w", err)
	}
	defer pkg.Model.Close()

	useHostOnly := opts.HostOnly || lb.Manifest.Runtime.HostOnly
	if !useHostOnly && (lb.Manifest.Runtime.Backend == "" || lb.Manifest.Runtime.Backend == "cuda") {
		_ = pkg.Model.TryEnableCUDA()
	}
	loadMs := elapsedMs(loadStart)

	cache, err := pkg.Model.NewKVCache(kvMode, kvBits, promptTokens+genTokens)
	if err != nil {
		return BenchmarkConsumerBundleReport{}, fmt.Errorf("allocate %s kv cache: %w", kvMode, err)
	}
	defer cache.Close()

	promptIDs := buildBenchmarkPromptTokens(pkg.Tokenizer, pkg.Config, promptTokens)

	prefillStart := time.Now()
	logits, err := pkg.Model.Prefill(promptIDs, cache)
	if err != nil {
		return BenchmarkConsumerBundleReport{}, fmt.Errorf("benchmark prefill: %w", err)
	}
	prefillDur := time.Since(prefillStart)
	if prefillDur <= 0 {
		prefillDur = time.Nanosecond
	}

	decodeStart := time.Now()
	for step := 0; step < genTokens; step++ {
		nextTok := argmaxLogitToken(logits, pkg.Config.VocabSize)
		logits, err = pkg.Model.DecodeStep(nextTok, cache)
		if err != nil {
			return BenchmarkConsumerBundleReport{}, fmt.Errorf("benchmark decode step %d: %w", step, err)
		}
	}
	decodeDur := time.Since(decodeStart)
	if decodeDur <= 0 {
		decodeDur = time.Nanosecond
	}

	kvLive := cache.LiveBytes()
	kvStorage := cache.StorageBytes()
	kvDense := cache.DenseEquivalentBytes()
	kvComp := cache.CompressionRatio()

	var ms goruntime.MemStats
	goruntime.ReadMemStats(&ms)
	memAllocMiB := float64(ms.Alloc) / (1024 * 1024)
	memSysMiB := float64(ms.Sys) / (1024 * 1024)
	weightVRAMMiB := float64(pkg.Model.WeightVRAMBytes()) / (1024 * 1024)
	estWorkingMiB := float64(lb.Manifest.Budget.WorkingBytes) / (1024 * 1024)

	budgetKind := "ram"
	budgetMiB := lb.Manifest.Profile.MaxRAMMiB
	if lb.Manifest.Profile.MaxVRAMMiB > 0 {
		budgetKind = "vram"
		budgetMiB = lb.Manifest.Profile.MaxVRAMMiB
	}

	budgetPassed := lb.Manifest.Budget.Fits
	if !lb.Manifest.Budget.Fits {
		warnings = append(warnings, "bundle manifest indicates working set or disk exceeds target profile budget")
	}
	if budgetKind == "vram" {
		liveVRAMMiB := weightVRAMMiB + float64(kvLive)/(1024*1024)
		if liveVRAMMiB > float64(budgetMiB) {
			budgetPassed = false
			warnings = append(warnings, fmt.Sprintf("live VRAM %.1f MiB exceeds %s VRAM budget %d MiB",
				liveVRAMMiB, lb.Manifest.Profile.Name, budgetMiB))
		}
		if lb.Manifest.Profile.MaxRAMMiB > 0 && memAllocMiB > float64(lb.Manifest.Profile.MaxRAMMiB) {
			budgetPassed = false
			warnings = append(warnings, fmt.Sprintf("live Go heap %.1f MiB exceeds %s RAM budget %d MiB",
				memAllocMiB, lb.Manifest.Profile.Name, lb.Manifest.Profile.MaxRAMMiB))
		}
	} else if budgetMiB > 0 && memAllocMiB > float64(budgetMiB) {
		budgetPassed = false
		warnings = append(warnings, fmt.Sprintf("live Go heap %.1f MiB exceeds %s RAM budget %d MiB",
			memAllocMiB, lb.Manifest.Profile.Name, budgetMiB))
	}

	backendName := pkg.Model.BackendName()
	if backendName == "" {
		backendName = "cpu"
	}

	return BenchmarkConsumerBundleReport{
		Status:              "ok",
		BundleDir:           lb.Dir,
		Name:                lb.Manifest.Name,
		Profile:             lb.Manifest.Profile.Name,
		Backend:             backendName,
		WeightFormat:        pkg.WeightFormat,
		KVMode:              kvMode,
		KVBits:              kvBits,
		PhysicalLayers:      pkg.Config.NumHiddenLayers,
		LogicalLayers:       pkg.Config.LogicalLayers(),
		PromptTokens:        promptTokens,
		GenTokens:           genTokens,
		Verified:            verified,
		LoadMs:              round2(loadMs),
		PrefillMs:           round2(prefillDur.Seconds() * 1000.0),
		PrefillTokPerSec:    round2(float64(promptTokens) / prefillDur.Seconds()),
		DecodeMs:            round2(decodeDur.Seconds() * 1000.0),
		DecodeTokPerSec:     round2(float64(genTokens) / decodeDur.Seconds()),
		KVLiveBytes:         kvLive,
		KVStorageBytes:      kvStorage,
		KVDenseEquivBytes:   kvDense,
		KVCompressionRatio:  round2(kvComp),
		MemAllocMiB:         round2(memAllocMiB),
		MemSysMiB:           round2(memSysMiB),
		WeightVRAMMiB:       round2(weightVRAMMiB),
		EstimatedWorkingMiB: round2(estWorkingMiB),
		BudgetKind:          budgetKind,
		BudgetMiB:           budgetMiB,
		BudgetPassed:        budgetPassed,
		Warnings:            warnings,
	}, nil
}

func buildBenchmarkPromptTokens(tok *HFBPETokenizer, cfg DecoderConfig, n int) []int32 {
	out := make([]int32, 0, n)
	var seed []int32
	if tok != nil {
		const sampleCode = "package main\nimport \"fmt\"\nfunc add(a, b int) int { return a + b }\nfunc main() { fmt.Println(add(2, 3)) }\n"
		for _, id := range tok.Encode(sampleCode) {
			if id >= 0 && int(id) < cfg.VocabSize {
				seed = append(seed, id)
			}
		}
	}
	if len(seed) == 0 {
		limit := min(cfg.VocabSize, 32)
		if limit < 1 {
			limit = 1
		}
		for i := 0; i < limit; i++ {
			seed = append(seed, int32(i))
		}
	}
	for len(out) < n {
		out = append(out, seed[len(out)%len(seed)])
	}
	return out
}

func argmaxLogitToken(logits []float32, vocabSize int) int32 {
	if len(logits) == 0 {
		return 0
	}
	bestIdx := 0
	bestVal := float32(math.Inf(-1))
	for i, v := range logits {
		if !math.IsNaN(float64(v)) && v > bestVal {
			bestVal = v
			bestIdx = i
		}
	}
	if vocabSize > 0 && bestIdx >= vocabSize {
		bestIdx = 0
	}
	return int32(bestIdx)
}

// OpenBundleDelegateOptions configures opening a DelegateEngine from a consumer bundle.
type OpenBundleDelegateOptions struct {
	HostOnly        bool
	MaxCacheNeedles int
	SkipVerify      bool
}

// OpenBundleDelegateEngine loads a consumer bundle, optionally verifies its digests,
// opens its base causal LM, optional routing embedder, and bundled needle index,
// and returns a ready-to-run local DelegateEngine together with the LoadedBundle.
// If the bundle includes an embedder, callers should also close eng.Embedder()
// when finished (or use OpenEscalatingDelegateEngine which manages both).
func OpenBundleDelegateEngine(ctx context.Context, bundlePath string, opts OpenBundleDelegateOptions) (*DelegateEngine, *LoadedBundle, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if strings.TrimSpace(bundlePath) == "" {
		return nil, nil, fmt.Errorf("bundle path is required")
	}
	lb, err := LoadConsumerBundle(bundlePath)
	if err != nil {
		return nil, nil, err
	}
	if !opts.SkipVerify {
		if _, err := VerifyConsumerBundle(bundlePath); err != nil {
			return nil, nil, fmt.Errorf("verify bundle: %w", err)
		}
	}

	hostOnly := opts.HostOnly || lb.Manifest.Runtime.HostOnly
	maxCache := opts.MaxCacheNeedles
	if maxCache <= 0 {
		maxCache = lb.Manifest.Runtime.MaxCachedNeedles
	}

	var idx *NeedleIndex
	if lb.NeedleIndexPath != "" {
		idx, err = LoadNeedleIndex(lb.NeedleIndexPath)
		if err != nil {
			return nil, nil, fmt.Errorf("load bundled needle index: %w", err)
		}
	}

	var emb Embedder
	if lb.EmbedderPath != "" {
		embOpts := []OpenEmbedderOption{WithBatchSize(64)}
		if hostOnly {
			embOpts = append(embOpts, WithHostOnly())
		}
		emb, err = OpenEmbedder(ctx, lb.EmbedderPath, embOpts...)
		if err != nil {
			return nil, nil, fmt.Errorf("open bundled embedder: %w", err)
		}
	}

	eng, err := NewDelegateEngine(DelegateEngineConfig{
		BaseModelPath:   lb.BaseModelPath,
		Registry:        idx,
		Embedder:        emb,
		MaxCacheNeedles: maxCache,
		UseCUDA:         !hostOnly,
	})
	if err != nil {
		if emb != nil {
			_ = emb.Close()
		}
		return nil, nil, err
	}
	return eng, lb, nil
}

// EscalatingDelegateOptions configures a tiered local-first EscalatingDelegateEngine.
type EscalatingDelegateOptions struct {
	OpenBundleDelegateOptions
	EscalationTimeout  time.Duration
	APIKey             string
	HTTPClient         *http.Client
	EscalationOverride *BundleEscalationSpec
}

// EscalatingDelegateResult records the local delegation outcome and, only when local
// verification failed or requested escalation, the fallback tier output and latency.
type EscalatingDelegateResult struct {
	Tier                string           `json:"tier"` // "local", "local-mll", or "openai-upstream"
	Escalated           bool             `json:"escalated"`
	Patch               string           `json:"patch"`
	LocalResult         DelegateResponse `json:"local_result"`
	EscalationKind      string           `json:"escalation_kind,omitempty"`
	EscalationModel     string           `json:"escalation_model,omitempty"`
	EscalationOutput    string           `json:"escalation_output,omitempty"`
	EscalationError     string           `json:"escalation_error,omitempty"`
	EscalationLatencyMs float64          `json:"escalation_latency_ms,omitempty"`
	TotalLatencyMs      float64          `json:"total_latency_ms"`
}

// EscalatingDelegateEngine executes surgical code delegation on the local consumer
// bundle first (AST-guided lookahead + verifiers) and only escalates to a configured
// fallback tier (local-mll or OpenAI-compatible HTTP endpoint) when local verification fails.
type EscalatingDelegateEngine struct {
	local      *DelegateEngine
	ownsLocal  bool
	bundle     *LoadedBundle
	escalation *BundleEscalationSpec
	hostOnly   bool
	timeout    time.Duration
	apiKey     string
	httpClient *http.Client

	fallbackMu  sync.Mutex
	fallbackPkg *PretrainedLMPackage
}

// OpenEscalatingDelegateEngine loads a consumer bundle via OpenBundleDelegateEngine
// and wraps it in a tiered EscalatingDelegateEngine using BundleManifest.Escalation.
func OpenEscalatingDelegateEngine(ctx context.Context, bundlePath string, opts EscalatingDelegateOptions) (*EscalatingDelegateEngine, error) {
	eng, lb, err := OpenBundleDelegateEngine(ctx, bundlePath, opts.OpenBundleDelegateOptions)
	if err != nil {
		return nil, err
	}
	escEng, err := NewEscalatingDelegateEngine(eng, lb, opts)
	if err != nil {
		_ = eng.Close()
		if emb := eng.Embedder(); emb != nil {
			_ = emb.Close()
		}
		return nil, err
	}
	escEng.ownsLocal = true
	return escEng, nil
}

// NewEscalatingDelegateEngine wraps an already-opened local DelegateEngine and LoadedBundle
// in a tiered local-first escalation router.
func NewEscalatingDelegateEngine(local *DelegateEngine, bundle *LoadedBundle, opts EscalatingDelegateOptions) (*EscalatingDelegateEngine, error) {
	if local == nil {
		return nil, fmt.Errorf("local DelegateEngine is required")
	}
	var esc *BundleEscalationSpec
	if opts.EscalationOverride != nil {
		cp := *opts.EscalationOverride
		esc = &cp
	} else if bundle != nil && bundle.Manifest != nil && bundle.Manifest.Escalation != nil {
		cp := *bundle.Manifest.Escalation
		esc = &cp
	}
	timeout := opts.EscalationTimeout
	if timeout <= 0 {
		timeout = defaultEscalationTimeout
	}
	client := opts.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: timeout}
	}
	apiKey := strings.TrimSpace(opts.APIKey)
	if apiKey == "" {
		apiKey = strings.TrimSpace(os.Getenv("EOS_ESCALATION_API_KEY"))
	}
	if apiKey == "" {
		apiKey = strings.TrimSpace(os.Getenv("OPENAI_API_KEY"))
	}
	hostOnly := opts.HostOnly
	if !hostOnly && bundle != nil && bundle.Manifest != nil && bundle.Manifest.Runtime.HostOnly {
		hostOnly = true
	}

	return &EscalatingDelegateEngine{
		local:      local,
		bundle:     bundle,
		escalation: esc,
		hostOnly:   hostOnly,
		timeout:    timeout,
		apiKey:     apiKey,
		httpClient: client,
	}, nil
}

// Close releases the local delegate engine (if owned), embedder (if owned),
// and any lazily loaded local-mll fallback model.
func (e *EscalatingDelegateEngine) Close() error {
	if e == nil {
		return nil
	}
	e.fallbackMu.Lock()
	if e.fallbackPkg != nil && e.fallbackPkg.Model != nil {
		e.fallbackPkg.Model.Close()
	}
	e.fallbackPkg = nil
	e.fallbackMu.Unlock()

	if e.ownsLocal && e.local != nil {
		emb := e.local.Embedder()
		err := e.local.Close()
		if emb != nil {
			_ = emb.Close()
		}
		return err
	}
	return nil
}

// LocalEngine returns the underlying local DelegateEngine.
func (e *EscalatingDelegateEngine) LocalEngine() *DelegateEngine {
	if e == nil {
		return nil
	}
	return e.local
}

// Bundle returns the LoadedBundle associated with this engine, if any.
func (e *EscalatingDelegateEngine) Bundle() *LoadedBundle {
	if e == nil {
		return nil
	}
	return e.bundle
}

// Delegate runs local surgical delegation first; if local verification succeeds,
// returns immediately with Tier="local" and zero escalation calls. Only when local
// verification fails (Status=="escalate" or !VerifierPassed when verification is required)
// does it invoke the configured escalation tier.
func (e *EscalatingDelegateEngine) Delegate(ctx context.Context, req DelegateRequest) (EscalatingDelegateResult, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if e == nil || e.local == nil {
		return EscalatingDelegateResult{}, fmt.Errorf("escalating delegate engine is not initialized")
	}

	totalStart := time.Now()
	if req.ASTLookaheadK <= 0 && e.bundle != nil && e.bundle.Manifest != nil && e.bundle.Manifest.Runtime.ASTLookahead > 0 {
		req.ASTLookaheadK = e.bundle.Manifest.Runtime.ASTLookahead
	}

	localResp, err := e.local.Delegate(ctx, req)
	if err != nil {
		return EscalatingDelegateResult{}, fmt.Errorf("local delegate: %w", err)
	}

	requireVerify := true
	if req.RequireVerify != nil {
		requireVerify = *req.RequireVerify
	}
	localSucceeded := localResp.Status == "verified" && (localResp.VerifierPassed || !requireVerify)
	if localSucceeded {
		return EscalatingDelegateResult{
			Tier:           "local",
			Escalated:      false,
			Patch:          localResp.Patch,
			LocalResult:    localResp,
			TotalLatencyMs: round2(elapsedMs(totalStart)),
		}, nil
	}

	// Local verification failed; check if an escalation tier is configured.
	if e.escalation == nil || strings.TrimSpace(e.escalation.Kind) == "" {
		return EscalatingDelegateResult{
			Tier:           "local",
			Escalated:      false,
			Patch:          localResp.Patch,
			LocalResult:    localResp,
			TotalLatencyMs: round2(elapsedMs(totalStart)),
		}, nil
	}

	escKind := strings.ToLower(strings.TrimSpace(e.escalation.Kind))
	escStart := time.Now()

	switch escKind {
	case "openai-upstream":
		rawOut, patch, escErr := e.escalateOpenAIHTTP(ctx, req, localResp)
		escMs := round2(elapsedMs(escStart))
		res := EscalatingDelegateResult{
			Tier:                "openai-upstream",
			Escalated:           true,
			Patch:               patch,
			LocalResult:         localResp,
			EscalationKind:      e.escalation.Kind,
			EscalationModel:     e.escalation.ModelRef,
			EscalationOutput:    rawOut,
			EscalationLatencyMs: escMs,
			TotalLatencyMs:      round2(elapsedMs(totalStart)),
		}
		if escErr != nil {
			res.EscalationError = escErr.Error()
			res.Patch = localResp.Patch
			return res, escErr
		}
		return res, nil

	case "local-mll":
		rawOut, patch, escErr := e.escalateLocalMLL(ctx, req)
		escMs := round2(elapsedMs(escStart))
		res := EscalatingDelegateResult{
			Tier:                "local-mll",
			Escalated:           true,
			Patch:               patch,
			LocalResult:         localResp,
			EscalationKind:      e.escalation.Kind,
			EscalationModel:     e.escalation.ModelRef,
			EscalationOutput:    rawOut,
			EscalationLatencyMs: escMs,
			TotalLatencyMs:      round2(elapsedMs(totalStart)),
		}
		if escErr != nil {
			res.EscalationError = escErr.Error()
			res.Patch = localResp.Patch
			return res, escErr
		}
		return res, nil

	case "recurrent-moe-tq3":
		if strings.TrimSpace(e.escalation.Endpoint) != "" {
			rawOut, patch, escErr := e.escalateOpenAIHTTP(ctx, req, localResp)
			escMs := round2(elapsedMs(escStart))
			res := EscalatingDelegateResult{
				Tier:                "recurrent-moe-tq3",
				Escalated:           true,
				Patch:               patch,
				LocalResult:         localResp,
				EscalationKind:      e.escalation.Kind,
				EscalationModel:     e.escalation.ModelRef,
				EscalationOutput:    rawOut,
				EscalationLatencyMs: escMs,
				TotalLatencyMs:      round2(elapsedMs(totalStart)),
			}
			if escErr != nil {
				res.EscalationError = escErr.Error()
				res.Patch = localResp.Patch
				return res, escErr
			}
			return res, nil
		}
		escErr := fmt.Errorf("escalation kind %q requires an OpenAI-compatible endpoint URL", e.escalation.Kind)
		return EscalatingDelegateResult{
			Tier:                escKind,
			Escalated:           false,
			Patch:               localResp.Patch,
			LocalResult:         localResp,
			EscalationKind:      e.escalation.Kind,
			EscalationModel:     e.escalation.ModelRef,
			EscalationError:     escErr.Error(),
			EscalationLatencyMs: round2(elapsedMs(escStart)),
			TotalLatencyMs:      round2(elapsedMs(totalStart)),
		}, escErr

	default:
		escErr := fmt.Errorf("unsupported escalation kind %q (want local-mll or openai-upstream)", e.escalation.Kind)
		return EscalatingDelegateResult{
			Tier:                escKind,
			Escalated:           false,
			Patch:               localResp.Patch,
			LocalResult:         localResp,
			EscalationKind:      e.escalation.Kind,
			EscalationError:     escErr.Error(),
			EscalationLatencyMs: round2(elapsedMs(escStart)),
			TotalLatencyMs:      round2(elapsedMs(totalStart)),
		}, escErr
	}
}

type openAIChatRequest struct {
	Model       string              `json:"model"`
	Messages    []openAIChatMessage `json:"messages"`
	Temperature float64             `json:"temperature"`
	MaxTokens   int                 `json:"max_tokens,omitempty"`
}

type openAIChatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type openAIChatResponse struct {
	Choices []struct {
		Message openAIChatMessage `json:"message"`
	} `json:"choices"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error,omitempty"`
}

func (e *EscalatingDelegateEngine) escalateOpenAIHTTP(ctx context.Context, req DelegateRequest, localResp DelegateResponse) (rawOutput string, patch string, err error) {
	endpoint := normalizeOpenAIChatEndpoint(e.escalation.Endpoint)
	if endpoint == "" {
		return "", "", fmt.Errorf("openai-upstream escalation requires non-empty endpoint")
	}
	modelRef := strings.TrimSpace(e.escalation.ModelRef)
	if modelRef == "" {
		modelRef = "default"
	}
	maxTokens := req.MaxNewTokens
	if maxTokens <= 0 {
		maxTokens = 256
	}

	var userPrompt strings.Builder
	if t := strings.TrimSpace(req.Task); t != "" {
		userPrompt.WriteString("Task: ")
		userPrompt.WriteString(t)
		userPrompt.WriteByte('\n')
	}
	if l := strings.TrimSpace(req.Language); l != "" {
		userPrompt.WriteString("Language: ")
		userPrompt.WriteString(l)
		userPrompt.WriteByte('\n')
	}
	if f := strings.TrimSpace(req.FilePath); f != "" {
		userPrompt.WriteString("File: ")
		userPrompt.WriteString(f)
		userPrompt.WriteByte('\n')
	}
	if rc := strings.TrimSpace(req.RepoCtx); rc != "" {
		userPrompt.WriteString("Repo Context:\n")
		userPrompt.WriteString(rc)
		userPrompt.WriteByte('\n')
	}
	userPrompt.WriteString("PREFIX:\n")
	userPrompt.WriteString(req.Prefix)
	if req.Target != "" {
		userPrompt.WriteString("\nTARGET:\n")
		userPrompt.WriteString(req.Target)
	}
	if req.Suffix != "" {
		userPrompt.WriteString("\nSUFFIX:\n")
		userPrompt.WriteString(req.Suffix)
	}
	if localResp.Reason != "" || localResp.VerifierOutput != "" {
		userPrompt.WriteString("\nLocal verifier failure: ")
		userPrompt.WriteString(strings.TrimSpace(localResp.Reason))
		if out := strings.TrimSpace(localResp.VerifierOutput); out != "" {
			userPrompt.WriteString("\nVerifier output: ")
			userPrompt.WriteString(out)
		}
	}

	payload := openAIChatRequest{
		Model: modelRef,
		Messages: []openAIChatMessage{
			{
				Role:    "system",
				Content: "You are a surgical code completion engine. Return ONLY the exact code to insert between PREFIX and SUFFIX without markdown fences or prose.",
			},
			{
				Role:    "user",
				Content: userPrompt.String(),
			},
		},
		Temperature: 0,
		MaxTokens:   maxTokens,
	}
	bodyBytes, err := json.Marshal(payload)
	if err != nil {
		return "", "", fmt.Errorf("marshal escalation request: %w", err)
	}

	escCtx, cancel := context.WithTimeout(ctx, e.timeout)
	defer cancel()

	httpReq, err := http.NewRequestWithContext(escCtx, http.MethodPost, endpoint, bytes.NewReader(bodyBytes))
	if err != nil {
		return "", "", fmt.Errorf("build escalation HTTP request: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")
	if e.apiKey != "" {
		httpReq.Header.Set("Authorization", "Bearer "+e.apiKey)
	}

	resp, err := e.httpClient.Do(httpReq)
	if err != nil {
		return "", "", fmt.Errorf("escalation HTTP request to %s failed: %w", endpoint, err)
	}
	defer resp.Body.Close()

	respBytes, err := io.ReadAll(io.LimitReader(resp.Body, 4*1024*1024))
	if err != nil {
		return "", "", fmt.Errorf("read escalation HTTP response: %w", err)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		snippet := string(respBytes)
		if len(snippet) > maxEscalationErrBody {
			snippet = snippet[:maxEscalationErrBody]
		}
		return "", "", fmt.Errorf("escalation HTTP %d from %s: %s", resp.StatusCode, endpoint, strings.TrimSpace(snippet))
	}

	var parsed openAIChatResponse
	if err := json.Unmarshal(respBytes, &parsed); err != nil {
		return "", "", fmt.Errorf("parse escalation HTTP JSON: %w", err)
	}
	if parsed.Error != nil && strings.TrimSpace(parsed.Error.Message) != "" {
		return "", "", fmt.Errorf("escalation upstream error: %s", parsed.Error.Message)
	}
	if len(parsed.Choices) == 0 {
		return "", "", fmt.Errorf("escalation response contained zero choices")
	}

	raw := parsed.Choices[0].Message.Content
	return raw, stripCodeFenceWrapper(raw), nil
}

func (e *EscalatingDelegateEngine) escalateLocalMLL(ctx context.Context, req DelegateRequest) (rawOutput string, patch string, err error) {
	if err := ctx.Err(); err != nil {
		return "", "", err
	}
	modelRef := strings.TrimSpace(e.escalation.ModelRef)
	if modelRef == "" {
		return "", "", fmt.Errorf("local-mll escalation requires non-empty model_ref")
	}

	pkg, err := e.loadFallbackMLL(modelRef)
	if err != nil {
		return "", "", err
	}

	e.fallbackMu.Lock()
	defer e.fallbackMu.Unlock()

	prompt := FormatSurgicalPrompt(pkg.Tokenizer, req.PromptFormat, req.Task, req.Language, req.RepoCtx, req.Prefix, req.Target, req.Suffix)
	promptIDs := pkg.Tokenizer.Encode(prompt)
	if len(promptIDs) == 0 {
		return "", "", fmt.Errorf("local-mll escalation prompt encoded to zero tokens")
	}
	maxNew := req.MaxNewTokens
	if maxNew <= 0 {
		maxNew = defaultDelegateMaxNewTokens
	}
	if maxPos := pkg.Model.Config.MaxPositionEmbeddings; maxPos > 0 && len(promptIDs) >= maxPos {
		keep := maxPos - min(maxNew, maxPos/2)
		if keep < 1 {
			keep = 1
		}
		if len(promptIDs) > keep {
			promptIDs = promptIDs[len(promptIDs)-keep:]
		}
	}

	stopIDs, stopStrings := collectDelegateStopControls(pkg.Tokenizer)
	kvMode := KVCacheModeTurboQuant
	kvBits := 4
	if e.bundle != nil && e.bundle.Manifest != nil {
		if e.bundle.Manifest.Runtime.KVMode != "" {
			kvMode = e.bundle.Manifest.Runtime.KVMode
		}
		if e.bundle.Manifest.Runtime.KVBits > 0 {
			kvBits = e.bundle.Manifest.Runtime.KVBits
		}
	}

	genRes, err := pkg.Model.Generate(promptIDs, GenerateOptions{
		MaxNewTokens:   maxNew,
		Temperature:    0,
		StopTokenIDs:   stopIDs,
		StopStrings:    stopStrings,
		Tokenizer:      pkg.Tokenizer,
		KVCacheMode:    kvMode,
		TurboQuantBits: kvBits,
	})
	if err != nil {
		return "", "", fmt.Errorf("local-mll escalation generate: %w", err)
	}
	return genRes.GeneratedText, stripCodeFenceWrapper(genRes.GeneratedText), nil
}

func (e *EscalatingDelegateEngine) loadFallbackMLL(modelRef string) (*PretrainedLMPackage, error) {
	e.fallbackMu.Lock()
	defer e.fallbackMu.Unlock()
	if e.fallbackPkg != nil {
		return e.fallbackPkg, nil
	}

	resolved := modelRef
	if !filepath.IsAbs(resolved) && e.bundle != nil && e.bundle.Dir != "" {
		cand := filepath.Join(e.bundle.Dir, resolved)
		if _, err := os.Stat(cand); err == nil {
			resolved = cand
		}
	}

	pkg, err := LoadPretrainedLMPackage(resolved)
	if err != nil {
		return nil, fmt.Errorf("load local-mll fallback %q: %w", resolved, err)
	}
	if !e.hostOnly {
		_ = pkg.Model.TryEnableCUDA()
	}
	e.fallbackPkg = pkg
	return pkg, nil
}

func normalizeOpenAIChatEndpoint(raw string) string {
	ep := strings.TrimSpace(raw)
	if ep == "" {
		return ""
	}
	ep = strings.TrimRight(ep, "/")
	switch {
	case strings.HasSuffix(ep, "/chat/completions"):
		return ep
	case strings.HasSuffix(ep, "/v1"):
		return ep + "/chat/completions"
	default:
		return ep + "/v1/chat/completions"
	}
}

func elapsedMs(start time.Time) float64 {
	return float64(time.Since(start).Microseconds()) / 1000.0
}
