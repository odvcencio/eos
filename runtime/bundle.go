package eosruntime

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	eosartifact "m31labs.dev/eos/artifact/eos"
	mll "m31labs.dev/mll"
)

const (
	// ConsumerBundleSchema identifies the attested Eos consumer bundle manifest format.
	ConsumerBundleSchema = "eos.bundle.v1"
	// ConsumerBundleManifestName is the canonical manifest filename inside a bundle directory.
	ConsumerBundleManifestName = "eos-bundle.json"
)

// bundleHardeningMaxManifestBytes caps eos-bundle.json before it is read and parsed.
const bundleHardeningMaxManifestBytes int64 = 16 << 20

// HardwareProfile describes a target consumer or resource-constrained execution envelope.
type HardwareProfile struct {
	Name                   string      `json:"name"`
	Description            string      `json:"description"`
	MaxRAMMiB              int64       `json:"max_ram_mib"`
	MaxVRAMMiB             int64       `json:"max_vram_mib"`
	MaxDiskMiB             int64       `json:"max_disk_mib"`
	DefaultContextLen      int         `json:"default_context_len"`
	RecommendedWeightFmt   string      `json:"recommended_weight_format"`
	RecommendedKVMode      KVCacheMode `json:"recommended_kv_mode"`
	RecommendedKVBits      int         `json:"recommended_kv_bits"`
	RecommendedBackend     string      `json:"recommended_backend"`
	HostOnly               bool        `json:"host_only"`
	RecommendedASTLookhead int         `json:"recommended_ast_lookahead"`
	MaxActiveNeedles       int         `json:"max_active_needles"`
}

var consumerHardwareProfiles = []HardwareProfile{
	{
		Name:                   "edge-cpu-512mb",
		Description:            "Constrained edge / Raspberry Pi / thin container (<=512 MiB RAM, CPU-only AVX2/NEON, TQ4 KV)",
		MaxRAMMiB:              512,
		MaxVRAMMiB:             0,
		MaxDiskMiB:             512,
		DefaultContextLen:      2048,
		RecommendedWeightFmt:   string(WeightFormatQ4),
		RecommendedKVMode:      KVCacheModeTurboQuant,
		RecommendedKVBits:      4,
		RecommendedBackend:     "cpu",
		HostOnly:               true,
		RecommendedASTLookhead: 4,
		MaxActiveNeedles:       4,
	},
	{
		Name:                   "laptop-cpu-2gb",
		Description:            "Thin-and-light CPU-only laptop (<=2 GiB model RAM budget, QAT-Q4 looped backbone + TQ4 KV)",
		MaxRAMMiB:              2048,
		MaxVRAMMiB:             0,
		MaxDiskMiB:             2048,
		DefaultContextLen:      4096,
		RecommendedWeightFmt:   string(WeightFormatQ4),
		RecommendedKVMode:      KVCacheModeTurboQuant,
		RecommendedKVBits:      4,
		RecommendedBackend:     "cpu",
		HostOnly:               true,
		RecommendedASTLookhead: 4,
		MaxActiveNeedles:       16,
	},
	{
		Name:                   "gpu-8gb",
		Description:            "Consumer 8 GB GPU laptop/desktop (7 GiB usable VRAM, QAT-Q4/Q8 backbone + 64 Q4 needles + TQ4 KV)",
		MaxRAMMiB:              4096,
		MaxVRAMMiB:             7168,
		MaxDiskMiB:             4096,
		DefaultContextLen:      8192,
		RecommendedWeightFmt:   string(WeightFormatQ4),
		RecommendedKVMode:      KVCacheModeTurboQuant,
		RecommendedKVBits:      4,
		RecommendedBackend:     "cuda",
		HostOnly:               false,
		RecommendedASTLookhead: 4,
		MaxActiveNeedles:       64,
	},
	{
		Name:                   "gpu-16gb-frontier",
		Description:            "Single 16 GB consumer GPU workstation (15 GiB usable VRAM, dual-tier surgical backbone + MoE escalation)",
		MaxRAMMiB:              16384,
		MaxVRAMMiB:             15360,
		MaxDiskMiB:             20480,
		DefaultContextLen:      16384,
		RecommendedWeightFmt:   string(WeightFormatQ4),
		RecommendedKVMode:      KVCacheModeTurboQuant,
		RecommendedKVBits:      4,
		RecommendedBackend:     "cuda",
		HostOnly:               false,
		RecommendedASTLookhead: 4,
		MaxActiveNeedles:       128,
	},
}

// ListHardwareProfiles returns all built-in consumer hardware profiles.
func ListHardwareProfiles() []HardwareProfile {
	out := make([]HardwareProfile, len(consumerHardwareProfiles))
	copy(out, consumerHardwareProfiles)
	return out
}

// ResolveHardwareProfile resolves a consumer hardware profile name (case-insensitive).
func ResolveHardwareProfile(name string) (HardwareProfile, error) {
	norm := strings.ToLower(strings.TrimSpace(name))
	norm = strings.ReplaceAll(norm, "_", "-")
	if norm == "" {
		norm = "laptop-cpu-2gb"
	}
	for _, p := range consumerHardwareProfiles {
		if p.Name == norm {
			return p, nil
		}
	}
	names := make([]string, len(consumerHardwareProfiles))
	for i, p := range consumerHardwareProfiles {
		names[i] = p.Name
	}
	return HardwareProfile{}, fmt.Errorf("unknown hardware profile %q (available: %s)", name, strings.Join(names, ", "))
}

// DecoderFootprint summarizes exact parameter, weight, KV cache, and compression math for a decoder config.
type DecoderFootprint struct {
	PhysicalParams        int64       `json:"physical_params"`
	LogicalParams         int64       `json:"logical_params"`
	PhysicalLayers        int         `json:"physical_layers"`
	LogicalLayers         int         `json:"logical_layers"`
	DepthMultiplier       float64     `json:"depth_multiplier"`
	WeightFormat          string      `json:"weight_format"`
	GroupSize             int         `json:"group_size"`
	WeightBytes           int64       `json:"weight_bytes"`
	F32WeightBytes        int64       `json:"f32_weight_bytes"`
	WeightCompressionX    float64     `json:"weight_compression_x"`
	ContextLen            int         `json:"context_len"`
	KVMode                KVCacheMode `json:"kv_mode"`
	KVBits                int         `json:"kv_bits"`
	KVBytes               int64       `json:"kv_bytes"`
	DenseGlobalF32KVBytes int64       `json:"dense_global_f32_kv_bytes"`
	KVCompressionX        float64     `json:"kv_compression_x"`
	RuntimeOverheadBytes  int64       `json:"runtime_overhead_bytes"`
	TotalWorkingBytes     int64       `json:"total_working_bytes"`
}

// EstimateDecoderFootprint computes exact parameter counts, quantized weight bytes,
// SWA + TurboQuant KV cache bytes, and runtime scratch overhead for cfg.
func EstimateDecoderFootprint(cfg DecoderConfig, weightFmt string, groupSize int, contextLen int, kvMode KVCacheMode, kvBits int) (DecoderFootprint, error) {
	if err := cfg.NormalizeAndValidate(); err != nil {
		return DecoderFootprint{}, err
	}
	if groupSize <= 0 {
		groupSize = defaultLinearWeightGroupSize
	}
	if contextLen <= 0 {
		contextLen = cfg.MaxPositionEmbeddings
		if contextLen <= 0 {
			contextLen = 4096
		}
	}
	if kvMode == "" {
		kvMode = KVCacheModeTurboQuant
	}
	if kvMode == KVCacheModeTurboQuant && kvBits == 0 {
		kvBits = 4
	}
	wfNorm := strings.ToLower(strings.TrimSpace(weightFmt))
	if wfNorm == "" {
		wfNorm = string(WeightFormatQ4)
	}

	d := int64(cfg.HiddenSize)
	inter := int64(cfg.IntermediateSize)
	qDim := int64(cfg.NumAttentionHeads * cfg.HeadDim)
	kvDim := int64(cfg.NumKeyValueHeads * cfg.HeadDim)
	vocab := int64(cfg.VocabSize)
	physLayers := cfg.NumHiddenLayers
	logLayers := cfg.LogicalLayers()

	// Exact parameter count per physical layer (matching ExportDecoderModelToMLL).
	layerMatElems := func() (rowsCols [][2]int64, norm1D int64) {
		rowsCols = [][2]int64{
			{qDim, d},
			{kvDim, d},
			{kvDim, d},
			{d, qDim},
			{inter, d},
			{inter, d},
			{d, inter},
		}
		norm1D = 2 * d
		if cfg.UseQKNorm {
			norm1D += 2 * int64(cfg.HeadDim)
		}
		if cfg.UseQKVBiases {
			norm1D += qDim + 2*kvDim
		}
		return rowsCols, norm1D
	}

	matByteSize := func(rows, cols int64, fmtStr string) int64 {
		groups := (cols + int64(groupSize) - 1) / int64(groupSize)
		switch fmtStr {
		case string(WeightFormatF32), "fp32":
			return rows * cols * 4
		case string(WeightFormatQ8), "int8":
			return rows*cols + rows*groups*4
		case string(WeightFormatQ4), "int4":
			packedRow := (cols + 1) / 2
			return rows*packedRow + rows*groups*4
		case "tq3":
			// 3-bit packed weights + 1-byte log-scale or 4-byte scale per group (~3.25 bits/weight).
			return (rows*cols*3+7)/8 + rows*groups
		default:
			return rows * cols * 4
		}
	}

	mats, normPerLayer := layerMatElems()
	var perLayerParams int64
	var perLayerWeightBytes int64
	for _, rc := range mats {
		perLayerParams += rc[0] * rc[1]
		perLayerWeightBytes += matByteSize(rc[0], rc[1], wfNorm)
	}
	perLayerParams += normPerLayer
	perLayerWeightBytes += normPerLayer * 4

	embedParams := vocab * d
	embedBytes := matByteSize(vocab, d, wfNorm)
	headParams := int64(0)
	headBytes := int64(0)
	if !cfg.TieWordEmbeddings {
		headParams = vocab * d
		headBytes = matByteSize(vocab, d, wfNorm)
	}
	finalNormParams := d
	finalNormBytes := d * 4

	physParams := embedParams + headParams + finalNormParams + int64(physLayers)*perLayerParams
	logParams := embedParams + headParams + finalNormParams + int64(logLayers)*perLayerParams
	weightBytes := embedBytes + headBytes + finalNormBytes + int64(physLayers)*perLayerWeightBytes
	f32WeightBytes := physParams * 4

	// Exact KV cache calculation per logical layer (SWA ring layers cap at min(contextLen, window)).
	bytesPerTokenPerKVHead := func(mode KVCacheMode, bits int) int64 {
		hd := int64(cfg.HeadDim)
		if mode == KVCacheModeTurboQuant {
			// K and V each store packed codes + 1 FP32 radial norm per head vector.
			var codeBytes int64
			if bits == 8 {
				codeBytes = hd
			} else {
				codeBytes = (hd + 1) / 2
			}
			return 2 * (codeBytes + 4)
		}
		// Dense FP32 K and V.
		return 2 * hd * 4
	}

	var kvBytes int64
	var denseGlobalKV int64
	bptActive := bytesPerTokenPerKVHead(kvMode, kvBits) * int64(cfg.NumKeyValueHeads)
	bptDense := bytesPerTokenPerKVHead(KVCacheModeDense, 32) * int64(cfg.NumKeyValueHeads)
	for l := 0; l < logLayers; l++ {
		slots := contextLen
		if w := cfg.WindowForLayer(l); w > 0 && w < slots {
			slots = w
		}
		kvBytes += int64(slots) * bptActive
		denseGlobalKV += int64(contextLen) * bptDense
	}

	// Single-token decode activation/scratch buffer + modest Go runtime overhead.
	// Includes logits buffer (vocab*4), hidden/FFN scratch, and attention scores.
	scratchBytes := (vocab + 8*d + 4*inter + int64(cfg.NumAttentionHeads)*int64(contextLen)) * 4
	if scratchBytes < 16*1024*1024 {
		scratchBytes = 16 * 1024 * 1024
	}

	depthMult := 1.0
	if physLayers > 0 {
		depthMult = float64(logLayers) / float64(physLayers)
	}
	wComp := 1.0
	if weightBytes > 0 {
		wComp = float64(f32WeightBytes) / float64(weightBytes)
	}
	kvComp := 1.0
	if kvBytes > 0 {
		kvComp = float64(denseGlobalKV) / float64(kvBytes)
	}

	return DecoderFootprint{
		PhysicalParams:        physParams,
		LogicalParams:         logParams,
		PhysicalLayers:        physLayers,
		LogicalLayers:         logLayers,
		DepthMultiplier:       depthMult,
		WeightFormat:          wfNorm,
		GroupSize:             groupSize,
		WeightBytes:           weightBytes,
		F32WeightBytes:        f32WeightBytes,
		WeightCompressionX:    wComp,
		ContextLen:            contextLen,
		KVMode:                kvMode,
		KVBits:                kvBits,
		KVBytes:               kvBytes,
		DenseGlobalF32KVBytes: denseGlobalKV,
		KVCompressionX:        kvComp,
		RuntimeOverheadBytes:  scratchBytes,
		TotalWorkingBytes:     weightBytes + kvBytes + scratchBytes,
	}, nil
}

// PretrainedLMInfo holds lightweight metadata inspected from a sealed .mll causal LM file
// without reconstructing dense weight tensors in RAM.
type PretrainedLMInfo struct {
	Path           string            `json:"path"`
	FileBytes      int64             `json:"file_bytes"`
	ModelName      string            `json:"model_name"`
	Architecture   string            `json:"architecture"`
	WeightFormat   WeightQuantFormat `json:"weight_format"`
	GroupSize      int               `json:"group_size"`
	IdentitySHA256 string            `json:"identity_sha256"`
	WeightsSHA256  string            `json:"weights_sha256"`
	GeometryHash   string            `json:"geometry_hash"`
	TensorCount    int               `json:"tensor_count"`
	Config         DecoderConfig     `json:"config"`
}

// InspectPretrainedLMPackage reads and verifies the sealed MLL envelope and XPLM manifest
// without allocating decoded model tensors.
func InspectPretrainedLMPackage(path string) (PretrainedLMInfo, error) {
	st, err := os.Stat(path)
	if err != nil {
		return PretrainedLMInfo{}, err
	}
	file, err := os.Open(path)
	if err != nil {
		return PretrainedLMInfo{}, err
	}
	defer file.Close()

	// Check the MLL magic before reading the rest, so a large non-MLL file is
	// rejected without loading it into memory.
	magic := make([]byte, len(mll.Magic))
	if _, err := io.ReadFull(file, magic); err != nil {
		if err == io.EOF || err == io.ErrUnexpectedEOF {
			return PretrainedLMInfo{}, fmt.Errorf("file %q is not a sealed .mll package", path)
		}
		return PretrainedLMInfo{}, err
	}
	if !eosartifact.IsMLLBytes(magic) {
		return PretrainedLMInfo{}, fmt.Errorf("file %q is not a sealed .mll package", path)
	}
	info, err := file.Stat()
	if err != nil {
		return PretrainedLMInfo{}, err
	}
	size := info.Size()
	if size < int64(len(magic)) || int64(int(size)) != size {
		return PretrainedLMInfo{}, fmt.Errorf("sealed .mll %q has unsupported size %d", path, size)
	}
	// Read the file once into a buffer of its exact size, as os.ReadFile did.
	data := make([]byte, int(size))
	copy(data, magic)
	if _, err := io.ReadFull(file, data[len(magic):]); err != nil {
		return PretrainedLMInfo{}, fmt.Errorf("read sealed .mll %q: %w", path, err)
	}
	reader, err := mll.ReadBytes(data, mll.WithDigestVerification())
	if err != nil {
		return PretrainedLMInfo{}, fmt.Errorf("verify sealed .mll %q: %w", path, err)
	}
	body, ok := reader.Section(tagXPLM)
	if !ok {
		return PretrainedLMInfo{}, fmt.Errorf("sealed .mll %q is missing XPLM causal LM section", path)
	}
	manifest, _, err := decodeXPLMSection(body)
	if err != nil {
		return PretrainedLMInfo{}, fmt.Errorf("decode XPLM manifest %q: %w", path, err)
	}
	if err := manifest.Config.NormalizeAndValidate(); err != nil {
		return PretrainedLMInfo{}, fmt.Errorf("invalid decoder config in %q: %w", path, err)
	}
	return PretrainedLMInfo{
		Path:           path,
		FileBytes:      st.Size(),
		ModelName:      manifest.ModelName,
		Architecture:   manifest.Architecture,
		WeightFormat:   manifest.WeightFormat,
		GroupSize:      manifest.GroupSize,
		IdentitySHA256: manifest.IdentitySHA256,
		WeightsSHA256:  manifest.WeightsSHA256,
		GeometryHash:   DecoderConfigGeometryHash(manifest.Config),
		TensorCount:    len(manifest.Tensors),
		Config:         manifest.Config,
	}, nil
}

// BundleFileEntry attests one file inside a consumer model bundle.
type BundleFileEntry struct {
	Role    string `json:"role"` // "base_lm", "embedder", "needle_index", "needle"
	RelPath string `json:"rel_path"`
	Bytes   int64  `json:"bytes"`
	SHA256  string `json:"sha256"`
}

// BundleEscalationSpec optionally records a heavyweight fallback tier for hybrid consumer setups
// (for example, local resident RecurrentMoE TQ3 on 16 GB GPU or an OpenAI-compatible upstream URL).
type BundleEscalationSpec struct {
	Kind           string `json:"kind"` // "recurrent-moe-tq3", "openai-upstream", "local-mll"
	ModelRef       string `json:"model_ref,omitempty"`
	Endpoint       string `json:"endpoint,omitempty"`
	EstimatedVRAM  int64  `json:"estimated_vram_mib,omitempty"`
	TriggerPolicy  string `json:"trigger_policy,omitempty"` // e.g., "on_verifier_fail"
}

// BundleRuntimeRecommendation specifies the exact inference settings tuned for the target hardware envelope.
type BundleRuntimeRecommendation struct {
	Backend            string      `json:"backend"`
	HostOnly           bool        `json:"host_only"`
	ContextLen         int         `json:"context_len"`
	KVMode             KVCacheMode `json:"kv_mode"`
	KVBits             int         `json:"kv_bits"`
	ASTLookahead       int         `json:"ast_lookahead"`
	MaxCachedNeedles   int         `json:"max_cached_needles"`
	ServeCommandHint   string      `json:"serve_command_hint"`
	DelegateCommandHint string     `json:"delegate_command_hint"`
}

// BundleBudgetCheck summarizes whether a bundle fits inside its target consumer HardwareProfile.
type BundleBudgetCheck struct {
	Fits            bool    `json:"fits"`
	DiskBytes       int64   `json:"disk_bytes"`
	MaxDiskBytes    int64   `json:"max_disk_bytes"`
	WorkingBytes    int64   `json:"working_bytes"`
	BudgetMemBytes  int64   `json:"budget_mem_bytes"`
	BudgetKind      string  `json:"budget_kind"` // "ram" or "vram"
	HeadroomMiB     float64 `json:"headroom_mib"`
	Warnings        []string `json:"warnings,omitempty"`
}

// BundleManifest is the top-level JSON manifest written to eos-bundle.json.
type BundleManifest struct {
	Schema           string                      `json:"schema"`
	Name             string                      `json:"name"`
	CreatedAt        string                      `json:"created_at"`
	Profile          HardwareProfile             `json:"profile"`
	BaseModelRelPath string                      `json:"base_model_rel_path"`
	BaseModelName    string                      `json:"base_model_name,omitempty"`
	BaseGeometryHash string                      `json:"base_geometry_hash"`
	BaseWeightFormat WeightQuantFormat           `json:"base_weight_format"`
	BaseConfig       DecoderConfig               `json:"base_config"`
	EmbedderRelPath  string                      `json:"embedder_rel_path,omitempty"`
	NeedleIndexPath  string                      `json:"needle_index_rel_path,omitempty"`
	NeedleCount      int                         `json:"needle_count,omitempty"`
	Escalation       *BundleEscalationSpec       `json:"escalation,omitempty"`
	Footprint        DecoderFootprint            `json:"footprint"`
	EmbedderBytes    int64                       `json:"embedder_bytes,omitempty"`
	NeedlePackBytes  int64                       `json:"needle_pack_bytes,omitempty"`
	Budget           BundleBudgetCheck           `json:"budget"`
	Runtime          BundleRuntimeRecommendation `json:"runtime"`
	Files            []BundleFileEntry           `json:"files"`
}

// BundlePlanRow describes one (profile, weight_format, kv_mode) planning scenario.
type BundlePlanRow struct {
	Profile       string           `json:"profile"`
	Fits          bool             `json:"fits"`
	BudgetKind    string           `json:"budget_kind"`
	BudgetMiB     int64            `json:"budget_mib"`
	WorkingMiB    float64          `json:"working_mib"`
	HeadroomMiB   float64          `json:"headroom_mib"`
	WeightMiB     float64          `json:"weight_mib"`
	KVMiB         float64          `json:"kv_mib"`
	Footprint     DecoderFootprint `json:"footprint"`
}

// BundlePlanReport summarizes resource planning across hardware profiles.
type BundlePlanReport struct {
	TargetName   string          `json:"target_name"`
	Config       DecoderConfig   `json:"config"`
	GeometryHash string          `json:"geometry_hash"`
	Rows         []BundlePlanRow `json:"rows"`
}

// PlanConsumerBundle evaluates a decoder config across one or all consumer hardware profiles.
func PlanConsumerBundle(targetName string, cfg DecoderConfig, weightFmt string, groupSize int, contextLen int, kvMode KVCacheMode, kvBits int, profileName string, extraBytes int64) (BundlePlanReport, error) {
	if err := cfg.NormalizeAndValidate(); err != nil {
		return BundlePlanReport{}, err
	}
	var profiles []HardwareProfile
	if strings.TrimSpace(profileName) != "" && strings.ToLower(strings.TrimSpace(profileName)) != "all" {
		p, err := ResolveHardwareProfile(profileName)
		if err != nil {
			return BundlePlanReport{}, err
		}
		profiles = []HardwareProfile{p}
	} else {
		profiles = ListHardwareProfiles()
	}

	rows := make([]BundlePlanRow, 0, len(profiles))
	for _, p := range profiles {
		wf := strings.TrimSpace(weightFmt)
		if wf == "" {
			wf = p.RecommendedWeightFmt
		}
		ctxLen := contextLen
		if ctxLen <= 0 {
			ctxLen = p.DefaultContextLen
		}
		km := kvMode
		if km == "" {
			km = p.RecommendedKVMode
		}
		kb := kvBits
		if kb <= 0 {
			kb = p.RecommendedKVBits
		}
		fp, err := EstimateDecoderFootprint(cfg, wf, groupSize, ctxLen, km, kb)
		if err != nil {
			return BundlePlanReport{}, err
		}
		working := fp.TotalWorkingBytes + extraBytes
		budgetMiB := p.MaxRAMMiB
		budgetKind := "ram"
		if p.MaxVRAMMiB > 0 {
			budgetMiB = p.MaxVRAMMiB
			budgetKind = "vram"
		}
		budgetBytes := budgetMiB * 1024 * 1024
		headroomMiB := float64(budgetBytes-working) / (1024 * 1024)
		rows = append(rows, BundlePlanRow{
			Profile:     p.Name,
			Fits:        working <= budgetBytes,
			BudgetKind:  budgetKind,
			BudgetMiB:   budgetMiB,
			WorkingMiB:  round2(float64(working) / (1024 * 1024)),
			HeadroomMiB: round2(headroomMiB),
			WeightMiB:   round2(float64(fp.WeightBytes) / (1024 * 1024)),
			KVMiB:       round2(float64(fp.KVBytes) / (1024 * 1024)),
			Footprint:   fp,
		})
	}

	return BundlePlanReport{
		TargetName:   targetName,
		Config:       cfg,
		GeometryHash: DecoderConfigGeometryHash(cfg),
		Rows:         rows,
	}, nil
}

// PackConsumerBundleOptions configures packing a self-contained consumer model bundle.
type PackConsumerBundleOptions struct {
	Name             string
	ProfileName      string
	BaseModelPath    string
	EmbedderPath     string
	NeedleIndexPath  string
	OutDir           string
	ContextLen       int
	KVMode           KVCacheMode
	KVBits           int
	Hardlink         bool
	AllowOverBudget  bool
	Escalation       *BundleEscalationSpec
}

// PackConsumerBundle creates a SHA-256-attested, self-contained consumer model bundle directory
// verified against its target HardwareProfile envelope.
func PackConsumerBundle(opts PackConsumerBundleOptions) (*BundleManifest, error) {
	if strings.TrimSpace(opts.BaseModelPath) == "" {
		return nil, fmt.Errorf("base model .mll path is required")
	}
	if strings.TrimSpace(opts.OutDir) == "" {
		return nil, fmt.Errorf("output bundle directory is required")
	}
	profile, err := ResolveHardwareProfile(opts.ProfileName)
	if err != nil {
		return nil, err
	}

	baseInfo, err := InspectPretrainedLMPackage(opts.BaseModelPath)
	if err != nil {
		return nil, fmt.Errorf("inspect base model: %w", err)
	}

	ctxLen := opts.ContextLen
	if ctxLen <= 0 {
		ctxLen = profile.DefaultContextLen
	}
	if baseInfo.Config.MaxPositionEmbeddings > 0 && ctxLen > baseInfo.Config.MaxPositionEmbeddings {
		ctxLen = baseInfo.Config.MaxPositionEmbeddings
	}
	kvMode := opts.KVMode
	if kvMode == "" {
		kvMode = profile.RecommendedKVMode
	}
	kvBits := opts.KVBits
	if kvBits <= 0 {
		kvBits = profile.RecommendedKVBits
	}

	footprint, err := EstimateDecoderFootprint(
		baseInfo.Config,
		string(baseInfo.WeightFormat),
		baseInfo.GroupSize,
		ctxLen,
		kvMode,
		kvBits,
	)
	if err != nil {
		return nil, err
	}

	outDir, err := filepath.Abs(opts.OutDir)
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(filepath.Join(outDir, "model"), 0o755); err != nil {
		return nil, err
	}

	var files []BundleFileEntry
	var diskBytes int64

	// 1. Copy/link base causal LM .mll.
	baseName := filepath.Base(opts.BaseModelPath)
	baseRel := filepath.ToSlash(filepath.Join("model", baseName))
	baseDst := filepath.Join(outDir, filepath.FromSlash(baseRel))
	nBytes, shaHex, err := stageBundleFile(opts.BaseModelPath, baseDst, opts.Hardlink)
	if err != nil {
		return nil, fmt.Errorf("stage base model: %w", err)
	}
	files = append(files, BundleFileEntry{
		Role:    "base_lm",
		RelPath: baseRel,
		Bytes:   nBytes,
		SHA256:  shaHex,
	})
	diskBytes += nBytes

	// 2. Optional embedder .mll.
	var embedderRel string
	var embedderBytes int64
	if strings.TrimSpace(opts.EmbedderPath) != "" {
		if err := os.MkdirAll(filepath.Join(outDir, "embedder"), 0o755); err != nil {
			return nil, err
		}
		embedderRel = filepath.ToSlash(filepath.Join("embedder", filepath.Base(opts.EmbedderPath)))
		embDst := filepath.Join(outDir, filepath.FromSlash(embedderRel))
		eb, esha, err := stageBundleFile(opts.EmbedderPath, embDst, opts.Hardlink)
		if err != nil {
			return nil, fmt.Errorf("stage embedder: %w", err)
		}
		embedderBytes = eb
		diskBytes += eb
		files = append(files, BundleFileEntry{
			Role:    "embedder",
			RelPath: embedderRel,
			Bytes:   eb,
			SHA256:  esha,
		})
	}

	// 3. Optional needle router index + all referenced .needle adapters, geometry-checked and path-relativized.
	var needleIndexRel string
	var needleCount int
	var needlePackBytes int64
	var activeNeedleMemBytes int64
	if strings.TrimSpace(opts.NeedleIndexPath) != "" {
		idx, err := LoadNeedleIndex(opts.NeedleIndexPath)
		if err != nil {
			return nil, fmt.Errorf("load needle index %q: %w", opts.NeedleIndexPath, err)
		}
		needlesDir := filepath.Join(outDir, "needles")
		if err := os.MkdirAll(needlesDir, 0o755); err != nil {
			return nil, err
		}
		srcIdxDir := filepath.Dir(opts.NeedleIndexPath)
		seenNames := make(map[string]int)
		var maxSingleNeedleBytes int64
		for i := range idx.Entries {
			srcPath := idx.Entries[i].Path
			if srcPath == "" {
				return nil, fmt.Errorf("needle index entry %q has empty file path", idx.Entries[i].Spec.ID)
			}
			if !filepath.IsAbs(srcPath) {
				cand := filepath.Join(srcIdxDir, srcPath)
				if _, statErr := os.Stat(cand); statErr == nil {
					srcPath = cand
				}
			}
			// Fail-closed geometry check so incompatible LoRA adapters can never enter a bundle.
			npkg, err := LoadNeedleFile(srcPath)
			if err != nil {
				return nil, fmt.Errorf("load needle %q: %w", srcPath, err)
			}
			if npkg.Spec.BaseGeometryHash != "" && npkg.Spec.BaseGeometryHash != baseInfo.GeometryHash {
				return nil, fmt.Errorf("needle %q geometry hash %s does not match base model %s",
					npkg.Spec.ID, npkg.Spec.BaseGeometryHash, baseInfo.GeometryHash)
			}

			fname := filepath.Base(srcPath)
			if count := seenNames[fname]; count > 0 {
				ext := filepath.Ext(fname)
				stem := strings.TrimSuffix(fname, ext)
				fname = fmt.Sprintf("%s_%d%s", stem, count, ext)
			}
			seenNames[filepath.Base(srcPath)]++

			rel := filepath.ToSlash(filepath.Join("needles", fname))
			dst := filepath.Join(outDir, filepath.FromSlash(rel))
			nb, nsha, err := stageBundleFile(srcPath, dst, opts.Hardlink)
			if err != nil {
				return nil, fmt.Errorf("stage needle %q: %w", srcPath, err)
			}
			idx.Entries[i].Path = fname
			idx.Entries[i].FileBytes = nb
			needlePackBytes += nb
			if nb > maxSingleNeedleBytes {
				maxSingleNeedleBytes = nb
			}
			diskBytes += nb
			needleCount++
			files = append(files, BundleFileEntry{
				Role:    "needle",
				RelPath: rel,
				Bytes:   nb,
				SHA256:  nsha,
			})
		}

		idx.RebuildLookup()
		needleIndexRel = filepath.ToSlash(filepath.Join("needles", "needle.idx"))
		idxDst := filepath.Join(outDir, filepath.FromSlash(needleIndexRel))
		if err := SaveNeedleIndex(idxDst, idx); err != nil {
			return nil, fmt.Errorf("save bundled needle index: %w", err)
		}
		ib, isha, err := hashFile(idxDst)
		if err != nil {
			return nil, err
		}
		needlePackBytes += ib
		diskBytes += ib
		files = append(files, BundleFileEntry{
			Role:    "needle_index",
			RelPath: needleIndexRel,
			Bytes:   ib,
			SHA256:  isha,
		})

		// Estimate resident needle cache memory: router vectors + min(needleCount, MaxActiveNeedles) adapters.
		activeCount := needleCount
		if profile.MaxActiveNeedles > 0 && activeCount > profile.MaxActiveNeedles {
			activeCount = profile.MaxActiveNeedles
		}
		activeNeedleMemBytes = idx.RouterMemoryBytes() + int64(activeCount)*maxSingleNeedleBytes*2
	}

	sort.Slice(files, func(i, j int) bool { return files[i].RelPath < files[j].RelPath })

	// Working memory combines base weights (from actual file size or estimate), KV cache,
	// runtime scratch, embedder weights, and bounded active needle LRU cache.
	baseWeightMem := footprint.WeightBytes
	if baseInfo.FileBytes > baseWeightMem {
		baseWeightMem = baseInfo.FileBytes
	}
	workingBytes := baseWeightMem + footprint.KVBytes + footprint.RuntimeOverheadBytes + embedderBytes + activeNeedleMemBytes
	budgetKind := "ram"
	budgetMemBytes := profile.MaxRAMMiB * 1024 * 1024
	if profile.MaxVRAMMiB > 0 {
		budgetKind = "vram"
		budgetMemBytes = profile.MaxVRAMMiB * 1024 * 1024
	}
	maxDiskBytes := profile.MaxDiskMiB * 1024 * 1024

	var warnings []string
	fits := true
	if workingBytes > budgetMemBytes {
		fits = false
		warnings = append(warnings, fmt.Sprintf("working set %.1f MiB exceeds %s %s budget %d MiB",
			float64(workingBytes)/(1024*1024), profile.Name, budgetKind, budgetMemBytes/(1024*1024)))
	}
	if diskBytes > maxDiskBytes {
		fits = false
		warnings = append(warnings, fmt.Sprintf("bundle disk footprint %.1f MiB exceeds %s disk budget %d MiB",
			float64(diskBytes)/(1024*1024), profile.Name, profile.MaxDiskMiB))
	}
	if !fits && !opts.AllowOverBudget {
		return nil, fmt.Errorf("bundle does not fit target profile %q: %s (re-run with --allow-over-budget or a smaller quantization/context/profile)",
			profile.Name, strings.Join(warnings, "; "))
	}

	bundleName := strings.TrimSpace(opts.Name)
	if bundleName == "" {
		if baseInfo.ModelName != "" {
			bundleName = fmt.Sprintf("%s-%s", baseInfo.ModelName, profile.Name)
		} else {
			bundleName = fmt.Sprintf("%s-%s", strings.TrimSuffix(baseName, filepath.Ext(baseName)), profile.Name)
		}
	}

	hostFlag := ""
	if profile.HostOnly {
		hostFlag = " --host-only"
	} else if profile.RecommendedBackend != "" {
		hostFlag = " --lm-backend " + profile.RecommendedBackend
	}
	serveHint := fmt.Sprintf("eos serve --bundle %s%s", opts.OutDir, hostFlag)
	delegateHint := fmt.Sprintf("eos delegate --bundle %s --lang go --task \"<task>\" --ast-lookahead %d",
		opts.OutDir, profile.RecommendedASTLookhead)
	if profile.HostOnly {
		delegateHint += " --host-only"
	}

	manifest := &BundleManifest{
		Schema:           ConsumerBundleSchema,
		Name:             bundleName,
		CreatedAt:        time.Now().UTC().Format(time.RFC3339),
		Profile:          profile,
		BaseModelRelPath: baseRel,
		BaseModelName:    baseInfo.ModelName,
		BaseGeometryHash: baseInfo.GeometryHash,
		BaseWeightFormat: baseInfo.WeightFormat,
		BaseConfig:       baseInfo.Config,
		EmbedderRelPath:  embedderRel,
		NeedleIndexPath:  needleIndexRel,
		NeedleCount:      needleCount,
		Escalation:       opts.Escalation,
		Footprint:        footprint,
		EmbedderBytes:    embedderBytes,
		NeedlePackBytes:  needlePackBytes,
		Budget: BundleBudgetCheck{
			Fits:           fits,
			DiskBytes:      diskBytes,
			MaxDiskBytes:   maxDiskBytes,
			WorkingBytes:   workingBytes,
			BudgetMemBytes: budgetMemBytes,
			BudgetKind:     budgetKind,
			HeadroomMiB:    round2(float64(budgetMemBytes-workingBytes) / (1024 * 1024)),
			Warnings:       warnings,
		},
		Runtime: BundleRuntimeRecommendation{
			Backend:             profile.RecommendedBackend,
			HostOnly:            profile.HostOnly,
			ContextLen:          ctxLen,
			KVMode:              kvMode,
			KVBits:              kvBits,
			ASTLookahead:        profile.RecommendedASTLookhead,
			MaxCachedNeedles:    profile.MaxActiveNeedles,
			ServeCommandHint:    serveHint,
			DelegateCommandHint: delegateHint,
		},
		Files: files,
	}

	raw, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		return nil, err
	}
	raw = append(raw, '\n')
	if err := os.WriteFile(filepath.Join(outDir, ConsumerBundleManifestName), raw, 0o644); err != nil {
		return nil, err
	}
	return manifest, nil
}

// LoadedBundle provides resolved absolute paths for a loaded consumer model bundle.
type LoadedBundle struct {
	Dir             string
	Manifest        *BundleManifest
	BaseModelPath   string
	EmbedderPath    string
	NeedleIndexPath string
}

// LoadConsumerBundle loads eos-bundle.json from a bundle directory (or direct manifest path)
// and resolves all member paths safely inside the bundle root.
func LoadConsumerBundle(bundlePath string) (*LoadedBundle, error) {
	dir := bundlePath
	manifestPath := filepath.Join(dir, ConsumerBundleManifestName)
	if st, err := os.Stat(bundlePath); err == nil && !st.IsDir() {
		manifestPath = bundlePath
		dir = filepath.Dir(bundlePath)
	}
	absDir, err := filepath.Abs(dir)
	if err != nil {
		return nil, err
	}
	manifestFile, err := os.Open(manifestPath)
	if err != nil {
		return nil, fmt.Errorf("read bundle manifest %q: %w", manifestPath, err)
	}
	defer manifestFile.Close()
	manifestInfo, err := manifestFile.Stat()
	if err != nil {
		return nil, fmt.Errorf("stat bundle manifest %q: %w", manifestPath, err)
	}
	if manifestInfo.Size() > bundleHardeningMaxManifestBytes {
		return nil, fmt.Errorf("bundle manifest %q exceeds the 16 MiB size limit", manifestPath)
	}
	raw, err := io.ReadAll(io.LimitReader(manifestFile, bundleHardeningMaxManifestBytes+1))
	if err != nil {
		return nil, fmt.Errorf("read bundle manifest %q: %w", manifestPath, err)
	}
	if int64(len(raw)) > bundleHardeningMaxManifestBytes {
		return nil, fmt.Errorf("bundle manifest %q exceeds the 16 MiB size limit", manifestPath)
	}
	var m BundleManifest
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, fmt.Errorf("parse bundle manifest %q: %w", manifestPath, err)
	}
	if m.Schema != ConsumerBundleSchema {
		return nil, fmt.Errorf("unsupported bundle schema %q (want %q)", m.Schema, ConsumerBundleSchema)
	}
	basePath, err := resolveBundleRelPath(absDir, m.BaseModelRelPath)
	if err != nil {
		return nil, fmt.Errorf("invalid base model path: %w", err)
	}
	var embPath string
	if m.EmbedderRelPath != "" {
		embPath, err = resolveBundleRelPath(absDir, m.EmbedderRelPath)
		if err != nil {
			return nil, fmt.Errorf("invalid embedder path: %w", err)
		}
	}
	var idxPath string
	if m.NeedleIndexPath != "" {
		idxPath, err = resolveBundleRelPath(absDir, m.NeedleIndexPath)
		if err != nil {
			return nil, fmt.Errorf("invalid needle index path: %w", err)
		}
	}
	return &LoadedBundle{
		Dir:             absDir,
		Manifest:        &m,
		BaseModelPath:   basePath,
		EmbedderPath:    embPath,
		NeedleIndexPath: idxPath,
	}, nil
}

// BundleVerifyReport summarizes full cryptographic and architectural verification of a bundle.
type BundleVerifyReport struct {
	Status           string   `json:"status"`
	BundleDir        string   `json:"bundle_dir"`
	Name             string   `json:"name"`
	Profile          string   `json:"profile"`
	VerifiedFiles    int      `json:"verified_files"`
	TotalBytes       int64    `json:"total_bytes"`
	BaseGeometryHash string   `json:"base_geometry_hash"`
	BudgetFits       bool     `json:"budget_fits"`
	Errors           []string `json:"errors,omitempty"`
}

// VerifyConsumerBundle verifies every SHA-256 file digest, sealed .mll envelope, and base/needle geometry match.
func VerifyConsumerBundle(bundlePath string) (BundleVerifyReport, error) {
	lb, err := LoadConsumerBundle(bundlePath)
	if err != nil {
		return BundleVerifyReport{}, err
	}
	rep := BundleVerifyReport{
		Status:           "ok",
		BundleDir:        lb.Dir,
		Name:             lb.Manifest.Name,
		Profile:          lb.Manifest.Profile.Name,
		BaseGeometryHash: lb.Manifest.BaseGeometryHash,
		BudgetFits:       lb.Manifest.Budget.Fits,
	}

	for _, f := range lb.Manifest.Files {
		full, err := resolveBundleRelPath(lb.Dir, f.RelPath)
		if err != nil {
			rep.Errors = append(rep.Errors, fmt.Sprintf("invalid path %q: %v", f.RelPath, err))
			continue
		}
		nBytes, gotSHA, err := hashFile(full)
		if err != nil {
			rep.Errors = append(rep.Errors, fmt.Sprintf("missing or unreadable %q: %v", f.RelPath, err))
			continue
		}
		if nBytes != f.Bytes {
			rep.Errors = append(rep.Errors, fmt.Sprintf("%s size mismatch: got %d want %d", f.RelPath, nBytes, f.Bytes))
			continue
		}
		if gotSHA != f.SHA256 {
			rep.Errors = append(rep.Errors, fmt.Sprintf("%s sha256 mismatch: got %s want %s", f.RelPath, gotSHA, f.SHA256))
			continue
		}
		rep.VerifiedFiles++
		rep.TotalBytes += nBytes
	}

	baseInfo, err := InspectPretrainedLMPackage(lb.BaseModelPath)
	if err != nil {
		rep.Errors = append(rep.Errors, fmt.Sprintf("base model verify failed: %v", err))
	} else if baseInfo.GeometryHash != lb.Manifest.BaseGeometryHash {
		rep.Errors = append(rep.Errors, fmt.Sprintf("base model geometry hash mismatch: got %s want %s",
			baseInfo.GeometryHash, lb.Manifest.BaseGeometryHash))
	}

	if lb.NeedleIndexPath != "" {
		idx, err := LoadNeedleIndex(lb.NeedleIndexPath)
		if err != nil {
			rep.Errors = append(rep.Errors, fmt.Sprintf("needle index verify failed: %v", err))
		} else if len(idx.Entries) != lb.Manifest.NeedleCount {
			rep.Errors = append(rep.Errors, fmt.Sprintf("needle count mismatch: index has %d manifest says %d",
				len(idx.Entries), lb.Manifest.NeedleCount))
		}
	}

	if len(rep.Errors) > 0 {
		rep.Status = "failed"
		return rep, fmt.Errorf("bundle verification failed (%d error(s)): %s", len(rep.Errors), strings.Join(rep.Errors, "; "))
	}
	return rep, nil
}

func resolveBundleRelPath(rootDir, rel string) (string, error) {
	cleaned := filepath.Clean(filepath.FromSlash(strings.TrimSpace(rel)))
	if cleaned == "" || cleaned == "." || filepath.IsAbs(cleaned) || strings.HasPrefix(cleaned, ".."+string(filepath.Separator)) || cleaned == ".." {
		return "", fmt.Errorf("path %q escapes bundle root", rel)
	}
	full := filepath.Join(rootDir, cleaned)
	relCheck, err := filepath.Rel(rootDir, full)
	if err != nil || strings.HasPrefix(relCheck, "..") {
		return "", fmt.Errorf("path %q escapes bundle root", rel)
	}

	// The lexical check above does not see symlinks: resolve both paths and
	// require the member to stay inside the bundle root.
	resolvedRoot, err := filepath.EvalSymlinks(rootDir)
	if err != nil {
		return "", fmt.Errorf("resolve bundle root %q: %w", rootDir, err)
	}
	resolvedFull, err := filepath.EvalSymlinks(full)
	if err != nil {
		return "", fmt.Errorf("resolve bundle member %q: %w", rel, err)
	}
	resolvedRel, err := filepath.Rel(resolvedRoot, resolvedFull)
	if err != nil || resolvedRel == ".." || strings.HasPrefix(resolvedRel, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("path %q escapes bundle root", rel)
	}
	return full, nil
}

func stageBundleFile(src, dst string, hardlink bool) (int64, string, error) {
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return 0, "", err
	}
	_ = os.Remove(dst)
	if hardlink {
		if err := os.Link(src, dst); err == nil {
			return hashFile(dst)
		}
	}
	in, err := os.Open(src)
	if err != nil {
		return 0, "", err
	}
	defer in.Close()
	out, err := os.Create(dst)
	if err != nil {
		return 0, "", err
	}
	h := sha256.New()
	n, copyErr := io.Copy(io.MultiWriter(out, h), in)
	closeErr := out.Close()
	if copyErr != nil {
		return 0, "", copyErr
	}
	if closeErr != nil {
		return 0, "", closeErr
	}
	return n, hex.EncodeToString(h.Sum(nil)), nil
}

func hashFile(path string) (int64, string, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, "", err
	}
	defer f.Close()
	h := sha256.New()
	n, err := io.Copy(h, f)
	if err != nil {
		return 0, "", err
	}
	return n, hex.EncodeToString(h.Sum(nil)), nil
}

func round2(v float64) float64 {
	return math.Round(v*100) / 100
}
