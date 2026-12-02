package eosruntime

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"m31labs.dev/eos/runtime/backend"
)

// NeedleToDecoderLoRA converts a quantized or FP32 NeedlePackage into a DecoderLoRAAdapter
// compatible with DecoderModel.SetLoRA, verifying geometry compatibility against cfg.
func NeedleToDecoderLoRA(pkg *NeedlePackage, cfg DecoderConfig, weight float32) (DecoderLoRAAdapter, error) {
	if pkg == nil {
		return DecoderLoRAAdapter{}, fmt.Errorf("nil needle package")
	}
	if err := cfg.NormalizeAndValidate(); err != nil {
		return DecoderLoRAAdapter{}, fmt.Errorf("invalid decoder config: %w", err)
	}
	if math.IsNaN(float64(weight)) || math.IsInf(float64(weight), 0) {
		return DecoderLoRAAdapter{}, fmt.Errorf("invalid needle weight %v", weight)
	}
	wantGeom := DecoderConfigGeometryHash(cfg)
	if gotGeom := strings.TrimSpace(pkg.Spec.BaseGeometryHash); gotGeom != "" && gotGeom != wantGeom {
		return DecoderLoRAAdapter{}, fmt.Errorf(
			"needle %q base geometry hash %s does not match decoder geometry %s",
			pkg.Spec.ID, gotGeom, wantGeom,
		)
	}

	rank := pkg.Spec.Rank
	if rank <= 0 {
		return DecoderLoRAAdapter{}, fmt.Errorf("needle %q rank must be > 0, got %d", pkg.Spec.ID, rank)
	}
	alpha := pkg.Spec.Alpha
	if math.IsNaN(float64(alpha)) || math.IsInf(float64(alpha), 0) || alpha < 0 {
		return DecoderLoRAAdapter{}, fmt.Errorf("needle %q invalid alpha %v", pkg.Spec.ID, alpha)
	}
	if alpha == 0 {
		alpha = float32(rank) * 2
	}
	if len(pkg.Tensors) == 0 {
		return DecoderLoRAAdapter{}, fmt.Errorf("needle %q contains no tensors", pkg.Spec.ID)
	}

	hidden := cfg.HiddenSize
	inter := cfg.IntermediateSize
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim

	expectedDims := func(mod string) (inDim, outDim int, err error) {
		switch mod {
		case "q_proj":
			return hidden, qDim, nil
		case "k_proj":
			return hidden, kvDim, nil
		case "v_proj":
			return hidden, kvDim, nil
		case "o_proj":
			return qDim, hidden, nil
		case "gate_proj":
			return hidden, inter, nil
		case "up_proj":
			return hidden, inter, nil
		case "down_proj":
			return inter, hidden, nil
		default:
			return 0, 0, fmt.Errorf("unsupported needle LoRA module %q", mod)
		}
	}

	type pairKey struct {
		layer  int
		module string
	}
	type tensorPair struct {
		a    NeedleTensor
		b    NeedleTensor
		hasA bool
		hasB bool
	}

	pairs := make(map[pairKey]*tensorPair)
	keys := make([]pairKey, 0, len(pkg.Tensors)/2)
	for name, nt := range pkg.Tensors {
		parsed, err := parseNeedleTensorName(name)
		if err != nil {
			return DecoderLoRAAdapter{}, err
		}
		if parsed.layer < 0 || parsed.layer >= cfg.NumHiddenLayers {
			return DecoderLoRAAdapter{}, fmt.Errorf(
				"needle tensor %q layer %d out of range [0, %d)",
				name, parsed.layer, cfg.NumHiddenLayers,
			)
		}
		k := pairKey{layer: parsed.layer, module: parsed.module}
		p, ok := pairs[k]
		if !ok {
			p = &tensorPair{}
			pairs[k] = p
			keys = append(keys, k)
		}
		if parsed.side == "lora_A" {
			p.a = nt
			p.hasA = true
		} else {
			p.b = nt
			p.hasB = true
		}
	}

	sort.Slice(keys, func(i, j int) bool {
		if keys[i].layer != keys[j].layer {
			return keys[i].layer < keys[j].layer
		}
		return keys[i].module < keys[j].module
	})

	layers := make([]DecoderLoRALayer, cfg.NumHiddenLayers)
	for _, k := range keys {
		p := pairs[k]
		if !p.hasA || !p.hasB {
			return DecoderLoRAAdapter{}, fmt.Errorf(
				"needle %q layer %d module %q missing lora_A or lora_B",
				pkg.Spec.ID, k.layer, k.module,
			)
		}
		inDim, outDim, err := expectedDims(k.module)
		if err != nil {
			return DecoderLoRAAdapter{}, err
		}
		if p.a.Rows != rank || p.a.Cols != inDim {
			return DecoderLoRAAdapter{}, fmt.Errorf(
				"needle layer.%d.%s.lora_A shape [%d, %d], want [%d, %d]",
				k.layer, k.module, p.a.Rows, p.a.Cols, rank, inDim,
			)
		}
		if p.b.Rows != outDim || p.b.Cols != rank {
			return DecoderLoRAAdapter{}, fmt.Errorf(
				"needle layer.%d.%s.lora_B shape [%d, %d], want [%d, %d]",
				k.layer, k.module, p.b.Rows, p.b.Cols, outDim, rank,
			)
		}
		aVals, err := p.a.DequantizeF32()
		if err != nil {
			return DecoderLoRAAdapter{}, fmt.Errorf("dequantize layer.%d.%s.lora_A: %w", k.layer, k.module, err)
		}
		bVals, err := p.b.DequantizeF32()
		if err != nil {
			return DecoderLoRAAdapter{}, fmt.Errorf("dequantize layer.%d.%s.lora_B: %w", k.layer, k.module, err)
		}
		mat := &DecoderLoRAMatrix{
			Rank:   rank,
			InDim:  inDim,
			OutDim: outDim,
			A:      aVals,
			B:      bVals,
		}
		dst := &layers[k.layer]
		switch k.module {
		case "q_proj":
			dst.QProj = mat
		case "k_proj":
			dst.KProj = mat
		case "v_proj":
			dst.VProj = mat
		case "o_proj":
			dst.OProj = mat
		case "gate_proj":
			dst.GateProj = mat
		case "up_proj":
			dst.UpProj = mat
		case "down_proj":
			dst.DownProj = mat
		}
	}

	id := strings.TrimSpace(pkg.Spec.ID)
	if id == "" {
		id = strings.TrimSpace(pkg.Spec.Name)
	}
	return DecoderLoRAAdapter{
		ID:     id,
		Scale:  weight * (alpha / float32(rank)),
		Layers: layers,
	}, nil
}

// TrainNeedleConfig configures surgical frozen-base LoRA needle training on CUDA.
type TrainNeedleConfig struct {
	BaseModelPath           string
	InitHFDir               string
	CorpusPaths             []string
	CorpusSamples           []CorpusSample
	TokenizerPath           string
	OutPath                 string
	OutPEFTDir              string
	PEFTDType               string // default "bf16"
	Spec                    NeedleSpec
	WeightFormat            WeightQuantFormat // default "q8"
	GroupSize               int               // default 64
	Steps                   int
	WarmupSteps             int
	BatchSize               int
	GradAccumSteps          int
	SeqLen                  int
	LearningRate            float32
	MinLearningRate         float32
	WeightDecay             float32
	MaxGradNorm             float32
	Rank                    int
	Alpha                   float32
	Targets                 string // "slim", "attn", "all"
	UseBF16                 bool
	ActivationCheckpointing bool
	UseCUDAGraph            bool
	MaskPrompt              bool
	Seed                    int64
}

// TrainNeedleReport summarizes a completed surgical LoRA needle training run.
type TrainNeedleReport struct {
	Status          string            `json:"status"`
	NeedleID        string            `json:"needle_id"`
	OutPath         string            `json:"out_path"`
	OutPEFTDir      string            `json:"out_peft_dir,omitempty"`
	FileBytes       int64             `json:"file_bytes"`
	LoRAParams      int               `json:"lora_params"`
	Rank            int               `json:"rank"`
	Alpha           float32           `json:"alpha"`
	Targets         []string          `json:"targets"`
	Steps           int               `json:"steps"`
	TokensProcessed int64             `json:"tokens_processed"`
	InitialLoss     float32           `json:"initial_loss"`
	FinalLoss       float32           `json:"final_loss"`
	BaseGeometry    string            `json:"base_geometry_hash"`
	PEFTReport      *PEFTExportReport `json:"peft_report,omitempty"`
	ElapsedSeconds  float64           `json:"elapsed_seconds"`
}

type loadedNeedleBase struct {
	decCfg    DecoderConfig
	tok       *HFBPETokenizer
	weights   map[string][]float32
	modelName string
}

func loadNeedleBaseModel(baseModelPath, initHFDir, tokenizerPath string) (loadedNeedleBase, error) {
	baseModelPath = strings.TrimSpace(baseModelPath)
	initHFDir = strings.TrimSpace(initHFDir)
	tokenizerPath = strings.TrimSpace(tokenizerPath)
	if baseModelPath == "" && initHFDir == "" {
		return loadedNeedleBase{}, fmt.Errorf("either BaseModelPath or InitHFDir is required")
	}

	var out loadedNeedleBase
	if baseModelPath != "" {
		pkg, err := LoadPretrainedLMPackage(baseModelPath)
		if err != nil {
			return loadedNeedleBase{}, fmt.Errorf("load base .mll %q: %w", baseModelPath, err)
		}
		defer pkg.Model.Close()

		weights, err := decoderModelToEngineWeights(pkg.Model)
		if err != nil {
			return loadedNeedleBase{}, fmt.Errorf("extract base weights from %q: %w", baseModelPath, err)
		}
		out.decCfg = pkg.Config
		out.tok = pkg.Tokenizer
		out.weights = weights
		out.modelName = strings.TrimSpace(pkg.ModelName)
		if out.modelName == "" {
			out.modelName = strings.TrimSuffix(filepath.Base(baseModelPath), filepath.Ext(baseModelPath))
		}
	} else {
		configBytes, err := os.ReadFile(filepath.Join(initHFDir, "config.json"))
		if err != nil {
			return loadedNeedleBase{}, fmt.Errorf("read HF config.json in %q: %w", initHFDir, err)
		}
		col, err := readLMSafeTensorsCollectionFromDir(initHFDir)
		if err != nil {
			return loadedNeedleBase{}, fmt.Errorf("read HF safetensors in %q: %w", initHFDir, err)
		}
		decCfg, _, err := parseHFLMConfig(configBytes, col)
		if err != nil {
			return loadedNeedleBase{}, fmt.Errorf("parse HF config in %q: %w", initHFDir, err)
		}
		engCfg := buildFastEngineConfigForNeedle(decCfg, 16, 1, 1e-4, 0, 1.0, 4, 8, "slim", false, false, false)
		weights, err := loadHFSafeTensorsForEngine(initHFDir, engCfg)
		if err != nil {
			return loadedNeedleBase{}, fmt.Errorf("load HF weights from %q: %w", initHFDir, err)
		}
		if tokenizerPath == "" {
			tokenizerPath = filepath.Join(initHFDir, "tokenizer.json")
		}
		out.decCfg = decCfg
		out.weights = weights
		out.modelName = filepath.Base(filepath.Clean(initHFDir))
	}

	if tokenizerPath != "" {
		tok, err := LoadHFBPETokenizerFromFile(tokenizerPath)
		if err != nil {
			return loadedNeedleBase{}, fmt.Errorf("load tokenizer %q: %w", tokenizerPath, err)
		}
		out.tok = tok
	}
	if out.tok == nil {
		return loadedNeedleBase{}, fmt.Errorf("base model tokenizer is required")
	}
	if out.decCfg.HiddenSize != out.decCfg.NumAttentionHeads*out.decCfg.HeadDim {
		return loadedNeedleBase{}, fmt.Errorf(
			"base model HiddenSize=%d != NumAttentionHeads*HeadDim (%d*%d=%d) unsupported by FastTransformerEngine",
			out.decCfg.HiddenSize, out.decCfg.NumAttentionHeads, out.decCfg.HeadDim,
			out.decCfg.NumAttentionHeads*out.decCfg.HeadDim,
		)
	}
	return out, nil
}

func decoderModelToEngineWeights(m *DecoderModel) (map[string][]float32, error) {
	if m == nil {
		return nil, fmt.Errorf("nil decoder model")
	}
	cfg := m.Config
	tokEmbed, err := dequantizeLinearWeightF32(m.EmbedTokens)
	if err != nil {
		return nil, fmt.Errorf("dequantize embed_tokens: %w", err)
	}
	weights := make(map[string][]float32, 3+cfg.NumHiddenLayers*8)
	weights["tok_embed"] = tokEmbed
	weights["final_norm_w"] = append([]float32(nil), m.Norm...)
	if !cfg.TieWordEmbeddings {
		if m.LMHead != nil {
			lmHead, err := dequantizeLinearWeightF32(m.LMHead)
			if err != nil {
				return nil, fmt.Errorf("dequantize lm_head: %w", err)
			}
			weights["lm_head"] = lmHead
		} else {
			weights["lm_head"] = append([]float32(nil), tokEmbed...)
		}
	}

	for l, lw := range m.Layers {
		p := fmt.Sprintf("layer.%d.", l)
		weights[p+"norm1_w"] = append([]float32(nil), lw.InputLayernorm...)
		weights[p+"norm2_w"] = append([]float32(nil), lw.PostAttentionLayernorm...)
		if weights[p+"wq"], err = dequantizeLinearWeightF32(lw.QProj); err != nil {
			return nil, fmt.Errorf("dequantize layer %d q_proj: %w", l, err)
		}
		if weights[p+"wk"], err = dequantizeLinearWeightF32(lw.KProj); err != nil {
			return nil, fmt.Errorf("dequantize layer %d k_proj: %w", l, err)
		}
		if weights[p+"wv"], err = dequantizeLinearWeightF32(lw.VProj); err != nil {
			return nil, fmt.Errorf("dequantize layer %d v_proj: %w", l, err)
		}
		if weights[p+"wo"], err = dequantizeLinearWeightF32(lw.OProj); err != nil {
			return nil, fmt.Errorf("dequantize layer %d o_proj: %w", l, err)
		}
		wGate, err := dequantizeLinearWeightF32(lw.GateProj)
		if err != nil {
			return nil, fmt.Errorf("dequantize layer %d gate_proj: %w", l, err)
		}
		wUp, err := dequantizeLinearWeightF32(lw.UpProj)
		if err != nil {
			return nil, fmt.Errorf("dequantize layer %d up_proj: %w", l, err)
		}
		wGateUp := make([]float32, len(wGate)+len(wUp))
		copy(wGateUp, wGate)
		copy(wGateUp[len(wGate):], wUp)
		weights[p+"wgate_up"] = wGateUp
		if weights[p+"wdown"], err = dequantizeLinearWeightF32(lw.DownProj); err != nil {
			return nil, fmt.Errorf("dequantize layer %d down_proj: %w", l, err)
		}
	}
	return weights, nil
}

func buildFastEngineConfigForNeedle(
	decCfg DecoderConfig,
	seqLen, batchSize int,
	lr, weightDecay, maxGradNorm float32,
	rank int,
	alpha float32,
	targets string,
	useBF16, actCkpt, useCUDAGraph bool,
) backend.FastTransformerConfig {
	normEps := decCfg.RMSNormEps
	if normEps <= 0 {
		normEps = 1e-6
	}
	ropeBase := decCfg.RopeTheta
	if ropeBase <= 0 {
		ropeBase = 1000000.0
	}
	return backend.FastTransformerConfig{
		VocabSize:               decCfg.VocabSize,
		MaxSeqLen:               seqLen,
		MaxBatchSize:            batchSize,
		ModelDim:                decCfg.HiddenSize,
		FFNDim:                  decCfg.IntermediateSize,
		NumLayers:               decCfg.NumHiddenLayers,
		NumQHeads:               decCfg.NumAttentionHeads,
		NumKVHeads:              decCfg.NumKeyValueHeads,
		LoopStart:               decCfg.LoopStart,
		LoopEnd:                 decCfg.LoopEnd,
		LoopPasses:              decCfg.LoopPasses,
		SlidingWindowSize:       decCfg.SlidingWindowSize,
		GlobalLayerStride:       decCfg.GlobalLayerStride,
		Causal:                  true,
		UseRMSNorm:              true,
		UseSwiGLU:               true,
		UseBF16:                 useBF16,
		ActivationCheckpointing: actCkpt,
		UseCUDAGraph:            useCUDAGraph,
		TieEmbeddings:           decCfg.TieWordEmbeddings,
		NormEps:                 float32(normEps),
		RoPEBase:                float32(ropeBase),
		LearningRate:            lr,
		WeightDecay:             weightDecay,
		Beta1:                   0.9,
		Beta2:                   0.95,
		AdamEps:                 1e-8,
		MaxGradNorm:             maxGradNorm,
		LoRARank:                rank,
		LoRAAlpha:               alpha,
		LoRATargets:             targets,
	}
}

type needleHyperParams struct {
	weightFmt      WeightQuantFormat
	groupSize      int
	peftDType      string
	steps          int
	warmupSteps    int
	batchSize      int
	gradAccumSteps int
	seqLen         int
	lr             float32
	minLR          float32
	maxGradNorm    float32
	rank           int
	alpha          float32
	targets        string
	seed           int64
}

func resolveNeedleHyperParams(cfg TrainNeedleConfig) (needleHyperParams, error) {
	hp := needleHyperParams{
		weightFmt:      cfg.WeightFormat,
		groupSize:      cfg.GroupSize,
		peftDType:      strings.TrimSpace(cfg.PEFTDType),
		steps:          cfg.Steps,
		warmupSteps:    cfg.WarmupSteps,
		batchSize:      cfg.BatchSize,
		gradAccumSteps: cfg.GradAccumSteps,
		seqLen:         cfg.SeqLen,
		lr:             cfg.LearningRate,
		minLR:          cfg.MinLearningRate,
		maxGradNorm:    cfg.MaxGradNorm,
		rank:           cfg.Rank,
		alpha:          cfg.Alpha,
		targets:        strings.TrimSpace(cfg.Targets),
		seed:           cfg.Seed,
	}
	if hp.weightFmt == "" {
		hp.weightFmt = WeightFormatQ8
	}
	parsedFmt, err := ParseWeightQuantFormat(string(hp.weightFmt))
	if err != nil {
		return hp, err
	}
	if parsedFmt != WeightFormatQ4 && parsedFmt != WeightFormatQ8 && parsedFmt != WeightFormatF32 {
		return hp, fmt.Errorf("needle weight format %q unsupported (want q4, q8, or f32)", parsedFmt)
	}
	hp.weightFmt = parsedFmt
	if hp.groupSize <= 0 {
		hp.groupSize = defaultLinearWeightGroupSize
	}
	if hp.peftDType == "" {
		hp.peftDType = "bf16"
	}
	if hp.steps <= 0 {
		hp.steps = 100
	}
	if hp.batchSize <= 0 {
		hp.batchSize = 4
	}
	if hp.gradAccumSteps <= 0 {
		hp.gradAccumSteps = 1
	}
	if hp.seqLen <= 0 {
		hp.seqLen = 256
	}
	if hp.lr <= 0 {
		hp.lr = 3e-4
	}
	if hp.minLR <= 0 {
		hp.minLR = hp.lr * 0.1
	}
	if hp.maxGradNorm < 0 {
		hp.maxGradNorm = 0
	} else if hp.maxGradNorm == 0 {
		hp.maxGradNorm = 1.0
	}
	if hp.warmupSteps <= 0 && hp.steps >= 10 {
		hp.warmupSteps = max(1, hp.steps/10)
	}
	if hp.rank <= 0 {
		hp.rank = cfg.Spec.Rank
	}
	if hp.rank <= 0 {
		hp.rank = 4
	}
	if hp.alpha <= 0 {
		hp.alpha = cfg.Spec.Alpha
	}
	if hp.alpha <= 0 {
		hp.alpha = float32(hp.rank) * 2
	}
	if hp.targets == "" {
		if len(cfg.Spec.Targets) > 0 {
			hp.targets = strings.Join(cfg.Spec.Targets, ",")
		} else {
			hp.targets = "slim"
		}
	}
	if hp.seed == 0 {
		hp.seed = 42
	}
	return hp, nil
}

func runLoRATrainingLoop(
	engine backend.FastTransformerEngine,
	packedIn, packedTgt []int32,
	numSeqs int,
	hp needleHyperParams,
	useCUDAGraph bool,
) (initialLoss, finalLoss float32, tokensProcessed int64, err error) {
	cursor := 0
	for step := 0; step < hp.steps; step++ {
		lr := cosineWarmupLR(hp.lr, hp.minLR, step, hp.warmupSteps, hp.steps)
		if err := engine.SetLearningRate(lr); err != nil {
			return 0, 0, 0, fmt.Errorf("step %d SetLearningRate: %w", step, err)
		}

		var stepLoss float32
		if useCUDAGraph && hp.gradAccumSteps == 1 {
			bTok, bTgt, nextCur := gatherBatchSlice(packedIn, packedTgt, numSeqs, hp.seqLen, cursor, hp.batchSize)
			cursor = nextCur
			res, err := engine.TrainStep(bTok, bTgt, hp.batchSize, hp.seqLen)
			if err != nil {
				return 0, 0, 0, fmt.Errorf("step %d TrainStep: %w", step, err)
			}
			stepLoss = res.Loss
			tokensProcessed += int64(hp.batchSize * hp.seqLen)
		} else {
			if err := engine.ZeroGrads(); err != nil {
				return 0, 0, 0, fmt.Errorf("step %d ZeroGrads: %w", step, err)
			}
			var lossSum float64
			var validSum int
			for acc := 0; acc < hp.gradAccumSteps; acc++ {
				bTok, bTgt, nextCur := gatherBatchSlice(packedIn, packedTgt, numSeqs, hp.seqLen, cursor, hp.batchSize)
				cursor = nextCur
				microLoss, validCnt, err := engine.AccumulateGradients(bTok, bTgt, hp.batchSize, hp.seqLen)
				if err != nil {
					return 0, 0, 0, fmt.Errorf("step %d accum %d: %w", step, acc, err)
				}
				lossSum += float64(microLoss) * float64(max(1, validCnt))
				validSum += validCnt
				tokensProcessed += int64(hp.batchSize * hp.seqLen)
			}
			gradScale := float32(1.0) / float32(hp.gradAccumSteps)
			if _, err := engine.StepOptimizer(gradScale); err != nil {
				return 0, 0, 0, fmt.Errorf("step %d StepOptimizer: %w", step, err)
			}
			if validSum > 0 {
				stepLoss = float32(lossSum / float64(validSum))
			}
		}

		if step == 0 {
			initialLoss = stepLoss
		}
		finalLoss = stepLoss
	}
	return initialLoss, finalLoss, tokensProcessed, nil
}

func collectNeedleTargetsFromWeights(weights map[string][]float32) []string {
	set := make(map[string]struct{})
	for name := range weights {
		if parsed, err := parseNeedleTensorName(name); err == nil {
			set[parsed.module] = struct{}{}
		}
	}
	out := make([]string, 0, len(set))
	for m := range set {
		out = append(out, m)
	}
	sort.Strings(out)
	return out
}

func finalizeAndSaveNeedle(
	spec NeedleSpec,
	baseModelName string,
	decCfg DecoderConfig,
	hp needleHyperParams,
	loraParams int,
	loraWeights map[string][]float32,
	initialLoss, finalLoss float32,
	tokensProcessed int64,
	outPath, outPEFTDir string,
	started time.Time,
) (TrainNeedleReport, error) {
	if strings.TrimSpace(spec.ID) == "" {
		spec.ID = sanitizeNeedleID(spec.Name)
	}
	if strings.TrimSpace(spec.ID) == "" {
		base := filepath.Base(outPath)
		spec.ID = sanitizeNeedleID(strings.TrimSuffix(base, filepath.Ext(base)))
	}
	if strings.TrimSpace(spec.ID) == "" {
		spec.ID = "needle"
	}
	if strings.TrimSpace(spec.Name) == "" {
		spec.Name = spec.ID
	}
	if strings.TrimSpace(spec.BaseModel) == "" {
		spec.BaseModel = baseModelName
	}
	spec.BaseGeometryHash = DecoderConfigGeometryHash(decCfg)
	spec.Rank = hp.rank
	spec.Alpha = hp.alpha
	spec.Targets = collectNeedleTargetsFromWeights(loraWeights)
	spec.Metrics.TrainSteps = hp.steps
	spec.Metrics.InitialLoss = initialLoss
	spec.Metrics.FinalLoss = finalLoss
	if strings.TrimSpace(spec.Metrics.CreatedAt) == "" {
		spec.Metrics.CreatedAt = time.Now().UTC().Format(time.RFC3339)
	}

	pkg, err := QuantizeNeedleFromF32(spec, loraWeights, hp.weightFmt, hp.groupSize)
	if err != nil {
		return TrainNeedleReport{}, fmt.Errorf("QuantizeNeedleFromF32: %w", err)
	}
	if err := SaveNeedleFile(outPath, pkg); err != nil {
		return TrainNeedleReport{}, fmt.Errorf("SaveNeedleFile: %w", err)
	}

	var peftReport *PEFTExportReport
	if strings.TrimSpace(outPEFTDir) != "" {
		rep, err := ExportNeedleToPEFT(pkg, outPEFTDir, hp.peftDType)
		if err != nil {
			return TrainNeedleReport{}, fmt.Errorf("ExportNeedleToPEFT: %w", err)
		}
		peftReport = &rep
	}

	return TrainNeedleReport{
		Status:          "ok",
		NeedleID:        pkg.Spec.ID,
		OutPath:         outPath,
		OutPEFTDir:      outPEFTDir,
		FileBytes:       pkg.FileBytes,
		LoRAParams:      loraParams,
		Rank:            pkg.Spec.Rank,
		Alpha:           pkg.Spec.Alpha,
		Targets:         append([]string(nil), pkg.Spec.Targets...),
		Steps:           hp.steps,
		TokensProcessed: tokensProcessed,
		InitialLoss:     initialLoss,
		FinalLoss:       finalLoss,
		BaseGeometry:    pkg.Spec.BaseGeometryHash,
		PEFTReport:      peftReport,
		ElapsedSeconds:  time.Since(started).Seconds(),
	}, nil
}

func loadNeedleCorpusSamples(paths []string, inline []CorpusSample) ([]CorpusSample, error) {
	samples := make([]CorpusSample, 0, len(inline))
	for _, s := range inline {
		if strings.TrimSpace(s.Text) != "" {
			samples = append(samples, s)
		} else if s.FIMPrefix != "" || s.FIMSuffix != "" || s.FIMMiddle != "" {
			s.Text = fmt.Sprintf("<|repo_ctx|>%s\n<|fim_prefix|>%s<|fim_suffix|>%s<|fim_middle|>%s",
				s.RepoCtx, s.FIMPrefix, s.FIMSuffix, s.FIMMiddle)
			samples = append(samples, s)
		} else if s.Before != "" || s.Edit != "" {
			s.Text = fmt.Sprintf("<|repo_ctx|>%s\n<|file|>%s\n<|before|>%s\n<|task|>%s\n<|edit|>%s",
				s.RepoCtx, s.File, s.Before, s.Task, s.Edit)
			samples = append(samples, s)
		}
	}
	if len(paths) > 0 {
		loaded, err := LoadCorpusSamples(paths)
		if err != nil {
			return nil, err
		}
		samples = append(samples, loaded...)
	}
	if len(samples) == 0 {
		return nil, fmt.Errorf("at least one corpus path or inline sample is required")
	}
	return samples, nil
}

// RunNeedleTraining runs frozen-base surgical LoRA training on CUDA over a sealed `.mll`
// or Hugging Face base model, saves the quantized `.needle` package, and optionally exports
// a Hugging Face PEFT adapter directory.
func RunNeedleTraining(cfg TrainNeedleConfig) (TrainNeedleReport, error) {
	started := time.Now()
	if strings.TrimSpace(cfg.OutPath) == "" {
		return TrainNeedleReport{}, fmt.Errorf("OutPath is required")
	}
	hp, err := resolveNeedleHyperParams(cfg)
	if err != nil {
		return TrainNeedleReport{}, err
	}
	samples, err := loadNeedleCorpusSamples(cfg.CorpusPaths, cfg.CorpusSamples)
	if err != nil {
		return TrainNeedleReport{}, err
	}
	base, err := loadNeedleBaseModel(cfg.BaseModelPath, cfg.InitHFDir, cfg.TokenizerPath)
	if err != nil {
		return TrainNeedleReport{}, err
	}
	defaultLang := ""
	if len(cfg.Spec.Languages) > 0 {
		defaultLang = cfg.Spec.Languages[0]
	}
	samples = formatNeedleCorpusSamples(samples, base.tok, defaultLang)

	packedIn, packedTgt, numSeqs, err := packTLMSequences(samples, base.tok, hp.seqLen, cfg.MaskPrompt)
	if err != nil {
		return TrainNeedleReport{}, err
	}

	useGraph := cfg.UseCUDAGraph && hp.gradAccumSteps == 1
	engCfg := buildFastEngineConfigForNeedle(
		base.decCfg, hp.seqLen, hp.batchSize,
		hp.lr, cfg.WeightDecay, hp.maxGradNorm,
		hp.rank, hp.alpha, hp.targets,
		cfg.UseBF16, cfg.ActivationCheckpointing, useGraph,
	)
	engine, err := backend.NewFastTransformerEngine(engCfg)
	if err != nil {
		return TrainNeedleReport{}, fmt.Errorf("init FastTransformerEngine (LoRA): %w", err)
	}
	defer engine.Close()

	if err := engine.LoadWeightsF32(base.weights); err != nil {
		return TrainNeedleReport{}, fmt.Errorf("LoadWeightsF32: %w", err)
	}
	if err := engine.ResetLoRA(hp.seed); err != nil {
		return TrainNeedleReport{}, fmt.Errorf("ResetLoRA: %w", err)
	}

	initLoss, finalLoss, tokensProcessed, err := runLoRATrainingLoop(engine, packedIn, packedTgt, numSeqs, hp, useGraph)
	if err != nil {
		return TrainNeedleReport{}, err
	}

	loraWeights, err := engine.ExportLoRAF32()
	if err != nil {
		return TrainNeedleReport{}, fmt.Errorf("ExportLoRAF32: %w", err)
	}

	return finalizeAndSaveNeedle(
		cfg.Spec, base.modelName, base.decCfg, hp, engine.LoRAParams(), loraWeights,
		initLoss, finalLoss, tokensProcessed, cfg.OutPath, cfg.OutPEFTDir, started,
	)
}

func formatNeedleCorpusSamples(samples []CorpusSample, tok *HFBPETokenizer, defaultLang string) []CorpusSample {
	if len(samples) == 0 {
		return samples
	}
	promptFormat := DetectSurgicalPromptFormat(tok, "")
	eosMarker := "<|endoftext|>"
	if promptFormat == "chatml" {
		if tok != nil {
			if _, ok := tok.TokenID("<|im_end|>"); ok {
				eosMarker = "<|im_end|>"
			}
		} else {
			eosMarker = "<|im_end|>"
		}
	}

	out := make([]CorpusSample, len(samples))
	for i, s := range samples {
		out[i] = s
		lang := strings.TrimSpace(s.Language)
		if lang == "" {
			lang = defaultLang
		}
		hasFIM := s.FIMPrefix != "" || s.FIMSuffix != "" || s.FIMMiddle != ""
		hasEdit := s.Before != "" || s.Edit != ""

		if promptFormat == "chatml" {
			if hasFIM {
				prompt := FormatSurgicalPrompt(tok, "chatml", s.Task, lang, s.RepoCtx, s.FIMPrefix, "", s.FIMSuffix)
				out[i].Text = prompt + s.FIMMiddle + eosMarker
				continue
			}
			if hasEdit {
				prompt := FormatSurgicalPrompt(tok, "chatml", s.Task, lang, s.RepoCtx, s.Before, "", "")
				out[i].Text = prompt + s.Edit + eosMarker
				continue
			}
		} else if hasFIM && s.Task != "" && !strings.HasPrefix(s.Text, "<|needle_spec|>") {
			prompt := FormatSurgicalPrompt(tok, "fim", s.Task, lang, s.RepoCtx, s.FIMPrefix, "", s.FIMSuffix)
			out[i].Text = prompt + s.FIMMiddle
		}
	}
	return out
}

// FoundryNeedleJob defines one surgical needle minting job inside a FoundryBlueprint.
type FoundryNeedleJob struct {
	Spec        NeedleSpec `json:"spec"`
	PromptsPath string     `json:"prompts_path,omitempty"`
	DatasetPath string     `json:"dataset_path,omitempty"`
	Steps       int        `json:"steps,omitempty"`
}

// FoundryBlueprint describes a batch of surgical LoRA needles to distill, train, export, and index.
type FoundryBlueprint struct {
	Name         string             `json:"name,omitempty"`
	TeacherModel string             `json:"teacher_model,omitempty"`
	Jobs         []FoundryNeedleJob `json:"jobs"`
}

// FoundryMintConfig configures a RunNeedleFoundryMint batch pipeline run.
type FoundryMintConfig struct {
	BaseModelPath   string
	InitHFDir       string
	BlueprintPath   string
	OutDir          string
	TeacherEndpoint string
	TeacherAPIKey   string
	TeacherModel    string
	EmbedderPath    string
	WeightFormat    WeightQuantFormat
	GroupSize       int
	EmbedFormat     NeedleEmbedFormat
	Rank            int
	Alpha           float32
	Targets         string
	Steps           int
	BatchSize       int
	SeqLen          int
	LearningRate    float32
	UseBF16         bool
	PEFTDType       string
	Workers         int
}

// FoundryMintReport summarizes a completed foundry needle minting run.
type FoundryMintReport struct {
	Status         string              `json:"status"`
	OutDir         string              `json:"out_dir"`
	IndexPath      string              `json:"index_path"`
	ReadmePath     string              `json:"readme_path"`
	WeightFormat   WeightQuantFormat   `json:"weight_format"`
	EmbedFormat    NeedleEmbedFormat   `json:"embed_format"`
	TotalJobs      int                 `json:"total_jobs"`
	Minted         int                 `json:"minted"`
	Failed         int                 `json:"failed"`
	Reports        []TrainNeedleReport `json:"reports"`
	ElapsedSeconds float64             `json:"elapsed_seconds"`
}

func sanitizeNeedleID(raw string) string {
	raw = strings.ToLower(strings.TrimSpace(raw))
	if raw == "" {
		return ""
	}
	var b strings.Builder
	prevDash := false
	for _, r := range raw {
		isAlnum := (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9')
		if isAlnum {
			b.WriteRune(r)
			prevDash = false
		} else if !prevDash && b.Len() > 0 {
			b.WriteByte('-')
			prevDash = true
		}
	}
	return strings.Trim(b.String(), "-")
}

func resolveBlueprintRelativePath(blueprintDir, p string) string {
	p = strings.TrimSpace(p)
	if p == "" || filepath.IsAbs(p) {
		return p
	}
	if _, err := os.Stat(p); err == nil {
		return p
	}
	cand := filepath.Join(blueprintDir, p)
	if _, err := os.Stat(cand); err == nil {
		return cand
	}
	return p
}

func normalizeTargetSpecKey(targets string) string {
	t := strings.TrimSpace(targets)
	switch t {
	case "", "slim":
		return "slim"
	case "attn":
		return "attn"
	case "all":
		return "all"
	default:
		parts := strings.Split(t, ",")
		clean := make([]string, 0, len(parts))
		for _, p := range parts {
			if s := strings.TrimSpace(p); s != "" {
				clean = append(clean, s)
			}
		}
		sort.Strings(clean)
		return strings.Join(clean, ",")
	}
}

// RunNeedleFoundryMint executes a FoundryBlueprint end-to-end: optionally distilling verified
// datasets from a teacher endpoint, training each needle while reusing the loaded base engine
// via ResetLoRA, exporting `.needle` and PEFT HF directories, building `<OutDir>/needle.idx`,
// and writing `<OutDir>/README.md`.
func RunNeedleFoundryMint(ctx context.Context, cfg FoundryMintConfig) (FoundryMintReport, error) {
	started := time.Now()
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return FoundryMintReport{}, err
	}
	if strings.TrimSpace(cfg.BlueprintPath) == "" {
		return FoundryMintReport{}, fmt.Errorf("BlueprintPath is required")
	}
	if strings.TrimSpace(cfg.OutDir) == "" {
		return FoundryMintReport{}, fmt.Errorf("OutDir is required")
	}

	bpRaw, err := os.ReadFile(cfg.BlueprintPath)
	if err != nil {
		return FoundryMintReport{}, fmt.Errorf("read blueprint %q: %w", cfg.BlueprintPath, err)
	}
	var bp FoundryBlueprint
	if err := json.Unmarshal(bpRaw, &bp); err != nil {
		return FoundryMintReport{}, fmt.Errorf("parse blueprint %q: %w", cfg.BlueprintPath, err)
	}
	if len(bp.Jobs) == 0 {
		return FoundryMintReport{}, fmt.Errorf("blueprint %q has no jobs", cfg.BlueprintPath)
	}

	needlesDir := filepath.Join(cfg.OutDir, "needles")
	datasetsDir := filepath.Join(cfg.OutDir, "datasets")
	peftRoot := filepath.Join(cfg.OutDir, "peft")
	for _, dir := range []string{needlesDir, datasetsDir, peftRoot} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return FoundryMintReport{}, fmt.Errorf("create foundry dir %q: %w", dir, err)
		}
	}

	base, err := loadNeedleBaseModel(cfg.BaseModelPath, cfg.InitHFDir, "")
	if err != nil {
		return FoundryMintReport{}, err
	}

	defaultRank := cfg.Rank
	if defaultRank <= 0 {
		defaultRank = 4
	}
	defaultAlpha := cfg.Alpha
	if defaultAlpha <= 0 {
		defaultAlpha = float32(defaultRank) * 2
	}
	defaultTargets := strings.TrimSpace(cfg.Targets)
	if defaultTargets == "" {
		defaultTargets = "slim"
	}
	defaultSteps := cfg.Steps
	if defaultSteps <= 0 {
		defaultSteps = 50
	}
	defaultBatch := cfg.BatchSize
	if defaultBatch <= 0 {
		defaultBatch = 4
	}
	defaultSeqLen := cfg.SeqLen
	if defaultSeqLen <= 0 {
		defaultSeqLen = 256
	}
	defaultLR := cfg.LearningRate
	if defaultLR <= 0 {
		defaultLR = 3e-4
	}
	peftDType := strings.TrimSpace(cfg.PEFTDType)
	if peftDType == "" {
		peftDType = "bf16"
	}
	weightFmt := WeightFormatQ8
	if strings.TrimSpace(string(cfg.WeightFormat)) != "" {
		var parseErr error
		weightFmt, parseErr = ParseWeightQuantFormat(string(cfg.WeightFormat))
		if parseErr != nil {
			return FoundryMintReport{}, parseErr
		}
	}
	groupSize := cfg.GroupSize
	if groupSize <= 0 {
		groupSize = defaultLinearWeightGroupSize
	}
	embedFmt := NeedleEmbedFormatF32
	if strings.TrimSpace(string(cfg.EmbedFormat)) != "" {
		var parseErr error
		embedFmt, parseErr = ParseNeedleEmbedFormat(string(cfg.EmbedFormat))
		if parseErr != nil {
			return FoundryMintReport{}, parseErr
		}
	}
	teacherModel := firstNonEmpty(cfg.TeacherModel, bp.TeacherModel)

	sharedCfg := buildFastEngineConfigForNeedle(
		base.decCfg, defaultSeqLen, defaultBatch,
		defaultLR, 0, 1.0,
		defaultRank, defaultAlpha, defaultTargets,
		cfg.UseBF16, false, false,
	)
	sharedEngine, err := backend.NewFastTransformerEngine(sharedCfg)
	if err != nil {
		return FoundryMintReport{}, fmt.Errorf("init shared FastTransformerEngine: %w", err)
	}
	defer sharedEngine.Close()

	if err := sharedEngine.LoadWeightsF32(base.weights); err != nil {
		return FoundryMintReport{}, fmt.Errorf("LoadWeightsF32 into shared engine: %w", err)
	}

	blueprintDir := filepath.Dir(cfg.BlueprintPath)
	sharedTargetKey := normalizeTargetSpecKey(defaultTargets)

	reports := make([]TrainNeedleReport, 0, len(bp.Jobs))
	minted := 0
	failed := 0
	var firstJobErr error

	for idx, job := range bp.Jobs {
		if err := ctx.Err(); err != nil {
			return FoundryMintReport{}, err
		}
		jobStarted := time.Now()
		spec := job.Spec
		jobID := strings.TrimSpace(spec.ID)
		if jobID == "" {
			jobID = sanitizeNeedleID(spec.Name)
		}
		if jobID == "" {
			jobID = fmt.Sprintf("needle-%04d", idx+1)
		}
		spec.ID = jobID
		if strings.TrimSpace(spec.Name) == "" {
			spec.Name = jobID
		}
		if strings.TrimSpace(spec.Metrics.TeacherModel) == "" && teacherModel != "" {
			spec.Metrics.TeacherModel = teacherModel
		}

		datasetPath := resolveBlueprintRelativePath(blueprintDir, job.DatasetPath)
		if datasetPath == "" {
			promptsPath := resolveBlueprintRelativePath(blueprintDir, job.PromptsPath)
			if promptsPath == "" || strings.TrimSpace(cfg.TeacherEndpoint) == "" {
				failed++
				if firstJobErr == nil {
					firstJobErr = fmt.Errorf("job %q requires dataset_path or (prompts_path + TeacherEndpoint)", jobID)
				}
				reports = append(reports, TrainNeedleReport{Status: "failed", NeedleID: jobID})
				continue
			}
			datasetPath = filepath.Join(datasetsDir, jobID+".jsonl")
			fmt.Fprintf(os.Stderr, "[foundry-mint] [%d/%d] distilling %s via %s...\n", idx+1, len(bp.Jobs), jobID, teacherModel)
			if _, err := CollectTeacherDistillation(ctx, DistillCollectConfig{
				PromptsPath: promptsPath,
				OutputPath:  datasetPath,
				Endpoint:    cfg.TeacherEndpoint,
				APIKey:      cfg.TeacherAPIKey,
				Model:       teacherModel,
				Workers:     cfg.Workers,
				Temperature: 0.2,
				MaxTokens:   256,
				VerifyAST:   true,
				Resume:      true,
			}); err != nil {
				failed++
				if firstJobErr == nil {
					firstJobErr = fmt.Errorf("job %q distill: %w", jobID, err)
				}
				reports = append(reports, TrainNeedleReport{Status: "failed", NeedleID: jobID})
				continue
			}
		}

		samples, err := LoadCorpusSamples([]string{datasetPath})
		if err != nil {
			failed++
			if firstJobErr == nil {
				firstJobErr = fmt.Errorf("job %q load corpus: %w", jobID, err)
			}
			reports = append(reports, TrainNeedleReport{Status: "failed", NeedleID: jobID})
			continue
		}

		jobRank := defaultRank
		if spec.Rank > 0 {
			jobRank = spec.Rank
		}
		jobAlpha := defaultAlpha
		if spec.Alpha > 0 {
			jobAlpha = spec.Alpha
		} else if spec.Rank > 0 {
			jobAlpha = float32(jobRank) * 2
		}
		jobTargets := defaultTargets
		if len(spec.Targets) > 0 {
			jobTargets = strings.Join(spec.Targets, ",")
		}
		jobSteps := job.Steps
		if jobSteps <= 0 {
			jobSteps = defaultSteps
		}

		hp, err := resolveNeedleHyperParams(TrainNeedleConfig{
			Spec:         spec,
			WeightFormat: weightFmt,
			GroupSize:    groupSize,
			PEFTDType:    peftDType,
			Steps:        jobSteps,
			BatchSize:    defaultBatch,
			SeqLen:       defaultSeqLen,
			LearningRate: defaultLR,
			Rank:         jobRank,
			Alpha:        jobAlpha,
			Targets:      jobTargets,
			Seed:         int64(42 + idx),
		})
		if err != nil {
			failed++
			if firstJobErr == nil {
				firstJobErr = fmt.Errorf("job %q hyperparams: %w", jobID, err)
			}
			reports = append(reports, TrainNeedleReport{Status: "failed", NeedleID: jobID})
			continue
		}

		defaultLang := ""
		if len(spec.Languages) > 0 {
			defaultLang = spec.Languages[0]
		}
		samples = formatNeedleCorpusSamples(samples, base.tok, defaultLang)

		packedIn, packedTgt, numSeqs, err := packTLMSequences(samples, base.tok, hp.seqLen, true)
		if err != nil {
			failed++
			if firstJobErr == nil {
				firstJobErr = fmt.Errorf("job %q pack sequences: %w", jobID, err)
			}
			reports = append(reports, TrainNeedleReport{Status: "failed", NeedleID: jobID})
			continue
		}

		eng := sharedEngine
		var customEng backend.FastTransformerEngine
		if hp.rank != defaultRank || hp.alpha != defaultAlpha || normalizeTargetSpecKey(hp.targets) != sharedTargetKey {
			customCfg := buildFastEngineConfigForNeedle(
				base.decCfg, hp.seqLen, hp.batchSize,
				hp.lr, 0, hp.maxGradNorm,
				hp.rank, hp.alpha, hp.targets,
				cfg.UseBF16, false, false,
			)
			customEng, err = backend.NewFastTransformerEngine(customCfg)
			if err != nil {
				failed++
				if firstJobErr == nil {
					firstJobErr = fmt.Errorf("job %q init custom engine: %w", jobID, err)
				}
				reports = append(reports, TrainNeedleReport{Status: "failed", NeedleID: jobID})
				continue
			}
			if err := customEng.LoadWeightsF32(base.weights); err != nil {
				customEng.Close()
				failed++
				if firstJobErr == nil {
					firstJobErr = fmt.Errorf("job %q LoadWeightsF32: %w", jobID, err)
				}
				reports = append(reports, TrainNeedleReport{Status: "failed", NeedleID: jobID})
				continue
			}
			eng = customEng
		}

		if err := eng.ResetLoRA(hp.seed); err != nil {
			if customEng != nil {
				customEng.Close()
			}
			failed++
			if firstJobErr == nil {
				firstJobErr = fmt.Errorf("job %q ResetLoRA: %w", jobID, err)
			}
			reports = append(reports, TrainNeedleReport{Status: "failed", NeedleID: jobID})
			continue
		}

		initLoss, finalLoss, tokensProcessed, trainErr := runLoRATrainingLoop(eng, packedIn, packedTgt, numSeqs, hp, false)
		var loraWeights map[string][]float32
		if trainErr == nil {
			loraWeights, trainErr = eng.ExportLoRAF32()
		}
		loraParams := eng.LoRAParams()
		if customEng != nil {
			customEng.Close()
		}
		if trainErr != nil {
			failed++
			if firstJobErr == nil {
				firstJobErr = fmt.Errorf("job %q train: %w", jobID, trainErr)
			}
			reports = append(reports, TrainNeedleReport{Status: "failed", NeedleID: jobID})
			continue
		}

		needlePath := filepath.Join(needlesDir, jobID+".needle")
		peftDir := filepath.Join(peftRoot, jobID)
		rep, err := finalizeAndSaveNeedle(
			spec, base.modelName, base.decCfg, hp, loraParams, loraWeights,
			initLoss, finalLoss, tokensProcessed, needlePath, peftDir, jobStarted,
		)
		if err != nil {
			failed++
			if firstJobErr == nil {
				firstJobErr = fmt.Errorf("job %q save: %w", jobID, err)
			}
			reports = append(reports, TrainNeedleReport{Status: "failed", NeedleID: jobID})
			continue
		}
		reports = append(reports, rep)
		minted++
		fmt.Fprintf(os.Stderr, "[foundry-mint] [%d/%d] %s loss=%.4f->%.4f (%s)\n",
			idx+1, len(bp.Jobs), jobID, initLoss, finalLoss, time.Since(jobStarted).Round(time.Millisecond))
	}

	if minted == 0 {
		return FoundryMintReport{
			Status:         "failed",
			OutDir:         cfg.OutDir,
			TotalJobs:      len(bp.Jobs),
			Minted:         0,
			Failed:         failed,
			Reports:        reports,
			ElapsedSeconds: time.Since(started).Seconds(),
		}, fmt.Errorf("foundry mint failed for all %d jobs: %w", len(bp.Jobs), firstJobErr)
	}

	var emb Embedder
	if strings.TrimSpace(cfg.EmbedderPath) != "" {
		emb, err = OpenEmbedder(ctx, cfg.EmbedderPath)
		if err != nil {
			return FoundryMintReport{}, fmt.Errorf("open embedder %q: %w", cfg.EmbedderPath, err)
		}
		defer emb.Close()
	}

	effectiveEmbedFmt := embedFmt
	if emb == nil {
		effectiveEmbedFmt = NeedleEmbedFormatF32
	} else if effectiveEmbedFmt == NeedleEmbedFormatTQMRL {
		if _, mrlErr := defaultMRLSpecForDim(emb.Dim()); mrlErr != nil {
			effectiveEmbedFmt = NeedleEmbedFormatTQ4
		}
	}

	needleIdx, err := BuildNeedleIndexWithFormat(ctx, []string{needlesDir}, emb, effectiveEmbedFmt)
	if err != nil {
		return FoundryMintReport{}, fmt.Errorf("BuildNeedleIndexWithFormat: %w", err)
	}
	indexPath := filepath.Join(cfg.OutDir, "needle.idx")
	if err := SaveNeedleIndexWithFormat(indexPath, needleIdx, effectiveEmbedFmt); err != nil {
		return FoundryMintReport{}, fmt.Errorf("SaveNeedleIndexWithFormat: %w", err)
	}

	readmePath := filepath.Join(cfg.OutDir, "README.md")
	readme := buildFoundryMintReadme(bp.Name, base.modelName, indexPath, weightFmt, effectiveEmbedFmt, len(bp.Jobs), minted, failed, reports)
	if err := os.WriteFile(readmePath, []byte(readme), 0o644); err != nil {
		return FoundryMintReport{}, fmt.Errorf("write foundry README.md: %w", err)
	}

	status := "ok"
	if failed > 0 {
		status = "partial"
	}
	return FoundryMintReport{
		Status:         status,
		OutDir:         cfg.OutDir,
		IndexPath:      indexPath,
		ReadmePath:     readmePath,
		WeightFormat:   weightFmt,
		EmbedFormat:    effectiveEmbedFmt,
		TotalJobs:      len(bp.Jobs),
		Minted:         minted,
		Failed:         failed,
		Reports:        reports,
		ElapsedSeconds: time.Since(started).Seconds(),
	}, nil
}

func buildFoundryMintReadme(
	blueprintName, baseModel, indexPath string,
	weightFmt WeightQuantFormat,
	embedFmt NeedleEmbedFormat,
	totalJobs, minted, failed int,
	reports []TrainNeedleReport,
) string {
	var b strings.Builder
	title := strings.TrimSpace(blueprintName)
	if title == "" {
		title = "Eos Needle Foundry Catalog"
	}
	fmt.Fprintf(&b, "# %s\n\n", title)
	fmt.Fprintf(&b, "- **Base Model**: `%s`\n", baseModel)
	fmt.Fprintf(&b, "- **Needle Quant**: `%s`\n", weightFmt)
	fmt.Fprintf(&b, "- **Index**: `%s` (`%s`)\n", filepath.Base(indexPath), embedFmt)
	fmt.Fprintf(&b, "- **Minted**: `%d / %d` (`failed=%d`)\n\n", minted, totalJobs, failed)
	b.WriteString("| Needle ID | Status | Rank | Steps | Loss | File |\n")
	b.WriteString("| --- | --- | ---: | ---: | --- | --- |\n")
	for _, r := range reports {
		lossStr := "-"
		if r.Status == "ok" {
			lossStr = fmt.Sprintf("%.4f -> %.4f", r.InitialLoss, r.FinalLoss)
		}
		fileName := "-"
		if r.OutPath != "" {
			fileName = filepath.Base(r.OutPath)
		}
		fmt.Fprintf(&b, "| `%s` | `%s` | %d | %d | %s | `%s` |\n",
			r.NeedleID, r.Status, r.Rank, r.Steps, lossStr, fileName)
	}
	return b.String()
}
