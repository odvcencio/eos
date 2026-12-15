package eosruntime

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"m31labs.dev/eos/runtime/backend"
)

// ReferenceRecurrentMoETextConfig returns reference geometry.
func ReferenceRecurrentMoETextConfig() RecurrentMoETextConfig {
	layerTypes := make([]string, 40)
	for i := range 40 {
		if (i+1)%4 == 0 {
			layerTypes[i] = "full_attention"
		} else {
			layerTypes[i] = "linear_attention"
		}
	}
	return RecurrentMoETextConfig{
		ModelType:         "recurrent_sparse_moe",
		HiddenSize:        2048,
		NumLayers:         40,
		NumExperts:        256,
		ExpertsPerToken:   8,
		ExpertWidth:       512,
		SharedExpertWidth: 512,
		ResidualStreams:   4,
		ResidualRank:      256,
		RMSNormEpsilon:    1e-6,
		LayerTypes:        layerTypes,
		LinearKeyHeads:    16,
		LinearValueHeads:  32,
		LinearKeyWidth:    128,
		LinearValueWidth:  128,
		AttentionHeads:    16,
		KVHeads:           2,
		HeadWidth:         256,
		VocabSize:         248320,
		EndToken:          248044,
		MaxPositions:      32768,
	}
}

// DefaultRecurrentMoE35BTextConfig returns reference geometry.
func DefaultRecurrentMoE35BTextConfig() RecurrentMoETextConfig {
	return ReferenceRecurrentMoETextConfig()
}

func parseRecurrentMoEPEFTTensorKey(name string) (modulePath, side string, ok bool) {
	trimmed := strings.TrimSpace(name)
	trimmed = strings.TrimPrefix(trimmed, "base_model.model.")
	if idx := strings.Index(trimmed, ".lora_A"); idx > 0 {
		return trimmed[:idx], "A", true
	}
	if idx := strings.Index(trimmed, ".lora_B"); idx > 0 {
		return trimmed[:idx], "B", true
	}
	return "", "", false
}

// ImportRecurrentMoENeedleV2FromPEFT converts a Hugging Face PEFT LoRA directory
// (adapter_config.json, optional needle_spec.json, and adapter_model.safetensors)
// targeting RecurrentMoE Path A projections (linear_attn.out_proj, self_attn.o_proj,
// mlp.shared_expert.down_proj) into a strictly validated, SHA-256-checksummed
// `.eosn` v2 RecurrentMoENeedleV2Package.
func ImportRecurrentMoENeedleV2FromPEFT(peftDir string, cfg RecurrentMoETextConfig, override RecurrentMoENeedleV2Spec) (*RecurrentMoENeedleV2Package, error) {
	if strings.TrimSpace(peftDir) == "" {
		return nil, fmt.Errorf("PEFT adapter directory is required")
	}
	cfgBytes, err := os.ReadFile(filepath.Join(peftDir, "adapter_config.json"))
	if err != nil {
		return nil, fmt.Errorf("read adapter_config.json: %w", err)
	}
	var adapterCfg hfPEFTAdapterConfig
	if err := json.Unmarshal(cfgBytes, &adapterCfg); err != nil {
		return nil, fmt.Errorf("parse adapter_config.json: %w", err)
	}
	if adapterCfg.PEFTType != "" && !strings.EqualFold(adapterCfg.PEFTType, "LORA") {
		return nil, fmt.Errorf("unsupported PEFT type %q (want LORA)", adapterCfg.PEFTType)
	}

	var spec RecurrentMoENeedleV2Spec
	if specBytes, err := os.ReadFile(filepath.Join(peftDir, "needle_spec.json")); err == nil {
		if err := json.Unmarshal(specBytes, &spec); err != nil {
			return nil, fmt.Errorf("parse needle_spec.json: %w", err)
		}
	} else if !os.IsNotExist(err) {
		return nil, fmt.Errorf("read needle_spec.json: %w", err)
	}

	// Merge explicit CLI/caller overrides cleanly.
	if strings.TrimSpace(override.ID) != "" {
		spec.ID = strings.TrimSpace(override.ID)
	}
	if strings.TrimSpace(override.Name) != "" {
		spec.Name = strings.TrimSpace(override.Name)
	}
	if strings.TrimSpace(override.Description) != "" {
		spec.Description = strings.TrimSpace(override.Description)
	}
	if strings.TrimSpace(override.Category) != "" {
		spec.Category = strings.TrimSpace(override.Category)
	}
	if len(override.Languages) > 0 {
		spec.Languages = append([]string(nil), override.Languages...)
	}
	if len(override.Tags) > 0 {
		spec.Tags = append([]string(nil), override.Tags...)
	}
	if strings.TrimSpace(override.BaseModel) != "" {
		spec.BaseModel = strings.TrimSpace(override.BaseModel)
	}
	if strings.TrimSpace(override.ActivationPolicy) != "" {
		spec.ActivationPolicy = strings.TrimSpace(override.ActivationPolicy)
	}
	if override.ActivationSuffix != "" {
		spec.ActivationSuffix = override.ActivationSuffix
	}
	if override.Verifier.VerifyAST || strings.TrimSpace(override.Verifier.Command) != "" {
		spec.Verifier = override.Verifier
	}
	if strings.TrimSpace(override.BaseCheckpointSHA256) != "" {
		spec.BaseCheckpointSHA256 = strings.TrimSpace(override.BaseCheckpointSHA256)
	}
	if strings.TrimSpace(override.PackedArtifactSHA256) != "" {
		spec.PackedArtifactSHA256 = strings.TrimSpace(override.PackedArtifactSHA256)
	}
	if strings.TrimSpace(override.TokenizerSHA256) != "" {
		spec.TokenizerSHA256 = strings.TrimSpace(override.TokenizerSHA256)
	}

	if spec.ID == "" {
		spec.ID = filepath.Base(filepath.Clean(peftDir))
	}
	if spec.Name == "" {
		spec.Name = spec.ID
	}
	if spec.BaseModel == "" {
		spec.BaseModel = adapterCfg.BaseModelNameOrPath
	}
	if spec.Rank <= 0 {
		spec.Rank = adapterCfg.R
	}
	if spec.Alpha == 0 {
		spec.Alpha = adapterCfg.LoraAlpha
	}
	if spec.Rank < 1 || spec.Rank > backend.RecurrentMoELoRAMaxRank {
		return nil, fmt.Errorf("RecurrentMoE PEFT adapter rank %d out of supported [1, %d]", spec.Rank, backend.RecurrentMoELoRAMaxRank)
	}
	if spec.Alpha == 0 {
		spec.Alpha = float32(spec.Rank)
	}
	spec.FormatVersion = int(needleV2FileVersion)
	spec.OperatorABI = RecurrentMoELoRAOperatorABI
	spec.GeometryHash = RecurrentMoEGeometryHash(cfg)
	if strings.TrimSpace(spec.ActivationPolicy) == "" {
		spec.ActivationPolicy = "alora"
	}

	collection, err := readLMSafeTensorsCollectionFromDir(peftDir)
	if err != nil {
		return nil, fmt.Errorf("read PEFT safetensors collection: %w", err)
	}
	if len(collection.Tensors) == 0 {
		return nil, fmt.Errorf("no tensors found in PEFT directory %q", peftDir)
	}

	tensorNames := make([]string, 0, len(collection.Tensors))
	for name := range collection.Tensors {
		tensorNames = append(tensorNames, name)
	}
	sort.Strings(tensorNames)

	loaded, err := LoadSafeTensorFloat32Data(collection, filepath.Dir(collection.Path), tensorNames)
	if err != nil {
		return nil, fmt.Errorf("load PEFT safetensors data: %w", err)
	}

	type abPair struct {
		modulePath string
		layer      int
		canon      string
		inDim      int
		outDim     int
		rank       int
		aVals      []float32
		bVals      []float32
	}
	pairs := make(map[string]*abPair)
	for _, peftName := range tensorNames {
		modPath, side, ok := parseRecurrentMoEPEFTTensorKey(peftName)
		if !ok {
			continue
		}
		layer, _, inDim, outDim, canon, err := ResolveRecurrentMoELoRATarget(cfg, modPath)
		if err != nil {
			return nil, fmt.Errorf("PEFT tensor %q: %w", peftName, err)
		}
		td := loaded[peftName]
		if len(td.Shape) != 2 {
			return nil, fmt.Errorf("PEFT tensor %q shape %v must be 2D", peftName, td.Shape)
		}
		key := fmt.Sprintf("%d:%s", layer, canon)
		p := pairs[key]
		if p == nil {
			p = &abPair{
				modulePath: fmt.Sprintf("model.language_model.layers.%d.%s", layer, canon),
				layer:      layer,
				canon:      canon,
				inDim:      inDim,
				outDim:     outDim,
			}
			pairs[key] = p
		}
		switch side {
		case "A":
			rank, cols := int(td.Shape[0]), int(td.Shape[1])
			if cols != inDim {
				return nil, fmt.Errorf("PEFT tensor %q lora_A cols=%d, want inDim=%d", peftName, cols, inDim)
			}
			if rank < 1 || rank > backend.RecurrentMoELoRAMaxRank {
				return nil, fmt.Errorf("PEFT tensor %q rank=%d out of [1, %d]", peftName, rank, backend.RecurrentMoELoRAMaxRank)
			}
			if p.rank != 0 && p.rank != rank {
				return nil, fmt.Errorf("PEFT module %q rank mismatch between A (%d) and B (%d)", p.modulePath, rank, p.rank)
			}
			p.rank = rank
			p.aVals = td.Values
		case "B":
			rows, rank := int(td.Shape[0]), int(td.Shape[1])
			if rows != outDim {
				return nil, fmt.Errorf("PEFT tensor %q lora_B rows=%d, want outDim=%d", peftName, rows, outDim)
			}
			if rank < 1 || rank > backend.RecurrentMoELoRAMaxRank {
				return nil, fmt.Errorf("PEFT tensor %q rank=%d out of [1, %d]", peftName, rank, backend.RecurrentMoELoRAMaxRank)
			}
			if p.rank != 0 && p.rank != rank {
				return nil, fmt.Errorf("PEFT module %q rank mismatch between B (%d) and A (%d)", p.modulePath, rank, p.rank)
			}
			p.rank = rank
			p.bVals = td.Values
		}
	}

	if len(pairs) == 0 {
		return nil, fmt.Errorf("no supported RecurrentMoE Path A LoRA tensors (linear_attn.out_proj, self_attn.o_proj, mlp.shared_expert.down_proj) found in %q", peftDir)
	}

	tensors := make([]RecurrentMoENeedleV2Tensor, 0, len(pairs))
	targetSet := make(map[string]struct{})
	for _, p := range pairs {
		if len(p.aVals) == 0 || len(p.bVals) == 0 {
			return nil, fmt.Errorf("PEFT module %q missing lora_A or lora_B tensor", p.modulePath)
		}
		alpha := spec.Alpha
		scale := alpha / float32(p.rank)
		tensors = append(tensors, RecurrentMoENeedleV2Tensor{
			ModulePath: p.modulePath,
			Layer:      p.layer,
			Target:     p.canon,
			InDim:      p.inDim,
			OutDim:     p.outDim,
			Rank:       p.rank,
			Alpha:      alpha,
			Scale:      scale,
			A:          f32ToBF16Slice(p.aVals),
			B:          f32ToBF16Slice(p.bVals),
		})
		targetSet[p.canon] = struct{}{}
	}
	if len(spec.Targets) == 0 {
		for tgt := range targetSet {
			spec.Targets = append(spec.Targets, tgt)
		}
		sort.Strings(spec.Targets)
	}

	return BuildRecurrentMoENeedleV2FromBF16(spec, tensors)
}
