package eosruntime

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	eosartifact "m31labs.dev/eos/artifact/eos"
	mll "m31labs.dev/mll"
)

const (
	defaultHFBaseURL = "https://huggingface.co"

	// ModelKindPretrainedLM identifies a sealed causal LM package (.mll with XPLM section).
	ModelKindPretrainedLM = "pretrained_lm_mll"
)

// CatalogEntry describes a curated embedder alias that `eos pull` can download
// from Hugging Face and seal directly into a verified local .mll package.
type CatalogEntry struct {
	Alias       string `json:"alias"`
	RepoID      string `json:"repo_id"`
	Kind        string `json:"kind"` // "static", "bert", or "decoder"
	MLLFile     string `json:"mll_file,omitempty"`
	WeightDType string `json:"weight_dtype"`
	OutputDim   int    `json:"output_dim,omitempty"`
	Dim         int    `json:"dim"`
	ApproxMB    int    `json:"approx_mb"`
	License     string `json:"license"`
	Description string `json:"description"`
}

var curatedEmbedderCatalog = []CatalogEntry{
	{
		Alias:       "eos-embed-omni-v2-large-24l-q8",
		RepoID:      "M31-Labs/eos-embed-omni",
		Kind:        "bert",
		MLLFile:     "eos-embed-omni-v2-large-24l-q8.mll",
		WeightDType: "q8",
		Dim:         1024,
		ApproxMB:    340,
		License:     "Apache-2.0",
		Description: "24L/1024d Eos Omni v2 Large BERT embedder (DFlash2 bidirectional conv + multi-layer tap fusion [7,15,23] + Matryoshka [128,256,512,1024] + Block-FWHT TQ4 QAT), quantized q8",
	},
	{
		Alias:       "eos-embed-omni-v2-large-24l-q4",
		RepoID:      "M31-Labs/eos-embed-omni",
		Kind:        "bert",
		MLLFile:     "eos-embed-omni-v2-large-24l-q4.mll",
		WeightDType: "q4",
		Dim:         1024,
		ApproxMB:    180,
		License:     "Apache-2.0",
		Description: "24L/1024d Eos Omni v2 Large BERT embedder (DFlash2 bidirectional conv + multi-layer tap fusion [7,15,23] + Matryoshka [128,256,512,1024] + Block-FWHT TQ4 QAT), quantized q4",
	},
	{
		Alias:       "eos-embed-omni-v2-pro-12l-q8",
		RepoID:      "M31-Labs/eos-embed-omni",
		Kind:        "bert",
		MLLFile:     "eos-embed-omni-v2-pro-12l-q8.mll",
		WeightDType: "q8",
		Dim:         768,
		ApproxMB:    116,
		License:     "Apache-2.0",
		Description: "12L/768d Eos Omni v2 Pro BERT embedder (DFlash2 bidirectional conv + multi-layer tap fusion [3,7,11] + Matryoshka [128,256,512,768] + Block-FWHT TQ4 QAT), quantized q8",
	},
	{
		Alias:       "eos-embed-omni-v2-pro-12l-q4",
		RepoID:      "M31-Labs/eos-embed-omni",
		Kind:        "bert",
		MLLFile:     "eos-embed-omni-v2-pro-12l-q4.mll",
		WeightDType: "q4",
		Dim:         768,
		ApproxMB:    62,
		License:     "Apache-2.0",
		Description: "12L/768d Eos Omni v2 Pro BERT embedder (DFlash2 bidirectional conv + multi-layer tap fusion [3,7,11] + Matryoshka [128,256,512,768] + Block-FWHT TQ4 QAT), quantized q4",
	},
	{
		Alias:       "eos-embed-omni-v2-base-6l-q8",
		RepoID:      "M31-Labs/eos-embed-omni",
		Kind:        "bert",
		MLLFile:     "eos-embed-omni-v2-base-6l-q8.mll",
		WeightDType: "q8",
		Dim:         384,
		ApproxMB:    26,
		License:     "Apache-2.0",
		Description: "6L/384d Eos Omni v2 Base BERT embedder (512 ctx, DFlash2 bidirectional conv + tap fusion [2,5] + Matryoshka [64,128,256,384] + Block-FWHT TQ4 QAT), quantized q8",
	},
	{
		Alias:       "eos-embed-omni-v2-mini-3l-q8",
		RepoID:      "M31-Labs/eos-embed-omni",
		Kind:        "bert",
		MLLFile:     "eos-embed-omni-v2-mini-3l-q8.mll",
		WeightDType: "q8",
		Dim:         384,
		ApproxMB:    15,
		License:     "Apache-2.0",
		Description: "3L/384d Eos Omni v2 Mini tiny-grade BERT embedder (512 ctx, DFlash2 bidirectional conv K=3 G=32 + tap fusion [0,2] + Matryoshka [64,128,256,384] + Block-FWHT TQ4 QAT), quantized q8",
	},
	{
		Alias:       "eos-embed-omni-v2-micro-2l-q8",
		RepoID:      "M31-Labs/eos-embed-omni",
		Kind:        "bert",
		MLLFile:     "eos-embed-omni-v2-micro-2l-q8.mll",
		WeightDType: "q8",
		Dim:         384,
		ApproxMB:    12,
		License:     "Apache-2.0",
		Description: "2L/384d Eos Omni v2 Micro edge/decision-backbone BERT embedder (512 ctx, DFlash2 bidirectional conv K=3 G=32 + tap fusion [0,1] + Matryoshka [64,128,256,384] + Block-FWHT TQ4 QAT), quantized q8",
	},
	{
		Alias:       "eos-embed-omni-large-24l-q8",
		RepoID:      "M31-Labs/eos-embed-omni",
		Kind:        "bert",
		MLLFile:     "eos-embed-omni-large-24l-q8.mll",
		WeightDType: "q8",
		Dim:         1024,
		ApproxMB:    325,
		License:     "Apache-2.0",
		Description: "24L/1024d Eos Omni Large BERT embedder (LoRA + Matryoshka [128,256,512,1024] + Block-FWHT TQ4 QAT), quantized q8",
	},
	{
		Alias:       "eos-embed-omni-large-24l-q4",
		RepoID:      "M31-Labs/eos-embed-omni",
		Kind:        "bert",
		MLLFile:     "eos-embed-omni-large-24l-q4.mll",
		WeightDType: "q4",
		Dim:         1024,
		ApproxMB:    165,
		License:     "Apache-2.0",
		Description: "24L/1024d Eos Omni Large BERT embedder (LoRA + Matryoshka [128,256,512,1024] + Block-FWHT TQ4 QAT), quantized q4",
	},
	{
		Alias:       "eos-embed-omni-pro-12l-q8",
		RepoID:      "M31-Labs/eos-embed-omni",
		Kind:        "bert",
		MLLFile:     "eos-embed-omni-pro-12l-q8.mll",
		WeightDType: "q8",
		Dim:         768,
		ApproxMB:    108,
		License:     "Apache-2.0",
		Description: "12L/768d Eos Omni Pro BERT embedder (LoRA + Matryoshka [128,256,512,768] + Block-FWHT TQ4 QAT), quantized q8",
	},
	{
		Alias:       "eos-embed-omni-pro-12l-q4",
		RepoID:      "M31-Labs/eos-embed-omni",
		Kind:        "bert",
		MLLFile:     "eos-embed-omni-pro-12l-q4.mll",
		WeightDType: "q4",
		Dim:         768,
		ApproxMB:    55,
		License:     "Apache-2.0",
		Description: "12L/768d Eos Omni Pro BERT embedder (LoRA + Matryoshka [128,256,512,768] + Block-FWHT TQ4 QAT), quantized q4",
	},
	{
		Alias:       "eos-embed-omni-base-6l-q8",
		RepoID:      "M31-Labs/eos-embed-omni",
		Kind:        "bert",
		MLLFile:     "eos-embed-omni-base-6l-q8.mll",
		WeightDType: "q8",
		Dim:         384,
		ApproxMB:    24,
		License:     "Apache-2.0",
		Description: "6L/384d Eos Omni BERT general+code embedder (512 ctx, Matryoshka [64,128,256,384] + Block-FWHT TQ4 QAT), quantized q8",
	},
	{
		Alias:       "eos-embed-omni-mini-3l-q8",
		RepoID:      "M31-Labs/eos-embed-omni",
		Kind:        "bert",
		MLLFile:     "eos-embed-omni-mini-3l-q8.mll",
		WeightDType: "q8",
		Dim:         384,
		ApproxMB:    19,
		License:     "Apache-2.0",
		Description: "3L/384d Eos Omni Mini BERT general+code embedder (384 ctx, Matryoshka [64,128,256,384] + Block-FWHT TQ4 QAT), quantized q8",
	},
	{
		Alias:       "eos-embed-omni-static-256-q8",
		RepoID:      "M31-Labs/eos-embed-omni",
		Kind:        "static",
		MLLFile:     "eos-embed-omni-static-256-q8.mll",
		WeightDType: "q8",
		Dim:         256,
		ApproxMB:    8,
		License:     "Apache-2.0",
		Description: "Ultra-fast 256d Eos Omni WordPiece static general+code embedder (Model2Vec SVD + SIF + Matryoshka [64,128,256] + TQ4 QAT), quantized q8",
	},
	{
		Alias:       "eos-embed-mini-3l-q8",
		RepoID:      "M31-Labs/eos-embed-suite",
		Kind:        "bert",
		MLLFile:     "eos-embed-mini-3l-q8.mll",
		WeightDType: "q8",
		Dim:         384,
		ApproxMB:    19,
		License:     "Apache-2.0",
		Description: "3L/384d Eos Mini BERT code embedder distilled with Matryoshka [64,128,256,384] + TurboQuant Q4 QAT, quantized q8",
	},
	{
		Alias:       "eos-embed-static-256-q8",
		RepoID:      "M31-Labs/eos-embed-suite",
		Kind:        "static",
		MLLFile:     "eos-embed-static-256-q8.mll",
		WeightDType: "q8",
		Dim:         256,
		ApproxMB:    41,
		License:     "Apache-2.0",
		Description: "Ultra-fast 256d Eos ByteLevel BPE static code embedder with SIF + Matryoshka [64,128,256] distillation, quantized q8",
	},
	{
		Alias:       "potion-8m-q8",
		RepoID:      "minishlab/potion-base-8M",
		Kind:        "static",
		WeightDType: "q8",
		Dim:         256,
		ApproxMB:    8,
		License:     "MIT",
		Description: "Pure-Go CPU ultra-fast Model2Vec static embedder (sub-0.1ms query, 1k-2k docs/s CPU)",
	},
	{
		Alias:       "bge-micro-q4",
		RepoID:      "TaylorAI/bge-micro-v2",
		Kind:        "bert",
		WeightDType: "q4",
		Dim:         384,
		ApproxMB:    10,
		License:     "MIT",
		Description: "3L/384d compact BERT embedder quantized q4",
	},
	{
		Alias:       "bge-micro-q8",
		RepoID:      "TaylorAI/bge-micro-v2",
		Kind:        "bert",
		WeightDType: "q8",
		Dim:         384,
		ApproxMB:    18,
		License:     "MIT",
		Description: "3L/384d compact BERT embedder quantized q8",
	},
	{
		Alias:       "arctic-xs-q4",
		RepoID:      "Snowflake/snowflake-arctic-embed-xs",
		Kind:        "bert",
		WeightDType: "q4",
		Dim:         384,
		ApproxMB:    13,
		License:     "Apache-2.0",
		Description: "6L/384d BERT embedder quantized q4",
	},
	{
		Alias:       "arctic-xs-q8",
		RepoID:      "Snowflake/snowflake-arctic-embed-xs",
		Kind:        "bert",
		WeightDType: "q8",
		Dim:         384,
		ApproxMB:    24,
		License:     "Apache-2.0",
		Description: "6L/384d BERT embedder quantized q8 (strong quality/size sweet spot)",
	},
	{
		Alias:       "bge-small-q8",
		RepoID:      "BAAI/bge-small-en-v1.5",
		Kind:        "bert",
		WeightDType: "q8",
		Dim:         384,
		ApproxMB:    34,
		License:     "MIT",
		Description: "12L/384d BGE Small BERT embedder quantized q8",
	},
	{
		Alias:       "arctic-s-q8",
		RepoID:      "Snowflake/snowflake-arctic-embed-s",
		Kind:        "bert",
		WeightDType: "q8",
		Dim:         384,
		ApproxMB:    34,
		License:     "Apache-2.0",
		Description: "12L/384d Arctic Small BERT embedder quantized q8",
	},
	{
		Alias:       "arctic-m-q4",
		RepoID:      "Snowflake/snowflake-arctic-embed-m-v1.5",
		Kind:        "bert",
		WeightDType: "q4",
		Dim:         768,
		ApproxMB:    55,
		License:     "Apache-2.0",
		Description: "12L/768d Arctic Medium v1.5 Matryoshka BERT quantized q4 (supports 256d/768d)",
	},
	{
		Alias:       "arctic-m-q8",
		RepoID:      "Snowflake/snowflake-arctic-embed-m-v1.5",
		Kind:        "bert",
		WeightDType: "q8",
		Dim:         768,
		ApproxMB:    106,
		License:     "Apache-2.0",
		Description: "12L/768d Arctic Medium v1.5 Matryoshka BERT quantized q8 (supports 256d/768d)",
	},
	{
		Alias:       "bge-base-q8",
		RepoID:      "BAAI/bge-base-en-v1.5",
		Kind:        "bert",
		WeightDType: "q8",
		Dim:         768,
		ApproxMB:    106,
		License:     "MIT",
		Description: "12L/768d BGE Base BERT embedder quantized q8",
	},
	{
		Alias:       "bge-large-q4",
		RepoID:      "BAAI/bge-large-en-v1.5",
		Kind:        "bert",
		WeightDType: "q4",
		Dim:         1024,
		ApproxMB:    175,
		License:     "MIT",
		Description: "24L/1024d BGE Large BERT embedder quantized q4",
	},
	{
		Alias:       "bge-large-q8",
		RepoID:      "BAAI/bge-large-en-v1.5",
		Kind:        "bert",
		WeightDType: "q8",
		Dim:         1024,
		ApproxMB:    335,
		License:     "MIT",
		Description: "24L/1024d BGE Large BERT embedder quantized q8",
	},
	{
		Alias:       "mxbai-large-q4",
		RepoID:      "mixedbread-ai/mxbai-embed-large-v1",
		Kind:        "bert",
		WeightDType: "q4",
		Dim:         1024,
		ApproxMB:    175,
		License:     "Apache-2.0",
		Description: "24L/1024d Mixedbread Large BERT embedder quantized q4",
	},
	{
		Alias:       "mxbai-large-q8",
		RepoID:      "mixedbread-ai/mxbai-embed-large-v1",
		Kind:        "bert",
		WeightDType: "q8",
		Dim:         1024,
		ApproxMB:    335,
		License:     "Apache-2.0",
		Description: "24L/1024d Mixedbread Large BERT embedder quantized q8",
	},
	{
		Alias:       "qwen3-embed-8b-q4",
		RepoID:      "Qwen/Qwen3-Embedding-8B",
		Kind:        "decoder",
		WeightDType: "q4",
		Dim:         4096,
		ApproxMB:    4400,
		License:     "Apache-2.0",
		Description: "36L/4096d Qwen3-Embedding-8B flagship causal decoder embedder (40k ctx, Matryoshka [32..4096], CUDA-capable), quantized q4",
	},
	{
		Alias:       "qwen3-embed-8b-q8",
		RepoID:      "Qwen/Qwen3-Embedding-8B",
		Kind:        "decoder",
		WeightDType: "q8",
		Dim:         4096,
		ApproxMB:    8200,
		License:     "Apache-2.0",
		Description: "36L/4096d Qwen3-Embedding-8B flagship causal decoder embedder (40k ctx, Matryoshka [32..4096]), quantized q8",
	},
	{
		Alias:       "qwen3-embed-4b-q4",
		RepoID:      "Qwen/Qwen3-Embedding-4B",
		Kind:        "decoder",
		WeightDType: "q4",
		Dim:         2560,
		ApproxMB:    2500,
		License:     "Apache-2.0",
		Description: "36L/2560d Qwen3-Embedding-4B causal decoder embedder (40k ctx, Matryoshka [32..2560]), quantized q4",
	},
	{
		Alias:       "qwen3-embed-4b-q8",
		RepoID:      "Qwen/Qwen3-Embedding-4B",
		Kind:        "decoder",
		WeightDType: "q8",
		Dim:         2560,
		ApproxMB:    4500,
		License:     "Apache-2.0",
		Description: "36L/2560d Qwen3-Embedding-4B causal decoder embedder (40k ctx, Matryoshka [32..2560]), quantized q8",
	},
	{
		Alias:       "qwen3-embed-0.6b-q8",
		RepoID:      "Qwen/Qwen3-Embedding-0.6B",
		Kind:        "decoder",
		WeightDType: "q8",
		Dim:         1024,
		ApproxMB:    640,
		License:     "Apache-2.0",
		Description: "28L/1024d Qwen3-Embedding-0.6B causal decoder embedder (32k ctx, Matryoshka [32..1024]), quantized q8",
	},
}

// EmbedderCatalog returns a copy of the curated Hugging Face embedder catalog.
func EmbedderCatalog() []CatalogEntry {
	out := make([]CatalogEntry, len(curatedEmbedderCatalog))
	copy(out, curatedEmbedderCatalog)
	return out
}

// LookupCatalogEntry looks up a curated catalog alias (case-insensitive).
func LookupCatalogEntry(alias string) (CatalogEntry, bool) {
	norm := strings.ToLower(strings.TrimSpace(alias))
	for _, entry := range curatedEmbedderCatalog {
		if entry.Alias == norm {
			return entry, true
		}
	}
	return CatalogEntry{}, false
}

// DefaultModelsDir returns $EOS_MODELS_DIR when set, or ~/.eos/models.
func DefaultModelsDir() string {
	if env := strings.TrimSpace(os.Getenv("EOS_MODELS_DIR")); env != "" {
		return env
	}
	home, err := os.UserHomeDir()
	if err == nil && home != "" {
		return filepath.Join(home, ".eos", "models")
	}
	return filepath.Join(".", ".eos", "models")
}

// ResolveModelPath resolves either an explicit file path or an installed model
// alias under modelsDir (or DefaultModelsDir() when modelsDir is empty).
func ResolveModelPath(nameOrPath, modelsDir string) (string, error) {
	trimmed := strings.TrimSpace(nameOrPath)
	if trimmed == "" {
		return "", fmt.Errorf("model path or alias is required")
	}
	if info, err := os.Stat(trimmed); err == nil && !info.IsDir() {
		return trimmed, nil
	}
	if modelsDir == "" {
		modelsDir = DefaultModelsDir()
	}
	candidates := []string{
		filepath.Join(modelsDir, trimmed),
		filepath.Join(modelsDir, trimmed+".mll"),
	}
	for _, c := range candidates {
		if info, err := os.Stat(c); err == nil && !info.IsDir() {
			return c, nil
		}
	}
	if entries, err := os.ReadDir(modelsDir); err == nil {
		for _, entry := range entries {
			if entry.IsDir() || !strings.HasSuffix(strings.ToLower(entry.Name()), ".mll") {
				continue
			}
			c := filepath.Join(modelsDir, entry.Name())
			if lmInfo, isLM, lmErr := inspectInstalledPretrainedLM(c); isLM && lmErr == nil {
				if lmInfo.ModelName != "" && strings.EqualFold(lmInfo.ModelName, trimmed) {
					return c, nil
				}
			}
		}
	}
	if _, known := LookupCatalogEntry(trimmed); known {
		return "", fmt.Errorf("model %q is not installed in %s (run `eos pull %s` first)", trimmed, modelsDir, trimmed)
	}
	return "", fmt.Errorf("model %q not found as file or in %s", nameOrPath, modelsDir)
}

// InstalledModelInfo summarizes one .mll embedder or causal LM package installed in modelsDir.
type InstalledModelInfo struct {
	Alias            string `json:"alias"`
	Path             string `json:"path"`
	Bytes            int64  `json:"bytes"`
	Kind             string `json:"kind"`
	ModelName        string `json:"model_name,omitempty"`
	Architecture     string `json:"architecture,omitempty"`
	Dim              int    `json:"dim"`
	EmbeddingSpaceID string `json:"embedding_space_id"`
	PackageSHA256    string `json:"package_sha256"`
	CatalogRepoID    string `json:"catalog_repo_id,omitempty"`
	License          string `json:"license,omitempty"`
}

func inspectInstalledPretrainedLM(path string) (InstalledModelInfo, bool, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return InstalledModelInfo{}, false, err
	}
	if !eosartifact.IsMLLBytes(data) {
		return InstalledModelInfo{}, false, nil
	}
	reader, err := mll.ReadBytes(data, mll.WithDigestVerification())
	if err != nil {
		return InstalledModelInfo{}, false, err
	}
	body, hasXPLM := reader.Section(tagXPLM)
	if !hasXPLM {
		return InstalledModelInfo{}, false, nil
	}
	manifest, payload, err := decodeXPLMSection(body)
	if err != nil {
		return InstalledModelInfo{}, true, err
	}
	if manifest.Version != PretrainedLMPackageVersion {
		return InstalledModelInfo{}, true, fmt.Errorf("unsupported XPLM package version %q", manifest.Version)
	}
	if sha256BytesHex(payload) != manifest.WeightsSHA256 {
		return InstalledModelInfo{}, true, fmt.Errorf("pretrained LM weights sha256 mismatch")
	}
	if computePretrainedLMIdentityHash(manifest) != manifest.IdentitySHA256 {
		return InstalledModelInfo{}, true, fmt.Errorf("pretrained LM identity sha256 mismatch")
	}

	pkgSHA := sha256BytesHex(data)
	idHash := manifest.IdentitySHA256
	if idHash == "" {
		idHash = pkgSHA
	}
	modelName := manifest.ModelName
	if modelName == "" {
		modelName = manifest.Architecture
	}
	return InstalledModelInfo{
		Path:             path,
		Kind:             ModelKindPretrainedLM,
		ModelName:        modelName,
		Architecture:     manifest.Architecture,
		Dim:              manifest.Config.HiddenSize,
		EmbeddingSpaceID: idHash,
		PackageSHA256:    pkgSHA,
	}, true, nil
}

// ListInstalledModels inspects all .mll embedder and causal LM packages present in modelsDir.
func ListInstalledModels(ctx context.Context, modelsDir string) ([]InstalledModelInfo, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if modelsDir == "" {
		modelsDir = DefaultModelsDir()
	}
	entries, err := os.ReadDir(modelsDir)
	if os.IsNotExist(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var out []InstalledModelInfo
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(strings.ToLower(entry.Name()), ".mll") {
			continue
		}
		path := filepath.Join(modelsDir, entry.Name())
		info, err := entry.Info()
		if err != nil {
			continue
		}
		alias := strings.TrimSuffix(entry.Name(), filepath.Ext(entry.Name()))
		if lmItem, isLM, lmErr := inspectInstalledPretrainedLM(path); isLM {
			if lmErr != nil {
				continue
			}
			lmItem.Alias = alias
			lmItem.Bytes = info.Size()
			out = append(out, lmItem)
			continue
		}
		emb, err := OpenEmbedder(ctx, path, WithHostOnly())
		if err != nil {
			continue
		}
		id := emb.Identity()
		_ = emb.Close()
		item := InstalledModelInfo{
			Alias:            alias,
			Path:             path,
			Bytes:            info.Size(),
			Kind:             id.Kind,
			ModelName:        id.ModelName,
			Dim:              id.Dim,
			EmbeddingSpaceID: id.EmbeddingSpaceID,
			PackageSHA256:    id.PackageSHA256,
		}
		if cat, ok := LookupCatalogEntry(alias); ok {
			item.CatalogRepoID = cat.RepoID
			item.License = cat.License
		}
		out = append(out, item)
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].Alias < out[j].Alias
	})
	return out, nil
}

// PullCatalogOptions configures PullCatalogModel.
type PullCatalogOptions struct {
	ModelsDir  string
	Force      bool
	BaseURL    string
	HTTPClient *http.Client
	HFToken    string
	LogWriter  io.Writer
}

// PullCatalogResult summarizes a completed model pull and seal operation.
type PullCatalogResult struct {
	Alias         string `json:"alias"`
	RepoID        string `json:"repo_id"`
	Kind          string `json:"kind"`
	WeightDType   string `json:"weight_dtype"`
	OutputPath    string `json:"output_path"`
	Bytes         int64  `json:"bytes"`
	PackageSHA256 string `json:"package_sha256"`
	Dim           int    `json:"dim"`
	AlreadyExists bool   `json:"already_exists,omitempty"`
}

// PullCatalogModel downloads a curated catalog model from Hugging Face (using a
// local snapshot cache under <modelsDir>/.cache/<alias>/) and seals it atomically
// into <modelsDir>/<alias>.mll.
func PullCatalogModel(ctx context.Context, alias string, opts PullCatalogOptions) (PullCatalogResult, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	entry, ok := LookupCatalogEntry(alias)
	if !ok {
		return PullCatalogResult{}, fmt.Errorf("unknown catalog model alias %q (run `eos models --catalog` to see available aliases)", alias)
	}
	modelsDir := opts.ModelsDir
	if modelsDir == "" {
		modelsDir = DefaultModelsDir()
	}
	if err := os.MkdirAll(modelsDir, 0o755); err != nil {
		return PullCatalogResult{}, fmt.Errorf("create models dir %s: %w", modelsDir, err)
	}
	outPath := filepath.Join(modelsDir, entry.Alias+".mll")
	if !opts.Force {
		if info, err := os.Stat(outPath); err == nil && !info.IsDir() {
			emb, openErr := OpenEmbedder(ctx, outPath, WithHostOnly())
			if openErr == nil {
				id := emb.Identity()
				_ = emb.Close()
				return PullCatalogResult{
					Alias:         entry.Alias,
					RepoID:        entry.RepoID,
					Kind:          entry.Kind,
					WeightDType:   entry.WeightDType,
					OutputPath:    outPath,
					Bytes:         info.Size(),
					PackageSHA256: id.PackageSHA256,
					Dim:           id.Dim,
					AlreadyExists: true,
				}, nil
			}
		}
	}

	baseURL := strings.TrimRight(strings.TrimSpace(opts.BaseURL), "/")
	if baseURL == "" {
		if env := strings.TrimRight(strings.TrimSpace(os.Getenv("HF_ENDPOINT")), "/"); env != "" {
			baseURL = env
		} else {
			baseURL = defaultHFBaseURL
		}
	}
	client := opts.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: 10 * time.Minute}
	}
	token := strings.TrimSpace(opts.HFToken)
	if token == "" {
		token = strings.TrimSpace(os.Getenv("HF_TOKEN"))
	}
	if token == "" {
		token = strings.TrimSpace(os.Getenv("HUGGING_FACE_HUB_TOKEN"))
	}

	tmpOut := fmt.Sprintf("%s.tmp.%d", outPath, time.Now().UnixNano())
	defer os.Remove(tmpOut)

	var pkgSHA string
	var dim int
	if strings.TrimSpace(entry.MLLFile) != "" {
		url := fmt.Sprintf("%s/%s/resolve/main/%s", baseURL, entry.RepoID, strings.TrimLeft(filepath.ToSlash(strings.TrimSpace(entry.MLLFile)), "/"))
		if opts.LogWriter != nil {
			fmt.Fprintf(opts.LogWriter, "downloading %s -> %s\n", url, outPath)
		}
		if err := fetchURLToFile(ctx, client, url, token, tmpOut); err != nil {
			return PullCatalogResult{}, fmt.Errorf("fetch %s/%s: %w", entry.RepoID, entry.MLLFile, err)
		}
		emb, openErr := OpenEmbedder(ctx, tmpOut, WithHostOnly())
		if openErr != nil {
			return PullCatalogResult{}, fmt.Errorf("verify downloaded .mll %s: %w", entry.Alias, openErr)
		}
		id := emb.Identity()
		_ = emb.Close()
		pkgSHA = id.PackageSHA256
		dim = id.Dim
	} else {
		cacheDir := filepath.Join(modelsDir, ".cache", strings.ReplaceAll(entry.RepoID, "/", "__"))
		if err := os.MkdirAll(cacheDir, 0o755); err != nil {
			return PullCatalogResult{}, fmt.Errorf("create snapshot cache dir %s: %w", cacheDir, err)
		}

		downloadFile := func(rel string, required bool) error {
			dst := filepath.Join(cacheDir, filepath.FromSlash(rel))
			if !opts.Force {
				if info, err := os.Stat(dst); err == nil && !info.IsDir() && info.Size() > 0 {
					return nil
				}
			}
			if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
				return err
			}
			url := fmt.Sprintf("%s/%s/resolve/main/%s", baseURL, entry.RepoID, rel)
			if opts.LogWriter != nil {
				fmt.Fprintf(opts.LogWriter, "downloading %s -> %s\n", url, dst)
			}
			err := fetchURLToFile(ctx, client, url, token, dst)
			if err != nil {
				var notFound httpStatusError
				if !required && errors.As(err, &notFound) && (notFound.StatusCode == http.StatusNotFound || notFound.StatusCode == http.StatusGone) {
					return nil
				}
				return err
			}
			return nil
		}

		downloadSafetensorsWeights := func() error {
			err := downloadFile("model.safetensors", true)
			if err == nil {
				return nil
			}
			var notFound httpStatusError
			if !errors.As(err, &notFound) || notFound.StatusCode != http.StatusNotFound {
				return fmt.Errorf("fetch %s/model.safetensors: %w", entry.RepoID, err)
			}
			if idxErr := downloadFile("model.safetensors.index.json", true); idxErr != nil {
				return fmt.Errorf("fetch %s weights (model.safetensors and index missing): %w", entry.RepoID, idxErr)
			}
			shards, parseErr := parseSafetensorsIndexShards(filepath.Join(cacheDir, "model.safetensors.index.json"))
			if parseErr != nil {
				return parseErr
			}
			for _, shard := range shards {
				if shardErr := downloadFile(shard, true); shardErr != nil {
					return fmt.Errorf("fetch %s shard %s: %w", entry.RepoID, shard, shardErr)
				}
			}
			return nil
		}

		switch entry.Kind {
		case "static":
			for _, rel := range []string{"config.json", "model.safetensors", "tokenizer.json"} {
				if err := downloadFile(rel, true); err != nil {
					return PullCatalogResult{}, fmt.Errorf("fetch %s/%s: %w", entry.RepoID, rel, err)
				}
			}
			for _, rel := range []string{"tokenizer_config.json", "special_tokens_map.json"} {
				if err := downloadFile(rel, false); err != nil {
					return PullCatalogResult{}, fmt.Errorf("fetch %s/%s: %w", entry.RepoID, rel, err)
				}
			}
		case "bert":
			for _, rel := range []string{"config.json", "vocab.txt"} {
				if err := downloadFile(rel, true); err != nil {
					return PullCatalogResult{}, fmt.Errorf("fetch %s/%s: %w", entry.RepoID, rel, err)
				}
			}
			if err := downloadSafetensorsWeights(); err != nil {
				return PullCatalogResult{}, err
			}
			for _, rel := range []string{
				"tokenizer.json",
				"tokenizer_config.json",
				"special_tokens_map.json",
				"sentence_bert_config.json",
				"1_Pooling/config.json",
				"config_sentence_transformers.json",
			} {
				if err := downloadFile(rel, false); err != nil {
					return PullCatalogResult{}, fmt.Errorf("fetch %s/%s: %w", entry.RepoID, rel, err)
				}
			}
		case "decoder":
			for _, rel := range []string{"config.json", "tokenizer.json"} {
				if err := downloadFile(rel, true); err != nil {
					return PullCatalogResult{}, fmt.Errorf("fetch %s/%s: %w", entry.RepoID, rel, err)
				}
			}
			if err := downloadSafetensorsWeights(); err != nil {
				return PullCatalogResult{}, err
			}
			for _, rel := range []string{"tokenizer_config.json", "1_Pooling/config.json"} {
				if err := downloadFile(rel, false); err != nil {
					return PullCatalogResult{}, fmt.Errorf("fetch %s/%s: %w", entry.RepoID, rel, err)
				}
			}
		default:
			return PullCatalogResult{}, fmt.Errorf("unsupported catalog model kind %q", entry.Kind)
		}

		switch entry.Kind {
		case "static":
			rep, err := ImportStaticEmbedderFromDir(StaticEmbedderImportOptions{
				SourceDir:   cacheDir,
				OutPath:     tmpOut,
				ModelName:   entry.RepoID,
				WeightDType: entry.WeightDType,
				OutputDim:   entry.OutputDim,
			})
			if err != nil {
				return PullCatalogResult{}, fmt.Errorf("seal static embedder %s: %w", entry.Alias, err)
			}
			pkgSHA = rep.PackageSHA256
			dim = rep.OutputDim
		case "bert":
			plan, err := PlanPretrainedBERTImportFromDir(cacheDir, entry.RepoID)
			if err != nil {
				return PullCatalogResult{}, fmt.Errorf("plan BERT import %s: %w", entry.Alias, err)
			}
			if _, err := ExportPretrainedBERTPackageFromDirWithOptions(cacheDir, plan, tmpOut, PretrainedBERTPackageExportOptions{
				WeightDType: entry.WeightDType,
			}); err != nil {
				return PullCatalogResult{}, fmt.Errorf("seal BERT package %s: %w", entry.Alias, err)
			}
			data, err := os.ReadFile(tmpOut)
			if err != nil {
				return PullCatalogResult{}, err
			}
			sum := sha256.Sum256(data)
			pkgSHA = hex.EncodeToString(sum[:])
			dim = plan.Config.HiddenSize
		case "decoder":
			weightFmt, err := ParseWeightQuantFormat(entry.WeightDType)
			if err != nil {
				return PullCatalogResult{}, fmt.Errorf("invalid catalog weight dtype %q for %s: %w", entry.WeightDType, entry.Alias, err)
			}
			if _, err := ImportPretrainedLMFromDir(PretrainedLMImportOptions{
				SourceDir:          cacheDir,
				OutPath:            tmpOut,
				ModelName:          entry.RepoID,
				WeightFormat:       weightFmt,
				GroupSize:          defaultLinearWeightGroupSize,
				AllowMissingLMHead: true,
			}); err != nil {
				return PullCatalogResult{}, fmt.Errorf("seal decoder embedder %s: %w", entry.Alias, err)
			}
			sumHex, err := sha256FileHex(tmpOut)
			if err != nil {
				return PullCatalogResult{}, err
			}
			pkgSHA = sumHex
			dim = entry.Dim
		}
	}

	if err := os.Rename(tmpOut, outPath); err != nil {
		return PullCatalogResult{}, fmt.Errorf("commit model %s: %w", outPath, err)
	}
	info, err := os.Stat(outPath)
	if err != nil {
		return PullCatalogResult{}, err
	}
	return PullCatalogResult{
		Alias:         entry.Alias,
		RepoID:        entry.RepoID,
		Kind:          entry.Kind,
		WeightDType:   entry.WeightDType,
		OutputPath:    outPath,
		Bytes:         info.Size(),
		PackageSHA256: pkgSHA,
		Dim:           dim,
	}, nil
}

type httpStatusError struct {
	URL        string
	StatusCode int
	Status     string
}

func (e httpStatusError) Error() string {
	return fmt.Sprintf("HTTP %d (%s) for %s", e.StatusCode, e.Status, e.URL)
}

func fetchURLToFile(ctx context.Context, client *http.Client, url, token, dst string) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	req.Header.Set("User-Agent", "eos-model-pull/1.0")
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return httpStatusError{URL: url, StatusCode: resp.StatusCode, Status: resp.Status}
	}
	tmp := fmt.Sprintf("%s.part.%d", dst, time.Now().UnixNano())
	f, err := os.OpenFile(tmp, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return err
	}
	_, copyErr := io.Copy(f, resp.Body)
	closeErr := f.Close()
	if copyErr != nil {
		_ = os.Remove(tmp)
		return copyErr
	}
	if closeErr != nil {
		_ = os.Remove(tmp)
		return closeErr
	}
	return os.Rename(tmp, dst)
}

func parseSafetensorsIndexShards(path string) ([]string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var raw struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("parse %s: %w", path, err)
	}
	seen := map[string]struct{}{}
	shards := make([]string, 0)
	for _, shard := range raw.WeightMap {
		clean := filepath.ToSlash(filepath.Clean(shard))
		if strings.HasPrefix(clean, "../") || filepath.IsAbs(shard) {
			return nil, fmt.Errorf("invalid shard path %q in %s", shard, path)
		}
		if _, ok := seen[clean]; !ok {
			seen[clean] = struct{}{}
			shards = append(shards, clean)
		}
	}
	sort.Strings(shards)
	if len(shards) == 0 {
		return nil, fmt.Errorf("no shards found in %s", path)
	}
	return shards, nil
}
