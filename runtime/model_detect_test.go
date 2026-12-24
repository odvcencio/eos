package eosruntime

import (
	"os"
	"path/filepath"
	"testing"
)

func TestDetectCheckpointEnhancedMetadata(t *testing.T) {
	dir := t.TempDir()

	// NemotronH / Cascade-3 with MLX-4bit quantization & weight sizing
	nhDir := filepath.Join(dir, "cascade3")
	if err := os.MkdirAll(nhDir, 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(filepath.Join(nhDir, "config.json"), []byte(`{
		"model_type": "nemotron_h",
		"architectures": ["NemotronHForCausalLM"],
		"quantization": {"bits": 4, "group_size": 64, "mode": "affine"}
	}`), 0o644)
	_ = os.WriteFile(filepath.Join(nhDir, "model-00001-of-00002.safetensors"), make([]byte, 1024), 0o644)
	_ = os.WriteFile(filepath.Join(nhDir, "model-00002-of-00002.safetensors"), make([]byte, 2048), 0o644)

	nhInfo, err := DetectCheckpoint(nhDir)
	if err != nil {
		t.Fatalf("DetectCheckpoint nemotron_h: %v", err)
	}
	if nhInfo.Kind != CheckpointNemotronH {
		t.Fatalf("want kind=%s got %s", CheckpointNemotronH, nhInfo.Kind)
	}
	if nhInfo.WeightBytes != 3072 {
		t.Fatalf("want WeightBytes=3072 got %d", nhInfo.WeightBytes)
	}
	if nhInfo.QuantBits != 4 || nhInfo.GroupSize != 64 || nhInfo.QuantMode != "affine" {
		t.Fatalf("unexpected quant meta: %+v", nhInfo)
	}

	// Glimmer with stripped-suffix sibling DFlash-2 discovery + hf_quant_config.json
	glDir := filepath.Join(dir, "eos-glimmer-model")
	dfDir := filepath.Join(dir, "eos-glimmer-dflash2")
	_ = os.MkdirAll(glDir, 0o755)
	_ = os.MkdirAll(dfDir, 0o755)
	_ = os.WriteFile(filepath.Join(glDir, "config.json"), []byte(`{"model_type":"muse_glimmer"}`), 0o644)
	_ = os.WriteFile(filepath.Join(glDir, "hf_quant_config.json"), []byte(`{"quantization":{"quant_algo":"NVFP4","group_size":16}}`), 0o644)
	_ = os.WriteFile(filepath.Join(glDir, "model.safetensors"), make([]byte, 512), 0o644)
	_ = os.WriteFile(filepath.Join(dfDir, "config.json"), []byte(`{}`), 0o644)
	_ = os.WriteFile(filepath.Join(dfDir, "model.safetensors"), make([]byte, 64), 0o644)

	glInfo, err := DetectCheckpoint(glDir)
	if err != nil {
		t.Fatalf("DetectCheckpoint glimmer: %v", err)
	}
	if glInfo.Kind != CheckpointMuseGlimmer {
		t.Fatalf("want glimmer got %s", glInfo.Kind)
	}
	if glInfo.CompanionDFlashDir != dfDir {
		t.Fatalf("want CompanionDFlashDir=%q got %q", dfDir, glInfo.CompanionDFlashDir)
	}
	if glInfo.QuantBits != 4 || glInfo.GroupSize != 16 || glInfo.QuantMode != "nvfp4" {
		t.Fatalf("unexpected glimmer quant meta: %+v", glInfo)
	}

	// Native Mistral with params.json only (no config.json)
	msDir := filepath.Join(dir, "mistral-params")
	_ = os.MkdirAll(msDir, 0o755)
	_ = os.WriteFile(filepath.Join(msDir, "params.json"), []byte(`{"dim":4096}`), 0o644)
	msInfo, err := DetectCheckpoint(msDir)
	if err != nil || msInfo.Kind != CheckpointMistral {
		t.Fatalf("mistral params.json detect: %+v err=%v", msInfo, err)
	}
}
