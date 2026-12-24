package eosruntime

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
)

// CheckpointKind identifies the model architecture/package format of a local path.
type CheckpointKind string

const (
	CheckpointUnknown     CheckpointKind = "unknown"
	CheckpointMuseGlimmer CheckpointKind = "muse_glimmer"
	CheckpointNemotronH   CheckpointKind = "nemotron_h"
	CheckpointRecurrentMoE CheckpointKind = "recurrent_moe"
	CheckpointLoopedMoE   CheckpointKind = "looped_moe"
	CheckpointMistral     CheckpointKind = "mistral"
	CheckpointMLL         CheckpointKind = "mll"
	CheckpointGGUF        CheckpointKind = "gguf"
)

// GGUFHeader captures minimal header metadata from a GGUF v2/v3 file.
type GGUFHeader struct {
	Version     uint32 `json:"version"`
	TensorCount uint64 `json:"tensor_count"`
	KVCount     uint64 `json:"kv_count"`
}

// CheckpointInfo summarizes a detected local checkpoint or model file.
type CheckpointInfo struct {
	Path               string         `json:"path"`
	Kind               CheckpointKind `json:"kind"`
	ModelType          string         `json:"model_type,omitempty"`
	Arch               string         `json:"architecture,omitempty"`
	WeightBytes        uint64         `json:"weight_bytes,omitempty"`
	QuantBits          int            `json:"quant_bits,omitempty"`
	QuantMode          string         `json:"quant_mode,omitempty"`
	GroupSize          int            `json:"group_size,omitempty"`
	CompanionDFlashDir string         `json:"companion_dflash_dir,omitempty"`
	GGUF               *GGUFHeader    `json:"gguf,omitempty"`
	IsLM               bool           `json:"is_lm,omitempty"`
}

// DetectCheckpoint inspects a file or directory to determine how `eos serve` should load it.
func DetectCheckpoint(path string) (CheckpointInfo, error) {
	info := CheckpointInfo{Path: path, Kind: CheckpointUnknown}
	fi, err := os.Stat(path)
	if err != nil {
		return info, err
	}
	if !fi.IsDir() {
		info.WeightBytes = uint64(fi.Size())
		lower := strings.ToLower(path)
		if strings.HasSuffix(lower, ".gguf") || hasFileMagic(path, []byte("GGUF")) {
			hdr, herr := readGGUFHeader(path)
			info.Kind = CheckpointGGUF
			if herr == nil {
				info.GGUF = &hdr
			}
			return info, nil
		}
		if strings.HasSuffix(lower, ".mll") || hasFileMagic(path, []byte("MLL\x00")) || hasFileMagic(path, []byte("MLL1")) {
			info.Kind = CheckpointMLL
			info.IsLM = mllLooksLikeLM(path)
			return info, nil
		}
		return info, nil
	}

	info.WeightBytes = sumSafetensorsBytes(path)
	info.CompanionDFlashDir = findCompanionDFlashDir(path)
	parseHFQuantConfig(filepath.Join(path, "hf_quant_config.json"), &info)

	cfgPath := filepath.Join(path, "config.json")
	if raw, err := os.ReadFile(cfgPath); err == nil {
		var cfg struct {
			ModelType          string   `json:"model_type"`
			Architectures      []string `json:"architectures"`
			Quantization       *quantMeta `json:"quantization"`
			QuantizationConfig *quantMeta `json:"quantization_config"`
		}
		if json.Unmarshal(raw, &cfg) == nil {
			info.ModelType = cfg.ModelType
			if len(cfg.Architectures) > 0 {
				info.Arch = cfg.Architectures[0]
			}
			if cfg.Quantization != nil {
				applyQuantMeta(cfg.Quantization, &info)
			}
			if cfg.QuantizationConfig != nil {
				applyQuantMeta(cfg.QuantizationConfig, &info)
			}
			if cfg.ModelType == "muse_glimmer" || containsFold(cfg.Architectures, "MuseGlimmerForConditionalGeneration") {
				info.Kind = CheckpointMuseGlimmer
				return info, nil
			}
			if strings.EqualFold(cfg.ModelType, "nemotron_h") || containsFold(cfg.Architectures, "NemotronHForCausalLM") {
				info.Kind = CheckpointNemotronH
				return info, nil
			}
			if strings.Contains(strings.ToLower(cfg.ModelType), "mistral") || containsSubstrFold(cfg.Architectures, "mistral") {
				info.Kind = CheckpointMistral
				return info, nil
			}
		}
		if class, derr := DetectMoEInferenceClass(raw); derr == nil {
			switch class {
			case InferenceClassRecurrentSparseMoE:
				info.Kind = CheckpointRecurrentMoE
				return info, nil
			case InferenceClassLoopedHybridMoE:
				info.Kind = CheckpointLoopedMoE
				return info, nil
			}
		}
	}

	// Native Mistral checkpoints ship params.json even without config.json.
	if _, err := os.Stat(filepath.Join(path, "params.json")); err == nil {
		info.Kind = CheckpointMistral
		if info.ModelType == "" {
			info.ModelType = "mistral"
		}
		return info, nil
	}
	return info, nil
}

type quantMeta struct {
	Bits        int    `json:"bits"`
	GroupSize   int    `json:"group_size"`
	Mode        string `json:"mode"`
	QuantMethod string `json:"quant_method"`
	QuantAlgo   string `json:"quant_algo"`
}

func applyQuantMeta(q *quantMeta, info *CheckpointInfo) {
	if q == nil {
		return
	}
	if info.QuantBits == 0 && q.Bits > 0 {
		info.QuantBits = q.Bits
	}
	if info.GroupSize == 0 && q.GroupSize > 0 {
		info.GroupSize = q.GroupSize
	}
	if info.QuantMode == "" {
		switch {
		case q.Mode != "":
			info.QuantMode = q.Mode
		case q.QuantAlgo != "":
			info.QuantMode = strings.ToLower(q.QuantAlgo)
		case q.QuantMethod != "":
			info.QuantMode = strings.ToLower(q.QuantMethod)
		}
	}
	if info.QuantBits == 0 && strings.Contains(strings.ToLower(info.QuantMode), "fp4") {
		info.QuantBits = 4
	}
}

func parseHFQuantConfig(path string, info *CheckpointInfo) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return
	}
	var qc struct {
		Quantization struct {
			QuantAlgo string `json:"quant_algo"`
			GroupSize int    `json:"group_size"`
		} `json:"quantization"`
		QuantMethod string `json:"quant_method"`
		QuantAlgo   string `json:"quant_algo"`
		GroupSize   int    `json:"group_size"`
		Bits        int    `json:"bits"`
	}
	if json.Unmarshal(raw, &qc) != nil {
		return
	}
	mode := qc.Quantization.QuantAlgo
	if mode == "" {
		mode = qc.QuantAlgo
	}
	if mode == "" {
		mode = qc.QuantMethod
	}
	gs := qc.Quantization.GroupSize
	if gs == 0 {
		gs = qc.GroupSize
	}
	applyQuantMeta(&quantMeta{Bits: qc.Bits, GroupSize: gs, Mode: strings.ToLower(mode)}, info)
}

func sumSafetensorsBytes(dir string) uint64 {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return 0
	}
	var total uint64
	for _, ent := range entries {
		if ent.IsDir() || !strings.HasSuffix(strings.ToLower(ent.Name()), ".safetensors") {
			continue
		}
		if fi, err := ent.Info(); err == nil && fi.Size() > 0 {
			total += uint64(fi.Size())
		}
	}
	return total
}

func findCompanionDFlashDir(dir string) string {
	cleaned := filepath.Clean(dir)
	parent := filepath.Dir(cleaned)
	base := filepath.Base(cleaned)
	cands := []string{
		cleaned + "-dflash2",
		cleaned + "-assistant",
	}
	for _, suffix := range []string{"-model", "-nvfp4", "-mlx4"} {
		if trimmed, ok := strings.CutSuffix(base, suffix); ok && trimmed != "" {
			cands = append(cands,
				filepath.Join(parent, trimmed+"-dflash2"),
				filepath.Join(parent, trimmed+"-assistant"),
			)
		}
	}
	for _, cand := range cands {
		if cand == cleaned {
			continue
		}
		if _, err := os.Stat(filepath.Join(cand, "config.json")); err != nil {
			continue
		}
		if _, err := os.Stat(filepath.Join(cand, "model.safetensors")); err != nil {
			continue
		}
		return cand
	}
	return ""
}

func hasFileMagic(path string, magic []byte) bool {
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	buf := make([]byte, len(magic))
	n, err := io.ReadFull(f, buf)
	if err != nil || n != len(magic) {
		return false
	}
	return string(buf) == string(magic)
}

func readGGUFHeader(path string) (GGUFHeader, error) {
	f, err := os.Open(path)
	if err != nil {
		return GGUFHeader{}, err
	}
	defer f.Close()
	var hdr [24]byte
	if _, err := io.ReadFull(f, hdr[:]); err != nil {
		return GGUFHeader{}, err
	}
	if string(hdr[:4]) != "GGUF" {
		return GGUFHeader{}, fmt.Errorf("not a GGUF file")
	}
	ver := binary.LittleEndian.Uint32(hdr[4:8])
	if ver < 2 || ver > 3 {
		return GGUFHeader{Version: ver}, nil
	}
	return GGUFHeader{
		Version:     ver,
		TensorCount: binary.LittleEndian.Uint64(hdr[8:16]),
		KVCount:     binary.LittleEndian.Uint64(hdr[16:24]),
	}, nil
}

func mllLooksLikeLM(path string) bool {
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	// Quick scan of the container header/TOC bytes for causal LM section tag XPLM.
	buf := make([]byte, 64<<10)
	n, _ := f.Read(buf)
	return strings.Contains(string(buf[:n]), "XPLM")
}

func containsFold(items []string, want string) bool {
	for _, s := range items {
		if strings.EqualFold(strings.TrimSpace(s), want) {
			return true
		}
	}
	return false
}

func containsSubstrFold(items []string, sub string) bool {
	sub = strings.ToLower(sub)
	for _, s := range items {
		if strings.Contains(strings.ToLower(s), sub) {
			return true
		}
	}
	return false
}
