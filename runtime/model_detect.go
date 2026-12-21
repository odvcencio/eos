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
	Path      string         `json:"path"`
	Kind      CheckpointKind `json:"kind"`
	ModelType string         `json:"model_type,omitempty"`
	Arch      string         `json:"architecture,omitempty"`
	GGUF      *GGUFHeader    `json:"gguf,omitempty"`
	IsLM      bool           `json:"is_lm,omitempty"`
}

// DetectCheckpoint inspects a file or directory to determine how `eos serve` should load it.
func DetectCheckpoint(path string) (CheckpointInfo, error) {
	info := CheckpointInfo{Path: path, Kind: CheckpointUnknown}
	fi, err := os.Stat(path)
	if err != nil {
		return info, err
	}
	if !fi.IsDir() {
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

	cfgPath := filepath.Join(path, "config.json")
	if raw, err := os.ReadFile(cfgPath); err == nil {
		var cfg struct {
			ModelType     string   `json:"model_type"`
			Architectures []string `json:"architectures"`
		}
		if json.Unmarshal(raw, &cfg) == nil {
			info.ModelType = cfg.ModelType
			if len(cfg.Architectures) > 0 {
				info.Arch = cfg.Architectures[0]
			}
			if cfg.ModelType == "muse_glimmer" || containsFold(cfg.Architectures, "MuseGlimmerForConditionalGeneration") {
				info.Kind = CheckpointMuseGlimmer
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
	return info, nil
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
