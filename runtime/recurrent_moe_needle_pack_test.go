package eosruntime

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func writePEFTSafeTensorsForTest(t *testing.T, path string, tensors map[string]struct {
	shape []int64
	vals  []float32
}) {
	t.Helper()
	type stEntry struct {
		DType       string   `json:"dtype"`
		Shape       []int64  `json:"shape"`
		DataOffsets [2]int64 `json:"data_offsets"`
	}
	header := make(map[string]stEntry, len(tensors))
	var raw []byte
	var offset int64
	for name, td := range tensors {
		nBytes := int64(len(td.vals) * 4)
		header[name] = stEntry{
			DType:       "F32",
			Shape:       td.shape,
			DataOffsets: [2]int64{offset, offset + nBytes},
		}
		for _, v := range td.vals {
			raw = binary.LittleEndian.AppendUint32(raw, math.Float32bits(v))
		}
		offset += nBytes
	}
	hdrJSON, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]byte, 8+len(hdrJSON)+len(raw))
	binary.LittleEndian.PutUint64(out[0:8], uint64(len(hdrJSON)))
	copy(out[8:8+len(hdrJSON)], hdrJSON)
	copy(out[8+len(hdrJSON):], raw)
	if err := os.WriteFile(path, out, 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestImportRecurrentMoENeedleV2FromPEFTAndIndexIntegration(t *testing.T) {
	peftDir := t.TempDir()
	cfg := DefaultRecurrentMoE35BTextConfig()
	const rank = 4

	adapterCfg := map[string]any{
		"peft_type":               "LORA",
		"r":                       rank,
		"lora_alpha":              8.0,
		"base_model_name_or_path": "Qwen/RecurrentMoE-35B-A3B",
		"target_modules":          []string{"out_proj", "o_proj", "down_proj"},
	}
	cfgBytes, err := json.Marshal(adapterCfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(peftDir, "adapter_config.json"), cfgBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	// Build 3 canonical Path A targets across DeltaNet (layer 0), IndexedAttn (layer 3), and SharedDown (layer 0).
	aDelta := make([]float32, rank*4096)
	aDelta[0] = 0.25
	bDelta := make([]float32, 2048*rank)
	bDelta[0] = 0.5

	aIdx := make([]float32, rank*4096)
	aIdx[1] = -0.125
	bIdx := make([]float32, 2048*rank)
	bIdx[1] = 0.75

	aSh := make([]float32, rank*512)
	aSh[2] = 0.5
	bSh := make([]float32, 2048*rank)
	bSh[2] = -0.25

	writePEFTSafeTensorsForTest(t, filepath.Join(peftDir, "adapter_model.safetensors"), map[string]struct {
		shape []int64
		vals  []float32
	}{
		"base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_A.weight":         {[]int64{rank, 4096}, aDelta},
		"base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_B.weight":         {[]int64{2048, rank}, bDelta},
		"base_model.model.model.language_model.layers.3.self_attn.o_proj.lora_A.default.weight":     {[]int64{rank, 4096}, aIdx},
		"base_model.model.model.language_model.layers.3.self_attn.o_proj.lora_B.default.weight":     {[]int64{2048, rank}, bIdx},
		"base_model.model.model.language_model.layers.0.mlp.shared_expert.down_proj.lora_A.weight":  {[]int64{rank, 512}, aSh},
		"base_model.model.model.language_model.layers.0.mlp.shared_expert.down_proj.lora_B.weight":  {[]int64{2048, rank}, bSh},
	})

	pkg, err := ImportRecurrentMoENeedleV2FromPEFT(peftDir, cfg, RecurrentMoENeedleV2Spec{
		NeedleSpec: NeedleSpec{
			ID:          "recurrentMoE-go-specialist",
			Description: "Surgical Go error handling and concurrency fixes",
			Languages:   []string{"go"},
			Tags:        []string{"go", "concurrency", "error-handling"},
		},
		ActivationPolicy: "alora",
		ActivationSuffix: "<|needle:go|>",
	})
	if err != nil {
		t.Fatalf("ImportRecurrentMoENeedleV2FromPEFT: %v", err)
	}
	if len(pkg.Tensors) != 3 || pkg.Spec.Rank != rank || pkg.Spec.Alpha != 8 || pkg.Spec.GeometryHash != RecurrentMoEGeometryHash(cfg) {
		t.Fatalf("unexpected packed needle: tensors=%d spec=%+v", len(pkg.Tensors), pkg.Spec)
	}

	needleDir := t.TempDir()
	eosnPath := filepath.Join(needleDir, "recurrentMoE-go-specialist.eosn")
	if err := SaveRecurrentMoENeedleV2(eosnPath, pkg); err != nil {
		t.Fatalf("SaveRecurrentMoENeedleV2: %v", err)
	}

	// Verify LoadRecurrentMoENeedleV2 round-trip integrity.
	reloaded, err := LoadRecurrentMoENeedleV2(eosnPath)
	if err != nil {
		t.Fatalf("LoadRecurrentMoENeedleV2: %v", err)
	}
	if reloaded.PayloadSHA256 != pkg.PayloadSHA256 || len(reloaded.Tensors) != 3 {
		t.Fatalf("reloaded mismatch: sha=%s vs %s tensors=%d", reloaded.PayloadSHA256, pkg.PayloadSHA256, len(reloaded.Tensors))
	}

	// Verify BuildNeedleIndex discovers & indexes `.eosn` v2 files directly!
	idx, err := BuildNeedleIndex(context.Background(), []string{needleDir}, nil)
	if err != nil {
		t.Fatalf("BuildNeedleIndex on .eosn dir: %v", err)
	}
	if len(idx.Entries) != 1 || idx.Entries[0].Spec.ID != "recurrentMoE-go-specialist" {
		t.Fatalf("unexpected indexed entries: %+v", idx.Entries)
	}
	routed, err := idx.Route(context.Background(), nil, NeedleRouteQuery{
		Task:     "Fix Go concurrency error handling race",
		Language: "go",
		TopK:     1,
	})
	if err != nil || len(routed) != 1 || routed[0].Entry.Spec.ID != "recurrentMoE-go-specialist" {
		t.Fatalf("Route on .eosn index = %+v, err=%v", routed, err)
	}
}
