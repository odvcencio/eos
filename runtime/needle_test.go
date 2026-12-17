package eosruntime

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"
)

type mockNeedleEmbedder struct {
	dim     int
	spaceID string
	fn      func(role, text string) []float32
}

func (m *mockNeedleEmbedder) Embed(_ context.Context, role, text string) ([]float32, error) {
	return m.fn(role, text), nil
}

func (m *mockNeedleEmbedder) EmbedBatch(_ context.Context, role string, texts []string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	for i, txt := range texts {
		out[i] = m.fn(role, txt)
	}
	return out, nil
}

func (m *mockNeedleEmbedder) Dim() int {
	return m.dim
}

func (m *mockNeedleEmbedder) Identity() EmbedderIdentity {
	return EmbedderIdentity{
		EmbeddingSpaceID: m.spaceID,
		Kind:             "mock_needle_embedder",
		Dim:              m.dim,
		Normalization:    "l2",
	}
}

func (m *mockNeedleEmbedder) Close() error {
	return nil
}

func TestNeedlePresets_VerifyGeometryAnd396M(t *testing.T) {
	presets := ListBackbonePresets()
	if len(presets) != 5 {
		t.Fatalf("ListBackbonePresets() len = %d, want 5", len(presets))
	}

	expectedNames := []string{
		"needle-27m",
		"needle-88m",
		"needle-214m",
		"needle-396m",
		"needle-538m",
	}
	for i, wantName := range expectedNames {
		if presets[i].Name != wantName {
			t.Fatalf("preset[%d].Name = %q, want %q", i, presets[i].Name, wantName)
		}
		cfg := presets[i].Config
		if err := cfg.NormalizeAndValidate(); err != nil {
			t.Fatalf("preset %q NormalizeAndValidate failed: %v", wantName, err)
		}
		if presets[i].VocabSize != cfg.VocabSize {
			t.Fatalf("preset %q VocabSize=%d != Config.VocabSize=%d", wantName, presets[i].VocabSize, cfg.VocabSize)
		}
		if cfg.RopeTheta != 1e6 || cfg.RMSNormEps != 1e-6 || !cfg.TieWordEmbeddings || cfg.FinalLogitSoftcap != 30 {
			t.Fatalf("preset %q unexpected common hyperparams: %+v", wantName, cfg)
		}
	}

	// Case-insensitive and normalized resolution.
	p396, err := ResolveBackbonePreset("  NEEDLE_396M ")
	if err != nil {
		t.Fatalf("ResolveBackbonePreset(NEEDLE_396M): %v", err)
	}
	if p396.Name != "needle-396m" {
		t.Fatalf("resolved name = %q, want needle-396m", p396.Name)
	}
	if p396.Config.VocabSize != 32768 ||
		p396.Config.HiddenSize != 1280 ||
		p396.Config.IntermediateSize != 3584 ||
		p396.Config.NumHiddenLayers != 20 ||
		p396.Config.NumAttentionHeads != 20 ||
		p396.Config.NumKeyValueHeads != 4 ||
		p396.Config.HeadDim != 64 ||
		p396.Config.LoopStart != 4 ||
		p396.Config.LoopEnd != 16 ||
		p396.Config.LoopPasses != 3 ||
		p396.Config.SlidingWindowSize != 1024 ||
		p396.Config.GlobalLayerStride != 4 {
		t.Fatalf("396M config mismatch: %+v", p396.Config)
	}
	if gotLogical := p396.Config.LogicalLayers(); gotLogical != 44 {
		t.Fatalf("396M LogicalLayers() = %d, want 44", gotLogical)
	}

	// Short alias without needle- prefix.
	p27, err := ResolveBackbonePreset("27m")
	if err != nil {
		t.Fatalf("ResolveBackbonePreset(27m): %v", err)
	}
	if p27.Name != "needle-27m" || p27.Config.HiddenSize != 512 || p27.Config.LogicalLayers() != 16 {
		t.Fatalf("27m preset mismatch: %+v", p27)
	}

	// Geometry hash determinism and sensitivity.
	h1 := DecoderConfigGeometryHash(p396.Config)
	h2 := DecoderConfigGeometryHash(p396.Config)
	if len(h1) != 64 || h1 != h2 {
		t.Fatalf("DecoderConfigGeometryHash not deterministic hex SHA-256: %q vs %q", h1, h2)
	}
	modified := p396.Config
	modified.LoopPasses = 2
	if h3 := DecoderConfigGeometryHash(modified); h3 == h1 {
		t.Fatalf("DecoderConfigGeometryHash did not change when LoopPasses changed")
	}
	if _, err := ResolveBackbonePreset("needle-999b"); err == nil {
		t.Fatalf("expected error for unknown preset")
	}
}

func makeSyntheticNeedleWeights(rank int, hidden int, intermediate int) map[string][]float32 {
	rng := rand.New(rand.NewSource(42))
	fill := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(rng.NormFloat64()) * scale
		}
		return out
	}
	return map[string][]float32{
		"layer.0.q_proj.lora_A":    fill(rank*hidden, 0.05),
		"layer.0.q_proj.lora_B":    fill(hidden*rank, 0.02),
		"layer.1.v_proj.lora_A":    fill(rank*hidden, 0.05),
		"layer.1.v_proj.lora_B":    fill((hidden/2)*rank, 0.02),
		"layer.2.gate_proj.lora_A": fill(rank*hidden, 0.04),
		"layer.2.gate_proj.lora_B": fill(intermediate*rank, 0.02),
		"layer.2.down_proj.lora_A": fill(rank*intermediate, 0.04),
		"layer.2.down_proj.lora_B": fill(hidden*rank, 0.02),
	}
}

func TestNeedleFile_Q8AndF32RoundtripAndSHA256(t *testing.T) {
	p396, err := ResolveBackbonePreset("needle-396m")
	if err != nil {
		t.Fatalf("ResolveBackbonePreset: %v", err)
	}

	rank := 16
	hidden := 128
	intermediate := 256
	weights := makeSyntheticNeedleWeights(rank, hidden, intermediate)

	spec := NeedleSpec{
		ID:               "go-ctx-cancel-guard",
		Name:             "Go Context Cancel Guard",
		Description:      "Propagate context cancellation cleanly across goroutine worker pools.",
		Category:         "concurrency",
		Languages:        []string{"go"},
		Tags:             []string{"context", "errgroup", "goroutine"},
		BaseModel:        "eos-needle-396m",
		BaseGeometryHash: DecoderConfigGeometryHash(p396.Config),
		Rank:             rank,
		Alpha:            32,
		Verifier: NeedleVerifierSpec{
			VerifyAST:          true,
			Command:            "go test ./...",
			TimeoutSeconds:     30,
			RequiredSubstrings: []string{"ctx.Done()"},
		},
		Metrics: NeedleMetrics{
			TrainSteps:   120,
			InitialLoss:  1.95,
			FinalLoss:    0.18,
			PassAt1:      0.92,
			TeacherModel: "teacher-v1",
			CreatedAt:    "2026-12-01T00:00:00Z",
		},
	}

	pkgQ8, err := QuantizeNeedleFromF32(spec, weights, WeightFormatQ8, 64)
	if err != nil {
		t.Fatalf("QuantizeNeedleFromF32(Q8): %v", err)
	}
	pkgF32, err := QuantizeNeedleFromF32(spec, weights, WeightFormatF32, 0)
	if err != nil {
		t.Fatalf("QuantizeNeedleFromF32(F32): %v", err)
	}

	dir := t.TempDir()
	q8Path := filepath.Join(dir, "guard.q8.needle")
	f32Path := filepath.Join(dir, "guard.f32.needle")

	if err := SaveNeedleFile(q8Path, pkgQ8); err != nil {
		t.Fatalf("SaveNeedleFile(Q8): %v", err)
	}
	if err := SaveNeedleFile(f32Path, pkgF32); err != nil {
		t.Fatalf("SaveNeedleFile(F32): %v", err)
	}

	if pkgQ8.FileBytes >= pkgF32.FileBytes {
		t.Fatalf("expected Q8 file (%d bytes) < F32 file (%d bytes)", pkgQ8.FileBytes, pkgF32.FileBytes)
	}
	// Q8 payload should be roughly 3x-4x smaller than F32.
	if float64(pkgQ8.FileBytes) > float64(pkgF32.FileBytes)*0.45 {
		t.Fatalf("unexpected Q8 compression ratio: q8=%d, f32=%d", pkgQ8.FileBytes, pkgF32.FileBytes)
	}

	loadedQ8, err := LoadNeedleFile(q8Path)
	if err != nil {
		t.Fatalf("LoadNeedleFile(Q8): %v", err)
	}
	loadedF32, err := LoadNeedleFile(f32Path)
	if err != nil {
		t.Fatalf("LoadNeedleFile(F32): %v", err)
	}

	if loadedQ8.Spec.ID != spec.ID || loadedQ8.Spec.BaseGeometryHash != spec.BaseGeometryHash {
		t.Fatalf("loaded spec mismatch: %+v", loadedQ8.Spec)
	}
	if loadedQ8.PayloadSHA256 != pkgQ8.PayloadSHA256 {
		t.Fatalf("SHA256 mismatch after load: %s vs %s", loadedQ8.PayloadSHA256, pkgQ8.PayloadSHA256)
	}

	for name, wantVals := range weights {
		gotF32, err := loadedF32.Tensors[name].DequantizeF32()
		if err != nil {
			t.Fatalf("DequantizeF32(F32 %s): %v", name, err)
		}
		for i := range wantVals {
			if gotF32[i] != wantVals[i] {
				t.Fatalf("F32 mismatch at %s[%d]: got %v, want %v", name, i, gotF32[i], wantVals[i])
			}
		}

		gotQ8, err := loadedQ8.Tensors[name].DequantizeF32()
		if err != nil {
			t.Fatalf("DequantizeF32(Q8 %s): %v", name, err)
		}
		var maxAbs float64
		for i := range wantVals {
			d := math.Abs(float64(gotQ8[i] - wantVals[i]))
			if d > maxAbs {
				maxAbs = d
			}
		}
		if maxAbs >= 1e-2 {
			t.Fatalf("Q8 reconstruction maxAbs=%.6f >= 1e-2 on %s", maxAbs, name)
		}
	}

	// Tamper with the last payload byte and verify SHA-256 check fails.
	raw, err := os.ReadFile(q8Path)
	if err != nil {
		t.Fatalf("ReadFile(q8Path): %v", err)
	}
	raw[len(raw)-1] ^= 0xff
	tamperedPath := filepath.Join(dir, "tampered.needle")
	if err := os.WriteFile(tamperedPath, raw, 0o644); err != nil {
		t.Fatalf("WriteFile(tampered): %v", err)
	}
	if _, err := LoadNeedleFile(tamperedPath); err == nil {
		t.Fatalf("expected LoadNeedleFile to fail on tampered payload")
	}
}

func TestNeedlePEFT_ExportAndImportRoundtrip(t *testing.T) {
	rank := 8
	hidden := 64
	intermediate := 128
	weights := makeSyntheticNeedleWeights(rank, hidden, intermediate)

	spec := NeedleSpec{
		ID:          "rust-lifetime-elision",
		Name:        "Rust Lifetime Elision",
		Description: "Fix lifetime annotations on async trait returns.",
		Category:    "type-system",
		Languages:   []string{"rust"},
		Tags:        []string{"lifetimes", "async"},
		BaseModel:   "eos-needle-88m",
		Rank:        rank,
		Alpha:       16,
	}

	pkg, err := QuantizeNeedleFromF32(spec, weights, WeightFormatQ8, 64)
	if err != nil {
		t.Fatalf("QuantizeNeedleFromF32: %v", err)
	}

	tmp := t.TempDir()
	for _, tc := range []struct {
		dtype     string
		importFmt WeightQuantFormat
		tol       float64
	}{
		{dtype: "bf16", importFmt: WeightFormatQ8, tol: 1e-2},
		{dtype: "f32", importFmt: WeightFormatF32, tol: 5e-3},
	} {
		outDir := filepath.Join(tmp, "peft-"+tc.dtype)
		report, err := ExportNeedleToPEFT(pkg, outDir, tc.dtype)
		if err != nil {
			t.Fatalf("ExportNeedleToPEFT(%s): %v", tc.dtype, err)
		}
		if report.Status != "ok" || report.TensorCount != len(weights) || report.AdapterBytes <= 0 {
			t.Fatalf("unexpected PEFTExportReport(%s): %+v", tc.dtype, report)
		}

		for _, reqFile := range []string{"adapter_model.safetensors", "adapter_config.json", "needle_spec.json", "LICENSE", "README.md"} {
			if _, err := os.Stat(filepath.Join(outDir, reqFile)); err != nil {
				t.Fatalf("missing exported file %s in %s: %v", reqFile, outDir, err)
			}
		}

		cfgRaw, err := os.ReadFile(filepath.Join(outDir, "adapter_config.json"))
		if err != nil {
			t.Fatalf("read adapter_config.json: %v", err)
		}
		var adapterCfg map[string]any
		if err := json.Unmarshal(cfgRaw, &adapterCfg); err != nil {
			t.Fatalf("parse adapter_config.json: %v", err)
		}
		if adapterCfg["peft_type"] != "LORA" || adapterCfg["task_type"] != "CAUSAL_LM" {
			t.Fatalf("unexpected adapter_config.json: %v", adapterCfg)
		}

		col, err := readLMSafeTensorsCollectionFromDir(outDir)
		if err != nil {
			t.Fatalf("readLMSafeTensorsCollectionFromDir: %v", err)
		}
		if _, ok := col.Tensors["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"]; !ok {
			t.Fatalf("missing expected self_attn PEFT tensor name in %v", col.Tensors)
		}
		if _, ok := col.Tensors["base_model.model.model.layers.2.mlp.gate_proj.lora_B.weight"]; !ok {
			t.Fatalf("missing expected mlp PEFT tensor name in %v", col.Tensors)
		}

		reimported, err := ImportNeedleFromPEFT(outDir, tc.importFmt)
		if err != nil {
			t.Fatalf("ImportNeedleFromPEFT(%s): %v", tc.dtype, err)
		}
		if reimported.Spec.ID != spec.ID || reimported.Spec.Rank != spec.Rank || reimported.Spec.Alpha != spec.Alpha {
			t.Fatalf("reimported spec mismatch: %+v", reimported.Spec)
		}
		if len(reimported.Order) != len(weights) {
			t.Fatalf("reimported tensor count=%d, want %d", len(reimported.Order), len(weights))
		}

		for name, orig := range weights {
			got, err := reimported.Tensors[name].DequantizeF32()
			if err != nil {
				t.Fatalf("reimported DequantizeF32(%s): %v", name, err)
			}
			var maxAbs float64
			for i := range orig {
				d := math.Abs(float64(got[i] - orig[i]))
				if d > maxAbs {
					maxAbs = d
				}
			}
			if maxAbs > tc.tol {
				t.Fatalf("PEFT roundtrip (%s) maxAbs=%.6f > %.4f on %s", tc.dtype, maxAbs, tc.tol, name)
			}
		}
	}
}

func TestNeedleRouter_10000NeedlesSpeedAndAccuracy(t *testing.T) {
	numNeedles := 10000
	embedDim := 384
	targetIdx := 7342
	if testing.Short() {
		numNeedles = 1000
		targetIdx = 734
	}

	rng := rand.New(rand.NewSource(1337))
	entries := make([]NeedleIndexEntry, numNeedles)

	// Target query embedding with strong signal in specific coordinates.
	queryEmb := make([]float32, embedDim)
	for d := 0; d < embedDim; d++ {
		queryEmb[d] = float32(rng.NormFloat64())
	}
	l2NormalizeInPlace(queryEmb)

	langs := []string{"go", "python", "rust", "typescript", "cpp"}
	for i := 0; i < numNeedles; i++ {
		vec := make([]float32, embedDim)
		if i == targetIdx {
			copy(vec, queryEmb)
			for d := 0; d < 16; d++ {
				vec[d] += 0.01 * float32(rng.NormFloat64())
			}
		} else {
			for d := 0; d < embedDim; d++ {
				vec[d] = float32(rng.NormFloat64())
			}
			// Ensure random background vectors aren't accidentally aligned > 0.6 with queryEmb.
			dot := dotProductF32(vec, queryEmb)
			normSq := dotProductF32(queryEmb, queryEmb)
			if normSq > 0 {
				proj := float32(dot / normSq)
				for d := 0; d < embedDim; d++ {
					vec[d] -= proj * queryEmb[d]
				}
			}
		}
		l2NormalizeInPlace(vec)

		lang := langs[i%len(langs)]
		spec := NeedleSpec{
			ID:          fmt.Sprintf("needle-%05d", i),
			Name:        fmt.Sprintf("Surgical Skill %d", i),
			Description: fmt.Sprintf("Generic transform %d for %s codebases.", i, lang),
			Category:    "refactor",
			Languages:   []string{lang},
			Tags:        []string{fmt.Sprintf("topic-%d", i%97)},
			Rank:        8,
			Alpha:       16,
		}
		if i == targetIdx {
			spec.ID = "go-atomic-cas-retry-loop"
			spec.Name = "Go Atomic CAS Retry Loop"
			spec.Description = "Repair lock-free CompareAndSwapInt64 ABA spin loops in Go runtime atomics."
			spec.Category = "concurrency"
			spec.Languages = []string{"go"}
			spec.Tags = []string{"atomic", "compareandswap", "lockfree"}
		}

		entries[i] = NeedleIndexEntry{
			Spec:      spec,
			Path:      fmt.Sprintf("/virtual/needles/%s.needle", spec.ID),
			FileBytes: 4096,
			Embedding: vec,
		}
	}

	idx := &NeedleIndex{
		Version:         1,
		EmbedderSpaceID: "test-space-384",
		EmbedDim:        embedDim,
		Entries:         entries,
	}
	idx.RebuildLookup()

	// Save and reload via compact binary EOSI format.
	indexPath := filepath.Join(t.TempDir(), "needles.eosi")
	if err := SaveNeedleIndex(indexPath, idx); err != nil {
		t.Fatalf("SaveNeedleIndex: %v", err)
	}
	loaded, err := LoadNeedleIndex(indexPath)
	if err != nil {
		t.Fatalf("LoadNeedleIndex: %v", err)
	}
	if len(loaded.Entries) != numNeedles || loaded.EmbedDim != embedDim {
		t.Fatalf("loaded index count=%d dim=%d, want %d/%d", len(loaded.Entries), loaded.EmbedDim, numNeedles, embedDim)
	}

	// Test hot Upsert of a 10,001st needle and verify BuildNeedleIndex on real .needle files too.
	extraVec := make([]float32, embedDim)
	for d := 0; d < embedDim; d++ {
		extraVec[d] = -queryEmb[d]
	}
	loaded.Upsert(NeedleIndexEntry{
		Spec: NeedleSpec{
			ID:        "python-gil-release",
			Name:      "Python GIL Release",
			Languages: []string{"python"},
			Tags:      []string{"cython", "nogil"},
			Rank:      8,
			Alpha:     16,
		},
		Embedding: extraVec,
	})
	if len(loaded.Entries) != numNeedles+1 {
		t.Fatalf("entries after Upsert = %d, want %d", len(loaded.Entries), numNeedles+1)
	}

	query := NeedleRouteQuery{
		Task:           "Fix CompareAndSwapInt64 lockfree atomic retry loop",
		Language:       "go",
		ASTKinds:       []string{"ForStmt", "CallExpr"},
		QueryEmbedding: queryEmb,
		TopK:           5,
		Temperature:    0.1,
	}

	// Warm one call, then measure timed routing over 10,001 needles.
	if _, err := loaded.Route(context.Background(), nil, query); err != nil {
		t.Fatalf("warmup Route: %v", err)
	}

	start := time.Now()
	routed, err := loaded.Route(context.Background(), nil, query)
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("Route: %v", err)
	}

	t.Logf("Route over %d needles (dim=%d) took %v; top1=%s (score=%.4f dense=%.4f lex=%.4f lang=%.2f weight=%.4f)",
		len(loaded.Entries), loaded.EmbedDim, elapsed,
		routed[0].Entry.Spec.ID, routed[0].Score, routed[0].DenseScore, routed[0].LexicalScore, routed[0].LangBoost, routed[0].Weight)

	if elapsed >= 150*time.Millisecond {
		t.Fatalf("Route took %v, expected < 150ms", elapsed)
	}
	if len(routed) != 5 {
		t.Fatalf("len(routed) = %d, want 5", len(routed))
	}
	if routed[0].Entry.Spec.ID != "go-atomic-cas-retry-loop" {
		t.Fatalf("top1 = %q, want go-atomic-cas-retry-loop", routed[0].Entry.Spec.ID)
	}

	var weightSum float64
	for _, r := range routed {
		weightSum += float64(r.Weight)
	}
	if math.Abs(weightSum-1.0) > 1e-5 {
		t.Fatalf("routed weights sum = %.8f, want 1.0", weightSum)
	}

	// Also verify BuildNeedleIndex with real .needle files on disk and mock Embedder (batching > 64).
	needleDir := filepath.Join(t.TempDir(), "disk-needles")
	miniWeights := makeSyntheticNeedleWeights(4, 16, 32)
	for i := 0; i < 70; i++ {
		s := NeedleSpec{
			ID:        fmt.Sprintf("disk-needle-%03d", i),
			Name:      fmt.Sprintf("Disk Needle %d", i),
			Category:  "testing",
			Languages: []string{"go"},
			Tags:      []string{"unit", fmt.Sprintf("tag%d", i)},
			Rank:      4,
			Alpha:     8,
		}
		p, err := QuantizeNeedleFromF32(s, miniWeights, WeightFormatQ8, 64)
		if err != nil {
			t.Fatalf("QuantizeNeedleFromF32(%d): %v", i, err)
		}
		if err := SaveNeedleFile(filepath.Join(needleDir, fmt.Sprintf("%s.needle", s.ID)), p); err != nil {
			t.Fatalf("SaveNeedleFile(%d): %v", i, err)
		}
	}

	emb := &mockNeedleEmbedder{
		dim:     8,
		spaceID: "mock-8d",
		fn: func(_, text string) []float32 {
			v := make([]float32, 8)
			for i, b := range []byte(text) {
				v[i%8] += float32(b%17) + 0.1
			}
			l2NormalizeInPlace(v)
			return v
		},
	}
	builtIdx, err := BuildNeedleIndex(context.Background(), []string{needleDir}, emb)
	if err != nil {
		t.Fatalf("BuildNeedleIndex: %v", err)
	}
	if len(builtIdx.Entries) != 70 || builtIdx.EmbedDim != 8 || builtIdx.EmbedderSpaceID != "mock-8d" {
		t.Fatalf("BuildNeedleIndex summary mismatch: entries=%d dim=%d space=%q", len(builtIdx.Entries), builtIdx.EmbedDim, builtIdx.EmbedderSpaceID)
	}
	diskRouted, err := builtIdx.Route(context.Background(), emb, NeedleRouteQuery{
		Task:     "Disk Needle 42 tag42",
		Language: "go",
		TopK:     3,
	})
	if err != nil {
		t.Fatalf("builtIdx.Route: %v", err)
	}
	if len(diskRouted) != 3 || diskRouted[0].Entry.Spec.ID != "disk-needle-042" {
		t.Fatalf("unexpected builtIdx.Route result: %+v", diskRouted)
	}
}

func TestNeedleFile_Q4RoundtripSizeAndSHA256(t *testing.T) {
	p396, err := ResolveBackbonePreset("needle-396m")
	if err != nil {
		t.Fatalf("ResolveBackbonePreset: %v", err)
	}

	rank := 16
	hidden := 256
	intermediate := 768
	weights := makeSyntheticNeedleWeights(rank, hidden, intermediate)

	spec := NeedleSpec{
		ID:               "go-q4-needle-roundtrip",
		Name:             "Go Q4 Needle Roundtrip",
		Description:      "Compact 4-bit symmetric group-quantized LoRA needle.",
		Category:         "concurrency",
		Languages:        []string{"go"},
		Tags:             []string{"q4", "lora"},
		BaseModel:        "eos-needle-396m",
		BaseGeometryHash: DecoderConfigGeometryHash(p396.Config),
		Rank:             rank,
		Alpha:            32,
	}

	pkgQ4, err := QuantizeNeedleFromF32(spec, weights, WeightFormatQ4, 64)
	if err != nil {
		t.Fatalf("QuantizeNeedleFromF32(Q4): %v", err)
	}
	pkgQ8, err := QuantizeNeedleFromF32(spec, weights, WeightFormatQ8, 64)
	if err != nil {
		t.Fatalf("QuantizeNeedleFromF32(Q8): %v", err)
	}

	dir := t.TempDir()
	q4Path := filepath.Join(dir, "skill.q4.needle")
	q8Path := filepath.Join(dir, "skill.q8.needle")
	if err := SaveNeedleFile(q4Path, pkgQ4); err != nil {
		t.Fatalf("SaveNeedleFile(Q4): %v", err)
	}
	if err := SaveNeedleFile(q8Path, pkgQ8); err != nil {
		t.Fatalf("SaveNeedleFile(Q8): %v", err)
	}
	if float64(pkgQ4.FileBytes) > float64(pkgQ8.FileBytes)*0.60 {
		t.Fatalf("expected Q4 .needle (%d B) <= 0.60 * Q8 .needle (%d B)", pkgQ4.FileBytes, pkgQ8.FileBytes)
	}
	t.Logf("Needle Q4 vs Q8 FileBytes: Q8=%d B | Q4=%d B (%.2fx smaller)",
		pkgQ8.FileBytes, pkgQ4.FileBytes, float64(pkgQ8.FileBytes)/float64(pkgQ4.FileBytes))

	loadedQ4, err := LoadNeedleFile(q4Path)
	if err != nil {
		t.Fatalf("LoadNeedleFile(Q4): %v", err)
	}
	for name, orig := range weights {
		ten := loadedQ4.Tensors[name]
		if ten.Format != WeightFormatQ4 || len(ten.Q4) == 0 {
			t.Fatalf("expected Q4 tensor for %s, got format=%s len=%d", name, ten.Format, len(ten.Q4))
		}
		got, err := ten.DequantizeF32()
		if err != nil {
			t.Fatalf("DequantizeF32(Q4 %s): %v", name, err)
		}
		var maxAbs float64
		for i := range orig {
			if d := math.Abs(float64(got[i] - orig[i])); d > maxAbs {
				maxAbs = d
			}
		}
		if maxAbs > 0.05 {
			t.Fatalf("Q4 reconstruction maxAbs=%.6f > 0.05 on %s", maxAbs, name)
		}
	}

	// PEFT export + Q4 re-import roundtrip.
	peftDir := filepath.Join(dir, "peft-q4")
	if _, err := ExportNeedleToPEFT(loadedQ4, peftDir, "bf16"); err != nil {
		t.Fatalf("ExportNeedleToPEFT(Q4): %v", err)
	}
	reimportedQ4, err := ImportNeedleFromPEFT(peftDir, WeightFormatQ4)
	if err != nil {
		t.Fatalf("ImportNeedleFromPEFT(Q4): %v", err)
	}
	if reimportedQ4.Tensors["layer.0.q_proj.lora_A"].Format != WeightFormatQ4 {
		t.Fatalf("expected reimported format Q4, got %s", reimportedQ4.Tensors["layer.0.q_proj.lora_A"].Format)
	}

	// Tamper check.
	raw, err := os.ReadFile(q4Path)
	if err != nil {
		t.Fatalf("ReadFile(Q4): %v", err)
	}
	raw[len(raw)-1] ^= 0x55
	tampered := filepath.Join(dir, "tampered.q4.needle")
	if err := os.WriteFile(tampered, raw, 0o644); err != nil {
		t.Fatalf("WriteFile(tampered): %v", err)
	}
	if _, err := LoadNeedleFile(tampered); err == nil {
		t.Fatalf("expected LoadNeedleFile to reject tampered Q4 payload")
	}
}

func TestNeedleRouter_100KCompactQuantizedSpeedAndRAM(t *testing.T) {
	numNeedles := 100000
	targetIdx := 73421
	if testing.Short() {
		numNeedles = 500
		targetIdx = 367
	}
	const maxRAM = 25 * 1024 * 1024 // 25 MiB ceiling

	cases := []struct {
		name   string
		dim    int
		format NeedleEmbedFormat
	}{
		{name: "100k_256d_q8", dim: 256, format: NeedleEmbedFormatQ8},
		{name: "100k_256d_tq4", dim: 256, format: NeedleEmbedFormatTQ4},
		{name: "100k_384d_tq4", dim: 384, format: NeedleEmbedFormatTQ4},
		{name: "100k_384d_tq_mrl", dim: 384, format: NeedleEmbedFormatTQMRL},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(20261201))
			queryEmb := make([]float32, tc.dim)
			for d := 0; d < tc.dim; d++ {
				queryEmb[d] = float32(rng.NormFloat64())
			}
			l2NormalizeInPlace(queryEmb)

			// Stream directly into quantized NeedleIndex via preallocated store so test setup stays fast & compact.
			langs := []string{"go", "python", "rust", "typescript", "cpp"}
			entries := make([]NeedleIndexEntry, numNeedles)
			for i := 0; i < numNeedles; i++ {
				lang := langs[i%len(langs)]
				spec := NeedleSpec{
					ID:        fmt.Sprintf("n-%06d", i),
					Category:  "refactor",
					Languages: []string{lang},
					Tags:      []string{fmt.Sprintf("t%d", i%251)},
					Rank:      8,
					Alpha:     16,
				}
				if i == targetIdx {
					spec.ID = "go-atomic-cas-retry-loop"
					spec.Name = "Go Atomic CAS Retry Loop"
					spec.Category = "concurrency"
					spec.Languages = []string{"go"}
					spec.Tags = []string{"atomic", "compareandswap", "lockfree"}
				}
				entries[i] = NeedleIndexEntry{
					Spec:         spec,
					LexicalTerms: []string{lang, spec.Tags[0]},
				}
				if i == targetIdx {
					entries[i].LexicalTerms = extractNeedleLexicalTerms(spec)
				}
			}

			// Generate deterministic orthogonalized unit embeddings from a compact basis pool (fast setup).
			const basisPool = 512
			basis := make([][]float32, basisPool)
			for b := 0; b < basisPool; b++ {
				v := make([]float32, tc.dim)
				for d := 0; d < tc.dim; d++ {
					v[d] = float32(rng.NormFloat64())
				}
				proj := float32(dotProductF32(v, queryEmb))
				for d := 0; d < tc.dim; d++ {
					v[d] -= proj * queryEmb[d]
				}
				l2NormalizeInPlace(v)
				basis[b] = v
			}
			targetVec := make([]float32, tc.dim)
			copy(targetVec, queryEmb)
			for d := 0; d < 16; d++ {
				targetVec[d] += 0.005 * float32(rng.NormFloat64())
			}
			l2NormalizeInPlace(targetVec)

			for i := 0; i < numNeedles; i++ {
				if i == targetIdx {
					entries[i].Embedding = targetVec
				} else {
					entries[i].Embedding = basis[(i*131+17)%basisPool]
				}
			}

			idx := &NeedleIndex{
				Version:         1,
				EmbedderSpaceID: fmt.Sprintf("space-%d", tc.dim),
				EmbedDim:        tc.dim,
				EmbeddingFormat: tc.format,
				Entries:         entries,
			}
			idx.RebuildLookup()

			vecBytes := idx.VectorMemoryBytes()
			routerBytes := idx.RouterMemoryBytes()
			if vecBytes >= maxRAM {
				t.Fatalf("%s: VectorMemoryBytes = %d (%.2f MiB), want < 25 MiB",
					tc.name, vecBytes, float64(vecBytes)/(1024*1024))
			}

			query := NeedleRouteQuery{
				Task:           "Fix CompareAndSwapInt64 lockfree atomic retry loop",
				Language:       "go",
				ASTKinds:       []string{"ForStmt", "CallExpr"},
				QueryEmbedding: queryEmb,
				TopK:           5,
				Temperature:    0.1,
			}

			// Warmup once and settle GC from test setup before measuring best-of-5 timed 100K route calls.
			runtime.GC()
			if _, err := idx.Route(context.Background(), nil, query); err != nil {
				t.Fatalf("%s warmup Route: %v", tc.name, err)
			}
			var bestDur time.Duration
			var routed []RoutedNeedle
			for rep := 0; rep < 5; rep++ {
				t0 := time.Now()
				res, err := idx.Route(context.Background(), nil, query)
				dur := time.Since(t0)
				if err != nil {
					t.Fatalf("%s Route: %v", tc.name, err)
				}
				if rep == 0 || dur < bestDur {
					bestDur = dur
				}
				routed = res
			}

			t.Logf("%s: 100,000 needles routed in %v | vecRAM=%.2f MiB | routerRAM=%.2f MiB | top1=%s (score=%.4f dense=%.4f)",
				tc.name, bestDur, float64(vecBytes)/(1024*1024), float64(routerBytes)/(1024*1024),
				routed[0].Entry.Spec.ID, routed[0].Score, routed[0].DenseScore)

			if bestDur >= 10*time.Millisecond {
				t.Fatalf("%s: 100K Route took %v, want single-digit ms (< 10ms)", tc.name, bestDur)
			}
			if len(routed) != 5 || routed[0].Entry.Spec.ID != "go-atomic-cas-retry-loop" {
				t.Fatalf("%s: unexpected top1=%v", tc.name, routed[0].Entry.Spec.ID)
			}

			// Verify compact SaveNeedleIndex / LoadNeedleIndex + Upsert on a 256-entry slice of the same format.
			subIdx := &NeedleIndex{
				Version:         1,
				EmbedderSpaceID: idx.EmbedderSpaceID,
				EmbedDim:        tc.dim,
				Entries:         make([]NeedleIndexEntry, 256),
			}
			for i := 0; i < 256; i++ {
				subIdx.Entries[i] = NeedleIndexEntry{
					Spec:      entries[i].Spec,
					Embedding: basis[i%basisPool],
				}
			}
			subIdx.Entries[42].Spec = entries[targetIdx].Spec
			subIdx.Entries[42].Embedding = targetVec
			subIdx.RebuildLookup()
			if err := subIdx.QuantizeEmbeddings(tc.format); err != nil {
				t.Fatalf("%s QuantizeEmbeddings: %v", tc.name, err)
			}

			savePath := filepath.Join(t.TempDir(), "compact.eosi")
			if err := SaveNeedleIndex(savePath, subIdx); err != nil {
				t.Fatalf("%s SaveNeedleIndex: %v", tc.name, err)
			}
			reloaded, err := LoadNeedleIndex(savePath)
			if err != nil {
				t.Fatalf("%s LoadNeedleIndex: %v", tc.name, err)
			}
			if reloaded.EmbeddingFormat != tc.format {
				t.Fatalf("%s reloaded format=%q, want %q", tc.name, reloaded.EmbeddingFormat, tc.format)
			}
			reloaded.Upsert(NeedleIndexEntry{
				Spec: NeedleSpec{
					ID:        "extra-skill",
					Languages: []string{"rust"},
					Tags:      []string{"borrow"},
				},
				Embedding: basis[0],
			})
			subRes, err := reloaded.Route(context.Background(), nil, query)
			if err != nil {
				t.Fatalf("%s reloaded.Route: %v", tc.name, err)
			}
			if len(subRes) == 0 || subRes[0].Entry.Spec.ID != "go-atomic-cas-retry-loop" {
				t.Fatalf("%s reloaded top1=%v, want go-atomic-cas-retry-loop", tc.name, subRes)
			}
		})
	}
}
