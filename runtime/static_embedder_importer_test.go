package eosruntime

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func float32ToTestBF16(v float32) uint16 {
	bits := math.Float32bits(v)
	return uint16(bits >> 16)
}

func writeTestSafeTensors(t *testing.T, path string, tensors []struct {
	Name  string
	DType string // "F32", "F16", "BF16"
	Shape []int
	Data  []float32
}) {
	t.Helper()
	type metaEntry struct {
		DType       string  `json:"dtype"`
		Shape       []int   `json:"shape"`
		DataOffsets [2]int  `json:"data_offsets"`
	}
	header := make(map[string]metaEntry, len(tensors))
	var payload []byte
	for _, spec := range tensors {
		start := len(payload)
		switch spec.DType {
		case "F32":
			buf := make([]byte, len(spec.Data)*4)
			for i, v := range spec.Data {
				binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
			}
			payload = append(payload, buf...)
		case "F16":
			buf := make([]byte, len(spec.Data)*2)
			for i, v := range spec.Data {
				binary.LittleEndian.PutUint16(buf[i*2:], float32ToHalf(v))
			}
			payload = append(payload, buf...)
		case "BF16":
			buf := make([]byte, len(spec.Data)*2)
			for i, v := range spec.Data {
				binary.LittleEndian.PutUint16(buf[i*2:], float32ToTestBF16(v))
			}
			payload = append(payload, buf...)
		default:
			t.Fatalf("unsupported test dtype %q", spec.DType)
		}
		header[spec.Name] = metaEntry{
			DType:       spec.DType,
			Shape:       spec.Shape,
			DataOffsets: [2]int{start, len(payload)},
		}
	}
	headerBytes, err := json.Marshal(header)
	if err != nil {
		t.Fatalf("marshal safetensors header: %v", err)
	}
	var out []byte
	lenBuf := make([]byte, 8)
	binary.LittleEndian.PutUint64(lenBuf, uint64(len(headerBytes)))
	out = append(out, lenBuf...)
	out = append(out, headerBytes...)
	out = append(out, payload...)
	if err := os.WriteFile(path, out, 0o644); err != nil {
		t.Fatalf("write safetensors %s: %v", path, err)
	}
}

func TestImportStaticEmbedderModel2VecFormat(t *testing.T) {
	const (
		vocabSize = 128
		tokenDim  = 32
	)
	srcDir := t.TempDir()

	// Build pruned Model2Vec vocab of 128 entries in shuffled ID order to verify
	// sorting by integer ID from tokenizer.json model.vocab.
	vocabList := make([]string, vocabSize)
	vocabList[0] = "[PAD]"
	vocabList[1] = "[UNK]"
	vocabList[2] = "hello"
	vocabList[3] = "world"
	vocabList[4] = "potion"
	vocabList[5] = "##s"
	for i := 6; i < vocabSize; i++ {
		vocabList[i] = "m2v_" + string(rune('a'+(i%26))) + "_" + string(rune('0'+((i/26)%10)))
	}
	vocabMap := make(map[string]int, vocabSize)
	for i, tok := range vocabList {
		vocabMap[tok] = i
	}

	tokDoc := map[string]any{
		"model": map[string]any{
			"type":                      "WordPiece",
			"unk_token":                 "[UNK]",
			"continuing_subword_prefix": "##",
			"vocab":                     vocabMap,
		},
		"normalizer": map[string]any{
			"type":      "BertNormalizer",
			"lowercase": true,
		},
	}
	tokBytes, err := json.MarshalIndent(tokDoc, "", "  ")
	if err != nil {
		t.Fatalf("marshal tokenizer.json: %v", err)
	}
	if err := os.WriteFile(filepath.Join(srcDir, "tokenizer.json"), tokBytes, 0o644); err != nil {
		t.Fatalf("write tokenizer.json: %v", err)
	}

	// Deliberately place a mismatched vocab.txt (200 entries) to verify that
	// tokenizer.json model.vocab is preferred over vocab.txt.
	extraVocab := append(append([]string(nil), vocabList...), make([]string, 72)...)
	for i := vocabSize; i < len(extraVocab); i++ {
		extraVocab[i] = "extra_" + string(rune('a'+(i%26))) + string(rune('0'+(i%10)))
	}
	if err := os.WriteFile(filepath.Join(srcDir, "vocab.txt"), []byte(strings.Join(extraVocab, "\n")+"\n"), 0o644); err != nil {
		t.Fatalf("write vocab.txt: %v", err)
	}

	cfgDoc := map[string]any{
		"model_type": "model2vec",
		"hidden_dim": tokenDim,
		"normalize":  true,
	}
	cfgBytes, _ := json.Marshal(cfgDoc)
	if err := os.WriteFile(filepath.Join(srcDir, "config.json"), cfgBytes, 0o644); err != nil {
		t.Fatalf("write config.json: %v", err)
	}

	embVals := make([]float32, vocabSize*tokenDim)
	for i := range embVals {
		embVals[i] = float32(((i*29+13)%151)-75) / 64.0
	}
	writeTestSafeTensors(t, filepath.Join(srcDir, "model.safetensors"), []struct {
		Name  string
		DType string
		Shape []int
		Data  []float32
	}{{
		Name:  "embeddings",
		DType: "F32",
		Shape: []int{vocabSize, tokenDim},
		Data:  embVals,
	}})

	outDir := t.TempDir()
	outF32 := filepath.Join(outDir, "potion.f32.mll")
	report, err := ImportStaticEmbedderFromDir(StaticEmbedderImportOptions{
		SourceDir:   srcDir,
		OutPath:     outF32,
		ModelName:   "minishlab/potion-synthetic",
		WeightDType: "f32",
	})
	if err != nil {
		t.Fatalf("ImportStaticEmbedderFromDir f32: %v", err)
	}
	if report.Format != StaticEmbedderFormatModel2Vec {
		t.Fatalf("format = %q, want %q", report.Format, StaticEmbedderFormatModel2Vec)
	}
	if report.VocabSize != vocabSize || report.TokenDim != tokenDim || report.OutputDim != tokenDim {
		t.Fatalf("unexpected dims in report: %+v", report)
	}
	if report.DisableNormalize {
		t.Fatal("expected DisableNormalize=false when config.json normalize=true")
	}

	se, err := LoadStaticEmbedder(outF32)
	if err != nil {
		t.Fatalf("LoadStaticEmbedder: %v", err)
	}
	vec, err := se.EmbedText("hello potions world")
	if err != nil {
		t.Fatalf("EmbedText: %v", err)
	}
	if len(vec) != tokenDim {
		t.Fatalf("vec len = %d, want %d", len(vec), tokenDim)
	}

	// Test q8 quantization + Matryoshka output_dim + normalize=false in config.json.
	cfgUnnorm, _ := json.Marshal(map[string]any{
		"model_type": "model2vec",
		"hidden_dim": tokenDim,
		"normalize":  false,
	})
	if err := os.WriteFile(filepath.Join(srcDir, "config.json"), cfgUnnorm, 0o644); err != nil {
		t.Fatalf("write unnorm config.json: %v", err)
	}
	outQ8 := filepath.Join(outDir, "potion.q8.mll")
	q8Report, err := ImportStaticEmbedderFromDir(StaticEmbedderImportOptions{
		SourceDir:   srcDir,
		OutPath:     outQ8,
		WeightDType: "q8",
		OutputDim:   16,
		Pooling:     "sum",
	})
	if err != nil {
		t.Fatalf("ImportStaticEmbedderFromDir q8: %v", err)
	}
	if !q8Report.DisableNormalize || q8Report.OutputDim != 16 || q8Report.Pooling != "sum" || q8Report.WeightDType != "q8" {
		t.Fatalf("unexpected q8/unnorm report: %+v", q8Report)
	}

	// Test BF16 embeddings + omitted normalize (defaults to normalize=true -> DisableNormalize=false)
	// + fallback to vocab.txt when tokenizer.json is absent.
	bf16Dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(bf16Dir, "vocab.txt"), []byte(strings.Join(vocabList, "\n")+"\n"), 0o644); err != nil {
		t.Fatalf("write bf16 vocab.txt: %v", err)
	}
	if err := os.WriteFile(filepath.Join(bf16Dir, "config.json"), []byte(`{"model_type":"model2vec","hidden_dim":32}`), 0o644); err != nil {
		t.Fatalf("write bf16 config.json: %v", err)
	}
	writeTestSafeTensors(t, filepath.Join(bf16Dir, "model.safetensors"), []struct {
		Name  string
		DType string
		Shape []int
		Data  []float32
	}{{
		Name:  "embeddings",
		DType: "BF16",
		Shape: []int{vocabSize, tokenDim},
		Data:  embVals,
	}})
	bf16Report, err := ImportStaticEmbedderFromDir(StaticEmbedderImportOptions{
		SourceDir:   bf16Dir,
		OutPath:     filepath.Join(outDir, "potion.bf16.q4.mll"),
		WeightDType: "q4",
	})
	if err != nil {
		t.Fatalf("ImportStaticEmbedderFromDir bf16/vocab.txt fallback: %v", err)
	}
	if bf16Report.DisableNormalize || bf16Report.WeightDType != "q4" {
		t.Fatalf("unexpected bf16 report: %+v", bf16Report)
	}
}

func TestImportStaticEmbedderEosColabStaticFormat(t *testing.T) {
	const (
		vocabSize = 64
		tokenDim  = 24
		projDim   = 16
	)

	vocab := make([]string, vocabSize)
	vocab[0] = "[PAD]"
	vocab[1] = "[UNK]"
	vocab[2] = "alpha"
	vocab[3] = "beta"
	vocab[4] = "gamma"
	for i := 5; i < vocabSize; i++ {
		vocab[i] = "colab_" + string(rune('a'+(i%26))) + string(rune('0'+((i/26)%10)))
	}

	tableVals := make([]float32, vocabSize*tokenDim)
	for i := range tableVals {
		tableVals[i] = float32(((i*19+3)%89)-44) / 40.0
	}
	weightVals := make([]float32, vocabSize)
	for i := range weightVals {
		weightVals[i] = 0.5 + float32(i%7)*0.1
	}
	projVals := make([]float32, tokenDim*projDim)
	for i := range projVals {
		projVals[i] = float32(((i*11+5)%61)-30) / 50.0
	}

	// Sub-test 1: token_embeddings + token_weights + projection + vocab.json (list) + weights.json
	srcList := t.TempDir()
	stPath1 := filepath.Join(srcList, "eos_static_embedder.safetensors")
	writeTestSafeTensors(t, stPath1, []struct {
		Name  string
		DType string
		Shape []int
		Data  []float32
	}{
		{Name: "token_embeddings", DType: "F16", Shape: []int{vocabSize, tokenDim}, Data: tableVals},
		{Name: "token_weights", DType: "F32", Shape: []int{vocabSize}, Data: weightVals},
		{Name: "projection", DType: "F32", Shape: []int{tokenDim, projDim}, Data: projVals},
	})
	vocabListPath := filepath.Join(srcList, "vocab.json")
	vocabListBytes, _ := json.Marshal(vocab)
	if err := os.WriteFile(vocabListPath, vocabListBytes, 0o644); err != nil {
		t.Fatalf("write vocab.json list: %v", err)
	}

	stBytes1, _ := os.ReadFile(stPath1)
	stSum1 := sha256.Sum256(stBytes1)
	vSum1 := sha256.Sum256(vocabListBytes)
	meta1, _ := json.MarshalIndent(map[string]any{
		"schema":             "eos.static_embedder.v1",
		"vocab_size":         vocabSize,
		"embedding_dim":      tokenDim,
		"pooling":            "sif_weighted_mean",
		"normalization":      "l2",
		"safetensors_file":   "eos_static_embedder.safetensors",
		"safetensors_sha256": hex.EncodeToString(stSum1[:]),
		"vocab_file":         "vocab.json",
		"vocab_sha256":       hex.EncodeToString(vSum1[:]),
	}, "", "  ")
	if err := os.WriteFile(filepath.Join(srcList, "eos_static_embedder_weights.json"), meta1, 0o644); err != nil {
		t.Fatalf("write eos_static_embedder_weights.json: %v", err)
	}

	out1 := filepath.Join(t.TempDir(), "colab1.mll")
	rep1, err := ImportStaticEmbedderFromDir(StaticEmbedderImportOptions{
		SourceDir:   srcList,
		OutPath:     out1,
		ModelName:   "eos/colab-static-v2",
		WeightDType: "q8",
	})
	if err != nil {
		t.Fatalf("ImportStaticEmbedderFromDir colab list: %v", err)
	}
	if rep1.Format != StaticEmbedderFormatEosColabStatic || !rep1.HasTokenWeights || !rep1.HasProjection {
		t.Fatalf("unexpected colab report: %+v", rep1)
	}
	if rep1.ProjDim != projDim || rep1.OutputDim != projDim || rep1.Pooling != "mean" {
		t.Fatalf("unexpected colab dims/pooling: %+v", rep1)
	}

	// Sub-test 2: token_embeddings.weight (exact key emitted by distill_eos_embed_v2.py) + vocab.json (map)
	srcMap := t.TempDir()
	stPath2 := filepath.Join(srcMap, "eos_static_embedder.safetensors")
	writeTestSafeTensors(t, stPath2, []struct {
		Name  string
		DType string
		Shape []int
		Data  []float32
	}{
		{Name: "token_embeddings.weight", DType: "F32", Shape: []int{vocabSize, tokenDim}, Data: tableVals},
		{Name: "token_weights", DType: "F32", Shape: []int{vocabSize}, Data: weightVals},
	})
	vocabMap := make(map[string]int, vocabSize)
	for i, tok := range vocab {
		vocabMap[tok] = i
	}
	vocabMapBytes, _ := json.Marshal(vocabMap)
	if err := os.WriteFile(filepath.Join(srcMap, "vocab.json"), vocabMapBytes, 0o644); err != nil {
		t.Fatalf("write vocab.json map: %v", err)
	}

	out2 := filepath.Join(t.TempDir(), "colab2.mll")
	rep2, err := ImportStaticEmbedderFromDir(StaticEmbedderImportOptions{
		SourceDir: srcMap,
		OutPath:   out2,
		OutputDim: 12,
	})
	if err != nil {
		t.Fatalf("ImportStaticEmbedderFromDir colab map: %v", err)
	}
	if rep2.OutputDim != 12 || !rep2.HasTokenWeights || rep2.HasProjection {
		t.Fatalf("unexpected colab2 report: %+v", rep2)
	}

	// Sub-test 3: SHA-256 mismatch in eos_static_embedder_weights.json must fail loudly.
	badMeta, _ := json.Marshal(map[string]any{
		"safetensors_sha256": strings.Repeat("0", 64),
	})
	if err := os.WriteFile(filepath.Join(srcMap, "eos_static_embedder_weights.json"), badMeta, 0o644); err != nil {
		t.Fatalf("write bad metadata: %v", err)
	}
	if _, err := ImportStaticEmbedderFromDir(StaticEmbedderImportOptions{
		SourceDir: srcMap,
		OutPath:   filepath.Join(t.TempDir(), "bad.mll"),
	}); err == nil || !strings.Contains(err.Error(), "sha256") {
		t.Fatalf("expected sha256 mismatch error, got %v", err)
	}
}
