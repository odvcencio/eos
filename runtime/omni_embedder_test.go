package eosruntime

import (
	"archive/zip"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func tinyOmniArchive(t *testing.T, change string) []byte {
	t.Helper()
	vocab := []string{"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "abc", "def"}
	ordered := change == "ordered" || change == "bad-order-digest"
	if ordered {
		for i := len(vocab); i < 8192; i++ {
			vocab = append(vocab, fmt.Sprintf("piece%d", i))
		}
	}
	var added []map[string]any
	for i, s := range vocab[:5] {
		added = append(added, map[string]any{"id": i, "content": s, "special": true})
	}
	if change == "vocab" {
		vocab[6] = vocab[5]
	}
	tok, err := json.Marshal(map[string]any{
		"version": "1.0", "added_tokens": added,
		"pre_tokenizer": map[string]any{"type": "BertPreTokenizer"},
		"normalizer":    map[string]any{"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "lowercase": true},
		"model":         map[string]any{"type": "WordPiece", "vocab": vocab, "unk_token": "[UNK]", "max_input_chars_per_word": 100, "continuing_subword_prefix": "##"},
	})
	if err != nil {
		t.Fatal(err)
	}
	files := map[string][]byte{
		"tokens.json": tok, "codes.bin": {0, 0, 0, 0, 0, 0xaa, 0xff},
		"scales.f16": {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3c, 0, 0x38},
	}
	switch change {
	case "length":
		files["codes.bin"] = []byte{0}
	case "nonfinite":
		files["scales.f16"][1] = 0x7c
	case "negative":
		files["scales.f16"][1] = 0xbc
	}
	schema, width := "eos.compact.wordpiece.odd.v1", 8
	if ordered {
		schema, width = "eos.compact.wordpiece.order.v1", 512
		files["codes.bin"] = make([]byte, len(vocab)*64)
		files["scales.f16"] = make([]byte, len(vocab)*2)
		files["pool.bin"] = make([]byte, 36)
		for i := 5; i < len(vocab); i++ {
			files["scales.f16"][i*2+1] = 0x38
		}
		files["codes.bin"][5*64] = 0xaa
		files["codes.bin"][6*64] = 0x77
		for i, v := range []float32{.2, .8, 64, 48, .1, .3, .4, .2, 0} {
			binary.LittleEndian.PutUint32(files["pool.bin"][4*i:], math.Float32bits(v))
		}
	}
	sums := map[string]string{}
	for name, data := range files {
		sums[name] = fmt.Sprintf("%x", sha256.Sum256(data))
	}
	files["meta.json"], err = json.Marshal(map[string]any{
		"schema": schema, "bits": 1, "width": width, "vocab": len(vocab), "sha256": sums,
	})
	if err != nil {
		t.Fatal(err)
	}
	if !ordered {
		files["__main__.py"] = []byte("raise AssertionError()")
	}
	if change == "bad-order-digest" {
		files["pool.bin"][1] ^= 1
	}
	if change == "checksum" {
		files["codes.bin"][1] = 1
	}
	if change == "unexpected" {
		files["other"] = []byte("x")
	}
	var buf bytes.Buffer
	z := zip.NewWriter(&buf)
	for name, data := range files {
		if change == "duplicate" && name == "__main__.py" {
			name = "codes.bin"
		}
		w, err := z.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write(data); err != nil {
			t.Fatal(err)
		}
	}
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestOpenEmbedderOrderedOmni(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ordered.omni")
	if err := os.WriteFile(path, tinyOmniArchive(t, "ordered"), 0600); err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	m, err := OpenEmbedder(ctx, path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	se, err := LoadStaticTextEncoder(path, 512)
	if err != nil {
		t.Fatal(err)
	}
	if m.Identity().Pooling != "order" || se.Config().Pooling != "order" {
		t.Fatal("incorrect pooling identity")
	}
	got, err := m.EmbedBatch(ctx, EmbeddingRoleQuery, []string{"abc def", "def abc"})
	if err != nil || slices.Equal(got[0], got[1]) {
		t.Fatal("word order was lost", err)
	}
	ref, err := se.EmbedText("abc def")
	if err != nil || !slices.Equal(ref, got[0]) {
		t.Fatal("inconsistent packed adapters")
	}
	if _, err := openOmniAdapter(tinyOmniArchive(t, "bad-order-digest"), openEmbedderConfig{}, 1); err == nil {
		t.Fatal("accepted corrupted coefficients")
	}
}

func TestOpenEmbedderOmni(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny.pyz")
	data := tinyOmniArchive(t, "")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	m, err := OpenEmbedder(ctx, path, WithBatchSize(1), WithOutputDim(8))
	if err != nil {
		t.Fatal(err)
	}
	id := m.Identity()
	if id.Kind != EmbedderKindOmni || id.PackageSHA256 != sha256BytesHex(data) || m.Dim() != 8 || id.EmbeddingSpaceID == "" {
		t.Fatalf("wrong identity: %#v", id)
	}
	actual, err := m.EmbedBatch(ctx, EmbeddingRoleQuery, []string{"abc def", "unknown", "ABC DEF"})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(actual[0][0])+0.5/math.Sqrt(10)) > 1e-6 || math.Abs(float64(actual[0][1])-1.5/math.Sqrt(10)) > 1e-6 ||
		!slices.Equal(actual[0], actual[2]) || !slices.Equal(actual[1], make([]float32, 8)) {
		t.Fatalf("got %v", actual)
	}
	if _, err = m.Embed(ctx, "bad", "abc"); err == nil {
		t.Fatal("invalid role accepted")
	}
	done, cancel := context.WithCancel(ctx)
	cancel()
	if _, err = m.Embed(done, "", "abc"); err != context.Canceled {
		t.Fatalf("cancellation: %v", err)
	}
	if err = m.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err = m.Embed(ctx, "", "x"); err == nil {
		t.Fatal("closed model accepted a request")
	}
	for _, opt := range []OpenEmbedderOption{WithOutputDim(4), WithLoRAAdapters("file"), WithMaxLength(11)} {
		if _, err = OpenEmbedder(ctx, path, opt); err == nil {
			t.Fatal("unsupported option")
		}
	}
	for _, change := range []string{"vocab", "length", "nonfinite", "negative", "checksum", "unexpected", "duplicate"} {
		if _, err := openOmniAdapter(tinyOmniArchive(t, change), openEmbedderConfig{}, 1); err == nil {
			t.Errorf("accepted malformed %s", change)
		}
	}
}

func TestStaticOmniRetrieval(t *testing.T) {
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "qrels"), 0700); err != nil {
		t.Fatal(err)
	}
	for name, data := range map[string][]byte{
		"tiny.pyz":       tinyOmniArchive(t, ""),
		"corpus.jsonl":   []byte("{\"_id\":\"d1\",\"text\":\"abc\"}\n{\"_id\":\"d2\",\"text\":\"def\"}\n"),
		"queries.jsonl":  []byte("{\"_id\":\"q1\",\"text\":\"DEF\"}\n"),
		"qrels/test.tsv": []byte("query-id\tcorpus-id\tscore\nq1\td2\t1\n"),
	} {
		if err := os.WriteFile(filepath.Join(root, name), data, 0600); err != nil {
			t.Fatal(err)
		}
	}
	path := filepath.Join(root, "tiny.pyz")
	for _, d := range []int{-1, 4, 16} {
		if _, err := LoadStaticTextEncoder(path, d); err == nil {
			t.Fatalf("accepted invalid width %d", d)
		}
	}
	encoder, err := LoadStaticTextEncoder(path, 8)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(encoder.Tokenize("ABC def"), []int32{5, 6}) || encoder.Config().VocabSize != 7 {
		t.Fatal("wrong tokenizer or metadata")
	}
	v, err := encoder.EmbedText("abc")
	if err != nil || len(v) != 8 || math.Abs(float64(v[0]*v[0])-.125) > 1e-6 {
		t.Fatalf("bad embedding %v %v", v, err)
	}
	cfg := StaticRetrievalEvalConfig{DatasetName: "fixture", DatasetDir: root, Split: "test", BatchSize: 1, TopK: 2}
	report, err := EvaluateStaticArtifactRetrieval(nil, path, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if report.OutputDim != 8 || report.WeightDType != "q1" || report.Dense.NDCGAt10 != 1 || report.Queries != 1 || report.Documents != 2 {
		t.Fatalf("unexpected score %+v", report)
	}
	cfg.OutputDim = 3
	if _, err = EvaluateStaticArtifactRetrieval(nil, path, cfg); err == nil {
		t.Fatal("evaluation accepted a prefix")
	}
	if _, err = EvaluateStaticEmbedderRetrieval(nil, nil, cfg); err == nil {
		t.Fatal("accepted a missing static model")
	}
}
