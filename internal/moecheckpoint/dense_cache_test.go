package moecheckpoint

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"testing"

	eos "m31labs.dev/eos/runtime"
)

func TestDenseQ4CachePrepareRoundTrip(t *testing.T) {
	const hidden = 128
	dir := t.TempDir()
	qVals := make([]float32, 4*hidden)
	for i := range qVals {
		qVals[i] = RoundBF16(float32(i%17)*0.25 - float32(i%5))
	}
	lmVals := make([]float32, 2*hidden)
	for i := range lmVals {
		lmVals[i] = RoundBF16(float32(i%13)*0.5 - 1)
	}
	oVals := make([]float32, 2*hidden)
	for i := range oVals {
		oVals[i] = float32((i%9)-4) * 0.125
	}
	tensors := map[string]testTensor{
		"model.llm.embed_tokens.weight":              {dtype: "BF16", shape: []int64{2, hidden}, data: encodeBF16Values(make([]float32, 2*hidden))},
		"model.llm.layers.0.self_attn.q_proj.weight": {dtype: "BF16", shape: []int64{4, hidden}, data: encodeBF16Values(qVals)},
		"model.llm.layers.0.self_attn.o_proj.weight": {dtype: "F32", shape: []int64{2, hidden}, data: encodeF32Values(oVals)},
		"model.llm.lm_head.weight":                   {dtype: "BF16", shape: []int64{2, hidden}, data: encodeBF16Values(lmVals)},
		"model.llm.layers.0.input_layernorm.weight":  {dtype: "BF16", shape: []int64{hidden}, data: encodeBF16Values(make([]float32, hidden))},
		"model.llm.narrow.weight":                    {dtype: "BF16", shape: []int64{2, 32}, data: encodeBF16Values(make([]float32, 2*32))},
	}
	writeTestSafetensors(t, dir, tensors)
	config := "{\"model_type\":\"looped_moe_text\",\"vocab_size\":256,\"hidden_size\":128,\"num_hidden_layers\":1,\"num_experts\":2,\"expert_intermediate_size\":128,\"intermediate_size\":128,\"loop_num_passes\":2}"
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(config), 0o644); err != nil {
		t.Fatal(err)
	}
	src, err := OpenLocal(context.Background(), dir)
	if err != nil {
		t.Fatal(err)
	}
	if src.HasDenseQ4Cache() {
		t.Fatal("dense cache exists before prepare")
	}
	if _, _, ok, err := src.DenseQ4Matrix("model.llm.layers.0.self_attn.q_proj.weight", 4, hidden); err != nil || ok {
		t.Fatalf("dense cache hit before prepare: ok=%v err=%v", ok, err)
	}
	if err := src.Prepare(PrepareOptions{DenseOnly: true}); err != nil {
		t.Fatal(err)
	}
	if !src.HasDenseQ4Cache() {
		t.Fatal("dense cache missing after prepare")
	}
	for _, name := range []string{"dense-cache.json", "dense-weights.q4g64"} {
		if _, err := os.Stat(filepath.Join(dir, name)); err != nil {
			t.Fatalf("dense cache file %s: %v", name, err)
		}
	}
	check := func(name string, rows, cols int, vals []float32) {
		t.Helper()
		q4, scales, ok, err := src.DenseQ4Matrix(name, rows, cols)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if !ok {
			t.Fatalf("%s: not in dense cache", name)
		}
		want, err := eos.QuantizeLinearWeight(rows, cols, vals, eos.WeightFormatQ4, eos.DefaultQ4GroupSize)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(q4, want.Q4) {
			t.Fatalf("%s q4 mismatch: got %d bytes, want %d", name, len(q4), len(want.Q4))
		}
		if !slices.Equal(scales, want.Scales) {
			t.Fatalf("%s scales mismatch: got %v, want %v", name, scales, want.Scales)
		}
	}
	check("model.llm.layers.0.self_attn.q_proj.weight", 4, hidden, qVals)
	check("model.llm.layers.0.self_attn.o_proj.weight", 2, hidden, oVals)
	check("model.llm.lm_head.weight", 2, hidden, lmVals)
	for _, tc := range []struct {
		name string
		rows int
		cols int
	}{
		{"model.llm.embed_tokens.weight", 2, hidden},
		{"model.llm.layers.0.input_layernorm.weight", 1, hidden},
		{"model.llm.narrow.weight", 2, 32},
		{"model.llm.missing.weight", 2, hidden},
		{"model.llm.lm_head.weight", 999, hidden},
	} {
		if _, _, ok, err := src.DenseQ4Matrix(tc.name, tc.rows, tc.cols); err != nil || ok {
			t.Fatalf("unexpected dense cache hit for %s [%d %d]: ok=%v err=%v", tc.name, tc.rows, tc.cols, ok, err)
		}
	}
}

func TestDetectSourceClassLocalAndRemote(t *testing.T) {
	config := "{\"model_type\":\"looped_moe_text\",\"vocab_size\":256,\"hidden_size\":128,\"num_hidden_layers\":1,\"num_experts\":2,\"expert_intermediate_size\":128,\"loop_num_passes\":2}"
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(config), 0o644); err != nil {
		t.Fatal(err)
	}
	class, err := DetectSourceClass(context.Background(), OpenOptions{Local: true, Dir: dir})
	if err != nil {
		t.Fatal(err)
	}
	if class != eos.InferenceClassLoopedHybridMoE {
		t.Fatalf("local class = %q, want %q", class, eos.InferenceClassLoopedHybridMoE)
	}
	class, err = DetectSourceClass(context.Background(), OpenOptions{Dir: dir})
	if err != nil {
		t.Fatal(err)
	}
	if class != eos.InferenceClassLoopedHybridMoE {
		t.Fatalf("dir class = %q, want %q", class, eos.InferenceClassLoopedHybridMoE)
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/config.json" {
			http.NotFound(w, r)
			return
		}
		_, _ = w.Write([]byte(config))
	}))
	defer server.Close()
	remoteDir := t.TempDir()
	class, err = DetectSourceClass(context.Background(), OpenOptions{Model: "test/repo", BaseURL: server.URL + "/", Dir: remoteDir})
	if err != nil {
		t.Fatal(err)
	}
	if class != eos.InferenceClassLoopedHybridMoE {
		t.Fatalf("remote class = %q, want %q", class, eos.InferenceClassLoopedHybridMoE)
	}
	if _, err := os.Stat(filepath.Join(remoteDir, "config.json")); err != nil {
		t.Fatalf("remote config was not fetched: %v", err)
	}
}

func TestOpenLocalPreparedStreamRangesWithoutSafetensors(t *testing.T) {
	const hidden = 128
	const rows = 4
	const name = "model.llm.layers.0.self_attn.q_proj.weight"
	const shard = "model-00001-of-00001.safetensors"
	dir := t.TempDir()
	vals := make([]float32, rows*hidden)
	for i := range vals {
		vals[i] = RoundBF16(float32(i%17)*0.25 - float32(i%5))
	}
	qw, err := eos.QuantizeLinearWeight(rows, hidden, vals, eos.WeightFormatQ4, eos.DefaultQ4GroupSize)
	if err != nil {
		t.Fatal(err)
	}
	var dense bytes.Buffer
	dense.Write(qw.Q4)
	var scaleBuf [4]byte
	for _, scale := range qw.Scales {
		binary.LittleEndian.PutUint32(scaleBuf[:], math.Float32bits(scale))
		if _, err := dense.Write(scaleBuf[:]); err != nil {
			t.Fatal(err)
		}
	}
	entry := denseCacheEntry{Rows: rows, Cols: hidden, Offset: 0, Q4Bytes: int64(len(qw.Q4)), ScaleBytes: int64(len(qw.Scales)) * 4}
	manifest := denseCacheManifest{
		Version:     denseCacheVersion,
		QuantFormat: string(eos.WeightFormatQ4),
		GroupSize:   eos.DefaultQ4GroupSize,
		Entries:     map[string]denseCacheEntry{name: entry},
	}
	manifestRaw, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	manifestRaw = append(manifestRaw, '\n')
	if err := os.WriteFile(filepath.Join(dir, "dense-cache.json"), manifestRaw, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "dense-weights.q4g64"), dense.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	tensors := map[string]testTensor{
		name: {dtype: "BF16", shape: []int64{rows, hidden}, data: encodeBF16Values(vals)},
	}
	fileBytes := buildTestSafetensors(t, tensors)
	if len(fileBytes) < 8 {
		t.Fatal("short safetensors fixture")
	}
	headerLen := binary.LittleEndian.Uint64(fileBytes[:8])
	if headerLen == 0 || int64(len(fileBytes)) < 8+int64(headerLen) {
		t.Fatalf("invalid header length %d", headerLen)
	}
	headerJSON := fileBytes[8 : 8+headerLen]
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], headerLen)
	if err := os.WriteFile(filepath.Join(dir, shard+".len"), lenBuf[:], 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, shard+".header.json"), headerJSON, 0o644); err != nil {
		t.Fatal(err)
	}
	config := "{\"model_type\":\"looped_moe_text\",\"vocab_size\":256,\"hidden_size\":128,\"num_hidden_layers\":1,\"num_experts\":2,\"expert_intermediate_size\":128,\"intermediate_size\":128,\"loop_num_passes\":2}"
	for filename, content := range map[string]string{
		"config.json":    config,
		"source.json":    `{"model":"test/model","revision":"main","base_url":"https://example.invalid/"}`,
		"tokenizer.json": `{}`,
	} {
		if err := os.WriteFile(filepath.Join(dir, filename), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := os.Stat(filepath.Join(dir, shard)); !os.IsNotExist(err) {
		t.Fatalf("raw shard unexpectedly present: err=%v", err)
	}
	if !hasLocalCheckpoint(dir) {
		t.Fatal("prepared cache not detected as local checkpoint")
	}
	src, err := OpenLocal(context.Background(), dir)
	if err != nil {
		t.Fatal(err)
	}
	if !src.HasDenseQ4Cache() {
		t.Fatal("dense cache missing")
	}
	q4, scales, ok, err := src.DenseQ4Matrix(name, rows, hidden)
	if err != nil {
		t.Fatal(err)
	}
	if !ok {
		t.Fatal("dense matrix not found in cache")
	}
	if !bytes.Equal(q4, qw.Q4) {
		t.Fatalf("q4 mismatch: got %d bytes, want %d", len(q4), len(qw.Q4))
	}
	if !slices.Equal(scales, qw.Scales) {
		t.Fatalf("scales mismatch: got %v, want %v", scales, qw.Scales)
	}
	class, err := DetectSourceClass(context.Background(), OpenOptions{Dir: dir, Local: true})
	if err != nil {
		t.Fatal(err)
	}
	if class != eos.InferenceClassLoopedHybridMoE {
		t.Fatalf("class = %q, want %q", class, eos.InferenceClassLoopedHybridMoE)
	}
}
