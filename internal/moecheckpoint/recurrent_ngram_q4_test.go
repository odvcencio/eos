package moecheckpoint

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	eos "m31labs.dev/eos/runtime"
)

func makeSyntheticBF16Rows(rows, cols int, seed uint64) []byte {
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	raw := make([]byte, rows*cols*2)
	for r := range rows {
		for c := range cols {
			var v float32
			if r == 0 {
				v = 0 // all-zero row edge case
			} else if r == 1 {
				v = -0.375 // constant row edge case
			} else {
				v = float32(rng.NormFloat64() * 0.18)
			}
			binary.LittleEndian.PutUint16(raw[(r*cols+c)*2:], float32ToBF16(v))
		}
	}
	return raw
}

func cosineBF16(a, b []byte) float64 {
	var dot, n1, n2 float64
	for i := 0; i < len(a); i += 2 {
		va := float64(bf16ToFloat32(binary.LittleEndian.Uint16(a[i:])))
		vb := float64(bf16ToFloat32(binary.LittleEndian.Uint16(b[i:])))
		dot += va * vb
		n1 += va * va
		n2 += vb * vb
	}
	if n1 == 0 && n2 == 0 {
		return 1
	}
	if n1 == 0 || n2 == 0 {
		return 0
	}
	return dot / (math.Sqrt(n1) * math.Sqrt(n2))
}

func TestQ4NGramRowPackUnpackFidelity(t *testing.T) {
	const rows, cols = 128, 128
	raw := makeSyntheticBF16Rows(rows, cols, 42)
	rowBytes := int(q4RowBytes(cols))
	if rowBytes != 72 {
		t.Fatalf("q4RowBytes(128) = %d, want 72", rowBytes)
	}
	packed := make([]byte, rowBytes)
	unpacked := make([]byte, cols*2)
	var cosSum float64
	for r := range rows {
		src := raw[r*cols*2 : (r+1)*cols*2]
		packBF16RowToQ4(packed, src)
		unpackQ4RowToBF16(unpacked, packed)
		if r == 0 || r == 1 {
			if !bytes.Equal(unpacked, src) {
				t.Fatalf("constant/zero row %d did not round-trip bit-exact", r)
			}
		}
		cos := cosineBF16(src, unpacked)
		if cos < 0.990 {
			t.Fatalf("row %d cosine = %.6f < 0.990", r, cos)
		}
		cosSum += cos
	}
	meanCos := cosSum / rows
	if meanCos < 0.995 {
		t.Fatalf("mean cosine = %.6f < 0.995", meanCos)
	}
}

func TestQ4NGramStreamPrepareReadLocalBatchAndCompact(t *testing.T) {
	const (
		shardFile = "ngram.safetensors"
		name0     = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
		name1     = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight"
		rows      = 64
		cols      = 128
		shardSize = rows * cols * 2
	)
	raw0 := makeSyntheticBF16Rows(rows, cols, 101)
	raw1 := makeSyntheticBF16Rows(rows, cols, 202)
	payload := append(append([]byte(nil), raw0...), raw1...)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var start, end int64
		if _, err := fmt.Sscanf(r.Header.Get("Range"), "bytes=%d-%d", &start, &end); err != nil {
			http.Error(w, "bad range", http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, end, len(payload)))
		w.WriteHeader(http.StatusPartialContent)
		_, _ = w.Write(payload[start : end+1])
	}))
	defer server.Close()

	dir := t.TempDir()
	// Pre-populate tokenizer.json so pendingPrepare does not need HF.
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), []byte(`{"version":"1.0","model":{"type":"BPE","vocab":{"a":0},"merges":[]}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	// Persist local safetensors header metadata so readSpan(..., localOnly=true) works offline.
	headerJSON := fmt.Sprintf(`{%q:{"dtype":"BF16","shape":[%d,%d],"data_offsets":[0,%d]},%q:{"dtype":"BF16","shape":[%d,%d],"data_offsets":[%d,%d]}}`,
		name0, rows, cols, shardSize, name1, rows, cols, shardSize, 2*shardSize)
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(headerJSON)))
	if err := os.WriteFile(filepath.Join(dir, shardFile+".len"), lenBuf[:], 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, shardFile+".header.json"), []byte(headerJSON), 0o600); err != nil {
		t.Fatal(err)
	}

	baseOffset := int64(8 + len(headerJSON))
	// Prepend dummy header bytes so HTTP offsets align with readSpan's header.base.
	fullShard := append(make([]byte, baseOffset), payload...)
	payload = fullShard

	s := &RecurrentSource{
		Dir:     dir,
		ctx:     context.Background(),
		baseURL: server.URL + "/",
		client:  server.Client(),
		headers: make(map[string]recurrentShardHeader),
		index: eos.SafeTensorsIndex{WeightMap: map[string]string{
			name0: shardFile,
			name1: shardFile,
		}},
	}

	opts := RecurrentPrepareOptions{NGramOnDisk: true, NGramFormat: NGramFormatQ4, DenseOnly: true, StreamRanges: true}
	plan, err := s.PlanPrepare(opts)
	if err != nil {
		t.Fatalf("PlanPrepare: %v", err)
	}
	wantRetained := int64(2 * rows * q4RowBytes(cols))
	if plan.RetainedBytes != wantRetained || plan.PeakStagingBytes != 0 {
		t.Fatalf("plan = %+v, want RetainedBytes=%d PeakStagingBytes=0", plan, wantRetained)
	}
	if err := s.Prepare(opts); err != nil {
		t.Fatalf("Prepare q4: %v", err)
	}
	if !s.NGramTablesPrepared() {
		t.Fatal("NGramTablesPrepared() = false after q4 prepare")
	}
	if mode := s.NGramStorageMode(); mode != NGramFormatQ4 {
		t.Fatalf("NGramStorageMode() = %q, want %q", mode, NGramFormatQ4)
	}

	// Verify ReadLocal and ReadLocalBatch match exactly and preserve high cosine fidelity.
	reqs := []eos.RecurrentMoETensorRow{
		{Tensor: name0, Index: 0},
		{Tensor: name0, Index: 7},
		{Tensor: name1, Index: 13},
		{Tensor: name1, Index: 63},
	}
	batch, err := s.ReadLocalBatch(reqs)
	if err != nil {
		t.Fatalf("ReadLocalBatch: %v", err)
	}
	for i, req := range reqs {
		idx := req.Index
		single, err := s.ReadLocal(req.Tensor, &idx)
		if err != nil {
			t.Fatalf("ReadLocal(%d): %v", i, err)
		}
		if !bytes.Equal(batch[i].Bytes, single.Bytes) || batch[i].ByteLength != cols*2 || batch[i].DType != "BF16" {
			t.Fatalf("row %d batch/single mismatch: len=%d/%d dtype=%s", i, len(batch[i].Bytes), len(single.Bytes), batch[i].DType)
		}
		srcShard := raw0
		if req.Tensor == name1 {
			srcShard = raw1
		}
		ref := srcShard[req.Index*cols*2 : (req.Index+1)*cols*2]
		if cos := cosineBF16(ref, batch[i].Bytes); cos < 0.990 {
			t.Fatalf("row %d cosine = %.6f < 0.990", i, cos)
		}
	}

	// Also test CompactNGramQ4 from a BF16 source directory into outDir and in-place with removeBF16.
	bfDir := t.TempDir()
	_ = os.WriteFile(filepath.Join(bfDir, shardFile+".len"), lenBuf[:], 0o600)
	_ = os.WriteFile(filepath.Join(bfDir, shardFile+".header.json"), []byte(headerJSON), 0o600)
	bfSource := &RecurrentSource{
		Dir:     bfDir,
		ctx:     context.Background(),
		headers: make(map[string]recurrentShardHeader),
		index:   s.index,
	}
	if err := os.WriteFile(bfSource.tensorPath(name0), raw0, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(bfSource.tensorPath(name1), raw1, 0o600); err != nil {
		t.Fatal(err)
	}
	if mode := bfSource.NGramStorageMode(); mode != NGramFormatBF16 {
		t.Fatalf("BF16 source mode = %q, want bf16", mode)
	}
	outDir := t.TempDir()
	rep, err := bfSource.CompactNGramQ4(outDir, true, nil) // removeBF16 must be ignored when outDir != ""
	if err != nil {
		t.Fatalf("CompactNGramQ4(outDir): %v", err)
	}
	if rep.Compacted != 2 || rep.RemovedBF16 || rep.AfterBytes != wantRetained || rep.BeforeBytes != 2*shardSize {
		t.Fatalf("unexpected outDir report: %+v", rep)
	}
	if !recurrentSameSize(bfSource.tensorPath(name0), shardSize) {
		t.Fatal("source BF16 shard was unexpectedly deleted when outDir != empty")
	}

	repInPlace, err := bfSource.CompactNGramQ4("", true, nil)
	if err != nil {
		t.Fatalf("CompactNGramQ4(in-place): %v", err)
	}
	if repInPlace.Compacted != 2 || !repInPlace.RemovedBF16 {
		t.Fatalf("unexpected in-place report: %+v", repInPlace)
	}
	if _, err := os.Stat(bfSource.tensorPath(name0)); !os.IsNotExist(err) {
		t.Fatalf("expected source BF16 shard removed, stat err=%v", err)
	}
	if !bfSource.NGramTablesPrepared() || bfSource.NGramStorageMode() != NGramFormatQ4 {
		t.Fatalf("in-place compacted source mode=%q prepared=%v", bfSource.NGramStorageMode(), bfSource.NGramTablesPrepared())
	}
}
