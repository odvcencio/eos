package moecheckpoint

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	eos "m31labs.dev/eos/runtime"
)

func TestReadLocalBatchMatchesReadLocal(t *testing.T) {
	dir := t.TempDir()
	const shard = "model-00001-of-00001.safetensors"
	const nameA = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
	const nameB = "model.language_model.embed_tokens.weight"

	headerObj := map[string]any{
		nameA: map[string]any{"dtype": "BF16", "shape": []int64{16, 8}, "data_offsets": []int64{0, 256}},
		nameB: map[string]any{"dtype": "BF16", "shape": []int64{8, 16}, "data_offsets": []int64{256, 512}},
	}
	headerBytes, err := json.Marshal(headerObj)
	if err != nil {
		t.Fatal(err)
	}
	var hdrLen [8]byte
	binary.LittleEndian.PutUint64(hdrLen[:], uint64(len(headerBytes)))
	if err := os.WriteFile(filepath.Join(dir, shard+".len"), hdrLen[:], 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, shard+".header.json"), headerBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	s := &RecurrentSource{
		Dir: dir,
		index: eos.SafeTensorsIndex{
			WeightMap: map[string]string{nameA: shard, nameB: shard},
		},
		headers: make(map[string]recurrentShardHeader),
	}

	dataA := make([]byte, 256)
	for i := range dataA {
		dataA[i] = byte((i*37 + 11) & 0xff)
	}
	dataB := make([]byte, 256)
	for i := range dataB {
		dataB[i] = byte((i*53 + 7) & 0xff)
	}
	if err := os.WriteFile(s.tensorPath(nameA), dataA, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(s.tensorPath(nameB), dataB, 0o644); err != nil {
		t.Fatal(err)
	}

	rows := []eos.RecurrentMoETensorRow{
		{Tensor: nameA, Index: 0},
		{Tensor: nameA, Index: 15},
		{Tensor: nameB, Index: 3},
		{Tensor: nameA, Index: 7},
		{Tensor: nameB, Index: 0},
		{Tensor: nameB, Index: 7},
	}
	got, err := s.ReadLocalBatch(rows)
	if err != nil {
		t.Fatalf("ReadLocalBatch: %v", err)
	}
	if len(got) != len(rows) {
		t.Fatalf("got %d rows, want %d", len(got), len(rows))
	}
	for i, row := range rows {
		idx := row.Index
		want, err := s.ReadLocal(row.Tensor, &idx)
		if err != nil {
			t.Fatalf("ReadLocal(%d): %v", i, err)
		}
		if got[i].Name != want.Name || got[i].DType != want.DType || got[i].ByteLength != want.ByteLength || !bytes.Equal(got[i].Bytes, want.Bytes) {
			t.Fatalf("row %d mismatch: got %x want %x", i, got[i].Bytes, want.Bytes)
		}
	}
}
