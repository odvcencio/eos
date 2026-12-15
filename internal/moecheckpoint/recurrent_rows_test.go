package moecheckpoint

import (
	"context"
	"encoding/binary"
	"errors"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"

	eos "m31labs.dev/eos/runtime"
)

func TestPreparedNGramTablesUseLocalHeaderFiles(t *testing.T) {
	const name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
	const shard = "weights.safetensors"
	s := RecurrentSource{
		Dir: t.TempDir(), ctx: context.Background(), headers: make(map[string]recurrentShardHeader),
		index: eos.SafeTensorsIndex{WeightMap: map[string]string{name: shard}},
	}
	if s.NGramTablesPrepared() {
		t.Fatal("unprepared table reported ready")
	}
	header := []byte(`{"` + name + `":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}`)
	length := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
	for path, payload := range map[string][]byte{
		filepath.Join(s.Dir, shard+".len"):         length,
		filepath.Join(s.Dir, shard+".header.json"): header,
		s.tensorPath(name):                         []byte("row0row1"),
	} {
		if err := os.WriteFile(path, payload, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if !s.NGramTablesPrepared() {
		t.Fatal("prepared table reported missing")
	}
	index := int64(1)
	row, err := s.ReadLocal(name, &index)
	if err != nil || string(row.Bytes) != "row1" {
		t.Fatalf("local row = %q, %v", row.Bytes, err)
	}
}

func TestPrefetchRowsUsesReadCacheAndDiscardsGaps(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		if r.Header.Get("Range") != "bytes=3-14" {
			t.Errorf("unexpected range %q", r.Header.Get("Range"))
		}
		w.Header().Set("Content-Range", "bytes 3-14/15")
		w.WriteHeader(http.StatusPartialContent)
		_, _ = w.Write([]byte("row0skiprow2"))
	}))
	defer server.Close()
	const file = "weights.safetensors"
	s := RecurrentSource{
		Dir: t.TempDir(), baseURL: server.URL + "/", ctx: context.Background(), client: server.Client(),
		index: eos.SafeTensorsIndex{WeightMap: map[string]string{"weight": file}},
		headers: map[string]recurrentShardHeader{
			file: {base: 3, tensors: map[string]eos.SafeTensorInfo{
				"weight": {DType: "BF16", Shape: []int64{3, 2}, DataOffsets: [2]int64{0, 12}},
			}},
		},
	}
	if err := s.PrefetchRows([]RowRequest{{Tensor: "weight", Index: 2}, {Tensor: "weight", Index: 0}}, 4, 2, nil); err != nil {
		t.Fatal(err)
	}
	for row, want := range map[int64]string{0: "row0", 2: "row2"} {
		data, err := s.ReadLocal("weight", &row)
		if err != nil || string(data.Bytes) != want {
			t.Fatalf("row %d got %q, %v", row, data.Bytes, err)
		}
	}
	missing := int64(1)
	if _, err := s.ReadLocal("weight", &missing); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("missing row returned %v, want a cache miss", err)
	}
	if recurrentSameSize(s.slicePath(file, 7, 4), 4) || s.DownloadedBytes() != 12 || calls.Load() != 1 {
		t.Fatalf("unexpected cache or downloads: %d bytes in %d calls", s.DownloadedBytes(), calls.Load())
	}
}
