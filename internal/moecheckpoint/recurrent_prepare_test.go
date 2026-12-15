package moecheckpoint

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"testing"
	"time"

	eos "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
)

func TestStreamPrepareWritesDenseAndTQ3WithoutStaging(t *testing.T) {
	const file = "weights.safetensors"
	const start = 24 << 30
	const rows, cols, experts = 128, 128, 2
	const expertBytes = rows * cols * 2
	const bankOffset = start + 6
	const size = experts*expertBytes + 6
	const end = start + size
	payload := make([]byte, size)
	copy(payload, "headxx")
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Range") != fmt.Sprintf("bytes=%d-%d", start, end-1) {
			t.Errorf("unexpected range %q", r.Header.Get("Range"))
		}
		w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, end-1, end))
		w.WriteHeader(http.StatusPartialContent)
		_, _ = w.Write(payload)
	}))
	defer server.Close()
	s := RecurrentSource{Dir: t.TempDir(), Config: eos.RecurrentMoETextConfig{HiddenSize: rows, ExpertWidth: cols, NumExperts: experts},
		ctx: context.Background(), baseURL: server.URL + "/", client: server.Client()}
	bank := s.packedBank(0, true, backend.ExpertTQ3)
	tensors := []prepareTensor{
		{recurrentTensorSpan: recurrentTensorSpan{name: "dense", shard: file, offset: start, size: 4}},
		{recurrentTensorSpan: recurrentTensorSpan{name: "bank", shard: file, dtype: "BF16", shape: []int64{experts, rows, cols},
			offset: bankOffset, size: experts * expertBytes}, banks: []recurrentExpertBank{bank}},
	}
	if err := s.streamPrepareRange(tensors, end); err != nil {
		t.Fatal(err)
	}
	dense, err := os.ReadFile(s.tensorPath("dense"))
	if err != nil || string(dense) != "head" {
		t.Fatalf("dense data = %q, %v", dense, err)
	}
	page, err := eos.PackRecurrentMoEExpertWeights(eos.SafeTensorData{DType: "BF16", Shape: []int64{rows, cols},
		ByteLength: expertBytes, Bytes: payload[6 : 6+expertBytes]}, rows, cols, backend.ExpertTQ3)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(bank.path)
	if err != nil || !bytes.Equal(raw, bytes.Repeat(page, experts)) {
		t.Fatalf("packed bank has %d bytes, %v", len(raw), err)
	}
	files, err := os.ReadDir(s.Dir)
	if err != nil || len(files) != 2 || s.DownloadedBytes() != size {
		t.Fatalf("unexpected streamed files or byte count: %v, %v, %d", files, err, s.DownloadedBytes())
	}
}

func TestHubRateLimitDelayUsesResetHeaders(t *testing.T) {
	now := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	h := make(http.Header)
	h.Set("RateLimit", `"resolvers";r=0;t=42`)
	h.Set("Retry-After", "20")
	if delay := recurrentHubRetryDelay(h, now); delay != 42*time.Second {
		t.Fatalf("delay = %s, want 42s", delay)
	}
	h.Set("Retry-After", now.Add(time.Minute).Format(http.TimeFormat))
	if delay := recurrentHubRetryDelay(h, now); delay != time.Minute {
		t.Fatalf("delay = %s, want 1m", delay)
	}
	if delay := recurrentHubRetryDelay(nil, now); delay != 5*time.Minute {
		t.Fatalf("delay = %s, want the default five-minute window", delay)
	}
}

func TestTensorSpansInLargeShards(t *testing.T) {
	const file = "weights.safetensors"
	const start = 46 << 30
	const size = 1 << 20
	const base = 1024
	s := RecurrentSource{
		index: eos.SafeTensorsIndex{WeightMap: map[string]string{"weight": file}},
		headers: map[string]recurrentShardHeader{
			file: {base: base, tensors: map[string]eos.SafeTensorInfo{
				"weight": {DataOffsets: [2]int64{start, start + size}},
			}},
		},
	}
	span, err := s.span("weight")
	if err != nil {
		t.Fatal(err)
	}
	if span.offset != start+base || span.size != size {
		t.Fatalf("got range %+v", span)
	}
	for _, offsets := range [][2]int64{{start, start + (9 << 30)}, {math.MaxInt64 - size, math.MaxInt64}} {
		s.headers[file].tensors["weight"] = eos.SafeTensorInfo{DataOffsets: offsets}
		if _, err := s.span("weight"); err == nil {
			t.Fatalf("accepted invalid offsets %v", offsets)
		}
	}
}

func TestPrepareRangeEndBoundsMergedDownload(t *testing.T) {
	const start = 46 << 30
	const halfGiB = 512 << 20
	tensors := []prepareTensor{
		{recurrentTensorSpan: recurrentTensorSpan{shard: "weights", offset: start, size: halfGiB}},
		{recurrentTensorSpan: recurrentTensorSpan{shard: "weights", offset: start + halfGiB, size: halfGiB}},
		{recurrentTensorSpan: recurrentTensorSpan{shard: "weights", offset: start + 2*halfGiB, size: halfGiB}},
	}
	count, end := prepareRangeEnd(tensors)
	if count != 2 || end != start+2*halfGiB {
		t.Fatalf("got range covering %d tensors ending at %d", count, end)
	}
}

func TestPackedExpertsReturnOnlyRequestedPage(t *testing.T) {
	s := RecurrentSource{Dir: t.TempDir(), Config: eos.RecurrentMoETextConfig{NumLayers: 1, NumExperts: 3, HiddenSize: 64, ExpertWidth: 64}}
	for _, down := range []bool{false, true} {
		bank := s.bank(0, down)
		stride := backend.Q4PageMatrixBytes(bank.rows, bank.cols)
		raw := make([]byte, 0, stride*s.Config.NumExperts)
		for id := range s.Config.NumExperts {
			raw = append(raw, bytes.Repeat([]byte{byte(id + 1)}, stride)...)
		}
		if err := os.WriteFile(bank.path, raw, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	for _, tc := range []struct {
		name string
		load func() (eos.RecurrentMoEPackedExpertReader, int64, error)
	}{
		{"host", s.LoadPackedExperts}, {"disk", s.OpenPackedExpertsOnDisk},
	} {
		t.Run(tc.name, func(t *testing.T) {
			read, total, err := tc.load()
			if err != nil {
				t.Fatal(err)
			}
			page, err := read(0, 1)
			if err != nil {
				t.Fatal(err)
			}
			if want := int64(3 * (len(page.GateUp) + len(page.Down))); total != want {
				t.Fatalf("packed bytes = %d, want %d", total, want)
			}
			for _, raw := range [][]byte{page.GateUp, page.Down} {
				if !bytes.Equal(raw, bytes.Repeat([]byte{2}, len(raw))) {
					t.Fatal("wrong packed expert page")
				}
			}
			if _, err := read(0, 3); err == nil {
				t.Fatal("out of range expert request succeeded")
			}
		})
	}
}
