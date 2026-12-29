package moecheckpoint

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"sync"
	"syscall"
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

func newQ4ExpertTestSource(t *testing.T) *RecurrentSource {
	t.Helper()
	s := RecurrentSource{Dir: t.TempDir(), Config: eos.RecurrentMoETextConfig{NumLayers: 2, NumExperts: 3, HiddenSize: 128, ExpertWidth: 64}}
	gateSize := backend.Q4PageMatrixBytes(128, 128)
	downSize := backend.Q4PageMatrixBytes(128, 64)
	for layer := range s.Config.NumLayers {
		for bank, size := range []int{gateSize, downSize} {
			var raw []byte
			for id := range s.Config.NumExperts {
				raw = append(raw, bytes.Repeat([]byte{byte(10*layer + 3*bank + id + 1)}, size)...)
			}
			if err := os.WriteFile(s.bank(layer, bank == 1).path, raw, 0o600); err != nil {
				t.Fatal(err)
			}
		}
	}
	return &s
}

func TestReadQ4ExpertInto(t *testing.T) {
	s := newQ4ExpertTestSource(t)
	checkQ4ExpertReader(t, s, s.ReadQ4ExpertInto)
	s.Config.HiddenSize++
	gate := make([]byte, backend.Q4PageMatrixBytes(128, 128))
	down := make([]byte, backend.Q4PageMatrixBytes(128, 64))
	if err := s.ReadQ4ExpertInto(0, 0, gate, down); err == nil {
		t.Fatal("accepted misaligned Q4 dimensions")
	}
	if _, err := s.OpenQ4ExpertFiles(); err == nil {
		t.Fatal("opened files for misaligned Q4 dimensions")
	}
}

func TestQ4ExpertFilesReadInto(t *testing.T) {
	s := newQ4ExpertTestSource(t)
	files, err := s.OpenQ4ExpertFiles()
	if err != nil || files == nil {
		t.Fatalf("open Q4 expert files = %v, %v", files, err)
	}
	defer files.Close()
	checkQ4ExpertReader(t, s, files.ReadInto)
}

func checkQ4ExpertReader(t *testing.T, s *RecurrentSource, read func(int, int, []byte, []byte) error) {
	t.Helper()
	gateSize := backend.Q4PageMatrixBytes(128, 128)
	downSize := backend.Q4PageMatrixBytes(128, 64)
	var wg sync.WaitGroup
	for layer := range s.Config.NumLayers {
		for id := range s.Config.NumExperts {
			wg.Go(func() {
				buf := make([]byte, gateSize+downSize)
				if err := read(layer, id, buf[:gateSize], buf[gateSize:]); err != nil {
					t.Error(err)
					return
				}
				want := byte(10*layer + id + 1)
				if !bytes.Equal(buf[:gateSize], bytes.Repeat([]byte{want}, gateSize)) ||
					!bytes.Equal(buf[gateSize:], bytes.Repeat([]byte{want + 3}, downSize)) {
					t.Errorf("wrong expert page at layer %d expert %d", layer, id)
				}
			})
		}
	}
	wg.Wait()

	gate, down := make([]byte, gateSize), make([]byte, downSize)
	for _, tc := range []struct{ layer, id, gate, down int }{
		{-1, 0, gateSize, downSize}, {2, 0, gateSize, downSize},
		{0, -1, gateSize, downSize}, {0, 3, gateSize, downSize},
		{0, 0, gateSize - 1, downSize}, {0, 0, gateSize, downSize + 1},
	} {
		if err := read(tc.layer, tc.id, make([]byte, tc.gate), make([]byte, tc.down)); err == nil {
			t.Errorf("accepted invalid request %+v", tc)
		}
	}

	if err := os.Truncate(s.bank(1, true).path, int64(3*downSize-1)); err != nil {
		t.Fatal(err)
	}
	if err := read(1, 2, gate, down); !errors.Is(err, io.EOF) {
		t.Fatalf("truncated down page returned %v, want EOF", err)
	}
}

func TestQ4ExpertFilesLifetime(t *testing.T) {
	s := newQ4ExpertTestSource(t)
	b, err := s.OpenQ4ExpertFiles()
	if err != nil || b == nil {
		t.Fatalf("open Q4 expert files = %v, %v", b, err)
	}
	defer b.Close()
	gate, down := make([]byte, b.gateBytes), make([]byte, b.downBytes)
	s.Dir = t.TempDir()
	s.Config.NumExperts = 0
	if err := b.ReadInto(1, 2, gate, down); err != nil || gate[0] != 13 || down[0] != 16 {
		t.Fatalf("reader lost its original bank layout: %v", err)
	}
	if err := b.Close(); err != nil {
		t.Fatal(err)
	}
	if err := b.Close(); err != nil {
		t.Fatal(err)
	}
	if err := b.ReadInto(1, 2, gate, down); !errors.Is(err, os.ErrClosed) {
		t.Fatalf("read after close = %v", err)
	}
	for _, f := range b.files {
		if _, err := f.Stat(); !errors.Is(err, os.ErrClosed) {
			t.Fatalf("file %s left open: %v", f.Name(), err)
		}
	}
}

func TestOpenQ4ExpertFilesFallback(t *testing.T) {
	s := newQ4ExpertTestSource(t)
	for _, tc := range []struct {
		name     string
		fail     error
		fallback bool
	}{
		{"process-limit", syscall.EMFILE, true},
		{"system-limit", syscall.ENFILE, true},
		{"missing", os.ErrNotExist, false},
		{"wrong-size", nil, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var opened []*os.File
			files, err := s.openQ4ExpertFiles(func(path string) (*os.File, error) {
				if len(opened) == 3 {
					if tc.fail != nil {
						return nil, &os.PathError{Op: "open", Path: path, Err: tc.fail}
					}
					path = s.bank(1, false).path // gate size differs from down
				}
				f, err := os.Open(path)
				if err == nil {
					opened = append(opened, f)
				}
				return f, err
			})
			if files != nil || (err == nil) != tc.fallback || len(opened) < 3 {
				t.Fatalf("open got files=%v, err=%v, opened=%d", files, err, len(opened))
			}
			for _, f := range opened {
				if _, err := f.Stat(); !errors.Is(err, os.ErrClosed) {
					t.Fatalf("partial open leaked %s: %v", f.Name(), err)
				}
			}
		})
	}
	s.Config.NumLayers = maxOpenQ4Layers + 1
	if files, err := s.OpenQ4ExpertFiles(); files != nil || err != nil {
		t.Fatalf("oversize bank set: %v, %v", files, err)
	}
	s.Config.NumLayers = 2
	opened := 0
	files, err := s.openQ4ExpertFilesWithBudget(func(path string) (*os.File, error) {
		opened++
		return os.Open(path)
	}, func(needed, reserve int) bool {
		if needed != 4 || reserve != minQ4FDHeadroom {
			t.Fatalf("unexpected FD budget query: needed=%d reserve=%d", needed, reserve)
		}
		return false
	})
	if files != nil || err != nil || opened != 0 {
		t.Fatalf("low FD headroom retained files=%v err=%v opened=%d", files, err, opened)
	}
}

func TestFallbackExpertPageOpenConcurrencyBound(t *testing.T) {
	s := newQ4ExpertTestSource(t)
	var active, peak int
	var mu sync.Mutex
	var wg sync.WaitGroup
	errs := make(chan error, 8)
	path := s.bank(0, false).path
	pageLen, _, err := s.expertPageSizes(backend.ExpertQ4)
	if err != nil {
		t.Fatal(err)
	}
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			buf := make([]byte, pageLen)
			errs <- readExpertPageWithOpen(path, 0, buf, func(p string) (*os.File, error) {
				mu.Lock()
				active++
				if active > peak {
					peak = active
				}
				mu.Unlock()
				time.Sleep(10 * time.Millisecond)
				f, err := os.Open(p)
				mu.Lock()
				active--
				mu.Unlock()
				return f, err
			})
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			t.Fatal(err)
		}
	}
	if peak > maxConcurrentFallbackOpens {
		t.Fatalf("fallback opened %d concurrent files, limit %d", peak, maxConcurrentFallbackOpens)
	}
}
