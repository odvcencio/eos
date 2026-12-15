package moecheckpoint

import (
	"context"
	"errors"
	"io"
	"io/fs"
	"net/http"
	"slices"
	"strings"
	"testing"
	"testing/synctest"

	eos "m31labs.dev/eos/runtime"
)

type rowTransport func(*http.Request) (*http.Response, error)

func (f rowTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

func rowSource(t *testing.T, transport rowTransport) *RecurrentSource {
	const file = "weights.safetensors"
	return &RecurrentSource{
		Dir: t.TempDir(), baseURL: "https://weights.invalid/", ctx: context.Background(),
		client: &http.Client{Transport: transport},
		index:  eos.SafeTensorsIndex{WeightMap: map[string]string{"weight": file}},
		headers: map[string]recurrentShardHeader{
			file: {base: 3, tensors: map[string]eos.SafeTensorInfo{
				"weight": {DType: "BF16", Shape: []int64{3, 2}, DataOffsets: [2]int64{0, 12}},
			}},
		},
	}
}

func rowResponse(span, body string) *http.Response {
	return &http.Response{
		StatusCode: http.StatusPartialContent,
		Header:     http.Header{"Content-Range": {"bytes " + span + "/15"}},
		Body:       io.NopCloser(strings.NewReader(body)),
	}
}

func TestPrefetchRowsSharesOverlappingRangesWithRead(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		release := make(chan struct{})
		calls := make(chan string, 16)
		source := rowSource(t, func(req *http.Request) (*http.Response, error) {
			span := strings.TrimPrefix(req.Header.Get("Range"), "bytes=")
			calls <- span
			if span == "7-14" {
				<-release
				return rowResponse(span, "row1row2"), nil
			}
			return rowResponse(span, "row0"), nil
		})
		rows := []RowRequest{{Tensor: "weight", Index: 0}, {Tensor: "weight", Index: 1}, {Tensor: "weight", Index: 2}, {Tensor: "weight", Index: 1}}
		results := make(chan error, 3)
		go func() { results <- source.PrefetchRows(rows[1:], 0, 1, nil) }()
		synctest.Wait()
		idx := int64(2)
		if _, err := source.ReadLocal("weight", &idx); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("local-only read of pending row = %v", err)
		}
		go func() { results <- source.PrefetchRows(rows, 0, 1, nil) }()
		go func() {
			data, err := source.Read("weight", &idx)
			if err == nil && string(data.Bytes) != "row2" {
				t.Errorf("direct read got %q", data.Bytes)
			}
			results <- err
		}()
		synctest.Wait()
		if len(results) != 0 {
			t.Error("an overlapping reader completed before the download")
		}
		close(release)
		for range 3 {
			if err := <-results; err != nil {
				t.Fatal(err)
			}
		}
		close(calls)
		var got []string
		for span := range calls {
			got = append(got, span)
		}
		if !slices.Equal(got, []string{"7-14", "3-6"}) || source.DownloadedBytes() != 12 {
			t.Fatalf("ranges %v, downloaded %d bytes", got, source.DownloadedBytes())
		}
	})
}

func TestPrefetchRowsRetriesOnlyMissingSuffix(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var calls []string
		source := rowSource(t, func(req *http.Request) (*http.Response, error) {
			span := strings.TrimPrefix(req.Header.Get("Range"), "bytes=")
			calls = append(calls, span)
			if len(calls) == 1 {
				return rowResponse(span, "row0ro"), nil
			}
			return rowResponse(span, "row1row2"), nil
		})
		rows := []RowRequest{{Tensor: "weight", Index: 0}, {Tensor: "weight", Index: 1}, {Tensor: "weight", Index: 2}}
		if err := source.PrefetchRows(rows, 0, 1, nil); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(calls, []string{"3-14", "7-14"}) || source.DownloadedBytes() != 14 {
			t.Fatalf("ranges %v, downloaded %d bytes", calls, source.DownloadedBytes())
		}
		for i, want := range []string{"row0", "row1", "row2"} {
			index := int64(i)
			got, err := source.ReadLocal("weight", &index)
			if err != nil || string(got.Bytes) != want {
				t.Fatalf("row %d got %q, %v", i, got.Bytes, err)
			}
		}
	})
}
