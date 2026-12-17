//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"strings"
	"sync"
	"testing"
)

func TestPTXDecompressUsesISIZEHint(t *testing.T) {
	want := strings.Repeat("ptx", 1<<18)
	var compressed bytes.Buffer
	w := gzip.NewWriter(&compressed)
	if _, err := w.Write([]byte(want)); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	gz := compressed.Bytes()
	if got := binary.LittleEndian.Uint32(gz[len(gz)-4:]); got != uint32(len(want)) {
		t.Fatalf("unexpected ISIZE %d", got)
	}
	got, err := decompressPTX(gz)
	if err != nil || got != want {
		t.Fatalf("decompress: got %d bytes, err %v", len(got), err)
	}
	cached, err := decompressPTX(gz)
	if err != nil || cached != got {
		t.Fatalf("cache hit mismatch: err %v", err)
	}
}

func TestPTXInvalidGzip(t *testing.T) {
	for _, gz := range [][]byte{{1, 2, 3}, []byte("not gzip"), {}} {
		if _, err := decompressPTX(gz); err == nil {
			t.Fatalf("decompressPTX(%v) succeeded", gz)
		}
	}
	var compressed bytes.Buffer
	w := gzip.NewWriter(&compressed)
	_, _ = w.Write([]byte("corrupt"))
	_ = w.Close()
	gz := append([]byte(nil), compressed.Bytes()...)
	gz[len(gz)-8] ^= 0xff
	if _, err := decompressPTX(gz); err == nil {
		t.Fatal("corrupt gzip succeeded")
	}
}

func TestPTXConcurrentDecompress(t *testing.T) {
	var compressed bytes.Buffer
	w := gzip.NewWriter(&compressed)
	_, _ = w.Write([]byte(strings.Repeat("concurrent PTX ", 4096)))
	_ = w.Close()
	gz := compressed.Bytes()
	const workers = 16
	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := decompressPTX(gz); err != nil {
				t.Errorf("decompress: %v", err)
			}
		}()
	}
	wg.Wait()
}

func TestPTXEmbeddedDecompresses(t *testing.T) {
	for name, compressed := range map[string][]byte{
		"delta_net_prefill":      deltaNetPrefillPTX,
		"delta_net_prefill_sm80": deltaNetPrefillSM80PTX,
		"looped":                 loopedPTX,
		"looped_sm80":            loopedSM80PTX,
		"nedo":                   nedoInferencePTX,
		"neucodec":               neuCodecPTX,
		"dflash":                 recurrentMoEDFlashPTX,
		"dflash_sm80":            recurrentMoEDFlashSM80PTX,
		"resident_prefill":       residentPrefillPTX,
		"resident_prefill_sm80":  residentPrefillSM80PTX,
		"q4":                     q4ExpertPTX,
		"nvfp4":                  nvfp4SM120PTX,
	} {
		t.Run(name, func(t *testing.T) {
			ptx, err := decompressPTX(compressed)
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(ptx, ".version") {
				t.Fatal("decompressed PTX lacks .version")
			}
		})
	}
}
