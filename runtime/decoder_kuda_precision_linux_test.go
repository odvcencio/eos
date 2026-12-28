//go:build linux && cgo

package eosruntime

import (
	"fmt"
	"math"
	"os"
	"slices"
	"testing"

	"m31labs.dev/eos/runtime/backend"
	_ "m31labs.dev/eos/runtime/backends/cuda"
)

// Check the first 36 decode steps after a long prefill. Feed both paths the
// same tokens so an early decision cannot mask subsequent logit drift.
func TestDecoderKudaQ4Precision(t *testing.T) {
	path := os.Getenv("EOS_TEST_KUDA_Q4_MODEL")
	if path == "" {
		t.Skip("set EOS_TEST_KUDA_Q4_MODEL to a local Qwen3-0.6B Q4 .mll on a CUDA device")
	}
	t.Setenv("EOS_KUDA_TQ_MSE", "0")
	const prompt, steps = 512, 36
	var tokens []int32
	run := func(t *testing.T, mode string, bits int) [][]float32 {
		t.Helper()
		t.Setenv("EOS_KUDA", mode)
		pkg, err := LoadPretrainedLMPackage(path)
		if err != nil {
			t.Fatal(err)
		}
		m := pkg.Model
		defer m.Close()
		if err := m.EnableCUDA(); err != nil {
			t.Fatal(err)
		}
		if m.BackendName() != "cuda" {
			t.Fatal("expected CUDA")
		}
		if len(tokens) == 0 {
			seed := pkg.Tokenizer.Encode("When writing a program in Go, the simplest way to sort a list of numbers is to use the standard library. The following code demonstrates the steps.\nThe input consists of a collection of unsorted integer values and the output is a sorted list. Let's work through a small example.\n")
			if len(seed) == 0 {
				t.Fatal("empty tokenization")
			}
			for len(tokens) < prompt+steps {
				tokens = append(tokens, seed...)
			}
		}
		c, err := m.NewKVCache(KVCacheModeTurboQuant, bits, prompt+steps)
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
		logits, err := m.Prefill(tokens[:prompt], c)
		if err != nil {
			t.Fatal(err)
		}
		if c.cudaKV == nil || c.cudaKV.cache == nil {
			t.Fatal("missing CUDA cache")
		}
		rows := [][]float32{slices.Clone(logits)}
		for _, id := range tokens[prompt : prompt+steps] {
			logits, err = m.DecodeStepInto(id, c, logits)
			if err != nil {
				t.Fatal(err)
			}
			rows = append(rows, slices.Clone(logits))
		}
		if c.SeqLen(0) != prompt+steps {
			t.Fatalf("cache length %d", c.SeqLen(0))
		}
		return rows
	}
	for _, bits := range []int{4, 8} {
		t.Run(fmt.Sprintf("TQ%d", bits), func(t *testing.T) {
			want := run(t, "0", bits)
			got := run(t, "all", bits)
			var peak float64
			for step, row := range got {
				ref := want[step]
				if len(row) == 0 || len(ref) != len(row) {
					t.Fatalf("step %d logits %d vs %d", step, len(row), len(ref))
				}
				a, b := 0, 0
				for j, v := range row {
					if v > row[a] {
						a = j
					}
					if ref[j] > ref[b] {
						b = j
					}
					diff := math.Abs(float64(v - ref[j]))
					if !(diff <= 5e-4) {
						t.Fatalf("step %d logit %d Kuda %g CUDA %g", step, j, v, ref[j])
					}
					peak = max(peak, diff)
				}
				if a != b {
					t.Fatalf("step %d top token Kuda %d CUDA %d", step, a, b)
				}
			}
			t.Logf("%d matching top tokens, peak absolute logit error %g", len(got), peak)
		})
	}
}

type mseTestCache struct {
	backend.FastDecoderKVCache
	size   uint64
	prefix int
	recent int
}

func (c mseTestCache) TurboQuantMSEKeys() bool { return true }
func (c mseTestCache) StorageBytes() uint64    { return c.size }

func (c mseTestCache) TurboQuantPrefixTokens() int { return c.prefix }

func (c mseTestCache) TurboQuantRecentTokens() int { return c.recent }

func TestDecoderKudaMixedLiveBytes(t *testing.T) {
	const dim, heads, capacity = 128, 2, 64
	for _, bits := range []int{4, 8} {
		entry := 2*dim*bits/8 + 8
		allocated := heads * capacity * entry
		prefix, recent := 0, 0
		if bits == 4 {
			prefix, recent = 4, 32
			allocated += heads * 36 * dim * 4
		}
		cache := DecoderKVCache{mode: KVCacheModeTurboQuant, headDim: dim, tqBits: bits, numKVHeads: heads, numLayers: 1,
			cudaKV: &cudaKVCacheState{cache: mseTestCache{size: uint64(allocated), prefix: prefix, recent: recent}}}
		for _, tc := range []struct{ length, window, visible, protected int }{
			{0, 0, 0, 0}, {1, 0, 1, 1}, {4, 0, 4, 4}, {32, 0, 32, 32}, {6, 4, 4, 4}, {8, 4, 4, 4}, {2, 1, 1, 1},
			{35, 0, 35, 35}, {36, 0, 36, 36}, {37, 0, 37, 36}, {64, 62, 62, 34}, {64, 40, 40, 32}, {64, 6, 6, 6},
		} {
			cache.seqLens = []int{tc.length}
			cache.layerWindows = []int{tc.window}
			want := uint64(heads * (tc.visible*entry + min(tc.protected, prefix+recent)*dim*4))
			if cache.LiveBytes() != want || cache.StorageBytes() != uint64(allocated) {
				t.Fatalf("bits=%d length=%d window=%d live=%d want=%d storage=%d want=%d", bits, tc.length, tc.window, cache.LiveBytes(), want, cache.StorageBytes(), allocated)
			}
		}
	}
}

func TestDecoderKudaMSELiveBytes(t *testing.T) {
	const capacity, heads, layers = 32, 2, 2
	for _, dim := range []int{64, 128} {
		for _, bits := range []int{4, 8} {
			entry := 2*dim*bits/8 + 8
			allocated := uint64(layers * heads * capacity * entry)
			c := DecoderKVCache{
				mode: KVCacheModeTurboQuant, headDim: dim, tqBits: bits, numKVHeads: heads, numLayers: layers,
				seqLens: []int{capacity, capacity},
				cudaKV:  &cudaKVCacheState{cache: mseTestCache{size: allocated}},
			}
			if c.LiveBytes() != allocated || c.LiveBytes() != c.StorageBytes() {
				t.Fatalf("dim=%d bits=%d live=%d allocated=%d", dim, bits, c.LiveBytes(), c.StorageBytes())
			}
			if r := float64(2*dim*4) / float64(entry); c.CompressionRatio() != r {
				t.Fatalf("compression %g want %g", c.CompressionRatio(), r)
			}
			c.layerWindows = []int{0, 5}
			if want := uint64((capacity + 5) * heads * entry); c.LiveBytes() != want {
				t.Fatalf("window live=%d want=%d", c.LiveBytes(), want)
			}
			// Other CUDA providers keep the original sign correction accounting.
			c.cudaKV = &cudaKVCacheState{}
			if want := uint64((capacity + 5) * heads * (entry + 4)); c.LiveBytes() != want {
				t.Fatalf("default live=%d want=%d", c.LiveBytes(), want)
			}
		}
	}
}
