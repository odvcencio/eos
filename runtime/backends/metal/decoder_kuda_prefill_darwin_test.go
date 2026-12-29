//go:build darwin && cgo

package metal

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"testing"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/internal/portable"
)

// Compare a prompt in chunks with sequentially committed tokens. A second
// layer makes future-token leakage into earlier cache entries observable.
func TestKudaMetalPrefill(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_METAL") != "1" {
		t.Skip("set EOS_TEST_KUDA_METAL=1 on an Apple GPU")
	}
	for _, dim := range []int{64, 128} {
		for _, window := range []int{0, 5} {
			t.Run(fmt.Sprintf("width%d/window%d", dim, window), func(t *testing.T) {
				const vocab = 23
				hidden := dim * 2
				cfg := backend.FastDecoderConfig{HiddenSize: hidden, IntermediateSize: 192, VocabSize: vocab, HeadDim: dim, NumAttentionHeads: 2, NumKeyValueHeads: 1, NumHiddenLayers: 2, MaxPositionEmbeddings: 64, RopeTheta: 10000, RMSNormEps: 1e-5, TieWordEmbeddings: true, SlidingWindowSize: window, GlobalLayerStride: 2}
				rng := rand.New(rand.NewSource(37))
				matrix := func(r, c int, q4 bool) backend.FastDecoderLinearWeight {
					w := backend.FastDecoderLinearWeight{Rows: r, Cols: c, GroupSize: 64, Scales: make([]float32, r*c/64)}
					if q4 {
						w.Format = "q4"
						w.Q4 = make([]byte, r*c/2)
						for i := range w.Q4 {
							w.Q4[i] = byte(rng.Intn(256))
						}
					} else {
						w.Format = "q8"
						w.Q8 = make([]int8, r*c)
						for i := range w.Q8 {
							w.Q8[i] = int8(rng.Intn(256) - 128)
						}
					}
					for i := range w.Scales {
						w.Scales[i] = float32(1+i%3) / 256
						if !q4 {
							w.Scales[i] /= 16
						}
					}
					return w
				}
				norm := make([]float32, hidden)
				for i := range norm {
					norm[i] = 0.75 + float32(i%7)/16
				}
				bias := make([]float32, hidden)
				for i := range bias {
					bias[i] = float32(i%13-6) / 100
				}
				layer := backend.FastDecoderLayerWeights{InputLayernorm: norm, PostAttentionLayernorm: norm, QNorm: norm[:dim], KNorm: norm[:dim], QBias: bias, OBias: bias,
					QProj: matrix(hidden, hidden, true), KProj: matrix(dim, hidden, false), VProj: matrix(dim, hidden, true), OProj: matrix(hidden, hidden, false),
					GateProj: matrix(192, hidden, false), UpProj: matrix(192, hidden, true), DownProj: matrix(hidden, 192, true)}
				embed := matrix(vocab, hidden, dim == 64)
				d, err := newDecoderDevice(true)
				if err != nil {
					t.Fatal(err)
				}
				dec, err := portable.New(d, cfg, embed, []backend.FastDecoderLayerWeights{layer, layer}, norm, backend.FastDecoderLinearWeight{})
				if err != nil {
					t.Fatal(err)
				}
				defer dec.Close()
				t.Run("independent-decode", func(t *testing.T) {
					checkMetalDecodeBatch(t, dec.(backend.PortableBatchDecoder))
				})
				newCache := func() backend.PortableDecoderCache {
					c, err := dec.NewCache(64)
					if err != nil {
						t.Fatal(err)
					}
					return c
				}
				batch, seq := newCache(), newCache()
				defer batch.Close()
				defer seq.Close()
				forward := func(c backend.PortableDecoderCache, ids []int32, logits bool) []float32 {
					result, err := dec.Forward(ids, c, logits)
					if err != nil {
						t.Fatal(err)
					}
					return result
				}
				for _, n := range []int{2, 3, 4, 5, 15, 16, 17, 33} {
					batch.Reset()
					seq.Reset()
					ids := make([]int32, n)
					for i := range ids {
						ids[i] = int32(rng.Intn(vocab))
					}
					for _, c := range []backend.PortableDecoderCache{seq, batch} {
						forward(c, []int32{3, 1}, false)
					}
					logits := n%2 == 0
					var want []float32
					for _, id := range ids {
						want = forward(seq, []int32{id}, logits)
					}
					before := dec.Stats()
					got := forward(batch, ids, logits)
					expected := uint64(n + 22*((n+15)/16) + 1)
					if logits {
						expected++
					}
					if delta := dec.Stats().Dispatches - before.Dispatches; delta != expected {
						t.Fatalf("n=%d: %d dispatches, want %d", n, delta, expected)
					}
					checkMetalFloats(t, fmt.Sprintf("n=%d", n), got, want)
					checkMetalFloats(t, "decode after prefill", forward(batch, []int32{7}, true), forward(seq, []int32{7}, true))
				}
			})
		}
	}
}

func TestKudaMetalElements(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_METAL") != "1" {
		t.Skip("set EOS_TEST_KUDA_METAL=1 on an Apple GPU")
	}
	d, err := newDecoderDevice(true)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	const width = 65
	for _, format := range []uint32{0, 1, 2} {
		t.Run(fmt.Sprintf("embedding%d", format), func(t *testing.T) {
			// Row one begins mid-word for both quantized formats.
			w := make([]float32, 2*width+8)
			want := make([]float32, width+1)
			want[width] = 19
			for j := 0; j < 3; j++ {
				w[2*width+3+j] = float32(j+1) / 8
			}
			for i := range width {
				v := i%16 - 8
				if format == 0 {
					w[width+i] = float32(v)
					want[i] = float32(v)
					continue
				}
				var index, shift, bits int
				if format == 1 {
					v = i*23%256 - 128
					index = width + i
					bits = int(byte(int8(v)))
				} else {
					index = (width+1)/2 + i/2
					shift = (i % 2) * 4
					bits = v + 8
				}
				w[index/4] = math.Float32frombits(math.Float32bits(w[index/4]) | uint32(bits)<<(shift+8*(index%4)))
				want[i] = float32(v) * w[2*width+3+i/32]
			}
			scratch := make([]float32, width+1)
			scratch[width] = 19
			b := metalFixture(t, d, scratch)
			group := portable.Group{Weights: metalFixture(t, d, w), Scratch: b, KV: b}
			cmd := portable.Dispatch{X: 2, Y: 1, Params: portable.Params{Op: 0, A: 1, Width: width, Format: format, Scales: 2 * width, GroupSize: 32}}
			got := make([]float32, len(want))
			if err := d.Execute([]portable.Group{group}, []portable.Dispatch{cmd}, 0, got); err != nil {
				t.Fatal(err)
			}
			if d.native.last_pipeline != d.native.elements {
				t.Fatal("embedding fallback")
			}
			checkMetalFloats(t, "embedding", got, want)
		})
	}
}

// Exercise different positions, capacities, window boundaries and row orders.
// After a request leaves the group, scalar decode must still see its own KV.
func checkMetalDecodeBatch(t *testing.T, d backend.PortableBatchDecoder) {
	const n = 8
	var joined, serial [n]backend.PortableDecoderCache
	forward := func(c backend.PortableDecoderCache, tokens ...int32) []float32 {
		t.Helper()
		row, err := d.Forward(tokens, c, true)
		if err != nil {
			t.Fatal(err)
		}
		return row
	}
	for i := range n {
		prefix := make([]int32, 2*i+1)
		for j := range prefix {
			prefix[j] = int32((j + i) % 23)
		}
		for _, group := range []*[n]backend.PortableDecoderCache{&joined, &serial} {
			c, err := d.NewCache(2*i + 9)
			if err != nil {
				t.Fatal(err)
			}
			defer c.Close()
			group[i] = c
			forward(c, prefix...)
		}
	}
	for step, indices := range [][]int{{0, 1, 2, 3, 4, 5, 6, 7}, {5, 2, 7}, {6, 2}, {7, 3, 1, 0, 4}} {
		var group []backend.PortableDecoderCache
		var tokens []int32
		for _, i := range indices {
			group = append(group, joined[i])
			tokens = append(tokens, int32((step+3*i)%23))
		}
		before := d.Stats()
		out, err := d.DecodeBatch(tokens, group)
		if err != nil {
			t.Fatal(err)
		}
		after := d.Stats()
		if after.Submissions != before.Submissions+1 || after.DecodeBatches != before.DecodeBatches+1 || after.DecodeRows != before.DecodeRows+uint64(len(group)) {
			t.Fatalf("batch stats %+v -> %+v", before, after)
		}
		for j, i := range indices {
			checkMetalFloats(t, fmt.Sprintf("step %d cache %d", step, i), out[j], forward(serial[i], tokens[j]))
		}
	}
	for i := range n {
		checkMetalFloats(t, "after batch", forward(joined[i], 11), forward(serial[i], 11))
	}
}
