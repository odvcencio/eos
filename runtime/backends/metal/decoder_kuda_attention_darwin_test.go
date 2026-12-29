//go:build darwin && cgo

package metal

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"testing"

	"m31labs.dev/eos/runtime/backends/internal/portable"
)

func metalFixture(t *testing.T, d *decoderDevice, values []float32) portable.Buffer {
	t.Helper()
	data := make([]byte, len(values)*4)
	for i, v := range values {
		binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(v))
	}
	b, err := d.Upload(data)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(b.Close)
	return b
}

func checkMetalFloats(t *testing.T, name string, got, want []float32) {
	t.Helper()
	for i, v := range got {
		if diff := math.Abs(float64(v - want[i])); !(diff <= 3e-5*(1+math.Abs(float64(want[i])))) {
			t.Fatalf("%s[%d] got %g want %g", name, i, v, want[i])
		}
	}
}

func TestKudaMetalDecoder(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_METAL") != "1" {
		t.Skip("set EOS_TEST_KUDA_METAL=1 on an Apple GPU")
	}
	open := func(k bool) *decoderDevice {
		d, err := newDecoderDevice(k)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(d.Close)
		return d
	}
	stock, fast := open(false), open(true)
	if stock.SupportsFusedAttention(128) || fast.SupportsFusedAttention(96) || !fast.SupportsFusedAttention(64) || !fast.SupportsFusedAttention(128) {
		t.Fatal("incorrect attention capabilities")
	}
	t.Run("RMSNormAtZero", func(t *testing.T) {
		// Standalone dense rows can start at the first weight word.
		// Only the optional rotary weights treat zero as a sentinel.
		s := metalFixture(t, fast, []float32{3, 4, 0, 0})
		groups := []portable.Group{{Weights: metalFixture(t, fast, []float32{2, 3}), Scratch: s, KV: s}}
		cmd := portable.Dispatch{X: 1, Y: 1, Params: portable.Params{Op: 2, Width: 2, Dst: 2, C: math.Float32bits(0.5)}}
		got := make([]float32, 2)
		if err := fast.Execute(groups, []portable.Dispatch{cmd}, 2, got); err != nil {
			t.Fatal(err)
		}
		inv := float32(1 / math.Sqrt(13))
		checkMetalFloats(t, "RMSNorm offset zero", got, []float32{6 * inv, 12 * inv})
	})
	t.Run("cacheBounds", func(t *testing.T) {
		// Back the invalid logical slots with extra physical memory so a
		// missing check changes a canary instead of touching unallocated data.
		const width = 64
		scratch := make([]float32, 4*width)
		slots := make([]float32, 8*width)
		for i := range slots {
			slots[i] = 17
		}
		weights := make([]float32, 1+width/2)
		g := portable.Group{Weights: metalFixture(t, fast, weights), Scratch: metalFixture(t, fast, scratch), KV: metalFixture(t, fast, slots)}
		groups := []portable.Group{g, g}
		groups[0].Scratch = g.KV
		invalid := portable.Dispatch{X: 2, Y: 1, Set: 1, Params: portable.Params{Op: 9, Width: width, Dst: width, A: 2, B: 1, D: 1, E: 1, F: 2, G: 2 * width}}
		got := make([]float32, len(slots))
		if err := fast.Execute(groups, []portable.Dispatch{invalid}, 0, got); err != nil {
			t.Fatal(err)
		}
		checkMetalFloats(t, "KV capacity guard", got, slots)
		groups[0] = g
		for _, window := range [][2]uint32{{2, 1}, {1, 2}} {
			cmd := portable.Dispatch{X: 1, Y: 1, Params: portable.Params{Op: 10, Width: width, Dst: width, A: 1, B: width, C: window[1], E: window[0], F: 2}}
			if err := fast.Execute(groups, []portable.Dispatch{cmd}, width, got[:width]); err != nil {
				t.Fatal(err)
			}
			checkMetalFloats(t, "window guard", got[:width], scratch[:width])
		}
	})
	// RMSNorm uses two 32-lane partial sums even for incomplete stripes.
	for _, width := range []int{1, 31, 32, 63, 65, 129, 1024, 4097} {
		t.Run(fmt.Sprintf("rms/%d", width), func(t *testing.T) {
			const rows = 2
			s := make([]float32, width*rows*2+1)
			w := make([]float32, width+1)
			for i := range width * rows {
				s[i] = float32(i%13-6) / 5
				w[1+i%width] = float32(1+i%11) / 8
			}
			s[len(s)-1] = 17
			cmd := portable.Dispatch{X: rows, Y: 1, Params: portable.Params{Op: 2, Dst: uint32(rows * width), Width: uint32(width), Weights: 1, C: math.Float32bits(1e-5)}}
			run := func(d *decoderDevice) []float32 {
				b := metalFixture(t, d, s)
				output := make([]float32, rows*width+1)
				if err := d.Execute([]portable.Group{{Weights: metalFixture(t, d, w), Scratch: b, KV: b}}, []portable.Dispatch{cmd}, cmd.Params.Dst, output); err != nil {
					t.Fatal(err)
				}
				if d == fast && d.native.last_pipeline != d.native.norm {
					t.Fatal("Kuda norm fell back to portable dispatch")
				}
				if output[len(output)-1] != 17 {
					t.Fatal("norm overran its row")
				}
				return output
			}
			checkMetalFloats(t, "RMSNorm", run(fast), run(stock))
		})
	}
	for _, width := range []uint32{64, 128} {
		for _, count := range []uint32{1, 2, 7, 8, 9, 65, 513, 2049} {
			t.Run(fmt.Sprintf("heads/%d/window%d", width, count), func(t *testing.T) {
				// Two query heads share a key head. Skip a prefix and
				// preserve a suffix of unused slots in each cache plane.
				const qh, kh = 4, 2
				start := uint32(3)
				if count == 1 {
					start = 0
				}
				pos := start + count - 1
				cap := pos + 3
				qsize, kvsize := width*qh, width*kh
				q, k, v := uint32(1), 1+qsize, 1+qsize+kvsize
				out := v + kvsize
				scores := out + qsize + 1
				eps := math.Float32bits(1e-5)
				qw, kw, freq := uint32(1), 1+width, 1+2*width
				w := make([]float32, 1+2*width+width/2)
				for i := range width {
					w[qw+i] = float32(i%7+1) / 4
					w[kw+i] = float32(i%5+1) / 3
					if i < width/2 {
						w[freq+i] = float32(i+1) * 0.001
					}
				}
				if count%2 == 0 {
					qw = 0
				}
				if count%3 == 1 {
					kw = 0
				}
				initial := make([]float32, 2*cap*kvsize)
				for i := range initial {
					initial[i] = float32((i*13+int(i/31))%29-14) / 7
				}
				s := make([]float32, scores+qh*cap)
				for i := range out {
					s[i] = float32((i*19)%41-20) / 11
				}
				s[out+qsize] = 17
				// Force very different partial maxima for the online merge.
				if count == 65 {
					for i := range kvsize {
						initial[(start+5)*kvsize+i] *= 120
					}
				}
				norm := func(src, heads, weights uint32) portable.Dispatch {
					return portable.Dispatch{X: heads, Y: 1, Set: 1, Params: portable.Params{Op: 2, Src: src, Dst: src, Width: width, Weights: weights, A: pos, B: freq, C: eps}}
				}
				a := portable.Params{Op: 4, Src: q, Dst: scores, Width: width, A: qh / kh, B: kvsize, C: count, D: cap, E: start, F: cap}
				old := []portable.Dispatch{
					norm(q, qh, qw), norm(k, kh, kw),
					{X: kvsize / 64, Y: 1, Set: 1, Params: portable.Params{Op: 3, Src: k, Dst: v, Width: kvsize, A: pos, B: cap}},
					{X: count, Y: qh, Set: 1, Params: a},
				}
				a.Op, a.Src, a.Dst = 5, scores, out
				old = append(old, portable.Dispatch{X: qh, Y: 1, Set: 1, Params: a})
				a.Op, a.Src = 10, q
				fused := []portable.Dispatch{
					{X: qh + kh, Y: 1, Set: 1, Params: portable.Params{Op: 9, Src: q, Dst: k, Width: width, Weights: qw, Scales: kw, A: pos, B: freq, C: eps, D: qh, E: kh, F: cap, G: v}},
					{X: qh, Y: 1, Set: 1, Params: a},
				}
				run := func(d *decoderDevice, commands []portable.Dispatch) ([]float32, []float32) {
					scratch := s
					if d == fast {
						scratch = s[:scores]
					}
					g := portable.Group{Weights: metalFixture(t, d, w), Scratch: metalFixture(t, d, scratch), KV: metalFixture(t, d, initial)}
					groups := []portable.Group{g, g}
					result := make([]float32, qsize+1)
					if err := d.Execute(groups, commands, out, result); err != nil {
						t.Fatal(err)
					}
					if d == fast && d.native.last_pipeline != d.native.attention {
						t.Fatal("Kuda attention fell back to portable dispatch")
					}
					if result[qsize] != 17 {
						t.Fatal("attention overran output")
					}
					// Read group 1's KV buffer through the normal group 0 readback.
					groups[0].Scratch = g.KV
					cache := make([]float32, len(initial))
					if err := d.Execute(groups, nil, 0, cache); err != nil {
						t.Fatal(err)
					}
					for i, v := range cache {
						if uint32(i)/kvsize%cap != pos && v != initial[i] {
							t.Fatalf("KV overwrite at %d", i)
						}
					}
					return result, cache
				}
				expected, cache := run(stock, old)
				got, actual := run(fast, fused)
				checkMetalFloats(t, "attention", got, expected)
				checkMetalFloats(t, "KV", actual, cache)
			})
		}
	}
	t.Run("attentionEdgeScores", func(t *testing.T) {
		const width = uint32(64)
		const count = uint32(10) // spans all 8 SIMD groups with multiple elements in groups 0 and 1
		negInf := float32(math.Inf(-1))
		makeCase := func(keys, vals []float32) []float32 {
			scratch := make([]float32, 2*width)
			for i := range width {
				scratch[i] = 1
			}
			kv := make([]float32, 2*count*width)
			copy(kv, keys)
			copy(kv[count*width:], vals)
			g := portable.Group{Weights: metalFixture(t, fast, []float32{0}), Scratch: metalFixture(t, fast, scratch), KV: metalFixture(t, fast, kv)}
			cmd := portable.Dispatch{X: 1, Y: 1, Params: portable.Params{Op: 10, Width: width, Src: 0, Dst: width, A: 1, B: width, C: count, E: 0, F: count}}
			out := make([]float32, width)
			if err := fast.Execute([]portable.Group{g}, []portable.Dispatch{cmd}, width, out); err != nil {
				t.Fatal(err)
			}
			if fast.native.last_pipeline != fast.native.attention {
				t.Fatal("Kuda attention fell back to portable dispatch")
			}
			return out
		}
		// All -Inf scores must return 0 without NaN.
		allNegK := make([]float32, count*width)
		allNegV := make([]float32, count*width)
		for i := range allNegK {
			allNegK[i] = negInf
			allNegV[i] = 3
		}
		checkMetalFloats(t, "all -Inf", makeCase(allNegK, allNegV), make([]float32, width))

		// Mixed -Inf scores (leaving some SIMD groups completely empty) must match finite entries only.
		mixK := make([]float32, count*width)
		mixV := make([]float32, count*width)
		for j := uint32(0); j < count; j++ {
			for i := uint32(0); i < width; i++ {
				if j == 1 || j == 9 {
					mixK[j*width+i] = 1
					mixV[j*width+i] = 7
				} else {
					mixK[j*width+i] = negInf
					mixV[j*width+i] = 99
				}
			}
		}
		wantMix := make([]float32, width)
		for i := range wantMix {
			wantMix[i] = 7
		}
		checkMetalFloats(t, "mixed -Inf", makeCase(mixK, mixV), wantMix)

		// Equal scores with extreme finite values (2e38) must not overflow the running numerator.
		extK := make([]float32, count*width)
		extV := make([]float32, count*width)
		for i := range extK {
			extK[i] = 0
			extV[i] = 2e38
		}
		gotExt := makeCase(extK, extV)
		for i, v := range gotExt {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("extreme[%d] overflowed to %g", i, v)
			}
		}
		wantExt := make([]float32, width)
		for i := range wantExt {
			wantExt[i] = 2e38
		}
		checkMetalFloats(t, "extreme 2e38", gotExt, wantExt)
	})
}
