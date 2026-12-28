//go:build linux && cgo

package cuda

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"os"
	"slices"
	"strings"
	"testing"

	"m31labs.dev/turboquant"
)

func TestKudaTurboQuantLayout(t *testing.T) {
	cfg := FastDecoderConfig{NumAttentionHeads: 4, NumKeyValueHeads: 2, HeadDim: 128}
	limit := math.MaxUint32 / (4 * 128)
	if !cfg.kudaTurboQuant(limit) || cfg.kudaTurboQuant(limit+1) || cfg.kudaTurboQuant(0) {
		t.Fatal("TurboQuant capacity guard")
	}
	cfg.HeadDim = 96
	if cfg.kudaTurboQuant(128) {
		t.Fatal("unsupported transform size")
	}
	cfg.HeadDim = 128
	cfg.NumAttentionHeads, cfg.NumKeyValueHeads = 1<<18, 1<<18
	if cfg.kudaTurboQuant(1) {
		t.Fatal("QJL coefficient index overflows")
	}
}

func TestKudaTurboQuantDirectAllocation(t *testing.T) {
	// No CUDA kernels or context. A temporary dense allocation would
	// dereference the missing device before checking the requested bits.
	d := &FastDecoderCUDA{
		cfg:   FastDecoderConfig{NumHiddenLayers: 2, NumKeyValueHeads: 2, HeadDim: 64, MaxPositionEmbeddings: 256},
		kvDim: 128,
	}
	c, err := d.newKVCache(0, false)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if c.parent != d || c.kCache != 0 || c.vCache != 0 || c.maxSeqLen != 256 || len(c.seqLens) != 2 {
		t.Fatal("invalid packed cache geometry")
	}
	a := &fastDecoderCUDAAdapter{inner: d}
	if got, err := a.NewTurboQuantKVCache(32, 3, 42, nil); err == nil || got != nil {
		t.Fatal("expected invalid precision to fail without allocating")
	}
	if got, err := a.NewTurboQuantKVCache(math.MaxInt, 4, 42, nil); err == nil || got != nil {
		t.Fatal("expected overflowing capacity to fail without allocating")
	}
}

func TestDecoderKudaTurboQuantOwnership(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on a CUDA device")
	}
	t.Setenv("EOS_KUDA", "turboquant")
	cfg := FastDecoderConfig{
		VocabSize: 256, HiddenSize: 256, IntermediateSize: 512, NumHiddenLayers: 1,
		NumAttentionHeads: 4, NumKeyValueHeads: 2, HeadDim: 64,
		MaxPositionEmbeddings: 128, RMSNormEps: 1e-6, RopeTheta: 1e6,
	}
	owner := makeSyntheticDecoder(t, cfg, "q4", 64, 42)
	defer owner.Close()
	c, err := owner.NewKVCache(8)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if err := c.EnableTurboQuant(4, 42, nil); err != nil {
		t.Fatal(err)
	}
	other := makeSyntheticDecoder(t, cfg, "q4", 64, 43)
	defer other.Close()
	x := make([]float32, cfg.HiddenSize)
	if _, _, err := other.ForwardEmbeddings(x, c, true); err == nil {
		t.Fatal("foreign TurboQuant cache accepted")
	}
	if c.SeqLen(0) != 0 || owner.kudaSubmitted != 0 || other.kudaSubmitted != 0 {
		t.Fatal("foreign cache mutated before rejection")
	}
	if _, _, err := owner.ForwardEmbeddings(x, c, true); err != nil || c.SeqLen(0) != 1 {
		t.Fatalf("cache unusable after rejection: %v", err)
	}
}

func TestDecoderKudaTurboQuant(t *testing.T) {
	t.Setenv("EOS_KUDA_TQ_MSE", "0")
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on a CUDA device")
	}
	t.Setenv("EOS_KUDA", "turboquant")
	for _, dim := range []int{64, 128} {
		for _, bits := range []int{4, 8} {
			t.Run(fmt.Sprintf("D%d/B%d", dim, bits), func(t *testing.T) {
				cfg := FastDecoderConfig{
					VocabSize: 256, HiddenSize: 4 * dim, IntermediateSize: 8 * dim, NumHiddenLayers: 2,
					NumAttentionHeads: 4, NumKeyValueHeads: 2, HeadDim: dim,
					MaxPositionEmbeddings: 128, RMSNormEps: 1e-6, RopeTheta: 1e6,
					SlidingWindowSize: 5, GlobalLayerStride: 2,
				}
				d := makeSyntheticDecoder(t, cfg, "q4", 64, 42)
				defer d.Close()
				if !d.kudaTQEnabled || d.kudaTQ != nil || d.kudaOps != nil {
					t.Fatal("loaded TurboQuant for dense cache")
				}
				run := func(useKuda bool) ([]uint32, []float32, uint64) {
					// Compare direct packed allocation against the original
					// dense-to-packed conversion, keeping projections identical.
					enabled := d.kudaTQEnabled
					if !useKuda {
						d.kudaTQEnabled = false
					}
					var c *FastDecoderKVCache
					var err error
					if useKuda {
						c, err = d.newTurboQuantKVCache(32, bits, 42, nil)
					} else {
						c, err = d.NewKVCache(32)
						if err == nil {
							err = c.EnableTurboQuant(bits, 42, nil)
						}
					}
					d.kudaTQEnabled = enabled
					if c != nil {
						defer c.Close()
					}
					if err != nil {
						t.Fatal(err)
					}
					if c.kCache != 0 || c.vCache != 0 {
						t.Fatal("retained dense slabs")
					}
					if c.tqKuda != useKuda || c.TurboQuantMSEKeys() {
						t.Fatal("unexpected cache backend")
					}
					rng := rand.New(rand.NewSource(93))
					random := func(n int) []float32 {
						v := make([]float32, n)
						for i := range v {
							v[i] = rng.Float32() - 0.5
						}
						return v
					}
					for layer := 0; layer < cfg.NumHiddenLayers; layer++ {
						k, v := random(3*c.kvDim), random(3*c.kvDim)
						clear(k[:dim])
						clear(v[:dim])
						if err := c.UploadLayerKV(layer, k, v, 3); err != nil {
							t.Fatal(err)
						}
					}
					const mask = (1<<kdTQCount - 1) << kdTQBase
					if useKuda && d.kudaSubmitted&mask != 1<<kdTQBase {
						t.Fatal("import skipped Kuda append")
					}
					var logits []float32
					for _, n := range []int{17, 1, 5, 1} {
						y, _, err := d.ForwardEmbeddings(random(n*cfg.HiddenSize), c, true)
						if err != nil {
							t.Fatal(err)
						}
						if len(y) != cfg.VocabSize {
							t.Fatal("missing logits")
						}
						logits = append(logits, y...)
					}
					const separate = (1<<kdTQAppend | 1<<kdTQQuery | 1<<kdTQAttention) << kdTQBase
					if useKuda && d.kudaSubmitted&mask != separate {
						t.Fatalf("missing Kuda kernels %b", d.kudaSubmitted)
					}
					var packed []uint32
					for _, slab := range []struct {
						ptr    uint64
						stride int
					}{
						{c.tqKMSE, c.kMSEStride}, {c.tqKSigns, c.kSignStride}, {c.tqKNorms, 4},
						{c.tqKResNorms, 4}, {c.tqVPacked, c.vPackedStride}, {c.tqVNorms, 4},
					} {
						data := make([]float32, c.SeqLen(0)*c.numKVHeads*slab.stride/4)
						if err := d.kernels.DownloadF32(data, slab.ptr); err != nil {
							t.Fatal(err)
						}
						for _, f := range data {
							packed = append(packed, math.Float32bits(f))
						}
					}
					return packed, logits, c.StorageBytes()
				}
				ref, want, bytes := run(false)
				got, y, used := run(true)
				if used != bytes || !slices.Equal(got, ref) {
					t.Fatalf("cache differs from CUDA (%d vs %d bytes)", used, bytes)
				}
				var peak float64
				for i, v := range y {
					diff := math.Abs(float64(v - want[i]))
					if !(diff <= 5e-4) {
						t.Fatalf("logit %d differs by %g", i, diff)
					}
					peak = max(peak, diff)
				}
				t.Logf("%d cache bytes compared, peak logit error %g", 4*len(got), peak)
			})
		}
	}
}

func TestKudaTurboQuantGains(t *testing.T) {
	q, k := []float32{3, 1e6, 0, 4, 0, 0}, []float32{0, 0, 1e6, 20, 0, 0}
	if got := tqPairGains(q, k, 6); !slices.Equal(got, []float32{.5, 32, 1.0 / 32, .5, 32, 1.0 / 32}) {
		t.Fatalf("unexpected pair gains %v", got)
	}
	if tqPairGains(nil, k, 6) != nil || tqPairGains(q, k[:5], 6) != nil || tqPairGains(q, k, 5) != nil {
		t.Fatal("missing or incomplete weights must disable balancing")
	}
	for _, x := range []float32{float32(math.NaN()), float32(math.Inf(1))} {
		q[4] = x
		if tqPairGains(q, k, 6) != nil {
			t.Fatal("non-finite gain")
		}
	}
}

func TestDecoderKudaTurboQuantBalanced(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on a CUDA device")
	}
	t.Setenv("EOS_KUDA", "all")
	t.Setenv("EOS_KUDA_TQ_MSE", "balanced")
	const dim = 64
	cfg := FastDecoderConfig{VocabSize: 256, HiddenSize: 4 * dim, IntermediateSize: 8 * dim, NumHiddenLayers: 2,
		NumAttentionHeads: 4, NumKeyValueHeads: 2, HeadDim: dim, MaxPositionEmbeddings: 128,
		RMSNormEps: 1e-6, RopeTheta: 1e6, SlidingWindowSize: 5, GlobalLayerStride: 2}
	layers, norm, head := syntheticDecoderWeights(cfg, "q4", 64, 42)
	// A factor of four on Q gives a factor of two on K. The second
	// layer has no learned scales, so it should keep ordinary MSE.
	for i := range layers[0].QNorm {
		layers[0].QNorm[i], layers[0].KNorm[i] = 4, 1
	}
	layers[1].QNorm, layers[1].KNorm = nil, nil
	d, err := NewFastDecoderCUDA(cfg, FastDecoderLinearWeight{}, layers, norm, head)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	t.Setenv("EOS_KUDA_TQ_MSE", "0")
	for _, bits := range []int{8, 4} {
		c, err := d.newTurboQuantKVCache(32, bits, 42, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
		if !c.TurboQuantMSEKeys() {
			t.Fatal("expected Kuda MSE")
		}
		for l := range layers {
			key := make([]float32, c.kvDim)
			key[0] = 3
			key[dim/2] = 4
			if err := c.UploadLayerKV(l, key, key, 1); err != nil {
				t.Fatal(err)
			}
			var n [1]float32
			if err := d.kernels.DownloadF32(n[:], c.tqKNorms+uint64(4*l*c.maxSeqLen*c.numKVHeads)); err != nil {
				t.Fatal(err)
			}
			want := float32(5)
			if bits == 4 && l == 0 {
				want = 10
			}
			if n[0] != want {
				t.Fatalf("layer %d bits %d imported key norm %g want %g", l, bits, n[0], want)
			}
		}
		c.Reset()
		for step, count := range []int{7, 3, 1} {
			d.kudaSubmitted = 0
			x := make([]float32, count*cfg.HiddenSize)
			for i := range x {
				x[i] = float32(i%31) * .01
			}
			y, _, err := d.ForwardEmbeddings(x, c, true)
			if err != nil {
				t.Fatal(err)
			}
			for _, v := range y {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					t.Fatal("nonfinite logits")
				}
			}
			fresh := d.kudaSubmitted&(1<<(kdOpsCount+kdPrefill)) != 0
			if fresh != (step == 0 && bits == 4) {
				t.Fatalf("step %d bits %d fresh prefill %t", step, bits, fresh)
			}
			want := uint64(1<<(kdTQBase+kdTQCombined) | 1<<(kdTQBase+kdTQAttention))
			if fresh {
				want |= 1 << (kdTQBase + kdTQAppend)
			}
			if d.kudaSubmitted&want != want {
				t.Fatalf("step %d bits %d kernel mask %#x missing %#x", step, bits, d.kudaSubmitted, want)
			}
		}
	}
}

func TestKudaTurboQuantMixedBlocks(t *testing.T) {
	c := FastDecoderKVCache{}
	if c.tqDecodeThreads(2048, 0) != 256 {
		t.Fatal("ordinary module cannot launch wide blocks")
	}
	c.tqPrefixK = 1
	for _, tc := range []struct {
		length, window int
		want           uint32
	}{
		{255, 0, 256}, {256, 0, 512}, {511, 0, 512}, {512, 0, 1024}, {8192, 128, 256}, {8192, 384, 512}, {8192, 1024, 1024},
	} {
		if got := c.tqDecodeThreads(tc.length, tc.window); got != tc.want {
			t.Fatalf("length=%d window=%d threads=%d, want %d", tc.length, tc.window, got, tc.want)
		}
	}
}

func TestDecoderKudaTurboQuantMixed4(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on a CUDA device")
	}
	t.Setenv("EOS_KUDA", "turboquant")
	for _, dim := range []int{64, 128} {
		t.Run(fmt.Sprintf("D%d", dim), func(t *testing.T) {
			cfg := FastDecoderConfig{VocabSize: 256, HiddenSize: 4 * dim, IntermediateSize: 8 * dim, NumHiddenLayers: 2,
				NumAttentionHeads: 4, NumKeyValueHeads: 2, HeadDim: dim, MaxPositionEmbeddings: 128, RMSNormEps: 1e-6, RopeTheta: 1e6}
			t.Setenv("EOS_KUDA_TQ_MSE", "mixed4")
			d := makeSyntheticDecoder(t, cfg, "q4", 64, 42)
			defer d.Close()
			t.Setenv("EOS_KUDA_TQ_MSE", "0")
			for _, capacity := range []int{16, 88} {
				for _, bits := range []int{4, 8} {
					c, err := d.newTurboQuantKVCache(capacity, bits, 42, nil)
					if err != nil {
						t.Fatal(err)
					}
					defer c.Close()
					heads := cfg.NumHiddenLayers * cfg.NumKeyValueHeads
					size := capacity * heads * (dim*bits/4 + 8)
					slots := 0
					if bits == 4 {
						slots = min(capacity, 36)
						size += heads * slots * dim * 4
					}
					if c.TurboQuantPrefixTokens() != min(4, slots) || c.TurboQuantRecentTokens() != min(32, slots) {
						t.Fatalf("bits=%d prefix=%d tail=%d", bits, c.TurboQuantPrefixTokens(), c.TurboQuantRecentTokens())
					}
					if !c.TurboQuantMSEKeys() || c.StorageBytes() != uint64(size) || (c.tqPrefixK != 0) != (bits == 4) || (c.tqPrefixV != 0) != (bits == 4) {
						t.Fatalf("bits=%d capacity=%d cache=%d want=%d", bits, capacity, c.StorageBytes(), size)
					}
					// The long import fills the ring and overwrites old entries. The next chunk crosses
					// the boundary at position 68. Reset and import must replace stale data.
					initial := 10
					if capacity > 36 {
						initial = 66
					}
					key, val := kudaValues(initial*c.kvDim, 5), kudaValues(initial*c.kvDim, 13)
					run := func(corrupt string) []float32 {
						c.Reset()
						for layer := range cfg.NumHiddenLayers {
							if err := c.UploadLayerKV(layer, key, val, initial); err != nil {
								t.Fatal(err)
							}
							// Poison packed codes alone, leaving norms and FP16 entries intact.
							first, n := 0, 0
							switch corrupt {
							case "prefix":
								n = 4
							case "tail":
								first, n = initial-5, 5
							case "old":
								first, n = 4, 12
							}
							if n != 0 {
								stride := c.kMSEStride * cfg.NumKeyValueHeads
								offset := uint64((layer*capacity + first) * stride)
								for _, buf := range []uint64{c.tqKMSE, c.tqVPacked} {
									if err := d.kernels.CopyF32(buf+offset, make([]float32, n*stride/4)); err != nil {
										t.Fatal(err)
									}
								}
							}
						}
						var out []float32
						pos := initial
						for _, count := range []int{1, 3, 1} {
							// Poison the destination, including both sides of a wrap. A
							// correct single-token or chunk append replaces all those entries.
							if corrupt == "destinations" {
								for layer := range cfg.NumHiddenLayers {
									k, v, _ := c.tqCorrection(layer)
									for at := pos; at < pos+count; at++ {
										offset := uint64((4 + (at-4)%32) * c.kvDim * 2)
										for _, buf := range []uint64{k, v} {
											if err := d.kernels.CopyF32(buf+offset, make([]float32, c.kvDim/2)); err != nil {
												t.Fatal(err)
											}
										}
									}
								}
							}
							logits, _, err := d.ForwardEmbeddings(kudaValues(count*cfg.HiddenSize, 7), c, true)
							if err != nil {
								t.Fatal(err)
							}
							if len(logits) != cfg.VocabSize {
								t.Fatal("no logits")
							}
							for _, v := range logits {
								if math.IsInf(float64(v), 0) || math.IsNaN(float64(v)) {
									t.Fatal("non-finite logit")
								}
							}
							out = append(out, logits...)
							pos += count
						}
						return out
					}
					base := run("")
					for _, where := range []string{"prefix", "tail"} {
						if slices.Equal(base, run(where)) != (bits == 4) {
							t.Fatalf("packed %s read at wrong width, bits=%d capacity=%d", where, bits, capacity)
						}
					}
					if bits == 4 && !slices.Equal(base, run("destinations")) {
						t.Fatal("stale FP16 entry after append")
					}
					if capacity > 36 && slices.Equal(base, run("old")) {
						t.Fatal("middle context not read from packed storage")
					}
				}
			}
		})
	}
}

func TestDecoderKudaTurboQuantMixed4Retry(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on a CUDA device")
	}
	t.Setenv("EOS_KUDA", "turboquant")
	t.Setenv("EOS_KUDA_TQ_MSE", "mixed4")
	cfg := FastDecoderConfig{VocabSize: 256, HiddenSize: 256, IntermediateSize: 512, NumHiddenLayers: 2,
		NumAttentionHeads: 4, NumKeyValueHeads: 2, HeadDim: 64, MaxPositionEmbeddings: 128, RMSNormEps: 1e-6, RopeTheta: 1e6}
	d := makeSyntheticDecoder(t, cfg, "q4", 64, 42)
	defer d.Close()
	c, err := d.newTurboQuantKVCache(64, 4, 42, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	forward := func(n int) ([]float32, error) {
		v, _, err := d.ForwardEmbeddings(kudaValues(n*cfg.HiddenSize, 17+n), c, true)
		return v, err
	}
	// A failure before append must leave the existing context usable.
	if _, err := forward(40); err != nil {
		t.Fatal(err)
	}
	if _, err := forward(25); err == nil {
		t.Fatal("expected capacity error")
	}
	want, err := forward(1)
	if err != nil {
		t.Fatal(err)
	}
	c.Reset()
	if _, err := forward(40); err != nil {
		t.Fatal(err)
	}
	// Break the output projection immediately after the first ring write.
	d.layers[0].wo.rows--
	_, err = forward(8)
	d.layers[0].wo.rows++
	if err == nil || !strings.Contains(err.Error(), "linearProject dim mismatch") {
		t.Fatalf("projection error: %v", err)
	}
	if _, err = forward(1); err == nil || !strings.Contains(err.Error(), "Reset") {
		t.Fatalf("shorter retry: %v", err)
	}
	if err = c.UploadLayerKV(0, nil, nil, 0); err == nil || !strings.Contains(err.Error(), "Reset") {
		t.Fatalf("partial import: %v", err)
	}
	c.Reset()
	if _, err := forward(40); err != nil {
		t.Fatal(err)
	}
	got, err := forward(1)
	if err != nil || !slices.Equal(want, got) {
		t.Fatalf("reset did not recover original logits: %v", err)
	}
}

func TestDecoderKudaTurboQuantMSE(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on a CUDA device")
	}
	t.Setenv("EOS_KUDA", "turboquant")
	for _, dim := range []int{64, 128} {
		for _, bits := range []int{4, 8} {
			t.Run(fmt.Sprintf("D%d/B%d", dim, bits), func(t *testing.T) {
				t.Setenv("EOS_KUDA_TQ_MSE", "1")
				cfg := FastDecoderConfig{
					VocabSize: 256, HiddenSize: 4 * dim, IntermediateSize: 8 * dim, NumHiddenLayers: 2,
					NumAttentionHeads: 4, NumKeyValueHeads: 2, HeadDim: dim, MaxPositionEmbeddings: 128,
					RMSNormEps: 1e-6, RopeTheta: 1e6, SlidingWindowSize: 5, GlobalLayerStride: 2,
				}
				d := makeSyntheticDecoder(t, cfg, "q4", 64, 42)
				defer d.Close()
				// Layout belongs to the decoder, even before lazy module load.
				t.Setenv("EOS_KUDA_TQ_MSE", "0")
				const capacity, seed = 32, 42
				c, err := d.newTurboQuantKVCache(capacity, bits, seed, nil)
				if err != nil {
					t.Fatal(err)
				}
				defer c.Close()
				stride := dim * bits / 8
				if !c.TurboQuantMSEKeys() || c.kMSEStride != stride || c.vPackedStride != stride || c.kSignStride != 0 ||
					c.tqKSigns != 0 || c.tqKResNorms != 0 || c.tqSTilde != 0 {
					t.Fatal("expected only full-width K/V indices and norms")
				}
				if want := uint64(capacity * cfg.NumHiddenLayers * cfg.NumKeyValueHeads * (stride*2 + 8)); c.StorageBytes() != want {
					t.Fatalf("cache bytes %d, want %d", c.StorageBytes(), want)
				}
				rng := rand.New(rand.NewSource(91))
				values := func(n int) []float32 {
					x := make([]float32, n)
					for i := range x {
						x[i] = rng.Float32() - .5
					}
					return x
				}
				// Check the first key of each layer against the scalar MSE codec.
				for layer := 0; layer < cfg.NumHiddenLayers; layer++ {
					key := values(3 * c.kvDim)
					if err := c.UploadLayerKV(layer, key, values(len(key)), 3); err != nil {
						t.Fatal(err)
					}
					headSeed := int64(seed) ^ int64(uint64(layer+1)*0x9e3779b97f4a7c15)
					firstHead := uint64(1)
					headSeed ^= int64(firstHead * 0xbf58476d1ce4e5b9)
					ref, norm := turboquant.NewHadamardWithSeed(dim, bits, headSeed).Quantize(key[:dim])
					word := make([]float32, stride/4)
					slot := uint64(layer * capacity * cfg.NumKeyValueHeads)
					if err := d.kernels.DownloadF32(word, c.tqKMSE+slot*uint64(stride)); err != nil {
						t.Fatal(err)
					}
					for i, v := range word {
						if math.Float32bits(v) != binary.LittleEndian.Uint32(ref[4*i:]) {
							t.Fatalf("layer %d packed key differs at word %d", layer, i)
						}
					}
					if err := d.kernels.DownloadF32(word[:1], c.tqKNorms+4*slot); err != nil {
						t.Fatal(err)
					}
					if !(math.Abs(float64(word[0]-norm)) < 1e-5) {
						t.Fatalf("key norm %g want %g", word[0], norm)
					}
				}
				for _, n := range []int{17, 1, 5, 1} {
					y, _, err := d.ForwardEmbeddings(values(n*cfg.HiddenSize), c, true)
					if err != nil {
						t.Fatal(err)
					}
					if len(y) != cfg.VocabSize {
						t.Fatal("missing logits")
					}
					for _, v := range y {
						if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
							t.Fatalf("invalid logit %g", v)
						}
					}
				}
				const mask = (1<<kdTQCount - 1) << kdTQBase
				// Import uses append alone. The forward passes combine KV and Q.
				const want = (1<<kdTQAppend | 1<<kdTQCombined | 1<<kdTQAttention) << kdTQBase
				if d.kudaSubmitted&mask != want {
					t.Fatalf("missing MSE launches %x", d.kudaSubmitted)
				}
			})
		}
	}
}
