//go:build linux && cgo

package cuda

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"os"
	"slices"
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
