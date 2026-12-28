//go:build linux && cgo

package cuda

import (
	"fmt"
	"os"
	"testing"

	eos "m31labs.dev/eos/runtime"
)

func benchmarkKudaModes(b *testing.B, run func(*testing.B, *eos.DecoderModel, []int32)) {
	path := os.Getenv("EOS_TEST_KUDA_MLL")
	if path == "" {
		b.Skip("set EOS_TEST_KUDA_MLL to a local dense .mll model")
	}
	for _, mode := range []struct{ name, flag string }{{"CUDA", "0"}, {"Kuda", "all"}} {
		b.Run(mode.name, func(b *testing.B) {
			b.Setenv("EOS_KUDA", mode.flag)
			pkg, err := eos.LoadPretrainedLMPackage(path)
			if err != nil {
				b.Fatal(err)
			}
			m := pkg.Model
			defer m.Close()
			if err := m.EnableCUDA(); err != nil {
				b.Fatal(err)
			}
			if m.BackendName() != "cuda" {
				b.Fatal("expected CUDA decoder")
			}
			if mode.flag == "all" && m.Config.HeadDim != 64 && m.Config.HeadDim != 128 {
				b.Skip("model head width uses CUDA fallback")
			}
			ids := pkg.Tokenizer.Encode("Explain how to implement binary search over a sorted array of integers.\n")
			if len(ids) == 0 {
				b.Fatal("empty token sequence")
			}
			run(b, m, ids)
		})
	}
}

func kudaPrompt(ids []int32, n int) []int32 {
	input := make([]int32, n)
	for i := range input {
		input[i] = ids[i%len(ids)]
	}
	return input
}

func BenchmarkDecoderKudaPrefill(b *testing.B) {
	benchmarkKudaModes(b, func(b *testing.B, m *eos.DecoderModel, ids []int32) {
		for _, n := range []int{64, 256, 1024} {
			if m.Config.MaxPositionEmbeddings > 0 && n > m.Config.MaxPositionEmbeddings {
				continue
			}
			b.Run(fmt.Sprintf("tokens%d", n), func(b *testing.B) {
				input := kudaPrompt(ids, n)
				cache, err := m.NewKVCache(eos.KVCacheModeDense, 0, n)
				if err != nil {
					b.Fatal(err)
				}
				defer cache.Close()
				if _, err := m.Prefill(input, cache); err != nil {
					b.Fatal(err)
				}
				for b.Loop() {
					cache.Reset()
					if _, err := m.Prefill(input, cache); err != nil {
						b.Fatal(err)
					}
				}
				b.ReportMetric(float64(n*b.N)/b.Elapsed().Seconds(), "tokens/s")
			})
		}
	})
}

// Compare identical token IDs even if activation precision changes a prediction
// or one mode would have sampled an early end-of-sequence token.
func BenchmarkDecoderKuda(b *testing.B) {
	benchmarkKudaDecode(b, 0)
}

func BenchmarkDecoderKudaLongContext(b *testing.B) {
	benchmarkKudaDecode(b, 1024)
}

func benchmarkKudaDecode(b *testing.B, prompt int) {
	benchmarkKudaModes(b, func(b *testing.B, m *eos.DecoderModel, ids []int32) {
		const steps, warm = 64, 4
		if prompt > 0 {
			ids = kudaPrompt(ids, prompt)
		}
		if limit := m.Config.MaxPositionEmbeddings; limit > 0 && len(ids)+warm+steps > limit {
			b.Skip("prompt and decode steps exceed context limit")
		}
		cache, err := m.NewKVCache(eos.KVCacheModeDense, 0, len(ids)+warm+steps)
		if err != nil {
			b.Fatal(err)
		}
		defer cache.Close()
		var logits []float32
		step := func(i int) {
			logits, err = m.DecodeStepInto(ids[i%len(ids)], cache, logits)
			if err != nil {
				b.Fatal(err)
			}
		}
		for b.Loop() {
			b.StopTimer()
			cache.Reset()
			if _, err = m.Prefill(ids, cache); err != nil {
				b.Fatal(err)
			}
			for i := range warm {
				step(i)
			}
			b.StartTimer()
			for i := range steps {
				step(warm + i)
			}
		}
		b.ReportMetric(float64(steps*b.N)/b.Elapsed().Seconds(), "tokens/s")
	})
}
