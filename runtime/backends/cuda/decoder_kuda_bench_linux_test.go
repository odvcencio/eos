//go:build linux && cgo

package cuda

import (
	"os"
	"testing"

	eos "m31labs.dev/eos/runtime"
)

// Compare identical token IDs even if activation precision changes a prediction
// or one mode would have sampled an early end-of-sequence token.
func BenchmarkDecoderKuda(b *testing.B) {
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
			const steps, warm = 64, 4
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
}
