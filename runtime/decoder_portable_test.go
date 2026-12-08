package eosruntime

import (
	"math"
	"os"
	"testing"
	"time"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
)

func TestPortableDecoderParity(t *testing.T) {
	selected := os.Getenv("EOS_TEST_PORTABLE_BACKEND")
	for _, kind := range []eosartifact.BackendKind{eosartifact.BackendMetal, eosartifact.BackendVulkan} {
		if selected != "" && selected != string(kind) {
			continue
		}
		t.Run(string(kind), func(t *testing.T) {
			capability := probeMatMulBackend(kind)
			if !capability.HardwareGPU || !backend.PortableDecoderRegistered(kind) {
				if selected == string(kind) {
					t.Fatalf("requested %s GPU decoder unavailable: %+v", kind, capability)
				}
				t.Skip("portable GPU decoder unavailable")
			}
			previous := backend.SetGEMVScalarOverride(true)
			defer backend.SetGEMVScalarOverride(previous)
			for _, loops := range []int{1, 3} {
				cfg := DecoderConfig{
					ModelType: "qwen3", VocabSize: 71, HiddenSize: 48, IntermediateSize: 77, NumHiddenLayers: 2,
					NumAttentionHeads: 4, NumKeyValueHeads: 2, HeadDim: 16, RMSNormEps: 1e-6, RopeTheta: 1e6,
					MaxPositionEmbeddings: 96, UseQKNorm: true, TieWordEmbeddings: true,
					LoopStart: 0, LoopEnd: 1, LoopPasses: loops, SlidingWindowSize: 3, GlobalLayerStride: 2,
				}
				model := buildSyntheticDecoderModel(t, cfg, 301, WeightFormatQ4)
				prompt := make([]int32, 69)
				for i := range prompt {
					prompt[i] = int32((i*13 + 1) % cfg.VocabSize)
				}
				checkPortableDecoder(t, model, kind, prompt, []int32{7, 31, 2}, 2e-4)
			}
		})
	}
}

// TestPortableDecoderCheckpoint is an opt-in parity and timing check of an
// imported MLL. It runs the same token sequence on the scalar CPU and the GPU.
func TestPortableDecoderCheckpoint(t *testing.T) {
	path, kind := os.Getenv("EOS_TEST_PORTABLE_MODEL"), os.Getenv("EOS_TEST_PORTABLE_BACKEND")
	if path == "" || kind == "" {
		t.Skip("set EOS_TEST_PORTABLE_MODEL and EOS_TEST_PORTABLE_BACKEND to check a sealed model")
	}
	start := time.Now()
	pkg, err := LoadPretrainedLMPackage(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded %s in %s", pkg.ModelName, time.Since(start).Round(time.Millisecond))
	previous := backend.SetGEMVScalarOverride(true)
	defer backend.SetGEMVScalarOverride(previous)
	prompt := pkg.Tokenizer.Encode("The capital of France is")
	continuation := pkg.Tokenizer.Encode(" Paris. It is known for museums, cafés, and the Eiffel Tower.")
	checkPortableDecoder(t, pkg.Model, eosartifact.BackendKind(kind), prompt, continuation, 0.03)
}

func checkPortableDecoder(t *testing.T, model *DecoderModel, kind eosartifact.BackendKind, prompt, continuation []int32, tolerance float64) {
	t.Helper()
	defer model.Close()
	ids := make([]int, len(prompt))
	for i, token := range prompt {
		ids[i] = int(token)
	}
	hidden, err := model.ForwardLastHidden(ids)
	if err != nil {
		t.Fatal(err)
	}
	capacity := len(prompt) + len(continuation)
	hostCache, err := model.NewKVCache(KVCacheModeDense, 0, capacity)
	if err != nil {
		t.Fatal(err)
	}
	defer hostCache.Close()
	start := time.Now()
	hostLogits, err := model.Prefill(prompt, hostCache)
	if err != nil {
		t.Fatal(err)
	}
	hostPrefill := time.Since(start)
	start = time.Now()
	hostDecode := make([][]float32, len(continuation))
	for i, tok := range continuation {
		hostDecode[i], err = model.DecodeStep(tok, hostCache)
		if err != nil {
			t.Fatal(err)
		}
	}
	hostDuration := time.Since(start)
	start = time.Now()
	if err := model.EnableBackend(kind); err != nil {
		t.Fatal(err)
	}
	deviceLoad := time.Since(start)
	if model.BackendName() != string(kind) {
		t.Fatalf("enabled %s, got %s", kind, model.BackendName())
	}
	gotHidden, err := model.ForwardLastHidden(ids)
	if err != nil {
		t.Fatal(err)
	}
	hiddenDelta := requireDecoderParity(t, gotHidden, hidden, tolerance)
	gpuCache, err := model.NewKVCache(KVCacheModeDense, 0, capacity)
	if err != nil {
		t.Fatal(err)
	}
	defer gpuCache.Close()
	before, _ := model.PortableDecoderStats()
	start = time.Now()
	gotLogits, err := model.Prefill(prompt, gpuCache)
	if err != nil {
		t.Fatal(err)
	}
	gpuPrefill := time.Since(start)
	logitDelta := requireDecoderParity(t, gotLogits, hostLogits, tolerance)
	var gpuDuration time.Duration
	for i, tok := range continuation {
		start = time.Now()
		got, err := model.DecodeStep(tok, gpuCache)
		gpuDuration += time.Since(start)
		if err != nil {
			t.Fatal(err)
		}
		logitDelta = max(logitDelta, requireDecoderParity(t, got, hostDecode[i], tolerance))
	}
	stats, _ := model.PortableDecoderStats()
	wantDownloads := uint64((len(continuation)+1)*model.Config.VocabSize) * 4
	if stats.DownloadBytes-before.DownloadBytes != wantDownloads || stats.Dispatches <= stats.Submissions ||
		stats.KVBytes != gpuCache.StorageBytes() || stats.KVBytes != gpuCache.DenseEquivalentBytes() || gpuCache.SeqLen(0) != capacity {
		t.Fatalf("unexpected residency or execution accounting: before=%+v after=%+v", before, stats)
	}
	if _, err := model.DecodeStep(continuation[0], gpuCache); err == nil || gpuCache.SeqLen(0) != capacity {
		t.Fatalf("full cache accepted another token: %v", err)
	}
	gpuCache.Reset()
	resetLogits, err := model.Prefill(prompt, gpuCache)
	if err != nil {
		t.Fatal(err)
	}
	requireDecoderParity(t, resetLogits, gotLogits, tolerance)
	t.Logf("%s logical=%d stored=%d max hidden delta=%.6g max logit delta=%.6g", kind, model.Config.LogicalLayers(), len(model.Layers), hiddenDelta, logitDelta)
	t.Logf("%s upload=%s prompt_tokens=%d prefill=%s scalar_cpu_prefill=%s decode_tokens=%d decode_tok_s=%.2f scalar_cpu_tok_s=%.2f resident_weights=%d resident_kv=%d scratch=%d readback=%d submissions=%d dispatches=%d",
		kind, deviceLoad.Round(time.Millisecond), len(prompt), gpuPrefill.Round(time.Millisecond), hostPrefill.Round(time.Millisecond), len(continuation),
		float64(len(continuation))/gpuDuration.Seconds(), float64(len(continuation))/hostDuration.Seconds(),
		stats.WeightBytes, stats.KVBytes, stats.ScratchBytes, stats.DownloadBytes-before.DownloadBytes, stats.Submissions-before.Submissions, stats.Dispatches-before.Dispatches)
}

func requireDecoderParity(t *testing.T, got, want []float32, tolerance float64) float64 {
	t.Helper()
	if len(got) != len(want) || len(got) == 0 {
		t.Fatalf("unexpected output dimensions %d and %d", len(got), len(want))
	}
	var maxDelta float64
	bestGot, bestWant := 0, 0
	for i := range got {
		delta := math.Abs(float64(got[i]) - float64(want[i]))
		if math.IsNaN(delta) || delta > tolerance {
			t.Fatalf("output %d: got %.7g want %.7g (delta %.7g)", i, got[i], want[i], delta)
		}
		maxDelta = max(maxDelta, delta)
		if got[i] > got[bestGot] {
			bestGot = i
		}
		if want[i] > want[bestWant] {
			bestWant = i
		}
	}
	if bestGot != bestWant {
		t.Fatalf("argmax mismatch: GPU %d CPU %d", bestGot, bestWant)
	}
	return maxDelta
}
