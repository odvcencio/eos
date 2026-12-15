package eosruntime

import (
	"math"
	"path/filepath"
	"runtime"
	"testing"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/metal"
	"m31labs.dev/eos/runtime/backends/vulkan"
)

// Exercise the production device, including both transposed products used in backward.
func TestDeviceLMMaskedGradients(t *testing.T) {
	open := vulkan.NewMatMulAccelerator
	if runtime.GOOS == "darwin" {
		open = metal.NewMatMulAccelerator
	}
	dev, err := open()
	if err != nil {
		t.Fatal(err)
	}
	if dev == nil {
		t.Skip("no Metal or Vulkan compute device")
	}
	defer dev.Close()
	tokJSON, tok, err := TrainByteBPETokenizer(ByteBPETrainConfig{Texts: []string{"red blue green"}, VocabSize: 280, MinFreq: 1, SpecialTokens: DefaultCodeSpecialTokens(), Workers: 1})
	if err != nil {
		t.Fatal(err)
	}
	c := backend.FastTransformerConfig{VocabSize: tok.VocabSize(), ModelDim: 8, FFNDim: 16, NumLayers: 1, NumQHeads: 2, NumKVHeads: 1, TieEmbeddings: true, NormEps: 1e-6, RoPEBase: 10000, Beta1: .9, Beta2: .95, AdamEps: 1e-8, LearningRate: .01}
	e := newDeviceLM(c, 42, dev)
	// Larger initial weights make the finite differences resolvable in float32.
	for _, p := range e.params {
		if p.w.rows > 1 {
			for i := range p.w.x {
				p.w.x[i] *= 8
			}
		}
	}
	tokens := []int32{2, 4, 1, 6}
	targets := []int32{-100, -100, 6, 3}
	loss, n, err := e.AccumulateGradients(tokens, targets, 1, 4)
	if err != nil || n != 2 {
		t.Fatalf("masked batch: %d %v", n, err)
	}
	for _, p := range e.params {
		i := 0
		for j, g := range p.w.grad {
			if math.Abs(float64(g)) > math.Abs(float64(p.w.grad[i])) {
				i = j
			}
		}
		orig := p.w.x[i]
		const delta = .002
		eval := func(v float32) float32 {
			p.w.x[i] = v
			l, _, err := e.EvalLoss(tokens, targets, 1, 4)
			if err != nil {
				t.Fatal(err)
			}
			return l
		}
		fd := (eval(orig+delta) - eval(orig-delta)) / (2 * delta)
		p.w.x[i] = orig
		g := p.w.grad[i]
		if math.Abs(float64(g-fd)) > .0005+.02*math.Abs(float64(fd)) {
			t.Errorf("%s[%d] gradient %g, finite difference %g", p.name, i, g, fd)
		}
	}
	if _, err = e.StepOptimizer(1); err != nil {
		t.Fatal(err)
	}
	fitted, _, err := e.EvalLoss(tokens, targets, 1, 4)
	if err != nil || fitted >= loss {
		t.Fatalf("loss %g -> %g: %v", loss, fitted, err)
	}
	// Compare the trainer loss with independent inference after sealing the trained weights.
	eosID, _ := tok.EOSTokenID()
	cfg := DecoderConfig{ModelType: "eos_tlm", VocabSize: c.VocabSize, HiddenSize: c.ModelDim, IntermediateSize: c.FFNDim, NumHiddenLayers: 1, NumAttentionHeads: 2, NumKeyValueHeads: 1, HeadDim: 4, MaxPositionEmbeddings: 32, RMSNormEps: float64(c.NormEps), RopeTheta: float64(c.RoPEBase), TieWordEmbeddings: true, EOSTokenID: &eosID}
	w, _ := e.ExportWeightsF32()
	modelPath := filepath.Join(t.TempDir(), "device.mll")
	if _, err := ExportDecoderModelToMLL(ExportDecoderMLLOptions{OutPath: modelPath, Config: cfg, Weights: w, TokenizerJSON: tokJSON, WeightFormat: WeightFormatF32}); err != nil {
		t.Fatal(err)
	}
	pkg, err := LoadPretrainedLMPackage(modelPath)
	if err != nil {
		t.Fatal(err)
	}
	defer pkg.Model.Close()
	var servedLoss float64
	for i, id := range targets {
		if id < 0 {
			continue
		}
		cache, err := pkg.Model.NewKVCache(KVCacheModeDense, 0, len(tokens))
		if err != nil {
			t.Fatal(err)
		}
		logits, err := pkg.Model.Prefill(tokens[:i+1], cache)
		if err != nil {
			t.Fatal(err)
		}
		servedLoss += crossEntropyNLL(logits, id) / float64(n)
	}
	if math.Abs(servedLoss-float64(fitted)) > 1e-4 {
		t.Fatalf("served NLL %g vs training %g", servedLoss, fitted)
	}
	path := filepath.Join(t.TempDir(), "portable.ckpt")
	if err = e.ExportCheckpoint(path); err != nil {
		t.Fatal(err)
	}
	second := newDeviceLM(c, 907, dev)
	if err = second.LoadCheckpoint(path); err != nil {
		t.Fatal(err)
	}
	for _, m := range []*deviceLM{e, second} {
		if _, err := m.TrainStep(tokens, targets, 1, 4); err != nil {
			t.Fatal(err)
		}
	}
	a, _, err := e.EvalLoss(tokens, targets, 1, 4)
	if err != nil {
		t.Fatal(err)
	}
	b, _, err := second.EvalLoss(tokens, targets, 1, 4)
	if err != nil || math.Abs(float64(a-b)) > 1e-6 {
		t.Fatalf("checkpoint loss %g vs %g: %v", a, b, err)
	}
	t.Logf("%s: %d matmul calls, masked loss %g -> %g", dev.Backend(), dev.Stats().RunCalls, loss, fitted)
}
