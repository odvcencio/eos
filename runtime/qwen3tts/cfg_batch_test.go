package qwen3tts

import (
	"context"
	"math"
	"slices"
	"testing"
)

// recordingDualStepper wraps cpuQwen3Stepper to count single vs dual forward calls
// and verify Talker CFG dispatch and kill-switch fallback behavior.
type recordingDualStepper struct {
	inner       *cpuQwen3Stepper
	slot        int
	slots       [2]*cpuQwen3Stepper
	singleCalls int
	dualCalls   int
	emulateDual bool
}

func newRecordingDualStepper(t *testing.T, spec Qwen3StepperSpec, emulateDual bool) *recordingDualStepper {
	t.Helper()
	s0, err := newCPUQwen3Stepper(spec)
	if err != nil {
		t.Fatalf("newCPUQwen3Stepper(0): %v", err)
	}
	s1, err := newCPUQwen3Stepper(spec)
	if err != nil {
		t.Fatalf("newCPUQwen3Stepper(1): %v", err)
	}
	return &recordingDualStepper{
		inner:       s0,
		slots:       [2]*cpuQwen3Stepper{s0, s1},
		emulateDual: emulateDual,
	}
}

func (r *recordingDualStepper) SetActiveCache(slot int) error {
	r.slot = slot
	r.inner = r.slots[slot]
	return nil
}

func (r *recordingDualStepper) ResetCache(slot int) {
	r.slots[slot].Reset()
}

func (r *recordingDualStepper) ForwardEmbeddings(embeds []float32, computeLogits bool) ([]float32, []float32, error) {
	r.singleCalls++
	return r.inner.ForwardEmbeddings(embeds, computeLogits)
}

func (r *recordingDualStepper) ForwardEmbeddingsDual(embed0, embed1 []float32, computeLogits bool) ([]float32, []float32, []float32, []float32, error) {
	r.dualCalls++
	l0, h0, err := r.slots[0].ForwardEmbeddings(embed0, computeLogits)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	l1, h1, err := r.slots[1].ForwardEmbeddings(embed1, computeLogits)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	return l0, h0, l1, h1, nil
}

func (r *recordingDualStepper) Reset()                  { r.inner.Reset() }
func (r *recordingDualStepper) SeqLen() int             { return r.inner.SeqLen() }
func (r *recordingDualStepper) Snapshot() (any, error)  { return r.inner.Snapshot() }
func (r *recordingDualStepper) Restore(snap any) error  { return r.inner.Restore(snap) }
func (r *recordingDualStepper) Close() error            { return nil }

func TestDualBatchStepperCFGParityAndKillSwitch(t *testing.T) {
	cfg, weights := makeSyntheticFixture(t, 16, 16, 4, 16, "custom_voice", "1b7")
	spec := Qwen3StepperSpec{
		HiddenSize:        cfg.Talker.HiddenSize,
		IntermediateSize:  cfg.Talker.IntermediateSize,
		NumLayers:         cfg.Talker.NumHiddenLayers,
		NumAttentionHeads: cfg.Talker.NumAttentionHeads,
		NumKeyValueHeads:  cfg.Talker.NumKeyValueHeads,
		HeadDim:           cfg.Talker.HeadDim,
		RMSNormEps:        cfg.Talker.RMSNormEps,
		RopeTheta:         cfg.Talker.RopeTheta,
		HasQKNorm:         true,
		Layers:            weights.Talker.Layers,
		FinalNorm:         weights.Talker.FinalNorm,
		LMHead:            &weights.Talker.CodecHead,
	}

	cfgScale := 1.5
	doSample := false
	req := SynthesisRequest{
		Text:             "Hello world!",
		Language:         "english",
		Speaker:          "serena",
		Instruct:         "bright warm",
		NegInstruct:      "monotone",
		CFGScale:         &cfgScale,
		DoSample:         &doSample,
		Seed:             123,
		MaxNewTokens:     5,
		MinNewTokens:     5,
		FirstChunkFrames: 5,
		ChunkFrames:      5,
	}

	// 1. Dual batch path (default when DualBatchStepper is implemented).
	t.Setenv("EOS_Q3T_NO_DUAL_CFG", "")
	engDual, err := NewEngineFromParts(cfg, weights, mockTokenizer{})
	if err != nil {
		t.Fatalf("NewEngineFromParts dual: %v", err)
	}
	defer engDual.Close()
	recDual := newRecordingDualStepper(t, spec, true)
	engDual.SetTalkerBackend(recDual, "rec-dual")

	pcmDual, codesDual, statsDual, err := engDual.Synthesize(context.Background(), req)
	if err != nil {
		t.Fatalf("Synthesize dual: %v", err)
	}
	if recDual.dualCalls != statsDual.Frames-1 {
		t.Fatalf("dualCalls=%d, want %d (frames=%d)", recDual.dualCalls, statsDual.Frames-1, statsDual.Frames)
	}

	// 2. Kill-switch serial fallback (EOS_Q3T_NO_DUAL_CFG=1).
	t.Setenv("EOS_Q3T_NO_DUAL_CFG", "1")
	engSerial, err := NewEngineFromParts(cfg, weights, mockTokenizer{})
	if err != nil {
		t.Fatalf("NewEngineFromParts serial: %v", err)
	}
	defer engSerial.Close()
	recSerial := newRecordingDualStepper(t, spec, false)
	engSerial.SetTalkerBackend(recSerial, "rec-serial")

	pcmSerial, codesSerial, statsSerial, err := engSerial.Synthesize(context.Background(), req)
	if err != nil {
		t.Fatalf("Synthesize serial: %v", err)
	}
	if recSerial.dualCalls != 0 {
		t.Fatalf("kill-switch EOS_Q3T_NO_DUAL_CFG=1 still invoked ForwardEmbeddingsDual %d times", recSerial.dualCalls)
	}
	if recSerial.singleCalls < recDual.singleCalls+2*recDual.dualCalls {
		t.Fatalf("expected serial singleCalls (%d) >= dual singleCalls (%d) + 2*dualCalls (%d)",
			recSerial.singleCalls, recDual.singleCalls, recDual.dualCalls)
	}

	// Exact parity between dual and serial CFG outputs.
	if statsDual.Frames != statsSerial.Frames {
		t.Fatalf("frame mismatch: dual=%d serial=%d", statsDual.Frames, statsSerial.Frames)
	}
	if !slices.Equal(codesDual, codesSerial) {
		t.Fatalf("CFG codes mismatch between dual and serial paths:\n  dual:   %v\n  serial: %v", codesDual, codesSerial)
	}
	if !slices.Equal(pcmDual, pcmSerial) {
		t.Fatalf("CFG PCM mismatch between dual and serial paths")
	}

	// 3. Direct check that DualBatchStepper produces bit-identical logits/hidden vs serial CPU stepper.
	sDual := newRecordingDualStepper(t, spec, true)
	sRef0, err := newCPUQwen3Stepper(spec)
	if err != nil {
		t.Fatalf("sRef0: %v", err)
	}
	sRef1, err := newCPUQwen3Stepper(spec)
	if err != nil {
		t.Fatalf("sRef1: %v", err)
	}
	H := spec.HiddenSize
	e0 := make([]float32, H)
	e1 := make([]float32, H)
	for i := 0; i < H; i++ {
		e0[i] = float32(math.Sin(float64(i)*0.17 + 0.3))
		e1[i] = float32(math.Cos(float64(i)*0.23 - 0.5))
	}
	dl0, dh0, dl1, dh1, err := sDual.ForwardEmbeddingsDual(e0, e1, true)
	if err != nil {
		t.Fatalf("ForwardEmbeddingsDual: %v", err)
	}
	rl0, rh0, err := sRef0.ForwardEmbeddings(e0, true)
	if err != nil {
		t.Fatalf("sRef0: %v", err)
	}
	rl1, rh1, err := sRef1.ForwardEmbeddings(e1, true)
	if err != nil {
		t.Fatalf("sRef1: %v", err)
	}
	for _, pair := range []struct {
		name string
		a, b []float32
	}{
		{"logits0", dl0, rl0},
		{"hidden0", dh0, rh0},
		{"logits1", dl1, rl1},
		{"hidden1", dh1, rh1},
	} {
		for i := range pair.a {
			if pair.a[i] != pair.b[i] {
				t.Fatalf("%s[%d] mismatch: %g vs %g", pair.name, i, pair.a[i], pair.b[i])
			}
		}
	}
}
