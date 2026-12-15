package eosruntime

import (
	"context"
	"errors"
	"strings"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

type probeContinuationFake struct {
	backend.RecurrentMoERoutedDecodeSession
	sign  float32
	err   error
	calls int
}

func (f *probeContinuationFake) ForwardResidentContinuation(lastStreams, input, rotary []float32, embeddings [][]float32) error {
	f.calls++
	if f.err != nil {
		return f.err
	}
	if len(lastStreams) > 0 {
		lastStreams[0] = f.sign
	}
	return nil
}

func TestRecurrentMoEProbeValidation(t *testing.T) {
	for _, tc := range []struct {
		text string
		ok   bool
	}{
		{"x", true},
		{"Alice Johnson", true},
		{strings.Repeat("a", 512), true},
		{"", false},
		{" ", false},
		{" x", false},
		{"x ", false},
		{"a\tb", false},
		{"a\nb", false},
		{"café", false},
		{"\x7f", false},
		{"<|im_start|>", false},
		{"a|>", false},
		{strings.Repeat("a", 513), false},
	} {
		err := validateRecurrentMoEProbe(tc.text)
		if tc.ok && err != nil {
			t.Fatalf("validateRecurrentMoEProbe(%q) = %v, want nil", tc.text, err)
		}
		if !tc.ok && err == nil {
			t.Fatalf("validateRecurrentMoEProbe(%q) = nil, want error", tc.text)
		}
	}
}

func probeTestModel(t *testing.T, vocab int) *RecurrentMoETextModel {
	t.Helper()
	model := &RecurrentMoETextModel{prefillBlockSize: 128}
	model.cfg.HiddenSize = 2
	model.cfg.ResidualStreams = 1
	model.cfg.MaxPositions = 256
	model.cfg.VocabSize = vocab
	model.mixer = recurrentMoEResidual{streams: 1, eps: 1e-5, norm: []float32{1, 1}, mixDown: &LinearWeight{}, mixUp: &LinearWeight{}}
	model.read = func(name string, index *int64) (SafeTensorData, error) {
		if name != "model.language_model.embed_tokens.weight" || index == nil {
			t.Fatalf("unexpected tensor %q", name)
		}
		return SafeTensorData{DType: "F32", Shape: []int64{2}, Bytes: make([]byte, 8)}, nil
	}
	return model
}

func TestRecurrentMoEProbeHidden(t *testing.T) {
	errRestore := errors.New("restore rejected")
	errBackend := errors.New("backend failure")
	for _, tc := range []struct {
		name       string
		sign       float32
		cancel     bool
		capacity   int
		restoreErr error
		backendErr error
		wantErr    error
		wantAnyErr bool
		wantCalls  int
		restored   bool
	}{
		{"success", 1, false, 256, nil, nil, nil, false, 1, true},
		{"restore failure", 1, false, 256, errRestore, nil, errRestore, false, 1, true},
		{"backend failure", 1, false, 256, nil, errBackend, errBackend, false, 1, true},
		{"canceled", 1, true, 256, nil, nil, context.Canceled, false, 0, false},
		{"capacity exceeded", 1, false, 3, nil, nil, nil, true, 0, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := draftTestFixtureFor(t)
			model := probeTestModel(t, f.vocab)
			delta := &semanticTailFakeDelta{restoreErr: tc.restoreErr}
			fake := &probeContinuationFake{sign: tc.sign, err: tc.backendErr}
			device := &recurrentMoEDeviceDecode{delta: delta, routed: fake}
			state := &RecurrentMoETextState{model: model, position: 2}
			ctx := t.Context()
			if tc.cancel {
				c, cancel := context.WithCancel(ctx)
				cancel()
				ctx = c
			}
			hidden, err := model.probeHidden(ctx, "xy", f.tok, state, device, tc.capacity)
			if tc.wantErr != nil {
				if !errors.Is(err, tc.wantErr) {
					t.Fatalf("err = %v, want %v", err, tc.wantErr)
				}
			} else if tc.wantAnyErr {
				if err == nil {
					t.Fatal("err = nil, want error")
				}
			} else if err != nil {
				t.Fatalf("err = %v", err)
			}
			if err == nil && len(hidden) != 2 {
				t.Fatalf("hidden = %v, want len 2", hidden)
			}
			if err != nil && hidden != nil {
				t.Fatalf("hidden = %v on error, want nil", hidden)
			}
			if delta.calls != tc.wantCalls || fake.calls != tc.wantCalls {
				t.Fatalf("checkpoint calls = %d, continuation calls = %d, want %d", delta.calls, fake.calls, tc.wantCalls)
			}
			if delta.restored != tc.restored {
				t.Fatalf("restored = %v, want %v", delta.restored, tc.restored)
			}
			if tc.wantCalls == 0 {
				if delta.released {
					t.Fatal("released without checkpoint")
				}
			} else if !delta.released || delta.prefix != 2 {
				t.Fatalf("released = %v, prefix = %d, want true/2", delta.released, delta.prefix)
			}
			if state.position != 2 || state.failed {
				t.Fatalf("shared state mutated: position=%d failed=%v", state.position, state.failed)
			}
		})
	}
}
