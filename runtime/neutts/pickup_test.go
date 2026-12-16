package neutts

import (
	"slices"
	"testing"

	eosruntime "m31labs.dev/eos/runtime"
)

func TestShortReactionStop(t *testing.T) {
	for _, tt := range []struct {
		short bool
		step  int
		want  int32
	}{
		{true, 9, 100}, {true, 10, 101}, {false, 10, 100}, {false, 49, 100}, {false, 50, 101},
	} {
		got, err := sampleWithMinimum([]float32{0, 100}, 100, 101, tt.step, 42, Line{short: tt.short}.minimum())
		if err != nil || got != tt.want {
			t.Errorf("%+v: got %d, %v", tt, got, err)
		}
	}
}

func TestPickupReference(t *testing.T) {
	a := &Air{model: &eosruntime.DecoderModel{Config: eosruntime.DecoderConfig{MaxPositionEmbeddings: 100}}, maxTokens: 80, speech: map[int32]uint16{7: 22, 8: 31}}
	samples := make([]float32, 10*FrameSamples)
	for i := 3 * FrameSamples; i < 7*FrameSamples; i++ {
		samples[i] = .1
	}
	take := performance{tokens: []int32{8, 7, 7, 8, 8, 7, 7, 8, 8, 8}, complete: true}
	if !take.trim(samples) || len(take.tokens) != 6 {
		t.Fatalf("wrong reference trim %+v", take)
	}
	l := Line{pickup: true, Prompt: []int32{3}, pickupPrompt: []int32{1, 2}}
	got, codes, err := a.withPickup(l, &take)
	if err != nil || !slices.Equal(got.Prompt, []int32{1, 2, 7, 7, 8, 8, 7, 7}) || !slices.Equal(codes, []uint16{22, 22, 31, 31, 22, 22}) {
		t.Fatalf("unmatched model and codec context %v %v %v", got, codes, err)
	}
	if !slices.Equal(l.Prompt, []int32{3}) {
		t.Fatal("mutated source")
	}
	a.maxTokens = 50
	if _, _, err := a.withPickup(l, &take); err == nil {
		t.Fatal("insufficient context accepted")
	}
	clear(samples)
	if take.trim(samples[:6*FrameSamples]) || take.complete || len(take.tokens) != 0 {
		t.Fatal("retained silent context")
	}
}

func TestPickupRetriesAreBounded(t *testing.T) {
	l := Line{pickup: true, short: true}
	for _, want := range []string{"silent_pickup", "silent_short"} {
		if got, err := l.retryReason(false, true); got != want || err != nil {
			t.Fatalf("got %q %v, want %q", got, err, want)
		}
	}
	if _, err := l.retryReason(false, true); err == nil {
		t.Fatal("published silence")
	}
	l = Line{pickup: true}
	if got, err := l.retryReason(true, false); got != "truncated_pickup" || err != nil || l.pickup {
		t.Fatal("did not reset truncated pickup")
	}
	if got, err := l.retryReason(true, true); got != "" || err != nil {
		t.Fatal("retried successful synthesis")
	}
}
