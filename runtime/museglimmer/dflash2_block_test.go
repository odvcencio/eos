package museglimmer

import (
	"errors"
	"math"
	"slices"
	"testing"
)

func TestDraftBlockRoPEPosition(t *testing.T) {
	x := []float32{1, 0}
	draftRoPEAt(x, 10, 2)
	if math.Abs(float64(x[0])-math.Cos(2)) > 1e-6 || math.Abs(float64(x[1])-math.Sin(2)) > 1e-6 {
		t.Fatalf("rotated vector %v", x)
	}
}

func TestDFlash2TemporalFilter(t *testing.T) {
	c := AssistantConfig{HiddenSize: 2, DFlashConfig: DFlash2Config{ConvKernelSize: 2, ConvGroupSize: 2}}
	conv := draftConv{base: []float32{1, 2, 3, 4, 5, 6, 7, 8}}
	x := [][]float32{{1, 2}, {3, 4}}
	delta := [][]float32{{0, 0, 1, 2}, {2, 1, 0, 0}}
	in := conv.filter(x, delta, 0, c)
	out := conv.filter(x, delta, 1, c)
	if !slices.Equal(in[0], []float32{1, 4}) || !slices.Equal(in[1], []float32{13, 26}) ||
		!slices.Equal(out[0], []float32{6, 14}) || !slices.Equal(out[1], []float32{22, 40}) {
		t.Fatalf("grouped input %v, output %v", in, out)
	}
}

func TestDFlash2MaskedTarget(t *testing.T) {
	d, err := LoadDFlash2Assistant(tinyDFlashCheckpoint(t, "", "", false))
	if err != nil {
		t.Fatal(err)
	}
	d.Config.DFlashConfig.MaskTokenID = 12
	d.Config.DFlashConfig.BlockSize = 4
	anchor, taps := draftInputs(16, 2)
	mask := slices.Clone(taps[0])
	want := d.draftRows(anchor, mask, taps, 3)
	if len(want) != 4 || slices.Equal(want[1], want[2]) || slices.Equal(want[0], want[1]) {
		t.Fatalf("invalid anchor and mask rows %v", want)
	}
	if d.draftRows(anchor, mask[:15], taps, 3) != nil || d.draftRows(anchor, mask, taps, 4) != nil {
		t.Fatal("accepted invalid mask or oversized block")
	}
	if err := d.QuantizeINT8(); err != nil {
		t.Fatal(err)
	}
	embed := func(id int) ([]float32, error) {
		if id != 12 {
			t.Fatalf("mask token %d", id)
		}
		return mask, nil
	}
	history := []int{1, 7}
	for _, n := range []int{8, 1, 3} {
		pos := 0
		logits := func(h []float32) ([]float32, error) {
			pos++
			if n >= 3 && !(cosine(h, want[pos]) >= .999) {
				t.Fatalf("proposal slot %d did not match its mask row", pos)
			}
			out := make([]float32, d.Config.VocabSize)
			out[pos] = 100
			return out, nil
		}
		got, err := proposeWithTarget(d, anchor, taps, history, n, 13, embed, logits, 1)
		if err != nil || pos != min(n, 3) || !slices.Equal(got, []int{1, 2, 3}[:pos]) {
			t.Fatalf("limit %d, positions %d, draft %v, err %v", n, pos, got, err)
		}
	}
	failure := errors.New("target unavailable")
	_, err = proposeWithTarget(d, anchor, taps, history, 1, 13, embed, func([]float32) ([]float32, error) { return nil, failure }, 1)
	if !errors.Is(err, failure) {
		t.Fatalf("target error %v", err)
	}
}

func TestDFlash2CandidateTransition(t *testing.T) {
	d := &RealDFlash2Drafter{
		Config:     AssistantConfig{VocabSize: 3, DFlashConfig: DFlash2Config{SelectorTopK: 2, SelectorRank: 1}},
		hiddenProj: draftLinear{realLinear: realLinear{rows: 1, cols: 1}, f32: []float32{1}},
		predBook:   []float32{1, -1, 1}, succBook: []float32{0, 1, 100},
	}
	h := []float32{1}
	logits := []float32{10, 8, 1}
	// The lowest unary score cannot win, even with a huge transition.
	first := d.selectCandidate(h, logits, 0, .25)
	if first != 1 || d.selectCandidate(h, logits, first, .25) != 0 || d.selectCandidate(h, logits, 0, 1) != 0 {
		t.Fatalf("unexpected predecessor or target scaling behavior, first %d", first)
	}
	logits[2] = float32(math.NaN())
	if d.selectCandidate(h, logits, 0, 1) >= 0 {
		t.Fatal("proposed a token for non-finite scores")
	}
}
