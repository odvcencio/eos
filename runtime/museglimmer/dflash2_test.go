package museglimmer

import "testing"

func TestCandidateSelector(t *testing.T) {
	s, err := NewSyntheticCandidateSelector(2, 4, 1, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	s.W1 = []float32{1, 0}
	s.W2 = []float32{0, 0, 0, 0}
	ids, scores, err := s.Shortlist([]float32{1, 2}, 3)
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) != 3 || ids[0] != 0 || ids[1] != 1 || ids[2] != 2 || scores[0] != scores[1] {
		t.Fatalf("tie order: %v %v", ids, scores)
	}
	s.W2 = []float32{1, 0, 0, 0}
	ids, _, err = s.Shortlist([]float32{1, 0}, 2)
	if err != nil {
		t.Fatal(err)
	}
	head := []float32{2, 3, 4, 5, 6, 7, 8, 9}
	exact, err := s.ScoreShortlist([]float32{2, 1}, head, ids)
	if err != nil {
		t.Fatal(err)
	}
	for i, id := range ids {
		want := 2*head[id*2] + head[id*2+1]
		if exact[i] != want {
			t.Fatalf("id %d: got %v want %v", id, exact[i], want)
		}
	}
}

func TestDFlash2Propose(t *testing.T) {
	cfg := DefaultGlimmer15AssistantConfig()
	cfg.HiddenSize = 32
	cfg.VocabSize = 128
	cfg.DFlashConfig.SelectorRank = 4
	cfg.DFlashConfig.SelectorTopK = 4
	cfg.DFlashConfig.ConvGroupSize = 4
	d, err := NewSyntheticDFlash2Drafter(cfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	taps := map[int][][]float32{}
	for _, id := range cfg.DFlashConfig.TargetLayerIDs {
		taps[id] = [][]float32{make([]float32, 32)}
	}
	got, err := d.Propose(make([]float32, 32), taps)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != cfg.DFlashConfig.BlockSize-1 {
		t.Fatalf("got %d proposals", len(got))
	}
}

func TestVerifyDraftBlock(t *testing.T) {
	logits := func(ids ...int) [][]float32 {
		out := make([][]float32, len(ids))
		for i, id := range ids {
			out[i] = make([]float32, 5)
			out[i][id] = 1
		}
		return out
	}
	for _, tc := range []struct {
		draft, want  []int
		bonus, count int
		targets      []int
	}{{[]int{1, 2}, []int{1, 2}, 3, 2, []int{1, 2, 3}}, {[]int{1, 4}, []int{1}, 2, 1, []int{1, 2}}, {[]int{4, 3}, nil, 1, 0, []int{1, 2}}} {
		accepted, bonus, count := VerifyDraftBlock(tc.draft, logits(tc.targets...))
		if count != tc.count || bonus != tc.bonus || len(accepted) != len(tc.want) {
			t.Fatalf("got %v %d %d", accepted, bonus, count)
		}
		for i := range accepted {
			if accepted[i] != tc.want[i] {
				t.Fatal(accepted)
			}
		}
	}
}
