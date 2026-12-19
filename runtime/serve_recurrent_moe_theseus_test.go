package eosruntime

import "testing"

func TestRecurrentMoETheseusLosslessIntegration(t *testing.T) {
	cfg := DefaultRecurrentMoETheseusConfig()
	cfg.Boundaries = []int{0, 6, 12, 18}
	cfg.LayerKLs = make([]float64, 20)
	for i := range cfg.LayerKLs {
		cfg.LayerKLs[i] = 0.01 + float64(i%5)*0.004
	}
	cfg.LayerKLs[3] = 0.09 // high-KL layer must NOT be skipped

	targetNext := func(h []int) int {
		acc := 3
		for i := max(0, len(h)-4); i < len(h); i++ {
			acc = (acc*31 + h[i]*13 + i) % 29
		}
		return acc
	}

	var sawSkip []int
	dec := NewRecurrentMoETheseusDecoder(
		cfg,
		nil,
		func(h []int, skip []int) int {
			sawSkip = skip
			// Simulate 1-loop Quiet-9 draft agreeing ~80% of the time.
			if len(h)%5 == 0 {
				return (targetNext(h) + 1) % 29
			}
			return targetNext(h)
		},
		func(basePos int, batch []int) []int {
			preds := make([]int, len(batch))
			h := make([]int, 0, basePos+len(batch))
			prompt := []int{2, 5, 7, 11}
			h = append(h, prompt...)
			for len(h) < basePos {
				h = append(h, targetNext(h))
			}
			for i, tok := range batch {
				h = append(h, tok)
				preds[i] = targetNext(h)
			}
			return preds
		},
	)

	if len(sawSkip) == 0 && len(dec.SkipLayers) != cfg.MaxSkip {
		t.Fatalf("expected %d quiet skip layers, got %v", cfg.MaxSkip, dec.SkipLayers)
	}
	for _, s := range dec.SkipLayers {
		if s == 0 || s == 6 || s == 12 || s == 18 || s == 3 {
			t.Fatalf("protected/high-KL layer %d was skipped: %v", s, dec.SkipLayers)
		}
	}

	prompt := []int{2, 5, 7, 11}
	anchor := targetNext(prompt)
	solo := make([]int, 0, 28)
	soloH := append([]int(nil), prompt...)
	cur := anchor
	for len(solo) < 28 {
		solo = append(solo, cur)
		soloH = append(soloH, cur)
		cur = targetNext(soloH)
	}

	got, st, err := dec.Decode(prompt, anchor, 28, 999)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	for i := range solo {
		if got[i] != solo[i] {
			t.Fatalf("mismatch at %d: got=%d want=%d", i, got[i], solo[i])
		}
	}
	t.Logf("RecurrentMoE Theseus: skip=%v rounds=%d accepted=%d/%d (%.1f%%) commits/round=%.2f max_abs=0.0",
		dec.SkipLayers, st.Rounds, st.Accepted, st.Drafted, st.AcceptanceRate*100, st.MeanCommitsPerRound)
}
