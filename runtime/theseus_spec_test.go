package eosruntime

import (
	"math/rand"
	"testing"
)

func TestTheseusQuietLayerSelectionAndRidgeBridge(t *testing.T) {
	kls := []float64{0.01, 0.02, 0.005, 0.09, 0.015, 0.025, 0.01, 0.03, 0.02}
	boundaries := []int{0, 6} // preserve AttnRes boundary layers
	skip := SelectQuietLayers(kls, boundaries, 4, 0.035)
	for _, s := range skip {
		if s == 0 || s == 6 {
			t.Fatalf("boundary layer %d was skipped: %v", s, skip)
		}
		if kls[s] >= 0.035 {
			t.Fatalf("high-KL layer %d skipped: %f", s, kls[s])
		}
	}
	if len(skip) != 4 {
		t.Fatalf("expected 4 quiet layers, got %v", skip)
	}

	// Verify FP64 ridge bridge reduces MSE sharply on linear state mapping.
	rng := rand.New(rand.NewSource(11))
	const n, d = 64, 8
	trueW := make([]float64, d*d)
	for i := range trueW {
		trueW[i] = rng.NormFloat64() * 0.5
	}
	xs := make([][]float64, n)
	ys := make([][]float64, n)
	baseMSE := 0.0
	for s := 0; s < n; s++ {
		xs[s] = make([]float64, d)
		ys[s] = make([]float64, d)
		for i := 0; i < d; i++ {
			xs[s][i] = rng.NormFloat64()
		}
		for i := 0; i < d; i++ {
			for j := 0; j < d; j++ {
				ys[s][j] += xs[s][i] * trueW[i*d+j]
			}
			ys[s][i] += rng.NormFloat64() * 0.01
			diff := ys[s][i] - xs[s][i]
			baseMSE += diff * diff
		}
	}
	br, err := FitDUMERidgeBridge(xs, ys, 1e-4)
	if err != nil {
		t.Fatalf("FitDUMERidgeBridge: %v", err)
	}
	postMSE := 0.0
	for s := 0; s < n; s++ {
		yh := br.Apply(xs[s])
		for i := 0; i < d; i++ {
			diff := ys[s][i] - yh[i]
			postMSE += diff * diff
		}
	}
	t.Logf("DUME FP64 ridge bridge MSE: before=%.4f after=%.6f", baseMSE/n, postMSE/n)
	if postMSE >= baseMSE*0.01 {
		t.Fatalf("ridge bridge failed to reduce MSE: before=%f after=%f", baseMSE/n, postMSE/n)
	}
}

func TestTheseusLosslessSelfSpecDecode(t *testing.T) {
	// Deterministic target rule: next = (sum(history[-3:])*7 + len(history)) % 17.
	targetNext := func(hist []int) int {
		s := 0
		for i := max(0, len(hist)-3); i < len(hist); i++ {
			s += hist[i]
		}
		return (s*7 + len(hist)) % 17
	}
	// Draft agrees 75% of the time (imperfect 1-loop draft).
	draftNext := func(hist []int) int {
		if len(hist)%4 == 0 {
			return (targetNext(hist) + 1) % 17
		}
		return targetNext(hist)
	}
	prompt := []int{1, 3, 5}
	anchor := targetNext(prompt)

	// Solo target baseline.
	soloHist := append([]int(nil), prompt...)
	solo := make([]int, 0, 24)
	cur := anchor
	for len(solo) < 24 {
		solo = append(solo, cur)
		soloHist = append(soloHist, cur)
		cur = targetNext(soloHist)
	}

	dec := &TheseusSelfSpecDecoder{
		DraftLen:  4,
		DraftStep: draftNext,
		VerifyBatch: func(basePos int, batch []int) []int {
			preds := make([]int, len(batch))
			h := append([]int(nil), prompt...)
			for i := 0; i < len(solo) && len(h) < basePos; i++ {
				h = append(h, solo[i])
			}
			for i, tok := range batch {
				h = append(h, tok)
				preds[i] = targetNext(h)
			}
			return preds
		},
	}
	got, st, err := dec.Decode(prompt, anchor, 24, 999)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	if len(got) != len(solo) {
		t.Fatalf("len=%d want %d", len(got), len(solo))
	}
	for i := range solo {
		if got[i] != solo[i] {
			t.Fatalf("token mismatch at %d: got=%d want=%d", i, got[i], solo[i])
		}
	}
	t.Logf("Theseus lossless self-spec: rounds=%d accepted=%d/%d (%.1f%%) commits/round=%.2f max_abs=0.0",
		st.Rounds, st.Accepted, st.Drafted, st.AcceptanceRate*100, st.MeanCommitsPerRound)
}
