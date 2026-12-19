package eosruntime

import (
	"errors"
	"math"
	"sort"
)

// SelectQuietLayers implements Quiet-K non-boundary sliding-window layer selection
// (preserving AttnRes / loop boundary layers). Only layers whose KL drift is strictly
// below klThreshold and that are not listed in boundaries are eligible for skipping.
func SelectQuietLayers(layerKLs []float64, boundaries []int, maxSkip int, klThreshold float64) []int {
	if maxSkip <= 0 || len(layerKLs) == 0 {
		return nil
	}
	bound := make(map[int]bool, len(boundaries))
	for _, b := range boundaries {
		bound[b] = true
	}
	type cand struct {
		idx int
		kl  float64
	}
	cands := make([]cand, 0, len(layerKLs))
	for i, kl := range layerKLs {
		if bound[i] || math.IsNaN(kl) || kl >= klThreshold {
			continue
		}
		cands = append(cands, cand{idx: i, kl: kl})
	}
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].kl == cands[j].kl {
			return cands[i].idx < cands[j].idx
		}
		return cands[i].kl < cands[j].kl
	})
	if len(cands) > maxSkip {
		cands = cands[:maxSkip]
	}
	out := make([]int, len(cands))
	for i, c := range cands {
		out[i] = c.idx
	}
	sort.Ints(out)
	return out
}

// DUMERidgeBridge holds a closed-form FP64 ridge regression projection
// W = (X^T X + lambda*I)^-1 X^T Y mapping 1-loop draft states to full-loop states.
type DUMERidgeBridge struct {
	Dim    int
	Lambda float64
	W      []float64 // row-major [Dim, Dim]: y_hat = x @ W
}

// FitDUMERidgeBridge solves (X^T X + lambda*I) W = X^T Y in FP64 via Gauss-Jordan
// elimination with partial pivoting.
func FitDUMERidgeBridge(draftStates, targetStates [][]float64, lambda float64) (*DUMERidgeBridge, error) {
	n := len(draftStates)
	if n == 0 || n != len(targetStates) {
		return nil, errors.New("theseus: draftStates and targetStates must be non-empty and equal length")
	}
	d := len(draftStates[0])
	if d == 0 || len(targetStates[0]) != d {
		return nil, errors.New("theseus: invalid hidden dimension")
	}
	if lambda <= 0 {
		lambda = 1e-3
	}

	// Build augmented matrix [A | B] where A = X^T X + lambda*I, B = X^T Y.
	cols := 2 * d
	aug := make([]float64, d*cols)
	for i := 0; i < d; i++ {
		aug[i*cols+i] = lambda
	}
	for s := 0; s < n; s++ {
		x := draftStates[s]
		y := targetStates[s]
		if len(x) != d || len(y) != d {
			return nil, errors.New("theseus: mismatched row dimension")
		}
		for i := 0; i < d; i++ {
			xi := x[i]
			row := aug[i*cols:]
			for j := 0; j < d; j++ {
				row[j] += xi * x[j]
				row[d+j] += xi * y[j]
			}
		}
	}

	// Gauss-Jordan elimination with partial pivoting.
	for col := 0; col < d; col++ {
		pivRow := col
		pivAbs := math.Abs(aug[col*cols+col])
		for r := col + 1; r < d; r++ {
			if v := math.Abs(aug[r*cols+col]); v > pivAbs {
				pivAbs = v
				pivRow = r
			}
		}
		if pivAbs < 1e-15 {
			return nil, errors.New("theseus: singular normal matrix (increase lambda)")
		}
		if pivRow != col {
			for c := 0; c < cols; c++ {
				aug[col*cols+c], aug[pivRow*cols+c] = aug[pivRow*cols+c], aug[col*cols+c]
			}
		}
		invPiv := 1.0 / aug[col*cols+col]
		for c := col; c < cols; c++ {
			aug[col*cols+c] *= invPiv
		}
		for r := 0; r < d; r++ {
			if r == col {
				continue
			}
			f := aug[r*cols+col]
			if f == 0 {
				continue
			}
			for c := col; c < cols; c++ {
				aug[r*cols+c] -= f * aug[col*cols+c]
			}
		}
	}

	W := make([]float64, d*d)
	for i := 0; i < d; i++ {
		copy(W[i*d:(i+1)*d], aug[i*cols+d:i*cols+2*d])
	}
	return &DUMERidgeBridge{Dim: d, Lambda: lambda, W: W}, nil
}

// Apply maps draft state x to bridged state x @ W in FP64.
func (b *DUMERidgeBridge) Apply(x []float64) []float64 {
	if b == nil || len(x) != b.Dim {
		return append([]float64(nil), x...)
	}
	out := make([]float64, b.Dim)
	for i := 0; i < b.Dim; i++ {
		xi := x[i]
		row := b.W[i*b.Dim:]
		for j := 0; j < b.Dim; j++ {
			out[j] += xi * row[j]
		}
	}
	return out
}

// TheseusStats tracks lossless self-speculative decoding efficiency.
type TheseusStats struct {
	Rounds              int     `json:"rounds"`
	Drafted             int     `json:"drafted"`
	Accepted            int     `json:"accepted"`
	Committed           int     `json:"committed"`
	AcceptanceRate      float64 `json:"acceptance_rate"`
	MeanCommitsPerRound float64 `json:"mean_commits_per_round"`
}

// TheseusSelfSpecDecoder executes Theseus 2.0 lossless self-speculative decoding:
// draft K tokens using a 1-loop / Quiet-layer-skipped pass, verify all K+1 tokens
// in one full N-loop batch pass, and commit exact greedy matches + bonus token.
type TheseusSelfSpecDecoder struct {
	DraftLen   int
	SkipLayers []int
	Bridge     *DUMERidgeBridge
	// DraftStep runs the fast 1-loop (skipping SkipLayers) to propose next greedy token.
	DraftStep func(history []int) int
	// VerifyBatch runs the full N-loop pass on batch [anchor, d0, d1, ...] at basePos
	// and returns greedy target argmax tokens of length len(batch).
	VerifyBatch func(basePos int, batch []int) []int
}

// Decode generates up to maxTokens starting from promptIDs with zero target drift (max_abs == 0.0).
func (d *TheseusSelfSpecDecoder) Decode(promptIDs []int, anchorTok int, maxTokens int, eosID int) ([]int, TheseusStats, error) {
	if d == nil || d.DraftStep == nil || d.VerifyBatch == nil {
		return nil, TheseusStats{}, errors.New("theseus: DraftStep and VerifyBatch are required")
	}
	draftLen := d.DraftLen
	if draftLen <= 0 {
		draftLen = 4
	}
	history := append([]int(nil), promptIDs...)
	gen := make([]int, 0, maxTokens)
	var st TheseusStats

	cur := anchorTok
	for len(gen) < maxTokens {
		gen = append(gen, cur)
		history = append(history, cur)
		if cur == eosID || len(gen) >= maxTokens {
			break
		}
		rem := maxTokens - len(gen)
		k := draftLen
		if rem-1 < k {
			k = rem - 1
		}
		if k <= 0 {
			k = 0
		}
		draft := make([]int, 0, k)
		draftHist := make([]int, len(history), len(history)+k)
		copy(draftHist, history)
		for i := 0; i < k; i++ {
			dt := d.DraftStep(draftHist)
			draft = append(draft, dt)
			draftHist = append(draftHist, dt)
		}

		batch := make([]int, 1+len(draft))
		batch[0] = cur
		copy(batch[1:], draft)
		preds := d.VerifyBatch(len(history)-1, batch)
		if len(preds) != len(batch) {
			return gen, st, errors.New("theseus: VerifyBatch returned wrong prediction count")
		}

		st.Rounds++
		st.Drafted += len(draft)
		accepted := 0
		stopped := false
		for i := 0; i < len(draft); i++ {
			if preds[i] == draft[i] {
				accepted++
				gen = append(gen, draft[i])
				history = append(history, draft[i])
				if draft[i] == eosID || len(gen) >= maxTokens {
					stopped = true
					break
				}
			} else {
				cur = preds[i]
				break
			}
		}
		if stopped {
			st.Accepted += accepted
			st.Committed += accepted
			break
		}
		if accepted == len(draft) {
			cur = preds[len(draft)]
		}
		st.Accepted += accepted
		st.Committed += accepted + 1
	}

	if st.Drafted > 0 {
		st.AcceptanceRate = float64(st.Accepted) / float64(st.Drafted)
	}
	if st.Rounds > 0 {
		st.MeanCommitsPerRound = float64(st.Committed) / float64(st.Rounds)
	}
	return gen, st, nil
}
