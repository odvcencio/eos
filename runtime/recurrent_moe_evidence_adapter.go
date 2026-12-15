package eosruntime

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"strings"
)

// recurrentMoEEvidenceAdapter augments RecurrentMoE's native readout. A and B apply a
// low-rank update to the ten digit rows. The optional cross-attention head
// scores every numeric span in the original token sequence and a null key.
type recurrentMoEEvidenceAdapter struct {
	Version  int                    `json:"version"`
	Revision string                 `json:"revision"`
	Hidden   int                    `json:"hidden"`
	A        [][]float32            `json:"a"`
	B        [][]float32            `json:"b"`
	Keys     []string               `json:"keys"`
	Query    []string               `json:"query"`
	W        [][]float32            `json:"w"`
	Intent   *recurrentMoEIntentProjection `json:"intent,omitempty"`
	// Draft holds hidden-state centroids for proposing future copy fields.
	// No token can be emitted from a centroid before the model verifies it.
	Draft [][]float32 `json:"draft,omitempty"`
	// DraftFirst optionally proposes the first field for full-answer verification.
	DraftFirst       []float32 `json:"draft_first,omitempty"`
	keyIDs, queryIDs map[string]int
}

func evidenceVocab(names []string) (map[string]int, error) {
	ids := make(map[string]int, len(names))
	for i, s := range names {
		if _, ok := ids[s]; ok || len(s) == 0 || len(s) > 64 {
			return nil, fmt.Errorf("invalid RecurrentMoE attention vocabulary")
		}
		ids[s] = i
	}
	return ids, nil
}

func (a *recurrentMoEEvidenceAdapter) validate(revision string, hidden int) error {
	numeric := a.Version == 1 && len(a.A) == 4 && len(a.B) == 10
	semantic := a.Version == 2 && len(a.A) == 0 && len(a.B) == 0 && len(a.Keys) > 0 && len(a.Query) == 0
	if (!numeric && !semantic) || a.Revision == "" || a.Revision != revision || a.Hidden != hidden || hidden <= 0 || len(a.Keys) > 4096 || len(a.Query) > 1024 || len(a.W) != len(a.Keys) || (len(a.Keys) == 0 && len(a.Query) != 0) {
		return fmt.Errorf("incompatible RecurrentMoE evidence adapter")
	}
	if err := a.Intent.validate(a.Version, hidden); err != nil {
		return err
	}
	if a.Draft != nil && (!semantic || len(a.Draft) < 1 || len(a.Draft) > 8) {
		return fmt.Errorf("invalid RecurrentMoE semantic draft fields")
	}
	if a.DraftFirst != nil && (!semantic || len(a.Draft) == 0 || len(a.DraftFirst) != hidden) {
		return fmt.Errorf("invalid RecurrentMoE semantic draft_first")
	}
	for _, v := range a.DraftFirst {
		if !(math.Abs(float64(v)) <= 1e4) {
			return fmt.Errorf("invalid RecurrentMoE evidence weight")
		}
	}
	for i, matrix := range [][][]float32{a.A, a.B, a.W, a.Draft} {
		cols := []int{hidden, len(a.A), hidden + len(a.Query), hidden}[i]
		for _, row := range matrix {
			if len(row) != cols {
				return fmt.Errorf("invalid RecurrentMoE evidence matrix %d shape", i)
			}
			for _, v := range row {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || math.Abs(float64(v)) > 1e4 {
					return fmt.Errorf("invalid RecurrentMoE evidence weight")
				}
			}
		}
	}
	var err error
	a.keyIDs, err = evidenceVocab(a.Keys)
	if err != nil {
		return err
	}
	a.queryIDs, err = evidenceVocab(a.Query)
	return err
}

// LoadEvidenceAdapter is called once, before the slot starts serving.
// This specialist applies to serial greedy grammar-constrained responses.
func (s RecurrentMoEServerModel) LoadEvidenceAdapter(path, revision string) error {
	return s.loadRecurrentMoEReadout(path, revision, 1)
}

// LoadSemanticAdapter enables a learned multi-token string copy head.
func (s RecurrentMoEServerModel) LoadSemanticAdapter(path, revision string) error {
	return s.loadRecurrentMoEReadout(path, revision, 2)
}

func (s RecurrentMoEServerModel) loadRecurrentMoEReadout(path, revision string, version int) error {
	if s.MaxBatch != 1 || !s.Decoder.residentPrefill || s.Decoder.draftRead != nil || s.Decoder.dflashSelector != nil || s.Decoder.mtpDraftTokens > 0 {
		return fmt.Errorf("RecurrentMoE evidence adapter requires --recurrent-moe-max-batch 1, resident prefill and speculative decoding off")
	}
	if err := checkRecurrentMoEDigits(s.Tokenizer); err != nil {
		return err
	}
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	stat, err := f.Stat()
	if err != nil {
		return err
	}
	if !stat.Mode().IsRegular() || stat.Size() > 64<<20 {
		return fmt.Errorf("invalid RecurrentMoE evidence adapter file")
	}
	dec := json.NewDecoder(f)
	dec.DisallowUnknownFields()
	var a recurrentMoEEvidenceAdapter
	if err := dec.Decode(&a); err != nil {
		return err
	}
	if dec.Decode(new(any)) != io.EOF {
		return fmt.Errorf("trailing RecurrentMoE evidence data")
	}
	if a.Version != version {
		return fmt.Errorf("unexpected evidence adapter version %d for requested readout", a.Version)
	}
	if err := a.validate(revision, s.Decoder.cfg.HiddenSize); err != nil {
		return err
	}
	s.Decoder.evidence = &a
	return nil
}

func recurrentMoEEvidenceDot(a, b []float32) float64 {
	var sum float64
	for i, v := range a {
		sum += float64(v) * float64(b[i])
	}
	return sum
}

func (a *recurrentMoEEvidenceAdapter) project(hidden, logits []float32) {
	var low [4]float64
	for i, row := range a.A {
		low[i] = recurrentMoEEvidenceDot(row, hidden)
	}
	for i, row := range a.B {
		var sum float64
		for k, v := range row {
			sum += float64(v) * low[k]
		}
		logits[int(recurrentMoEZero)+i] += float32(sum)
	}
}

// This state is per generation, independent of the shared CUDA session.
type recurrentMoENumberReadout struct {
	adapter *recurrentMoEEvidenceAdapter
	memory  *recurrentMoENumberMemory
	weights map[string]float64
	null    float64
}

func (r *recurrentMoENumberReadout) attend(hidden []float32, prefix []int32) {
	a := r.adapter
	inv := 1 / math.Max(1e-12, math.Sqrt(recurrentMoEEvidenceDot(hidden, hidden)))
	var q []string
	if len(a.Query) != 0 {
		q = recurrentMoENumberQuery(prefix)
	}
	projections := make([]float64, len(a.W))
	for i, row := range a.W {
		v := recurrentMoEEvidenceDot(row[:a.Hidden], hidden) * inv
		for _, s := range q {
			if ix, ok := a.queryIDs[s]; ok {
				v += float64(row[a.Hidden+ix])
			}
		}
		projections[i] = v
	}
	groups := r.memory.groups(prefix)
	scores := make([]float64, len(groups))
	peak := 0.0 // null logit
	for i, g := range groups {
		for _, s := range g.Features {
			if j, ok := a.keyIDs[s]; ok {
				scores[i] += projections[j]
			}
		}
		peak = max(peak, scores[i])
	}
	r.null = math.Exp(-peak)
	r.weights = make(map[string]float64)
	for i, g := range groups {
		mass := math.Exp(scores[i] - peak)
		for _, ix := range g.members {
			r.weights[r.memory.spans[ix].digits] += mass
		}
	}
}

// Condition the pointer distribution on the digits already emitted. Mixing
// is in probability space. Preserve the relative logits of all non-digits
// so RecurrentMoE and the existing grammar still choose how a number terminates.
func (r *recurrentMoENumberReadout) mix(logits []float32, prefix string) {
	var next [10]float64
	var terminal, more float64
	for value, w := range r.weights {
		if !strings.HasPrefix(value, prefix) {
			continue
		}
		if len(value) == len(prefix) {
			terminal += w
			continue
		}
		next[value[len(prefix)]-'0'] += w
		more += w
	}
	if more+terminal <= r.null {
		return
	}
	// Up to an additive constant, p(token)=p_null*LM(token)+p_copy(token).
	// A completed span transfers its mass to the LM's non-digit distribution.
	hi := float64(slices.Max(logits))
	var sum, other float64
	for i, x := range logits {
		v := math.Exp(float64(x) - hi)
		sum += v
		if !recurrentMoEDigit(int32(i)) {
			other += v
		}
	}
	denom := r.null + terminal*sum/max(other, 1e-100)
	for i, w := range next {
		j := int(recurrentMoEZero) + i
		lm := math.Exp(float64(logits[j]) - hi)
		logits[j] = float32(hi + math.Log(max(1e-100, (lm*r.null+w*sum)/max(denom, 1e-100))))
	}
}

func (r *recurrentMoENumberReadout) apply(hidden, logits []float32, generated []int32, grammar *recurrentMoEGrammar) error {
	n := len(generated)
	if n == 0 {
		return nil
	}
	if len(hidden) != r.adapter.Hidden || len(logits) < int(recurrentMoEZero)+10 {
		return fmt.Errorf("missing RecurrentMoE evidence readout")
	}
	start := n
	for start > 0 && recurrentMoEDigit(generated[start-1]) {
		start--
	}
	if start == n {
		if ok, _ := grammar.advance("1", false); !ok {
			return nil
		}
		if r.memory != nil {
			r.attend(hidden, generated)
		}
	}
	r.adapter.project(hidden, logits)
	if r.memory != nil {
		digits, _ := recurrentMoEDigitRun(generated[start:])
		r.mix(logits, digits)
	}
	return nil
}
