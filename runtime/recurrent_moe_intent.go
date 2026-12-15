package eosruntime

import (
	"fmt"
	"math"
	"regexp"
	"slices"
	"strings"
)

// recurrentMoEIntentProjection is an optional rank-one update to a semantic head.
// Opposite signs distinguish two record markers on the first hop. The model
// revision binds both token tables and the contextual hidden-state basis.
type recurrentMoEIntentProjection struct {
	PositiveKey string              `json:"positive_key"`
	NegativeKey string              `json:"negative_key"`
	Embedding   []float32           `json:"embedding"`
	Unembedding []float32           `json:"unembedding"`
	Hidden      []float32           `json:"hidden"`
	Bias        float64             `json:"bias"`
	Gain        float64             `json:"gain"`
	Scope       *recurrentMoEIntentScope   `json:"scope,omitempty"`
	Context     *recurrentMoEIntentContext `json:"context,omitempty"`
}

func (p *recurrentMoEIntentProjection) validate(version, hidden int) error {
	if p == nil {
		return nil
	}
	if version != 2 || p.PositiveKey == p.NegativeKey || !(p.Gain > 0 && p.Gain <= 8) || !(math.Abs(p.Bias) <= 1e4) {
		return fmt.Errorf("invalid RecurrentMoE semantic projection")
	}
	for _, k := range []string{p.PositiveKey, p.NegativeKey} {
		if !strings.HasPrefix(k, "word/") || len(k) <= 5 || len(k) > 64 {
			return fmt.Errorf("invalid semantic projection key")
		}
	}
	for _, w := range [][]float32{p.Embedding, p.Unembedding, p.Hidden} {
		if len(w) != hidden {
			return fmt.Errorf("invalid semantic projection width")
		}
		for _, v := range w {
			if !(math.Abs(float64(v)) <= 1e4) {
				return fmt.Errorf("invalid semantic projection weight")
			}
		}
	}
	if err := p.Context.validate(hidden); err != nil {
		return err
	}
	return p.Scope.validate(hidden)
}

// The contextual logit uses the end of the prompt (or a fixed probe after
// it) and the first field opener. Training folds scale into the weights.
type recurrentMoEIntentContext struct {
	Prompt []float32 `json:"prompt"`
	Opener []float32 `json:"opener"`
	Bias   float64   `json:"bias"`
	Probe  string    `json:"probe,omitempty"`
}

func (c *recurrentMoEIntentContext) validate(hidden int) error {
	if c == nil {
		return nil
	}
	if c.Probe != "" {
		if err := validateRecurrentMoEProbe(c.Probe); err != nil {
			return err
		}
	}
	if !(math.Abs(c.Bias) <= 1e4) {
		return fmt.Errorf("invalid RecurrentMoE intent context bias")
	}
	for _, w := range [][]float32{c.Prompt, c.Opener} {
		if len(w) != hidden {
			return fmt.Errorf("invalid RecurrentMoE intent context width")
		}
		for _, v := range w {
			if !(math.Abs(float64(v)) <= 1e4) {
				return fmt.Errorf("invalid RecurrentMoE intent context weight")
			}
		}
	}
	return nil
}

func recurrentMoEIntentContextDot(vec, state []float32) (float64, error) {
	if len(vec) == 0 || len(vec) != len(state) {
		return 0, fmt.Errorf("invalid RecurrentMoE intent context state width")
	}
	dot := recurrentMoEEvidenceDot(vec, state)
	normSq := recurrentMoEEvidenceDot(state, state)
	if normSq == 0 {
		return 0, fmt.Errorf("zero RecurrentMoE intent context state")
	}
	if math.IsNaN(dot) || math.IsInf(dot, 0) || math.IsNaN(normSq) || math.IsInf(normSq, 0) {
		return 0, fmt.Errorf("nonfinite RecurrentMoE intent context state")
	}
	return dot / math.Sqrt(normSq), nil
}

// score returns Bias + Prompt·normalize(promptMixed) + Opener·normalize(hidden).
// It recomputes both norms, so it is invariant to positive rescaling of either
// state regardless of the caller's inv for the lexical branch. Read-only.
func (c *recurrentMoEIntentContext) score(hidden, promptMixed []float32) (float64, error) {
	if c == nil {
		return 0, nil
	}
	if len(promptMixed) == 0 {
		return 0, fmt.Errorf("missing RecurrentMoE intent prompt state")
	}
	prompt, err := recurrentMoEIntentContextDot(c.Prompt, promptMixed)
	if err != nil {
		return 0, err
	}
	opener, err := recurrentMoEIntentContextDot(c.Opener, hidden)
	if err != nil {
		return 0, err
	}
	z := c.Bias + prompt + opener
	if math.IsNaN(z) || math.IsInf(z, 0) {
		return 0, fmt.Errorf("nonfinite RecurrentMoE intent context score")
	}
	return z, nil
}

var recurrentMoEIntentWords = regexp.MustCompile(`[a-zA-Z]+`)

// Keep the training and serving encoders identical. The last sentence is
// the request's qualifier. Encode words independently with leading spaces.
// Limit work on long or malformed questions by abstaining.
func (p *recurrentMoEIntentProjection) score(question string, tok *HFBPETokenizer, read RecurrentMoETensorReader, hidden []float32, inv float64) (float64, error) {
	return p.scoreContext(question, tok, read, hidden, inv, nil)
}

func (p *recurrentMoEIntentProjection) scoreContext(question string, tok *HFBPETokenizer, read RecurrentMoETensorReader, hidden []float32, inv float64, promptMixed []float32) (float64, error) {
	const limit = 128
	contextual, err := p.Context.score(hidden, promptMixed)
	if err != nil {
		return 0, err
	}
	question = strings.TrimRight(question, " \t\r\n.!?")
	question = question[strings.LastIndexAny(question, ".!?\r\n")+1:]
	words := recurrentMoEIntentWords.FindAllString(question, limit+1)
	if len(words) == 0 || len(words) > limit || len(question) > 4096 {
		return 0, nil
	}
	z := p.Bias + recurrentMoEEvidenceDot(p.Hidden, hidden)*inv
	var xs [][]float64
	var evidence []float64
	if p.Scope != nil {
		xs = make([][]float64, len(words))
		data := make([]float64, len(words)*len(hidden))
		for i := range xs {
			xs[i] = data[i*len(hidden) : (i+1)*len(hidden)]
		}
		evidence = make([]float64, len(words))
	}
	var tokens int
	for wi, w := range words {
		ids := tok.Encode(" " + strings.ToLower(w))
		tokens += len(ids)
		if len(ids) == 0 || tokens > limit {
			return 0, nil
		}
		for _, id := range ids {
			row := int64(id)
			for tableIdx, table := range []struct {
				name      string
				direction []float32
			}{
				{"model.language_model.embed_tokens.weight", p.Embedding},
				{"lm_head.weight", p.Unembedding},
			} {
				v, err := recurrentMoETensor(read, table.name, &row, int64(len(hidden)))
				if err != nil {
					return 0, fmt.Errorf("RecurrentMoE semantic projection: %w", err)
				}
				norm := max(math.Sqrt(recurrentMoEEvidenceDot(v, v)), 1e-12)
				contribution := recurrentMoEEvidenceDot(v, table.direction) / norm
				z += contribution
				if p.Scope != nil {
					scopedContribution := contribution
					if p.Scope.Embedding != nil {
						if tableIdx == 0 {
							scopedContribution = recurrentMoEEvidenceDot(v, p.Scope.Embedding) / norm
						} else if tableIdx == 1 {
							scopedContribution = recurrentMoEEvidenceDot(v, p.Scope.Unembedding) / norm
						}
					}
					evidence[wi] += scopedContribution
					if tableIdx == 0 {
						factor := 1 / (norm * float64(len(ids)))
						for j, value := range v {
							xs[wi][j] += float64(value) * factor
						}
					}
				}
			}
		}
	}
	if p.Scope != nil {
		z = p.Scope.score(xs, evidence, z)
	}
	z += contextual
	if math.IsNaN(z) || math.IsInf(z, 0) {
		return 0, fmt.Errorf("nonfinite RecurrentMoE semantic projection")
	}
	return p.Gain * math.Tanh(z), nil
}

// Unlinked records, unambiguous archives and subsequent hops retain their
// original scores. Resolve the question once, even when several spans of
// the same type compete on a line.
func (p *recurrentMoEIntentProjection) adjust(r *recurrentMoESemanticReadout, groups []recurrentMoENumberGroup, scores []float64, hidden []float32, inv float64) error {
	var positive, negative []int
	for i, g := range groups {
		if !slices.Contains(g.Features, "link/q") {
			continue
		}
		a, b := slices.Contains(g.Features, p.PositiveKey), slices.Contains(g.Features, p.NegativeKey)
		if a == b {
			continue
		}
		if a {
			positive = append(positive, i)
		} else {
			negative = append(negative, i)
		}
	}
	if len(positive) == 0 || len(negative) == 0 {
		return nil
	}
	delta, err := p.scoreContext(r.memory.text, r.tokenizer, r.read, hidden, inv, r.promptMixed)
	if err != nil {
		return err
	}
	for _, i := range positive {
		scores[i] += delta
	}
	for _, i := range negative {
		scores[i] -= delta
	}
	return nil
}
