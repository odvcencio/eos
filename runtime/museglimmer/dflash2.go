package museglimmer

import (
	"errors"
	"math"
	"math/rand"
	"sort"
)

type CandidateSelector struct {
	Hidden, Vocab, Rank, TopK int
	W1                        []float32
	W2                        []float32
}

func NewSyntheticCandidateSelector(hidden, vocab, rank, topK int, seed int64) (*CandidateSelector, error) {
	if hidden <= 0 || vocab <= 0 || rank <= 0 || topK <= 0 || topK > vocab {
		return nil, errors.New("invalid candidate selector dimensions")
	}
	r := rand.New(rand.NewSource(seed))
	s := &CandidateSelector{Hidden: hidden, Vocab: vocab, Rank: rank, TopK: topK, W1: make([]float32, hidden*rank), W2: make([]float32, rank*vocab)}
	for i := range s.W1 {
		s.W1[i] = float32(r.NormFloat64() / math.Sqrt(float64(hidden)))
	}
	for i := range s.W2 {
		s.W2[i] = float32(r.NormFloat64() / math.Sqrt(float64(rank)))
	}
	return s, nil
}

func (s *CandidateSelector) Shortlist(h []float32, topK int) ([]int, []float32, error) {
	if s == nil || len(h) != s.Hidden || topK <= 0 || topK > s.Vocab {
		return nil, nil, errors.New("invalid shortlist input")
	}
	z := make([]float32, s.Rank)
	for j := range z {
		for i, x := range h {
			z[j] += x * s.W1[i*s.Rank+j]
		}
	}
	type pair struct {
		id    int
		score float32
	}
	p := make([]pair, s.Vocab)
	for id := range p {
		for j, x := range z {
			p[id].score += x * s.W2[j*s.Vocab+id]
		}
		p[id].id = id
	}
	sort.Slice(p, func(i, j int) bool {
		if p[i].score == p[j].score {
			return p[i].id < p[j].id
		}
		return p[i].score > p[j].score
	})
	ids := make([]int, topK)
	scores := make([]float32, topK)
	for i := range ids {
		ids[i], scores[i] = p[i].id, p[i].score
	}
	return ids, scores, nil
}

func (s *CandidateSelector) ScoreShortlist(h, lmHead []float32, tokenIDs []int) ([]float32, error) {
	if s == nil || len(h) != s.Hidden || len(lmHead) != s.Hidden*s.Vocab {
		return nil, errors.New("invalid exact scoring dimensions")
	}
	out := make([]float32, len(tokenIDs))
	for k, id := range tokenIDs {
		if id < 0 || id >= s.Vocab {
			return nil, errors.New("token id out of range")
		}
		for i, x := range h {
			out[k] += x * lmHead[id*s.Hidden+i]
		}
	}
	return out, nil
}

type DFlash2Drafter struct {
	Config           AssistantConfig
	Selector         *CandidateSelector
	TapFusionWeights []float32
	ConvKernel       []float32
	MaskEmbedding    []float32
}

func NewSyntheticDFlash2Drafter(cfg AssistantConfig, seed int64) (*DFlash2Drafter, error) {
	d := cfg.DFlashConfig
	if cfg.HiddenSize <= 0 || cfg.VocabSize <= 0 || d.BlockSize < 2 || d.ConvKernelSize <= 0 || d.ConvGroupSize <= 0 || d.SelectorRank <= 0 || d.SelectorTopK <= 0 {
		return nil, errors.New("invalid dflash configuration")
	}
	s, e := NewSyntheticCandidateSelector(cfg.HiddenSize, cfg.VocabSize, d.SelectorRank, d.SelectorTopK, seed)
	if e != nil {
		return nil, e
	}
	r := rand.New(rand.NewSource(seed + 1))
	x := &DFlash2Drafter{Config: cfg, Selector: s, TapFusionWeights: make([]float32, len(d.TargetLayerIDs)), ConvKernel: make([]float32, d.ConvKernelSize*d.ConvGroupSize), MaskEmbedding: make([]float32, cfg.HiddenSize)}
	for i := range x.TapFusionWeights {
		x.TapFusionWeights[i] = 1 / float32(max(1, len(x.TapFusionWeights)))
	}
	for i := range x.ConvKernel {
		x.ConvKernel[i] = float32(r.NormFloat64() * .05)
	}
	for i := range x.MaskEmbedding {
		x.MaskEmbedding[i] = float32(r.NormFloat64() * .01)
	}
	return x, nil
}

func (d *DFlash2Drafter) Propose(anchorEmbed []float32, taps map[int][][]float32) ([]int, error) {
	if d == nil || len(anchorEmbed) != d.Config.HiddenSize {
		return nil, errors.New("invalid anchor embedding")
	}
	h := append([]float32(nil), anchorEmbed...)
	ids := d.Config.DFlashConfig.TargetLayerIDs
	for i, id := range ids {
		states, ok := taps[id]
		if !ok || len(states) == 0 || len(states[len(states)-1]) != len(h) {
			return nil, errors.New("missing or invalid target tap")
		}
		w := d.TapFusionWeights[i]
		for j, v := range states[len(states)-1] {
			h[j] += w * v
		}
	}
	block := d.Config.DFlashConfig.BlockSize
	group := d.Config.DFlashConfig.ConvGroupSize
	if len(h)%group != 0 {
		return nil, errors.New("hidden size not divisible by convolution groups")
	}
	out := make([]int, 0, block-1)
	for pos := 0; pos < block-1; pos++ {
		x := append([]float32(nil), h...)
		if pos > 0 {
			for i := range x {
				x[i] = d.MaskEmbedding[i]
			}
		}
		y := make([]float32, len(x))
		groups := len(x) / group
		for g := 0; g < groups; g++ {
			for c := 0; c < group; c++ {
				for k := 0; k < d.Config.DFlashConfig.ConvKernelSize; k++ {
					src := g*group + c
					if k == 1 && pos > 0 {
						src -= group
					}
					if src >= g*group && src < (g+1)*group {
						y[g*group+c] += x[src] * d.ConvKernel[k*group+c]
					}
				}
			}
		}
		short, _, err := d.Selector.Shortlist(y, d.Config.DFlashConfig.SelectorTopK)
		if err != nil {
			return nil, err
		}
		out = append(out, short[0])
	}
	return out, nil
}

func VerifyDraftBlock(draftTokens []int, targetLogits [][]float32) (accepted []int, bonusToken int, acceptedDraftCount int) {
	argmax := func(x []float32) int {
		if len(x) == 0 {
			return 0
		}
		best := 0
		for i := 1; i < len(x); i++ {
			if x[i] > x[best] {
				best = i
			}
		}
		return best
	}
	for i, t := range draftTokens {
		if i >= len(targetLogits) || argmax(targetLogits[i]) != t {
			break
		}
		accepted = append(accepted, t)
	}
	acceptedDraftCount = len(accepted)
	if acceptedDraftCount < len(targetLogits) {
		bonusToken = argmax(targetLogits[acceptedDraftCount])
	}
	return
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}
