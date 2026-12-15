package eosruntime

import (
	"fmt"
	"math"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
)

// NeedleTokenGate is a binary classifier over the causal model's own BPE
// tokens. Each needle brings its own parameters and can abstain independently.
type NeedleTokenGate struct {
	RequiresContext bool                `json:"requires_context,omitempty"`
	RequiresRecords bool                `json:"requires_records,omitempty"`
	Version         int                 `json:"version"`
	Bias            float64             `json:"bias"`
	Threshold       float64             `json:"threshold"`
	Weights         []NeedleTokenWeight `json:"weights"`
}

// NeedleTokenWeight uses the low and high halves for current and preceding
// token ID plus one. A zero high half denotes a unigram.
type NeedleTokenWeight struct {
	Feature uint64  `json:"feature"`
	Weight  float64 `json:"weight"`
}

var needleLMID = regexp.MustCompile(`^[a-z][a-z0-9_-]{0,62}$`)

const needleAnswerSuffix = "answer_suffix_v1"

// Validate checks the classifier against its exact language model vocabulary.
func (g *NeedleTokenGate) Validate(vocab int) error {
	if g == nil || len(g.Weights) == 0 || vocab < 1 {
		return fmt.Errorf("missing or unsupported needle token gate")
	}
	// Older readers must reject a gate whose eligibility rule they cannot apply.
	if g.RequiresRecords && (!g.RequiresContext || g.Version != 2) || !g.RequiresRecords && g.Version != 1 {
		return fmt.Errorf("missing or unsupported needle token gate")
	}
	if !(g.Threshold > 0 && g.Threshold < 1) || !(math.Abs(g.Bias) <= 1e6) {
		return fmt.Errorf("invalid needle threshold or bias")
	}
	var prev uint64
	for _, w := range g.Weights {
		lo, hi := w.Feature&0xffffffff, w.Feature>>32
		if w.Feature <= prev || lo == 0 || lo > uint64(vocab) || hi > uint64(vocab) || !(math.Abs(w.Weight) <= 1e6) {
			return fmt.Errorf("invalid or unsorted gate feature %d", w.Feature)
		}
		prev = w.Feature
	}
	return nil
}

func needleLMFeatures(tokens []int32) []uint64 {
	set := make(map[uint64]struct{}, 2*len(tokens))
	for i, id := range tokens {
		key := uint64(id) + 1
		set[key] = struct{}{}
		if i > 0 {
			set[(uint64(tokens[i-1])+1)<<32|key] = struct{}{}
		}
	}
	keys := make([]uint64, 0, len(set))
	for k := range set {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool { return keys[i] < keys[j] })
	return keys
}

func (g *NeedleTokenGate) score(features []uint64) float64 {
	logit := g.Bias
	for _, key := range features {
		i := sort.Search(len(g.Weights), func(i int) bool { return g.Weights[i].Feature >= key })
		if i < len(g.Weights) && g.Weights[i].Feature == key {
			logit += g.Weights[i].Weight
		}
	}
	return 1 / (1 + math.Exp(-logit))
}

// NeedleLM handles one request at a time. The model and all installed
// packages belong to the session. No external verifier or embedder is used.
type NeedleLM struct {
	mu      sync.Mutex
	base    *PretrainedLMPackage
	plugins map[string]*NeedlePackage
	decoded [2]DecoderLoRAAdapter
}

// NewNeedleLM checks the prompt format before accepting questions.
func NewNeedleLM(base *PretrainedLMPackage) (*NeedleLM, error) {
	if base == nil || base.Tokenizer == nil || base.Model == nil || len(base.IdentitySHA256) != 64 {
		return nil, fmt.Errorf("expected a sealed causal LM")
	}
	for _, marker := range []string{"<|user|>", "<|assistant|>", "<|endoftext|>"} {
		id, ok := base.Tokenizer.TokenID(marker)
		ids := base.Tokenizer.Encode(marker)
		if !ok || len(ids) != 1 || ids[0] != id {
			return nil, fmt.Errorf("missing LM control token %q", marker)
		}
	}
	return &NeedleLM{base: base, plugins: make(map[string]*NeedlePackage)}, nil
}

// Install checks the base identity (including quantized weights and tokenizer),
// tensor shapes and probe. A matching geometry on its own is insufficient.
func (m *NeedleLM) Install(pkg *NeedlePackage) error {
	if pkg == nil {
		return fmt.Errorf("nil needle")
	}
	spec := pkg.Spec
	if !needleLMID.MatchString(spec.ID) || spec.ID == "auto" || spec.ID == "base" {
		return fmt.Errorf("invalid needle id %q", spec.ID)
	}
	if spec.BaseModel != "sha256:"+m.base.IdentitySHA256 || spec.BaseGeometryHash != DecoderConfigGeometryHash(m.base.Config) {
		return fmt.Errorf("needle %q belongs to a different base", spec.ID)
	}
	if err := spec.TokenGate.Validate(m.base.Config.VocabSize); err != nil {
		return fmt.Errorf("needle %q: %w", spec.ID, err)
	}
	if spec.Completion != "" && spec.Completion != needleAnswerSuffix {
		return fmt.Errorf("needle %q: unknown completion format %q", spec.ID, spec.Completion)
	}
	if _, err := pkg.ToDecoderLoRA(m.base.Config, 1); err != nil {
		return err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.plugins[spec.ID]; ok {
		return fmt.Errorf("duplicate needle %q", spec.ID)
	}
	m.plugins[spec.ID] = pkg
	return nil
}

// Remove stops the next request from using this plug-in.
func (m *NeedleLM) Remove(id string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	delete(m.plugins, id)
	for i, cached := range m.decoded {
		if cached.ID == id {
			m.decoded[i] = DecoderLoRAAdapter{}
		}
	}
}

// binding keeps at most two unscaled, decoded adapters. The session owns their
// tensors. Each request gets its own scale, even on a cache hit. Caller holds mu.
func (m *NeedleLM) binding(p NeedleLMSelection) (DecoderLoRAAdapter, error) {
	if m.decoded[0].ID != p.ID {
		a := m.decoded[1]
		if a.ID != p.ID {
			var err error
			a, err = m.plugins[p.ID].ToDecoderLoRA(m.base.Config, 1)
			if err != nil {
				return DecoderLoRAAdapter{}, err
			}
		}
		m.decoded[0], m.decoded[1] = a, m.decoded[0]
	}
	a := m.decoded[0]
	a.Scale *= float32(p.Weight)
	return a, nil
}

type NeedleLMRequest struct {
	Question  string `json:"question"`
	Context   string `json:"context,omitempty"`
	Use       string `json:"use,omitempty"` // auto, base, id, or id:weight,id:weight
	MaxTokens int    `json:"max_tokens,omitempty"`
	RouteOnly bool   `json:"route_only,omitempty"`
}

type NeedleLMSelection struct {
	ID     string  `json:"id"`
	Weight float64 `json:"weight"`
}

type NeedleLMResponse struct {
	Answer          string              `json:"answer"`
	Active          []NeedleLMSelection `json:"active"`
	Scores          map[string]float64  `json:"scores,omitempty"`
	PromptTokens    int                 `json:"prompt_tokens"`
	GeneratedTokens int                 `json:"generated_tokens"`
	StopReason      string              `json:"stop_reason"`
	KVBytes         uint64              `json:"kv_bytes"`
}

var recordWords = regexp.MustCompile(`[A-Za-z0-9]+`)

// parallelRecords mirrors records.structured. It tests repetition only and
// never extracts an answer. Two thirds of the rows must each have a partner
// with at least three words in common and a Sørensen–Dice score of 0.5.
func parallelRecords(text string) bool {
	var rows []map[string]bool
	for _, line := range strings.FieldsFunc(text, func(r rune) bool {
		return strings.ContainsRune(".?!;\r\n", r)
	}) {
		words := make(map[string]bool)
		for _, word := range recordWords.FindAllString(line, -1) {
			words[strings.ToLower(word)] = true
		}
		if len(words) >= 3 {
			rows = append(rows, words)
			if len(rows) > 64 {
				return false
			}
		}
	}
	matched := 0
	for i, a := range rows {
		for j, b := range rows {
			if i == j {
				continue
			}
			shared := 0
			for word := range a {
				if b[word] {
					shared++
				}
			}
			if shared >= 3 && 4*shared >= len(a)+len(b) {
				matched++
				break
			}
		}
	}
	return matched >= 2 && matched*3 >= len(rows)*2
}

func (m *NeedleLM) selectNeedles(use string, ids []int32, passage string) (NeedleLMResponse, error) {
	out := NeedleLMResponse{Active: []NeedleLMSelection{}}
	switch use = strings.TrimSpace(use); use {
	case "base":
		return out, nil
	case "", "auto":
		features := needleLMFeatures(ids)
		records := sync.OnceValue(func() bool { return parallelRecords(passage) })
		out.Scores = make(map[string]float64, len(m.plugins))
		for id, pkg := range m.plugins {
			gate := pkg.Spec.TokenGate
			s := gate.score(features)
			out.Scores[id] = s
			// Keep raw question scores visible when a passage constraint vetoes selection.
			if s >= gate.Threshold && (!gate.RequiresContext || passage != "") && (!gate.RequiresRecords || records()) {
				out.Active = append(out.Active, NeedleLMSelection{id, s})
			}
		}
		sort.Slice(out.Active, func(i, j int) bool {
			a, b := out.Active[i], out.Active[j]
			if a.Weight == b.Weight {
				return a.ID < b.ID
			}
			return a.Weight > b.Weight
		})
		if len(out.Active) > 2 {
			out.Active = out.Active[:2]
		}
	default:
		parts := strings.Split(use, ",")
		if len(parts) > 2 {
			return out, fmt.Errorf("at most two simultaneous needles")
		}
		for _, item := range parts {
			id, value, hasWeight := strings.Cut(strings.TrimSpace(item), ":")
			if m.plugins[id] == nil {
				return out, fmt.Errorf("unknown needle %q", id)
			}
			if len(out.Active) > 0 && out.Active[0].ID == id {
				return out, fmt.Errorf("duplicate needle %q", id)
			}
			weight := 1.
			if hasWeight {
				w, err := strconv.ParseFloat(value, 64)
				if err != nil || !(w > 0 && w <= 1e6) {
					return out, fmt.Errorf("invalid weight for needle %q", id)
				}
				weight = w
			}
			out.Active = append(out.Active, NeedleLMSelection{id, weight})
		}
	}
	var sum float64
	for _, p := range out.Active {
		sum += p.Weight
	}
	for i := range out.Active {
		out.Active[i].Weight /= sum
	}
	return out, nil
}

// extractNeedleAnswer exposes only the suffix of a complete, unambiguous
// structured answer. A truncated suffix could itself be a different answer.
func extractNeedleAnswer(s, stop string) (string, string) {
	_, answer, ok := strings.Cut(s, "=>")
	answer = strings.TrimSpace(answer)
	if stop != "eos_token" || !ok || answer == "" || strings.Contains(answer, "=>") {
		return "", "invalid_format"
	}
	return answer, stop
}

// Answer applies the chosen LoRAs to every token of one greedy decode. Each
// request gets a fresh cache. Gates score only the question. A gate may
// require a passage or repeated records before it can activate automatically.
func (m *NeedleLM) Answer(req NeedleLMRequest) (NeedleLMResponse, error) {
	q := strings.TrimSpace(req.Question)
	if q == "" {
		return NeedleLMResponse{}, fmt.Errorf("empty question")
	}
	limit := m.base.Config.MaxPositionEmbeddings
	if req.MaxTokens < 0 || req.MaxTokens >= limit {
		return NeedleLMResponse{}, fmt.Errorf("invalid token budget")
	}
	text := q
	c := strings.TrimSpace(req.Context)
	if c != "" {
		text = c + "\n" + q
	}
	for _, marker := range []string{"<|user|>", "<|assistant|>", "<|endoftext|>"} {
		if strings.Contains(text, marker) {
			return NeedleLMResponse{}, fmt.Errorf("reserved token in input")
		}
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	tok, model := m.base.Tokenizer, m.base.Model
	prompt := tok.Encode("<|user|>" + text + "<|assistant|>")
	if len(prompt) >= limit {
		return NeedleLMResponse{}, fmt.Errorf("prompt and answer exceed %d tokens", limit)
	}
	out, err := m.selectNeedles(req.Use, tok.Encode(" "+strings.ToLower(q)), c)
	if err != nil {
		return NeedleLMResponse{}, err
	}
	structured := false
	for _, p := range out.Active {
		structured = structured || m.plugins[p.ID].Spec.Completion == needleAnswerSuffix
	}
	if req.MaxTokens == 0 {
		req.MaxTokens = 32
		if structured {
			req.MaxTokens = 64
		}
	}
	if len(prompt) > limit-req.MaxTokens {
		return NeedleLMResponse{}, fmt.Errorf("prompt and answer exceed %d tokens", limit)
	}
	out.PromptTokens = len(prompt)
	if req.RouteOnly {
		out.StopReason = "route_only"
		return out, nil
	}
	model.ClearLoRA()
	defer model.ClearLoRA()
	if len(out.Active) > 0 {
		adapters := make([]DecoderLoRAAdapter, len(out.Active))
		for i, p := range out.Active {
			adapters[i], err = m.binding(p)
			if err != nil {
				return NeedleLMResponse{}, err
			}
		}
		if err = model.SetLoRA(adapters); err != nil {
			return NeedleLMResponse{}, err
		}
	}
	cuda := false
	end, _ := tok.TokenID("<|endoftext|>")
	user, _ := tok.TokenID("<|user|>")
	assistant, _ := tok.TokenID("<|assistant|>")
	res, err := model.Generate(prompt, GenerateOptions{MaxNewTokens: req.MaxTokens, UseCUDA: &cuda, Tokenizer: tok,
		StopTokenIDs: []int32{end, user, assistant}})
	if err != nil {
		return NeedleLMResponse{}, err
	}
	out.Answer = strings.TrimSpace(res.GeneratedText)
	out.GeneratedTokens = len(res.GeneratedTokens)
	out.StopReason = res.StopReason
	if structured {
		out.Answer, out.StopReason = extractNeedleAnswer(out.Answer, out.StopReason)
	}
	out.KVBytes = res.KVCacheBytes
	return out, nil
}
