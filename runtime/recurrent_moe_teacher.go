package eosruntime

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"

	"m31labs.dev/eos/runtime/backend"
)

type recurrentMoETeacherExample struct {
	Seed     string `json:"seed"`
	Question string `json:"question"`
	Answer   string `json:"answer"`
	Sources  []int  `json:"sources"`
}

type recurrentMoETeacherStep struct {
	Seed         string             `json:"seed"`
	Revision     string             `json:"revision"`
	Position     int                `json:"position"`
	PromptTokens int                `json:"prompt_tokens"`
	Target       int32              `json:"target"`
	Hidden       []float32          `json:"hidden"`
	PromptHidden []float32          `json:"prompt_hidden,omitempty"`
	Probes       []string           `json:"probes,omitempty"`
	ProbeHidden  [][]float32        `json:"probe_hidden,omitempty"`
	Logits       []float32          `json:"logits"`
	Query        []string           `json:"query,omitempty"`
	Groups       []recurrentMoENumberGroup `json:"groups,omitempty"`
	Positive     int                `json:"positive"`
	Value        string             `json:"value,omitempty"`
	Source       int                `json:"source,omitempty"`
}

func (mem *semanticMemory) align(step *recurrentMoETeacherStep, previous []string, source int, value string) error {
	groups, candidates := mem.groups(previous)
	step.Groups, step.Value, step.Source, step.Positive = groups, value, source, -1
	for i, group := range groups {
		for _, ix := range group.members {
			c := candidates[ix]
			if c.line == source && c.value == value {
				if step.Positive >= 0 || group.Count != 1 {
					return fmt.Errorf("ambiguous semantic supervision on line %d", source)
				}
				step.Positive = i
			}
		}
	}
	if step.Positive < 0 {
		return fmt.Errorf("missing semantic supervision on line %d", source)
	}
	return nil
}

func (mem *recurrentMoENumberMemory) locate(groups []recurrentMoENumberGroup, source int, value string) (int, error) {
	if source == 0 {
		return -1, nil
	}
	id := strconv.Itoa(source)
	match := -1
	for g, group := range groups {
		for _, ix := range group.members {
			s := mem.spans[ix]
			if s.digits == value && mem.spans[s.first].digits == id {
				if match >= 0 {
					return -1, fmt.Errorf("ambiguous teacher source %s", id)
				}
				match = g
			}
		}
	}
	if match < 0 {
		return -1, fmt.Errorf("teacher source %s lacks span %s", id, value)
	}
	return match, nil
}

func checkRecurrentMoEDigits(tok *HFBPETokenizer) error {
	for i := range 10 {
		if id, ok := tok.TokenID(strconv.Itoa(i)); !ok || id != recurrentMoEZero+int32(i) {
			return fmt.Errorf("incompatible RecurrentMoE digit vocabulary")
		}
	}
	return nil
}

func validateRecurrentMoEFirstFieldOnly(first bool, task string, examples []recurrentMoETeacherExample) error {
	if !first {
		return nil
	}
	if task != "semantic-v1" {
		return fmt.Errorf("first_field_only is only supported for semantic-v1")
	}
	for i, ex := range examples {
		if len(ex.Sources) != 6 {
			return fmt.Errorf("teacher example %d: first_field_only requires 6 sources, got %d", i, len(ex.Sources))
		}
	}
	return nil
}

// firstSemanticValueBoundary finds j such that target[:j] is the identical
// prefix the scalar loop would have consumed before the first value opens.
func firstSemanticValueBoundary(answer string, target []int32, decode func([]int32) string) (j int, previous []string, value string, err error) {
	var prefix strings.Builder
	for j = range target {
		if prev, ok := semanticHistory(prefix.String()); ok {
			if len(prev) != 0 {
				return 0, nil, "", fmt.Errorf("first_field_only: expected first field, history=%v", prev)
			}
			remaining, ok := strings.CutPrefix(answer, prefix.String())
			v, _, closed := strings.Cut(remaining, `"`)
			if !ok || !closed || v == "" {
				return 0, nil, "", fmt.Errorf("first_field_only: invalid semantic target")
			}
			return j, prev, v, nil
		}
		prefix.WriteString(decode(target[j : j+1]))
	}
	return 0, nil, "", fmt.Errorf("first_field_only: missing first semantic value boundary")
}

// recurrentMoETeacherFirstFieldHidden returns the mixer state after consuming
// target[:j] — i.e. the state that predicts target[j]. No value token is fed.
func (m *RecurrentMoETextModel) recurrentMoETeacherFirstFieldHidden(
	ctx context.Context, target []int32, j int,
	state *RecurrentMoETextState, device *recurrentMoEDeviceDecode,
) ([]float32, error) {
	n, _ := strconv.Atoi(os.Getenv("EOS_RECURRENT_MOE_SEMANTIC_BLOCK"))
	if stack, ok := device.routed.(backend.RecurrentMoEResidentContinuationSession); ok && j >= 2 && j <= min(n, m.prefillBlockSize) && n <= 32 {
		streams := make([]float32, m.cfg.HiddenSize*m.cfg.ResidualStreams)
		// NOTE: no retry on error — forwardResidentContinuation records PLE
		// history and marks state.failed before the backend call.
		if err := m.forwardResidentContinuation(ctx, target[:j], state, device, stack, streams); err != nil {
			return nil, fmt.Errorf("teacher first-field continuation: %w", err)
		}
		hidden := make([]float32, m.cfg.HiddenSize)
		m.mixer.mix(streams, hidden, nil) // identical to serving semanticContinuation
		return hidden, nil
	}
	// Scalar equivalent: exactly the old loop's forwardToken sequence.
	device.captureMixed = true
	for k := 0; k < j; k++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if err := m.forwardToken(int(target[k]), state, nil, device, nil); err != nil {
			return nil, fmt.Errorf("teacher first-field scalar step %d: %w", k, err)
		}
	}
	if len(device.lastMixed) != m.cfg.HiddenSize {
		return nil, fmt.Errorf("missing readout at first value")
	}
	return slices.Clone(device.lastMixed), nil
}

// TraceRecurrentMoEEvidence captures only training states. The offline caller owns
// the model exclusively. Targets never enter the prefill input.
func (s RecurrentMoEServerModel) TraceRecurrentMoEEvidence(ctx context.Context, revision, in, out string) (err error) {
	m := s.Decoder
	if !s.SharedPrefix || !s.ContinuationCache || s.PromptCacheBytes <= 0 || !m.residentPrefill || m.dflashSelector != nil || m.mtpDraftTokens > 0 || m.draftRead != nil {
		return fmt.Errorf("teacher forcing requires shared resident prefill with speculative decoding off")
	}
	if err = checkRecurrentMoEDigits(s.Tokenizer); err != nil {
		return err
	}
	var data struct {
		Task           string                `json:"task"`
		FirstFieldOnly bool                  `json:"first_field_only"`
		Probes         []string              `json:"probes"`
		Archive        string                `json:"archive"`
		Examples       []recurrentMoETeacherExample `json:"examples"`
		Format         json.RawMessage       `json:"response_format"`
	}
	raw, err := os.ReadFile(in)
	if err != nil {
		return err
	}
	if err = json.Unmarshal(raw, &data); err != nil {
		return err
	}
	if data.Task != "" && data.Task != "semantic-v1" {
		return fmt.Errorf("unknown RecurrentMoE teacher task")
	}
	if err := validateRecurrentMoEFirstFieldOnly(data.FirstFieldOnly, data.Task, data.Examples); err != nil {
		return err
	}
	if len(data.Probes) > 0 {
		if !data.FirstFieldOnly {
			return fmt.Errorf("teacher probes require first_field_only")
		}
		if len(data.Probes) > 3 {
			return fmt.Errorf("teacher probes: at most 3 probes, got %d", len(data.Probes))
		}
		for idx, probe := range data.Probes {
			if probeErr := validateRecurrentMoEProbe(probe); probeErr != nil {
				return fmt.Errorf("teacher probe %d: %w", idx, probeErr)
			}
			if slices.Contains(data.Probes[:idx], probe) {
				return fmt.Errorf("teacher probe %d: duplicate probe", idx)
			}
		}
	}
	if len(data.Examples) == 0 || data.Archive == "" {
		return fmt.Errorf("empty teacher data")
	}
	file, err := os.OpenFile(out, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return err
	}
	defer func() {
		if e := file.Close(); err == nil {
			err = e
		}
	}()
	encoder := json.NewEncoder(file)
	shared := &recurrentMoESharedPrefix{}
	defer shared.root.close()
	slot := &recurrentMoELMSlot{model: s, shared: shared}
	var archive *semanticArchive
	if data.Task == "semantic-v1" {
		archive = parseSemanticArchive(data.Archive, nil)
	}
	for i, ex := range data.Examples {
		if err := ctx.Err(); err != nil {
			return err
		}
		content, err := json.Marshal(data.Archive + "\n\n" + ex.Question)
		if err != nil {
			return err
		}
		req := recurrentMoECompletionRequest{Messages: []recurrentMoEChatMessage{{Role: "user", Content: content}}, ResponseFormat: data.Format}
		if err := req.validateOutputOptions(); err != nil {
			return err
		}
		if req.grammar == nil {
			return fmt.Errorf("expected strict teacher schema")
		}
		req.constrainChat()
		text, _ := formatRecurrentMoEChatPrompt(req)
		var prompt []int32
		var archiveTokens int
		if data.FirstFieldOnly {
			prompt, archiveTokens = slot.encodePrompt(text)
		} else {
			prompt = s.Tokenizer.Encode(text)
		}
		target := s.Tokenizer.Encode(ex.Answer)
		if len(prompt) == 0 || len(target) < 2 || len(prompt)+len(target) > s.MaxContext || !req.grammar.validDraft(target, s.Tokenizer, int32(m.cfg.EndToken), nil) {
			return fmt.Errorf("invalid teacher sequence %d", i)
		}
		cache := &recurrentMoEPromptCache{limit: s.PromptCacheBytes, moveOnly: true, shared: shared}
		if os.Getenv("EOS_RECURRENT_MOE_ARCHIVE_CUT") == "1" {
			cache.archiveTokens = archiveTokens
		}
		state, logits, device, capacity, err := m.prepareResidentPromptWithCache(ctx, prompt, len(prompt)+len(target), false, cache)
		if err != nil || device == nil || device.promptRestore == nil {
			if device != nil && device != shared.root.device {
				_ = device.delta.Close()
			}
			if err != nil {
				return fmt.Errorf("teacher sequence %d: %w", i, err)
			}
			return fmt.Errorf("missing teacher boundary for sequence %d", i)
		}
		if shared.root.device == nil {
			boundary := device.promptBoundary
			shared.root = recurrentMoEResidentSnapshot{tokens: slices.Clone(prompt[:boundary.position]), state: boundary, device: device, capacity: capacity}
		}
		if i > 0 && cache.resumed == 0 {
			return fmt.Errorf("training archive not shared at sequence %d", i)
		}
		var mem *recurrentMoENumberMemory
		var spans *semanticMemory
		if data.Task == "semantic-v1" {
			spans = archive.ask(ex.Question)
		} else {
			mem = recurrentMoENumberKeys(prompt, s.Tokenizer)
		}
		if data.FirstFieldOnly {
			j, previous, value, e := firstSemanticValueBoundary(ex.Answer, target, func(ids []int32) string { return s.Tokenizer.DecodeWithOptions(ids, true) })
			if e != nil {
				return fmt.Errorf("teacher sequence %d: %w", i, e)
			}
			if spans == nil || len(device.promptMixed) != m.cfg.HiddenSize {
				return fmt.Errorf("missing teacher prompt state for sequence %d", i)
			}
			step := recurrentMoETeacherStep{Seed: ex.Seed, Revision: revision, Position: j, PromptTokens: len(prompt), PromptHidden: device.promptMixed}
			if e = spans.align(&step, previous, ex.Sources[0], value); e != nil {
				return fmt.Errorf("teacher example %d field 0: %w", i, e)
			}
			step.Probes = data.Probes
			for _, probeText := range data.Probes {
				probeState, probeErr := m.probeHidden(ctx, probeText, s.Tokenizer, state, device, capacity)
				if probeErr != nil {
					return fmt.Errorf("teacher example %d probe: %w", i, probeErr)
				}
				step.ProbeHidden = append(step.ProbeHidden, probeState)
			}
			step.Hidden, e = m.recurrentMoETeacherFirstFieldHidden(ctx, target, j, state, device)
			if e != nil {
				return fmt.Errorf("teacher example %d: %w", i, e)
			}
			if e = encoder.Encode(step); e != nil {
				return e
			}
			fmt.Fprintf(os.Stderr, "teacher example %d/%d, tokens=%d reused=%d\n", i+1, len(data.Examples), len(prompt), cache.resumed)
			continue
		}
		var prefix strings.Builder
		field := 0
		device.captureMixed = true
		if spans != nil {
			// The string copy head trains on hidden states alone.
			logits = nil
		}
		for j, token := range target {
			if err := ctx.Err(); err != nil {
				return err
			}
			if spans != nil {
				if previous, ok := semanticHistory(prefix.String()); ok {
					if field >= len(ex.Sources) || len(previous) != field || len(device.lastMixed) != m.cfg.HiddenSize {
						return fmt.Errorf("invalid semantic boundary in example %d", i)
					}
					remaining, ok := strings.CutPrefix(ex.Answer, prefix.String())
					value, _, closed := strings.Cut(remaining, `"`)
					if !ok || !closed || value == "" {
						return fmt.Errorf("invalid semantic target in example %d", i)
					}
					step := recurrentMoETeacherStep{Seed: ex.Seed, Revision: revision, Position: j, PromptTokens: len(prompt), Hidden: device.lastMixed}
					if err := spans.align(&step, previous, ex.Sources[field], value); err != nil {
						return fmt.Errorf("teacher example %d field %d: %w", i, field, err)
					}
					if err := encoder.Encode(step); err != nil {
						return err
					}
					field++
				}
				prefix.WriteString(s.Tokenizer.DecodeWithOptions(target[j:j+1], true))
			} else if recurrentMoEDigit(token) {
				if j == 0 || len(device.lastMixed) != m.cfg.HiddenSize {
					return fmt.Errorf("missing readout at token %d", j)
				}
				step := recurrentMoETeacherStep{Seed: ex.Seed, Revision: revision, PromptTokens: len(prompt), Position: j, Target: token - recurrentMoEZero, Hidden: device.lastMixed, Logits: logits[recurrentMoEZero : recurrentMoEZero+10], Positive: -1}
				if !recurrentMoEDigit(target[j-1]) {
					if field >= len(ex.Sources) {
						return fmt.Errorf("missing teacher alignment")
					}
					step.Query = recurrentMoENumberQuery(target[:j])
					step.Groups = mem.groups(target[:j])
					value, _ := recurrentMoEDigitRun(target[j:])
					step.Positive, err = mem.locate(step.Groups, ex.Sources[field], value)
					if err != nil {
						return fmt.Errorf("example %d: %w", i, err)
					}
					field++
				}
				if err := encoder.Encode(step); err != nil {
					return err
				}
			}
			if j+1 < len(target) {
				if err := m.forwardToken(int(token), state, logits, device, nil); err != nil {
					return fmt.Errorf("teacher step %d: %w", j, err)
				}
			}
		}
		if field != len(ex.Sources) {
			return fmt.Errorf("unused teacher alignment")
		}
		fmt.Fprintf(os.Stderr, "teacher example %d/%d, tokens=%d reused=%d\n", i+1, len(data.Examples), len(prompt), cache.resumed)
	}
	return nil
}
