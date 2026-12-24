package eosserve

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"path/filepath"
	"strings"
	"sync"
	"time"

	eosruntime "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/mistral"
)

// MistralEngine adapts Small 4 and Nano Mistral checkpoints to eosserve.Engine.
type MistralEngine struct {
	mu       sync.Mutex
	dec      *mistral.Decoder
	weights  *mistral.Weights
	dev      mistral.Device
	tok      *eosruntime.HFBPETokenizer
	cfg      mistral.Config
	plan     ServingPlan
	modelID  string
	eosSet   map[int]bool
	requests int64
}

// OpenMistralEngine loads a native Mistral checkpoint using the resolved consumer ServingPlan.
func OpenMistralEngine(modelDir, modelID string, plan ServingPlan) (*MistralEngine, error) {
	cfgPath := filepath.Join(modelDir, "params.json")
	cfg, err := mistral.ReadConfigFile(cfgPath)
	if err != nil {
		return nil, fmt.Errorf("mistral config: %w", err)
	}
	tok, err := eosruntime.LoadHFBPETokenizerFromDir(modelDir)
	if err != nil {
		return nil, fmt.Errorf("mistral tokenizer: %w", err)
	}
	w, err := mistral.OpenWeights(modelDir)
	if err != nil {
		return nil, fmt.Errorf("mistral weights: %w", err)
	}
	cleanup := true
	defer func() {
		if cleanup {
			_ = w.Close()
		}
	}()

	maxCtx := plan.MaxCtx
	if maxCtx <= 0 || uint64(maxCtx) > cfg.MaxContext {
		maxCtx = int(min(uint64(4096), cfg.MaxContext))
	}

	var dev mistral.Device
	var dec *mistral.Decoder
	backend := strings.ToLower(plan.Backend)
	if backend == "" || backend == "auto" {
		backend = "cpu"
	}
	if backend != "cpu" {
		d, derr := mistral.OpenDevice(backend)
		if derr != nil {
			backend = "cpu"
		} else {
			dev = d
			denseBudget := uint64(8192) << 20
			expertBudget := uint64(0)
			if plan.VRAMCapGiB > 0 {
				totalB := uint64(plan.VRAMCapGiB * float64(giB))
				denseBudget = totalB / 2
				if totalB > denseBudget+giB {
					expertBudget = totalB - denseBudget - giB
				}
			}
			dec, err = mistral.NewGPUDecoder(cfg, w, maxCtx, dev, denseBudget, expertBudget)
			if err != nil {
				_ = dev.Close()
				return nil, fmt.Errorf("mistral gpu decoder: %w", err)
			}
		}
	}
	if dec == nil {
		dec, err = mistral.NewDecoder(cfg, w, maxCtx)
		if err != nil {
			return nil, fmt.Errorf("mistral cpu decoder: %w", err)
		}
		if plan.HostRAMCapGiB > 0 {
			_ = dec.EnableExpertCache(uint64(plan.HostRAMCapGiB * float64(giB)))
		}
	}
	plan.Backend = backend
	plan.MaxCtx = maxCtx
	if modelID == "" {
		modelID = filepath.Base(modelDir)
	}
	eosSet := map[int]bool{2: true}
	cleanup = false
	return &MistralEngine{
		dec:     dec,
		weights: w,
		dev:     dev,
		tok:     tok,
		cfg:     cfg,
		plan:    plan,
		modelID: modelID,
		eosSet:  eosSet,
	}, nil
}

func (e *MistralEngine) Info() EngineInfo {
	var memMiB float64
	if st := e.dec.DeviceStats(); st != nil {
		memMiB = float64(st.DenseBytes+st.ExpertBytes+st.KVBytes+st.RecurrentBytes) / float64(miB)
	}
	return EngineInfo{
		ModelID:       e.modelID,
		Family:        "mistral",
		Backend:       e.plan.Backend,
		Residency:     e.plan.ResidencyMode,
		Quant:         e.plan.ExpertQuant,
		MaxCtx:        e.plan.MaxCtx,
		KVBits:        e.plan.KVBits,
		MemoryUsedMiB: memMiB,
		Plan:          &e.plan,
	}
}

func (e *MistralEngine) Stats() map[string]any {
	e.mu.Lock()
	defer e.mu.Unlock()
	out := map[string]any{"requests": e.requests}
	if st := e.dec.DeviceStats(); st != nil {
		out["device_stats"] = st
	}
	return out
}

func (e *MistralEngine) Generate(ctx context.Context, req GenerateRequest, onDelta func(StreamDelta)) (GenerateResult, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.requests++

	prompt := req.Prompt
	if req.IsChat {
		prompt = FormatChat(TemplateMistral, req.Messages, false)
	}
	promptIDs := e.tok.Encode(prompt)
	if len(promptIDs) == 0 {
		promptIDs = []int32{1}
	}
	if len(promptIDs) >= e.plan.MaxCtx {
		return GenerateResult{}, fmt.Errorf("prompt (%d tokens) exceeds max_ctx %d", len(promptIDs), e.plan.MaxCtx)
	}
	maxGen := req.MaxTokens
	if maxGen <= 0 {
		maxGen = 256
	}
	if len(promptIDs)+maxGen > e.plan.MaxCtx {
		maxGen = e.plan.MaxCtx - len(promptIDs)
	}

	e.dec.Reset()
	tPrefill := time.Now()
	for i := 0; i < len(promptIDs)-1; i++ {
		if ctx.Err() != nil {
			return GenerateResult{}, ctx.Err()
		}
		if err := e.dec.Consume(int(promptIDs[i])); err != nil {
			return GenerateResult{}, err
		}
	}
	logits, err := e.dec.Step(int(promptIDs[len(promptIDs)-1]))
	if err != nil {
		return GenerateResult{}, err
	}
	prefillMS := float64(time.Since(tPrefill).Microseconds()) / 1000.0

	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	tDecode := time.Now()
	var outIDs []int
	var textBuf strings.Builder
	finish := "length"
	for step := 0; step < maxGen; step++ {
		if ctx.Err() != nil {
			finish = "cancelled"
			break
		}
		tokID := sampleLogits(logits, req.Temperature, rng)
		if e.eosSet[tokID] {
			finish = "stop"
			break
		}
		outIDs = append(outIDs, tokID)
		piece := e.tok.Decode([]int32{int32(tokID)})
		textBuf.WriteString(piece)
		if onDelta != nil && piece != "" {
			onDelta(StreamDelta{Content: piece})
		}
		if len(req.Stop) > 0 && hasStopString(textBuf.String(), req.Stop) {
			finish = "stop"
			break
		}
		if step+1 < maxGen {
			logits, err = e.dec.Step(tokID)
			if err != nil {
				return GenerateResult{}, err
			}
		}
	}
	decodeMS := float64(time.Since(tDecode).Microseconds()) / 1000.0
	st := GenerationStats{
		PrefillMS:       prefillMS,
		DecodeMS:        decodeMS,
		PromptTokens:    len(promptIDs),
		GeneratedTokens: len(outIDs),
		Backend:         e.plan.Backend,
		Quant:           e.plan.ExpertQuant,
		Residency:       e.plan.ResidencyMode,
	}
	if prefillMS > 0 {
		st.PrefillTPS = float64(len(promptIDs)) / (prefillMS / 1000.0)
	}
	if decodeMS > 0 && len(outIDs) > 0 {
		st.DecodeTPS = float64(len(outIDs)) / (decodeMS / 1000.0)
	}
	return GenerateResult{
		Content:      trimStopStrings(textBuf.String(), req.Stop),
		FinishReason: finish,
		Stats:        st,
	}, nil
}

func (e *MistralEngine) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.dev != nil {
		_ = e.dev.Close()
		e.dev = nil
	}
	if e.weights != nil {
		_ = e.weights.Close()
		e.weights = nil
	}
	return nil
}

func sampleLogits(logits []float32, temp float64, rng *rand.Rand) int {
	if len(logits) == 0 {
		return 0
	}
	if temp <= 0 {
		best := 0
		bv := logits[0]
		for i := 1; i < len(logits); i++ {
			if logits[i] > bv {
				bv = logits[i]
				best = i
			}
		}
		return best
	}
	invT := 1.0 / temp
	maxL := float64(logits[0]) * invT
	for i := 1; i < len(logits); i++ {
		if v := float64(logits[i]) * invT; v > maxL {
			maxL = v
		}
	}
	sum := 0.0
	probs := make([]float64, len(logits))
	for i, l := range logits {
		p := math.Exp(float64(l)*invT - maxL)
		probs[i] = p
		sum += p
	}
	target := rng.Float64() * sum
	run := 0.0
	for i, p := range probs {
		run += p
		if run >= target {
			return i
		}
	}
	return len(logits) - 1
}

func hasStopString(s string, stops []string) bool {
	for _, st := range stops {
		if st != "" && strings.Contains(s, st) {
			return true
		}
	}
	return false
}

func trimStopStrings(s string, stops []string) string {
	for _, st := range stops {
		if st != "" {
			if idx := strings.Index(s, st); idx >= 0 {
				s = s[:idx]
			}
		}
	}
	return s
}
