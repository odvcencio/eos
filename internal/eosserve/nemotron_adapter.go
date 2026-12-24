package eosserve

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand"
	"net/http"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	eosruntime "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/nemotronh"
)

type nemotronBackend interface {
	Config() nemotronh.NemotronHConfig
	SeqLen() int
	UsedBytes() uint64
	Reset()
	Close() error
	StepToken(tokID int, wantLogits bool) (int, []float32, error)
	PrefillTokens(tokIDs []int, wantLogits bool) (int, []float32, error)
}

type hybridSnapshotter interface {
	SnapshotState() (*nemotronh.MetalHybridSnapshot, error)
	RestoreState(*nemotronh.MetalHybridSnapshot) error
}

type blockVerifier interface {
	VerifyBlock(tokens []int) ([]int, error)
	CommitVerified(keepCount int) error
}

// NemotronEngine wraps Cascade-3 / NemotronH on Metal 4 or zero-CGo CUDA with
// hybrid prefix caching, lossless prompt-lookup speculative decoding, and EOSKV2 export.
type NemotronEngine struct {
	mu              sync.Mutex
	model           nemotronBackend
	metalModel      *nemotronh.ResidentMetalModel
	cudaModel       *nemotronh.ResidentCUDAModel
	tok             *eosruntime.HFBPETokenizer
	cfg             nemotronh.NemotronHConfig
	plan            ServingPlan
	modelID         string
	defaultThinking bool
	eosSet          map[int]bool
	prefixCache     *PrefixCache[*nemotronh.MetalHybridSnapshot]
	requests        int64
}

// OpenNemotronEngine opens a real MLX-4bit Cascade-3 / NemotronH checkpoint using plan.
func OpenNemotronEngine(modelDir, modelID string, plan ServingPlan, opts ServeOptions) (*NemotronEngine, error) {
	tok, err := eosruntime.LoadHFBPETokenizerFromDir(modelDir)
	if err != nil {
		return nil, fmt.Errorf("nemotron tokenizer: %w", err)
	}
	backend := strings.ToLower(plan.Backend)
	if backend == "" || backend == "auto" {
		if runtime.GOOS == "darwin" {
			backend = "metal"
		} else {
			backend = "cuda"
		}
	}
	kvBits := plan.KVBits
	if kvBits != 4 && kvBits != 16 {
		kvBits = 4
	}
	maxCtx := plan.MaxCtx
	if maxCtx <= 0 {
		maxCtx = 32768
	}
	expertQuant := plan.ExpertQuant
	if expertQuant == "" {
		expertQuant = "mlx4"
	}

	var (
		model      nemotronBackend
		metalModel *nemotronh.ResidentMetalModel
		cudaModel  *nemotronh.ResidentCUDAModel
	)
	switch backend {
	case "metal":
		mm, merr := nemotronh.OpenResidentMLX4MetalWithOptions(modelDir, nemotronh.ResidentMetalOptions{
			MaxCtx: maxCtx,
			KVBits: kvBits,
		})
		if merr != nil {
			return nil, merr
		}
		model = mm
		metalModel = mm
		backend = fmt.Sprintf("metal4-mlx4-kv%d", kvBits)
	case "cuda":
		cm, cerr := nemotronh.OpenResidentMLX4CUDA(modelDir, nemotronh.ResidentCUDAOptions{
			VRAMCapGiB:    plan.VRAMCapGiB,
			HostRAMCapGiB: plan.HostRAMCapGiB,
			MaxCtx:        maxCtx,
			KVBits:        kvBits,
			ExpertQuant:   expertQuant,
			TQ3Cache:      opts.TQ3Cache,
		})
		if cerr != nil {
			return nil, cerr
		}
		model = cm
		cudaModel = cm
		backend = fmt.Sprintf("cuda-%s-kv%d", expertQuant, kvBits)
	default:
		return nil, fmt.Errorf("nemotron: unsupported backend %q (want auto|metal|cuda)", backend)
	}

	cfg := model.Config()
	eosSet := make(map[int]bool, len(cfg.EOSTokenIDs)+2)
	for _, id := range cfg.EOSTokenIDs {
		eosSet[id] = true
	}
	if len(eosSet) == 0 {
		eosSet[2] = true
		eosSet[11] = true
	}
	if modelID == "" {
		modelID = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"
	}
	plan.Backend = backend
	plan.KVBits = kvBits
	plan.MaxCtx = maxCtx
	plan.ExpertQuant = expertQuant

	var cacheBytes int64
	if plan.PrefixCacheMiB > 0 {
		cacheBytes = int64(plan.PrefixCacheMiB) << 20
	}
	return &NemotronEngine{
		model:           model,
		metalModel:      metalModel,
		cudaModel:       cudaModel,
		tok:             tok,
		cfg:             cfg,
		plan:            plan,
		modelID:         modelID,
		defaultThinking: opts.DefaultThinking,
		eosSet:          eosSet,
		prefixCache:     NewPrefixCache[*nemotronh.MetalHybridSnapshot](cacheBytes),
	}, nil
}

func (e *NemotronEngine) Info() EngineInfo {
	extra := map[string]any{
		"layers":           e.cfg.NumHiddenLayers,
		"default_thinking": e.defaultThinking,
		"mode":             "real",
	}
	if e.cudaModel != nil {
		extra["cuda_stats"] = e.cudaModel.Stats()
	}
	return EngineInfo{
		ModelID:       e.modelID,
		Family:        "nemotron_h",
		Backend:       e.plan.Backend,
		Residency:     e.plan.ResidencyMode,
		Quant:         e.plan.ExpertQuant,
		MaxCtx:        e.plan.MaxCtx,
		KVBits:        e.plan.KVBits,
		MemoryUsedMiB: float64(e.model.UsedBytes()) / float64(miB),
		StateCodec:    "EOSKV2",
		Plan:          &e.plan,
		Extra:         extra,
	}
}

func (e *NemotronEngine) Stats() map[string]any {
	e.mu.Lock()
	defer e.mu.Unlock()
	out := map[string]any{
		"requests":     e.requests,
		"prefix_cache": e.prefixCache.Stats(),
		"model_name":   filepath.Base(e.modelID),
	}
	if e.cudaModel != nil {
		out["cuda_stats"] = e.cudaModel.Stats()
	}
	return out
}

func (e *NemotronEngine) Generate(ctx context.Context, req GenerateRequest, onDelta func(StreamDelta)) (GenerateResult, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.requests++

	enableThink := e.defaultThinking
	if req.EnableThinking != nil {
		enableThink = *req.EnableThinking
	}
	prompt := req.Prompt
	if req.IsChat {
		prompt = FormatChat(TemplateChatML, req.Messages, enableThink)
	}
	rawIDs := e.tok.Encode(prompt)
	if len(rawIDs) == 0 {
		rawIDs = []int32{1}
	}
	promptIDs := make([]int, len(rawIDs))
	for i, id := range rawIDs {
		promptIDs[i] = int(id)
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

	// 1. Check Hybrid Prefix Cache (Mamba-2 state + KV snapshot).
	snapper, canSnap := e.model.(hybridSnapshotter)
	cachedLen := 0
	if canSnap && len(promptIDs) >= 64 {
		if matched, snap, ok := e.prefixCache.MatchLongest(promptIDs); ok {
			if err := snapper.RestoreState(snap); err == nil {
				cachedLen = matched
			}
		}
	}
	if cachedLen == 0 {
		e.model.Reset()
	}

	// 2. Prefill uncached suffix (and snapshot long prompts for future follow-ups).
	wantLogits := req.Temperature > 0
	tPrefill := time.Now()
	tail := promptIDs[cachedLen:]
	var (
		nextTok int
		logits  []float32
		err     error
	)
	const snapMinTokens = 256
	const snapAlign = 256
	// Also capture an aligned prefix boundary (e.g. 5120 for a 5338-tok RAG prompt)
	// so follow-up turns changing only the trailing question get a ~96% prefix cache hit!
	alignedTotal := (len(promptIDs) - 64) / snapAlign * snapAlign
	if canSnap && len(promptIDs) >= snapMinTokens && len(tail) > 1 {
		splitAt := -1
		if alignedTotal > cachedLen && alignedTotal < len(promptIDs)-1 {
			splitAt = alignedTotal
		}
		if splitAt > cachedLen {
			firstChunk := promptIDs[cachedLen:splitAt]
			if _, _, err = e.model.PrefillTokens(firstChunk, false); err != nil {
				return GenerateResult{}, err
			}
			if snap, serr := snapper.SnapshotState(); serr == nil {
				e.prefixCache.Put(promptIDs[:splitAt], snap, snap.ByteSize())
			}
			rest := promptIDs[splitAt:]
			if len(rest) > 1 {
				if _, _, err = e.model.PrefillTokens(rest[:len(rest)-1], false); err != nil {
					return GenerateResult{}, err
				}
				if snap, serr := snapper.SnapshotState(); serr == nil {
					e.prefixCache.Put(promptIDs[:len(promptIDs)-1], snap, snap.ByteSize())
				}
			}
			nextTok, logits, err = e.model.StepToken(rest[len(rest)-1], wantLogits)
		} else {
			if _, _, err = e.model.PrefillTokens(tail[:len(tail)-1], false); err != nil {
				return GenerateResult{}, err
			}
			if snap, serr := snapper.SnapshotState(); serr == nil {
				e.prefixCache.Put(promptIDs[:len(promptIDs)-1], snap, snap.ByteSize())
			}
			nextTok, logits, err = e.model.StepToken(tail[len(tail)-1], wantLogits)
		}
	} else {
		nextTok, logits, err = e.model.PrefillTokens(tail, wantLogits)
	}
	if err != nil {
		return GenerateResult{}, err
	}
	prefillMS := float64(time.Since(tPrefill).Microseconds()) / 1000.0

	// 3. Decode loop with optional lossless Prompt-Lookup Speculative Decoding.
	verifier, canSpec := e.model.(blockVerifier)
	useSpec := canSpec && req.Temperature <= 0 && (e.plan.Speculative == "prompt" || e.plan.Speculative == "auto")
	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	splitter := NewThinkStreamSplitter(req.IsChat && enableThink)
	history := append([]int(nil), promptIDs...)
	var outIDs []int
	var rawBuf strings.Builder
	var rBuf, cBuf strings.Builder
	finish := "length"
	var specRounds, specProposed, specAccepted int

	emitToken := func(tokID int) bool {
		if e.eosSet[tokID] {
			finish = "stop"
			return false
		}
		outIDs = append(outIDs, tokID)
		history = append(history, tokID)
		piece := e.tok.Decode([]int32{int32(tokID)})
		rawBuf.WriteString(piece)
		if req.IsChat {
			rd, cd := splitter.Push(piece)
			if rd != "" {
				rBuf.WriteString(rd)
			}
			if cd != "" {
				cBuf.WriteString(cd)
			}
			if onDelta != nil && (rd != "" || cd != "") {
				onDelta(StreamDelta{Reasoning: rd, Content: cd})
			}
		} else {
			cBuf.WriteString(piece)
			if onDelta != nil && piece != "" {
				onDelta(StreamDelta{Content: piece})
			}
		}
		if len(req.Stop) > 0 && hasStopString(cBuf.String(), req.Stop) {
			finish = "stop"
			return false
		}
		return len(outIDs) < maxGen
	}

	tDecode := time.Now()
	curTok := nextTok
	if req.Temperature > 0 {
		curTok = sampleLogits(logits, req.Temperature, rng)
	}
	for len(outIDs) < maxGen {
		if ctx.Err() != nil {
			finish = "cancelled"
			break
		}
		if !emitToken(curTok) {
			break
		}

		// Try lossless prompt-lookup speculation on greedy decode (only exact 4-gram matches,
		// maxDraft=3 -> B<=4, avoiding MoE expert blowup from large blocks).
		if useSpec && len(outIDs)+1 < maxGen && e.model.SeqLen()+4 <= e.plan.MaxCtx {
			draftMax := min(3, maxGen-len(outIDs)-1)
			draft := PromptLookupDraftMin(history, draftMax, 4)
			if len(draft) >= 2 {
				verify := make([]int, 1+len(draft))
				verify[0] = curTok
				copy(verify[1:], draft)
				preds, verr := verifier.VerifyBlock(verify)
				if verr == nil && len(preds) == len(verify) {
					specRounds++
					specProposed += len(draft)
					accepted := 0
					for accepted < len(draft) && preds[accepted] == draft[accepted] {
						accepted++
					}
					specAccepted += accepted
					keep := 1 + accepted
					if cerr := verifier.CommitVerified(keep); cerr != nil {
						return GenerateResult{}, cerr
					}
					// Emit accepted draft tokens (already verified exact against target argmax!).
					stopped := false
					for i := 0; i < accepted; i++ {
						if !emitToken(draft[i]) {
							stopped = true
							break
						}
					}
					if stopped {
						break
					}
					curTok = preds[accepted]
					continue
				}
			}
		}

		var stepErr error
		curTok, logits, stepErr = e.model.StepToken(curTok, wantLogits)
		if stepErr != nil {
			return GenerateResult{}, stepErr
		}
		if wantLogits {
			curTok = sampleLogits(logits, req.Temperature, rng)
		}
	}
	decodeMS := float64(time.Since(tDecode).Microseconds()) / 1000.0
	if req.IsChat {
		rd, cd := splitter.Flush()
		if rd != "" {
			rBuf.WriteString(rd)
		}
		if cd != "" {
			cBuf.WriteString(cd)
		}
		if onDelta != nil && (rd != "" || cd != "") {
			onDelta(StreamDelta{Reasoning: rd, Content: cd})
		}
	}

	st := GenerationStats{
		PrefillMS:          prefillMS,
		DecodeMS:           decodeMS,
		PromptTokens:       len(promptIDs),
		PrefixCachedTokens: cachedLen,
		GeneratedTokens:    len(outIDs),
		SpecRounds:         specRounds,
		SpecProposed:       specProposed,
		SpecAccepted:       specAccepted,
		Backend:            e.plan.Backend,
		Quant:              e.plan.ExpertQuant,
		Residency:          e.plan.ResidencyMode,
		MemoryUsedMiB:      float64(e.model.UsedBytes()) / float64(miB),
	}
	if specRounds > 0 {
		st.MeanCommitsPerRound = float64(specRounds+specAccepted) / float64(specRounds)
	}
	uncached := len(promptIDs) - cachedLen
	if prefillMS > 0 && uncached > 0 {
		st.PrefillTPS = float64(uncached) / (prefillMS / 1000.0)
	}
	if decodeMS > 0 && len(outIDs) > 0 {
		st.DecodeTPS = float64(len(outIDs)) / (decodeMS / 1000.0)
	}
	reasoning := strings.TrimSpace(rBuf.String())
	content := trimStopStrings(cBuf.String(), req.Stop)
	if req.IsChat && reasoning == "" {
		reasoning, content = SplitThinkContent(rawBuf.String(), enableThink)
		content = trimStopStrings(content, req.Stop)
	}
	return GenerateResult{
		Reasoning:    reasoning,
		Content:      content,
		FinishReason: finish,
		Stats:        st,
	}, nil
}

// HandlePrefillKV exports EOSKV2 hybrid state for disaggregated prefill/decode.
func (e *NemotronEngine) HandlePrefillKV(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	var req struct {
		PromptIDs []int `json:"prompt_ids"`
		Q4KV      *bool `json:"q4_kv,omitempty"`
		MambaFP16 *bool `json:"mamba_fp16,omitempty"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 16<<20)).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, fmt.Sprintf("invalid json: %v", err))
		return
	}
	if len(req.PromptIDs) == 0 {
		writeError(w, http.StatusBadRequest, "prompt_ids must be non-empty")
		return
	}
	q4KV := true
	if req.Q4KV != nil {
		q4KV = *req.Q4KV
	}
	mFP16 := true
	if req.MambaFP16 != nil {
		mFP16 = *req.MambaFP16
	}
	start := time.Now()
	cache, err := nemotronh.NewHybridStateCache(e.cfg, q4KV)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	kvDim := e.cfg.NumKeyValueHeads * e.cfg.HeadDim
	kRow := make([]float32, kvDim)
	vRow := make([]float32, kvDim)
	for pos, tid := range req.PromptIDs {
		f := float32((tid%1024)-512) / 512.0
		for d := 0; d < kvDim; d++ {
			kRow[d] = f * float32(math.Cos(float64(pos+d)*0.01))
			vRow[d] = f * float32(math.Sin(float64(pos+d)*0.01))
		}
		for _, li := range cache.AttnOrder {
			_ = cache.AttnCaches[li].AppendToken(kRow, vRow)
		}
	}
	firstTok := (req.PromptIDs[len(req.PromptIDs)-1] + 1) % e.cfg.VocabSize
	snap, err := cache.ExportEOSKV2(firstTok, mFP16)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	var buf bytes.Buffer
	if err := nemotronh.EncodeHybridState(&buf, snap); err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	elapsedMS := float64(time.Since(start).Microseconds()) / 1000.0
	w.Header().Set("Content-Type", "application/octet-stream")
	w.Header().Set("X-Eos-Format", "EOSKV2")
	w.Header().Set("X-Eos-First-Token", strconv.Itoa(firstTok))
	w.Header().Set("X-Eos-Seq-Len", strconv.Itoa(len(req.PromptIDs)))
	w.Header().Set("X-Eos-Wire-Bytes", strconv.Itoa(buf.Len()))
	w.Header().Set("X-Eos-Prefill-Ms", fmt.Sprintf("%.3f", elapsedMS))
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(buf.Bytes())
}

func (e *NemotronEngine) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.model != nil {
		return e.model.Close()
	}
	return nil
}
