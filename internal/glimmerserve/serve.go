package glimmerserve

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"

	eosruntime "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/museglimmer"
)

const (
	glimmerBOS = 200000
	glimmerEOS = 200001
	glimmerEOM = 200007
	glimmerEOT = 200008
)

var glimmerStopIDs = []int{glimmerEOS, glimmerEOT}

// Exported token constants for CLI callers.
const (
	GlimmerBOS = glimmerBOS
	GlimmerEOS = glimmerEOS
	GlimmerEOM = glimmerEOM
	GlimmerEOT = glimmerEOT
)

// GlimmerEngine abstracts the CUDA SM120 and Apple Silicon Metal 4 Muse Glimmer engines.
type GlimmerEngine interface {
	Config() museglimmer.Config
	Stats() museglimmer.GenerateStats
	Reset()
	ForwardToken(int) ([]float32, error)
	ForwardTokenGreedy(int) (int, error)
	Generate([]int, museglimmer.GenerateOptions) ([]int, museglimmer.GenerateStats, error)
	Close() error
}

type drafterSetter interface {
	SetDrafter(museglimmer.TokenDrafter)
}

type gpuDrafterAttacher interface {
	AttachDFlash2GPU(*museglimmer.RealDFlash2Drafter, string) error
}

// Config configures the reusable OpenAI-compatible Muse Glimmer HTTP server.
type Config struct {
	ModelDir     string
	ModelID      string
	Addr         string
	VRAMCapGiB   float64
	PinSpillMiB  uint64
	KVBits       int
	MaxCtx       int
	PrefillBatch int
	SlotPrefill  bool
	MaxBatch     int
	DFlashDir    string
	DFlashMode   string
	PrefillNode  string
	TQ3Fit       bool
	Stderr       io.Writer
}

func AttachDrafter(eng GlimmerEngine, drafter museglimmer.TokenDrafter) bool {
	setter, ok := eng.(drafterSetter)
	if !ok {
		return false
	}
	setter.SetDrafter(drafter)
	return true
}

func TargetVRAMCapForDFlash(vramGB float64, mode string, hasDFlash bool) float64 {
	if !hasDFlash || vramGB <= 0 || mode == "cpu" {
		return vramGB
	}
	// Shared-staging dflash-staged borrows SM120Engine's spill buffers (~44 MiB extra VRAM).
	reserve := 0.08
	if mode == "gpu" || ((mode == "" || mode == "auto") && vramGB >= 17.5) {
		reserve = 1.76
	}
	if vramGB <= reserve+1.0 {
		return vramGB
	}
	return vramGB - reserve
}

func AttachDFlashDrafter(eng GlimmerEngine, df *museglimmer.RealDFlash2Drafter, mode string, stderr io.Writer, quiet bool) museglimmer.TokenDrafter {
	if df == nil {
		return nil
	}
	if mode == "" {
		mode = "auto"
	}
	if stderr == nil {
		stderr = os.Stderr
	}
	if mode != "cpu" {
		if att, ok := eng.(gpuDrafterAttacher); ok {
			if err := att.AttachDFlash2GPU(df, mode); err == nil {
				AttachDrafter(eng, df)
				if !quiet {
					fmt.Fprintf(stderr, "attached GPU DFlash-2 drafter (mode=%s)\n", eng.Stats().DFlashMode)
				}
				return df
			} else if mode == "gpu" || mode == "staged" {
				fmt.Fprintf(stderr, "warning: GPU DFlash-2 attach (mode=%s) failed: %v; falling back to CPU INT8\n", mode, err)
			}
		}
	}
	if qerr := df.QuantizeINT8(); qerr != nil {
		fmt.Fprintf(stderr, "warning: dflash INT8 quantize skipped: %v\n", qerr)
	}
	AttachDrafter(eng, df)
	return df
}

func OpenGlimmerEngineWithOptions(modelDir string, opts museglimmer.SM120Options) (GlimmerEngine, error) {
	eng, err := museglimmer.OpenSM120EngineWithOptions(modelDir, opts)
	if errors.Is(err, museglimmer.ErrCUDAUnavailable) {
		return museglimmer.OpenMetalEngineWithOptions(modelDir, opts)
	}
	return eng, err
}

// Serve loads Muse Glimmer from cfg.ModelDir and serves OpenAI-compatible HTTP endpoints until ctx is cancelled.
func Serve(ctx context.Context, cfg Config) error {
	if cfg.ModelDir == "" {
		return fmt.Errorf("glimmerserve: model directory is required")
	}
	if cfg.ModelID == "" {
		cfg.ModelID = "muse-glimmer-1.5-30b-nvfp4"
	}
	if cfg.Addr == "" {
		cfg.Addr = "127.0.0.1:8080"
	}
	if cfg.KVBits == 0 {
		cfg.KVBits = 4
	}
	if cfg.PrefillBatch == 0 {
		cfg.PrefillBatch = 64
	}
	if cfg.MaxBatch == 0 {
		cfg.MaxBatch = 4
	}
	if cfg.DFlashMode == "" {
		cfg.DFlashMode = "auto"
	}
	stderr := cfg.Stderr
	if stderr == nil {
		stderr = os.Stderr
	}
	tok, err := eosruntime.LoadHFBPETokenizerFromDir(cfg.ModelDir)
	if err != nil {
		return fmt.Errorf("load tokenizer: %w", err)
	}
	targetVRAM := TargetVRAMCapForDFlash(cfg.VRAMCapGiB, cfg.DFlashMode, cfg.DFlashDir != "")
	eng, err := OpenGlimmerEngineWithOptions(cfg.ModelDir, museglimmer.SM120Options{
		PinSpillMiB:   cfg.PinSpillMiB,
		VRAMCapGiB:    targetVRAM,
		FullKVBits:    cfg.KVBits,
		MaxFullSlots:  cfg.MaxCtx,
		PrefillBatch:  cfg.PrefillBatch,
		MaxBatchSlots: cfg.MaxBatch,
		SlotPrefill:   cfg.SlotPrefill,
		TQ3Fit:        cfg.TQ3Fit,
	})
	if err != nil {
		return fmt.Errorf("open engine: %w", err)
	}
	defer eng.Close()

	var drafter museglimmer.TokenDrafter
	if cfg.DFlashDir != "" {
		df, derr := museglimmer.LoadDFlash2Assistant(cfg.DFlashDir)
		if derr != nil {
			return fmt.Errorf("load dflash: %w", derr)
		}
		drafter = AttachDFlashDrafter(eng, df, cfg.DFlashMode, stderr, false)
	}
	st := eng.Stats()
	fmt.Fprintf(stderr, "serving Muse-Glimmer-1.5-30B-NVFP4 on http://%s (gpu_layers=%d tq3_layers=%d cpu_layers=%d lm_head_gpu=%v kv=Q%d ctx=%d prefill_b=%d max_batch=%d gpu_used=%.1fMiB pinned_spill=%.1fMiB async_spill=%v dflash=%s load=%.1fms)\n",
		cfg.Addr, st.GPULayers, st.TQ3Layers, st.CPULayers, st.LMHeadOnGPU, st.FullKVBits, st.MaxFullSlots, st.PrefillBatch, st.MaxBatchSlots, st.GPUUsedMiB, st.PinnedSpillMiB, st.AsyncSpill, st.DFlashMode, st.LoadMS)

	mux, batcher := newServeMuxAndBatcher(cfg.ModelID, eng, tok, cfg.MaxBatch, cfg.ModelDir, drafter)
	if cfg.PrefillNode != "" {
		batcher.setRemotePrefill(NewRemotePrefillClient(cfg.PrefillNode, nil))
		fmt.Fprintf(stderr, "disaggregated prefill offload enabled -> %s (min_tokens=%d)\n", cfg.PrefillNode, batcher.disaggMinTokens)
	}
	defer batcher.close()
	srv := &http.Server{
		Addr:              cfg.Addr,
		Handler:           mux,
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       120 * time.Second,
	}
	errCh := make(chan error, 1)
	go func() {
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
		} else {
			errCh <- nil
		}
	}()
	select {
	case <-ctx.Done():
		shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		return srv.Shutdown(shutCtx)
	case err := <-errCh:
		return err
	}
}

func reasoningStrength(level string) (int, bool) {
	switch strings.ToLower(strings.TrimSpace(level)) {
	case "", "off", "none":
		return 8, false
	case "low":
		return 8, true
	case "medium":
		return 32, true
	case "high":
		return 256, true
	case "xhigh":
		return 512, true
	default:
		return 8, false
	}
}

func formatGlimmerSystemBlockWithTools(customSystem string, strength int, tools []openAITool, rf *openAIResponseFormat) string {
	var parts []string
	parts = append(parts, "You are an open source large language model trained by Meta Superintelligence Labs")
	parts = append(parts, "Knowledge cutoff: 2026-02-28.")
	normSys := effortToStrength.Replace(strings.TrimSpace(customSystem))
	if normSys != "" {
		parts = append(parts, normSys)
	}
	if len(tools) > 0 {
		parts = append(parts, renderToolDefs(tools))
	}
	if rf != nil {
		if rf.Type == "json_schema" && rf.JSONSchema != nil && len(rf.JSONSchema.Schema) > 0 {
			var schemaObj map[string]any
			if err := json.Unmarshal(rf.JSONSchema.Schema, &schemaObj); err == nil {
				parts = append(parts, "In your final response to the user's latest message the output must adhere to the following json schema: "+chatEscape.Replace(renderJSONCompactNoEscape(schemaObj)))
			}
		} else if rf.Type == "json_object" {
			parts = append(parts, "In your final response to the user's latest message the output must be a single compact JSON object.")
		}
	}
	if !strings.Contains(strings.ToLower(normSys), "reasoning strength:") {
		parts = append(parts, fmt.Sprintf("Reasoning strength: %d.", strength))
	}
	parts = append(parts, renderValidRecipients(tools))
	return "<|start|>system<|message|>" + strings.Join(parts, "\n\n") + "<|eot|>"
}

// ChatMessage is an OpenAI-compatible chat message payload.
type ChatMessage struct {
	Role             string           `json:"role"`
	Content          string           `json:"content"`
	Name             string           `json:"name,omitempty"`
	ToolCallID       string           `json:"tool_call_id,omitempty"`
	ToolCalls        []openAIToolCall `json:"tool_calls,omitempty"`
	ReasoningContent string           `json:"reasoning_content,omitempty"`
	Reasoning        string           `json:"reasoning,omitempty"`
	ImageURLs        []string         `json:"-"`
}

type chatMessage = ChatMessage

func (m *ChatMessage) UnmarshalJSON(data []byte) error {
	var raw struct {
		Role             string           `json:"role"`
		Content          json.RawMessage  `json:"content"`
		Name             string           `json:"name"`
		ToolCallID       string           `json:"tool_call_id"`
		ToolCalls        []openAIToolCall `json:"tool_calls"`
		ReasoningContent string           `json:"reasoning_content"`
		Reasoning        string           `json:"reasoning"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	m.Role = raw.Role
	m.Name = raw.Name
	m.ToolCallID = raw.ToolCallID
	m.ToolCalls = raw.ToolCalls
	m.ReasoningContent = raw.ReasoningContent
	m.Reasoning = raw.Reasoning
	if len(raw.Content) == 0 || string(raw.Content) == "null" {
		return nil
	}
	var s string
	if err := json.Unmarshal(raw.Content, &s); err == nil {
		m.Content = s
		return nil
	}
	var parts []struct {
		Type     string `json:"type"`
		Text     string `json:"text"`
		ImageURL struct {
			URL string `json:"url"`
		} `json:"image_url"`
	}
	if err := json.Unmarshal(raw.Content, &parts); err != nil {
		return err
	}
	var textParts []string
	for _, p := range parts {
		switch p.Type {
		case "text", "input_text", "output_text":
			textParts = append(textParts, p.Text)
		case "image_url", "input_image":
			if p.ImageURL.URL != "" {
				m.ImageURLs = append(m.ImageURLs, p.ImageURL.URL)
			}
		}
	}
	m.Content = strings.Join(textParts, "\n")
	return nil
}

func parseStopSequences(raw json.RawMessage) ([]string, error) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return nil, nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		if s == "" {
			return nil, nil
		}
		return []string{s}, nil
	}
	var arr []string
	if err := json.Unmarshal(raw, &arr); err != nil {
		return nil, fmt.Errorf("invalid stop parameter: %w", err)
	}
	return arr, nil
}

func decodeDataURL(u string) ([]byte, error) {
	if idx := strings.Index(u, ","); idx >= 0 && strings.HasPrefix(u, "data:") {
		meta := u[:idx]
		payload := u[idx+1:]
		if strings.Contains(meta, ";base64") {
			return base64.StdEncoding.DecodeString(payload)
		}
		return []byte(payload), nil
	}
	return os.ReadFile(u)
}

func lastNonSystemRole(msgs []chatMessage) string {
	for i := len(msgs) - 1; i >= 0; i-- {
		role := strings.ToLower(strings.TrimSpace(msgs[i].Role))
		if role == "" || role == "system" || role == "developer" {
			continue
		}
		if role != "tool" && strings.TrimSpace(msgs[i].Content) == "" && len(msgs[i].ToolCalls) == 0 && len(msgs[i].ImageURLs) == 0 {
			continue
		}
		return role
	}
	return ""
}

func isPostToolDirect(msgs []chatMessage, allowReasoning bool, tools []openAITool, tc toolChoiceSpec) bool {
	hasTools := len(tools) > 0 && tc.mode != "none"
	return !allowReasoning && hasTools && tc.forcedName == "" && lastNonSystemRole(msgs) == "tool"
}

func FormatChatPrompt(userPrompt string) string {
	return FormatChatMessagesWithReasoning([]ChatMessage{{Role: "user", Content: userPrompt}}, "off")
}

func formatChatMessages(msgs []chatMessage) string {
	return FormatChatMessagesWithReasoning(msgs, "off")
}

func FormatChatMessagesWithReasoning(msgs []ChatMessage, reasoning string) string {
	return formatChatMessagesFull(msgs, reasoning, nil, toolChoiceSpec{mode: "auto"}, nil)
}

func formatChatMessagesFull(msgs []chatMessage, reasoning string, tools []openAITool, tc toolChoiceSpec, rf *openAIResponseFormat) string {
	strength, allowReasoning := reasoningStrength(reasoning)
	activeTools := tools
	if tc.mode == "none" {
		hasHistoryTools := false
		for _, m := range msgs {
			if strings.EqualFold(strings.TrimSpace(m.Role), "tool") || len(m.ToolCalls) > 0 {
				hasHistoryTools = true
				break
			}
		}
		if !hasHistoryTools {
			activeTools = nil
		}
	}
	var customSys string
	rest := msgs
	if len(msgs) > 0 {
		r0 := strings.ToLower(strings.TrimSpace(msgs[0].Role))
		if r0 == "system" || r0 == "developer" {
			customSys = chatEscape.Replace(msgs[0].Content)
			rest = msgs[1:]
		}
	}
	toolCallNames := make(map[string]string)
	for _, m := range msgs {
		for _, call := range m.ToolCalls {
			if call.ID != "" && call.Function.Name != "" {
				toolCallNames[call.ID] = call.Function.Name
			}
		}
	}
	var b strings.Builder
	b.WriteString(formatGlimmerSystemBlockWithTools(customSys, strength, activeTools, rf))
	for i, m := range rest {
		role := strings.ToLower(strings.TrimSpace(m.Role))
		if role == "" {
			role = "user"
		}
		endToken := "<|eot|>"
		if i+1 < len(rest) && strings.ToLower(strings.TrimSpace(rest[i+1].Role)) == role {
			endToken = "<|eom|>"
		}
		switch role {
		case "system", "developer":
			b.WriteString("<|start|>")
			b.WriteString(role)
			b.WriteString("<|message|>")
			b.WriteString(chatEscape.Replace(m.Content))
			b.WriteString("<|eot|>")
		case "user":
			b.WriteString("<|start|>user<|message|>")
			for range m.ImageURLs {
				b.WriteString("<|image_start|><|patch|><|image_end|>")
			}
			b.WriteString(chatEscape.Replace(m.Content))
			b.WriteString("<|eot|>")
		case "tool":
			tname := strings.TrimSpace(m.Name)
			if tname == "" && m.ToolCallID != "" {
				tname = toolCallNames[m.ToolCallID]
				if tname == "" {
					tname = m.ToolCallID
				}
			}
			b.WriteString("<|start|>tool ")
			b.WriteString(roleEscape.Replace(chatEscape.Replace(tname)))
			b.WriteString("<|message|><tool_output name=\"")
			b.WriteString(escAttr(tname))
			b.WriteString("\">\n")
			b.WriteString(chatEscape.Replace(m.Content))
			b.WriteString("\n</tool_output><|eot|>")
		case "assistant":
			rc := m.ReasoningContent
			if rc == "" {
				rc = m.Reasoning
			}
			if rc != "" {
				b.WriteString("<|start|>assistant to=self<|message|>")
				b.WriteString(chatEscape.Replace(rc))
				b.WriteString("<|eom|>")
			}
			if len(m.ToolCalls) > 0 {
				if m.Content != "" {
					b.WriteString("<|start|>assistant to=commentary<|message|>")
					b.WriteString(chatEscape.Replace(m.Content))
					b.WriteString("<|eom|>")
				}
				for j, call := range m.ToolCalls {
					b.WriteString("<|start|>assistant to=")
					b.WriteString(roleEscape.Replace(chatEscape.Replace(call.Function.Name)))
					b.WriteString("<|message|>")
					b.WriteString(renderATEMToolCall(call))
					if j+1 < len(m.ToolCalls) {
						b.WriteString("<|eom|>")
					} else {
						b.WriteString(endToken)
					}
				}
			} else if m.Content != "" || rc == "" {
				b.WriteString("<|start|>assistant to=user<|message|>")
				b.WriteString(chatEscape.Replace(m.Content))
				b.WriteString("<|eot|>")
			}
		default:
			b.WriteString("<|start|>")
			b.WriteString(roleEscape.Replace(chatEscape.Replace(role)))
			b.WriteString("<|message|>")
			for range m.ImageURLs {
				b.WriteString("<|image_start|><|patch|><|image_end|>")
			}
			b.WriteString(chatEscape.Replace(m.Content))
			b.WriteString("<|eot|>")
		}
	}
	hasTools := len(tools) > 0 && tc.mode != "none"
	if allowReasoning || isPostToolDirect(msgs, allowReasoning, tools, tc) {
		b.WriteString("<|start|>assistant")
	} else if hasTools && tc.forcedName != "" {
		b.WriteString("<|start|>assistant to=self<|message|><|eom|><|start|>assistant to=")
		b.WriteString(roleEscape.Replace(chatEscape.Replace(tc.forcedName)))
		b.WriteString("<|message|><atem:function_calls>\n<atem:invoke name=\"")
		b.WriteString(escAttr(tc.forcedName))
		b.WriteString("\">\n")
	} else if hasTools {
		b.WriteString("<|start|>assistant to=self<|message|><|eom|><|start|>assistant to=")
	} else {
		b.WriteString("<|start|>assistant to=self<|message|><|eom|><|start|>assistant to=user<|message|>")
	}
	return b.String()
}

type grammarConstraint struct {
	g    *eosruntime.OutputGrammar
	tok  *eosruntime.HFBPETokenizer
	stop []int
}

func (c *grammarConstraint) Pick(logits []float32) (int, bool, error) {
	return c.g.Pick(logits, c.tok, c.stop)
}

func (c *grammarConstraint) Complete() bool {
	return c.g.Complete()
}

func NewServeMux(modelID string, eng GlimmerEngine, tok *eosruntime.HFBPETokenizer) *http.ServeMux {
	return NewServeMuxWithOptions(modelID, eng, tok, 4, "")
}

func NewServeMuxWithOptions(modelID string, eng GlimmerEngine, tok *eosruntime.HFBPETokenizer, maxBatch int, modelDir string) *http.ServeMux {
	return NewServeMuxWithDrafter(modelID, eng, tok, maxBatch, modelDir, nil)
}

func NewServeMuxWithDrafter(modelID string, eng GlimmerEngine, tok *eosruntime.HFBPETokenizer, maxBatch int, modelDir string, drafter museglimmer.TokenDrafter) *http.ServeMux {
	mux, _ := newServeMuxAndBatcher(modelID, eng, tok, maxBatch, modelDir, drafter)
	return mux
}

func newServeMux(modelID string, eng GlimmerEngine, tok *eosruntime.HFBPETokenizer) *http.ServeMux {
	return NewServeMux(modelID, eng, tok)
}

func newServeMuxWithOptions(modelID string, eng GlimmerEngine, tok *eosruntime.HFBPETokenizer, maxBatch int, modelDir string) *http.ServeMux {
	return NewServeMuxWithOptions(modelID, eng, tok, maxBatch, modelDir)
}

func targetVRAMCapForDFlash(vramGB float64, mode string, hasDFlash bool) float64 {
	return TargetVRAMCapForDFlash(vramGB, mode, hasDFlash)
}

func newServeMuxWithDrafter(modelID string, eng GlimmerEngine, tok *eosruntime.HFBPETokenizer, maxBatch int, modelDir string, drafter museglimmer.TokenDrafter) *http.ServeMux {
	return NewServeMuxWithDrafter(modelID, eng, tok, maxBatch, modelDir, drafter)
}

func newServeMuxAndBatcher(modelID string, eng GlimmerEngine, tok *eosruntime.HFBPETokenizer, maxBatch int, modelDir string, drafter museglimmer.TokenDrafter) (*http.ServeMux, *serveBatcher) {
	batcher := newServeBatcherWithDrafter(eng, maxBatch, drafter)
	fullLimit := 0
	if single, ok := eng.(interface{ GenerateSlidingCap() int }); ok {
		fullLimit = single.GenerateSlidingCap()
	}
	var visionOnce sync.Once
	var visionTower *museglimmer.RealVisionTower
	var visionErr error
	loadVision := func() (*museglimmer.RealVisionTower, error) {
		visionOnce.Do(func() {
			if modelDir == "" {
				visionErr = fmt.Errorf("modelDir not configured for vision_tower")
				return
			}
			visionTower, visionErr = museglimmer.LoadVisionTowerFromDir(modelDir)
		})
		return visionTower, visionErr
	}
	batcher.onClose = func() {
		if visionTower != nil {
			visionTower.Close()
		}
	}

	mux := http.NewServeMux()
	RegisterDisaggPrefillHandler(mux, eng)
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		resp := map[string]any{"ok": true, "model": modelID}
		for k, v := range batcher.stats() {
			resp[k] = v
		}
		_ = json.NewEncoder(w).Encode(resp)
	})
	mux.HandleFunc("/v1/stats", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		resp := map[string]any{"model": modelID}
		for k, v := range batcher.stats() {
			resp[k] = v
		}
		if eng != nil {
			resp["engine"] = eng.Stats()
		}
		_ = json.NewEncoder(w).Encode(resp)
	})
	thinkModelID := modelID + "-think"
	directSupportedParams := []string{
		"tools", "tool_choice", "parallel_tool_calls",
		"response_format", "stop",
	}
	thinkSupportedParams := []string{
		"tools", "tool_choice", "parallel_tool_calls",
		"reasoning_effort", "reasoning_content", "response_format", "stop",
	}
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		ctxLen := 0
		if eng != nil {
			ctxLen = eng.Stats().MaxFullSlots
		}
		mkModel := func(id string, params []string) map[string]any {
			m := map[string]any{
				"id":                   id,
				"object":               "model",
				"owned_by":             "eos",
				"supported_parameters": params,
			}
			if ctxLen > 0 {
				m["context_length"] = ctxLen
				m["max_model_len"] = ctxLen
			}
			return m
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"object": "list",
			"data":   []map[string]any{mkModel(modelID, directSupportedParams), mkModel(thinkModelID, thinkSupportedParams)},
		})
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		if eng == nil || tok == nil {
			http.Error(w, "engine not loaded", http.StatusServiceUnavailable)
			return
		}
		var req struct {
			Model               string                `json:"model"`
			Messages            []chatMessage         `json:"messages"`
			Tools               []openAITool          `json:"tools"`
			ToolChoice          json.RawMessage       `json:"tool_choice"`
			ResponseFormat      *openAIResponseFormat `json:"response_format"`
			Stop                json.RawMessage       `json:"stop"`
			MaxTokens           int                   `json:"max_tokens"`
			MaxCompletionTokens int                   `json:"max_completion_tokens"`
			Temperature         float64               `json:"temperature"`
			TopP                float64               `json:"top_p"`
			Stream              bool                  `json:"stream"`
			StreamOptions       *struct {
				IncludeUsage bool `json:"include_usage"`
			} `json:"stream_options"`
			ReasoningEffort string `json:"reasoning_effort"`
			Reasoning       *struct {
				Effort string `json:"effort"`
			} `json:"reasoning"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 16<<20)).Decode(&req); err != nil {
			http.Error(w, "bad request: "+err.Error(), http.StatusBadRequest)
			return
		}
		tc, err := parseToolChoice(req.ToolChoice, req.Tools)
		if err != nil {
			http.Error(w, "bad request: "+err.Error(), http.StatusBadRequest)
			return
		}
		stopStrings, err := parseStopSequences(req.Stop)
		if err != nil {
			http.Error(w, "bad request: "+err.Error(), http.StatusBadRequest)
			return
		}
		respModel := modelID
		isThinkAlias := strings.EqualFold(strings.TrimSpace(req.Model), thinkModelID)
		if isThinkAlias {
			respModel = thinkModelID
		}
		effort := strings.ToLower(strings.TrimSpace(req.ReasoningEffort))
		if effort == "" && req.Reasoning != nil {
			effort = strings.ToLower(strings.TrimSpace(req.Reasoning.Effort))
		}
		if effort == "" && isThinkAlias {
			effort = "low"
		}
		_, allowReasoning := reasoningStrength(effort)
		if !allowReasoning && effort != "" && effort != "off" && effort != "none" {
			http.Error(w, "unsupported reasoning_effort", http.StatusBadRequest)
			return
		}
		postToolDirect := isPostToolDirect(req.Messages, allowReasoning, req.Tools, tc)
		router := newGlimmerStreamRouter(true, effort, req.Tools, tc, tok.Decode, stopStrings)
		if postToolDirect {
			router.routed = true
			router.inHeader = true
			router.headerPrefix = "assistant"
			router.channel = channelNone
			router.quietReasoning = true
		}

		// Compile grammar constraint for structured JSON outputs in direct non-tool mode.
		var constraint museglimmer.TokenConstraint
		if req.ResponseFormat != nil && !allowReasoning && len(req.Tools) == 0 {
			switch req.ResponseFormat.Type {
			case "json_schema":
				if req.ResponseFormat.JSONSchema == nil || len(req.ResponseFormat.JSONSchema.Schema) == 0 {
					http.Error(w, "bad request: json_schema response_format missing schema", http.StatusBadRequest)
					return
				}
				g, gerr := eosruntime.CompileJSONSchemaGrammar(req.ResponseFormat.JSONSchema.Schema)
				if gerr != nil {
					http.Error(w, "bad request: invalid json_schema: "+gerr.Error(), http.StatusBadRequest)
					return
				}
				constraint = &grammarConstraint{g: g, tok: tok, stop: router.stops()}
			case "json_object":
				g, gerr := eosruntime.CompileJSONObjectGrammar()
				if gerr != nil {
					http.Error(w, "bad request: invalid json_object grammar: "+gerr.Error(), http.StatusBadRequest)
					return
				}
				constraint = &grammarConstraint{g: g, tok: tok, stop: router.stops()}
			}
		}

		if req.MaxTokens <= 0 && req.MaxCompletionTokens > 0 {
			req.MaxTokens = req.MaxCompletionTokens
		}
		var overrides map[int][]float32
		var imageEmbeds [][][]float32
		imgTok := 200092
		totalImgToks := 0
		for _, m := range req.Messages {
			for _, u := range m.ImageURLs {
				vt, err := loadVision()
				if err != nil {
					http.Error(w, "vision_tower load failed: "+err.Error(), http.StatusInternalServerError)
					return
				}
				raw, err := decodeDataURL(u)
				if err != nil {
					http.Error(w, "decode image_url: "+err.Error(), http.StatusBadRequest)
					return
				}
				patches, gh, gw, err := museglimmer.PreprocessImageBytes(raw, vt.Config.VisionConfig, 224)
				if err != nil {
					http.Error(w, "preprocess image: "+err.Error(), http.StatusBadRequest)
					return
				}
				embeds, err := vt.EncodeImage(patches, gh, gw)
				if err != nil {
					http.Error(w, "encode image: "+err.Error(), http.StatusInternalServerError)
					return
				}
				if vt.Config.ImageTokenID > 0 {
					imgTok = vt.Config.ImageTokenID
				}
				imageEmbeds = append(imageEmbeds, embeds)
				totalImgToks += len(embeds)
			}
		}
		text := formatChatMessagesFull(req.Messages, effort, req.Tools, tc, req.ResponseFormat)
		enc := tok.Encode(text)
		promptIDs := make([]int, 0, len(enc)+1+totalImgToks)
		promptIDs = append(promptIDs, glimmerBOS)
		if len(imageEmbeds) > 0 {
			overrides = make(map[int][]float32, totalImgToks)
		}
		nextImg := 0
		for _, id := range enc {
			if int(id) == imgTok && nextImg < len(imageEmbeds) {
				for _, emb := range imageEmbeds[nextImg] {
					overrides[len(promptIDs)] = emb
					promptIDs = append(promptIDs, imgTok)
				}
				nextImg++
				continue
			}
			promptIDs = append(promptIDs, int(id))
		}
		for nextImg < len(imageEmbeds) {
			for _, emb := range imageEmbeds[nextImg] {
				overrides[len(promptIDs)] = emb
				promptIDs = append(promptIDs, imgTok)
			}
			nextImg++
		}
		if fullLimit > 0 {
			if len(promptIDs) > fullLimit || (req.MaxTokens > 0 && req.MaxTokens-1 > fullLimit-len(promptIDs)) {
				http.Error(w, fmt.Sprintf("prompt and requested output exceed the %d-token KV cache", fullLimit), http.StatusBadRequest)
				return
			}
			if req.MaxTokens <= 0 {
				req.MaxTokens = min(2048, fullLimit-len(promptIDs)+1)
			}
		} else if req.MaxTokens <= 0 {
			req.MaxTokens = 2048
		}
		created := time.Now().Unix()
		reqCtx, cancelReq := context.WithCancel(r.Context())
		defer cancelReq()

		finishReasonFor := func(res batchResult) string {
			if len(router.toolCalls) > 0 {
				return "tool_calls"
			}
			if router.stopTriggered || (constraint != nil && constraint.Complete()) {
				return "stop"
			}
			return res.finishReason(req.MaxTokens, router.stops())
		}

		if req.Stream {
			fl, ok := w.(http.Flusher)
			if !ok {
				http.Error(w, "streaming unsupported", http.StatusInternalServerError)
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			w.Header().Set("Connection", "keep-alive")
			var writeMu sync.Mutex
			writeEvent := func(evs []streamEvent) {
				for _, ev := range evs {
					delta := map[string]any{}
					if ev.reasoning != "" {
						delta["reasoning_content"] = ev.reasoning
					}
					if ev.content != "" {
						delta["content"] = ev.content
					}
					if ev.toolCall != nil {
						delta["tool_calls"] = []openAIToolCall{*ev.toolCall}
					}
					if len(delta) == 0 {
						continue
					}
					chunk := map[string]any{
						"id": "chatcmpl-eos", "object": "chat.completion.chunk", "created": created, "model": respModel,
						"choices": []map[string]any{{"index": 0, "delta": delta, "finish_reason": nil}},
					}
					b, _ := json.Marshal(chunk)
					writeMu.Lock()
					fmt.Fprintf(w, "data: %s\n\n", b)
					fl.Flush()
					writeMu.Unlock()
				}
			}
			res := batcher.submit(&batchRequest{
				promptIDs:   promptIDs,
				overrides:   overrides,
				maxTokens:   req.MaxTokens,
				temperature: req.Temperature,
				topP:        req.TopP,
				stopIDs:     router.stops(),
				constraint:  constraint,
				cancel:      reqCtx.Done(),
				onToken: func(id int) {
					writeEvent(router.accept(id))
					if router.stopTriggered {
						cancelReq()
					}
				},
			})
			if r.Context().Err() != nil {
				return
			}
			if res.err == nil {
				writeEvent(router.flush())
				done := map[string]any{
					"id": "chatcmpl-eos", "object": "chat.completion.chunk", "created": created, "model": respModel,
					"choices": []map[string]any{{"index": 0, "delta": map[string]any{}, "finish_reason": finishReasonFor(res)}},
				}
				b, _ := json.Marshal(done)
				writeMu.Lock()
				fmt.Fprintf(w, "data: %s\n\n", b)
				if req.StreamOptions != nil && req.StreamOptions.IncludeUsage {
					usageChunk := map[string]any{
						"id": "chatcmpl-eos", "object": "chat.completion.chunk", "created": created, "model": respModel,
						"choices": []map[string]any{},
						"usage": map[string]any{
							"prompt_tokens":     res.stats.PromptTokens,
							"completion_tokens": res.stats.GeneratedTokens,
							"total_tokens":      res.stats.PromptTokens + res.stats.GeneratedTokens,
							"prompt_tokens_details": map[string]any{
								"cached_tokens": res.stats.PrefixCachedTokens,
							},
						},
					}
					ub, _ := json.Marshal(usageChunk)
					fmt.Fprintf(w, "data: %s\n\n", ub)
				}
				fmt.Fprintf(w, "data: [DONE]\n\n")
				fl.Flush()
				writeMu.Unlock()
			}
			return
		}
		res := batcher.submit(&batchRequest{
			promptIDs:   promptIDs,
			overrides:   overrides,
			maxTokens:   req.MaxTokens,
			temperature: req.Temperature,
			topP:        req.TopP,
			stopIDs:     router.stops(),
			constraint:  constraint,
			cancel:      reqCtx.Done(),
			onToken: func(id int) {
				router.accept(id)
				if router.stopTriggered {
					cancelReq()
				}
			},
		})
		if r.Context().Err() != nil {
			return
		}
		if res.err != nil {
			http.Error(w, res.err.Error(), http.StatusInternalServerError)
			return
		}
		router.flush()
		msg := map[string]any{"role": "assistant"}
		contentStr := router.contentAll.String()
		if len(router.toolCalls) > 0 {
			calls := make([]openAIToolCall, len(router.toolCalls))
			for i, c := range router.toolCalls {
				c.Index = nil
				calls[i] = c
			}
			msg["tool_calls"] = calls
			if contentStr == "" {
				msg["content"] = nil
			} else {
				msg["content"] = contentStr
			}
		} else {
			msg["content"] = contentStr
		}
		if rStr := router.reasoningAll.String(); rStr != "" {
			msg["reasoning_content"] = rStr
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id": "chatcmpl-eos", "object": "chat.completion", "created": created, "model": respModel,
			"choices": []map[string]any{{
				"index": 0, "message": msg, "finish_reason": finishReasonFor(res),
			}},
			"usage": map[string]any{
				"prompt_tokens":     res.stats.PromptTokens,
				"completion_tokens": res.stats.GeneratedTokens,
				"total_tokens":      res.stats.PromptTokens + res.stats.GeneratedTokens,
				"prompt_tokens_details": map[string]any{
					"cached_tokens": res.stats.PrefixCachedTokens,
				},
			},
			"eos_stats": res.stats,
		})
	})
	return mux, batcher
}
