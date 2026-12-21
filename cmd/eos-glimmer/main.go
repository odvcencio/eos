package main

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"

	eosruntime "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/museglimmer"
)

type demoOutput struct {
	VisualTokens       int     `json:"visual_tokens"`
	PromptLen          int     `json:"prompt_len"`
	KVFP32Bytes        int64   `json:"kv_fp32_bytes"`
	KVQ4Bytes          int64   `json:"kv_q4_bytes"`
	Q4VsFP32Cosine     float64 `json:"q4_vs_fp32_cosine"`
	SnapshotExact      bool    `json:"snapshot_exact"`
	DraftTokens        []int   `json:"draft_tokens"`
	AcceptedDraftCount int     `json:"accepted_draft_count"`
	BonusToken         int     `json:"bonus_token"`
	LosslessMatch      bool    `json:"lossless_match"`
	ElapsedMS          float64 `json:"elapsed_ms"`
}

type inspectOutput struct {
	Summary *museglimmer.CheckpointSummary `json:"summary"`
	Budget  museglimmer.MemoryBudget       `json:"budget"`
}

type planOutput struct {
	Hardware museglimmer.CUDAHardwareInfo `json:"hardware"`
	Plan     museglimmer.SplitPlan        `json:"plan"`
}

type glimmerEngine interface {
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

func attachDrafter(eng glimmerEngine, drafter museglimmer.TokenDrafter) bool {
	setter, ok := eng.(drafterSetter)
	if !ok {
		return false
	}
	setter.SetDrafter(drafter)
	return true
}

func targetVRAMCapForDFlash(vramGB float64, mode string, hasDFlash bool) float64 {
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

func attachDFlashDrafter(eng glimmerEngine, df *museglimmer.RealDFlash2Drafter, mode string, stderr io.Writer, quiet bool) museglimmer.TokenDrafter {
	if df == nil {
		return nil
	}
	if mode == "" {
		mode = "auto"
	}
	if mode != "cpu" {
		if att, ok := eng.(gpuDrafterAttacher); ok {
			if err := att.AttachDFlash2GPU(df, mode); err == nil {
				attachDrafter(eng, df)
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
	attachDrafter(eng, df)
	return df
}

func openGlimmerEngine(modelDir string, vramGB float64, kvBits int) (glimmerEngine, error) {
	return openGlimmerEngineWithOptions(modelDir, museglimmer.SM120Options{
		VRAMCapGiB: vramGB,
		FullKVBits: kvBits,
	})
}

func openGlimmerEngineWithOptions(modelDir string, opts museglimmer.SM120Options) (glimmerEngine, error) {
	eng, err := museglimmer.OpenSM120EngineWithOptions(modelDir, opts)
	if errors.Is(err, museglimmer.ErrCUDAUnavailable) {
		return museglimmer.OpenMetalEngineWithOptions(modelDir, opts)
	}
	return eng, err
}

type generateOutput struct {
	Prompt   string                    `json:"prompt"`
	Response string                    `json:"response"`
	TokenIDs []int                     `json:"token_ids"`
	Stats    museglimmer.GenerateStats `json:"stats"`
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		printUsage(stderr)
		return 2
	}
	switch args[0] {
	case "budget":
		return cmdBudget(args[1:], stdout, stderr)
	case "inspect":
		return cmdInspect(args[1:], stdout, stderr)
	case "plan":
		return cmdPlan(args[1:], stdout, stderr)
	case "bench-sm120":
		return cmdBenchSM120(args[1:], stdout, stderr)
	case "generate":
		return cmdGenerate(args[1:], stdout, stderr)
	case "serve":
		return cmdServe(args[1:], stdout, stderr)
	case "demo":
		return cmdDemo(args[1:], stdout, stderr)
	case "-h", "--help", "help":
		printUsage(stdout)
		return 0
	default:
		fmt.Fprintf(stderr, "eos-glimmer: unknown subcommand %q\n", args[0])
		printUsage(stderr)
		return 2
	}
}

func printUsage(w io.Writer) {
	fmt.Fprintln(w, "usage:")
	fmt.Fprintln(w, "  eos-glimmer budget [--ctx 131072] [--kv-bits 4] [--vision-gpu] [--offload-embeds] [--json]")
	fmt.Fprintln(w, "  eos-glimmer inspect <dir> [--ctx 131072] [--kv-bits 4] [--json]")
	fmt.Fprintln(w, "  eos-glimmer plan [--vram-gb 0] [--ctx 131072] [--kv-bits 4] [--json]")
	fmt.Fprintln(w, "  eos-glimmer bench-sm120 [--hidden 6656] [--inter 19968] [--tokens 1] [--iters 20] [--json]")
	fmt.Fprintln(w, "  eos-glimmer generate --model <dir> (--prompt <text> | --prompt-file <path>) [--max-tokens 64] [--max-ctx 32768] [--prefill-batch 64] [--image <png|jpg>] [--dflash <dir>] [--vram-gb 0] [--pin-spill-mib 0] [--kv-bits 4] [--temp 0] [--chat=true] [--json]")
	fmt.Fprintln(w, "  eos-glimmer serve --model <dir> [--addr 127.0.0.1:8080] [--max-batch 4] [--slot-prefill] [--max-ctx 32768] [--prefill-batch 64] [--vram-gb 0] [--pin-spill-mib 0] [--kv-bits 4]")
	fmt.Fprintln(w, "  eos-glimmer demo [--json]")
}

const (
	glimmerBOS = 200000
	glimmerEOS = 200001
	glimmerEOM = 200007
	glimmerEOT = 200008
)

var glimmerStopIDs = []int{glimmerEOS, glimmerEOT}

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

func formatGlimmerSystemBlock(customSystem string, strength int) string {
	return formatGlimmerSystemBlockWithTools(customSystem, strength, nil, nil)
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
	if rf != nil && rf.Type == "json_schema" && rf.JSONSchema != nil && len(rf.JSONSchema.Schema) > 0 {
		var schemaObj map[string]any
		if err := json.Unmarshal(rf.JSONSchema.Schema, &schemaObj); err == nil {
			parts = append(parts, "In your final response to the user's latest message the output must adhere to the following json schema: "+chatEscape.Replace(renderJSONCompactNoEscape(schemaObj)))
		}
	}
	if !strings.Contains(strings.ToLower(normSys), "reasoning strength:") {
		parts = append(parts, fmt.Sprintf("Reasoning strength: %d.", strength))
	}
	parts = append(parts, renderValidRecipients(tools))
	return "<|start|>system<|message|>" + strings.Join(parts, "\n\n") + "<|eot|>"
}

func formatChatPrompt(userPrompt string) string {
	return formatChatMessagesWithReasoning([]chatMessage{{Role: "user", Content: userPrompt}}, "off")
}

type chatMessage struct {
	Role             string           `json:"role"`
	Content          string           `json:"content"`
	Name             string           `json:"name,omitempty"`
	ToolCallID       string           `json:"tool_call_id,omitempty"`
	ToolCalls        []openAIToolCall `json:"tool_calls,omitempty"`
	ReasoningContent string           `json:"reasoning_content,omitempty"`
	Reasoning        string           `json:"reasoning,omitempty"`
	ImageURLs        []string         `json:"-"`
}

func (m *chatMessage) UnmarshalJSON(data []byte) error {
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

func formatChatMessages(msgs []chatMessage) string {
	return formatChatMessagesWithReasoning(msgs, "off")
}

func formatChatMessagesWithReasoning(msgs []chatMessage, reasoning string) string {
	return formatChatMessagesFull(msgs, reasoning, nil, toolChoiceSpec{mode: "auto"}, nil)
}

func formatChatMessagesFull(msgs []chatMessage, reasoning string, tools []openAITool, tc toolChoiceSpec, rf *openAIResponseFormat) string {
	strength, allowReasoning := reasoningStrength(reasoning)
	activeTools := tools
	if tc.mode == "none" {
		// Keep tool defs only if prior history contains tool calls/outputs.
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
			b.WriteString(chatEscape.Replace(m.Content))
			b.WriteString("<|eot|>")
		}
	}
	hasTools := len(tools) > 0 && tc.mode != "none"
	if allowReasoning {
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

func newServeMux(modelID string, eng glimmerEngine, tok *eosruntime.HFBPETokenizer) *http.ServeMux {
	return newServeMuxWithOptions(modelID, eng, tok, 4, "")
}

func newServeMuxWithOptions(modelID string, eng glimmerEngine, tok *eosruntime.HFBPETokenizer, maxBatch int, modelDir string) *http.ServeMux {
	return newServeMuxWithDrafter(modelID, eng, tok, maxBatch, modelDir, nil)
}

func newServeMuxWithDrafter(modelID string, eng glimmerEngine, tok *eosruntime.HFBPETokenizer, maxBatch int, modelDir string, drafter museglimmer.TokenDrafter) *http.ServeMux {
	batcher := newServeBatcherWithDrafter(eng, maxBatch, drafter)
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

	mux := http.NewServeMux()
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
		if _, enabled := reasoningStrength(effort); !enabled && effort != "" && effort != "off" && effort != "none" {
			http.Error(w, "unsupported reasoning_effort", http.StatusBadRequest)
			return
		}
		router := newGlimmerStreamRouter(true, effort, req.Tools, tc, tok.Decode, stopStrings)
		if req.MaxTokens <= 0 && req.MaxCompletionTokens > 0 {
			req.MaxTokens = req.MaxCompletionTokens
		}
		if req.MaxTokens <= 0 {
			req.MaxTokens = 2048
		}
		var overrides map[int][]float32
		var imgIDs []int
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
				if overrides == nil {
					overrides = make(map[int][]float32, len(embeds))
				}
				imgTok := vt.Config.ImageTokenID
				if imgTok <= 0 {
					imgTok = 200092
				}
				for _, emb := range embeds {
					overrides[1+len(imgIDs)] = emb
					imgIDs = append(imgIDs, imgTok)
				}
			}
		}
		text := formatChatMessagesFull(req.Messages, effort, req.Tools, tc, req.ResponseFormat)
		enc := tok.Encode(text)
		promptIDs := make([]int, 0, len(enc)+1+len(imgIDs))
		promptIDs = append(promptIDs, glimmerBOS)
		promptIDs = append(promptIDs, imgIDs...)
		for _, id := range enc {
			promptIDs = append(promptIDs, int(id))
		}
		created := time.Now().Unix()
		reqCtx, cancelReq := context.WithCancel(r.Context())
		defer cancelReq()

		finishReasonFor := func(res batchResult) string {
			if len(router.toolCalls) > 0 {
				return "tool_calls"
			}
			if router.stopTriggered {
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
			// Strip optional streaming index on buffered response tool_calls.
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
	return mux
}

func cmdServe(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(stderr)
	modelDir := fs.String("model", "", "path to Muse-Glimmer-1.5-30B-NVFP4 directory")
	addr := fs.String("addr", "127.0.0.1:8080", "listen address")
	vramGB := fs.Float64("vram-gb", 0, "optional VRAM cap in GiB (0 uses live free VRAM)")
	pinSpill := fs.Uint64("pin-spill-mib", 0, "maximum MiB of host memory to pin for staged CUDA layers (0 disables)")
	kvBits := fs.Int("kv-bits", 4, "full-attention KV cache bits (4 or 16)")
	maxCtx := fs.Int("max-ctx", 0, "full-attention KV cache context slots (0=auto: 32768 for Q4)")
	prefillBatch := fs.Int("prefill-batch", 64, "prefill tile batch size (8..128)")
	slotPrefill := fs.Bool("slot-prefill", false, "use batched CUDA prompt prefill inside each server slot")
	maxBatch := fs.Int("max-batch", 4, "maximum concurrent continuous batching slots (1..8)")
	dflashDir := fs.String("dflash", "", "optional DFlash-2 assistant directory for speculative drafting")
	dflashMode := fs.String("dflash-mode", "auto", "DFlash-2 execution mode: auto|gpu|staged|cpu")
	if err := fs.Parse(reorderArgs(args, map[string]bool{
		"model": true, "addr": true, "vram-gb": true, "pin-spill-mib": true, "kv-bits": true,
		"max-ctx": true, "prefill-batch": true, "max-batch": true, "dflash": true, "dflash-mode": true,
	})); err != nil {
		return 2
	}
	if *modelDir == "" {
		fmt.Fprintln(stderr, "usage: eos-glimmer serve --model <dir> [--addr 127.0.0.1:8080] [--max-batch 4] [--slot-prefill] [--max-ctx 32768] [--prefill-batch 64] [--vram-gb 0] [--pin-spill-mib 0] [--kv-bits 4]")
		return 2
	}
	tok, err := eosruntime.LoadHFBPETokenizerFromDir(*modelDir)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: load tokenizer: %v\n", err)
		return 1
	}
	targetVRAM := targetVRAMCapForDFlash(*vramGB, *dflashMode, *dflashDir != "")
	eng, err := openGlimmerEngineWithOptions(*modelDir, museglimmer.SM120Options{
		PinSpillMiB:   *pinSpill,
		VRAMCapGiB:    targetVRAM,
		FullKVBits:    *kvBits,
		MaxFullSlots:  *maxCtx,
		PrefillBatch:  *prefillBatch,
		MaxBatchSlots: *maxBatch,
		SlotPrefill:   *slotPrefill,
	})
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: open engine: %v\n", err)
		return 1
	}
	defer eng.Close()
	var drafter museglimmer.TokenDrafter
	if *dflashDir != "" {
		df, derr := museglimmer.LoadDFlash2Assistant(*dflashDir)
		if derr != nil {
			fmt.Fprintf(stderr, "eos-glimmer: load dflash: %v\n", derr)
			return 1
		}
		drafter = attachDFlashDrafter(eng, df, *dflashMode, stderr, false)
	}
	st := eng.Stats()
	fmt.Fprintf(stderr, "serving Muse-Glimmer-1.5-30B-NVFP4 on http://%s (gpu_layers=%d cpu_layers=%d lm_head_gpu=%v kv=Q%d ctx=%d prefill_b=%d max_batch=%d gpu_used=%.1fMiB pinned_spill=%.1fMiB async_spill=%v dflash=%s load=%.1fms)\n",
		*addr, st.GPULayers, st.CPULayers, st.LMHeadOnGPU, st.FullKVBits, st.MaxFullSlots, st.PrefillBatch, st.MaxBatchSlots, st.GPUUsedMiB, st.PinnedSpillMiB, st.AsyncSpill, st.DFlashMode, st.LoadMS)
	srv := &http.Server{
		Addr:              *addr,
		Handler:           newServeMuxWithDrafter("muse-glimmer-1.5-30b-nvfp4", eng, tok, *maxBatch, *modelDir, drafter),
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       120 * time.Second,
	}
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		fmt.Fprintf(stderr, "eos-glimmer: serve: %v\n", err)
		return 1
	}
	return 0
}

func resolvePromptText(prompt, promptFile string) (string, error) {
	if promptFile == "" {
		return prompt, nil
	}
	data, err := os.ReadFile(promptFile)
	if err != nil {
		return "", fmt.Errorf("read prompt file %q: %w", promptFile, err)
	}
	if len(data) == 0 {
		return "", fmt.Errorf("prompt file %q is empty", promptFile)
	}
	return string(data), nil
}

func cmdGenerate(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("generate", flag.ContinueOnError)
	fs.SetOutput(stderr)
	modelDir := fs.String("model", "", "path to Muse-Glimmer-1.5-30B-NVFP4 directory")
	prompt := fs.String("prompt", "", "input prompt text")
	promptFile := fs.String("prompt-file", "", "path to a file containing input prompt text")
	maxTokens := fs.Int("max-tokens", 48, "maximum generated tokens")
	vramGB := fs.Float64("vram-gb", 0, "optional VRAM cap in GiB (0 uses live free VRAM)")
	pinSpill := fs.Uint64("pin-spill-mib", 0, "maximum MiB of host memory to pin for staged CUDA layers (0 disables)")
	kvBits := fs.Int("kv-bits", 4, "full-attention KV cache bits (4 or 16)")
	maxCtx := fs.Int("max-ctx", 0, "full-attention KV cache context slots (0=auto: 32768 for Q4)")
	prefillBatch := fs.Int("prefill-batch", 64, "prefill tile batch size (8..128)")
	imagePath := fs.String("image", "", "optional PNG/JPEG image path to encode via vision_tower")
	imageMaxDim := fs.Int("image-max-dim", 224, "max resized image edge before patchify (multiple of 28)")
	dflashDir := fs.String("dflash", "", "optional DFlash-2 assistant directory for speculative drafting")
	dflashMode := fs.String("dflash-mode", "auto", "DFlash-2 execution mode: auto|gpu|staged|cpu")
	temp := fs.Float64("temp", 0, "sampling temperature (0 = greedy)")
	topP := fs.Float64("top-p", 0.95, "top-p nucleus cutoff")
	chat := fs.Bool("chat", true, "wrap prompt in Muse Glimmer 1.5 chat template")
	reasoning := fs.String("reasoning", "off", "reasoning effort: off|low|medium|high|xhigh")
	speculate := fs.Bool("speculate", false, "enable greedy prompt lookup, including CUDA with host-staged layers")
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(reorderArgs(args, map[string]bool{
		"model": true, "prompt": true, "prompt-file": true, "max-tokens": true, "vram-gb": true, "pin-spill-mib": true, "kv-bits": true,
		"max-ctx": true, "prefill-batch": true, "image": true, "image-max-dim": true, "dflash": true, "dflash-mode": true,
		"temp": true, "top-p": true, "reasoning": true,
	})); err != nil {
		return 2
	}
	promptText, err := resolvePromptText(*prompt, *promptFile)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	if *modelDir == "" || promptText == "" {
		fmt.Fprintln(stderr, "usage: eos-glimmer generate --model <dir> (--prompt <text> | --prompt-file <path>) [--max-tokens 48] [--max-ctx 32768] [--prefill-batch 64] [--image <png|jpg>] [--dflash <dir>] [--vram-gb 0] [--pin-spill-mib 0] [--kv-bits 4] [--temp 0] [--chat=true] [--reasoning off] [--speculate] [--json]")
		return 2
	}
	tok, err := eosruntime.LoadHFBPETokenizerFromDir(*modelDir)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: load tokenizer: %v\n", err)
		return 1
	}
	cfg, _ := museglimmer.LoadConfigFile(*modelDir + "/config.json")
	var overrides map[int][]float32
	var imgIDs []int
	if *imagePath != "" {
		if !*asJSON {
			fmt.Fprintf(stderr, "loading vision_tower from %s...\n", *modelDir)
		}
		vt, verr := museglimmer.LoadVisionTowerFromDir(*modelDir)
		if verr != nil {
			fmt.Fprintf(stderr, "eos-glimmer: load vision_tower: %v\n", verr)
			return 1
		}
		patches, gh, gw, perr := museglimmer.PreprocessImageFile(*imagePath, vt.Config.VisionConfig, *imageMaxDim)
		if perr != nil {
			fmt.Fprintf(stderr, "eos-glimmer: preprocess image: %v\n", perr)
			return 1
		}
		if !*asJSON {
			fmt.Fprintf(stderr, "encoding image %s (%dx%d patches -> %d visual tokens across %d layers)...\n",
				*imagePath, gh, gw, (gh/2)*(gw/2), vt.LayerCount())
		}
		embeds, eerr := vt.EncodeImage(patches, gh, gw)
		if eerr != nil {
			fmt.Fprintf(stderr, "eos-glimmer: encode image: %v\n", eerr)
			return 1
		}
		overrides = make(map[int][]float32, len(embeds))
		imgTok := cfg.ImageTokenID
		if imgTok <= 0 {
			imgTok = 200092
		}
		for i, emb := range embeds {
			overrides[1+i] = emb
			imgIDs = append(imgIDs, imgTok)
		}
	}
	var loadedDF *museglimmer.RealDFlash2Drafter
	var drafter museglimmer.TokenDrafter
	if *dflashDir != "" {
		df, derr := museglimmer.LoadDFlash2Assistant(*dflashDir)
		if derr != nil {
			fmt.Fprintf(stderr, "eos-glimmer: load dflash: %v\n", derr)
			return 1
		}
		loadedDF = df
		if !*asJSON {
			fmt.Fprintf(stderr, "loaded DFlash-2 assistant from %s (%d tensors, taps=%v)\n", *dflashDir, df.TensorCount(), df.TargetLayerIDs())
		}
	}
	promptForJSON := promptText
	if *chat {
		promptText = formatChatMessagesWithReasoning([]chatMessage{{Role: "user", Content: promptText}}, *reasoning)
	}
	enc := tok.Encode(promptText)
	promptIDs := make([]int, 0, len(enc)+1+len(imgIDs))
	if cfg.TextConfig.BOSTokenID > 0 {
		promptIDs = append(promptIDs, cfg.TextConfig.BOSTokenID)
	}
	promptIDs = append(promptIDs, imgIDs...)
	for _, id := range enc {
		promptIDs = append(promptIDs, int(id))
	}
	if cfg.TextConfig.BOSTokenID > 0 && len(imgIDs) == 0 && len(promptIDs) > 1 && promptIDs[1] == cfg.TextConfig.BOSTokenID {
		promptIDs = promptIDs[1:]
	}

	targetVRAM := targetVRAMCapForDFlash(*vramGB, *dflashMode, loadedDF != nil)
	eng, err := openGlimmerEngineWithOptions(*modelDir, museglimmer.SM120Options{
		PinSpillMiB:  *pinSpill,
		VRAMCapGiB:   targetVRAM,
		FullKVBits:   *kvBits,
		MaxFullSlots: *maxCtx,
		PrefillBatch: *prefillBatch,
	})
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: open engine: %v\n", err)
		return 1
	}
	defer eng.Close()
	if loadedDF != nil {
		drafter = attachDFlashDrafter(eng, loadedDF, *dflashMode, stderr, *asJSON)
		*speculate = true
	}

	st0 := eng.Stats()
	if !*asJSON {
		fmt.Fprintf(stderr, "loaded %s: gpu_layers=%d cpu_layers=%d lm_head_gpu=%v kv=Q%d ctx=%d prefill_b=%d dflash=%s gpu_used=%.1fMiB load=%.1fms\n",
			st0.DeviceName, st0.GPULayers, st0.CPULayers, st0.LMHeadOnGPU, st0.FullKVBits, st0.MaxFullSlots, st0.PrefillBatch, st0.DFlashMode, st0.GPUUsedMiB, st0.LoadMS)
	}
	reply := newChatReply(*chat, *reasoning, tok.Decode)
	opts := museglimmer.GenerateOptions{
		MaxTokens:          *maxTokens,
		Temperature:        *temp,
		TopP:               *topP,
		VRAMCapGiB:         *vramGB,
		FullKVBits:         *kvBits,
		StopIDs:            reply.stops(),
		SpeculateLookup:    *speculate,
		EmbeddingOverrides: overrides,
		Drafter:            drafter,
	}
	if !*asJSON {
		opts.OnToken = func(id int) {
			if !reply.accept(id) {
				return
			}
			fmt.Fprint(stdout, tok.Decode([]int32{int32(id)}))
		}
	}
	genIDs, stats, err := eng.Generate(promptIDs, opts)
	if err != nil {
		fmt.Fprintf(stderr, "\neos-glimmer: generate: %v\n", err)
		return 1
	}
	if *asJSON {
		gen32 := reply.content(genIDs)
		resp := tok.Decode(gen32)
		if reply.routed {
			genIDs = make([]int, len(gen32))
			for i, id := range gen32 {
				genIDs[i] = int(id)
			}
		}
		return writeJSON(stdout, stderr, generateOutput{
			Prompt:   promptForJSON,
			Response: resp,
			TokenIDs: genIDs,
			Stats:    stats,
		})
	}
	fmt.Fprintf(stdout, "\n\n[prefill: %d tok in %.1fms (%.1f tok/s) | decode: %d tok in %.1fms (%.2f tok/s) | graph=%v",
		stats.PromptTokens, stats.PrefillMS, stats.PrefillTokPerSec,
		stats.GeneratedTokens, stats.DecodeMS, stats.DecodeTokPerSec, stats.GraphCaptured)
	if stats.SpecRounds > 0 {
		fmt.Fprintf(stdout, " | spec: %d rounds %d/%d accepted (%.2f commits/round)",
			stats.SpecRounds, stats.SpecAccepted, stats.SpecProposed, stats.MeanCommitsPerRound)
	}
	fmt.Fprintln(stdout, "]")
	return 0
}

func cmdPlan(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("plan", flag.ContinueOnError)
	fs.SetOutput(stderr)
	vramGB := fs.Float64("vram-gb", 0, "available VRAM in GiB (0 queries CUDA device 0)")
	ctxLen := fs.Int("ctx", 131072, "context length")
	kvBits := fs.Int("kv-bits", 4, "full-attention KV quantization bits")
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(reorderArgs(args, map[string]bool{"vram-gb": true, "ctx": true, "kv-bits": true})); err != nil {
		return 2
	}
	if fs.NArg() != 0 {
		printUsage(stderr)
		return 2
	}
	hw, _ := museglimmer.QueryCUDAHardware(0)
	avail := *vramGB
	var metalName string
	var metalMemoryBytes uint64
	if !hw.Available {
		mhw, merr := museglimmer.QueryMetalHardware()
		if merr == nil && mhw.Available && mhw.UnifiedMemoryBytes > 0 {
			metalName = mhw.DeviceName
			metalMemoryBytes = mhw.UnifiedMemoryBytes
		}
	}
	if avail <= 0 {
		if hw.Available && hw.FreeVRAMBytes > 0 {
			avail = float64(hw.FreeVRAMBytes) / (1 << 30)
		} else if metalMemoryBytes > 0 {
			avail = float64(metalMemoryBytes) / (1 << 30)
		} else {
			avail = 13.0
		}
	}
	plan := museglimmer.PlanVRAMSplit(museglimmer.DefaultGlimmer15Config(), avail, *ctxLen, *kvBits)
	out := planOutput{Hardware: hw, Plan: plan}
	if *asJSON {
		return writeJSON(stdout, stderr, out)
	}
	fmt.Fprintf(stdout, "Muse Glimmer 1.5 Split Plan (avail=%.2fGiB ctx=%d full_kv=%dbit)\n", avail, *ctxLen, *kvBits)
	if hw.Available {
		fmt.Fprintf(stdout, "  gpu=%s (sm_%d%d) free=%.2fGiB / total=%.2fGiB\n",
			hw.DeviceName, hw.SMMajor, hw.SMMinor, float64(hw.FreeVRAMBytes)/(1<<30), float64(hw.TotalVRAMBytes)/(1<<30))
	} else if metalMemoryBytes > 0 {
		fmt.Fprintf(stdout, "  apple_silicon=%s unified_memory=%.2fGiB\n", metalName, float64(metalMemoryBytes)/(1<<30))
	}
	fmt.Fprintf(stdout, "  gpu_layers=%d cpu_layers=%d offload_embeds=%v vision_cpu=%v\n",
		plan.GPULayers, plan.CPULayers, plan.OffloadEmbeds, plan.VisionOnCPU)
	fmt.Fprintf(stdout, "  gpu_used=%.2fGiB cpu_used=%.2fGiB est_solo=%.1ftok/s est_dflash=%.1ftok/s\n",
		plan.GPUUsedGiB, plan.CPUUsedGiB, plan.EstSoloTokPerSec5070Ti, plan.EstDFlashTokPerSec5070Ti)
	return 0
}

func cmdBenchSM120(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("bench-sm120", flag.ContinueOnError)
	fs.SetOutput(stderr)
	hidden := fs.Int("hidden", 6656, "hidden size")
	inter := fs.Int("inter", 19968, "intermediate size")
	tokens := fs.Int("tokens", 1, "tokens per verify/decode step")
	iters := fs.Int("iters", 20, "benchmark iterations")
	warmupMS := fs.Int("warmup-ms", 120, "SM120 P-state boost clock-ramp warmup (ms)")
	coldL2MB := fs.Int("cold-l2-mb", 168, "cold-L2 flush buffer size (MiB, 0 disables)")
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(reorderArgs(args, map[string]bool{
		"hidden": true, "inter": true, "tokens": true, "iters": true,
		"warmup-ms": true, "cold-l2-mb": true,
	})); err != nil {
		return 2
	}
	if fs.NArg() != 0 {
		printUsage(stderr)
		return 2
	}
	runner, err := museglimmer.NewCUDANVFP4Runner(0)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	defer runner.Close()
	res, err := runner.BenchmarkGlimmerLayerWithOptions(*hidden, *inter, *tokens, *iters, museglimmer.BenchOptions{
		WarmupMS:  *warmupMS,
		ColdL2MiB: *coldL2MB,
	})
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeJSON(stdout, stderr, res)
	}
	fmt.Fprintf(stdout, "SM120 NVFP4 Layer Bench: %s (sm_%d%d) hidden=%d inter=%d tokens=%d iters=%d warmup=%dms cold_l2=%dMiB fused=%v\n",
		res.DeviceName, res.SMMajor, res.SMMinor, res.Hidden, res.Inter, res.Tokens, res.Iters, res.WarmupMS, res.ColdL2MiB, res.FusedPromoted)
	fmt.Fprintf(stdout, "  layer_weights=%.1fMiB ms_per_layer=%.3f (p50=%.3f p95=%.3f min=%.3f max=%.3f) projected_52L=%.1ftok/s eff_bw=%.1fGB/s\n",
		res.LayerWeightMiB, res.MSPerLayer, res.P50MS, res.P95MS, res.MinMS, res.MaxMS, res.Projected52LayerTokPerS, res.EffectiveGBPerSec)
	return 0
}

func cmdBudget(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("budget", flag.ContinueOnError)
	fs.SetOutput(stderr)
	ctxLen := fs.Int("ctx", 131072, "context length")
	kvBits := fs.Int("kv-bits", 4, "full-attention KV quantization bits")
	visionGPU := fs.Bool("vision-gpu", false, "keep vision tower resident on GPU")
	offloadEmbeds := fs.Bool("offload-embeds", false, "offload embed_tokens and lm_head from GPU")
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(reorderArgs(args, map[string]bool{"ctx": true, "kv-bits": true})); err != nil {
		return 2
	}
	if fs.NArg() != 0 {
		printUsage(stderr)
		return 2
	}
	budget := museglimmer.EstimateMemoryBudget(museglimmer.DefaultGlimmer15Config(), *ctxLen, *kvBits, *visionGPU, *offloadEmbeds)
	if *asJSON {
		return writeJSON(stdout, stderr, budget)
	}
	fmt.Fprintf(stdout, "Muse Glimmer 1.5 Memory Budget (ctx=%d full_kv=%dbit vision_gpu=%v offload_embeds=%v)\n",
		budget.ContextLen, budget.FullKVBits, budget.IncludeVisionOnGPU, budget.OffloadEmbeds)
	fmt.Fprintf(stdout, "  text=%.2fGiB embed=%.2fGiB vision=%.2fGiB sliding_kv=%.3fGiB full_kv=%.3fGiB act=%.2fGiB\n",
		budget.TextWeightsGiB, budget.EmbedWeightsGiB, budget.VisionWeightsGiB,
		budget.SlidingKVCacheGiB, budget.FullKVCacheGiB, budget.ActivationOverheadGiB)
	fmt.Fprintf(stdout, "  total_gpu=%.2fGiB fits_16g=%v fits_24g=%v fits_32g=%v est_solo=%.1ftok/s est_dflash=%.1ftok/s\n",
		budget.TotalGPUGiB, budget.Fits16GB, budget.Fits24GB, budget.Fits32GB,
		budget.EstSoloTokPerSec5070Ti, budget.EstDFlashTokPerSec5070Ti)
	return 0
}

func cmdInspect(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("inspect", flag.ContinueOnError)
	fs.SetOutput(stderr)
	ctxLen := fs.Int("ctx", 131072, "context length")
	kvBits := fs.Int("kv-bits", 4, "full-attention KV quantization bits")
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(reorderArgs(args, map[string]bool{"ctx": true, "kv-bits": true})); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		fmt.Fprintln(stderr, "usage: eos-glimmer inspect <dir> [--ctx 131072] [--kv-bits 4] [--json]")
		return 2
	}
	summary, err := museglimmer.InspectCheckpointDir(fs.Arg(0))
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	budget := museglimmer.EstimateMemoryBudget(summary.Config, *ctxLen, *kvBits, false, true)
	out := inspectOutput{Summary: summary, Budget: budget}
	if *asJSON {
		return writeJSON(stdout, stderr, out)
	}
	fmt.Fprintf(stdout, "shards=%d total_bytes=%d text_nvfp4=%d text_w4a16=%d text_other=%d vision=%d\n",
		summary.ShardCount, summary.TotalBytes, summary.TextNVFP4Tensors, summary.TextW4A16Tensors, summary.TextOtherTensors, summary.VisionTensors)
	fmt.Fprintf(stdout, "total_gpu(text+q%d,offload_embeds)=%.2fGiB fits_16g=%v\n",
		budget.FullKVBits, budget.TotalGPUGiB, budget.Fits16GB)
	return 0
}

func cmdDemo(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("demo", flag.ContinueOnError)
	fs.SetOutput(stderr)
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 0 {
		printUsage(stderr)
		return 2
	}
	start := time.Now()
	const imgToken = 60
	tcfg := museglimmer.TextConfig{
		HiddenSize:            32,
		IntermediateSize:      64,
		NumHiddenLayers:       4,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               8,
		VocabSize:             64,
		MaxPositionEmbeddings: 64,
		SlidingWindow:         8,
		LayerTypes:            []string{"sliding_attention", "sliding_attention", "sliding_attention", "full_attention"},
		LayerRopeTheta:        []float64{500000, 500000, 500000, 0},
		FinalLogitSoftcapping: 20,
		OutputMultiplier:      0.25,
		QKScaleFactor:         1.0,
		RMSNormEps:            1e-5,
		PostNormEps:           1e-8,
	}
	vcfg := museglimmer.VisionConfig{
		HiddenAct:         "gelu",
		HiddenSize:        16,
		IntermediateSize:  32,
		LayerNormEps:      1e-5,
		LayerTypes:        []string{"window_attention", "full_attention"},
		MergeSize:         2,
		NumAttentionHeads: 4,
		NumHiddenLayers:   2,
		PatchSize:         4,
		PatchTemporal:     2,
		PosEmbHeight:      4,
		PosEmbWidth:       4,
		UseIJPosEncoding:  true,
	}
	acfg := museglimmer.AssistantConfig{
		HiddenSize:        32,
		IntermediateSize:  64,
		NumHiddenLayers:   1,
		NumAttentionHeads: 4,
		NumKeyValueHeads:  2,
		HeadDim:           8,
		VocabSize:         64,
		NumTargetLayers:   4,
		DFlashConfig: museglimmer.DFlash2Config{
			BlockSize:      4,
			MaskTokenID:    63,
			TargetLayerIDs: []int{0, 2},
			ConvKernelSize: 2,
			ConvGroupSize:  8,
			SelectorRank:   8,
			SelectorTopK:   4,
		},
	}

	model, err := museglimmer.NewSyntheticTextModel(tcfg, 42)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	vision, err := museglimmer.NewSyntheticVisionTower(vcfg, tcfg.HiddenSize, 24, 16, 7)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	drafter, err := museglimmer.NewSyntheticDFlash2Drafter(acfg, 99)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}

	rgb := make([]float32, 16*16*3)
	for i := range rgb {
		rgb[i] = float32(i%19) / 19.0
	}
	visEmbeds, err := vision.EncodeImage(rgb, 16, 16)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	prompt := []int{1, imgToken, imgToken, imgToken, imgToken, 5, 9}
	embeds, err := model.SpliceVisualEmbeddings(prompt, imgToken, visEmbeds)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}

	tapSet := map[int]bool{0: true, 2: true}
	kvFP32, err := museglimmer.NewHybridKVCache(tcfg, museglimmer.KVModeFP32)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	logitsFP32, taps, err := model.ForwardEmbeddings(embeds, kvFP32, tapSet)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}

	kvQ4, err := museglimmer.NewHybridKVCache(tcfg, museglimmer.KVModeQ4)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	logitsQ4, _, err := model.ForwardEmbeddings(embeds, kvQ4, nil)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	cos := cosineSimilarity(logitsFP32[len(logitsFP32)-1], logitsQ4[len(logitsQ4)-1])

	snap := kvQ4.Snapshot()
	wantNext, _, err := model.ForwardTokens([]int{3}, kvQ4, nil)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	if err := kvQ4.Restore(snap); err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	gotNext, _, err := model.ForwardTokens([]int{3}, kvQ4, nil)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	snapExact := slicesEqual(wantNext[0], gotNext[0])
	_ = kvQ4.Restore(snap)

	// Anchor token = argmax of prompt's last position.
	anchorTok := argmax(logitsFP32[len(logitsFP32)-1])
	anchorEmbed := model.EmbedTokens[anchorTok*tcfg.HiddenSize : (anchorTok+1)*tcfg.HiddenSize]
	draftTokens, err := drafter.Propose(anchorEmbed, taps)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}

	// Verify draft block against target model (exact greedy speculative verification).
	verifySeq := append([]int{anchorTok}, draftTokens...)
	verifyLogits, _, err := model.ForwardTokens(verifySeq, kvFP32, nil)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	accepted, bonus, acceptedCount := museglimmer.VerifyDraftBlock(draftTokens, verifyLogits)

	// Confirm 100% lossless match against solo greedy decoding from the same prefix.
	kvSolo, _ := museglimmer.NewHybridKVCache(tcfg, museglimmer.KVModeFP32)
	_, _, _ = model.ForwardEmbeddings(embeds, kvSolo, nil)
	soloSeq := make([]int, 0, acceptedCount+1)
	curTok := anchorTok
	for i := 0; i <= acceptedCount; i++ {
		sl, _, _ := model.ForwardTokens([]int{curTok}, kvSolo, nil)
		curTok = argmax(sl[0])
		soloSeq = append(soloSeq, curTok)
	}
	specSeq := append(append([]int(nil), accepted...), bonus)
	lossless := len(specSeq) == len(soloSeq)
	for i := 0; lossless && i < len(specSeq); i++ {
		if specSeq[i] != soloSeq[i] {
			lossless = false
		}
	}

	out := demoOutput{
		VisualTokens:       len(visEmbeds),
		PromptLen:          len(embeds),
		KVFP32Bytes:        kvFP32.MemoryBytes(),
		KVQ4Bytes:          kvQ4.MemoryBytes(),
		Q4VsFP32Cosine:     cos,
		SnapshotExact:      snapExact,
		DraftTokens:        draftTokens,
		AcceptedDraftCount: acceptedCount,
		BonusToken:         bonus,
		LosslessMatch:      lossless,
		ElapsedMS:          float64(time.Since(start)) / float64(time.Millisecond),
	}
	if *asJSON {
		return writeJSON(stdout, stderr, out)
	}
	fmt.Fprintf(stdout, "Muse Glimmer 1.5 Multimodal + DFlash-2 Demo (%.2fms)\n", out.ElapsedMS)
	fmt.Fprintf(stdout, "  visual_tokens=%d prompt_len=%d kv_fp32=%dB kv_q4=%dB q4_vs_fp32_cos=%.6f snapshot_exact=%v\n",
		out.VisualTokens, out.PromptLen, out.KVFP32Bytes, out.KVQ4Bytes, out.Q4VsFP32Cosine, out.SnapshotExact)
	fmt.Fprintf(stdout, "  draft=%v accepted=%d bonus=%d lossless_match=%v\n",
		out.DraftTokens, out.AcceptedDraftCount, out.BonusToken, out.LosslessMatch)
	return 0
}

func argmax(x []float32) int {
	best := 0
	for i := 1; i < len(x); i++ {
		if x[i] > x[best] {
			best = i
		}
	}
	return best
}

func cosineSimilarity(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func slicesEqual(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func reorderArgs(args []string, valueFlags map[string]bool) []string {
	var flags, pos []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			pos = append(pos, args[i+1:]...)
			break
		}
		if strings.HasPrefix(a, "-") && a != "-" {
			flags = append(flags, a)
			name := strings.TrimLeft(a, "-")
			if !strings.Contains(name, "=") && valueFlags[name] && i+1 < len(args) {
				i++
				flags = append(flags, args[i])
			}
			continue
		}
		pos = append(pos, a)
	}
	return append(flags, pos...)
}

func writeJSON(stdout, stderr io.Writer, v any) int {
	enc := json.NewEncoder(stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(v); err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: encode json: %v\n", err)
		return 1
	}
	return 0
}
