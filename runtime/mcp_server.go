package eosruntime

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

const (
	mcpProtocolVersion = "2024-11-05"
	mcpServerName      = "eos-needle-foundry"
	mcpServerVersion   = "1.0.0"
	maxMCPLineBytes    = 16 << 20 // 16 MiB
)

// MCPServerConfig configures an MCP JSON-RPC 2.0 server backed by a DelegateEngine.
type MCPServerConfig struct {
	Delegate      *DelegateEngine
	Factory       *FactoryGateway
	EnableFactory bool
	BaseModelPath string
	NeedleOutDir  string
	IndexPath     string
}

// MCPServer exposes Eos surgical needle delegation, routing, listing, and minting over
// newline-delimited JSON-RPC 2.0 (Model Context Protocol).
type MCPServer struct {
	delegate          *DelegateEngine
	factory           *FactoryGateway
	exposeFactoryTool bool
	baseModelPath     string
	needleOutDir      string
	indexPath         string
	writeMu           sync.Mutex
}

// NewMCPServer constructs an MCPServer from cfg.
func NewMCPServer(cfg MCPServerConfig) *MCPServer {
	explicitBase := strings.TrimSpace(cfg.BaseModelPath)
	basePath := explicitBase
	if basePath == "" && cfg.Delegate != nil {
		basePath = strings.TrimSpace(cfg.Delegate.BaseModelPath())
	}
	outDir := strings.TrimSpace(cfg.NeedleOutDir)
	if outDir == "" {
		outDir = ".eos-needles"
	}
	exposeFactory := cfg.Factory != nil || cfg.EnableFactory || explicitBase != ""
	factoryGW := cfg.Factory
	if factoryGW == nil {
		factoryGW, _ = NewFactoryGateway(FactoryGatewayConfig{
			Delegate:   cfg.Delegate,
			FoundryDir: outDir,
		})
	}
	return &MCPServer{
		delegate:          cfg.Delegate,
		factory:           factoryGW,
		exposeFactoryTool: exposeFactory,
		baseModelPath:     basePath,
		needleOutDir:      outDir,
		indexPath:         strings.TrimSpace(cfg.IndexPath),
	}
}

// ServeStdio serves MCP JSON-RPC 2.0 requests over os.Stdin and os.Stdout.
func (s *MCPServer) ServeStdio(ctx context.Context) error {
	return s.Serve(ctx, os.Stdin, os.Stdout)
}

type jsonRPCRequest struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

type jsonRPCError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

type jsonRPCResponse struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id"`
	Result  any             `json:"result,omitempty"`
	Error   *jsonRPCError   `json:"error,omitempty"`
}

type mcpToolDef struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	InputSchema map[string]any `json:"inputSchema"`
}

type mcpTextContent struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type mcpToolCallResult struct {
	Content []mcpTextContent `json:"content"`
	IsError bool             `json:"isError,omitempty"`
}

// Serve processes newline-delimited JSON-RPC 2.0 messages from r and writes responses to w until EOF or ctx cancellation.
func (s *MCPServer) Serve(ctx context.Context, r io.Reader, w io.Writer) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if r == nil || w == nil {
		return fmt.Errorf("mcp server requires non-nil reader and writer")
	}

	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 0, 64*1024), maxMCPLineBytes)

	for scanner.Scan() {
		if err := ctx.Err(); err != nil {
			return err
		}
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}

		var req jsonRPCRequest
		if err := json.Unmarshal([]byte(line), &req); err != nil {
			if writeErr := s.writeResponse(w, jsonRPCResponse{
				JSONRPC: "2.0",
				ID:      json.RawMessage("null"),
				Error:   &jsonRPCError{Code: -32700, Message: fmt.Sprintf("parse error: %v", err)},
			}); writeErr != nil {
				return writeErr
			}
			continue
		}

		isNotification := len(req.ID) == 0 || string(req.ID) == "null"
		if strings.HasPrefix(req.Method, "notifications/") && isNotification {
			continue
		}

		resp := s.dispatchRequest(ctx, req)
		if isNotification {
			continue
		}
		if err := s.writeResponse(w, resp); err != nil {
			return err
		}
	}

	if err := scanner.Err(); err != nil {
		return fmt.Errorf("read mcp input: %w", err)
	}
	return nil
}

func (s *MCPServer) writeResponse(w io.Writer, resp jsonRPCResponse) error {
	if len(resp.ID) == 0 {
		resp.ID = json.RawMessage("null")
	}
	data, err := json.Marshal(resp)
	if err != nil {
		return fmt.Errorf("marshal mcp response: %w", err)
	}
	data = append(data, '\n')

	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	_, err = w.Write(data)
	return err
}

func (s *MCPServer) dispatchRequest(ctx context.Context, req jsonRPCRequest) jsonRPCResponse {
	switch req.Method {
	case "initialize":
		return jsonRPCResponse{
			JSONRPC: "2.0",
			ID:      req.ID,
			Result: map[string]any{
				"protocolVersion": mcpProtocolVersion,
				"capabilities": map[string]any{
					"tools": map[string]any{},
				},
				"serverInfo": map[string]any{
					"name":    mcpServerName,
					"version": mcpServerVersion,
				},
			},
		}

	case "notifications/initialized":
		return jsonRPCResponse{JSONRPC: "2.0", ID: req.ID, Result: map[string]any{}}

	case "ping":
		return jsonRPCResponse{JSONRPC: "2.0", ID: req.ID, Result: map[string]any{}}

	case "tools/list":
		return jsonRPCResponse{
			JSONRPC: "2.0",
			ID:      req.ID,
			Result: map[string]any{
				"tools": s.listToolDefinitions(),
			},
		}

	case "tools/call":
		var params struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		}
		if err := json.Unmarshal(req.Params, &params); err != nil {
			return jsonRPCResponse{
				JSONRPC: "2.0",
				ID:      req.ID,
				Error:   &jsonRPCError{Code: -32602, Message: fmt.Sprintf("invalid tools/call params: %v", err)},
			}
		}
		if strings.TrimSpace(params.Name) == "" {
			return jsonRPCResponse{
				JSONRPC: "2.0",
				ID:      req.ID,
				Error:   &jsonRPCError{Code: -32602, Message: "tool name is required"},
			}
		}
		callRes := s.callTool(ctx, params.Name, params.Arguments)
		return jsonRPCResponse{
			JSONRPC: "2.0",
			ID:      req.ID,
			Result:  callRes,
		}

	default:
		return jsonRPCResponse{
			JSONRPC: "2.0",
			ID:      req.ID,
			Error:   &jsonRPCError{Code: -32601, Message: fmt.Sprintf("method not found: %s", req.Method)},
		}
	}
}

func (s *MCPServer) listToolDefinitions() []mcpToolDef {
	tools := []mcpToolDef{
		{
			Name:        "eos_delegate_edit",
			Description: "Route surgical task to specialized LoRA needles, decode AST-guided candidates, and verify syntax/substrings/command before returning or escalating.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"task":               map[string]any{"type": "string", "description": "Surgical edit or completion task description"},
					"language":           map[string]any{"type": "string", "description": "Target programming language (e.g. go, python, typescript)"},
					"prefix":             map[string]any{"type": "string", "description": "Code prefix before the edit/completion span"},
					"suffix":             map[string]any{"type": "string", "description": "Code suffix after the edit/completion span"},
					"target":             map[string]any{"type": "string", "description": "Optional target code region to replace"},
					"file_path":          map[string]any{"type": "string", "description": "Optional target file path for context and {file} verifier substitution"},
					"repo_root":          map[string]any{"type": "string", "description": "Optional repository root for automatic <|repo_ctx|> extraction"},
					"candidates":         map[string]any{"type": "integer", "description": "Maximum candidate generations to try (default 4)"},
					"max_tokens":         map[string]any{"type": "integer", "description": "Maximum new tokens per candidate (default 128)"},
					"ast_lookahead_k":    map[string]any{"type": "integer", "description": "Speculative AST lookahead top-K (default 4)"},
					"verify_command":     map[string]any{"type": "string", "description": "Optional verification shell command (supports {file})"},
					"verify_work_dir":    map[string]any{"type": "string", "description": "Optional working directory for verify_command"},
					"verify_timeout_sec": map[string]any{"type": "integer", "description": "Shell verifier timeout in seconds (default 15)"},
					"needle_ids":         map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "description": "Explicit needle IDs or file paths (bypasses routing)"},
					"max_needles":        map[string]any{"type": "integer", "description": "Maximum routed needles to compose (default 2)"},
					"min_route_score":    map[string]any{"type": "number", "description": "Minimum hybrid routing score threshold"},
					"require_verify":     map[string]any{"type": "boolean", "description": "Whether verification failure triggers escalation (default true)"},
				},
				"required": []string{"task"},
			},
		},
		{
			Name:        "eos_route_needles",
			Description: "Route a task query across the indexed LoRA needles using dense + lexical + language scoring.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"task":        map[string]any{"type": "string", "description": "Task or bug description"},
					"language":    map[string]any{"type": "string", "description": "Target programming language"},
					"ast_kinds":   map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "description": "Optional AST node kinds"},
					"repo_ctx":    map[string]any{"type": "string", "description": "Optional compact repository context"},
					"top_k":       map[string]any{"type": "integer", "description": "Maximum needles to return (default 5)"},
					"min_score":   map[string]any{"type": "number", "description": "Minimum routing score"},
					"temperature": map[string]any{"type": "number", "description": "Softmax composition temperature (default 0.1)"},
				},
			},
		},
		{
			Name:        "eos_list_needles",
			Description: "List LoRA needles currently registered in the needle index.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"language": map[string]any{"type": "string", "description": "Filter by language"},
					"category": map[string]any{"type": "string", "description": "Filter by category"},
					"limit":    map[string]any{"type": "integer", "description": "Maximum entries to return"},
				},
			},
		},
		{
			Name:        "eos_mint_needle",
			Description: "Train a new surgical LoRA needle from examples, save it to NeedleOutDir, upsert it into the live registry, and persist the index if configured.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"id":          map[string]any{"type": "string", "description": "Unique needle identifier"},
					"name":        map[string]any{"type": "string", "description": "Human-readable needle name"},
					"description": map[string]any{"type": "string", "description": "Needle task description used for routing"},
					"language":    map[string]any{"type": "string", "description": "Primary programming language"},
					"category":    map[string]any{"type": "string", "description": "Optional category"},
					"tags":        map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "description": "Routing tags"},
					"examples": map[string]any{
						"type":        "array",
						"description": "Training examples: [{before, after, task}] or [{text}]",
						"items": map[string]any{
							"type": "object",
							"properties": map[string]any{
								"before":     map[string]any{"type": "string"},
								"after":      map[string]any{"type": "string"},
								"task":       map[string]any{"type": "string"},
								"text":       map[string]any{"type": "string"},
								"fim_prefix": map[string]any{"type": "string"},
								"fim_suffix": map[string]any{"type": "string"},
								"fim_middle": map[string]any{"type": "string"},
							},
						},
					},
					"steps":           map[string]any{"type": "integer", "description": "LoRA training steps (default 20)"},
					"rank":            map[string]any{"type": "integer", "description": "LoRA rank (default 8)"},
					"alpha":           map[string]any{"type": "number", "description": "LoRA alpha (default 2*rank)"},
					"targets":         map[string]any{"type": "string", "description": "LoRA target preset: slim, attn, or all"},
					"base_model_path": map[string]any{"type": "string", "description": "Optional override base .mll model path"},
				},
				"required": []string{"id", "examples"},
			},
		},
	}
	if s.exposeFactoryTool {
		tools = append(tools, mcpToolDef{
			Name:        "factory_decide_or_delegate",
			Description: "Evaluate governed Arbiter software factory policy (PROCEED_LOCAL, GATHER_CONTEXT, ESCALATE_FRONTIER, ASK_HUMAN), emit full arbitrace, and execute AST-verified local needle delegation or frontier escalation.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"key":                map[string]any{"type": "string", "description": "Optional sticky task identifier for rollout bucketing"},
					"task":               map[string]any{"type": "string", "description": "Surgical edit, completion, or factory task description"},
					"language":           map[string]any{"type": "string", "description": "Target programming language (e.g. go, python, typescript)"},
					"prefix":             map[string]any{"type": "string", "description": "Code prefix before the edit/completion span"},
					"suffix":             map[string]any{"type": "string", "description": "Code suffix after the edit/completion span"},
					"target":             map[string]any{"type": "string", "description": "Optional target code region to replace"},
					"file_path":          map[string]any{"type": "string", "description": "Optional target file path for context and {file} verifier substitution"},
					"repo_root":          map[string]any{"type": "string", "description": "Optional repository root for automatic <|repo_ctx|> extraction"},
					"verify_command":     map[string]any{"type": "string", "description": "Optional verification shell command (supports {file})"},
					"verify_work_dir":    map[string]any{"type": "string", "description": "Optional working directory for verify_command"},
					"verify_timeout_sec": map[string]any{"type": "integer", "description": "Shell verifier timeout in seconds (default 15)"},
					"destructive":        map[string]any{"type": "boolean", "description": "Explicit destructive flag (auto-inferred when omitted)"},
					"has_verifier":       map[string]any{"type": "boolean", "description": "Explicit verifier availability override"},
					"context_ready":      map[string]any{"type": "boolean", "description": "Explicit context readiness override"},
					"execute":            map[string]any{"type": "boolean", "description": "Execute PROCEED_LOCAL / ESCALATE_FRONTIER after governed decision (default true)"},
					"needle_ids":         map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "description": "Optional explicit needle IDs"},
					"candidates":         map[string]any{"type": "integer", "description": "Maximum candidate generations to try (default 4)"},
					"max_tokens":         map[string]any{"type": "integer", "description": "Maximum new tokens per candidate (default 128)"},
					"ast_lookahead_k":    map[string]any{"type": "integer", "description": "Speculative AST lookahead top-K (default 4)"},
					"cluster_key":        map[string]any{"type": "string", "description": "Optional Foundry escalation cluster key"},
				},
				"required": []string{"task"},
			},
		})
	}
	return tools
}

func (s *MCPServer) callTool(ctx context.Context, name string, rawArgs json.RawMessage) mcpToolCallResult {
	if len(rawArgs) == 0 || string(rawArgs) == "null" {
		rawArgs = json.RawMessage("{}")
	}

	var payload any
	var err error
	switch name {
	case "eos_delegate_edit":
		payload, err = s.handleToolDelegateEdit(ctx, rawArgs)
	case "eos_route_needles":
		payload, err = s.handleToolRouteNeedles(ctx, rawArgs)
	case "eos_list_needles":
		payload, err = s.handleToolListNeedles(rawArgs)
	case "eos_mint_needle":
		payload, err = s.handleToolMintNeedle(ctx, rawArgs)
	case "factory_decide_or_delegate":
		payload, err = s.handleToolFactoryDecideOrDelegate(ctx, rawArgs)
	default:
		return mcpErrorResult(fmt.Errorf("unknown tool %q", name))
	}
	if err != nil {
		return mcpErrorResult(err)
	}
	encoded, err := json.Marshal(payload)
	if err != nil {
		return mcpErrorResult(fmt.Errorf("marshal tool result: %w", err))
	}
	return mcpToolCallResult{
		Content: []mcpTextContent{{Type: "text", Text: string(encoded)}},
	}
}

func mcpErrorResult(err error) mcpToolCallResult {
	return mcpToolCallResult{
		Content: []mcpTextContent{{Type: "text", Text: err.Error()}},
		IsError: true,
	}
}

func (s *MCPServer) handleToolDelegateEdit(ctx context.Context, rawArgs json.RawMessage) (any, error) {
	if s.delegate == nil {
		return nil, fmt.Errorf("delegate engine is not configured")
	}
	var args struct {
		Task             string   `json:"task"`
		Language         string   `json:"language"`
		Prefix           string   `json:"prefix"`
		Suffix           string   `json:"suffix"`
		Target           string   `json:"target"`
		FilePath         string   `json:"file_path"`
		RepoRoot         string   `json:"repo_root"`
		Candidates       int      `json:"candidates"`
		MaxTokens        int      `json:"max_tokens"`
		MaxNewTokens     int      `json:"max_new_tokens"`
		ASTLookaheadK    int      `json:"ast_lookahead_k"`
		VerifyCommand    string   `json:"verify_command"`
		VerifyWorkDir    string   `json:"verify_work_dir"`
		VerifyTimeoutSec int      `json:"verify_timeout_sec"`
		NeedleIDs        []string `json:"needle_ids"`
		MaxNeedles       int      `json:"max_needles"`
		MinRouteScore    float64  `json:"min_route_score"`
		RequireVerify    *bool    `json:"require_verify"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return nil, fmt.Errorf("invalid eos_delegate_edit arguments: %w", err)
	}
	if strings.TrimSpace(args.Task) == "" && strings.TrimSpace(args.Prefix) == "" && strings.TrimSpace(args.Target) == "" {
		return nil, fmt.Errorf("eos_delegate_edit requires task, prefix, or target")
	}
	maxNew := args.MaxTokens
	if maxNew <= 0 {
		maxNew = args.MaxNewTokens
	}
	return s.delegate.Delegate(ctx, DelegateRequest{
		Task:             args.Task,
		Language:         args.Language,
		FilePath:         args.FilePath,
		RepoRoot:         args.RepoRoot,
		Prefix:           args.Prefix,
		Target:           args.Target,
		Suffix:           args.Suffix,
		NeedleIDs:        args.NeedleIDs,
		MaxNeedles:       args.MaxNeedles,
		MinRouteScore:    args.MinRouteScore,
		Candidates:       args.Candidates,
		MaxNewTokens:     maxNew,
		ASTLookaheadK:    args.ASTLookaheadK,
		VerifyCommand:    args.VerifyCommand,
		VerifyWorkDir:    args.VerifyWorkDir,
		VerifyTimeoutSec: args.VerifyTimeoutSec,
		RequireVerify:    args.RequireVerify,
	})
}

func (s *MCPServer) handleToolRouteNeedles(ctx context.Context, rawArgs json.RawMessage) (any, error) {
	if s.delegate == nil || s.delegate.Registry() == nil {
		return nil, fmt.Errorf("needle registry is not configured")
	}
	var q NeedleRouteQuery
	if err := json.Unmarshal(rawArgs, &q); err != nil {
		return nil, fmt.Errorf("invalid eos_route_needles arguments: %w", err)
	}
	matches, err := s.delegate.Route(ctx, q)
	if err != nil {
		return nil, err
	}
	if matches == nil {
		matches = []RoutedNeedle{}
	}
	return map[string]any{
		"count":   len(matches),
		"matches": matches,
	}, nil
}

func (s *MCPServer) handleToolListNeedles(rawArgs json.RawMessage) (any, error) {
	var args struct {
		Language string `json:"language"`
		Category string `json:"category"`
		Limit    int    `json:"limit"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return nil, fmt.Errorf("invalid eos_list_needles arguments: %w", err)
	}
	if s.delegate == nil || s.delegate.Registry() == nil {
		return map[string]any{
			"count":   0,
			"total":   0,
			"entries": []NeedleIndexEntry{},
		}, nil
	}

	reg := s.delegate.Registry()
	langFilter := strings.ToLower(strings.TrimSpace(args.Language))
	catFilter := strings.ToLower(strings.TrimSpace(args.Category))

	reg.mu.RLock()
	total := len(reg.Entries)
	out := make([]NeedleIndexEntry, 0, total)
	for _, e := range reg.Entries {
		if langFilter != "" && !specHasLanguage(e.Spec, langFilter) {
			continue
		}
		if catFilter != "" && !strings.EqualFold(strings.TrimSpace(e.Spec.Category), catFilter) {
			continue
		}
		// Omit raw embedding floats from MCP listing output for compact responses.
		cp := e
		cp.Embedding = nil
		out = append(out, cp)
		if args.Limit > 0 && len(out) >= args.Limit {
			break
		}
	}
	reg.mu.RUnlock()

	return map[string]any{
		"count":   len(out),
		"total":   total,
		"entries": out,
	}, nil
}

func specHasLanguage(spec NeedleSpec, targetLang string) bool {
	for _, l := range spec.Languages {
		if strings.EqualFold(strings.TrimSpace(l), targetLang) {
			return true
		}
	}
	return false
}

func (s *MCPServer) handleToolMintNeedle(ctx context.Context, rawArgs json.RawMessage) (any, error) {
	var args struct {
		ID            string   `json:"id"`
		Name          string   `json:"name"`
		Description   string   `json:"description"`
		Language      string   `json:"language"`
		Languages     []string `json:"languages"`
		Category      string   `json:"category"`
		Tags          []string `json:"tags"`
		BaseModelPath string   `json:"base_model_path"`
		Steps         int      `json:"steps"`
		Rank          int      `json:"rank"`
		Alpha         float32  `json:"alpha"`
		Targets       string   `json:"targets"`
		Examples      []struct {
			Before    string `json:"before"`
			After     string `json:"after"`
			Task      string `json:"task"`
			Text      string `json:"text"`
			FIMPrefix string `json:"fim_prefix"`
			FIMSuffix string `json:"fim_suffix"`
			FIMMiddle string `json:"fim_middle"`
		} `json:"examples"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return nil, fmt.Errorf("invalid eos_mint_needle arguments: %w", err)
	}

	needleID := sanitizeNeedleID(args.ID)
	if needleID == "" {
		return nil, fmt.Errorf("eos_mint_needle requires a non-empty id")
	}
	if len(args.Examples) == 0 {
		return nil, fmt.Errorf("eos_mint_needle requires at least one training example")
	}

	basePath := strings.TrimSpace(args.BaseModelPath)
	if basePath == "" {
		basePath = s.baseModelPath
	}
	if basePath == "" && s.delegate != nil {
		basePath = strings.TrimSpace(s.delegate.BaseModelPath())
	}
	if basePath == "" {
		return nil, fmt.Errorf("eos_mint_needle requires BaseModelPath configured on MCPServer or base_model_path argument")
	}

	langs := append([]string(nil), args.Languages...)
	if lang := strings.TrimSpace(args.Language); lang != "" && len(langs) == 0 {
		langs = []string{lang}
	}
	primaryLang := ""
	if len(langs) > 0 {
		primaryLang = langs[0]
	}

	samples := make([]CorpusSample, 0, len(args.Examples))
	for _, ex := range args.Examples {
		if strings.TrimSpace(ex.Text) != "" {
			samples = append(samples, CorpusSample{
				Text:     ex.Text,
				Language: primaryLang,
			})
			continue
		}
		if ex.FIMPrefix != "" || ex.FIMSuffix != "" || ex.FIMMiddle != "" {
			samples = append(samples, CorpusSample{
				Language:  primaryLang,
				FIMPrefix: ex.FIMPrefix,
				FIMSuffix: ex.FIMSuffix,
				FIMMiddle: ex.FIMMiddle,
			})
			continue
		}
		if ex.Before != "" || ex.After != "" {
			taskText := strings.TrimSpace(ex.Task)
			if taskText == "" {
				taskText = strings.TrimSpace(args.Description)
			}
			samples = append(samples, CorpusSample{
				Language: primaryLang,
				Before:   ex.Before,
				Task:     taskText,
				Edit:     ex.After,
			})
		}
	}
	if len(samples) == 0 {
		return nil, fmt.Errorf("eos_mint_needle examples did not contain usable text, before/after, or fim fields")
	}

	name := strings.TrimSpace(args.Name)
	if name == "" {
		name = needleID
	}
	rank := args.Rank
	if rank <= 0 {
		rank = 8
	}
	alpha := args.Alpha
	if alpha <= 0 {
		alpha = float32(rank) * 2
	}
	steps := args.Steps
	if steps <= 0 {
		steps = 20
	}

	outPath := filepath.Join(s.needleOutDir, needleID+".needle")
	spec := NeedleSpec{
		ID:          needleID,
		Name:        name,
		Description: strings.TrimSpace(args.Description),
		Category:    strings.TrimSpace(args.Category),
		Languages:   langs,
		Tags:        args.Tags,
		Rank:        rank,
		Alpha:       alpha,
		Verifier: NeedleVerifierSpec{
			VerifyAST: true,
		},
	}

	rep, err := RunNeedleTraining(TrainNeedleConfig{
		BaseModelPath: basePath,
		CorpusSamples: samples,
		OutPath:       outPath,
		Spec:          spec,
		WeightFormat:  WeightFormatQ8,
		Steps:         steps,
		Rank:          rank,
		Alpha:         alpha,
		Targets:       args.Targets,
	})
	if err != nil {
		return nil, err
	}

	pkg, err := LoadNeedleFile(rep.OutPath)
	if err != nil {
		return nil, fmt.Errorf("reload minted needle: %w", err)
	}

	entry := NeedleIndexEntry{
		Spec:         pkg.Spec,
		Path:         rep.OutPath,
		FileBytes:    pkg.FileBytes,
		LexicalTerms: extractNeedleLexicalTerms(pkg.Spec),
	}

	if s.delegate != nil {
		if emb := s.delegate.Embedder(); emb != nil {
			vec, embErr := emb.Embed(ctx, "document", formatNeedleCardText(pkg.Spec))
			if embErr != nil {
				return nil, fmt.Errorf("embed minted needle card: %w", embErr)
			}
			entry.Embedding = vec
			if reg := s.delegate.Registry(); reg != nil {
				reg.mu.Lock()
				if reg.EmbedderSpaceID == "" {
					reg.EmbedderSpaceID = emb.Identity().EmbeddingSpaceID
				}
				if reg.EmbedDim == 0 && len(vec) > 0 {
					reg.EmbedDim = len(vec)
				}
				reg.mu.Unlock()
			}
		}
		if reg := s.delegate.Registry(); reg != nil {
			reg.Upsert(entry)
			if s.indexPath != "" {
				if saveErr := SaveNeedleIndex(s.indexPath, reg); saveErr != nil {
					return nil, fmt.Errorf("persist needle index %q: %w", s.indexPath, saveErr)
				}
			}
		}
		s.delegate.PutCachedNeedle(pkg)
	}

	return map[string]any{
		"status":     rep.Status,
		"report":     rep,
		"index_path": s.indexPath,
	}, nil
}

func (s *MCPServer) handleToolFactoryDecideOrDelegate(ctx context.Context, rawArgs json.RawMessage) (any, error) {
	if s.factory == nil {
		return nil, fmt.Errorf("factory gateway is not configured")
	}
	var args struct {
		FactoryDecideRequest
		MaxTokens int `json:"max_tokens"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return nil, fmt.Errorf("invalid factory_decide_or_delegate arguments: %w", err)
	}
	if args.MaxNewTokens <= 0 && args.MaxTokens > 0 {
		args.MaxNewTokens = args.MaxTokens
	}
	return s.factory.Decide(ctx, args.FactoryDecideRequest)
}
