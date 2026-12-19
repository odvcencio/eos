package evalfrontier

import (
	"context"
	"encoding/json"
	"fmt"
	"go/parser"
	"go/token"
	"io"
	"math"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"time"
)

// Frontier suite and mode names.
const (
	SuiteHumanEvalPlus    = "humaneval_plus"
	SuiteMBPPPlus         = "mbpp_plus"
	SuitePolyglot         = "polyglot"
	SuiteBFCL             = "bfcl"
	SuiteRetention        = "retention"
	SuiteLiveCodeBench    = "livecodebench"
	SuiteBigCodeBenchHard = "bigcodebench_hard"
	SuiteAiderPolyglot    = "aider_polyglot"
	SuiteDeepSWE          = "deepswe"
	SuiteSWEBenchProV2    = "swebench_pro_v2"
	SuiteTerminalBench    = "terminal_bench"
	SuiteCodeFresh2026Q4  = "codefresh_2026q4"
	ModeCompletion        = "completion"
	ModeChat              = "chat"
	ReferenceHEPlus       = 87.2
	GPT4oHEPlus           = 87.2
	Qwen32BHEPlus         = 87.2
)

// FrontierTask is one evaluation prompt.
type FrontierTask struct {
	ID               string `json:"id"`
	Suite            string `json:"suite"`
	Language         string `json:"language"`
	Mode             string `json:"mode"`
	Prompt           string `json:"prompt"`
	System           string `json:"system"`
	TestCode         string `json:"test_code"`
	ToolsJSON        string `json:"tools_json"`
	ExpectedTool     string `json:"expected_tool"`
	ExpectedArgsJSON string `json:"expected_args_json"`
	Stdin            string `json:"stdin"`
	ExpectedStdout   string `json:"expected_stdout"`
	TimeoutSeconds   int    `json:"timeout_seconds"`
}

// UnmarshalJSON decodes task field aliases.
func (t *FrontierTask) UnmarshalJSON(data []byte) error {
	var m map[string]json.RawMessage
	if err := json.Unmarshal(data, &m); err != nil {
		return err
	}
	if m == nil {
		return nil
	}
	t.ID = rawFieldString(m, "id", "task_id", "name")
	t.Suite = rawFieldString(m, "suite", "benchmark", "dataset")
	t.Language = rawFieldString(m, "language", "lang")
	t.Mode = rawFieldString(m, "mode")
	t.Prompt = rawFieldString(m, "prompt", "instruction", "input", "question")
	t.System = rawFieldString(m, "system", "system_prompt", "systemPrompt")
	t.TestCode = rawFieldString(m, "test_code", "testCode", "tests", "test", "verification_code", "command")
	t.ToolsJSON = rawFieldJSON(m, "tools_json", "toolsJson", "tools")
	t.ExpectedTool = rawFieldString(m, "expected_tool", "expected_tool_name", "tool_name", "function_name", "tool", "function")
	t.ExpectedArgsJSON = rawFieldJSON(m, "expected_args_json", "expectedArgsJSON", "expected_args", "expectedArgs", "args", "arguments", "parameters")
	t.Stdin = rawFieldString(m, "stdin", "standard_input")
	t.ExpectedStdout = rawFieldString(m, "expected_stdout", "expectedStdout", "expected_output", "stdout")
	t.TimeoutSeconds = rawFieldInt(m, "timeout_seconds", "timeoutSeconds", "timeout")
	return nil
}

func lookupRaw(m map[string]json.RawMessage, key string) (json.RawMessage, bool) {
	if raw, ok := m[key]; ok {
		return raw, true
	}
	for k, raw := range m {
		if strings.EqualFold(k, key) {
			return raw, true
		}
	}
	normalize := func(s string) string {
		return strings.ReplaceAll(strings.ToLower(s), "_", "")
	}
	for k, raw := range m {
		if normalize(k) == normalize(key) {
			return raw, true
		}
	}
	return nil, false
}

func rawFieldString(m map[string]json.RawMessage, keys ...string) string {
	for _, k := range keys {
		raw, ok := lookupRaw(m, k)
		if !ok || len(raw) == 0 {
			continue
		}
		var s string
		if err := json.Unmarshal(raw, &s); err == nil {
			return s
		}
		return string(raw)
	}
	return ""
}

func rawFieldJSON(m map[string]json.RawMessage, keys ...string) string {
	for _, k := range keys {
		raw, ok := lookupRaw(m, k)
		if !ok || len(raw) == 0 {
			continue
		}
		var s string
		if err := json.Unmarshal(raw, &s); err == nil {
			return s
		}
		return string(raw)
	}
	return ""
}

func rawFieldInt(m map[string]json.RawMessage, keys ...string) int {
	for _, k := range keys {
		raw, ok := lookupRaw(m, k)
		if !ok || len(raw) == 0 {
			continue
		}
		var n int
		if err := json.Unmarshal(raw, &n); err == nil {
			return n
		}
		var f float64
		if err := json.Unmarshal(raw, &f); err == nil {
			return int(f)
		}
		var s string
		if err := json.Unmarshal(raw, &s); err == nil {
			var parsed int
			if _, err := fmt.Sscanf(strings.TrimSpace(s), "%d", &parsed); err == nil {
				return parsed
			}
		}
	}
	return 0
}

// ModelReport summarizes one model evaluation.
type ModelReport struct {
	ModelName             string             `json:"model_name"`
	BaseModelName         string             `json:"base_model_name"`
	Class                 string             `json:"class"`
	Hardware              string             `json:"hardware"`
	VRAMUsedMiB           float64            `json:"vram_used_mib"`
	VRAMTotalMiB          float64            `json:"vram_total_mib"`
	VRAMGiB               float64            `json:"vram_gib"`
	TokensPerSec          float64            `json:"tokens_per_sec"`
	WallClockSeconds      float64            `json:"wall_clock_seconds"`
	WallClockTokensPerSec float64            `json:"wall_clock_tokens_per_sec"`
	HumanEvalBase         float64            `json:"human_eval_base"`
	HumanEvalPlus         float64            `json:"human_eval_plus"`
	MBPPBase              float64            `json:"mbpp_base"`
	MBPPPlus              float64            `json:"mbpp_plus"`
	BFCLPassRate          float64            `json:"bfcl_pass_rate"`
	PolyglotPassAt1       float64            `json:"polyglot_pass_at_1"`
	PolyglotCompile       float64            `json:"polyglot_compile"`
	ASTValidRate          float64            `json:"ast_valid_rate"`
	DeltaVsBase           float64            `json:"delta_vs_base"`
	PctOfGPT4oHEPlus      float64            `json:"pct_of_gpt4o_he_plus"`
	PctOfQwen32BHEPlus    float64            `json:"pct_of_qwen32b_he_plus"`
	HEPlusPerGiB          float64            `json:"he_plus_per_gib"`
	Extra                 map[string]float64 `json:"extra"`
}

// Scoreboard compares models against frontier baselines.
type Scoreboard struct {
	GeneratedAt time.Time          `json:"generated_at"`
	FrontierRef string             `json:"frontier_ref"`
	Models      []ModelReport      `json:"models"`
	Baselines   []FrontierBaseline `json:"baselines"`
	Markdown    string             `json:"markdown"`
}

// EvalConfig configures endpoint evaluation runs.
type EvalConfig struct {
	BaseURL       string
	Endpoint      string
	EndpointURL   string
	URL           string
	Name          string
	Model         string
	ModelName     string
	ModelID       string
	BaseModelName string
	Class         string
	Hardware      string
	APIKey        string
	System        string
	SystemPrompt  string
	HTTPClient    *http.Client
	Client        *http.Client
	Timeout       time.Duration
	TaskTimeout   time.Duration
	VerifyTimeout time.Duration
	MaxTokens     int
	Temperature   float64
	Concurrency   int
	Tasks         []FrontierTask
	FrontierTasks []FrontierTask
	TaskList      []FrontierTask
	TasksPath     string
	TaskPath      string
	VRAMUsedMiB   float64
	VRAMTotalMiB  float64
	VRAMGiB       float64
}

func (c EvalConfig) modelName() string {
	for _, v := range []string{c.ModelName, c.Model, c.ModelID, c.Name} {
		if strings.TrimSpace(v) != "" {
			return v
		}
	}
	return ""
}

func (c EvalConfig) baseURL() string {
	for _, v := range []string{c.BaseURL, c.Endpoint, c.EndpointURL, c.URL} {
		if strings.TrimSpace(v) != "" {
			return strings.TrimSpace(v)
		}
	}
	return ""
}

func (c EvalConfig) taskList() ([]FrontierTask, error) {
	if len(c.Tasks) > 0 {
		return c.Tasks, nil
	}
	if len(c.FrontierTasks) > 0 {
		return c.FrontierTasks, nil
	}
	if len(c.TaskList) > 0 {
		return c.TaskList, nil
	}
	path := c.TasksPath
	if path == "" {
		path = c.TaskPath
	}
	if path != "" {
		return LoadFrontierTasks(path)
	}
	return nil, nil
}

func (c EvalConfig) httpClient() *http.Client {
	if c.HTTPClient != nil {
		return c.HTTPClient
	}
	if c.Client != nil {
		return c.Client
	}
	return http.DefaultClient
}

func (c EvalConfig) httpTimeout() time.Duration {
	if c.TaskTimeout > 0 {
		return c.TaskTimeout
	}
	if c.Timeout > 0 {
		return c.Timeout
	}
	return 30 * time.Second
}

func (c EvalConfig) verifyTimeout() time.Duration {
	if c.VerifyTimeout > 0 {
		return c.VerifyTimeout
	}
	if c.TaskTimeout > 0 {
		return c.TaskTimeout
	}
	if c.Timeout > 0 {
		return c.Timeout
	}
	return 5 * time.Second
}

func (c EvalConfig) maxTokens() int {
	if c.MaxTokens > 0 {
		return c.MaxTokens
	}
	return 512
}

func (c EvalConfig) systemPrompt(task FrontierTask) string {
	if strings.TrimSpace(task.System) != "" {
		return task.System
	}
	if strings.TrimSpace(c.SystemPrompt) != "" {
		return c.SystemPrompt
	}
	return c.System
}

// LoadFrontierTasks reads JSONL frontier tasks.
func LoadFrontierTasks(path string) ([]FrontierTask, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	trimmed := strings.TrimSpace(string(data))
	if trimmed == "" {
		return []FrontierTask{}, nil
	}
	if strings.HasPrefix(trimmed, "[") {
		var tasks []FrontierTask
		if err := json.Unmarshal(data, &tasks); err != nil {
			return nil, fmt.Errorf("evalfrontier: parse tasks: %w", err)
		}
		return tasks, nil
	}
	tasks := []FrontierTask{}
	lines := strings.Split(string(data), "\n")
	for i, line := range lines {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		var task FrontierTask
		if err := json.Unmarshal([]byte(line), &task); err != nil {
			return nil, fmt.Errorf("evalfrontier: parse line %d: %w", i+1, err)
		}
		tasks = append(tasks, task)
	}
	return tasks, nil
}

func normalizeKey(s string) string {
	s = strings.ToLower(strings.TrimSpace(s))
	s = strings.ReplaceAll(s, "-", "_")
	s = strings.ReplaceAll(s, " ", "_")
	return s
}

func canonicalSuite(s string) string {
	switch normalizeKey(s) {
	case "humaneval_plus", "human_eval_plus", "humanevalplus", "he_plus":
		return SuiteHumanEvalPlus
	case "humaneval", "human_eval":
		return "humaneval"
	case "mbpp_plus", "mbppplus":
		return SuiteMBPPPlus
	case "mbpp":
		return "mbpp"
	case SuitePolyglot:
		return SuitePolyglot
	case SuiteBFCL:
		return SuiteBFCL
	case SuiteRetention:
		return SuiteRetention
	case SuiteLiveCodeBench, "livecodebench_v6", "lcb", "live_code_bench", "live_code_bench_v6", "livecodebenchv6":
		return SuiteLiveCodeBench
	case SuiteBigCodeBenchHard, "bigcodebench", "bcb", "bcb_hard", "big_code_bench_hard", "bigcodebenchhard":
		return SuiteBigCodeBenchHard
	case SuiteAiderPolyglot, "aider", "aider_polyglot_225", "aiderpolyglot":
		return SuiteAiderPolyglot
	case SuiteDeepSWE, "deep_swe", "deepswe_v1.1", "deep_swe_v1.1", "deepswe_v1_1":
		return SuiteDeepSWE
	case SuiteSWEBenchProV2, "swe_bench_pro_v2", "swebench_pro", "swe_bench_pro", "swe_bench_pro_v2_hard", "swebench_pro_v2_hard":
		return SuiteSWEBenchProV2
	case SuiteTerminalBench, "tbench", "terminal_bench_4.1", "terminal_bench_2.1", "terminal_bench_4_1", "terminal_bench_2_1", "terminalbench":
		return SuiteTerminalBench
	case SuiteCodeFresh2026Q4, "codefresh", "eos_codefresh_2026q4", "codefresh_2026_q4", "eos_codefresh":
		return SuiteCodeFresh2026Q4
	default:
		return normalizeKey(s)
	}
}

func (t FrontierTask) isBFCL() bool {
	if canonicalSuite(t.Suite) == SuiteBFCL {
		return true
	}
	return strings.TrimSpace(t.ExpectedTool) != "" || strings.TrimSpace(t.ExpectedArgsJSON) != ""
}

func (t FrontierTask) isChat() bool {
	if t.isBFCL() {
		return true
	}
	mode := normalizeKey(t.Mode)
	if mode == ModeChat || mode == "chat_completions" {
		return true
	}
	if mode == ModeCompletion || mode == "completions" {
		return false
	}
	return false
}

type toolCall struct {
	name      string
	arguments string
}

type parsedResponse struct {
	text             string
	toolCalls        []toolCall
	completionTokens int
}

type rawFuncCall struct {
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments"`
}

type rawToolCall struct {
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments"`
	Function  rawFuncCall     `json:"function"`
}

type rawMessage struct {
	Content      json.RawMessage `json:"content"`
	ToolCalls    []rawToolCall   `json:"tool_calls"`
	FunctionCall *rawFuncCall    `json:"function_call"`
}

type rawChoice struct {
	Text      string        `json:"text"`
	Message   *rawMessage   `json:"message"`
	ToolCalls []rawToolCall `json:"tool_calls"`
}

type rawUsage struct {
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

type rawResponse struct {
	Choices []rawChoice `json:"choices"`
	Usage   *rawUsage   `json:"usage"`
}

func rawToString(raw json.RawMessage) string {
	if len(raw) == 0 {
		return ""
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s
	}
	return string(raw)
}

func decodeContent(raw json.RawMessage) string {
	if len(raw) == 0 || string(raw) == "null" {
		return ""
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s
	}
	var parts []struct {
		Text    string `json:"text"`
		Content string `json:"content"`
	}
	if err := json.Unmarshal(raw, &parts); err == nil {
		var b strings.Builder
		for _, p := range parts {
			txt := p.Text
			if txt == "" {
				txt = p.Content
			}
			b.WriteString(txt)
		}
		return b.String()
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err == nil {
		for _, k := range []string{"text", "content", "value", "message"} {
			if v, ok := obj[k]; ok {
				if txt := decodeContent(v); txt != "" {
					return txt
				}
			}
		}
	}
	return string(raw)
}

func appendToolCalls(dst []toolCall, calls []rawToolCall) []toolCall {
	for _, c := range calls {
		name := c.Function.Name
		if name == "" {
			name = c.Name
		}
		argsRaw := c.Function.Arguments
		if len(argsRaw) == 0 {
			argsRaw = c.Arguments
		}
		if name != "" || len(argsRaw) > 0 {
			dst = append(dst, toolCall{name: name, arguments: rawToString(argsRaw)})
		}
	}
	return dst
}

func fallbackParsed(data []byte) (parsedResponse, bool) {
	var m map[string]json.RawMessage
	if err := json.Unmarshal(data, &m); err != nil || m == nil {
		return parsedResponse{}, false
	}
	out := parsedResponse{}
	if raw, ok := m["message"]; ok {
		var msg rawMessage
		if json.Unmarshal(raw, &msg) == nil {
			out.text = decodeContent(msg.Content)
			out.toolCalls = appendToolCalls(out.toolCalls, msg.ToolCalls)
			if msg.FunctionCall != nil {
				out.toolCalls = append(out.toolCalls, toolCall{name: msg.FunctionCall.Name, arguments: rawToString(msg.FunctionCall.Arguments)})
			}
			if out.text != "" || len(out.toolCalls) > 0 {
				return out, true
			}
		}
	}
	if raw, ok := m["tool_calls"]; ok {
		var calls []rawToolCall
		if json.Unmarshal(raw, &calls) == nil {
			out.toolCalls = appendToolCalls(out.toolCalls, calls)
			if len(out.toolCalls) > 0 {
				return out, true
			}
		}
	}
	for _, k := range []string{"content", "text", "response", "output", "result", "answer"} {
		raw, ok := m[k]
		if !ok {
			continue
		}
		if txt := decodeContent(raw); txt != "" && txt != "null" {
			out.text = txt
			return out, true
		}
	}
	return parsedResponse{}, false
}

func endpointURL(base string, chat bool) string {
	base = strings.TrimRight(strings.TrimSpace(base), "/")
	if strings.HasSuffix(base, "/chat/completions") || strings.HasSuffix(base, "/completions") {
		return base
	}
	suffix := "/completions"
	if chat {
		suffix = "/chat/completions"
	}
	if strings.HasSuffix(base, "/v1") {
		return base + suffix
	}
	return base + "/v1" + suffix
}

func callEndpoint(ctx context.Context, cfg EvalConfig, task FrontierTask) (parsedResponse, time.Duration, error) {
	chat := task.isChat()
	url := endpointURL(cfg.baseURL(), chat)
	payload := map[string]interface{}{
		"model":       cfg.modelName(),
		"temperature": cfg.Temperature,
		"max_tokens":  cfg.maxTokens(),
	}
	if chat {
		messages := []map[string]string{}
		if sys := cfg.systemPrompt(task); strings.TrimSpace(sys) != "" {
			messages = append(messages, map[string]string{"role": "system", "content": sys})
		}
		messages = append(messages, map[string]string{"role": "user", "content": task.Prompt})
		payload["messages"] = messages
		if tools := strings.TrimSpace(task.ToolsJSON); tools != "" && json.Valid([]byte(tools)) {
			payload["tools"] = json.RawMessage(tools)
			payload["tool_choice"] = "auto"
		}
	} else {
		prompt := task.Prompt
		if sys := cfg.systemPrompt(task); strings.TrimSpace(sys) != "" {
			prompt = sys + "\n\n" + prompt
		}
		payload["prompt"] = prompt
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return parsedResponse{}, 0, err
	}
	reqCtx, cancel := context.WithTimeout(ctx, cfg.httpTimeout())
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, url, strings.NewReader(string(body)))
	if err != nil {
		return parsedResponse{}, 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	if cfg.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+cfg.APIKey)
	}
	start := time.Now()
	resp, err := cfg.httpClient().Do(req)
	dur := time.Since(start)
	if err != nil {
		return parsedResponse{}, dur, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 10<<20))
	if err != nil {
		return parsedResponse{}, dur, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		msg := strings.TrimSpace(string(data))
		if len(msg) > 200 {
			msg = msg[:200]
		}
		return parsedResponse{}, dur, fmt.Errorf("evalfrontier: endpoint status %s: %s", resp.Status, msg)
	}
	var raw rawResponse
	if err := json.Unmarshal(data, &raw); err != nil {
		return parsedResponse{}, dur, fmt.Errorf("evalfrontier: decode response: %w", err)
	}
	if len(raw.Choices) == 0 {
		if parsed, ok := fallbackParsed(data); ok {
			return parsed, dur, nil
		}
		return parsedResponse{}, dur, fmt.Errorf("evalfrontier: response has no choices")
	}
	out := parsedResponse{}
	if raw.Usage != nil {
		out.completionTokens = raw.Usage.CompletionTokens
		if out.completionTokens == 0 {
			out.completionTokens = raw.Usage.TotalTokens
		}
	}
	choice := raw.Choices[0]
	out.text = choice.Text
	out.toolCalls = appendToolCalls(out.toolCalls, choice.ToolCalls)
	if choice.Message != nil {
		if txt := decodeContent(choice.Message.Content); txt != "" {
			out.text = txt
		}
		out.toolCalls = appendToolCalls(out.toolCalls, choice.Message.ToolCalls)
		if choice.Message.FunctionCall != nil {
			fc := choice.Message.FunctionCall
			out.toolCalls = append(out.toolCalls, toolCall{name: fc.Name, arguments: rawToString(fc.Arguments)})
		}
	}
	return out, dur, nil
}

func extractCode(text string) string {
	trimmed := strings.TrimSpace(text)
	start := strings.Index(trimmed, "```")
	if start < 0 {
		return trimProseLines(trimmed)
	}
	rest := trimmed[start+3:]
	if nl := strings.Index(rest, "\n"); nl >= 0 {
		rest = rest[nl+1:]
	}
	end := strings.Index(rest, "```")
	if end >= 0 {
		rest = rest[:end]
	}
	return strings.TrimSpace(rest)
}

func validIdentToken(s string) bool {
	if s == "" {
		return false
	}
	for i, r := range s {
		isLetter := r == '_' || (r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z')
		isDigit := r >= '0' && r <= '9'
		if i == 0 {
			if !isLetter {
				return false
			}
		} else if !isLetter && !isDigit {
			return false
		}
	}
	return true
}

func isCodeStart(line string) bool {
	if strings.HasPrefix(line, " ") || strings.HasPrefix(line, "\t") {
		return strings.TrimSpace(line) != ""
	}
	t := strings.TrimSpace(line)
	if t == "" {
		return false
	}
	for _, prefix := range []string{"def ", "class ", "import ", "from ", "#", "@", "//", "/*", "function ", "func ", "package ", "const ", "let ", "var ", "public ", "private ", "protected ", "static ", "echo ", "print(", "return ", "{", "[", "\"", "'", "<"} {
		if strings.HasPrefix(t, prefix) {
			return true
		}
	}
	fields := strings.Fields(t)
	return len(fields) >= 2 && fields[1] == "=" && validIdentToken(fields[0])
}

func isProseLine(line string) bool {
	if strings.HasPrefix(line, " ") || strings.HasPrefix(line, "\t") || isCodeStart(line) {
		return false
	}
	t := strings.TrimSpace(line)
	if t == "" || !strings.Contains(t, " ") {
		return false
	}
	return strings.HasSuffix(t, ".") || strings.HasSuffix(t, ":")
}

func trimProseLines(text string) string {
	lines := strings.Split(text, "\n")
	firstCode := -1
	for i, line := range lines {
		if isCodeStart(line) {
			firstCode = i
			break
		}
	}
	if firstCode > 0 {
		hasProse := false
		for i := 0; i < firstCode; i++ {
			if strings.TrimSpace(lines[i]) != "" {
				hasProse = true
				break
			}
		}
		if hasProse {
			lines = lines[firstCode:]
		}
	}
	for len(lines) > 1 {
		last := lines[len(lines)-1]
		if strings.TrimSpace(last) == "" || isProseLine(last) {
			lines = lines[:len(lines)-1]
			continue
		}
		break
	}
	return strings.TrimSpace(strings.Join(lines, "\n"))
}

func parseTextToolCall(text string) (string, string, bool) {
	candidate := strings.TrimSpace(extractCode(text))
	if candidate == "" {
		return "", "", false
	}
	if lo := strings.Index(candidate, "{"); lo >= 0 {
		if hi := strings.LastIndex(candidate, "}"); hi > lo {
			candidate = candidate[lo : hi+1]
		}
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal([]byte(candidate), &obj); err != nil {
		return "", "", false
	}
	for _, wrapper := range []string{"tool_call", "function_call", "call"} {
		if raw, ok := obj[wrapper]; ok && len(raw) > 0 && raw[0] == '{' {
			return parseTextToolCall(string(raw))
		}
	}
	name := ""
	for _, k := range []string{"name", "tool", "tool_name", "function", "function_name"} {
		raw, ok := obj[k]
		if !ok {
			continue
		}
		if len(raw) > 0 && raw[0] == '{' {
			var inner map[string]json.RawMessage
			if err := json.Unmarshal(raw, &inner); err == nil {
				name = rawFieldString(inner, "name", "tool", "function")
				for _, ak := range []string{"arguments", "args", "parameters", "params", "input"} {
					if araw, ok2 := inner[ak]; ok2 {
						return name, rawToString(araw), name != ""
					}
				}
				return name, string(raw), name != ""
			}
			continue
		}
		var s string
		if err := json.Unmarshal(raw, &s); err == nil && s != "" {
			name = s
			break
		}
	}
	args := ""
	for _, k := range []string{"arguments", "args", "parameters", "params", "input", "argument"} {
		if raw, ok := obj[k]; ok {
			args = rawToString(raw)
			break
		}
	}
	if name != "" {
		return name, args, true
	}
	if len(obj) == 1 {
		for k, v := range obj {
			if len(v) > 0 && v[0] == '{' {
				return k, string(v), true
			}
		}
	}
	return "", "", false
}

func (p parsedResponse) firstToolCall() (string, string, bool) {
	if len(p.toolCalls) > 0 && (p.toolCalls[0].name != "" || strings.TrimSpace(p.toolCalls[0].arguments) != "") {
		return p.toolCalls[0].name, p.toolCalls[0].arguments, true
	}
	return parseTextToolCall(p.text)
}

func decodeJSONValue(s string) (interface{}, error) {
	dec := json.NewDecoder(strings.NewReader(s))
	dec.UseNumber()
	var v interface{}
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	return v, nil
}

func numbersEqual(a, b json.Number) bool {
	af, aerr := a.Float64()
	bf, berr := b.Float64()
	if aerr == nil && berr == nil {
		return math.Abs(af-bf) < 1e-9
	}
	return a.String() == b.String()
}

func subsetMatch(expected, actual interface{}) bool {
	switch exp := expected.(type) {
	case map[string]interface{}:
		act, ok := actual.(map[string]interface{})
		if !ok {
			return false
		}
		for k, ev := range exp {
			av, ok := act[k]
			if !ok || !subsetMatch(ev, av) {
				return false
			}
		}
		return true
	case []interface{}:
		act, ok := actual.([]interface{})
		if !ok || len(exp) != len(act) {
			return false
		}
		for i := range exp {
			if !subsetMatch(exp[i], act[i]) {
				return false
			}
		}
		return true
	case json.Number:
		actNum, ok := actual.(json.Number)
		if !ok {
			return false
		}
		return numbersEqual(exp, actNum)
	default:
		return reflect.DeepEqual(expected, actual)
	}
}

func argsMatch(expectedJSON, actualJSON string) bool {
	if strings.TrimSpace(expectedJSON) == "" {
		return true
	}
	expected, err := decodeJSONValue(strings.TrimSpace(expectedJSON))
	if err != nil {
		return strings.TrimSpace(expectedJSON) == strings.TrimSpace(actualJSON)
	}
	actualText := strings.TrimSpace(actualJSON)
	if actualText == "" {
		actualText = "{}"
	}
	actual, err := decodeJSONValue(actualText)
	if err != nil {
		return false
	}
	return subsetMatch(expected, actual)
}

func verifyBFCL(task FrontierTask, resp parsedResponse) bool {
	name, args, ok := resp.firstToolCall()
	if !ok {
		return false
	}
	if strings.TrimSpace(task.ExpectedTool) != "" {
		if name == "" || name != strings.TrimSpace(task.ExpectedTool) {
			return false
		}
	}
	return argsMatch(task.ExpectedArgsJSON, args)
}

func canonicalLanguage(task FrontierTask) string {
	switch normalizeKey(task.Language) {
	case "python", "py", "python3":
		return "python"
	case "javascript", "js", "node", "nodejs":
		return "javascript"
	case "typescript", "ts":
		return "typescript"
	case "go", "golang":
		return "go"
	case "ruby", "rb":
		return "ruby"
	case "php":
		return "php"
	case "java":
		return "java"
	case "c":
		return "c"
	case "cpp", "c++", "cplusplus":
		return "cpp"
	case "rust", "rs":
		return "rust"
	case "lua":
		return "lua"
	case "perl":
		return "perl"
	case "":
		return "python"
	default:
		return normalizeKey(task.Language)
	}
}

func languageExt(lang string) string {
	switch lang {
	case "python":
		return ".py"
	case "javascript":
		return ".js"
	case "typescript":
		return ".ts"
	case "go":
		return ".go"
	case "ruby":
		return ".rb"
	case "php":
		return ".php"
	case "java":
		return ".java"
	case "c":
		return ".c"
	case "cpp":
		return ".cpp"
	case "rust":
		return ".rs"
	case "lua":
		return ".lua"
	case "perl":
		return ".pl"
	default:
		return ".txt"
	}
}

func pythonInterpreter() string {
	if p, err := exec.LookPath("python3"); err == nil {
		return p
	}
	if p, err := exec.LookPath("python"); err == nil {
		return p
	}
	return ""
}

func balancedCode(code string) bool {
	if strings.TrimSpace(code) == "" {
		return false
	}
	pairs := map[rune]rune{')': '(', ']': '[', '}': '{'}
	opening := map[rune]bool{'(': true, '[': true, '{': true}
	var stack []rune
	for _, r := range code {
		if opening[r] {
			stack = append(stack, r)
			continue
		}
		if want, ok := pairs[r]; ok {
			if len(stack) == 0 || stack[len(stack)-1] != want {
				return false
			}
			stack = stack[:len(stack)-1]
		}
	}
	return len(stack) == 0
}

func astValid(ctx context.Context, cfg EvalConfig, task FrontierTask, code string) bool {
	if strings.TrimSpace(code) == "" {
		return false
	}
	lang := canonicalLanguage(task)
	if lang == "python" {
		interp := pythonInterpreter()
		if interp == "" {
			return balancedCode(code)
		}
		cctx, cancel := context.WithTimeout(ctx, cfg.verifyTimeout())
		defer cancel()
		cmd := exec.CommandContext(cctx, interp, "-c", "import ast,sys; ast.parse(sys.stdin.read())")
		cmd.Stdin = strings.NewReader(code)
		cmd.Stdout = io.Discard
		cmd.Stderr = io.Discard
		return cmd.Run() == nil
	}
	if lang == "go" {
		fset := token.NewFileSet()
		if _, err := parser.ParseFile(fset, "solution.go", code, 0); err == nil {
			return true
		}
		_, err := parser.ParseFile(fset, "solution.go", "package main\n"+code, 0)
		return err == nil
	}
	return balancedCode(code)
}

func commandForm(testCode string) (bool, string) {
	cmd := strings.TrimSpace(testCode)
	if cmd == "" || strings.Contains(cmd, "\n") {
		return false, ""
	}
	fields := strings.Fields(cmd)
	if len(fields) == 0 {
		return false, ""
	}
	first := filepath.Base(fields[0])
	known := map[string]bool{
		"python": true, "python3": true, "node": true, "go": true, "java": true,
		"ruby": true, "php": true, "sh": true, "bash": true, "zsh": true,
		"pytest": true, "make": true, "gcc": true, "g++": true, "rustc": true,
		"cargo": true, "deno": true, "bun": true, "lua": true, "perl": true,
	}
	if known[first] || strings.HasPrefix(fields[0], "./") {
		return true, cmd
	}
	for _, tok := range []string{"{file}", "{{file}}", "$FILE", "${FILE}", "{solution}", "solution.", "sol."} {
		if strings.Contains(cmd, tok) {
			return true, cmd
		}
	}
	return false, ""
}

func replacePlaceholders(cmd, filePath, base, ext string) string {
	replacements := [][2]string{
		{"{{file}}", filePath},
		{"{file}", filePath},
		{"${FILE}", filePath},
		{"$FILE", filePath},
		{"{{solution}}", filePath},
		{"{solution}", filePath},
		{"solution" + ext, base},
		{"sol" + ext, base},
	}
	out := cmd
	for _, pair := range replacements {
		out = strings.ReplaceAll(out, pair[0], pair[1])
	}
	return out
}

func buildRunCommand(lang, filePath, dir string) (string, []string, bool) {
	base := filepath.Base(filePath)
	switch lang {
	case "python":
		interp := pythonInterpreter()
		if interp == "" {
			return "", nil, false
		}
		return interp, []string{filePath}, true
	case "javascript":
		if p, err := exec.LookPath("node"); err == nil {
			return p, []string{filePath}, true
		}
		return "", nil, false
	case "typescript":
		if p, err := exec.LookPath("deno"); err == nil {
			return p, []string{"run", filePath}, true
		}
		if p, err := exec.LookPath("node"); err == nil {
			return p, []string{filePath}, true
		}
		return "", nil, false
	case "go":
		return "go", []string{"run", filePath}, true
	case "ruby":
		return "ruby", []string{filePath}, true
	case "php":
		return "php", []string{filePath}, true
	case "java":
		return "java", []string{filePath}, true
	case "lua":
		return "lua", []string{filePath}, true
	case "perl":
		return "perl", []string{filePath}, true
	case "c":
		return "sh", []string{"-c", fmt.Sprintf("gcc %s -o prog && ./prog", base)}, true
	case "cpp":
		return "sh", []string{"-c", fmt.Sprintf("g++ %s -o prog && ./prog", base)}, true
	case "rust":
		return "sh", []string{"-c", fmt.Sprintf("rustc %s -o prog && ./prog", base)}, true
	default:
		return "", nil, false
	}
}

func runVerification(ctx context.Context, cfg EvalConfig, task FrontierTask, code string) bool {
	if strings.TrimSpace(code) == "" {
		return false
	}
	lang := canonicalLanguage(task)
	ext := languageExt(lang)
	dir, err := os.MkdirTemp("", "evalfrontier-*")
	if err != nil {
		return false
	}
	defer os.RemoveAll(dir)
	base := "solution" + ext
	filePath := filepath.Join(dir, base)
	content := strings.TrimSpace(code) + "\n"
	isCmd, cmdStr := commandForm(task.TestCode)
	if !isCmd && strings.TrimSpace(task.TestCode) != "" {
		content += "\n" + strings.TrimSpace(task.TestCode) + "\n"
	}
	if err := os.WriteFile(filePath, []byte(content), 0o644); err != nil {
		return false
	}
	verifyTimeout := cfg.verifyTimeout()
	if task.TimeoutSeconds > 0 {
		verifyTimeout = time.Duration(task.TimeoutSeconds) * time.Second
	}
	cctx, cancel := context.WithTimeout(ctx, verifyTimeout)
	defer cancel()
	var cmd *exec.Cmd
	if isCmd {
		rendered := replacePlaceholders(cmdStr, filePath, base, ext)
		cmd = exec.CommandContext(cctx, "sh", "-c", rendered)
	} else {
		name, args, ok := buildRunCommand(lang, filePath, dir)
		if !ok {
			return false
		}
		cmd = exec.CommandContext(cctx, name, args...)
	}
	cmd.Dir = dir
	if task.Stdin != "" {
		cmd.Stdin = strings.NewReader(task.Stdin)
	}
	out, err := cmd.CombinedOutput()
	if task.ExpectedStdout != "" && task.TestCode == "" {
		return err == nil && strings.TrimSpace(string(out)) == strings.TrimSpace(task.ExpectedStdout)
	}
	return err == nil
}

func verifyCode(ctx context.Context, cfg EvalConfig, task FrontierTask, code string) (bool, bool, bool) {
	if strings.TrimSpace(code) == "" {
		return false, false, false
	}
	astOK := astValid(ctx, cfg, task, code)
	compileOK := astOK
	pass := runVerification(ctx, cfg, task, code)
	if pass {
		astOK = true
		compileOK = true
	}
	return pass, astOK, compileOK
}

func percent(pass, total int) float64 {
	if total <= 0 {
		return 0
	}
	return 100 * float64(pass) / float64(total)
}

func estimateTokens(resp parsedResponse) int {
	if resp.completionTokens > 0 {
		return resp.completionTokens
	}
	n := len(resp.text)
	for _, tc := range resp.toolCalls {
		n += len(tc.name) + len(tc.arguments)
	}
	if n == 0 {
		return 0
	}
	tok := n / 4
	if tok < 1 {
		tok = 1
	}
	return tok
}

// EvaluateEndpoint evaluates models via HTTP endpoint.
func EvaluateEndpoint(ctx context.Context, cfg EvalConfig) (ModelReport, error) {
	runStartedAt := time.Now()
	if ctx == nil {
		ctx = context.Background()
	}
	if cfg.Concurrency < 0 {
		return ModelReport{}, fmt.Errorf("evalfrontier: concurrency must be at least 1, got %d", cfg.Concurrency)
	}
	concurrency := cfg.Concurrency
	if concurrency == 0 {
		concurrency = 1
	}
	if cfg.baseURL() == "" {
		return ModelReport{}, fmt.Errorf("evalfrontier: missing base URL")
	}
	tasks, err := cfg.taskList()
	if err != nil {
		return ModelReport{}, err
	}
	report := ModelReport{
		ModelName:     cfg.modelName(),
		BaseModelName: cfg.BaseModelName,
		Class:         cfg.Class,
		Hardware:      cfg.Hardware,
		VRAMUsedMiB:   cfg.VRAMUsedMiB,
		VRAMTotalMiB:  cfg.VRAMTotalMiB,
		VRAMGiB:       cfg.VRAMGiB,
		Extra:         map[string]float64{},
	}
	var heTotal, hePass, heBaseTotal, heBasePass int
	var mbppTotal, mbppPass, mbppBaseTotal, mbppBasePass int
	var bfclTotal, bfclPass int
	var polyTotal, polyPass, polyCompile int
	var retentionTotal, retentionPass int
	var codeTotal, codeAST int
	genericTotal := map[string]int{}
	genericPass := map[string]int{}
	var httpDuration time.Duration
	var totalTokens int
	setRunTiming := func() {
		report.WallClockSeconds = time.Since(runStartedAt).Seconds()
		if report.WallClockSeconds > 0 {
			report.WallClockTokensPerSec = float64(totalTokens) / report.WallClockSeconds
		}
	}
	type taskResponse struct {
		response parsedResponse
		duration time.Duration
	}
	var parallelResponses []taskResponse
	if concurrency > 1 && len(tasks) > 0 {
		parallelResponses = make([]taskResponse, len(tasks))
		workerCount := concurrency
		if workerCount > len(tasks) {
			workerCount = len(tasks)
		}
		runCtx, cancel := context.WithCancel(ctx)
		defer cancel()
		jobs := make(chan int)
		var workers sync.WaitGroup
		var errOnce sync.Once
		var firstErr error
		workers.Add(workerCount)
		for worker := 0; worker < workerCount; worker++ {
			go func() {
				defer workers.Done()
				for {
					select {
					case <-runCtx.Done():
						return
					case i, ok := <-jobs:
						if !ok {
							return
						}
						if err := runCtx.Err(); err != nil {
							return
						}
						response, duration, err := callEndpoint(runCtx, cfg, tasks[i])
						if err != nil {
							errOnce.Do(func() {
								firstErr = err
								cancel()
							})
							return
						}
						parallelResponses[i] = taskResponse{response: response, duration: duration}
					}
				}
			}()
		}
	sendTasks:
		for i := range tasks {
			select {
			case <-runCtx.Done():
				break sendTasks
			case jobs <- i:
			}
		}
		close(jobs)
		workers.Wait()
		cancel()
		if firstErr != nil {
			setRunTiming()
			return report, firstErr
		}
		if err := ctx.Err(); err != nil {
			setRunTiming()
			return report, err
		}
	}
	for i, task := range tasks {
		if err := ctx.Err(); err != nil {
			setRunTiming()
			return report, err
		}
		var resp parsedResponse
		var dur time.Duration
		if concurrency == 1 {
			var err error
			resp, dur, err = callEndpoint(ctx, cfg, task)
			if err != nil {
				setRunTiming()
				return report, err
			}
		} else {
			resp = parallelResponses[i].response
			dur = parallelResponses[i].duration
		}
		httpDuration += dur
		totalTokens += estimateTokens(resp)
		suite := canonicalSuite(task.Suite)
		if task.isBFCL() {
			bfclTotal++
			genericTotal[suite]++
			if verifyBFCL(task, resp) {
				bfclPass++
				genericPass[suite]++
			}
			continue
		}
		code := extractCode(resp.text)
		pass, astOK, compileOK := verifyCode(ctx, cfg, task, code)
		codeTotal++
		if astOK {
			codeAST++
		}
		genericTotal[suite]++
		if pass {
			genericPass[suite]++
		}
		switch suite {
		case SuiteHumanEvalPlus:
			heTotal++
			if pass {
				hePass++
			}
		case "humaneval":
			heBaseTotal++
			if pass {
				heBasePass++
			}
		case SuiteMBPPPlus:
			mbppTotal++
			if pass {
				mbppPass++
			}
		case "mbpp":
			mbppBaseTotal++
			if pass {
				mbppBasePass++
			}
		case SuitePolyglot:
			polyTotal++
			if pass {
				polyPass++
			}
			if compileOK {
				polyCompile++
			}
		case SuiteRetention:
			retentionTotal++
			if pass {
				retentionPass++
			}
		}
	}
	report.HumanEvalPlus = percent(hePass, heTotal)
	report.HumanEvalBase = percent(heBasePass, heBaseTotal)
	report.MBPPPlus = percent(mbppPass, mbppTotal)
	report.MBPPBase = percent(mbppBasePass, mbppBaseTotal)
	report.BFCLPassRate = percent(bfclPass, bfclTotal)
	report.PolyglotPassAt1 = percent(polyPass, polyTotal)
	report.PolyglotCompile = percent(polyCompile, polyTotal)
	report.ASTValidRate = percent(codeAST, codeTotal)
	if retentionTotal > 0 {
		retentionRate := percent(retentionPass, retentionTotal)
		report.Extra["retention"] = retentionRate
		report.Extra["retention_pass_rate"] = retentionRate
	}
	for suite, total := range genericTotal {
		if suite == "" {
			continue
		}
		report.Extra["suite_"+suite] = percent(genericPass[suite], total)
	}
	if httpDuration > 0 && totalTokens > 0 {
		report.TokensPerSec = float64(totalTokens) / httpDuration.Seconds()
	}
	if report.VRAMGiB == 0 && report.VRAMUsedMiB > 0 {
		report.VRAMGiB = report.VRAMUsedMiB / 1024
	}
	setRunTiming()
	return report, nil
}

func cloneExtra(in map[string]float64) map[string]float64 {
	out := make(map[string]float64, len(in))
	for k, v := range in {
		out[k] = v
	}
	return out
}

// BuildScoreboard builds frontier comparison scoreboard.
func BuildScoreboard(reports []ModelReport) Scoreboard {
	models := make([]ModelReport, len(reports))
	byName := map[string]int{}
	for i, r := range reports {
		models[i] = r
		models[i].Extra = cloneExtra(r.Extra)
		if _, exists := byName[r.ModelName]; !exists && r.ModelName != "" {
			byName[r.ModelName] = i
		}
	}
	for i := range models {
		m := &models[i]
		if m.VRAMGiB == 0 && m.VRAMUsedMiB > 0 {
			m.VRAMGiB = m.VRAMUsedMiB / 1024
		}
		m.PctOfGPT4oHEPlus = m.HumanEvalPlus / ReferenceHEPlus * 100
		m.PctOfQwen32BHEPlus = m.HumanEvalPlus / ReferenceHEPlus * 100
		if m.VRAMGiB > 0 {
			m.HEPlusPerGiB = m.HumanEvalPlus / m.VRAMGiB
		} else {
			m.HEPlusPerGiB = 0
		}
		if strings.TrimSpace(m.BaseModelName) == "" || m.BaseModelName == m.ModelName {
			continue
		}
		baseIdx, ok := byName[m.BaseModelName]
		if !ok || baseIdx == i {
			continue
		}
		base := reports[baseIdx]
		m.DeltaVsBase = m.HumanEvalPlus - base.HumanEvalPlus
		if m.Extra == nil {
			m.Extra = map[string]float64{}
		}
		m.Extra["mbpp_plus_delta"] = m.MBPPPlus - base.MBPPPlus
		m.Extra["bfcl_delta"] = m.BFCLPassRate - base.BFCLPassRate
	}
	sb := Scoreboard{
		GeneratedAt: time.Now().UTC(),
		FrontierRef: "EvalPlus frontier reference HE+ 87.2",
		Models:      models,
		Baselines:   DefaultFrontierBaselines(),
	}
	sb.Markdown = FormatScoreboardMarkdown(sb)
	return sb
}

// Frontier2026Row is one row of the December 2026 frontier scoreboard.
// Suites holds canonical suite pass rates (percent); the scalar fields
// mirror the well-known suites for convenient access. Report is set for
// model rows and Baseline for reference rows.
type Frontier2026Row struct {
	Model                string             `json:"model"`
	Name                 string             `json:"name,omitempty"`
	Provider             string             `json:"provider,omitempty"`
	Year                 int                `json:"year,omitempty"`
	ParamsBillions       float64            `json:"params_billions,omitempty"`
	ActiveParamsBillions float64            `json:"active_params_billions,omitempty"`
	ResidentGiB          float64            `json:"resident_gib,omitempty"`
	Source               string             `json:"source,omitempty"`
	IsReference          bool               `json:"is_reference,omitempty"`
	HumanEvalPlus        float64            `json:"human_eval_plus,omitempty"`
	MBPPPlus             float64            `json:"mbpp_plus,omitempty"`
	DeepSWE              float64            `json:"deep_swe,omitempty"`
	SWEBenchProV2Hard    float64            `json:"swe_bench_pro_v2_hard,omitempty"`
	SWEBenchProV2        float64            `json:"swe_bench_pro_v2,omitempty"`
	TerminalBench21      float64            `json:"terminal_bench_2_1,omitempty"`
	TerminalBench41      float64            `json:"terminal_bench_4_1,omitempty"`
	TerminalBench        float64            `json:"terminal_bench,omitempty"`
	LiveCodeBenchV6      float64            `json:"live_code_bench_v6,omitempty"`
	LiveCodeBench        float64            `json:"live_code_bench,omitempty"`
	AiderPolyglot        float64            `json:"aider_polyglot,omitempty"`
	BigCodeBenchHard     float64            `json:"big_code_bench_hard,omitempty"`
	FrontierCodeV2       float64            `json:"frontier_code_v2,omitempty"`
	MCPAtlas             float64            `json:"mcp_atlas,omitempty"`
	CodeFresh2026Q4      float64            `json:"codefresh_2026q4,omitempty"`
	Suites               map[string]float64 `json:"suites,omitempty"`
	Scores               map[string]float64 `json:"scores,omitempty"`
	Report               *ModelReport       `json:"report,omitempty"`
	Baseline             *FrontierBaseline  `json:"baseline,omitempty"`
}

// Frontier2026Scoreboard compares models against December 2026 baselines.
type Frontier2026Scoreboard struct {
	GeneratedAt   time.Time          `json:"generated_at"`
	FrontierRef   string             `json:"frontier_ref"`
	Models        []Frontier2026Row  `json:"models"`
	Rows          []Frontier2026Row  `json:"rows"`
	References    []Frontier2026Row  `json:"references"`
	ReferenceRows []Frontier2026Row  `json:"reference_rows"`
	Baselines     []FrontierBaseline `json:"baselines"`
	Suites        []string           `json:"suites"`
	Markdown      string             `json:"markdown"`
}

func frontier2026Suites() []string {
	return []string{
		SuiteHumanEvalPlus, SuiteMBPPPlus,
		SuiteLiveCodeBench, SuiteBigCodeBenchHard, SuiteAiderPolyglot,
		SuiteDeepSWE, SuiteSWEBenchProV2, SuiteTerminalBench, SuiteCodeFresh2026Q4,
	}
}

func frontier2026RowFromReport(r ModelReport) Frontier2026Row {
	suites := map[string]float64{}
	known := map[string]bool{
		SuiteHumanEvalPlus: true, SuiteMBPPPlus: true,
		SuiteLiveCodeBench: true, SuiteBigCodeBenchHard: true, SuiteAiderPolyglot: true,
		SuiteDeepSWE: true, SuiteSWEBenchProV2: true, SuiteTerminalBench: true, SuiteCodeFresh2026Q4: true,
		"frontier_code_v2": true, "mcp_atlas": true, SuiteBFCL: true, SuitePolyglot: true,
	}
	for k, v := range r.Extra {
		if strings.HasPrefix(k, "suite_") {
			suite := canonicalSuite(strings.TrimPrefix(k, "suite_"))
			if suite != "" {
				suites[suite] = v
			}
			continue
		}
		if suite := canonicalSuite(k); known[suite] {
			if _, exists := suites[suite]; !exists {
				suites[suite] = v
			}
		}
	}
	if _, ok := suites[SuiteHumanEvalPlus]; !ok {
		suites[SuiteHumanEvalPlus] = r.HumanEvalPlus
	}
	if _, ok := suites[SuiteMBPPPlus]; !ok {
		suites[SuiteMBPPPlus] = r.MBPPPlus
	}
	report := r
	report.Extra = cloneExtra(r.Extra)
	resident := r.VRAMGiB
	if resident == 0 && r.VRAMUsedMiB > 0 {
		resident = r.VRAMUsedMiB / 1024
	}
	row := Frontier2026Row{
		Model: r.ModelName, Name: r.ModelName,
		ResidentGiB:   resident,
		HumanEvalPlus: suites[SuiteHumanEvalPlus], MBPPPlus: suites[SuiteMBPPPlus],
		DeepSWE:           suites[SuiteDeepSWE],
		SWEBenchProV2Hard: suites[SuiteSWEBenchProV2], SWEBenchProV2: suites[SuiteSWEBenchProV2],
		TerminalBench:   suites[SuiteTerminalBench],
		TerminalBench21: suites["terminal_bench_2_1"], TerminalBench41: suites["terminal_bench_4_1"],
		LiveCodeBenchV6: suites[SuiteLiveCodeBench], LiveCodeBench: suites[SuiteLiveCodeBench],
		AiderPolyglot: suites[SuiteAiderPolyglot], BigCodeBenchHard: suites[SuiteBigCodeBenchHard],
		FrontierCodeV2: suites["frontier_code_v2"], MCPAtlas: suites["mcp_atlas"],
		CodeFresh2026Q4: suites[SuiteCodeFresh2026Q4],
		Suites:          suites, Scores: suites, Report: &report,
	}
	return row
}

func frontier2026RowFromBaseline(b FrontierBaseline) Frontier2026Row {
	suites := map[string]float64{}
	if b.HumanEvalPlus != 0 {
		suites[SuiteHumanEvalPlus] = b.HumanEvalPlus
	}
	if b.MBPPPlus != 0 {
		suites[SuiteMBPPPlus] = b.MBPPPlus
	}
	if b.DeepSWE != 0 {
		suites[SuiteDeepSWE] = b.DeepSWE
	}
	if b.SWEBenchProV2Hard != 0 {
		suites[SuiteSWEBenchProV2] = b.SWEBenchProV2Hard
	}
	if b.TerminalBench21 != 0 {
		suites["terminal_bench_2_1"] = b.TerminalBench21
	}
	if b.TerminalBench41 != 0 {
		suites["terminal_bench_4_1"] = b.TerminalBench41
	}
	if b.TerminalBench21 != 0 && b.TerminalBench41 == 0 {
		suites[SuiteTerminalBench] = b.TerminalBench21
	} else if b.TerminalBench41 != 0 {
		suites[SuiteTerminalBench] = b.TerminalBench41
	}
	if b.LiveCodeBenchV6 != 0 {
		suites[SuiteLiveCodeBench] = b.LiveCodeBenchV6
	}
	if b.AiderPolyglot != 0 {
		suites[SuiteAiderPolyglot] = b.AiderPolyglot
	}
	if b.BigCodeBenchHard != 0 {
		suites[SuiteBigCodeBenchHard] = b.BigCodeBenchHard
	}
	if b.FrontierCodeV2 != 0 {
		suites["frontier_code_v2"] = b.FrontierCodeV2
	}
	if b.MCPAtlas != 0 {
		suites["mcp_atlas"] = b.MCPAtlas
	}
	baseline := b
	return Frontier2026Row{
		Model: b.Model, Name: b.Model, Provider: b.Provider, Year: b.Year,
		ParamsBillions: b.ParamsBillions, ActiveParamsBillions: b.ActiveParamsBillions,
		ResidentGiB: b.ResidentGiB, Source: b.Source, IsReference: true,
		HumanEvalPlus: b.HumanEvalPlus, MBPPPlus: b.MBPPPlus,
		DeepSWE: b.DeepSWE, SWEBenchProV2Hard: b.SWEBenchProV2Hard, SWEBenchProV2: b.SWEBenchProV2Hard,
		TerminalBench21: b.TerminalBench21, TerminalBench41: b.TerminalBench41, TerminalBench: suites[SuiteTerminalBench],
		LiveCodeBenchV6: b.LiveCodeBenchV6, LiveCodeBench: b.LiveCodeBenchV6,
		AiderPolyglot: b.AiderPolyglot, BigCodeBenchHard: b.BigCodeBenchHard,
		FrontierCodeV2: b.FrontierCodeV2, MCPAtlas: b.MCPAtlas,
		Suites: suites, Scores: suites, Baseline: &baseline,
	}
}

// Build2026Scoreboard builds a December 2026 frontier scoreboard from
// model reports and reference baselines. Suite pass rates are taken from
// ModelReport.Extra["suite_"+suite], falling back to HumanEvalPlus /
// MBPPPlus for those suites. If baselines is empty, the verified 2026
// defaults are used. Inputs are not mutated.
func Build2026Scoreboard(reports []ModelReport, baselines []FrontierBaseline) Frontier2026Scoreboard {
	if len(baselines) == 0 {
		baselines = DefaultFrontier2026Baselines()
	}
	baseCopy := make([]FrontierBaseline, len(baselines))
	copy(baseCopy, baselines)
	models := make([]Frontier2026Row, 0, len(reports))
	for _, r := range reports {
		models = append(models, frontier2026RowFromReport(r))
	}
	references := make([]Frontier2026Row, 0, len(baseCopy))
	for _, b := range baseCopy {
		references = append(references, frontier2026RowFromBaseline(b))
	}
	rows := make([]Frontier2026Row, 0, len(models)+len(references))
	rows = append(rows, models...)
	rows = append(rows, references...)
	sb := Frontier2026Scoreboard{
		GeneratedAt: time.Now().UTC(),
		FrontierRef: "December 2026 frontier benchmarks (2026-frontier-benchmarks)",
		Models:      models, Rows: rows, References: references, ReferenceRows: references,
		Baselines: baseCopy, Suites: frontier2026Suites(),
	}
	sb.Markdown = FormatFrontier2026ScoreboardMarkdown(sb)
	return sb
}

// FormatFrontier2026ScoreboardMarkdown renders a 2026 scoreboard as Markdown.
func FormatFrontier2026ScoreboardMarkdown(sb Frontier2026Scoreboard) string {
	var b strings.Builder
	b.WriteString("# Eval Frontier 2026 Scoreboard\n\n")
	ref := sb.FrontierRef
	if strings.TrimSpace(ref) == "" {
		ref = "December 2026 frontier benchmarks (2026-frontier-benchmarks)"
	}
	fmt.Fprintf(&b, "Reference: %s\n\n", escapeCell(ref))
	if !sb.GeneratedAt.IsZero() {
		fmt.Fprintf(&b, "Generated: %s\n\n", sb.GeneratedAt.Format(time.RFC3339))
	}
	b.WriteString("| Model | Provider | HE+ | MBPP+ | DeepSWE | SWE-bench Pro V2 Hard | Terminal-Bench 2.1 | Terminal-Bench 4.1 | LiveCodeBench V6 | Aider Polyglot | BigCodeBench Hard | FrontierCode V2 | MCP-Atlas | CodeFresh 2026Q4 | Reference |\n")
	b.WriteString("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n")
	writeRow := func(r Frontier2026Row) {
		fmt.Fprintf(&b, "| %s | %s | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %t |\n",
			escapeCell(r.Model), escapeCell(r.Provider), r.HumanEvalPlus, r.MBPPPlus, r.DeepSWE, r.SWEBenchProV2Hard, r.TerminalBench21, r.TerminalBench41, r.LiveCodeBenchV6, r.AiderPolyglot, r.BigCodeBenchHard, r.FrontierCodeV2, r.MCPAtlas, r.CodeFresh2026Q4, r.IsReference)
	}
	for _, r := range sb.Models {
		writeRow(r)
	}
	refs := sb.References
	if len(refs) == 0 {
		refs = sb.ReferenceRows
	}
	if len(refs) == 0 && len(sb.Rows) > len(sb.Models) {
		refs = sb.Rows[len(sb.Models):]
	}
	for _, r := range refs {
		writeRow(r)
	}
	return b.String()
}

func escapeCell(s string) string {
	s = strings.ReplaceAll(s, "\n", " ")
	s = strings.ReplaceAll(s, "\r", " ")
	return strings.ReplaceAll(s, "|", "\\|")
}

// FormatScoreboardMarkdown renders scoreboard as Markdown.
func FormatScoreboardMarkdown(sb Scoreboard) string {
	var b strings.Builder
	b.WriteString("# Eval Frontier Scoreboard\n\n")
	ref := sb.FrontierRef
	if strings.TrimSpace(ref) == "" {
		ref = "EvalPlus frontier reference HE+ 87.2"
	}
	fmt.Fprintf(&b, "Reference: %s\n\n", escapeCell(ref))
	if !sb.GeneratedAt.IsZero() {
		fmt.Fprintf(&b, "Generated: %s\n\n", sb.GeneratedAt.Format(time.RFC3339))
	}
	b.WriteString("| Model | Kind | HE+ | MBPP+ | BFCL | Polyglot | % of 87.2 HE+ | HE+/GiB | Delta vs Base |\n")
	b.WriteString("|---|---|---:|---:|---:|---:|---:|---:|---:|\n")
	byName := map[string]int{}
	for i, m := range sb.Models {
		if m.ModelName != "" {
			if _, exists := byName[m.ModelName]; !exists {
				byName[m.ModelName] = i
			}
		}
	}
	for _, m := range sb.Models {
		kind := m.Class
		if strings.TrimSpace(kind) == "" {
			kind = "EOS"
		}
		pct := m.PctOfGPT4oHEPlus
		if computed := m.HumanEvalPlus / ReferenceHEPlus * 100; computed != 0 {
			pct = computed
		}
		perGiB := m.HEPlusPerGiB
		vram := m.VRAMGiB
		if vram == 0 && m.VRAMUsedMiB > 0 {
			vram = m.VRAMUsedMiB / 1024
		}
		if vram > 0 {
			if computed := m.HumanEvalPlus / vram; computed != 0 {
				perGiB = computed
			}
		}
		delta := m.DeltaVsBase
		if idx, ok := byName[m.BaseModelName]; ok && m.BaseModelName != "" && m.BaseModelName != m.ModelName {
			delta = m.HumanEvalPlus - sb.Models[idx].HumanEvalPlus
		}
		fmt.Fprintf(&b, "| %s | %s | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f |\n", escapeCell(m.ModelName), escapeCell(kind), m.HumanEvalPlus, m.MBPPPlus, m.BFCLPassRate, m.PolyglotPassAt1, pct, perGiB, delta)
	}
	for _, base := range sb.Baselines {
		pct := base.HumanEvalPlus / ReferenceHEPlus * 100
		perGiB := 0.0
		perText := "-"
		if base.ResidentGiB > 0 {
			perGiB = base.HumanEvalPlus / base.ResidentGiB
			perText = fmt.Sprintf("%.1f", perGiB)
		}
		fmt.Fprintf(&b, "| %s | %s | %.1f | %.1f | - | - | %.1f | %s | - |\n", escapeCell(base.Model), escapeCell(base.Provider), base.HumanEvalPlus, base.MBPPPlus, pct, perText)
	}
	if len(sb.Models) == 0 && len(sb.Baselines) == 0 {
		b.WriteString("\n_No entries._\n")
	}
	return b.String()
}
