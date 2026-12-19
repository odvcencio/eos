package evalfrontier

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func requireApprox(t *testing.T, got, want float64, label string) {
	t.Helper()
	if math.Abs(got-want) > 0.001 {
		t.Fatalf("%s: got %.4f want %.4f", label, got, want)
	}
}

func requirePython(t *testing.T) {
	t.Helper()
	if _, err := exec.LookPath("python3"); err == nil {
		return
	}
	if _, err := exec.LookPath("python"); err == nil {
		return
	}
	t.Skip("python interpreter not available")
}

func TestDefaultFrontierBaselines(t *testing.T) {
	baselines := DefaultFrontierBaselines()
	if len(baselines) != 12 {
		t.Fatalf("got %d baselines want 12", len(baselines))
	}
	byModel := map[string]FrontierBaseline{}
	for _, b := range baselines {
		byModel[b.Model] = b
		if b.Source == "" || !strings.Contains(b.Source, "evalplus.github.io") {
			t.Fatalf("bad source for %s: %q", b.Model, b.Source)
		}
	}
	type want struct {
		he, hePlus, mbpp, mbppPlus float64
	}
	expected := map[string]want{
		"O1 Preview (Sept 2024)":       {96.3, 89.0, 95.5, 80.2},
		"GPT 4o (Aug 2024)":            {92.7, 87.2, 87.6, 72.2},
		"Qwen2.5-Coder-32B-Instruct":   {92.1, 87.2, 90.5, 77.0},
		"DeepSeek-V3 (Nov 2024)":       {91.5, 86.6, 87.6, 73.0},
		"GPT 4o Mini (July 2024)":      {88.4, 83.5, 85.4, 72.2},
		"DeepSeek-Coder-V2-Instruct":   {85.4, 82.3, 89.4, 75.1},
		"CodeQwen1.5-7B-Chat":          {83.5, 78.7, 79.4, 69.0},
		"OpenCoder-8B-Instruct":        {81.7, 77.4, 82.0, 71.4},
		"Codestral-22B-v0.1":           {79.9, 73.8, 72.5, 61.9},
		"Llama3.1-8B-instruct":         {69.5, 62.8, 68.3, 55.6},
		"DeepSeek-Coder-1.3B-instruct": {65.9, 60.4, 65.3, 54.8},
		"Phi-3-mini-4k-instruct":       {64.6, 59.1, 65.9, 54.2},
	}
	for model, w := range expected {
		b, ok := byModel[model]
		if !ok {
			t.Fatalf("missing baseline %s", model)
		}
		requireApprox(t, b.HumanEval, w.he, model+" HE")
		requireApprox(t, b.HumanEvalPlus, w.hePlus, model+" HE+")
		requireApprox(t, b.MBPP, w.mbpp, model+" MBPP")
		requireApprox(t, b.MBPPPlus, w.mbppPlus, model+" MBPP+")
	}
	if got := byModel["Qwen2.5-Coder-32B-Instruct"]; got.Provider != "Qwen" || got.ParamsBillions != 32 || got.ActiveParamsBillions != 32 {
		t.Fatalf("bad Qwen baseline: %+v", got)
	}
	if got := byModel["DeepSeek-V3 (Nov 2024)"]; got.Provider != "DeepSeek" || got.ActiveParamsBillions != 37 {
		t.Fatalf("bad DeepSeek-V3 baseline: %+v", got)
	}
	if got := byModel["DeepSeek-Coder-V2-Instruct"]; got.ActiveParamsBillions != 21 {
		t.Fatalf("bad DeepSeek-Coder-V2 baseline: %+v", got)
	}
	baselines[0].HumanEvalPlus = -1
	if again := DefaultFrontierBaselines(); again[0].HumanEvalPlus == -1 {
		t.Fatal("DefaultFrontierBaselines should return a fresh slice")
	}
}

func TestLoadFrontierTasks(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "tasks.jsonl")
	content := strings.Join([]string{
		`{"id":"he1","suite":"humaneval_plus","language":"python","mode":"chat","prompt":"add","system":"Write Python.","test_code":"assert add(1,2)==3"}`,
		``,
		`{"id":"bfcl1","suite":"bfcl","language":"python","mode":"chat","prompt":"weather","tools_json":[{"type":"function"}],"expected_tool":"get_weather","expected_args_json":{"city":"Paris"}}`,
		``,
	}, "\n")
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	tasks, err := LoadFrontierTasks(path)
	if err != nil {
		t.Fatalf("LoadFrontierTasks: %v", err)
	}
	if len(tasks) != 2 {
		t.Fatalf("got %d tasks want 2", len(tasks))
	}
	if tasks[0].ID != "he1" || tasks[0].Suite != "humaneval_plus" || tasks[0].Mode != "chat" || tasks[0].TestCode == "" {
		t.Fatalf("bad first task: %+v", tasks[0])
	}
	if tasks[1].ExpectedTool != "get_weather" || !strings.Contains(tasks[1].ExpectedArgsJSON, "Paris") || !strings.Contains(tasks[1].ToolsJSON, "function") {
		t.Fatalf("bad bfcl task: %+v", tasks[1])
	}
	bad := filepath.Join(dir, "bad.jsonl")
	if err := os.WriteFile(bad, []byte("{not json}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadFrontierTasks(bad); err == nil {
		t.Fatal("expected malformed JSONL error")
	}
	if _, err := LoadFrontierTasks(filepath.Join(dir, "missing.jsonl")); err == nil {
		t.Fatal("expected missing file error")
	}
}

func TestEvaluateEndpointBFCL(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			http.NotFound(w, r)
			return
		}
		var req struct {
			Model    string `json:"model"`
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if req.Model != "eos-test" {
			t.Errorf("model = %q want eos-test", req.Model)
		}
		prompt := ""
		if len(req.Messages) > 0 {
			prompt = req.Messages[len(req.Messages)-1].Content
		}
		w.Header().Set("Content-Type", "application/json")
		switch {
		case strings.Contains(prompt, "valid-toolcall"):
			fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]}}],"usage":{"completion_tokens":9}}`)
		case strings.Contains(prompt, "valid-content"):
			fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":"{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\",\"units\":\"metric\"}}"}}],"usage":{"completion_tokens":7}}`)
		case strings.Contains(prompt, "invalid-args"):
			fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":"{\"tool\":\"get_weather\",\"args\":{\"city\":\"Madrid\"}}"}}],"usage":{"completion_tokens":7}}`)
		default:
			http.Error(w, "unknown prompt", http.StatusBadRequest)
		}
	}))
	defer srv.Close()
	tools := `[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]`
	tasks := []FrontierTask{
		{ID: "valid-tool", Suite: "bfcl", Mode: "chat", Prompt: "valid-toolcall weather in Paris", ToolsJSON: tools, ExpectedTool: "get_weather", ExpectedArgsJSON: `{"city":"Paris"}`},
		{ID: "valid-content", Suite: "bfcl", Mode: "chat", Prompt: "valid-content weather in Paris", ToolsJSON: tools, ExpectedTool: "get_weather", ExpectedArgsJSON: `{"city":"Paris"}`},
		{ID: "invalid", Suite: "bfcl", Mode: "chat", Prompt: "invalid-args weather in Paris", ToolsJSON: tools, ExpectedTool: "get_weather", ExpectedArgsJSON: `{"city":"Paris"}`},
	}
	report, err := EvaluateEndpoint(context.Background(), EvalConfig{BaseURL: srv.URL, ModelName: "eos-test", Tasks: tasks, Timeout: 5 * time.Second})
	if err != nil {
		t.Fatalf("EvaluateEndpoint: %v", err)
	}
	requireApprox(t, report.BFCLPassRate, 66.6666667, "BFCLPassRate")
	if report.ModelName != "eos-test" {
		t.Fatalf("model name = %q", report.ModelName)
	}
}

func TestEvaluateEndpointChatAndCompletion(t *testing.T) {
	requirePython(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/v1/chat/completions":
			fmt.Fprint(w, "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"```python\\ndef add(a, b):\\n    return a + b\\n```\"}}],\"usage\":{\"completion_tokens\":12}}")
		case "/v1/completions":
			fmt.Fprint(w, "{\"choices\":[{\"text\":\"Here is the function:\\n\\ndef mul(a, b):\\n    return a * b\\n\"}],\"usage\":{\"completion_tokens\":11}}")
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	tasks := []FrontierTask{
		{ID: "chat-add", Suite: "humaneval_plus", Language: "python", Mode: "chat", Prompt: "Write add", TestCode: "assert add(2, 3) == 5"},
		{ID: "completion-mul", Suite: "humaneval_plus", Language: "python", Mode: "completion", Prompt: "Write mul", TestCode: "assert mul(3, 4) == 12"},
	}
	report, err := EvaluateEndpoint(context.Background(), EvalConfig{BaseURL: srv.URL, Model: "eos-test", Tasks: tasks, Timeout: 10 * time.Second})
	if err != nil {
		t.Fatalf("EvaluateEndpoint: %v", err)
	}
	requireApprox(t, report.HumanEvalPlus, 100, "HumanEvalPlus")
	requireApprox(t, report.ASTValidRate, 100, "ASTValidRate")
	if report.TokensPerSec <= 0 {
		t.Fatalf("TokensPerSec = %.4f want > 0", report.TokensPerSec)
	}
}

func TestEvaluateEndpointInvalidCode(t *testing.T) {
	requirePython(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, "{\"choices\":[{\"message\":{\"content\":\"def add(a, b):\\n    return a - b\\n\"}}]}")
	}))
	defer srv.Close()
	tasks := []FrontierTask{{ID: "bad-add", Suite: "humaneval_plus", Language: "python", Mode: "chat", Prompt: "Write add", TestCode: "assert add(2, 3) == 5"}}
	report, err := EvaluateEndpoint(context.Background(), EvalConfig{BaseURL: srv.URL, ModelName: "eos-test", Tasks: tasks, Timeout: 10 * time.Second})
	if err != nil {
		t.Fatalf("EvaluateEndpoint: %v", err)
	}
	requireApprox(t, report.HumanEvalPlus, 0, "HumanEvalPlus")
	requireApprox(t, report.ASTValidRate, 100, "ASTValidRate")
}

func TestEvaluateEndpointHTTPError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "boom", http.StatusInternalServerError)
	}))
	defer srv.Close()
	_, err := EvaluateEndpoint(context.Background(), EvalConfig{BaseURL: srv.URL, ModelName: "eos-test", Tasks: []FrontierTask{{ID: "x", Suite: "bfcl", Prompt: "hi", ExpectedTool: "get_weather"}}, Timeout: 5 * time.Second})
	if err == nil {
		t.Fatal("expected HTTP error")
	}
}

func TestEvaluateEndpointConcurrentTaskOrderAndLimit(t *testing.T) {
	const concurrency = 4
	tasks := make([]FrontierTask, concurrency)
	responseGates := make([]chan struct{}, concurrency)
	for i := range tasks {
		tasks[i] = FrontierTask{
			ID:               fmt.Sprintf("task-%d", i),
			Suite:            SuiteBFCL,
			Mode:             ModeChat,
			Prompt:           fmt.Sprintf("task-%d", i),
			ExpectedTool:     fmt.Sprintf("tool-%d", i),
			ExpectedArgsJSON: fmt.Sprintf(`{"index":%d}`, i),
		}
		responseGates[i] = make(chan struct{})
	}
	close(responseGates[concurrency-1])

	allRequestsReady := make(chan struct{})
	responseOrder := make(chan int, concurrency)
	var inFlight, peakInFlight, requestCount, arrived int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		active := atomic.AddInt32(&inFlight, 1)
		defer atomic.AddInt32(&inFlight, -1)
		for peak := atomic.LoadInt32(&peakInFlight); active > peak; peak = atomic.LoadInt32(&peakInFlight) {
			if atomic.CompareAndSwapInt32(&peakInFlight, peak, active) {
				break
			}
		}
		atomic.AddInt32(&requestCount, 1)
		if r.URL.Path != "/v1/chat/completions" {
			t.Errorf("request path = %q", r.URL.Path)
		}
		var request struct {
			Messages []struct {
				Content string `json:"content"`
			} `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Errorf("decode request: %v", err)
			return
		}
		if len(request.Messages) == 0 {
			t.Errorf("request has no messages")
			return
		}
		index, err := strconv.Atoi(strings.TrimPrefix(request.Messages[len(request.Messages)-1].Content, "task-"))
		if err != nil || index < 0 || index >= concurrency {
			t.Errorf("unexpected task prompt %q", request.Messages[len(request.Messages)-1].Content)
			return
		}
		if atomic.AddInt32(&arrived, 1) == concurrency {
			close(allRequestsReady)
		}
		select {
		case <-allRequestsReady:
		case <-r.Context().Done():
			return
		}
		select {
		case <-responseGates[index]:
		case <-r.Context().Done():
			return
		}
		fmt.Fprintf(w, `{"choices":[{"message":{"tool_calls":[{"function":{"name":"tool-%d","arguments":"{\"index\":%d}"}}]}}],"usage":{"completion_tokens":2}}`, index, index)
		responseOrder <- index
		if index > 0 {
			close(responseGates[index-1])
		}
	}))
	defer srv.Close()

	report, err := EvaluateEndpoint(context.Background(), EvalConfig{
		BaseURL:     srv.URL,
		ModelName:   "eos-test",
		Tasks:       tasks,
		Concurrency: concurrency,
		Timeout:     5 * time.Second,
	})
	if err != nil {
		t.Fatalf("EvaluateEndpoint: %v", err)
	}
	if got := atomic.LoadInt32(&peakInFlight); got <= 1 || got > concurrency {
		t.Fatalf("peak requests in flight = %d, want 2..%d", got, concurrency)
	}
	if got := atomic.LoadInt32(&requestCount); got != concurrency {
		t.Fatalf("request count = %d, want %d", got, concurrency)
	}
	for want := concurrency - 1; want >= 0; want-- {
		select {
		case got := <-responseOrder:
			if got != want {
				t.Fatalf("endpoint response %d arrived at position %d, want reverse order", got, concurrency-1-want)
			}
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for endpoint responses")
		}
	}
	if report.BFCLPassRate != 100 {
		t.Fatalf("BFCLPassRate = %.2f, want 100 with task-ordered results", report.BFCLPassRate)
	}
	if report.WallClockSeconds <= 0 || report.WallClockTokensPerSec <= 0 {
		t.Fatalf("wall-clock timing fields not populated: duration=%.6f throughput=%.6f", report.WallClockSeconds, report.WallClockTokensPerSec)
	}
	if got, want := report.WallClockTokensPerSec*report.WallClockSeconds, float64(concurrency*2); math.Abs(got-want) > 0.000001 {
		t.Fatalf("wall-clock token throughput represents %.6f tokens, want %.0f", got, want)
	}
}

func TestEvaluateEndpointConcurrentErrorCancelsRemaining(t *testing.T) {
	const concurrency = 4
	const taskCount = 8
	tasks := make([]FrontierTask, taskCount)
	for i := range tasks {
		tasks[i] = FrontierTask{
			ID:           fmt.Sprintf("task-%d", i),
			Suite:        SuiteBFCL,
			Mode:         ModeChat,
			Prompt:       fmt.Sprintf("task-%d", i),
			ExpectedTool: "tool",
		}
	}
	allRequestsReady := make(chan struct{})
	cancelledRequests := make(chan struct{}, concurrency-1)
	var inFlight, peakInFlight, requestCount int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		active := atomic.AddInt32(&inFlight, 1)
		defer atomic.AddInt32(&inFlight, -1)
		for peak := atomic.LoadInt32(&peakInFlight); active > peak; peak = atomic.LoadInt32(&peakInFlight) {
			if atomic.CompareAndSwapInt32(&peakInFlight, peak, active) {
				break
			}
		}
		count := atomic.AddInt32(&requestCount, 1)
		if count == concurrency {
			close(allRequestsReady)
		}
		var request struct {
			Messages []struct {
				Content string `json:"content"`
			} `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Errorf("decode request: %v", err)
			return
		}
		if len(request.Messages) == 0 {
			t.Errorf("request has no messages")
			return
		}
		select {
		case <-allRequestsReady:
		case <-r.Context().Done():
			return
		}
		if request.Messages[len(request.Messages)-1].Content == "task-0" {
			http.Error(w, "boom", http.StatusInternalServerError)
			return
		}
		<-r.Context().Done()
		cancelledRequests <- struct{}{}
	}))
	defer srv.Close()

	_, err := EvaluateEndpoint(context.Background(), EvalConfig{
		BaseURL:     srv.URL,
		ModelName:   "eos-test",
		Tasks:       tasks,
		Concurrency: concurrency,
		Timeout:     5 * time.Second,
	})
	if err == nil || !strings.Contains(err.Error(), "boom") {
		t.Fatalf("EvaluateEndpoint error = %v, want endpoint error containing boom", err)
	}
	if got := atomic.LoadInt32(&requestCount); got >= taskCount || got > concurrency {
		t.Fatalf("request count after endpoint error = %d, want at most %d and fewer than %d tasks", got, concurrency, taskCount)
	}
	for i := 0; i < concurrency-1; i++ {
		select {
		case <-cancelledRequests:
		case <-time.After(2 * time.Second):
			t.Fatalf("only %d outstanding requests were cancelled", i)
		}
	}
}

func TestEvaluateEndpointConcurrencyOneMatchesSerial(t *testing.T) {
	const taskCount = 4
	tasks := make([]FrontierTask, taskCount)
	for i := range tasks {
		tasks[i] = FrontierTask{
			ID:               fmt.Sprintf("task-%d", i),
			Suite:            SuiteBFCL,
			Mode:             ModeChat,
			Prompt:           fmt.Sprintf("task-%d", i),
			ExpectedTool:     fmt.Sprintf("tool-%d", i),
			ExpectedArgsJSON: fmt.Sprintf(`{"index":%d}`, i),
		}
	}
	var inFlight, peakInFlight int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		active := atomic.AddInt32(&inFlight, 1)
		defer atomic.AddInt32(&inFlight, -1)
		for peak := atomic.LoadInt32(&peakInFlight); active > peak; peak = atomic.LoadInt32(&peakInFlight) {
			if atomic.CompareAndSwapInt32(&peakInFlight, peak, active) {
				break
			}
		}
		var request struct {
			Messages []struct {
				Content string `json:"content"`
			} `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Errorf("decode request: %v", err)
			return
		}
		if len(request.Messages) == 0 {
			t.Errorf("request has no messages")
			return
		}
		index, err := strconv.Atoi(strings.TrimPrefix(request.Messages[len(request.Messages)-1].Content, "task-"))
		if err != nil || index < 0 || index >= taskCount {
			t.Errorf("unexpected task prompt %q", request.Messages[len(request.Messages)-1].Content)
			return
		}
		fmt.Fprintf(w, `{"choices":[{"message":{"tool_calls":[{"function":{"name":"tool-%d","arguments":"{\"index\":%d}"}}]}}],"usage":{"completion_tokens":2}}`, index, index)
	}))
	defer srv.Close()

	baseConfig := EvalConfig{BaseURL: srv.URL, ModelName: "eos-test", Tasks: tasks, Timeout: 5 * time.Second}
	serialConfig := baseConfig
	serialConfig.Concurrency = 1
	concurrencyOne, err := EvaluateEndpoint(context.Background(), serialConfig)
	if err != nil {
		t.Fatalf("EvaluateEndpoint with concurrency 1: %v", err)
	}
	if got := atomic.LoadInt32(&peakInFlight); got != 1 {
		t.Fatalf("peak requests in flight with concurrency 1 = %d, want 1", got)
	}
	serial, err := EvaluateEndpoint(context.Background(), baseConfig)
	if err != nil {
		t.Fatalf("serial EvaluateEndpoint: %v", err)
	}
	if got := atomic.LoadInt32(&peakInFlight); got != 1 {
		t.Fatalf("peak requests in flight for default serial run = %d, want 1", got)
	}
	concurrencyOne.TokensPerSec = 0
	concurrencyOne.WallClockSeconds = 0
	concurrencyOne.WallClockTokensPerSec = 0
	serial.TokensPerSec = 0
	serial.WallClockSeconds = 0
	serial.WallClockTokensPerSec = 0
	if !reflect.DeepEqual(concurrencyOne, serial) {
		t.Fatalf("concurrency 1 differs from serial result:\nconcurrency 1: %+v\nserial: %+v", concurrencyOne, serial)
	}
}

func TestBuildScoreboard(t *testing.T) {
	reports := []ModelReport{
		{ModelName: "base-model", HumanEvalPlus: 80, MBPPPlus: 70, BFCLPassRate: 60, VRAMGiB: 8},
		{ModelName: "eos-model", BaseModelName: "base-model", HumanEvalPlus: 87.2, MBPPPlus: 75, BFCLPassRate: 66, VRAMGiB: 10.9},
		{ModelName: "solo-model", HumanEvalPlus: 43.6, VRAMUsedMiB: 4096},
	}
	sb := BuildScoreboard(reports)
	if len(sb.Models) != 3 {
		t.Fatalf("got %d models want 3", len(sb.Models))
	}
	if len(sb.Baselines) != 12 {
		t.Fatalf("got %d baselines want 12", len(sb.Baselines))
	}
	if sb.FrontierRef == "" || sb.GeneratedAt.IsZero() {
		t.Fatal("scoreboard metadata missing")
	}
	eos := sb.Models[1]
	requireApprox(t, eos.DeltaVsBase, 7.2, "DeltaVsBase")
	requireApprox(t, eos.Extra["mbpp_plus_delta"], 5, "mbpp_plus_delta")
	requireApprox(t, eos.Extra["bfcl_delta"], 6, "bfcl_delta")
	requireApprox(t, eos.PctOfGPT4oHEPlus, 100, "PctOfGPT4oHEPlus")
	requireApprox(t, eos.PctOfQwen32BHEPlus, 100, "PctOfQwen32BHEPlus")
	requireApprox(t, eos.HEPlusPerGiB, 8, "HEPlusPerGiB")
	requireApprox(t, sb.Models[0].HEPlusPerGiB, 10, "base HEPlusPerGiB")
	requireApprox(t, sb.Models[2].PctOfGPT4oHEPlus, 50, "solo pct")
	requireApprox(t, sb.Models[2].VRAMGiB, 4, "solo VRAMGiB")
	requireApprox(t, sb.Models[2].HEPlusPerGiB, 10.9, "solo HEPlusPerGiB")
	requireApprox(t, sb.Models[2].DeltaVsBase, 0, "solo delta")
	if reports[1].DeltaVsBase != 0 || reports[1].Extra != nil {
		t.Fatal("BuildScoreboard mutated its input")
	}
	md := FormatScoreboardMarkdown(sb)
	if md != sb.Markdown {
		t.Fatal("FormatScoreboardMarkdown should match Scoreboard.Markdown")
	}
	for _, want := range []string{"eos-model", "base-model", "solo-model", "GPT 4o (Aug 2024)", "Qwen2.5-Coder-32B-Instruct", "87.2", "# Eval Frontier Scoreboard"} {
		if !strings.Contains(md, want) {
			t.Fatalf("markdown missing %q\n%s", want, md)
		}
	}
}
