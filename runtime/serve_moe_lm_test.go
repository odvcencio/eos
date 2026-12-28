package eosruntime

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func buildLoopedServeTestDecoder(t *testing.T) *LoopedMoEDecoder {
	t.Helper()
	synth := buildSyntheticFixture(t)
	dec, err := NewLoopedMoEDecoder(synth.cfg, synth.reader(), synth.fp32Experts(), LoopedMoEOptions{})
	if err != nil {
		t.Fatalf("new looped decoder: %v", err)
	}
	return dec
}

func buildLoopedServeTestTokenizer(t *testing.T) *HFBPETokenizer {
	t.Helper()
	tok, err := LoadHFBPETokenizerFromBytes(buildTestByteLevelTokenizerJSON(t, false))
	if err != nil {
		t.Fatalf("load tokenizer: %v", err)
	}
	return tok
}

func TestServeLoopedMoEInfillOnly(t *testing.T) {
	tok := buildLoopedServeTestTokenizer(t)
	dec := buildLoopedServeTestDecoder(t)
	model := LoopedMoEServerModel{Decoder: dec, Tokenizer: tok, NeedleInfillOnly: true}
	if _, err := openLoopedMoELMSlots(map[string]LoopedMoEServerModel{"mini": model}); err == nil {
		t.Fatal("accepted infill-only without an adapter")
	}
	model.Needle = &MoENeedleV3{}
	slots, err := openLoopedMoELMSlots(map[string]LoopedMoEServerModel{"mini": model})
	if err != nil {
		t.Fatal(err)
	}
	slot := slots["mini"]
	defer slot.close()
	const fim = "<|fim_prefix|>a<|fim_suffix|>b<|fim_middle|>"
	raw, _ := json.Marshal(tok.Encode(fim))
	for _, tc := range []struct {
		chat       bool
		body, want string
	}{
		{false, `{"prompt":"a"}`, "false"},
		{false, `{"prompt":"a","suffix":"b"}`, "true"},
		{true, `{"messages":[{"role":"user","content":"` + fim + `"}]}`, "false"},
		{false, `{"prompt":"` + fim + `"}`, "true"},
		{false, `{"prompt":"<|fim_suffix|><|fim_prefix|><|fim_middle|>"}`, "false"},
		{false, `{"prompt":` + string(raw) + `}`, "true"},
		{false, `{"prompt":"` + fim + ` trailing"}`, "false"},
	} {
		path := "/v1/completions"
		if tc.chat {
			path = "/v1/chat/completions"
		}
		req := httptest.NewRequest(http.MethodPost, path, nil)
		w := httptest.NewRecorder()
		body := strings.TrimSuffix(tc.body, "}") + `,"max_tokens":1}`
		(&EmbedServer{}).handleLoopedMoECompletion(w, req, "mini", slot, []byte(body))
		if w.Code != http.StatusOK || w.Header().Get("X-Eos-Needle-Active") != tc.want || dec.needlePaused != (tc.want == "false") {
			t.Fatalf("%s: status %d headers %v paused=%v body=%s", body, w.Code, w.Header(), dec.needlePaused, w.Body)
		}
	}
}

func TestServeLoopedMoEOpenAIEndpoints(t *testing.T) {
	dec := buildLoopedServeTestDecoder(t)
	tok := buildLoopedServeTestTokenizer(t)
	alias := "looped-synth"
	srv, err := NewEmbedServer(context.Background(), EmbedServerConfig{
		LoopedMoELMs: map[string]LoopedMoEServerModel{
			alias: {
				Name:          alias,
				Decoder:       dec,
				Tokenizer:     tok,
				ActiveBackend: "cpu",
				MaxContext:    4096,
				ExpertStats:   func() any { return map[string]bool{"kuda_expert_mix": true} },
			},
		},
		DefaultModel: alias,
	})
	if err != nil {
		t.Fatalf("NewEmbedServer: %v", err)
	}
	defer srv.Close()
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	// Oversized completion bodies use the same 413 response as upstream LM routes.
	largeBody := strings.NewReader(`{"prompt":"` + strings.Repeat("x", defaultEmbedServerMaxBodyBytes) + `"}`)
	largeReq, err := http.NewRequest(http.MethodPost, ts.URL+"/v1/completions", largeBody)
	if err != nil {
		t.Fatalf("new oversized completion request: %v", err)
	}
	largeResp, err := http.DefaultClient.Do(largeReq)
	if err != nil {
		t.Fatalf("POST oversized completion: %v", err)
	}
	largeResp.Body.Close()
	if largeResp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("oversized completion status=%d, want %d", largeResp.StatusCode, http.StatusRequestEntityTooLarge)
	}

	resp, err := http.Get(ts.URL + "/v1/models")
	if err != nil {
		t.Fatalf("GET /v1/models: %v", err)
	}
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		t.Fatalf("GET /v1/models status=%d body=%s", resp.StatusCode, body)
	}
	var modelsList struct {
		Object string `json:"object"`
		Data   []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&modelsList); err != nil {
		resp.Body.Close()
		t.Fatalf("decode /v1/models: %v", err)
	}
	resp.Body.Close()
	foundAlias := false
	for _, m := range modelsList.Data {
		if m.ID == alias {
			foundAlias = true
		}
	}
	if !foundAlias {
		t.Fatalf("GET /v1/models missing alias %q: %+v", alias, modelsList)
	}

	resp, err = http.Get(ts.URL + "/v1/info")
	if err != nil {
		t.Fatalf("GET /v1/info: %v", err)
	}
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		t.Fatalf("GET /v1/info status=%d body=%s", resp.StatusCode, body)
	}
	var info struct {
		LMs []struct {
			Alias        string          `json:"alias"`
			Architecture string          `json:"architecture"`
			ExpertStats  map[string]bool `json:"expert_stats"`
		} `json:"lms"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&info); err != nil {
		resp.Body.Close()
		t.Fatalf("decode /v1/info: %v", err)
	}
	resp.Body.Close()
	foundInfo := false
	wantArch := string(InferenceClassLoopedHybridMoE)
	for _, lm := range info.LMs {
		if lm.Alias == alias && lm.Architecture == wantArch && lm.ExpertStats["kuda_expert_mix"] {
			foundInfo = true
		}
	}
	if !foundInfo {
		t.Fatalf("GET /v1/info missing looped entry alias=%q architecture=%q: %+v", alias, wantArch, info.LMs)
	}

	postJSON := func(path string, payload any) *http.Response {
		t.Helper()
		raw, err := json.Marshal(payload)
		if err != nil {
			t.Fatalf("marshal %s request: %v", path, err)
		}
		req, err := http.NewRequest(http.MethodPost, ts.URL+path, strings.NewReader(string(raw)))
		if err != nil {
			t.Fatalf("new %s request: %v", path, err)
		}
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("POST %s: %v", path, err)
		}
		return resp
	}

	// Text completion (non-streaming).
	resp = postJSON("/v1/completions", map[string]any{
		"model":      alias,
		"prompt":     "Hello",
		"max_tokens": 4,
	})
	bodyBytes, err := io.ReadAll(resp.Body)
	resp.Body.Close()
	if err != nil {
		t.Fatalf("read /v1/completions body: %v", err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/completions status=%d body=%s", resp.StatusCode, bodyBytes)
	}
	var completion struct {
		Object  string `json:"object"`
		Model   string `json:"model"`
		Choices []struct {
			Text string `json:"text"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(bodyBytes, &completion); err != nil {
		t.Fatalf("decode /v1/completions %q: %v", bodyBytes, err)
	}
	if len(completion.Choices) != 1 || completion.Model != alias {
		t.Fatalf("unexpected completion: %+v body=%s", completion, bodyBytes)
	}

	// Chat completion (non-streaming).
	resp = postJSON("/v1/chat/completions", map[string]any{
		"model":      alias,
		"max_tokens": 4,
		"messages": []map[string]any{
			{"role": "user", "content": "Hi"},
		},
	})
	bodyBytes, err = io.ReadAll(resp.Body)
	resp.Body.Close()
	if err != nil {
		t.Fatalf("read /v1/chat/completions body: %v", err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/chat/completions status=%d body=%s", resp.StatusCode, bodyBytes)
	}
	var chatResp struct {
		Object  string `json:"object"`
		Model   string `json:"model"`
		Choices []struct {
			Message struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(bodyBytes, &chatResp); err != nil {
		t.Fatalf("decode /v1/chat/completions %q: %v", bodyBytes, err)
	}
	if len(chatResp.Choices) != 1 || chatResp.Model != alias {
		t.Fatalf("unexpected chat completion: %+v body=%s", chatResp, bodyBytes)
	}

	// Chat completion (streaming SSE).
	resp = postJSON("/v1/chat/completions", map[string]any{
		"model":      alias,
		"max_tokens": 4,
		"stream":     true,
		"messages": []map[string]any{
			{"role": "user", "content": "Hi"},
		},
	})
	bodyBytes, err = io.ReadAll(resp.Body)
	resp.Body.Close()
	if err != nil {
		t.Fatalf("read streaming chat body: %v", err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("POST streaming chat status=%d body=%s", resp.StatusCode, bodyBytes)
	}
	streamBody := string(bodyBytes)
	if !strings.Contains(streamBody, "data:") {
		t.Fatalf("streaming chat missing SSE data: %q", streamBody)
	}
	if !strings.HasSuffix(strings.TrimSpace(streamBody), "data: [DONE]") {
		t.Fatalf("streaming chat missing [DONE] terminator: %q", streamBody)
	}
	chunks := 0
	for _, line := range strings.Split(streamBody, "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "[DONE]" || payload == "" {
			continue
		}
		var chunk map[string]any
		if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
			t.Fatalf("decode SSE chunk %q: %v", payload, err)
		}
		chunks++
	}
	if chunks == 0 {
		t.Fatalf("streaming chat produced no JSON chunks: %q", streamBody)
	}
}

func TestRunLoopedMoECodeBenchAndExecTasks(t *testing.T) {
	dec := buildLoopedServeTestDecoder(t)
	tok := buildLoopedServeTestTokenizer(t)

	// Code-bench-only run on a surgical subset.
	report, execReport, err := RunLoopedMoECodeBench(context.Background(), dec, tok, LoopedCodeBenchOptions{
		MaxTasks:     2,
		MaxGenTokens: 8,
	})
	if err != nil {
		t.Fatalf("RunLoopedMoECodeBench: %v", err)
	}
	if report.Status != "ok" {
		t.Fatalf("code bench status=%q, want ok", report.Status)
	}
	if report.TasksEvaluated != 2 || len(report.Tasks) != 2 {
		t.Fatalf("code bench evaluated=%d tasks=%d, want 2", report.TasksEvaluated, len(report.Tasks))
	}
	if report.Backend == "" {
		t.Fatalf("code bench backend is empty")
	}
	if execReport != nil {
		t.Fatalf("code bench exec report=%+v, want nil without exec tasks", execReport)
	}

	// Speculative decoding path also completes.
	report, execReport, err = RunLoopedMoECodeBench(context.Background(), dec, tok, LoopedCodeBenchOptions{
		MaxTasks:       1,
		MaxGenTokens:   4,
		UseSpeculative: true,
		Speculative:    LoopedSpeculativeConfig{EnablePromptLookup: true, DraftTokens: 2},
	})
	if err != nil {
		t.Fatalf("RunLoopedMoECodeBench speculative: %v", err)
	}
	if report.Status != "ok" || report.TasksEvaluated != 1 || execReport != nil {
		t.Fatalf("speculative report=%+v exec=%+v", report, execReport)
	}

	// Exec tasks via JSONL. Passing cases swallow the synthetic model's
	// generated text inside a comment / docstring, then define correct code,
	// so the outcome does not depend on sampled gibberish. Failing cases
	// compile but assert a wrong result.
	execTasks := []CodeExecTask{
		{
			ID:       "go_exec_pass",
			Language: "go",
			Prefix:   "package main\n\n/*\n",
			Suffix:   "*/\nfunc Add(a int, b int) int { return a + b }\n",
			TestCode: "package main\n\nimport \"testing\"\n\nfunc TestAdd(t *testing.T) {\n\tif Add(2, 3) != 5 {\n\t\tt.Fatalf(\"Add(2,3)=%d, want 5\", Add(2, 3))\n\t}\n}\n",
		},
		{
			ID:       "python_exec_pass",
			Language: "python",
			Prefix:   "\"\"\"\n",
			Suffix:   "\"\"\"\n\ndef add(a, b):\n    return a + b\n",
			TestCode: "\nassert add(2, 3) == 5\n",
		},
		{
			ID:       "go_exec_fail",
			Language: "go",
			Prefix:   "package main\n\n/*\n",
			Suffix:   "*/\nfunc Add(a int, b int) int { return a + b }\n",
			TestCode: "package main\n\nimport \"testing\"\n\nfunc TestAdd(t *testing.T) {\n\tif Add(2, 3) != 6 {\n\t\tt.Fatalf(\"Add(2,3)=%d, want 6\", Add(2, 3))\n\t}\n}\n",
		},
		{
			ID:       "python_exec_fail",
			Language: "python",
			Prefix:   "\"\"\"\n",
			Suffix:   "\"\"\"\n\ndef add(a, b):\n    return a + b\n",
			TestCode: "\nassert add(2, 3) == 6\n",
		},
	}
	jsonlPath := filepath.Join(t.TempDir(), "exec_tasks.jsonl")
	var jsonl strings.Builder
	for _, task := range execTasks {
		raw, err := json.Marshal(task)
		if err != nil {
			t.Fatalf("marshal exec task %s: %v", task.ID, err)
		}
		jsonl.Write(raw)
		jsonl.WriteString("\n\n")
	}
	if err := os.WriteFile(jsonlPath, []byte(jsonl.String()), 0o644); err != nil {
		t.Fatalf("write exec tasks jsonl: %v", err)
	}
	loaded, err := LoadCodeExecTasks(jsonlPath)
	if err != nil {
		t.Fatalf("LoadCodeExecTasks: %v", err)
	}
	if len(loaded) != len(execTasks) {
		t.Fatalf("LoadCodeExecTasks loaded %d tasks, want %d", len(loaded), len(execTasks))
	}
	for i, want := range execTasks {
		if loaded[i].ID != want.ID || loaded[i].Language != want.Language {
			t.Fatalf("loaded task %d = %+v, want id=%s language=%s", i, loaded[i], want.ID, want.Language)
		}
	}
	if _, err := LoadCodeExecTasks(filepath.Join(t.TempDir(), "missing.jsonl")); err == nil {
		t.Fatalf("LoadCodeExecTasks missing file should error")
	}

	baseReport := &CodeExecReport{Status: "ok", TasksEvaluated: 4, PassAt1: 0.25, CompileRate: 0.5}
	report, execReport, err = RunLoopedMoECodeBench(context.Background(), dec, tok, LoopedCodeBenchOptions{
		MaxTasks:     2,
		MaxGenTokens: 8,
		ExecTasks:    loaded,
		BaseReport:   baseReport,
	})
	if err != nil {
		t.Fatalf("RunLoopedMoECodeBench with exec tasks: %v", err)
	}
	if report.Status != "ok" || report.TasksEvaluated != 2 {
		t.Fatalf("unexpected code bench report: %+v", report)
	}
	if execReport == nil {
		t.Fatalf("exec report is nil")
	}
	if execReport.Status != "ok" {
		t.Fatalf("exec status=%q, want ok", execReport.Status)
	}
	if execReport.TasksEvaluated != 4 || len(execReport.Tasks) != 4 {
		t.Fatalf("exec evaluated=%d tasks=%d, want 4", execReport.TasksEvaluated, len(execReport.Tasks))
	}
	if execReport.PassAt1 != 0.5 {
		t.Fatalf("exec PassAt1=%v, want 0.5 tasks=%+v", execReport.PassAt1, execReport.Tasks)
	}
	if execReport.CompileRate != 1.0 {
		t.Fatalf("exec CompileRate=%v, want 1.0 tasks=%+v", execReport.CompileRate, execReport.Tasks)
	}
	if diff := execReport.DeltaPassAt1 - 0.25; diff < -1e-9 || diff > 1e-9 {
		t.Fatalf("exec DeltaPassAt1=%v, want 0.25", execReport.DeltaPassAt1)
	}
	byID := make(map[string]CodeExecTaskResult, len(execReport.Tasks))
	for _, res := range execReport.Tasks {
		byID[res.ID] = res
		if res.ElapsedMS <= 0 {
			t.Fatalf("exec task %s ElapsedMS=%v, want > 0", res.ID, res.ElapsedMS)
		}
	}
	for _, id := range []string{"go_exec_pass", "python_exec_pass"} {
		res, ok := byID[id]
		if !ok {
			t.Fatalf("missing exec result %s", id)
		}
		if !res.Compiled || !res.Passed {
			t.Fatalf("exec task %s compiled=%v passed=%v exit=%d output=%q error=%q", id, res.Compiled, res.Passed, res.ExitCode, res.Output, res.Error)
		}
	}
	for _, id := range []string{"go_exec_fail", "python_exec_fail"} {
		res, ok := byID[id]
		if !ok {
			t.Fatalf("missing exec result %s", id)
		}
		if !res.Compiled || res.Passed {
			t.Fatalf("exec task %s compiled=%v passed=%v exit=%d output=%q error=%q", id, res.Compiled, res.Passed, res.ExitCode, res.Output, res.Error)
		}
	}
}
