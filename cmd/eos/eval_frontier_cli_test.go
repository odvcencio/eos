package main

import (
	"encoding/json"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"m31labs.dev/eos/runtime/evalfrontier"
)

func captureEvalFrontierStdout(t *testing.T, fn func() error) string {
	t.Helper()
	old := os.Stdout
	reader, writer, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdout = writer
	done := make(chan string, 1)
	go func() {
		data, _ := io.ReadAll(reader)
		done <- string(data)
	}()
	fnErr := fn()
	_ = writer.Close()
	os.Stdout = old
	out := <-done
	_ = reader.Close()
	if fnErr != nil {
		t.Fatalf("eval-frontier command: %v (stdout: %s)", fnErr, out)
	}
	return out
}

func writeEvalFrontierFixture(t *testing.T, path string, value interface{}) {
	t.Helper()
	data, err := json.Marshal(value)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestEvalFrontierCompareAndBaselinesCLI(t *testing.T) {
	baselinesJSON := captureEvalFrontierStdout(t, func() error {
		return runEvalFrontier([]string{"baselines", "--json"})
	})
	var baselines []evalfrontier.FrontierBaseline
	if err := json.Unmarshal([]byte(baselinesJSON), &baselines); err != nil {
		t.Fatalf("baselines --json: %v\n%s", err, baselinesJSON)
	}
	wantBaselines := evalfrontier.DefaultFrontierBaselines()
	if len(baselines) != len(wantBaselines) {
		t.Fatalf("baselines --json: got %d want %d", len(baselines), len(wantBaselines))
	}
	foundGPT4o := false
	for _, baseline := range baselines {
		if baseline.Model == "GPT 4o (Aug 2024)" {
			foundGPT4o = true
			if math.Abs(baseline.HumanEvalPlus-87.2) > 0.001 {
				t.Fatalf("GPT 4o HumanEvalPlus = %v want 87.2", baseline.HumanEvalPlus)
			}
		}
	}
	if !foundGPT4o {
		t.Fatal("baselines --json missing GPT 4o")
	}

	baselinesMD := captureEvalFrontierStdout(t, func() error {
		return runEvalFrontier([]string{"baselines"})
	})
	for _, want := range []string{"GPT 4o (Aug 2024)", "Qwen2.5-Coder-32B-Instruct", "87.2"} {
		if !strings.Contains(baselinesMD, want) {
			t.Fatalf("baselines markdown missing %q\n%s", want, baselinesMD)
		}
	}

	dir := t.TempDir()
	basePath := filepath.Join(dir, "base.json")
	eosPath := filepath.Join(dir, "eos.json")
	base := evalfrontier.ModelReport{ModelName: "base-model", HumanEvalPlus: 80, MBPPPlus: 70, VRAMGiB: 8}
	eos := evalfrontier.ModelReport{ModelName: "eos-model", BaseModelName: "base-model", HumanEvalPlus: 87.2, MBPPPlus: 75, VRAMGiB: 10.9}
	writeEvalFrontierFixture(t, basePath, base)
	writeEvalFrontierFixture(t, eosPath, []evalfrontier.ModelReport{eos})

	outPath := filepath.Join(dir, "scoreboard.json")
	markdownPath := filepath.Join(dir, "scoreboard.md")
	reportsArg := basePath + "," + eosPath
	md := captureEvalFrontierStdout(t, func() error {
		return runEvalFrontier([]string{"compare", "--reports", reportsArg, "--out", outPath, "--markdown", markdownPath})
	})
	for _, want := range []string{"eos-model", "base-model", "GPT 4o (Aug 2024)"} {
		if !strings.Contains(md, want) {
			t.Fatalf("compare markdown missing %q\n%s", want, md)
		}
	}
	boardData, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatal(err)
	}
	var board evalfrontier.Scoreboard
	if err := json.Unmarshal(boardData, &board); err != nil {
		t.Fatalf("compare --out scoreboard: %v", err)
	}
	if len(board.Models) != 2 {
		t.Fatalf("scoreboard models = %d want 2", len(board.Models))
	}
	if len(board.Baselines) != len(wantBaselines) {
		t.Fatalf("scoreboard baselines = %d want %d", len(board.Baselines), len(wantBaselines))
	}
	foundEOS := false
	for _, report := range board.Models {
		if report.ModelName == "eos-model" {
			foundEOS = true
			if math.Abs(report.DeltaVsBase-7.2) > 0.001 {
				t.Fatalf("eos DeltaVsBase = %v want 7.2", report.DeltaVsBase)
			}
		}
	}
	if !foundEOS {
		t.Fatal("scoreboard missing eos-model")
	}
	markdownData, err := os.ReadFile(markdownPath)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(markdownData), "eos-model") {
		t.Fatalf("compare --markdown missing eos-model\n%s", markdownData)
	}

	jsonOut := captureEvalFrontierStdout(t, func() error {
		return runEvalFrontier([]string{"compare", "--reports", reportsArg, "--json"})
	})
	var boardFromStdout evalfrontier.Scoreboard
	if err := json.Unmarshal([]byte(jsonOut), &boardFromStdout); err != nil {
		t.Fatalf("compare --json: %v\n%s", err, jsonOut)
	}
	if len(boardFromStdout.Models) != 2 {
		t.Fatalf("compare --json models = %d want 2", len(boardFromStdout.Models))
	}
}

func TestEvalFrontierRunCLI(t *testing.T) {
	if got, err := parseEvalFrontierTimeout("120"); err != nil || got != 120*time.Second {
		t.Fatalf("parseEvalFrontierTimeout(120) = %v, %v", got, err)
	}
	if got, err := parseEvalFrontierTimeout("5s"); err != nil || got != 5*time.Second {
		t.Fatalf("parseEvalFrontierTimeout(5s) = %v, %v", got, err)
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Messages []struct {
				Content string `json:"content"`
			} `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		prompt := ""
		if len(req.Messages) > 0 {
			prompt = req.Messages[len(req.Messages)-1].Content
		}
		args := `{"city":"Madrid"}`
		if strings.Contains(prompt, "good-toolcall") {
			args = `{"city":"Paris"}`
		}
		w.Header().Set("Content-Type", "application/json")
		type funcCall struct {
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		}
		type toolCall struct {
			Type     string   `json:"type"`
			Function funcCall `json:"function"`
		}
		type message struct {
			Role      string     `json:"role"`
			ToolCalls []toolCall `json:"tool_calls"`
		}
		type choice struct {
			Message message `json:"message"`
		}
		type response struct {
			Choices []choice       `json:"choices"`
			Usage   map[string]int `json:"usage"`
		}
		payload := response{
			Choices: []choice{{
				Message: message{
					Role:      "assistant",
					ToolCalls: []toolCall{{Type: "function", Function: funcCall{Name: "get_weather", Arguments: args}}},
				},
			}},
			Usage: map[string]int{"completion_tokens": 9},
		}
		_ = json.NewEncoder(w).Encode(payload)
	}))
	defer srv.Close()

	dir := t.TempDir()
	tasksPath := filepath.Join(dir, "tasks.jsonl")
	tasks := strings.Join([]string{
		`{"id":"good","suite":"bfcl","mode":"completion","prompt":"good-toolcall weather","expected_tool":"get_weather","expected_args_json":{"city":"Paris"}}`,
		`{"id":"bad","suite":"retention","mode":"completion","prompt":"bad-toolcall weather","expected_tool":"get_weather","expected_args_json":{"city":"Paris"}}`,
	}, "\n") + "\n"
	if err := os.WriteFile(tasksPath, []byte(tasks), 0o644); err != nil {
		t.Fatal(err)
	}
	outPath := filepath.Join(dir, "report.json")
	stdout := captureEvalFrontierStdout(t, func() error {
		return runEvalFrontier([]string{
			"run", "--endpoint", srv.URL, "--model", "eos-test", "--base-model", "base-model",
			"--class", "test", "--mode", "chat", "--suite", "bfcl", "--tasks", tasksPath,
			"--vram-gib", "4", "--max-tokens", "64", "--timeout", "5s", "--out", outPath, "--json",
		})
	})
	var report evalfrontier.ModelReport
	if err := json.Unmarshal([]byte(stdout), &report); err != nil {
		t.Fatalf("run stdout: %v\n%s", err, stdout)
	}
	if report.ModelName != "eos-test" || report.BaseModelName != "base-model" {
		t.Fatalf("run report identity = %+v", report)
	}
	if math.Abs(report.BFCLPassRate-100) > 0.001 {
		t.Fatalf("run BFCLPassRate = %v want 100 (suite filter failed?)", report.BFCLPassRate)
	}
	data, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatal(err)
	}
	var saved evalfrontier.ModelReport
	if err := json.Unmarshal(data, &saved); err != nil {
		t.Fatalf("run --out: %v", err)
	}
	if saved.ModelName != "eos-test" {
		t.Fatalf("saved report = %+v", saved)
	}
}
