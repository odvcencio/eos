package endpointrlvr

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	eos "m31labs.dev/eos/runtime"
)

type endpointRLVRTestRequest struct {
	Model       string  `json:"model"`
	Prompt      string  `json:"prompt"`
	Temperature float64 `json:"temperature"`
	TopP        float64 `json:"top_p"`
	MaxTokens   int     `json:"max_tokens"`
	Seed        int64   `json:"seed"`
}

type endpointRLVRTestVerifier struct {
	pass  func(string) bool
	calls *atomic.Int32
}

func (v endpointRLVRTestVerifier) Verify(_ context.Context, _ eos.ExecutionTask, candidate string) (eos.ExecutionResult, error) {
	if v.calls != nil {
		v.calls.Add(1)
	}
	passed := v.pass == nil || v.pass(candidate)
	result := eos.ExecutionResult{
		CompileOK:    true,
		RegressionOK: passed,
	}
	if !passed {
		result.Diagnostics = "scripted failure"
	}
	return result, nil
}

func TestCollectEndpointKeepsOrderedSamplesAndSendsAnchorSeeds(t *testing.T) {
	type capturedRequest struct {
		path    string
		request endpointRLVRTestRequest
	}
	var mu sync.Mutex
	var captured []capturedRequest
	var verified atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/completions" {
			t.Errorf("request path = %q, want /v1/completions", r.URL.Path)
		}
		var request endpointRLVRTestRequest
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Errorf("decode request: %v", err)
			http.Error(w, "bad request", http.StatusBadRequest)
			return
		}
		completion := fmt.Sprintf("%s-seed-%d", request.Prompt, request.Seed)
		mu.Lock()
		captured = append(captured, capturedRequest{path: r.URL.Path, request: request})
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]string{{"text": completion}},
			"usage":   map[string]int{"completion_tokens": 2},
		})
	}))
	defer server.Close()

	cfg := Config{
		BaseURL:      server.URL,
		Model:        "test-model",
		Samples:      3,
		Temperature:  0.7,
		TopP:         0.9,
		MaxTokens:    32,
		GreedyAnchor: true,
		MinReward:    0.95,
		Seed:         100,
		Concurrency:  3,
	}
	tasks := []eos.MoERLVRTask{
		{ID: "task-a", Prompt: "prompt-a"},
		{ID: "task-b", Prompt: "prompt-b"},
	}
	verifier := endpointRLVRTestVerifier{calls: &verified, pass: func(candidate string) bool {
		return candidate == "prompt-a-seed-100" || candidate == "prompt-a-seed-102" ||
			candidate == "prompt-b-seed-101" || candidate == "prompt-b-seed-102"
	}}

	report, records, err := Collect(context.Background(), cfg, tasks, verifier)
	if err != nil {
		t.Fatalf("Collect: %v", err)
	}
	wantCompletions := []string{"prompt-a-seed-100", "prompt-a-seed-102", "prompt-b-seed-101", "prompt-b-seed-102"}
	if len(records) != len(wantCompletions) {
		t.Fatalf("kept records = %d, want %d: %+v", len(records), len(wantCompletions), records)
	}
	for i, want := range wantCompletions {
		if records[i].Completion != want {
			t.Errorf("record %d completion = %q, want %q", i, records[i].Completion, want)
		}
		if !records[i].Passed || records[i].Weight != 1 || records[i].Reward != 1 {
			t.Errorf("record %d score = %+v, want passing weight/reward 1", i, records[i])
		}
		wantTaskID := "task-a"
		if i >= 2 {
			wantTaskID = "task-b"
		}
		if records[i].TaskID != wantTaskID {
			t.Errorf("record %d task ID = %q, want %q", i, records[i].TaskID, wantTaskID)
		}
	}
	if report.Tasks != 2 || report.Samples != 6 || report.Passes != 4 || report.KeptRecords != 4 {
		t.Errorf("report counts = %+v", report)
	}
	if verified.Load() != 6 {
		t.Errorf("verifier calls = %d, want 6", verified.Load())
	}
	if report.GreedyPassRate != 0.5 {
		t.Errorf("greedy pass rate = %v, want 0.5", report.GreedyPassRate)
	}
	if report.PassAtK != 1 {
		t.Errorf("pass@k = %v, want 1", report.PassAtK)
	}
	if report.CompletionTokens != 12 {
		t.Errorf("completion tokens = %d, want 12", report.CompletionTokens)
	}

	mu.Lock()
	defer mu.Unlock()
	if len(captured) != 6 {
		t.Fatalf("captured requests = %d, want 6", len(captured))
	}
	seeds := map[string]map[int64]bool{}
	for _, item := range captured {
		if item.path != "/v1/completions" {
			t.Errorf("captured path = %q", item.path)
		}
		if item.request.Model != "test-model" || item.request.MaxTokens != 32 || item.request.TopP != 0.9 {
			t.Errorf("request parameters = %+v", item.request)
		}
		if item.request.Prompt != "prompt-a" && item.request.Prompt != "prompt-b" {
			t.Errorf("prompt changed in request: %q", item.request.Prompt)
		}
		if seeds[item.request.Prompt] == nil {
			seeds[item.request.Prompt] = make(map[int64]bool)
		}
		seeds[item.request.Prompt][item.request.Seed] = true
		wantTemperature := 0.7
		if item.request.Seed == 100 {
			wantTemperature = 0
		}
		if item.request.Temperature != wantTemperature {
			t.Errorf("seed %d temperature = %v, want %v", item.request.Seed, item.request.Temperature, wantTemperature)
		}
	}
	for _, prompt := range []string{"prompt-a", "prompt-b"} {
		for seed := int64(100); seed <= 102; seed++ {
			if !seeds[prompt][seed] {
				t.Errorf("missing seed %d for %s", seed, prompt)
			}
		}
	}
}

func TestCollectEndpointConcurrencyBound(t *testing.T) {
	var active atomic.Int32
	var maximum atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		current := active.Add(1)
		defer active.Add(-1)
		for {
			old := maximum.Load()
			if current <= old || maximum.CompareAndSwap(old, current) {
				break
			}
		}
		time.Sleep(15 * time.Millisecond)
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"choices":[{"text":"pass"}],"usage":{"completion_tokens":1}}`)
	}))
	defer server.Close()

	_, _, err := Collect(context.Background(), Config{
		BaseURL:     server.URL,
		Model:       "test-model",
		Samples:     8,
		Temperature: 0.4,
		Concurrency: 2,
	}, []eos.MoERLVRTask{{ID: "task", Prompt: "prompt"}}, endpointRLVRTestVerifier{})
	if err != nil {
		t.Fatalf("Collect: %v", err)
	}
	if got := maximum.Load(); got != 2 {
		t.Errorf("maximum concurrent requests = %d, want 2", got)
	}
}

func TestCollectEndpointPropagatesHTTPError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "endpoint unavailable", http.StatusBadGateway)
	}))
	defer server.Close()

	report, records, err := Collect(context.Background(), Config{
		BaseURL:     server.URL,
		Model:       "test-model",
		Samples:     3,
		Concurrency: 1,
	}, []eos.MoERLVRTask{{ID: "task", Prompt: "prompt"}}, endpointRLVRTestVerifier{})
	if err == nil || !strings.Contains(err.Error(), "HTTP 502 Bad Gateway") {
		t.Fatalf("Collect error = %v, want HTTP 502 error", err)
	}
	if len(records) != 0 || report.Tasks != 0 {
		t.Errorf("failed collection returned report=%+v records=%+v", report, records)
	}
}

func TestEndpointRLVRPassAtK(t *testing.T) {
	tests := []struct {
		name   string
		n      int
		passes int
		k      int
		want   float64
	}{
		{name: "pass at one", n: 5, passes: 2, k: 1, want: 0.4},
		{name: "pass at two", n: 5, passes: 2, k: 2, want: 0.7},
		{name: "pass at three", n: 5, passes: 2, k: 3, want: 0.9},
		{name: "all pass", n: 5, passes: 5, k: 5, want: 1},
		{name: "no pass", n: 5, passes: 0, k: 2, want: 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := rlvrEndpointPassAtK(tt.n, tt.passes, tt.k); got != tt.want {
				t.Errorf("pass@%d = %.12g, want %.12g", tt.k, got, tt.want)
			}
		})
	}
}

func TestCollectEndpointMinReward(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = fmt.Fprint(w, `{"choices":[{"text":""}]}`)
	}))
	defer server.Close()

	report, records, err := Collect(context.Background(), Config{
		BaseURL:     server.URL,
		Model:       "test-model",
		Samples:     1,
		Temperature: 0.4,
		MinReward:   0.99,
		Concurrency: 1,
	}, []eos.MoERLVRTask{{ID: "task", Prompt: "prompt"}}, endpointRLVRTestVerifier{})
	if err != nil {
		t.Fatalf("Collect: %v", err)
	}
	if report.Passes != 1 || len(records) != 0 {
		t.Errorf("passes=%d records=%+v, want one pass below min-reward and no kept records", report.Passes, records)
	}
}

func TestCollectEndpointChatRequest(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			t.Errorf("request path = %q, want /v1/chat/completions", r.URL.Path)
		}
		var request struct {
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Errorf("decode chat request: %v", err)
		}
		if len(request.Messages) != 1 || request.Messages[0].Role != "user" || request.Messages[0].Content != "exact prompt" {
			t.Errorf("chat messages = %+v", request.Messages)
		}
		_, _ = fmt.Fprint(w, `{"choices":[{"message":{"content":"pass"}}]}`)
	}))
	defer server.Close()

	_, records, err := Collect(context.Background(), Config{
		BaseURL:     server.URL,
		API:         "chat",
		Model:       "test-model",
		Samples:     1,
		Temperature: 0.5,
		Concurrency: 1,
	}, []eos.MoERLVRTask{{ID: "task", Prompt: "exact prompt"}}, endpointRLVRTestVerifier{})
	if err != nil {
		t.Fatalf("Collect: %v", err)
	}
	if len(records) != 1 || records[0].Completion != "pass" {
		t.Fatalf("records = %+v, want one passing chat completion", records)
	}
}
