package eosruntime

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestEmbedServerOpenAIAndOllamaEndpoints(t *testing.T) {
	ctx := context.Background()

	// Build both a static embedder and a BERT package fixture to test multi-model serving.
	se, _ := buildTestStaticEmbedderFixture(t, 64, 32, 32, "q8", true, true)
	staticPath := filepath.Join(t.TempDir(), "potion-test.mll")
	if err := se.WriteFile(staticPath); err != nil {
		t.Fatal(err)
	}
	staticEmb, err := OpenEmbedder(ctx, staticPath)
	if err != nil {
		t.Fatal(err)
	}

	bertDir := writeSyntheticQuantizedBERTFixtureDir(t, 32, 8, 1, 2, 16, 8)
	if err := os.MkdirAll(filepath.Join(bertDir, "1_Pooling"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(bertDir, "1_Pooling", "config.json"), []byte(`{"pooling_mode_cls_token":true,"pooling_mode_mean_tokens":false}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(bertDir, "sentence_bert_config.json"), []byte(`{"max_seq_length":8}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	plan, err := PlanPretrainedBERTImportFromDir(bertDir, "Snowflake/snowflake-arctic-embed-xs")
	if err != nil {
		t.Fatal(err)
	}
	bertPath := filepath.Join(t.TempDir(), "arctic-test.mll")
	if _, err := ExportPretrainedBERTPackageFromDir(bertDir, plan, bertPath); err != nil {
		t.Fatal(err)
	}
	bertEmb, err := OpenEmbedder(ctx, bertPath, WithHostOnly())
	if err != nil {
		t.Fatal(err)
	}

	srv, err := NewEmbedServer(ctx, EmbedServerConfig{
		Models: map[string]Embedder{
			"potion": staticEmb,
			"arctic": bertEmb,
		},
		DefaultModel: "arctic",
		MaxBatchSize: 16,
		MaxBatchWait: 1 * time.Millisecond,
		Warmup:       true,
	})
	if err != nil {
		t.Fatalf("NewEmbedServer: %v", err)
	}
	defer srv.Close()

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	// 1. /healthz and /v1/models and /v1/info.
	resp, err := http.Get(ts.URL + "/healthz")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("/healthz status=%v err=%v", resp, err)
	}
	resp.Body.Close()

	resp, err = http.Get(ts.URL + "/v1/models")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("/v1/models status=%v err=%v", resp, err)
	}
	var modelsList struct {
		Object string `json:"object"`
		Data   []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&modelsList); err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if modelsList.Object != "list" || len(modelsList.Data) != 2 {
		t.Fatalf("unexpected /v1/models: %+v", modelsList)
	}

	// 2. OpenAI POST /v1/embeddings with single string, role=query, and default model.
	resp, err = http.Post(ts.URL+"/v1/embeddings", "application/json", bytes.NewBufferString(`{"input":"alpha beta","role":"query"}`))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/embeddings status=%v err=%v", resp, err)
	}
	if resp.Header.Get("X-Eos-Embedding-Space-ID") == "" {
		t.Fatal("missing X-Eos-Embedding-Space-ID header")
	}
	var oaiResp struct {
		Object string `json:"object"`
		Model  string `json:"model"`
		Data   []struct {
			Index     int       `json:"index"`
			Embedding []float32 `json:"embedding"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&oaiResp); err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if oaiResp.Model != "arctic" || len(oaiResp.Data) != 1 || len(oaiResp.Data[0].Embedding) != 8 {
		t.Fatalf("unexpected OpenAI response: %+v", oaiResp)
	}

	// 3. OpenAI POST /v1/embeddings with static model + Matryoshka dimensions=16 + encoding_format=base64.
	resp, err = http.Post(ts.URL+"/v1/embeddings", "application/json", bytes.NewBufferString(`{"model":"potion","input":["hello world","quick fox"],"dimensions":16,"encoding_format":"base64"}`))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/embeddings base64 status=%v err=%v", resp, err)
	}
	var b64Resp struct {
		Data []struct {
			Embedding string `json:"embedding"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&b64Resp); err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if len(b64Resp.Data) != 2 {
		t.Fatalf("expected 2 base64 vectors, got %d", len(b64Resp.Data))
	}
	rawBytes, err := base64.StdEncoding.DecodeString(b64Resp.Data[0].Embedding)
	if err != nil || len(rawBytes) != 16*4 {
		t.Fatalf("decoded base64 len=%d err=%v, want 64 bytes", len(rawBytes), err)
	}
	decoded0 := math.Float32frombits(binary.LittleEndian.Uint32(rawBytes[0:4]))
	if math.IsNaN(float64(decoded0)) {
		t.Fatal("decoded base64 float32 is NaN")
	}

	// 4. Ollama POST /api/embed.
	resp, err = http.Post(ts.URL+"/api/embed", "application/json", bytes.NewBufferString(`{"model":"arctic","input":["alpha","beta gamma"]}`))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /api/embed status=%v err=%v", resp, err)
	}
	var ollamaResp struct {
		Model         string      `json:"model"`
		Embeddings    [][]float32 `json:"embeddings"`
		TotalDuration int64       `json:"total_duration"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&ollamaResp); err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if ollamaResp.Model != "arctic" || len(ollamaResp.Embeddings) != 2 || len(ollamaResp.Embeddings[0]) != 8 {
		t.Fatalf("unexpected /api/embed response: %+v", ollamaResp)
	}

	// 5. Concurrent batch coalescing under -race.
	var wg sync.WaitGroup
	for i := 0; i < 12; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			payload := `{"model":"arctic","input":["alpha","beta"]}`
			r, err := http.Post(ts.URL+"/v1/embeddings", "application/json", bytes.NewBufferString(payload))
			if err != nil {
				t.Errorf("concurrent req %d: %v", idx, err)
				return
			}
			r.Body.Close()
			if r.StatusCode != http.StatusOK {
				t.Errorf("concurrent req %d status=%d", idx, r.StatusCode)
			}
		}(i)
	}
	wg.Wait()

	// 6. Error handling (unknown model -> 404, invalid input -> 400).
	resp, _ = http.Post(ts.URL+"/v1/embeddings", "application/json", bytes.NewBufferString(`{"model":"missing","input":"hi"}`))
	resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("missing model status = %d, want 404", resp.StatusCode)
	}
	resp, _ = http.Post(ts.URL+"/v1/embeddings", "application/json", bytes.NewBufferString(`{"model":"arctic","input":123}`))
	resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("bad input status = %d, want 400", resp.StatusCode)
	}
}

func loadSyntheticTestLMPackage(t *testing.T, modelName string) *PretrainedLMPackage {
	t.Helper()
	srcDir, _ := createSyntheticHFModelDir(t, "qwen2", true, false, false)
	mllPath := filepath.Join(t.TempDir(), "coder-test.mll")
	if _, err := ImportPretrainedLMFromDir(PretrainedLMImportOptions{
		SourceDir:    srcDir,
		OutPath:      mllPath,
		ModelName:    modelName,
		WeightFormat: WeightFormatF32,
		GroupSize:    16,
	}); err != nil {
		t.Fatalf("ImportPretrainedLMFromDir: %v", err)
	}
	pkg, err := LoadPretrainedLMPackage(mllPath)
	if err != nil {
		t.Fatalf("LoadPretrainedLMPackage: %v", err)
	}
	return pkg
}

func TestEmbedServerBackendNameNonBlocking(t *testing.T) {
	pkg := loadSyntheticTestLMPackage(t, "eos/backend-name-test")
	srv, err := NewEmbedServer(context.Background(), EmbedServerConfig{LMs: map[string]*PretrainedLMPackage{"lm": pkg}})
	if err != nil {
		t.Fatal(err)
	}
	defer srv.Close()

	slot := srv.lms["lm"]
	slot.mu.Lock()
	defer slot.mu.Unlock()
	done := make(chan string, 1)
	go func() { done <- slot.backendName() }()
	select {
	case got := <-done:
		if got != slot.cachedBackendName {
			t.Fatalf("backendName() = %q, want cached %q", got, slot.cachedBackendName)
		}
	case <-time.After(time.Second):
		t.Fatal("backendName() blocked while slot mutex was held")
	}
}

func TestEmbedServerUnifiedWithCausalLM(t *testing.T) {
	ctx := context.Background()

	se, _ := buildTestStaticEmbedderFixture(t, 64, 32, 32, "q8", true, true)
	staticPath := filepath.Join(t.TempDir(), "potion-test.mll")
	if err := se.WriteFile(staticPath); err != nil {
		t.Fatal(err)
	}
	staticEmb, err := OpenEmbedder(ctx, staticPath)
	if err != nil {
		t.Fatal(err)
	}

	lmPkg := loadSyntheticTestLMPackage(t, "eos/coder-tiny")
	// Bias LMHead row for '}' strongly positive so greedy decode emits '}' cleanly on FIM Go completion.
	if closeBraceID, ok := lmPkg.Tokenizer.TokenID("}"); ok && lmPkg.Model.LMHead != nil && len(lmPkg.Model.LMHead.F32) > 0 {
		cols := lmPkg.Model.LMHead.Cols
		for c := 0; c < cols; c++ {
			lmPkg.Model.LMHead.F32[int(closeBraceID)*cols+c] = 100.0
		}
		for i := range lmPkg.Model.Norm {
			lmPkg.Model.Norm[i] = 1.0
		}
		if len(lmPkg.Model.EmbedTokens.F32) > 0 {
			for i := range lmPkg.Model.EmbedTokens.F32 {
				lmPkg.Model.EmbedTokens.F32[i] = 1.0
			}
		}
	}

	srv, err := NewEmbedServer(ctx, EmbedServerConfig{
		Models: map[string]Embedder{
			"potion": staticEmb,
		},
		LMs: map[string]*PretrainedLMPackage{
			"coder": lmPkg,
		},
		DefaultModel: "potion",
		MaxBatchSize: 8,
		Warmup:       true,
	})
	if err != nil {
		t.Fatalf("NewEmbedServer: %v", err)
	}
	defer srv.Close()

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	// 1. /healthz lists both models and lms.
	resp, err := http.Get(ts.URL + "/healthz")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("/healthz status=%v err=%v", resp, err)
	}
	var healthPayload struct {
		Status string   `json:"status"`
		Models []string `json:"models"`
		LMs    []string `json:"lms"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&healthPayload); err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if healthPayload.Status != "ok" || len(healthPayload.Models) != 1 || len(healthPayload.LMs) != 1 || healthPayload.LMs[0] != "coder" {
		t.Fatalf("unexpected /healthz payload: %+v", healthPayload)
	}

	// 2. /v1/models lists both embedders and LMs.
	resp, err = http.Get(ts.URL + "/v1/models")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("/v1/models status=%v err=%v", resp, err)
	}
	var modelsPayload struct {
		Object string `json:"object"`
		Data   []struct {
			ID   string `json:"id"`
			Kind string `json:"kind"`
		} `json:"data"`
		Models []string `json:"models"`
		LMs    []string `json:"lms"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&modelsPayload); err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if modelsPayload.Object != "list" || len(modelsPayload.Data) != 2 || len(modelsPayload.Models) != 1 || len(modelsPayload.LMs) != 1 {
		t.Fatalf("unexpected /v1/models payload: %+v", modelsPayload)
	}

	// 3. /v1/info reports detailed LM config & active_backend.
	resp, err = http.Get(ts.URL + "/v1/info")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("/v1/info status=%v err=%v", resp, err)
	}
	var infoPayload struct {
		Models []map[string]any `json:"models"`
		LMs    []struct {
			Alias             string `json:"alias"`
			VocabSize         int    `json:"vocab_size"`
			HiddenSize        int    `json:"hidden_size"`
			NumHiddenLayers   int    `json:"num_hidden_layers"`
			LogicalLayers     int    `json:"logical_layers"`
			LoopPasses        int    `json:"loop_passes"`
			SlidingWindowSize int    `json:"sliding_window_size"`
			ActiveBackend     string `json:"active_backend"`
		} `json:"lms"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&infoPayload); err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if len(infoPayload.Models) != 1 || len(infoPayload.LMs) != 1 {
		t.Fatalf("unexpected /v1/info counts: models=%d lms=%d", len(infoPayload.Models), len(infoPayload.LMs))
	}
	lmInfo := infoPayload.LMs[0]
	if lmInfo.Alias != "coder" || lmInfo.VocabSize != lmPkg.Config.VocabSize || lmInfo.HiddenSize != 64 || lmInfo.NumHiddenLayers != 2 || lmInfo.LogicalLayers < 2 || lmInfo.ActiveBackend == "" {
		t.Fatalf("unexpected LM /v1/info entry: %+v", lmInfo)
	}

	// 4. /v1/embeddings still works alongside LM serving.
	resp, err = http.Post(ts.URL+"/v1/embeddings", "application/json", bytes.NewBufferString(`{"model":"potion","input":"hello"}`))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/embeddings status=%v err=%v", resp, err)
	}
	resp.Body.Close()

	// 5. POST /v1/completions with FIM suffix + lang: "go" + AST lookahead.
	cmplReq := `{
		"model": "coder",
		"prompt": "package main\n\nfunc add(x int) int {\n\treturn x\n",
		"suffix": "\nfunc other() {}\n",
		"max_tokens": 6,
		"temperature": 0,
		"lang": "go",
		"ast_lookahead": 4,
		"stop_on_valid_middle": true,
		"kv_mode": "dense"
	}`
	resp, err = http.Post(ts.URL+"/v1/completions", "application/json", bytes.NewBufferString(cmplReq))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/completions status=%v err=%v", resp, err)
	}
	if resp.Header.Get("X-Eos-Backend") == "" || resp.Header.Get("X-Eos-Latency-Ms") == "" || resp.Header.Get("X-Eos-Tokens-Per-Sec") == "" {
		t.Fatalf("missing Eos headers on /v1/completions: %v", resp.Header)
	}
	if resp.Header.Get("X-Eos-Ast-Valid") != "true" {
		t.Fatalf("X-Eos-Ast-Valid = %q, want true", resp.Header.Get("X-Eos-Ast-Valid"))
	}
	var cmplResp struct {
		Object  string `json:"object"`
		Model   string `json:"model"`
		Choices []struct {
			Text         string `json:"text"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Usage struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
			TotalTokens      int `json:"total_tokens"`
		} `json:"usage"`
		StopReason string `json:"stop_reason"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&cmplResp); err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if cmplResp.Object != "text_completion" || cmplResp.Model != "coder" || len(cmplResp.Choices) != 1 || cmplResp.Choices[0].Text == "" {
		t.Fatalf("unexpected /v1/completions response: %+v", cmplResp)
	}
	if cmplResp.Usage.PromptTokens == 0 || cmplResp.Usage.CompletionTokens == 0 {
		t.Fatalf("expected non-zero token usage, got %+v", cmplResp.Usage)
	}

	// 6. POST /v1/chat/completions (stream: false).
	chatReq := `{
		"model": "coder",
		"messages": [
			{"role": "system", "content": "You write Go."},
			{"role": "user", "content": "Return 1"}
		],
		"max_tokens": 4,
		"temperature": 0,
		"seed": 7,
		"stream": false
	}`
	resp, err = http.Post(ts.URL+"/v1/chat/completions", "application/json", bytes.NewBufferString(chatReq))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/chat/completions status=%v err=%v", resp, err)
	}
	if resp.Header.Get("X-Eos-Backend") == "" || resp.Header.Get("X-Eos-Latency-Ms") == "" {
		t.Fatalf("missing Eos headers on /v1/chat/completions: %v", resp.Header)
	}
	var chatResp struct {
		Object  string `json:"object"`
		Model   string `json:"model"`
		Choices []struct {
			Message struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&chatResp); err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if chatResp.Object != "chat.completion" || len(chatResp.Choices) != 1 || chatResp.Choices[0].Message.Role != "assistant" || chatResp.Choices[0].Message.Content == "" {
		t.Fatalf("unexpected /v1/chat/completions response: %+v", chatResp)
	}

	// 7. POST /v1/chat/completions (stream: true SSE).
	chatStreamReq := `{
		"model": "coder",
		"messages": [
			{"role": "system", "content": "You write Go."},
			{"role": "user", "content": "Return 1"}
		],
		"max_tokens": 4,
		"temperature": 0,
		"seed": 7,
		"stream": true
	}`
	resp, err = http.Post(ts.URL+"/v1/chat/completions", "application/json", bytes.NewBufferString(chatStreamReq))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/chat/completions stream status=%v err=%v", resp, err)
	}
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("stream Content-Type = %q, want text/event-stream", ct)
	}
	var streamed strings.Builder
	sawDone := false
	sawFinish := false
	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		payload := strings.TrimPrefix(line, "data: ")
		if payload == "[DONE]" {
			sawDone = true
			break
		}
		var chunk struct {
			Object  string `json:"object"`
			Choices []struct {
				Delta struct {
					Role    string `json:"role"`
					Content string `json:"content"`
				} `json:"delta"`
				FinishReason *string `json:"finish_reason"`
			} `json:"choices"`
		}
		if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
			t.Fatalf("invalid SSE chunk %q: %v", payload, err)
		}
		if chunk.Object != "chat.completion.chunk" || len(chunk.Choices) != 1 {
			t.Fatalf("unexpected SSE chunk: %+v", chunk)
		}
		streamed.WriteString(chunk.Choices[0].Delta.Content)
		if chunk.Choices[0].FinishReason != nil {
			sawFinish = true
		}
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("SSE scanner error: %v", err)
	}
	resp.Body.Close()
	if !sawDone || !sawFinish {
		t.Fatalf("expected SSE finish chunk and [DONE]; sawFinish=%v sawDone=%v", sawFinish, sawDone)
	}
	if streamed.String() != chatResp.Choices[0].Message.Content {
		t.Fatalf("streamed content %q != non-streaming content %q", streamed.String(), chatResp.Choices[0].Message.Content)
	}

	// 8. Concurrent completions + chat + embeddings under -race.
	var wg sync.WaitGroup
	for i := 0; i < 6; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			r, err := http.Post(ts.URL+"/v1/completions", "application/json", bytes.NewBufferString(`{"model":"coder","prompt":"func a()","max_tokens":2}`))
			if err != nil {
				t.Errorf("concurrent completion %d: %v", idx, err)
				return
			}
			r.Body.Close()
			if r.StatusCode != http.StatusOK {
				t.Errorf("concurrent completion %d status=%d", idx, r.StatusCode)
			}
		}(i)
	}
	wg.Wait()
}

func TestEmbedServerLMOnlyAndDuplicateAliasGuard(t *testing.T) {
	ctx := context.Background()

	// 1. Duplicate alias across Models and LMs must fail cleanly.
	se, _ := buildTestStaticEmbedderFixture(t, 64, 32, 32, "q8", true, true)
	staticPath := filepath.Join(t.TempDir(), "dup.mll")
	if err := se.WriteFile(staticPath); err != nil {
		t.Fatal(err)
	}
	staticEmb, err := OpenEmbedder(ctx, staticPath)
	if err != nil {
		t.Fatal(err)
	}
	defer staticEmb.Close()

	lmPkg := loadSyntheticTestLMPackage(t, "eos/coder-tiny")
	if _, err := NewEmbedServer(ctx, EmbedServerConfig{
		Models: map[string]Embedder{"shared": staticEmb},
		LMs:    map[string]*PretrainedLMPackage{"shared": lmPkg},
	}); err == nil || !strings.Contains(err.Error(), "duplicate") {
		lmPkg.Model.Close()
		t.Fatalf("expected duplicate alias error, got %v", err)
	}

	// 2. Starting EmbedServer with ONLY LMs (Models empty) succeeds and serves default LM.
	srv, err := NewEmbedServer(ctx, EmbedServerConfig{
		LMs: map[string]*PretrainedLMPackage{"only-lm": lmPkg},
	})
	if err != nil {
		lmPkg.Model.Close()
		t.Fatalf("NewEmbedServer(LM-only): %v", err)
	}
	defer srv.Close()

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp, err := http.Post(ts.URL+"/v1/completions", "application/json", bytes.NewBufferString(`{"prompt":"func main()","max_tokens":2}`))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("LM-only /v1/completions status=%v err=%v", resp, err)
	}
	resp.Body.Close()

	// Embeddings endpoint returns 404 when no embedders are loaded.
	resp, err = http.Post(ts.URL+"/v1/embeddings", "application/json", bytes.NewBufferString(`{"input":"hi"}`))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("LM-only /v1/embeddings status=%d, want 404", resp.StatusCode)
	}
}
