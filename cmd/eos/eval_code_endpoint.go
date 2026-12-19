package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"

	eosruntime "m31labs.dev/eos/runtime"
)

const evalCodeEndpointRequestTimeout = 2 * time.Minute

type evalCodeEndpointClient struct {
	client    *http.Client
	url       *url.URL
	model     string
	api       string
	tokenizer *eosruntime.HFBPETokenizer
}

func evalCodeEndpointNewClient(endpoint, model, api string, tok *eosruntime.HFBPETokenizer) (*evalCodeEndpointClient, error) {
	api = strings.ToLower(strings.TrimSpace(api))
	if api != "completions" && api != "chat" {
		return nil, fmt.Errorf("invalid --endpoint-api %q: want completions or chat", api)
	}
	model = strings.TrimSpace(model)
	if model == "" {
		return nil, fmt.Errorf("--endpoint-model is required with --endpoint")
	}
	endpointURL, err := evalCodeEndpointURL(endpoint, api)
	if err != nil {
		return nil, err
	}
	if tok == nil {
		return nil, fmt.Errorf("--tokenizer is required with --endpoint")
	}
	return &evalCodeEndpointClient{
		client:    &http.Client{Timeout: evalCodeEndpointRequestTimeout},
		url:       endpointURL,
		model:     model,
		api:       api,
		tokenizer: tok,
	}, nil
}

func evalCodeEndpointURL(raw, api string) (*url.URL, error) {
	endpointURL, err := url.Parse(strings.TrimSpace(raw))
	if err != nil || endpointURL.Scheme == "" || endpointURL.Host == "" {
		return nil, fmt.Errorf("invalid --endpoint URL %q: want an absolute http(s) URL", raw)
	}
	if endpointURL.Scheme != "http" && endpointURL.Scheme != "https" {
		return nil, fmt.Errorf("invalid --endpoint URL scheme %q: want http or https", endpointURL.Scheme)
	}
	if endpointURL.User != nil || endpointURL.Fragment != "" {
		return nil, fmt.Errorf("invalid --endpoint URL %q: user info and fragments are not supported", raw)
	}

	path := strings.TrimRight(endpointURL.Path, "/")
	route := "/completions"
	if api == "chat" {
		route = "/chat/completions"
	}
	expected := "/v1" + route
	other := "/v1/chat/completions"
	if api == "chat" {
		other = "/v1/completions"
	}
	switch {
	case strings.HasSuffix(path, expected):
		// The caller supplied the full API path.
	case strings.HasSuffix(path, other):
		return nil, fmt.Errorf("--endpoint-api %q conflicts with endpoint path %q", api, path)
	case strings.HasSuffix(path, "/v1"):
		path += route
	default:
		path += expected
	}
	endpointURL.Path = path
	return endpointURL, nil
}

func (c *evalCodeEndpointClient) generate(ctx context.Context, prompt string, maxTokens int) (string, error) {
	if c == nil || c.client == nil || c.url == nil {
		return "", fmt.Errorf("endpoint HTTP client is not configured")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if maxTokens <= 0 {
		return "", fmt.Errorf("endpoint generation token limit must be positive")
	}

	stops := evalCodeEndpointStops(c.tokenizer, prompt)
	var payload []byte
	var err error
	if c.api == "chat" {
		request := struct {
			Model    string `json:"model"`
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
			MaxTokens   int      `json:"max_tokens"`
			Temperature float64  `json:"temperature"`
			Stop        []string `json:"stop,omitempty"`
			Stream      bool     `json:"stream"`
		}{Model: c.model, MaxTokens: maxTokens, Temperature: 0, Stop: stops, Stream: false}
		request.Messages = append(request.Messages, struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		}{Role: "user", Content: prompt})
		payload, err = json.Marshal(request)
	} else {
		request := struct {
			Model       string   `json:"model"`
			Prompt      string   `json:"prompt"`
			MaxTokens   int      `json:"max_tokens"`
			Temperature float64  `json:"temperature"`
			Stop        []string `json:"stop,omitempty"`
			Stream      bool     `json:"stream"`
		}{Model: c.model, Prompt: prompt, MaxTokens: maxTokens, Temperature: 0, Stop: stops, Stream: false}
		payload, err = json.Marshal(request)
	}
	if err != nil {
		return "", fmt.Errorf("encode endpoint request: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.url.String(), bytes.NewReader(payload))
	if err != nil {
		return "", fmt.Errorf("create endpoint request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")
	resp, err := c.client.Do(req)
	if err != nil {
		return "", fmt.Errorf("request code generation endpoint %q: %w", c.url.String(), err)
	}
	defer resp.Body.Close()

	body, readErr := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		message := strings.TrimSpace(string(body))
		if len(message) > 1024 {
			message = message[:1024] + "..."
		}
		if message == "" {
			message = resp.Status
		}
		return "", fmt.Errorf("code generation endpoint returned HTTP %d: %s", resp.StatusCode, message)
	}
	if readErr != nil {
		return "", fmt.Errorf("read code generation endpoint response: %w", readErr)
	}

	if c.api == "chat" {
		var response struct {
			Choices []struct {
				Message struct {
					Content string `json:"content"`
				} `json:"message"`
			} `json:"choices"`
		}
		if err := json.Unmarshal(body, &response); err != nil {
			return "", fmt.Errorf("decode chat-completions response: %w", err)
		}
		if len(response.Choices) == 0 {
			return "", fmt.Errorf("chat-completions response has no choices")
		}
		return evalCodeEndpointTrimStop(response.Choices[0].Message.Content, stops), nil
	}
	var response struct {
		Choices []struct {
			Text string `json:"text"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(body, &response); err != nil {
		return "", fmt.Errorf("decode completions response: %w", err)
	}
	if len(response.Choices) == 0 {
		return "", fmt.Errorf("completions response has no choices")
	}
	return evalCodeEndpointTrimStop(response.Choices[0].Text, stops), nil
}

func evalCodeEndpointTrimStop(text string, stops []string) string {
	bestIndex := -1
	for _, stop := range stops {
		if stop == "" {
			continue
		}
		if index := strings.Index(text, stop); index >= 0 && (bestIndex < 0 || index < bestIndex) {
			bestIndex = index
		}
	}
	if bestIndex >= 0 {
		return text[:bestIndex]
	}
	return text
}

func evalCodeEndpointStops(tok *eosruntime.HFBPETokenizer, prompt string) []string {
	if tok == nil {
		return nil
	}
	ids := tok.Encode(prompt)
	if len(ids) == 0 && prompt != "" {
		ids = make([]int32, len(prompt))
		for i := range prompt {
			ids[i] = int32(prompt[i])
		}
	}
	suffix := evalCodeEndpointInfillSuffix(tok, ids)
	if suffix == nil {
		return nil
	}
	stops := make([]string, 0, 8)
	for _, marker := range []string{"<|file_sep|>", "<|file_separator|>", "<|fim_pad|>", "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|repo_name|>"} {
		if _, ok := tok.TokenID(marker); ok {
			stops = append(stops, marker)
		}
	}
	if len(suffix) > 0 && len(suffix) <= 128 {
		text := tok.DecodeWithOptions(suffix, false)
		if strings.HasSuffix(text, "\n") && len(strings.Fields(text)) >= 2 {
			stops = append(stops, text)
		}
	}
	return stops
}

func evalCodeEndpointInfillSuffix(tok *eosruntime.HFBPETokenizer, ids []int32) []int32 {
	if tok == nil || len(ids) < 3 {
		return nil
	}
	middle, ok := tok.TokenID("<|fim_middle|>")
	if !ok || ids[len(ids)-1] != middle {
		return nil
	}
	prefix, hasPrefix := tok.TokenID("<|fim_prefix|>")
	suffix, hasSuffix := tok.TokenID("<|fim_suffix|>")
	if !hasPrefix || !hasSuffix {
		return nil
	}
	seenPrefix := false
	for i, id := range ids[:len(ids)-1] {
		if id == prefix {
			seenPrefix = true
		}
		if id == suffix && seenPrefix {
			return ids[i+1 : len(ids)-1]
		}
	}
	return nil
}

func evalCodeEndpointRun(endpoint, model, api, tokenizerPath string, opts eosruntime.LoopedCodeBenchOptions, jsonOut bool) error {
	tok, err := eosruntime.LoadHFBPETokenizerFromFile(strings.TrimSpace(tokenizerPath))
	if err != nil {
		return fmt.Errorf("load --tokenizer %q: %w", tokenizerPath, err)
	}
	client, err := evalCodeEndpointNewClient(endpoint, model, api, tok)
	if err != nil {
		return err
	}
	report, execReport, err := eosruntime.RunCodeBenchWithTextGenerator(context.Background(), tok, opts, model, client.generate)
	if err != nil {
		return err
	}
	if jsonOut {
		return writeJSON(os.Stdout, struct {
			eosruntime.CodeBenchReport
			ExecReport *eosruntime.CodeExecReport `json:"exec_report,omitempty"`
		}{report, execReport})
	}
	fmt.Printf("eval-code endpoint model=%s backend=%s tasks=%d ref_nll=unavailable ast_base=%.3f ast_guided=%.3f pat_base=%.3f pat_guided=%.3f tps=%.1f\n",
		report.ModelName, report.Backend, report.TasksEvaluated,
		report.ASTValidRateBaseline, report.ASTValidRateGuided,
		report.PatternPassRateBaseline, report.PatternPassRateGuided, report.TokensPerSec)
	if execReport != nil {
		fmt.Printf("  exec tasks=%d compile=%.3f pass@1=%.3f delta=%+.3f tok/s=%.1f ttft_ms=%.1f\n",
			execReport.TasksEvaluated, execReport.CompileRate, execReport.PassAt1,
			execReport.DeltaPassAt1, execReport.AvgTokS, execReport.AvgTTFTMS)
		if strings.TrimSpace(opts.BaseReportPath) != "" {
			fmt.Printf("  base_report=%s delta_pass@1=%+.3f\n", strings.TrimSpace(opts.BaseReportPath), execReport.DeltaPassAt1)
		}
	}
	return nil
}
