package endpointrlvr

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"

	eos "m31labs.dev/eos/runtime"
)

// Config configures independent OpenAI-compatible completion requests for RLVR collection.
type Config struct {
	BaseURL        string
	API            string
	Model          string
	Samples        int
	Temperature    float64
	TopP           float64
	MaxTokens      int
	GreedyAnchor   bool
	MinReward      float64
	Seed           int64
	Concurrency    int
	RequestTimeout time.Duration
}

// Report summarizes endpoint RLVR sampling, verification, and throughput.
type Report struct {
	Tasks            int     `json:"tasks"`
	Samples          int     `json:"samples"`
	Passes           int     `json:"passes"`
	K                int     `json:"k"`
	GreedyPassRate   float64 `json:"greedy_pass_rate"`
	PassAtK          float64 `json:"pass_at_k"`
	CompletionTokens int     `json:"completion_tokens"`
	WallSeconds      float64 `json:"wall_seconds"`
	TokensPerSecond  float64 `json:"tokens_per_second"`
	KeptRecords      int     `json:"kept_records"`
	OutCorpusPath    string  `json:"out_corpus_path,omitempty"`
}

// Collect requests one completion per sample, verifies every result, and returns
// ReST-EM records in task-then-sample order.
func Collect(ctx context.Context, cfg Config, tasks []eos.MoERLVRTask, verifier eos.ExecutionVerifier) (Report, []eos.MoERLVRRecord, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if len(tasks) == 0 {
		return Report{}, nil, fmt.Errorf("no RLVR tasks provided")
	}
	for _, task := range tasks {
		if strings.TrimSpace(task.Prompt) == "" {
			return Report{}, nil, fmt.Errorf("task %q has an empty prompt", task.ID)
		}
	}

	cfg.BaseURL = strings.TrimSpace(cfg.BaseURL)
	if cfg.BaseURL == "" {
		return Report{}, nil, fmt.Errorf("empty endpoint base URL")
	}
	cfg.Model = strings.TrimSpace(cfg.Model)
	if cfg.Model == "" {
		return Report{}, nil, fmt.Errorf("empty endpoint model")
	}
	cfg.API = strings.ToLower(strings.TrimSpace(cfg.API))
	if cfg.API == "" {
		cfg.API = "completions"
	}
	apiPath := "completions"
	switch cfg.API {
	case "completions":
	case "chat":
		apiPath = "chat/completions"
	default:
		return Report{}, nil, fmt.Errorf("unsupported endpoint API %q: want completions or chat", cfg.API)
	}
	endpoint, err := rlvrEndpointURL(cfg.BaseURL, apiPath)
	if err != nil {
		return Report{}, nil, err
	}

	if cfg.Samples < 0 {
		return Report{}, nil, fmt.Errorf("invalid sample count %d", cfg.Samples)
	}
	if cfg.Samples == 0 {
		cfg.Samples = 4
	}
	if cfg.MaxTokens < 0 {
		return Report{}, nil, fmt.Errorf("invalid max token count %d", cfg.MaxTokens)
	}
	if cfg.MaxTokens == 0 {
		cfg.MaxTokens = 256
	}
	if math.IsNaN(cfg.Temperature) || math.IsInf(cfg.Temperature, 0) || cfg.Temperature < 0 {
		return Report{}, nil, fmt.Errorf("invalid temperature %v", cfg.Temperature)
	}
	if cfg.TopP == 0 {
		cfg.TopP = 0.95
	}
	if math.IsNaN(cfg.TopP) || math.IsInf(cfg.TopP, 0) || cfg.TopP < 0 || cfg.TopP > 1 {
		return Report{}, nil, fmt.Errorf("invalid top-p %v", cfg.TopP)
	}
	if cfg.MinReward <= 0 {
		cfg.MinReward = 0.95
	}
	if math.IsNaN(cfg.MinReward) || math.IsInf(cfg.MinReward, 0) {
		return Report{}, nil, fmt.Errorf("invalid minimum reward %v", cfg.MinReward)
	}
	if cfg.Concurrency < 0 {
		return Report{}, nil, fmt.Errorf("invalid concurrency %d", cfg.Concurrency)
	}
	if cfg.Concurrency == 0 {
		cfg.Concurrency = 1
	}
	if cfg.RequestTimeout < 0 {
		return Report{}, nil, fmt.Errorf("invalid per-request timeout %s", cfg.RequestTimeout)
	}
	if cfg.RequestTimeout == 0 {
		cfg.RequestTimeout = 2 * time.Minute
	}
	if cfg.Samples > int(^uint(0)>>1)/len(tasks) {
		return Report{}, nil, fmt.Errorf("too many RLVR samples")
	}
	if verifier == nil {
		verifier = eos.SubprocessExecutionVerifier{}
	}

	type sampleResult struct {
		completion  string
		tokens      int
		reward      float64
		passed      bool
		diagnostics string
	}
	totalSamples := len(tasks) * cfg.Samples
	if cfg.Concurrency > totalSamples {
		cfg.Concurrency = totalSamples
	}
	results := make([]sampleResult, totalSamples)
	client := &http.Client{Timeout: cfg.RequestTimeout}
	started := time.Now()
	workCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	type sampleJob struct {
		taskIndex   int
		sampleIndex int
		slot        int
	}
	jobs := make(chan sampleJob)
	var workers sync.WaitGroup
	var firstError error
	var errorOnce sync.Once
	fail := func(err error) {
		errorOnce.Do(func() {
			firstError = err
			cancel()
		})
	}

	workers.Add(cfg.Concurrency)
	for worker := 0; worker < cfg.Concurrency; worker++ {
		go func() {
			defer workers.Done()
			for {
				select {
				case <-workCtx.Done():
					return
				case job, ok := <-jobs:
					if !ok {
						return
					}
					if workCtx.Err() != nil {
						return
					}

					task := tasks[job.taskIndex]
					temperature := cfg.Temperature
					if cfg.GreedyAnchor && job.sampleIndex == 0 {
						temperature = 0
					}
					seed := cfg.Seed + int64(job.sampleIndex)
					completion, tokens, requestErr := rlvrEndpointCompletion(workCtx, client, endpoint, cfg, task, temperature, seed)
					if requestErr != nil {
						if ctx.Err() == nil {
							fail(fmt.Errorf("endpoint task %q sample %d: %w", task.ID, job.sampleIndex, requestErr))
						}
						return
					}

					candidate := eos.AssembleRLVRCandidate(task, completion)
					execTask := eos.ExecutionTask{
						Language:       task.Language,
						Prompt:         task.Prompt,
						TestCode:       task.TestCode,
						Stdin:          task.Stdin,
						ExpectedStdout: task.ExpectedStdout,
					}
					execResult, verifyErr := verifier.Verify(workCtx, execTask, candidate)
					reward := eos.ComputeRLVRReward(execResult, strings.TrimSpace(completion) != "", verifyErr == nil)
					passed := verifyErr == nil && execResult.CompileOK && execResult.RegressionOK && (execResult.TestsTotal == 0 || execResult.TestsPassed == execResult.TestsTotal)
					diagnostics := execResult.Diagnostics
					if verifyErr != nil && diagnostics == "" {
						diagnostics = verifyErr.Error()
					}
					results[job.slot] = sampleResult{
						completion:  completion,
						tokens:      tokens,
						reward:      reward,
						passed:      passed,
						diagnostics: diagnostics,
					}
				}
			}
		}()
	}

dispatch:
	for taskIndex := range tasks {
		for sampleIndex := 0; sampleIndex < cfg.Samples; sampleIndex++ {
			if workCtx.Err() != nil {
				break dispatch
			}
			job := sampleJob{
				taskIndex:   taskIndex,
				sampleIndex: sampleIndex,
				slot:        taskIndex*cfg.Samples + sampleIndex,
			}
			select {
			case jobs <- job:
			case <-workCtx.Done():
				break dispatch
			}
		}
	}
	close(jobs)
	workers.Wait()

	if firstError != nil {
		return Report{}, nil, firstError
	}
	if err := ctx.Err(); err != nil {
		return Report{}, nil, err
	}

	report := Report{
		Tasks:   len(tasks),
		Samples: totalSamples,
		K:       cfg.Samples,
	}
	kept := make([]eos.MoERLVRRecord, 0, totalSamples)
	var greedyPassed int
	var passAtKTotal float64
	for taskIndex, task := range tasks {
		passedForTask := 0
		for sampleIndex := 0; sampleIndex < cfg.Samples; sampleIndex++ {
			result := results[taskIndex*cfg.Samples+sampleIndex]
			report.CompletionTokens += result.tokens
			if result.passed {
				report.Passes++
				passedForTask++
			}
			if cfg.GreedyAnchor && sampleIndex == 0 && result.passed {
				greedyPassed++
			}
			if result.passed && result.reward >= cfg.MinReward {
				kept = append(kept, eos.MoERLVRRecord{
					TaskID:      task.ID,
					Prompt:      task.Prompt,
					Completion:  result.completion,
					Weight:      float32(result.reward),
					Reward:      result.reward,
					Passed:      true,
					Diagnostics: result.diagnostics,
				})
			}
		}
		passAtKTotal += rlvrEndpointPassAtK(cfg.Samples, passedForTask, cfg.Samples)
	}
	report.KeptRecords = len(kept)
	if cfg.GreedyAnchor {
		report.GreedyPassRate = float64(greedyPassed) / float64(len(tasks))
	}
	report.PassAtK = passAtKTotal / float64(len(tasks))
	report.WallSeconds = time.Since(started).Seconds()
	if report.WallSeconds > 0 {
		report.TokensPerSecond = float64(report.CompletionTokens) / report.WallSeconds
	}
	return report, kept, nil
}

type rlvrEndpointMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type rlvrEndpointRequest struct {
	Model       string                `json:"model"`
	Prompt      string                `json:"prompt,omitempty"`
	Messages    []rlvrEndpointMessage `json:"messages,omitempty"`
	Temperature float64               `json:"temperature"`
	TopP        float64               `json:"top_p"`
	MaxTokens   int                   `json:"max_tokens"`
	Seed        int64                 `json:"seed"`
	Stop        []string              `json:"stop,omitempty"`
}

type rlvrEndpointResponse struct {
	Choices []struct {
		Text    string `json:"text"`
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
	Usage struct {
		CompletionTokens int `json:"completion_tokens"`
	} `json:"usage"`
}

func rlvrEndpointURL(baseURL, apiPath string) (string, error) {
	parsed, err := url.Parse(baseURL)
	if err != nil {
		return "", fmt.Errorf("parse endpoint base URL: %w", err)
	}
	if (parsed.Scheme != "http" && parsed.Scheme != "https") || parsed.Host == "" {
		return "", fmt.Errorf("endpoint base URL %q must be an http(s) URL", baseURL)
	}
	if parsed.RawQuery != "" || parsed.Fragment != "" {
		return "", fmt.Errorf("endpoint base URL must not include a query or fragment")
	}
	path := strings.TrimRight(parsed.Path, "/")
	if path == "" {
		path = "/v1"
	} else if path != "/v1" && !strings.HasSuffix(path, "/v1") {
		path += "/v1"
	}
	parsed.Path = path + "/" + apiPath
	parsed.RawPath = ""
	return parsed.String(), nil
}

func rlvrEndpointCompletion(ctx context.Context, client *http.Client, endpoint string, cfg Config, task eos.MoERLVRTask, temperature float64, seed int64) (string, int, error) {
	requestBody := rlvrEndpointRequest{
		Model:       cfg.Model,
		Temperature: temperature,
		TopP:        cfg.TopP,
		MaxTokens:   cfg.MaxTokens,
		Seed:        seed,
		Stop:        task.StopStrings,
	}
	if cfg.API == "chat" {
		requestBody.Messages = []rlvrEndpointMessage{{Role: "user", Content: task.Prompt}}
	} else {
		requestBody.Prompt = task.Prompt
	}
	body, err := json.Marshal(requestBody)
	if err != nil {
		return "", 0, fmt.Errorf("marshal endpoint request: %w", err)
	}

	requestCtx, cancel := context.WithTimeout(ctx, cfg.RequestTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(requestCtx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return "", 0, fmt.Errorf("create endpoint request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		return "", 0, fmt.Errorf("send endpoint request: %w", err)
	}
	defer resp.Body.Close()

	const maxResponseBytes = 16 << 20
	payload, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes+1))
	if err != nil {
		return "", 0, fmt.Errorf("read endpoint response: %w", err)
	}
	if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		if len(payload) > maxResponseBytes {
			payload = payload[:maxResponseBytes]
		}
		return "", 0, fmt.Errorf("endpoint returned HTTP %s: %s", resp.Status, strings.TrimSpace(string(payload)))
	}
	if len(payload) > maxResponseBytes {
		return "", 0, fmt.Errorf("endpoint response exceeds %d bytes", maxResponseBytes)
	}
	var response rlvrEndpointResponse
	if err := json.Unmarshal(payload, &response); err != nil {
		return "", 0, fmt.Errorf("decode endpoint response: %w", err)
	}
	if len(response.Choices) == 0 {
		return "", 0, fmt.Errorf("endpoint response has no choices")
	}
	completion := response.Choices[0].Text
	if cfg.API == "chat" {
		completion = response.Choices[0].Message.Content
	}
	tokens := response.Usage.CompletionTokens
	if tokens < 0 {
		tokens = 0
	}
	return completion, tokens, nil
}

func rlvrEndpointPassAtK(n, passes, k int) float64 {
	if n <= 0 || k <= 0 || k > n || passes <= 0 {
		return 0
	}
	if passes > n {
		passes = n
	}
	if k > n-passes {
		return 1
	}
	failureProbability := 1.0
	for i := 0; i < k; i++ {
		failureProbability *= float64(n-passes-i) / float64(n-i)
	}
	return 1 - failureProbability
}
