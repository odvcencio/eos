package eosruntime

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// MoERLVRTask describes one verifiable code/reasoning task for RLVR rollout collection.
type MoERLVRTask struct {
	ID             string   `json:"id"`
	Prompt         string   `json:"prompt"`
	Language       string   `json:"language,omitempty"`
	TestCode       string   `json:"test_code,omitempty"`
	Stdin          string   `json:"stdin,omitempty"`
	ExpectedStdout string   `json:"expected_stdout,omitempty"`
	StopStrings    []string `json:"stop_strings,omitempty"`
}

// MoERLVRConfig configures pure-Go ReST-EM / GRPO rollout generation and verification.
type MoERLVRConfig struct {
	Mode                string
	Samples             int
	MaxNewTokens        int
	TopK                int
	Temperature         float64
	TopP                float64
	Seed                int64
	ExecTimeout         time.Duration
	IncludeGreedyAnchor bool
	MinReward           float64
	OutCorpusPath       string
	Progress            func(done, total, passed, kept int, taskID string)
}

// MoERLVRRecord stores one scored RLVR completion suitable for TrainMoELoRA weighted ingestion.
type MoERLVRRecord struct {
	TaskID      string  `json:"task_id"`
	Prompt      string  `json:"prompt"`
	Completion  string  `json:"completion"`
	Weight      float32 `json:"weight"`
	Reward      float64 `json:"reward"`
	Passed      bool    `json:"passed"`
	Diagnostics string  `json:"diagnostics,omitempty"`
}

// MoERLVRReport summarizes an eos moe rlvr collection run.
type MoERLVRReport struct {
	Tasks            int     `json:"tasks"`
	Rollouts         int     `json:"rollouts"`
	PassedRollouts   int     `json:"passed_rollouts"`
	KeptRecords      int     `json:"kept_records"`
	DegenerateGroups int     `json:"degenerate_groups"`
	MeanReward       float64 `json:"mean_reward"`
	PassRate         float64 `json:"pass_rate"`
	ElapsedSeconds   float64 `json:"elapsed_seconds"`
	OutCorpusPath    string  `json:"out_corpus_path,omitempty"`
}

type moerlvrTaskJSON struct {
	ID             string   `json:"id"`
	TaskID         string   `json:"task_id"`
	Prompt         string   `json:"prompt"`
	Language       string   `json:"language"`
	TestCode       string   `json:"test_code"`
	Tests          string   `json:"tests"`
	Stdin          string   `json:"stdin"`
	ExpectedStdout string   `json:"expected_stdout"`
	StopStrings    []string `json:"stop_strings"`
}

// LoadMoERLVRTasks parses a JSONL file of RLVR tasks, accepting id/task_id and test_code/tests aliases.
func LoadMoERLVRTasks(path string) ([]MoERLVRTask, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open rlvr tasks %q: %w", path, err)
	}
	defer f.Close()

	var tasks []MoERLVRTask
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var raw moerlvrTaskJSON
		if err := json.Unmarshal([]byte(line), &raw); err != nil {
			return nil, fmt.Errorf("rlvr tasks line %d: %w", lineNo, err)
		}
		if strings.TrimSpace(raw.Prompt) == "" {
			return nil, fmt.Errorf("rlvr tasks line %d: empty prompt", lineNo)
		}
		id := strings.TrimSpace(raw.ID)
		if id == "" {
			id = strings.TrimSpace(raw.TaskID)
		}
		if id == "" {
			id = fmt.Sprintf("task-%d", len(tasks)+1)
		}
		testCode := raw.TestCode
		if strings.TrimSpace(testCode) == "" {
			testCode = raw.Tests
		}
		var stops []string
		if len(raw.StopStrings) > 0 {
			stops = append([]string(nil), raw.StopStrings...)
		}
		tasks = append(tasks, MoERLVRTask{
			ID:             id,
			Prompt:         raw.Prompt,
			Language:       strings.TrimSpace(raw.Language),
			TestCode:       testCode,
			Stdin:          raw.Stdin,
			ExpectedStdout: raw.ExpectedStdout,
			StopStrings:    stops,
		})
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("scan rlvr tasks %q: %w", path, err)
	}
	if len(tasks) == 0 {
		return nil, fmt.Errorf("rlvr tasks file %q contains no tasks", path)
	}
	return tasks, nil
}

// assembleRLVRCandidate prepares the full executable program for execution verification
// without altering the stored completion string trained by TrainMoELoRA.
// AssembleRLVRCandidate builds the program the execution verifier runs from a
// task and one model completion, the same way RunMoERLVR does.
func AssembleRLVRCandidate(task MoERLVRTask, completion string) string {
	return assembleRLVRCandidate(task, completion)
}

func assembleRLVRCandidate(task MoERLVRTask, completion string) string {
	trimmed := strings.TrimSpace(completion)
	if trimmed == "" {
		return ""
	}
	if strings.Contains(completion, "```") {
		return completion
	}
	lang := normalizeExecutionLanguage(task.Language)
	if lang == "" || lang == "python" {
		if strings.HasPrefix(trimmed, "def ") || strings.HasPrefix(trimmed, "class ") || strings.Contains(completion, "\ndef ") {
			return completion
		}
		if strings.Contains(task.Prompt, "def ") || strings.Contains(task.Prompt, "class ") {
			return task.Prompt + completion
		}
	} else if lang == "go" {
		if strings.Contains(completion, "package ") {
			return completion
		}
		if strings.Contains(task.Prompt, "package ") || strings.Contains(task.Prompt, "func ") {
			return task.Prompt + completion
		}
	}
	return completion
}

// RunMoERLVR generates on-policy rollouts per task, verifies them via SubprocessExecutionVerifier
// (or a caller-supplied ExecutionVerifier), filters/normalizes them for ReST-EM or GRPO, and
// writes a weighted JSONL replay corpus consumable by TrainMoELoRA.
func RunMoERLVR(ctx context.Context, dec *LoopedMoEDecoder, tok *HFBPETokenizer, verifier ExecutionVerifier, tasks []MoERLVRTask, cfg MoERLVRConfig) (MoERLVRReport, []MoERLVRRecord, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if dec == nil {
		return MoERLVRReport{}, nil, fmt.Errorf("nil looped MoE decoder")
	}
	if tok == nil {
		return MoERLVRReport{}, nil, fmt.Errorf("nil tokenizer")
	}
	if len(tasks) == 0 {
		return MoERLVRReport{}, nil, fmt.Errorf("no RLVR tasks provided")
	}
	mode := strings.ToLower(strings.TrimSpace(cfg.Mode))
	if mode == "" {
		mode = "rest-em"
	}
	if mode != "rest-em" && mode != "grpo" {
		return MoERLVRReport{}, nil, fmt.Errorf("unsupported RLVR mode %q: want rest-em or grpo", cfg.Mode)
	}
	samples := cfg.Samples
	if samples <= 0 {
		samples = 4
	}
	maxTokens := cfg.MaxNewTokens
	if maxTokens <= 0 {
		maxTokens = 256
	}
	topK := cfg.TopK
	if topK <= 0 {
		topK = 40
	}
	temp := cfg.Temperature
	if temp <= 0 {
		temp = 0.6
	}
	topP := cfg.TopP
	if topP <= 0 || topP > 1 {
		topP = 0.95
	}
	seed := cfg.Seed
	if seed == 0 {
		seed = 42
	}
	execTimeout := cfg.ExecTimeout
	if execTimeout <= 0 {
		execTimeout = 5 * time.Second
	}
	minReward := cfg.MinReward
	if mode == "rest-em" && minReward <= 0 {
		minReward = 0.95
	}
	if verifier == nil {
		verifier = SubprocessExecutionVerifier{}
	}

	started := time.Now()
	report := MoERLVRReport{
		Tasks:         len(tasks),
		OutCorpusPath: strings.TrimSpace(cfg.OutCorpusPath),
	}
	var kept []MoERLVRRecord
	var totalReward float64

	type rolloutEval struct {
		completion  string
		reward      float64
		passed      bool
		diagnostics string
	}

	for ti, task := range tasks {
		if err := ctx.Err(); err != nil {
			return report, kept, err
		}
		promptIDs := tok.Encode(task.Prompt)
		if len(promptIDs) == 0 {
			return report, kept, fmt.Errorf("task %q prompt encoded to zero tokens", task.ID)
		}
		group := make([]rolloutEval, 0, samples)
		for si := 0; si < samples; si++ {
			if err := ctx.Err(); err != nil {
				return report, kept, err
			}
			opts := loopedGenerationOptions{
				MaxNewTokens: maxTokens,
				Temperature:  temp,
				TopK:         topK,
				TopP:         topP,
				Seed:         seed + int64(ti)*1009 + int64(si)*37,
				StopStrings:  task.StopStrings,
			}
			if cfg.IncludeGreedyAnchor && si == 0 {
				opts.Temperature = 0
			}
			gen, err := loopedGenerateTokens(ctx, dec, tok, promptIDs, opts)
			if err != nil {
				return report, kept, fmt.Errorf("rlvr generate task %q sample %d: %w", task.ID, si, err)
			}
			cand := assembleRLVRCandidate(task, gen.Text)
			execTask := ExecutionTask{
				Language:       task.Language,
				Prompt:         task.Prompt,
				TestCode:       task.TestCode,
				Stdin:          task.Stdin,
				ExpectedStdout: task.ExpectedStdout,
				Timeout:        execTimeout,
			}
			execRes, verr := verifier.Verify(ctx, execTask, cand)
			reward := ComputeRLVRReward(execRes, strings.TrimSpace(gen.Text) != "", verr == nil)
			passed := verr == nil && execRes.CompileOK && execRes.RegressionOK && (execRes.TestsTotal == 0 || execRes.TestsPassed == execRes.TestsTotal)
			diag := execRes.Diagnostics
			if verr != nil && diag == "" {
				diag = verr.Error()
			}
			report.Rollouts++
			if passed {
				report.PassedRollouts++
			}
			totalReward += reward
			group = append(group, rolloutEval{
				completion:  gen.Text,
				reward:      reward,
				passed:      passed,
				diagnostics: diag,
			})
		}

		switch mode {
		case "rest-em":
			for _, g := range group {
				if !g.passed || g.reward < minReward {
					continue
				}
				kept = append(kept, MoERLVRRecord{
					TaskID:      task.ID,
					Prompt:      task.Prompt,
					Completion:  g.completion,
					Weight:      float32(g.reward),
					Reward:      g.reward,
					Passed:      true,
					Diagnostics: g.diagnostics,
				})
			}
		case "grpo":
			var sum float64
			for _, g := range group {
				sum += g.reward
			}
			mu := sum / float64(len(group))
			var sq float64
			for _, g := range group {
				d := g.reward - mu
				sq += d * d
			}
			sigma := math.Sqrt(sq / float64(len(group)))
			if sigma < 1e-6 {
				report.DegenerateGroups++
			} else {
				for _, g := range group {
					kept = append(kept, MoERLVRRecord{
						TaskID:      task.ID,
						Prompt:      task.Prompt,
						Completion:  g.completion,
						Weight:      float32((g.reward - mu) / (sigma + 1e-6)),
						Reward:      g.reward,
						Passed:      g.passed,
						Diagnostics: g.diagnostics,
					})
				}
			}
		}

		if cfg.Progress != nil {
			cfg.Progress(ti+1, len(tasks), report.PassedRollouts, len(kept), task.ID)
		}
	}

	report.KeptRecords = len(kept)
	if report.Rollouts > 0 {
		report.MeanReward = totalReward / float64(report.Rollouts)
		report.PassRate = float64(report.PassedRollouts) / float64(report.Rollouts)
	}
	report.ElapsedSeconds = time.Since(started).Seconds()

	if report.OutCorpusPath != "" {
		if err := WriteMoERLVRCorpus(report.OutCorpusPath, kept); err != nil {
			return report, kept, err
		}
	}

	return report, kept, nil
}

// WriteMoERLVRCorpus writes records as the weighted replay corpus JSONL that
// TrainMoELoRA reads, one record per line.
func WriteMoERLVRCorpus(path string, records []MoERLVRRecord) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return fmt.Errorf("create out-corpus dir: %w", err)
	}
	var sb strings.Builder
	for _, rec := range records {
		line, err := json.Marshal(rec)
		if err != nil {
			return fmt.Errorf("marshal rlvr record: %w", err)
		}
		sb.Write(line)
		sb.WriteByte('\n')
	}
	if err := os.WriteFile(path, []byte(sb.String()), 0o644); err != nil {
		return fmt.Errorf("write out-corpus %q: %w", path, err)
	}
	return nil
}
