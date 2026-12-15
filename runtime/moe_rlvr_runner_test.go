package eosruntime

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

type stubRLVRVerifier struct {
	fn func(task ExecutionTask, candidate string, call int) (ExecutionResult, error)
	n  int
}

func (s *stubRLVRVerifier) Verify(_ context.Context, task ExecutionTask, candidate string) (ExecutionResult, error) {
	s.n++
	return s.fn(task, candidate, s.n)
}

func TestLoadMoERLVRTasks(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "tasks.jsonl")
	raw := strings.Join([]string{
		"",
		`{"id":"Mbpp/1","language":"python","prompt":"def f():\n","test_code":"assert f() == 1","stop_strings":["\ndef "]}`,
		`{"task_id":"Mbpp/2","language":"python","prompt":"def g():\n","tests":"assert g() == 2"}`,
	}, "\n") + "\n"
	if err := os.WriteFile(path, []byte(raw), 0o644); err != nil {
		t.Fatalf("write tasks: %v", err)
	}
	tasks, err := LoadMoERLVRTasks(path)
	if err != nil {
		t.Fatalf("LoadMoERLVRTasks: %v", err)
	}
	if len(tasks) != 2 {
		t.Fatalf("len(tasks)=%d want 2", len(tasks))
	}
	if tasks[0].ID != "Mbpp/1" || tasks[0].TestCode != "assert f() == 1" || len(tasks[0].StopStrings) != 1 {
		t.Fatalf("unexpected task[0]: %+v", tasks[0])
	}
	if tasks[1].ID != "Mbpp/2" || tasks[1].TestCode != "assert g() == 2" {
		t.Fatalf("unexpected task[1]: %+v", tasks[1])
	}
}

func TestAssembleRLVRCandidate(t *testing.T) {
	task := MoERLVRTask{
		Language: "python",
		Prompt:   "\"\"\"Add one.\"\"\"\ndef add_one(x):\n",
	}
	bodyOnly := "    return x + 1\n"
	got := assembleRLVRCandidate(task, bodyOnly)
	if !strings.HasPrefix(got, task.Prompt) || !strings.HasSuffix(got, bodyOnly) {
		t.Fatalf("expected prompt+body assembly, got %q", got)
	}

	fullDef := "def add_one(x):\n    return x + 1\n"
	if gotFull := assembleRLVRCandidate(task, fullDef); gotFull != fullDef {
		t.Fatalf("full def duplicated prompt: %q", gotFull)
	}

	fenced := "```python\ndef add_one(x):\n    return x + 1\n```"
	if gotFenced := assembleRLVRCandidate(task, fenced); gotFenced != fenced {
		t.Fatalf("fenced candidate modified: %q", gotFenced)
	}
}

func TestRunMoERLVRRestEMAndCorpusRoundTrip(t *testing.T) {
	synth := buildSyntheticFixture(t)
	dec := moeTestDecoder(t, synth)
	tok := buildLoopedServeTestTokenizer(t)

	tasks := []MoERLVRTask{
		{
			ID:       "t1",
			Language: "python",
			Prompt:   "def f():\n",
			TestCode: "assert f() == 2",
		},
	}
	verifier := &stubRLVRVerifier{
		fn: func(task ExecutionTask, candidate string, call int) (ExecutionResult, error) {
			if !strings.Contains(candidate, "def f():") {
				t.Fatalf("assembled candidate missing def prefix: %q", candidate)
			}
			if call%2 == 1 {
				return ExecutionResult{ParseOK: true, CompileOK: true, TestsPassed: 1, TestsTotal: 1, RegressionOK: true}, nil
			}
			return ExecutionResult{ParseOK: true, CompileOK: true, TestsPassed: 0, TestsTotal: 1, RegressionOK: false, Diagnostics: "AssertionError"}, nil
		},
	}
	outPath := filepath.Join(t.TempDir(), "replay.jsonl")
	report, recs, err := RunMoERLVR(context.Background(), dec, tok, verifier, tasks, MoERLVRConfig{
		Mode:                "rest-em",
		Samples:             4,
		MaxNewTokens:        6,
		Temperature:         0.6,
		TopK:                8,
		TopP:                0.95,
		Seed:                42,
		IncludeGreedyAnchor: true,
		MinReward:           0.95,
		OutCorpusPath:       outPath,
	})
	if err != nil {
		t.Fatalf("RunMoERLVR: %v", err)
	}
	if report.Rollouts != 4 || report.PassedRollouts != 2 || report.KeptRecords != 2 || len(recs) != 2 {
		t.Fatalf("unexpected ReST-EM report: %+v recs=%d", report, len(recs))
	}
	for _, r := range recs {
		if r.Prompt != tasks[0].Prompt {
			t.Fatalf("record prompt mismatch: %q vs %q", r.Prompt, tasks[0].Prompt)
		}
		if math.Abs(float64(r.Weight)-1.0) > 1e-6 {
			t.Fatalf("expected weight ~1.0, got %v", r.Weight)
		}
	}

	samplesFull, err := LoadMoELoRACorpus(outPath, tok, 256)
	if err != nil {
		t.Fatalf("LoadMoELoRACorpus full: %v", err)
	}
	if len(samplesFull) != 2 || !samplesFull[0].HasWeight || math.Abs(float64(samplesFull[0].Weight)-1.0) > 1e-5 {
		t.Fatalf("unexpected round-trip samples: %+v", samplesFull)
	}

	// Truncating maxSeq must preserve HasWeight and Weight.
	samplesTrunc, err := LoadMoELoRACorpus(outPath, tok, 12)
	if err != nil {
		t.Fatalf("LoadMoELoRACorpus truncated: %v", err)
	}
	if len(samplesTrunc) != 2 || !samplesTrunc[0].HasWeight || math.Abs(float64(samplesTrunc[0].Weight)-1.0) > 1e-5 {
		t.Fatalf("truncated sample lost weight: %+v", samplesTrunc)
	}
}

func TestRunMoERLVRGRPOAndDegenerateGroup(t *testing.T) {
	synth := buildSyntheticFixture(t)
	dec := moeTestDecoder(t, synth)
	tok := buildLoopedServeTestTokenizer(t)

	tasks := []MoERLVRTask{
		{ID: "mixed", Language: "python", Prompt: "def a():\n", TestCode: "assert a() == 1"},
		{ID: "flat", Language: "python", Prompt: "def b():\n", TestCode: "assert b() == 1"},
	}
	verifier := &stubRLVRVerifier{
		fn: func(task ExecutionTask, _ string, call int) (ExecutionResult, error) {
			if strings.Contains(task.TestCode, "a()") && call%2 == 1 {
				return ExecutionResult{ParseOK: true, CompileOK: true, TestsPassed: 1, TestsTotal: 1, RegressionOK: true}, nil
			}
			return ExecutionResult{ParseOK: true, CompileOK: true, TestsPassed: 0, TestsTotal: 1, RegressionOK: false}, nil
		},
	}
	report, recs, err := RunMoERLVR(context.Background(), dec, tok, verifier, tasks, MoERLVRConfig{
		Mode:         "grpo",
		Samples:      4,
		MaxNewTokens: 4,
		Temperature:  0.6,
	})
	if err != nil {
		t.Fatalf("RunMoERLVR grpo: %v", err)
	}
	if report.DegenerateGroups != 1 || report.KeptRecords != 4 || len(recs) != 4 {
		t.Fatalf("unexpected GRPO report: %+v recs=%d", report, len(recs))
	}
	var sum float64
	for _, r := range recs {
		sum += float64(r.Weight)
	}
	if math.Abs(sum) > 1e-4 {
		t.Fatalf("GRPO group advantages should sum near 0, got %v", sum)
	}
}

func TestMoELoRASkipEvalAndZeroSteps(t *testing.T) {
	synth := buildSyntheticFixture(t)
	dec := moeTestDecoder(t, synth)
	tok := moeTestTokenizer(t)

	corpusPath := filepath.Join(t.TempDir(), "corpus.jsonl")
	corpus := strings.Join([]string{
		`{"prompt":"abcdef","completion":"ghij","weight":1.0}`,
		`{"prompt":"hello","completion":"world","weight":1.0}`,
	}, "\n") + "\n"
	if err := os.WriteFile(corpusPath, []byte(corpus), 0o644); err != nil {
		t.Fatalf("write corpus: %v", err)
	}

	ckptPath := filepath.Join(t.TempDir(), "ckpt.eosckpt")
	repSkip, _, err := TrainMoELoRA(context.Background(), dec, tok, MoELoRATrainConfig{
		Rank:           2,
		Alpha:          4,
		Steps:          2,
		BatchSize:      1,
		GradAccum:      1,
		SeqLen:         24,
		LR:             1e-4,
		Targets:        []backend.MoENeedleTarget{backend.MoETargetAttnQ},
		CorpusPath:     corpusPath,
		CheckpointPath: ckptPath,
		SkipEval:       true,
	})
	if err != nil {
		t.Fatalf("TrainMoELoRA SkipEval: %v", err)
	}
	if repSkip.Steps != 2 || repSkip.InitialLoss != 0 || repSkip.FinalLoss != 0 {
		t.Fatalf("unexpected SkipEval report: %+v", repSkip)
	}

	repZero, _, err := TrainMoELoRA(context.Background(), dec, tok, MoELoRATrainConfig{
		Rank:       2,
		Alpha:      4,
		Steps:      0,
		BatchSize:  1,
		GradAccum:  1,
		SeqLen:     24,
		LR:         1e-4,
		Targets:    []backend.MoENeedleTarget{backend.MoETargetAttnQ},
		CorpusPath: corpusPath,
		ResumePath: ckptPath,
	})
	if err != nil {
		t.Fatalf("TrainMoELoRA Resume Steps=0: %v", err)
	}
	if repZero.Steps != 0 || repZero.InitialLoss != 0 || repZero.FinalLoss != 0 {
		t.Fatalf("unexpected Resume Steps=0 report: %+v", repZero)
	}
}
