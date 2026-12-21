package eosruntime

import (
	"context"
	"crypto/sha256"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

func requirePythonInterpreter(t *testing.T) {
	t.Helper()
	if _, err := exec.LookPath("python3"); err != nil {
		if _, err2 := exec.LookPath("python"); err2 != nil {
			t.Skip("python3/python interpreter not available for execution verifier tests")
		}
	}
}

func TestCodeExecutionVerifierPassingPython(t *testing.T) {
	requirePythonInterpreter(t)
	verifier := SubprocessExecutionVerifier{}
	candidate := "```python\ndef add(a, b):\n    return a + b\n```"
	res, err := verifier.Verify(context.Background(), ExecutionTask{
		Language: "python",
		TestCode: "assert add(1, 2) == 3\nassert add(-1, 1) == 0\n",
		Timeout:  5 * time.Second,
	}, candidate)
	if err != nil {
		t.Fatalf("Verify: %v", err)
	}
	if !res.ParseOK || !res.CompileOK {
		t.Fatalf("ParseOK=%v CompileOK=%v, want both true (diagnostics=%q)", res.ParseOK, res.CompileOK, res.Diagnostics)
	}
	if res.TestsTotal <= 0 || res.TestsPassed != res.TestsTotal {
		t.Fatalf("TestsPassed=%d TestsTotal=%d, want all passing", res.TestsPassed, res.TestsTotal)
	}
	if !res.RegressionOK || res.TimedOut {
		t.Fatalf("RegressionOK=%v TimedOut=%v, want true/false (diagnostics=%q)", res.RegressionOK, res.TimedOut, res.Diagnostics)
	}
	if res.BehaviorHash == ([32]byte{}) {
		t.Fatal("BehaviorHash is zero")
	}
	if res.PatchBytes <= 0 {
		t.Fatalf("PatchBytes=%d, want > 0", res.PatchBytes)
	}
}

func TestCodeExecutionVerifierFailingPythonAssertion(t *testing.T) {
	requirePythonInterpreter(t)
	verifier := SubprocessExecutionVerifier{}
	candidate := "def add(a, b):\n    return a - b\n"
	res, err := verifier.Verify(context.Background(), ExecutionTask{
		Language: "python3",
		TestCode: "assert add(1, 2) == 3\n",
		Timeout:  5 * time.Second,
	}, candidate)
	if err != nil {
		t.Fatalf("Verify: %v", err)
	}
	if !res.ParseOK || !res.CompileOK {
		t.Fatalf("ParseOK=%v CompileOK=%v, want both true (diagnostics=%q)", res.ParseOK, res.CompileOK, res.Diagnostics)
	}
	if res.RegressionOK {
		t.Fatal("RegressionOK=true, want false for failing assertion")
	}
	if res.TestsPassed >= res.TestsTotal {
		t.Fatalf("TestsPassed=%d TestsTotal=%d, want Passed < Total", res.TestsPassed, res.TestsTotal)
	}
	if res.Diagnostics == "" {
		t.Fatal("Diagnostics empty, want assertion failure output")
	}
}

func TestCodeExecutionVerifierSyntaxError(t *testing.T) {
	requirePythonInterpreter(t)
	verifier := SubprocessExecutionVerifier{}
	candidate := "def broken(:\n    pass\n"
	res, err := verifier.Verify(context.Background(), ExecutionTask{
		Language: "python",
		TestCode: "assert broken() is None\n",
		Timeout:  5 * time.Second,
	}, candidate)
	if err != nil {
		t.Fatalf("Verify: %v", err)
	}
	if res.ParseOK {
		t.Fatal("ParseOK=true, want false for syntax error")
	}
	if res.CompileOK {
		t.Fatal("CompileOK=true, want false for syntax error")
	}
	if res.RegressionOK {
		t.Fatal("RegressionOK=true, want false for syntax error")
	}
	if res.Diagnostics == "" {
		t.Fatal("Diagnostics empty, want compile error output")
	}
}

func TestCodeExecutionVerifierTimeout(t *testing.T) {
	requirePythonInterpreter(t)
	verifier := SubprocessExecutionVerifier{}
	candidate := "import time\ntime.sleep(10)\nprint('done')\n"
	start := time.Now()
	res, err := verifier.Verify(context.Background(), ExecutionTask{
		Language: "python",
		Timeout:  250 * time.Millisecond,
	}, candidate)
	if err != nil {
		t.Fatalf("Verify: %v", err)
	}
	if !res.TimedOut {
		t.Fatalf("TimedOut=false, want true (diagnostics=%q)", res.Diagnostics)
	}
	if res.RegressionOK {
		t.Fatal("RegressionOK=true, want false on timeout")
	}
	if elapsed := time.Since(start); elapsed > 5*time.Second {
		t.Fatalf("Verify took %v, want it to stop near its 250ms timeout", elapsed)
	}
}

func TestCodeExecutionVerifierExpectedStdout(t *testing.T) {
	requirePythonInterpreter(t)
	verifier := SubprocessExecutionVerifier{}
	res, err := verifier.Verify(context.Background(), ExecutionTask{
		Language:       "python",
		ExpectedStdout: "hello\n",
		Timeout:        5 * time.Second,
	}, "print('hello')\n")
	if err != nil {
		t.Fatalf("Verify: %v", err)
	}
	if !res.CompileOK || !res.RegressionOK {
		t.Fatalf("CompileOK=%v RegressionOK=%v, want both true (diagnostics=%q)", res.CompileOK, res.RegressionOK, res.Diagnostics)
	}
	mismatch, err := verifier.Verify(context.Background(), ExecutionTask{
		Language:       "python",
		ExpectedStdout: "goodbye\n",
		Timeout:        5 * time.Second,
	}, "print('hello')\n")
	if err != nil {
		t.Fatalf("Verify mismatch: %v", err)
	}
	if mismatch.RegressionOK {
		t.Fatal("RegressionOK=true, want false on stdout mismatch")
	}
}

func TestRLVRRewardValues(t *testing.T) {
	full := ExecutionResult{
		ParseOK:      true,
		CompileOK:    true,
		TestsPassed:  2,
		TestsTotal:   2,
		RegressionOK: true,
	}
	if got := ComputeRLVRReward(full, true, false); got != 0 {
		t.Fatalf("envValid=false reward=%v, want 0", got)
	}
	if got := ComputeRLVRReward(full, true, true); math.Abs(got-1.0) > 1e-9 {
		t.Fatalf("full pass reward=%v, want 1.0", got)
	}
	partial := ExecutionResult{
		CompileOK:    true,
		TestsPassed:  1,
		TestsTotal:   2,
		RegressionOK: false,
	}
	// 0.05*F + 0.10*C + 0.15*0.5 + 0.70*0 = 0.225
	if got := ComputeRLVRReward(partial, true, true); math.Abs(got-0.225) > 1e-9 {
		t.Fatalf("partial reward=%v, want 0.225", got)
	}
	noTests := ExecutionResult{CompileOK: true, RegressionOK: true}
	// F=0, C=1, U=1 (no tests but compiles+regression), H=1 => 0.95
	if got := ComputeRLVRReward(noTests, false, true); math.Abs(got-0.95) > 1e-9 {
		t.Fatalf("no-tests reward=%v, want 0.95", got)
	}
	if got := ComputeRLVRReward(ExecutionResult{}, true, true); math.Abs(got-0.05) > 1e-9 {
		t.Fatalf("format-only reward=%v, want 0.05", got)
	}
}

func TestCodeTBehavioralClustering(t *testing.T) {
	passHash := sha256.Sum256([]byte("exit:0\nstdout:42\n"))
	failHash := sha256.Sum256([]byte("exit:0\nstdout:41\n"))
	passExec := ExecutionResult{
		ParseOK:      true,
		CompileOK:    true,
		TestsPassed:  1,
		TestsTotal:   1,
		RegressionOK: true,
		BehaviorHash: passHash,
	}
	failExec := ExecutionResult{
		ParseOK:      true,
		CompileOK:    true,
		TestsPassed:  0,
		TestsTotal:   1,
		RegressionOK: false,
		BehaviorHash: failHash,
	}
	cands := []CodeTCandidateInput{
		{Candidate: "print(41)", MetaScore: 0.9, LogProbScore: 1.0, Exec: failExec},
		{Candidate: "print(40 + 2)", MetaScore: 0.5, LogProbScore: 0.1, Exec: passExec},
		{Candidate: "print(42)", MetaScore: 0.5, LogProbScore: 0.1, Exec: passExec},
	}
	ranked := RankCodeTCandidates(cands)
	if len(ranked) != 3 {
		t.Fatalf("ranked len=%d, want 3", len(ranked))
	}
	byIndex := make(map[int]CodeTScoredCandidate, len(ranked))
	for _, scored := range ranked {
		byIndex[scored.Index] = scored
	}
	if ranked[0].Index != 1 {
		t.Fatalf("top candidate index=%d, want 1 (first of the identical-behavior passing cluster); ranked=%v", ranked[0].Index, ranked)
	}
	if got := byIndex[1].ConsensusFrac; math.Abs(got-2.0/3.0) > 1e-9 {
		t.Fatalf("candidate 1 ConsensusFrac=%v, want 2/3", got)
	}
	if got := byIndex[2].ConsensusFrac; math.Abs(got-2.0/3.0) > 1e-9 {
		t.Fatalf("candidate 2 ConsensusFrac=%v, want 2/3", got)
	}
	if got := byIndex[0].ConsensusFrac; math.Abs(got-1.0/3.0) > 1e-9 {
		t.Fatalf("singleton ConsensusFrac=%v, want 1/3", got)
	}
	// Passing: 0.50*1 + 0.20*0.5 + 0.15*(2/3) + 0.10*1 + 0.05*0.1 = 0.805
	if got := byIndex[1].CombinedScore; math.Abs(got-0.805) > 1e-9 {
		t.Fatalf("candidate 1 CombinedScore=%v, want 0.805", got)
	}
	if !(byIndex[1].CombinedScore > byIndex[0].CombinedScore && byIndex[2].CombinedScore > byIndex[0].CombinedScore) {
		t.Fatalf("passing cluster must beat higher-logprob singleton failure: %v", ranked)
	}
}

func TestCodeTBehavioralClusteringFromExecution(t *testing.T) {
	requirePythonInterpreter(t)
	verifier := SubprocessExecutionVerifier{}
	task := ExecutionTask{Language: "python", ExpectedStdout: "42\n", Timeout: 5 * time.Second}
	mkExec := func(candidate string) ExecutionResult {
		res, err := verifier.Verify(context.Background(), task, candidate)
		if err != nil {
			t.Fatalf("Verify(%q): %v", candidate, err)
		}
		if !res.CompileOK {
			t.Fatalf("Verify(%q) CompileOK=false diagnostics=%q", candidate, res.Diagnostics)
		}
		return res
	}
	execA := mkExec("print(42)\n")
	execB := mkExec("x = 40\nprint(x + 2)\n")
	execFail := mkExec("print(41)\n")
	if execA.BehaviorHash != execB.BehaviorHash {
		t.Fatalf("semantically identical outputs must share BehaviorHash (A regression=%v, B regression=%v)", execA.RegressionOK, execB.RegressionOK)
	}
	if execA.BehaviorHash == execFail.BehaviorHash {
		t.Fatal("differing outputs must have different BehaviorHash")
	}
	ranked := RankCodeTCandidates([]CodeTCandidateInput{
		{Candidate: "print(41)", LogProbScore: 1.0, MetaScore: 1.0, Exec: execFail},
		{Candidate: "print(42)", LogProbScore: 0.0, MetaScore: 0.0, Exec: execA},
		{Candidate: "x=40; print(x+2)", LogProbScore: 0.0, MetaScore: 0.0, Exec: execB},
	})
	if ranked[0].Index == 0 {
		t.Fatalf("higher-logprob singleton failure ranked first: %v", ranked)
	}
}

func TestRecurrentMoETTCVerifierFuncBatchAndExecutionConstant(t *testing.T) {
	if RecurrentMoETTCVerifyExecution != "execution" {
		t.Fatalf("RecurrentMoETTCVerifyExecution=%q, want %q", RecurrentMoETTCVerifyExecution, "execution")
	}
	if RecurrentMoETTCVerifyCodeT != "codet" {
		t.Fatalf("RecurrentMoETTCVerifyCodeT=%q, want %q", RecurrentMoETTCVerifyCodeT, "codet")
	}

	opts := RecurrentMoETTCOptions{
		Verifier: RecurrentMoETTCVerifyExecution,
		VerifierFuncBatch: func(_ context.Context, candidates []RecurrentMoETTCCandidate) ([]RecurrentMoETTCBatchScore, error) {
			scores := make([]RecurrentMoETTCBatchScore, len(candidates))
			for i, cand := range candidates {
				if strings.Contains(cand.Text, "good") {
					scores[i] = RecurrentMoETTCBatchScore{Score: 0.9 - 0.1*float64(i), Passed: true, Detail: "pass"}
				} else {
					scores[i] = RecurrentMoETTCBatchScore{Score: 0.0, Passed: false, Detail: "fail"}
				}
			}
			return scores, nil
		},
	}
	candidates := []RecurrentMoETTCCandidate{
		{Index: 0, Text: "bad code", MeanLogProb: -0.1},
		{Index: 1, Text: "good code", MeanLogProb: -2.0},
		{Index: 2, Text: "also good code", MeanLogProb: -3.0},
	}
	if err := runBatchExternalVerifier(context.Background(), candidates, opts.VerifierFuncBatch); err != nil {
		t.Fatalf("runBatchExternalVerifier: %v", err)
	}
	if candidates[0].CustomStatus != RecurrentMoETTCVerifyFailed || candidates[0].CustomDetail != "fail" {
		t.Fatalf("candidate 0 status=%q detail=%q, want failed/fail", candidates[0].CustomStatus, candidates[0].CustomDetail)
	}
	if candidates[1].CustomStatus != RecurrentMoETTCVerifyPassed || !candidates[1].CustomPassed || candidates[1].CustomDetail != "pass" {
		t.Fatalf("candidate 1 status=%q passed=%v detail=%q, want passed/true/pass", candidates[1].CustomStatus, candidates[1].CustomPassed, candidates[1].CustomDetail)
	}
	if math.Abs(candidates[1].CustomScore-0.8) > 1e-9 {
		t.Fatalf("candidate 1 CustomScore=%v, want 0.8", candidates[1].CustomScore)
	}

	winner, passing := rankTTCCandidates(candidates, opts.Verifier, opts.VerifierFuncBatch != nil)
	if passing != 2 {
		t.Fatalf("passingCount=%d, want 2", passing)
	}
	if winner != 1 {
		t.Fatalf("winner=%d, want 1 (highest passing batch score)", winner)
	}

	// A batch verifier returning the wrong number of scores is an error.
	bad := []RecurrentMoETTCCandidate{{Index: 0, Text: "x"}, {Index: 1, Text: "y"}}
	err := runBatchExternalVerifier(context.Background(), bad, func(context.Context, []RecurrentMoETTCCandidate) ([]RecurrentMoETTCBatchScore, error) {
		return []RecurrentMoETTCBatchScore{{Score: 1}}, nil
	})
	if err == nil {
		t.Fatal("runBatchExternalVerifier with mismatched score count: want error, got nil")
	}
}

func setupLoopedVerifierBestOfFixture(t *testing.T) (*LoopedMoEDecoder, *HFBPETokenizer, string) {
	t.Helper()
	mock := &loopedMoEFastMockExecutor{}
	dec, tok, eosID := buildLoopedMoEFastTestFixture(t, mock)
	promptText := "def f(x):"
	badToks := tok.Encode("\n    x = (\n")
	goodToks := tok.Encode("\n    return x + 1\n")
	if len(badToks) == 0 || len(goodToks) == 0 {
		t.Fatalf("empty encodings: bad=%v good=%v", badToks, goodToks)
	}
	if badToks[0] != goodToks[0] {
		t.Fatalf("first tokens differ: bad=%d good=%d", badToks[0], goodToks[0])
	}
	mock.badToks = append(badToks, int32(eosID))
	mock.goodToks = append(goodToks, int32(eosID))
	return dec, tok, promptText
}

func TestLoopedMoEVerifierFuncBatchSelection(t *testing.T) {
	dec, tok, promptText := setupLoopedVerifierBestOfFixture(t)
	batchCalls := 0
	gotPrompt := ""
	gotCount := -1
	res, err := loopedGenerateTokens(context.Background(), dec, tok, tok.Encode(promptText), loopedGenerationOptions{
		MaxNewTokens:  20,
		Temperature:   0.55,
		BestOf:        3,
		PromptText:    promptText,
		StopStrings:   []string{"\ndef "},
		VerifierFuncBatch: func(_ context.Context, prompt string, candidates []string) ([]RecurrentMoETTCBatchScore, error) {
			batchCalls++
			gotPrompt = prompt
			gotCount = len(candidates)
			scores := make([]RecurrentMoETTCBatchScore, len(candidates))
			for i, cand := range candidates {
				if strings.Contains(cand, "return x + 1") {
					scores[i] = RecurrentMoETTCBatchScore{Score: 1.0, Passed: true, Detail: "pass"}
				} else {
					scores[i] = RecurrentMoETTCBatchScore{Score: 0.0, Passed: false, Detail: "fail"}
				}
			}
			return scores, nil
		},
	})
	if err != nil {
		t.Fatalf("loopedGenerateTokens: %v", err)
	}
	if batchCalls != 1 || gotCount != 3 {
		t.Fatalf("batchCalls=%d gotCount=%d, want 1 / 3", batchCalls, gotCount)
	}
	if gotPrompt != promptText {
		t.Fatalf("batch verifier prompt=%q, want %q", gotPrompt, promptText)
	}
	if !strings.Contains(res.Text, "return x + 1") {
		t.Fatalf("Text=%q, want it to contain %q (batch-selected passing candidate)", res.Text, "return x + 1")
	}
}

func TestLoopedMoEVerifierFuncBestOfSelection(t *testing.T) {
	dec, tok, promptText := setupLoopedVerifierBestOfFixture(t)
	calls := 0
	res, err := loopedGenerateTokens(context.Background(), dec, tok, tok.Encode(promptText), loopedGenerationOptions{
		MaxNewTokens: 20,
		Temperature:  0.55,
		BestOf:       3,
		PromptText:   promptText,
		StopStrings:  []string{"\ndef "},
		VerifierFunc: func(_ context.Context, _, candidate string) (float64, bool, string, error) {
			calls++
			if strings.Contains(candidate, "return x + 1") {
				return 0.8, true, "pass", nil
			}
			// Higher score but not passing: must lose to a passing candidate.
			return 0.99, false, "fail", nil
		},
	})
	if err != nil {
		t.Fatalf("loopedGenerateTokens: %v", err)
	}
	if calls != 3 {
		t.Fatalf("VerifierFunc calls=%d, want 3 (one per candidate)", calls)
	}
	if !strings.Contains(res.Text, "return x + 1") {
		t.Fatalf("Text=%q, want it to contain %q (highest-scoring passing candidate)", res.Text, "return x + 1")
	}
}

func TestLoopedMoEVerifierFuncSingleCandidate(t *testing.T) {
	mock := &loopedMoEFastMockExecutor{}
	dec, tok, eosID := buildLoopedMoEFastTestFixture(t, mock)
	mock.greedySeq = append(tok.Encode("    return 1\n"), int32(eosID))

	promptText := "def f(x):\n"
	calls := 0
	gotPrompt := ""
	gotCandidate := ""
	res, err := loopedGenerateTokens(context.Background(), dec, tok, tok.Encode(promptText), loopedGenerationOptions{
		MaxNewTokens: 32,
		Temperature:  0,
		BestOf:       1,
		PromptText:   promptText,
		StopStrings:  []string{"\ndef "},
		VerifierFunc: func(_ context.Context, prompt, candidate string) (float64, bool, string, error) {
			calls++
			gotPrompt = prompt
			gotCandidate = candidate
			return 0.9, true, "ok", nil
		},
	})
	if err != nil {
		t.Fatalf("loopedGenerateTokens: %v", err)
	}
	if calls != 1 {
		t.Fatalf("VerifierFunc calls=%d, want 1", calls)
	}
	if gotPrompt != promptText {
		t.Fatalf("verifier prompt=%q, want %q", gotPrompt, promptText)
	}
	if !strings.Contains(gotCandidate, "return 1") {
		t.Fatalf("verifier candidate=%q, want it to contain %q", gotCandidate, "return 1")
	}
	if !strings.Contains(res.Text, "return 1") {
		t.Fatalf("Text=%q, want it to contain %q", res.Text, "return 1")
	}
}

func TestSubprocessExecutionVerifierKillsChildOnTimeout(t *testing.T) {
	requirePythonInterpreter(t)
	tmp := t.TempDir()
	pidFile := filepath.Join(tmp, "child.pid")
	verifier := SubprocessExecutionVerifier{}
	candidate := "import subprocess, sys, time\n" +
		"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n" +
		"open(" + strconv.Quote(pidFile) + ", 'w').write(str(p.pid))\n" +
		"time.sleep(30)\n"
	start := time.Now()
	res, err := verifier.Verify(context.Background(), ExecutionTask{
		Language: "python",
		Timeout:  350 * time.Millisecond,
	}, candidate)
	if err != nil {
		t.Fatalf("Verify: %v", err)
	}
	if !res.TimedOut {
		t.Fatalf("TimedOut=false, want true (diagnostics=%q)", res.Diagnostics)
	}
	if res.InfraErr {
		t.Fatalf("InfraErr=true on candidate timeout, want false")
	}
	if elapsed := time.Since(start); elapsed > 4*time.Second {
		t.Fatalf("Verify took %v, want prompt termination after timeout", elapsed)
	}
	raw, err := os.ReadFile(pidFile)
	if err != nil {
		t.Fatalf("read child pid file: %v", err)
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(raw)))
	if err != nil || pid <= 0 {
		t.Fatalf("invalid child pid %q: %v", string(raw), err)
	}
	deadline := time.Now().Add(2 * time.Second)
	for {
		err := syscall.Kill(pid, 0)
		if err == syscall.ESRCH {
			return
		}
		if time.Now().After(deadline) {
			_ = syscall.Kill(pid, syscall.SIGKILL)
			t.Fatalf("background child pid %d survived timeout (kill(0) err=%v)", pid, err)
		}
		time.Sleep(25 * time.Millisecond)
	}
}

func TestSubprocessExecutionVerifierMissingInterpreterInfraErr(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	verifier := SubprocessExecutionVerifier{}
	res, err := verifier.Verify(context.Background(), ExecutionTask{
		Language: "python",
		Timeout:  2 * time.Second,
	}, "print('hi')\n")
	if err == nil {
		t.Fatal("expected error when python interpreter is missing")
	}
	if !res.InfraErr {
		t.Fatalf("InfraErr=false, want true when interpreter is missing (diagnostics=%q)", res.Diagnostics)
	}
}

func TestSubprocessExecutionVerifierCandidateErrorsNotInfra(t *testing.T) {
	requirePythonInterpreter(t)
	verifier := SubprocessExecutionVerifier{}
	cases := []struct {
		name      string
		candidate string
		testCode  string
		timeout   time.Duration
	}{
		{"syntax", "def broken(:\n    pass\n", "", 2 * time.Second},
		{"runtime", "raise ValueError('boom')\n", "", 2 * time.Second},
		{"assertion", "def f(): return 1\n", "assert f() == 2\n", 2 * time.Second},
		{"timeout", "import time; time.sleep(10)\n", "", 200 * time.Millisecond},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res, err := verifier.Verify(context.Background(), ExecutionTask{
				Language: "python",
				TestCode: tc.testCode,
				Timeout:  tc.timeout,
			}, tc.candidate)
			if err != nil {
				t.Fatalf("Verify: %v", err)
			}
			if res.InfraErr {
				t.Fatalf("InfraErr=true for candidate %s error, want false (diagnostics=%q)", tc.name, res.Diagnostics)
			}
		})
	}
}
