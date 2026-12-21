package eosruntime

import (
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"go/parser"
	gotoken "go/token"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

// ExecutionTask describes one isolated code-execution verification job.
type ExecutionTask struct {
	Language       string
	Prompt         string
	TestCode       string
	Stdin          string
	ExpectedStdout string
	Timeout        time.Duration
}

// ExecutionResult summarizes the parse/compile/run outcome for a candidate.
type ExecutionResult struct {
	ParseOK      bool
	CompileOK    bool
	TestsPassed  int
	TestsTotal   int
	RegressionOK bool
	TimedOut     bool
	InfraErr     bool
	BehaviorHash [32]byte
	Diagnostics  string
	PatchBytes   int
}

// ExecutionVerifier verifies a candidate program against an ExecutionTask.
type ExecutionVerifier interface {
	Verify(ctx context.Context, task ExecutionTask, candidate string) (ExecutionResult, error)
}

// SubprocessExecutionVerifier runs candidates in isolated temp directories
// via local interpreters/compilers. It is intended for trusted local
// verification workloads (unit tests / RLVR on a development host), not as a
// hardened multi-tenant sandbox.
type SubprocessExecutionVerifier struct{}

// Verify extracts any fenced code block, syntax-checks it, writes it (plus
// TestCode when present) into a fresh os.MkdirTemp directory that is always
// removed afterwards, and runs it under a timeout context.
func (SubprocessExecutionVerifier) Verify(ctx context.Context, task ExecutionTask, candidate string) (ExecutionResult, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	res := ExecutionResult{PatchBytes: len(candidate)}
	code, fencedLang := extractExecutionCode(candidate)

	lang := normalizeExecutionLanguage(task.Language)
	if lang == "" {
		lang = normalizeExecutionLanguage(fencedLang)
	}
	if lang == "" {
		lang = inferExecutionLanguage(code)
	}

	timeout := task.Timeout
	if timeout <= 0 {
		timeout = 5 * time.Second
	}

	dir, err := os.MkdirTemp("", "eos-exec-*")
	if err != nil {
		res.InfraErr = true
		return res, fmt.Errorf("create execution temp dir: %w", err)
	}
	defer os.RemoveAll(dir)

	if strings.TrimSpace(code) == "" {
		res.Diagnostics = "empty candidate"
		res.BehaviorHash = computeExecutionBehaviorHash("empty", "", res.Diagnostics, dir)
		return res, nil
	}

	switch lang {
	case "python":
		return verifyPythonExecution(ctx, dir, task, code, timeout, res)
	case "go":
		return verifyGoExecution(ctx, dir, task, code, timeout, res)
	case "sh", "bash":
		return verifyShellExecution(ctx, dir, task, code, lang, timeout, res)
	default:
		res.Diagnostics = fmt.Sprintf("unsupported execution language %q", task.Language)
		res.BehaviorHash = computeExecutionBehaviorHash("unsupported_language", "", res.Diagnostics, dir)
		return res, fmt.Errorf("unsupported execution language %q", task.Language)
	}
}

type execRunOutcome struct {
	stdout   string
	stderr   string
	exitCode int
	timedOut bool
	runErr   error // non-nil when the process exited non-zero or failed to start
}

// limitedBuffer caps captured subprocess output so a runaway candidate cannot
// exhaust memory while it is being timed out.
type limitedBuffer struct {
	buf bytes.Buffer
	max int
}

func (b *limitedBuffer) Write(p []byte) (int, error) {
	if b.buf.Len() < b.max {
		remaining := b.max - b.buf.Len()
		if len(p) > remaining {
			_, _ = b.buf.Write(p[:remaining])
		} else {
			_, _ = b.buf.Write(p)
		}
	}
	return len(p), nil
}

func (b *limitedBuffer) String() string { return b.buf.String() }

func runExecutionCommand(ctx context.Context, dir, stdin, name string, args ...string) execRunOutcome {
	cmd := exec.CommandContext(ctx, name, args...)
	configureExecutionCmdGroup(cmd)
	cmd.Dir = dir
	cmd.Stdin = strings.NewReader(stdin)
	var stdoutBuf, stderrBuf limitedBuffer
	stdoutBuf.max = 1 << 20
	stderrBuf.max = 1 << 20
	cmd.Stdout = &stdoutBuf
	cmd.Stderr = &stderrBuf
	err := cmd.Run()
	out := execRunOutcome{
		stdout:   stdoutBuf.String(),
		stderr:   stderrBuf.String(),
		timedOut: errors.Is(ctx.Err(), context.DeadlineExceeded),
		runErr:   err,
	}
	if err == nil {
		out.exitCode = 0
	} else {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			out.exitCode = exitErr.ExitCode()
		} else {
			out.exitCode = -1
		}
	}
	if out.timedOut {
		out.exitCode = -1
	}
	return out
}

func normalizeExecutionOutput(s string) string {
	s = strings.ReplaceAll(s, "\r\n", "\n")
	s = strings.ReplaceAll(s, "\r", "\n")
	lines := strings.Split(s, "\n")
	for i := range lines {
		lines[i] = strings.TrimRight(lines[i], " \t")
	}
	return strings.TrimSpace(strings.Join(lines, "\n"))
}

func computeExecutionBehaviorHash(exitState, stdout, stderr, dir string) [32]byte {
	normOut := normalizeExecutionOutput(stdout)
	normErr := normalizeExecutionOutput(stderr)
	if dir != "" {
		normOut = strings.ReplaceAll(normOut, dir, "<tmp>")
		normErr = strings.ReplaceAll(normErr, dir, "<tmp>")
	}
	h := sha256.New()
	fmt.Fprintf(h, "exit:%s\nstdout:%s\nstderr:%s\n", exitState, normOut, normErr)
	var sum [32]byte
	copy(sum[:], h.Sum(nil))
	return sum
}

func executionExitState(out execRunOutcome) string {
	if out.timedOut {
		return "timeout"
	}
	if out.runErr != nil && out.exitCode < 0 {
		return "start_error"
	}
	return strconv.Itoa(out.exitCode)
}

func truncateExecutionDiagnostics(s string) string {
	const maxDiagnostics = 8192
	s = strings.TrimSpace(s)
	if len(s) <= maxDiagnostics {
		return s
	}
	return s[:maxDiagnostics] + "\n...[truncated]"
}

func combineExecutionDiagnostics(stdout, stderr string) string {
	parts := make([]string, 0, 2)
	if trimmed := strings.TrimSpace(stdout); trimmed != "" {
		parts = append(parts, trimmed)
	}
	if trimmed := strings.TrimSpace(stderr); trimmed != "" {
		parts = append(parts, trimmed)
	}
	return truncateExecutionDiagnostics(strings.Join(parts, "\n"))
}

// applyExecutionRunOutcome folds a finished run into res: it sets TimedOut,
// Diagnostics, BehaviorHash, RegressionOK and the test counts.
func applyExecutionRunOutcome(res *ExecutionResult, task ExecutionTask, out execRunOutcome, dir string) {
	if out.timedOut {
		res.TimedOut = true
	}
	res.BehaviorHash = computeExecutionBehaviorHash(executionExitState(out), out.stdout, out.stderr, dir)

	hasTests := strings.TrimSpace(task.TestCode) != ""
	hasExpected := task.ExpectedStdout != "" && !hasTests

	if out.timedOut {
		res.RegressionOK = false
		if hasTests || hasExpected {
			res.TestsTotal = 1
			res.TestsPassed = 0
		}
		res.Diagnostics = truncateExecutionDiagnostics(combineExecutionDiagnostics(out.stdout, out.stderr))
		if res.Diagnostics == "" {
			res.Diagnostics = "execution timed out"
		}
		return
	}
	if out.runErr != nil {
		if out.exitCode < 0 || errors.Is(out.runErr, exec.ErrNotFound) {
			res.InfraErr = true
		}
		res.RegressionOK = false
		if hasTests || hasExpected {
			res.TestsTotal = 1
			res.TestsPassed = 0
		}
		res.Diagnostics = combineExecutionDiagnostics(out.stdout, out.stderr)
		if res.Diagnostics == "" {
			res.Diagnostics = fmt.Sprintf("exit code %d", out.exitCode)
		}
		return
	}

	// Clean exit.
	if hasTests {
		res.TestsTotal = 1
		res.TestsPassed = 1
		res.RegressionOK = true
	} else if task.ExpectedStdout != "" {
		res.TestsTotal = 1
		if normalizeExecutionOutput(out.stdout) == normalizeExecutionOutput(task.ExpectedStdout) {
			res.TestsPassed = 1
			res.RegressionOK = true
		} else {
			res.TestsPassed = 0
			res.RegressionOK = false
			got := truncateExecutionDiagnostics(normalizeExecutionOutput(out.stdout))
			want := truncateExecutionDiagnostics(normalizeExecutionOutput(task.ExpectedStdout))
			res.Diagnostics = fmt.Sprintf("stdout mismatch: got %q want %q", got, want)
			return
		}
	} else {
		res.RegressionOK = true
	}
	if trimmed := strings.TrimSpace(out.stderr); trimmed != "" {
		res.Diagnostics = truncateExecutionDiagnostics(trimmed)
	}
}

func extractExecutionCode(candidate string) (string, string) {
	s := candidate
	if idx := strings.LastIndex(s, "</think>"); idx >= 0 {
		s = s[idx+len("</think>"):]
	}
	if idx := strings.Index(s, "```"); idx >= 0 {
		rest := s[idx+3:]
		lang := ""
		body := rest
		if nl := strings.IndexByte(rest, '\n'); nl >= 0 {
			header := strings.TrimSpace(rest[:nl])
			if fields := strings.Fields(header); len(fields) > 0 {
				lang = fields[0]
			}
			body = rest[nl+1:]
		}
		if end := strings.Index(body, "```"); end >= 0 {
			body = body[:end]
		}
		return strings.TrimRight(body, "\n"), lang
	}
	return strings.TrimSpace(s), ""
}

func normalizeExecutionLanguage(lang string) string {
	switch strings.ToLower(strings.TrimSpace(lang)) {
	case "":
		return ""
	case "python", "python3", "py", "python-3":
		return "python"
	case "go", "golang":
		return "go"
	case "sh", "shell":
		return "sh"
	case "bash":
		return "bash"
	default:
		return strings.ToLower(strings.TrimSpace(lang))
	}
}

func inferExecutionLanguage(code string) string {
	if strings.Contains(code, "#!/bin/bash") {
		return "bash"
	}
	if strings.Contains(code, "#!/bin/sh") {
		return "sh"
	}
	if strings.Contains(code, "package ") && strings.Contains(code, "func main") {
		return "go"
	}
	// Python is the default for bare snippets.
	return "python"
}

func lookupInterpreter(names ...string) (string, error) {
	var lastErr error
	for _, name := range names {
		path, err := exec.LookPath(name)
		if err == nil {
			return path, nil
		}
		lastErr = err
	}
	return "", fmt.Errorf("interpreter %q not found: %w", strings.Join(names, "/"), lastErr)
}

func writeExecutionFile(path, content string) error {
	return os.WriteFile(path, []byte(content), 0o644)
}

func verifyPythonExecution(ctx context.Context, dir string, task ExecutionTask, code string, timeout time.Duration, res ExecutionResult) (ExecutionResult, error) {
	interp, err := lookupInterpreter("python3", "python")
	if err != nil {
		res.InfraErr = true
		res.Diagnostics = err.Error()
		res.BehaviorHash = computeExecutionBehaviorHash("start_error", "", err.Error(), dir)
		return res, err
	}
	srcPath := filepath.Join(dir, "solution.py")
	if werr := writeExecutionFile(srcPath, code); werr != nil {
		res.InfraErr = true
		return res, fmt.Errorf("write python source: %w", werr)
	}

	compileCtx, cancel := context.WithTimeout(ctx, timeout)
	compOut := runExecutionCommand(compileCtx, dir, "", interp, "-m", "py_compile", srcPath)
	cancel()
	if compOut.timedOut {
		res.TimedOut = true
		res.Diagnostics = combineExecutionDiagnostics(compOut.stdout, compOut.stderr)
		if res.Diagnostics == "" {
			res.Diagnostics = "compile timed out"
		}
		res.BehaviorHash = computeExecutionBehaviorHash("timeout", compOut.stdout, compOut.stderr, dir)
		return res, nil
	}
	if compOut.runErr != nil {
		if compOut.exitCode < 0 || errors.Is(compOut.runErr, exec.ErrNotFound) {
			res.InfraErr = true
		}
		res.ParseOK = false
		res.CompileOK = false
		res.Diagnostics = combineExecutionDiagnostics(compOut.stdout, compOut.stderr)
		if res.Diagnostics == "" {
			res.Diagnostics = fmt.Sprintf("py_compile exit code %d", compOut.exitCode)
		}
		res.BehaviorHash = computeExecutionBehaviorHash(executionExitState(compOut), compOut.stdout, compOut.stderr, dir)
		return res, nil
	}
	res.ParseOK = true
	res.CompileOK = true

	runContent := code
	if strings.TrimSpace(task.TestCode) != "" {
		runContent = code + "\n\n" + task.TestCode
	}
	runPath := filepath.Join(dir, "run.py")
	if werr := writeExecutionFile(runPath, runContent); werr != nil {
		return res, fmt.Errorf("write python run file: %w", werr)
	}

	runCtx, runCancel := context.WithTimeout(ctx, timeout)
	out := runExecutionCommand(runCtx, dir, task.Stdin, interp, runPath)
	runCancel()
	applyExecutionRunOutcome(&res, task, out, dir)
	return res, nil
}

func verifyShellExecution(ctx context.Context, dir string, task ExecutionTask, code, lang string, timeout time.Duration, res ExecutionResult) (ExecutionResult, error) {
	shell := lang
	interp, err := lookupInterpreter(shell)
	if err != nil {
		// Fall back to the other POSIX shell spelling.
		alt := "sh"
		if shell == "sh" {
			alt = "bash"
		}
		interp, err = lookupInterpreter(alt)
		if err != nil {
			res.InfraErr = true
			res.Diagnostics = err.Error()
			res.BehaviorHash = computeExecutionBehaviorHash("start_error", "", err.Error(), dir)
			return res, err
		}
		shell = alt
	}
	srcPath := filepath.Join(dir, "script.sh")
	if werr := writeExecutionFile(srcPath, code); werr != nil {
		return res, fmt.Errorf("write shell source: %w", werr)
	}

	syntaxCtx, cancel := context.WithTimeout(ctx, timeout)
	synOut := runExecutionCommand(syntaxCtx, dir, "", interp, "-n", srcPath)
	cancel()
	if synOut.timedOut {
		res.TimedOut = true
		res.Diagnostics = "syntax check timed out"
		res.BehaviorHash = computeExecutionBehaviorHash("timeout", synOut.stdout, synOut.stderr, dir)
		return res, nil
	}
	if synOut.runErr != nil {
		if synOut.exitCode < 0 || errors.Is(synOut.runErr, exec.ErrNotFound) {
			res.InfraErr = true
		}
		res.ParseOK = false
		res.CompileOK = false
		res.Diagnostics = combineExecutionDiagnostics(synOut.stdout, synOut.stderr)
		if res.Diagnostics == "" {
			res.Diagnostics = fmt.Sprintf("%s -n exit code %d", shell, synOut.exitCode)
		}
		res.BehaviorHash = computeExecutionBehaviorHash(executionExitState(synOut), synOut.stdout, synOut.stderr, dir)
		return res, nil
	}
	res.ParseOK = true
	res.CompileOK = true

	runContent := code
	if strings.TrimSpace(task.TestCode) != "" {
		runContent = code + "\n" + task.TestCode
	}
	runPath := filepath.Join(dir, "run.sh")
	if werr := writeExecutionFile(runPath, runContent); werr != nil {
		return res, fmt.Errorf("write shell run file: %w", werr)
	}

	runCtx, runCancel := context.WithTimeout(ctx, timeout)
	out := runExecutionCommand(runCtx, dir, task.Stdin, interp, runPath)
	runCancel()
	applyExecutionRunOutcome(&res, task, out, dir)
	return res, nil
}

func verifyGoExecution(ctx context.Context, dir string, task ExecutionTask, code string, timeout time.Duration, res ExecutionResult) (ExecutionResult, error) {
	fset := gotoken.NewFileSet()
	parsed, perr := parser.ParseFile(fset, "main.go", code, parser.AllErrors)
	if perr != nil {
		res.ParseOK = false
		res.CompileOK = false
		res.Diagnostics = truncateExecutionDiagnostics(perr.Error())
		res.BehaviorHash = computeExecutionBehaviorHash("parse_error", "", res.Diagnostics, dir)
		return res, nil
	}
	res.ParseOK = true
	pkgName := parsed.Name.Name
	isMain := pkgName == "main"

	testCode := task.TestCode
	isTestFile := strings.TrimSpace(testCode) != "" && strings.Contains(testCode, "package ") && strings.Contains(testCode, "func Test")
	hasPackageCode := strings.TrimSpace(testCode) != "" && strings.Contains(testCode, "package ")

	candName := "solution.go"
	if isMain {
		candName = "main.go"
	}
	candContent := code
	if strings.TrimSpace(testCode) != "" && !hasPackageCode {
		// Plain snippet (e.g. extra statements / func main for a main package):
		// append it to the candidate file.
		candContent = code + "\n" + testCode
	}
	candPath := filepath.Join(dir, candName)
	if werr := writeExecutionFile(candPath, candContent); werr != nil {
		return res, fmt.Errorf("write go source: %w", werr)
	}
	if isTestFile {
		testName := "solution_test.go"
		if isMain {
			testName = "main_test.go"
		}
		if werr := writeExecutionFile(filepath.Join(dir, testName), testCode); werr != nil {
			return res, fmt.Errorf("write go test file: %w", werr)
		}
	} else if hasPackageCode {
		if werr := writeExecutionFile(filepath.Join(dir, "extra.go"), testCode); werr != nil {
			return res, fmt.Errorf("write go extra file: %w", werr)
		}
	}

	needsModule := isTestFile || hasPackageCode
	if needsModule {
		modCtx, modCancel := context.WithTimeout(ctx, timeout)
		_ = runExecutionCommand(modCtx, dir, "", "go", "mod", "init", "eosexec")
		modCancel()
	}

	// Compile step.
	var buildOut execRunOutcome
	buildCtx, buildCancel := context.WithTimeout(ctx, timeout)
	if isTestFile {
		buildOut = runExecutionCommand(buildCtx, dir, "", "go", "test", "-c", "-o", "testbin", ".")
	} else if needsModule {
		if isMain {
			buildOut = runExecutionCommand(buildCtx, dir, "", "go", "build", "-o", "prog", ".")
		} else {
			buildOut = runExecutionCommand(buildCtx, dir, "", "go", "build", ".")
		}
	} else if isMain {
		buildOut = runExecutionCommand(buildCtx, dir, "", "go", "build", "-o", "prog", candName)
	} else {
		buildOut = runExecutionCommand(buildCtx, dir, "", "go", "build", candName)
	}
	buildCancel()

	if buildOut.timedOut {
		res.TimedOut = true
		res.Diagnostics = combineExecutionDiagnostics(buildOut.stdout, buildOut.stderr)
		if res.Diagnostics == "" {
			res.Diagnostics = "go build timed out"
		}
		res.BehaviorHash = computeExecutionBehaviorHash("timeout", buildOut.stdout, buildOut.stderr, dir)
		return res, nil
	}
	if buildOut.runErr != nil {
		if buildOut.exitCode < 0 || errors.Is(buildOut.runErr, exec.ErrNotFound) {
			res.InfraErr = true
		}
		res.CompileOK = false
		res.Diagnostics = combineExecutionDiagnostics(buildOut.stdout, buildOut.stderr)
		if res.Diagnostics == "" {
			res.Diagnostics = fmt.Sprintf("go build exit code %d", buildOut.exitCode)
		}
		res.BehaviorHash = computeExecutionBehaviorHash(executionExitState(buildOut), buildOut.stdout, buildOut.stderr, dir)
		return res, nil
	}
	res.CompileOK = true

	if isTestFile {
		runCtx, runCancel := context.WithTimeout(ctx, timeout)
		out := runExecutionCommand(runCtx, dir, task.Stdin, filepath.Join(dir, "testbin"), "-test.v")
		runCancel()
		applyExecutionRunOutcome(&res, task, out, dir)
		// Refine counts from -test.v PASS/FAIL lines when available.
		passed, failed := 0, 0
		for _, line := range strings.Split(out.stdout, "\n") {
			trimmed := strings.TrimSpace(line)
			if strings.HasPrefix(trimmed, "--- PASS") {
				passed++
			} else if strings.HasPrefix(trimmed, "--- FAIL") {
				failed++
			}
		}
		if passed+failed > 0 {
			res.TestsTotal = passed + failed
			res.TestsPassed = passed
			res.RegressionOK = out.runErr == nil && !out.timedOut
		}
		return res, nil
	}

	if !isMain && !hasPackageCode && strings.TrimSpace(task.TestCode) == "" {
		// Library package with nothing to run: a clean build is the check.
		// Behavior is characterized by the (empty) build output.
		res.BehaviorHash = computeExecutionBehaviorHash("0", buildOut.stdout, buildOut.stderr, dir)
		if strings.TrimSpace(task.ExpectedStdout) != "" {
			res.TestsTotal = 1
			res.TestsPassed = 0
			res.RegressionOK = false
			res.Diagnostics = "go library candidate produced no program output"
		} else {
			res.RegressionOK = true
		}
		return res, nil
	}
	binName := "prog"
	if !isMain && hasPackageCode {
		// extra.go may declare func main in a non-main package context; the
		// module build above already handled package main candidates. For a
		// non-main candidate with package TestCode there is no runnable
		// binary, so treat the clean build as regression-ok.
		res.BehaviorHash = computeExecutionBehaviorHash("0", buildOut.stdout, buildOut.stderr, dir)
		res.RegressionOK = true
		return res, nil
	}

	runCtx, runCancel := context.WithTimeout(ctx, timeout)
	out := runExecutionCommand(runCtx, dir, task.Stdin, filepath.Join(dir, binName))
	runCancel()
	applyExecutionRunOutcome(&res, task, out, dir)
	return res, nil
}

// ComputeRLVRReward combines format, compile, test-pass and regression signals
// into the RLVR reward 0.05*F + 0.10*C + 0.15*U + 0.70*H. An invalid
// environment (sandbox failure rather than a candidate failure) earns 0.
func ComputeRLVRReward(res ExecutionResult, formatValid, envValid bool) float64 {
	if !envValid {
		return 0
	}
	fv := 0.0
	if formatValid {
		fv = 1
	}
	cv := 0.0
	if res.CompileOK {
		cv = 1
	}
	u := 0.0
	if res.TestsTotal > 0 {
		u = float64(res.TestsPassed) / float64(res.TestsTotal)
		if u < 0 {
			u = 0
		}
		if u > 1 {
			u = 1
		}
	} else if res.CompileOK && res.RegressionOK {
		u = 1
	}
	h := 0.0
	if res.CompileOK && res.RegressionOK && (res.TestsTotal == 0 || res.TestsPassed == res.TestsTotal) {
		h = 1
	}
	reward := 0.05*fv + 0.10*cv + 0.15*u + 0.70*h
	if reward < 0 {
		return 0
	}
	if reward > 1 {
		return 1
	}
	return reward
}

// CodeTCandidateInput is one candidate plus its meta/logprob scores and
// execution outcome, as consumed by RankCodeTCandidates.
type CodeTCandidateInput struct {
	Candidate    string
	MetaScore    float64
	LogProbScore float64
	Exec         ExecutionResult
}

// CodeTScoredCandidate is a candidate's CodeT consensus fraction and combined
// score, indexed by the candidate's position in the input slice.
type CodeTScoredCandidate struct {
	Index         int
	ConsensusFrac float64
	CombinedScore float64
}

func executionVerificationScore(res ExecutionResult) float64 {
	if res.TimedOut {
		return 0
	}
	if res.TestsTotal > 0 {
		frac := float64(res.TestsPassed) / float64(res.TestsTotal)
		if frac < 0 {
			return 0
		}
		if frac > 1 {
			return 1
		}
		return frac
	}
	if res.RegressionOK {
		return 1
	}
	if res.CompileOK {
		return 0.5
	}
	return 0
}

func executionClusterEligible(res ExecutionResult) bool {
	if res.TimedOut {
		return false
	}
	if res.TestsTotal > 0 {
		return res.TestsPassed > 0 || res.CompileOK || res.RegressionOK
	}
	return res.CompileOK || res.RegressionOK || res.ParseOK
}

func normalizeCodeTScore(score float64) float64 {
	if math.IsNaN(score) || math.IsInf(score, 0) {
		return 0
	}
	if score < 0 {
		// Raw log-probabilities (negative) map monotonically into (0,1).
		return math.Exp(math.Max(score, -30))
	}
	if score > 1 {
		return 1
	}
	return score
}

// RankCodeTCandidates clusters passing/executable candidates by BehaviorHash
// (functionally identical programs share a hash) and ranks every candidate by
// 0.50*Ver + 0.20*Meta + 0.15*Consensus + 0.10*Regress + 0.05*LogProb,
// returning indices sorted descending by CombinedScore.
func RankCodeTCandidates(cands []CodeTCandidateInput) []CodeTScoredCandidate {
	if len(cands) == 0 {
		return nil
	}
	clusterSize := make(map[string]int)
	keys := make([]string, len(cands))
	for i, c := range cands {
		if !executionClusterEligible(c.Exec) {
			keys[i] = ""
			continue
		}
		var key string
		if c.Exec.BehaviorHash != ([32]byte{}) {
			key = fmt.Sprintf("hash:%x", c.Exec.BehaviorHash)
		} else {
			key = "candidate:" + strings.TrimSpace(c.Candidate)
		}
		keys[i] = key
		clusterSize[key]++
	}

	scored := make([]CodeTScoredCandidate, len(cands))
	for i, c := range cands {
		consensus := 0.0
		if keys[i] != "" {
			consensus = float64(clusterSize[keys[i]]) / float64(len(cands))
		}
		ver := executionVerificationScore(c.Exec)
		regress := 0.0
		if c.Exec.RegressionOK {
			regress = 1
		}
		combined := 0.50*ver +
			0.20*normalizeCodeTScore(c.MetaScore) +
			0.15*consensus +
			0.10*regress +
			0.05*normalizeCodeTScore(c.LogProbScore)
		scored[i] = CodeTScoredCandidate{
			Index:         i,
			ConsensusFrac: consensus,
			CombinedScore: combined,
		}
	}
	sort.SliceStable(scored, func(a, b int) bool {
		if scored[a].CombinedScore != scored[b].CombinedScore {
			return scored[a].CombinedScore > scored[b].CombinedScore
		}
		return scored[a].Index < scored[b].Index
	})
	return scored
}
