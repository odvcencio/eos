package evalfrontier

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"
)

func TestDefaultFrontier2026Baselines(t *testing.T) {
	baselines := DefaultFrontier2026Baselines()
	if len(baselines) == 0 {
		t.Fatal("DefaultFrontier2026Baselines returned no entries")
	}
	if len(baselines) != 10 {
		t.Fatalf("got %d baselines want 10", len(baselines))
	}
	byModel := map[string]FrontierBaseline{}
	for _, b := range baselines {
		byModel[b.Model] = b
		if b.Year != 2026 {
			t.Fatalf("%s: Year = %d want 2026", b.Model, b.Year)
		}
		if b.Source != "2026-frontier-benchmarks" {
			t.Fatalf("%s: Source = %q want 2026-frontier-benchmarks", b.Model, b.Source)
		}
	}

	inkling, ok := byModel["Inkling-2-Mini (Upstream External Target)"]
	if !ok {
		t.Fatal("missing Inkling-2-Mini (Upstream External Target)")
	}
	if inkling.Provider != "Thinking Machines" {
		t.Fatalf("Inkling provider = %q", inkling.Provider)
	}
	requireApprox(t, inkling.ResidentGiB, 10.42, "Inkling ResidentGiB")
	requireApprox(t, inkling.DeepSWE, 48.2, "Inkling DeepSWE")
	requireApprox(t, inkling.SWEBenchProV2Hard, 77.9, "Inkling SWEBenchProV2Hard")
	requireApprox(t, inkling.TerminalBench21, 71.6, "Inkling TerminalBench21")
	requireApprox(t, inkling.FrontierCodeV2, 15.1, "Inkling FrontierCodeV2")
	requireApprox(t, inkling.MCPAtlas, 82.7, "Inkling MCPAtlas")

	qwen, ok := byModel["Qwen3.8-27B"]
	if !ok {
		t.Fatal("missing Qwen3.8-27B")
	}
	if qwen.Provider != "Qwen" || qwen.ParamsBillions != 27 || qwen.ActiveParamsBillions != 27 {
		t.Fatalf("bad Qwen3.8-27B: %+v", qwen)
	}
	requireApprox(t, qwen.DeepSWE, 42.2, "Qwen3.8-27B DeepSWE")
	requireApprox(t, qwen.SWEBenchProV2Hard, 73.8, "Qwen3.8-27B SWEBenchProV2Hard")
	requireApprox(t, qwen.TerminalBench21, 73.0, "Qwen3.8-27B TerminalBench21")
	requireApprox(t, qwen.FrontierCodeV2, 6.1, "Qwen3.8-27B FrontierCodeV2")
	requireApprox(t, qwen.MCPAtlas, 77.3, "Qwen3.8-27B MCPAtlas")

	type want struct {
		provider string
		check    func(t *testing.T, b FrontierBaseline)
	}
	expected := map[string]want{
		"Qwen3.8-Max": {provider: "Qwen", check: func(t *testing.T, b FrontierBaseline) {
			requireApprox(t, b.TerminalBench21, 86.6, "Qwen3.8-Max TerminalBench21")
		}},
		"Qwen4-35B-A3B": {provider: "Qwen", check: func(t *testing.T, b FrontierBaseline) {
			requireApprox(t, b.ParamsBillions, 35, "Qwen4-35B-A3B ParamsBillions")
			requireApprox(t, b.ActiveParamsBillions, 3, "Qwen4-35B-A3B ActiveParamsBillions")
			requireApprox(t, b.ResidentGiB, 13.96, "Qwen4-35B-A3B ResidentGiB")
			requireApprox(t, b.DeepSWE, 61.8, "Qwen4-35B-A3B DeepSWE")
			requireApprox(t, b.TerminalBench41, 21.2, "Qwen4-35B-A3B TerminalBench41")
		}},
		"o4-mini (High)": {provider: "OpenAI", check: func(t *testing.T, b FrontierBaseline) {
			requireApprox(t, b.LiveCodeBenchV6, 80.2, "o4-mini LiveCodeBenchV6")
			requireApprox(t, b.AiderPolyglot, 72.0, "o4-mini AiderPolyglot")
		}},
		"DeepSeek-R1-0528": {provider: "DeepSeek", check: func(t *testing.T, b FrontierBaseline) {
			requireApprox(t, b.LiveCodeBenchV6, 73.1, "DeepSeek-R1-0528 LiveCodeBenchV6")
			requireApprox(t, b.AiderPolyglot, 71.4, "DeepSeek-R1-0528 AiderPolyglot")
		}},
		"Gemini 3.8 Flash": {provider: "Google", check: func(t *testing.T, b FrontierBaseline) {
			requireApprox(t, b.TerminalBench21, 89.4, "Gemini 3.8 Flash TerminalBench21")
		}},
		"Sonnet 5.5 Max": {provider: "Anthropic", check: func(t *testing.T, b FrontierBaseline) {
			requireApprox(t, b.TerminalBench41, 63.9, "Sonnet 5.5 Max TerminalBench41")
		}},
		"GPT-6.2 Sol Max": {provider: "OpenAI", check: func(t *testing.T, b FrontierBaseline) {
			requireApprox(t, b.TerminalBench41, 61.5, "GPT-6.2 Sol Max TerminalBench41")
		}},
	}
	for model, w := range expected {
		b, ok := byModel[model]
		if !ok {
			t.Fatalf("missing baseline %s", model)
		}
		if b.Provider != w.provider {
			t.Fatalf("%s provider = %q want %q", model, b.Provider, w.provider)
		}
		w.check(t, b)
	}

	// DeepSeek-V4 Flash: verified entry only — no invented scores.
	flash, ok := byModel["DeepSeek-V4 Flash"]
	if !ok {
		t.Fatal("missing DeepSeek-V4 Flash")
	}
	if flash.Provider != "DeepSeek" || flash.Source != "2026-frontier-benchmarks" {
		t.Fatalf("bad DeepSeek-V4 Flash: %+v", flash)
	}
	if flash.DeepSWE != 0 || flash.SWEBenchProV2Hard != 0 || flash.TerminalBench21 != 0 ||
		flash.TerminalBench41 != 0 || flash.LiveCodeBenchV6 != 0 || flash.AiderPolyglot != 0 ||
		flash.BigCodeBenchHard != 0 || flash.FrontierCodeV2 != 0 || flash.MCPAtlas != 0 ||
		flash.HumanEvalPlus != 0 || flash.MBPPPlus != 0 {
		t.Fatalf("DeepSeek-V4 Flash must leave unverified metrics at 0: %+v", flash)
	}

	baselines[0].DeepSWE = -1
	if again := DefaultFrontier2026Baselines(); again[0].DeepSWE == -1 {
		t.Fatal("DefaultFrontier2026Baselines should return a fresh slice")
	}
}

func TestCanonicalSuite2026Aliases(t *testing.T) {
	cases := map[string]string{
		// LiveCodeBench
		SuiteLiveCodeBench: SuiteLiveCodeBench,
		"livecodebench_v6": SuiteLiveCodeBench,
		"lcb":              SuiteLiveCodeBench,
		"live_code_bench_v6": SuiteLiveCodeBench,
		// BigCodeBench Hard
		SuiteBigCodeBenchHard: SuiteBigCodeBenchHard,
		"bigcodebench":        SuiteBigCodeBenchHard,
		"bcb":                 SuiteBigCodeBenchHard,
		"bcb_hard":            SuiteBigCodeBenchHard,
		"big_code_bench_hard": SuiteBigCodeBenchHard,
		// Aider Polyglot
		SuiteAiderPolyglot:   SuiteAiderPolyglot,
		"aider":              SuiteAiderPolyglot,
		"aider_polyglot_225": SuiteAiderPolyglot,
		// DeepSWE
		SuiteDeepSWE:    SuiteDeepSWE,
		"deep_swe":      SuiteDeepSWE,
		"deepswe_v1.1":  SuiteDeepSWE,
		// SWE-bench Pro V2
		SuiteSWEBenchProV2:        SuiteSWEBenchProV2,
		"swe_bench_pro_v2":        SuiteSWEBenchProV2,
		"swebench_pro":            SuiteSWEBenchProV2,
		"swe_bench_pro_v2_hard":   SuiteSWEBenchProV2,
		// Terminal-Bench
		SuiteTerminalBench:      SuiteTerminalBench,
		"tbench":                SuiteTerminalBench,
		"terminal_bench_4.1":    SuiteTerminalBench,
		"terminal_bench_2.1":    SuiteTerminalBench,
		// CodeFresh 2026Q4
		SuiteCodeFresh2026Q4:   SuiteCodeFresh2026Q4,
		"codefresh":            SuiteCodeFresh2026Q4,
		"eos_codefresh_2026q4": SuiteCodeFresh2026Q4,
	}
	for in, want := range cases {
		if got := canonicalSuite(in); got != want {
			t.Errorf("canonicalSuite(%q) = %q want %q", in, got, want)
		}
	}
	// Pre-existing suites must be unchanged.
	if got := canonicalSuite("humaneval_plus"); got != SuiteHumanEvalPlus {
		t.Errorf("canonicalSuite(humaneval_plus) = %q", got)
	}
	if got := canonicalSuite("mbpp_plus"); got != SuiteMBPPPlus {
		t.Errorf("canonicalSuite(mbpp_plus) = %q", got)
	}
	if got := canonicalSuite("bfcl"); got != SuiteBFCL {
		t.Errorf("canonicalSuite(bfcl) = %q", got)
	}
}

func TestFrontierTask2026JSONFields(t *testing.T) {
	var task FrontierTask
	data := `{"id":"lcb1","suite":"livecodebench_v6","language":"python","prompt":"read stdin","stdin":"hello\n","expected_stdout":"HELLO","timeout_seconds":7}`
	if err := json.Unmarshal([]byte(data), &task); err != nil {
		t.Fatalf("UnmarshalJSON: %v", err)
	}
	if task.Stdin != "hello\n" {
		t.Fatalf("Stdin = %q want %q", task.Stdin, "hello\n")
	}
	if task.ExpectedStdout != "HELLO" {
		t.Fatalf("ExpectedStdout = %q", task.ExpectedStdout)
	}
	if task.TimeoutSeconds != 7 {
		t.Fatalf("TimeoutSeconds = %d want 7", task.TimeoutSeconds)
	}
}

func TestRunVerificationStdinExpectedStdout(t *testing.T) {
	requirePython(t)
	code := "import sys\nprint(sys.stdin.read().upper().strip())\n"
	passTask := FrontierTask{
		ID:             "stdin-pass",
		Suite:          SuiteLiveCodeBench,
		Language:       "python",
		Stdin:          "hello\n",
		ExpectedStdout: "HELLO",
		TimeoutSeconds: 5,
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if !runVerification(ctx, EvalConfig{}, passTask, code) {
		t.Fatal("runVerification with matching stdin/expected_stdout should pass")
	}

	failTask := passTask
	failTask.ID = "stdin-fail"
	failTask.ExpectedStdout = "WRONG"
	if runVerification(ctx, EvalConfig{}, failTask, code) {
		t.Fatal("runVerification with wrong expected_stdout should fail")
	}

	// A program that exits non-zero must fail even if stdout matches.
	badCode := "import sys\nprint('HELLO')\nsys.exit(1)\n"
	if runVerification(ctx, EvalConfig{}, passTask, badCode) {
		t.Fatal("runVerification with non-zero exit should fail")
	}
}

func TestBuild2026Scoreboard(t *testing.T) {
	reports := []ModelReport{
		{
			ModelName:     "candidate",
			HumanEvalPlus: 87.2,
			MBPPPlus:      75,
			Extra: map[string]float64{
				"suite_" + SuiteDeepSWE:            48.2,
				"suite_" + SuiteLiveCodeBench:      80.2,
				"suite_" + SuiteSWEBenchProV2:      77.9,
				"suite_" + SuiteTerminalBench:      71.6,
				"suite_" + SuiteCodeFresh2026Q4:    55.5,
				"suite_" + SuiteAiderPolyglot:      72.0,
				"suite_" + SuiteBigCodeBenchHard:   40.0,
			},
		},
		{
			ModelName: "second",
			Extra: map[string]float64{
				"suite_" + SuiteDeepSWE: 42.2,
			},
		},
	}
	baselines := DefaultFrontier2026Baselines()
	sb := Build2026Scoreboard(reports, baselines)

	if len(sb.Models) != 2 {
		t.Fatalf("got %d model rows want 2", len(sb.Models))
	}
	if len(sb.Baselines) != 10 {
		t.Fatalf("got %d baselines want 10", len(sb.Baselines))
	}
	if len(sb.References) != 10 {
		t.Fatalf("got %d reference rows want 10", len(sb.References))
	}
	if len(sb.Rows) != 12 {
		t.Fatalf("got %d rows want 12 (2 models + 10 references)", len(sb.Rows))
	}
	if sb.FrontierRef == "" || sb.GeneratedAt.IsZero() {
		t.Fatal("scoreboard metadata missing")
	}
	if len(sb.Suites) == 0 {
		t.Fatal("scoreboard suites missing")
	}
	for _, want := range []string{SuiteLiveCodeBench, SuiteDeepSWE, SuiteSWEBenchProV2, SuiteTerminalBench, SuiteCodeFresh2026Q4} {
		found := false
		for _, s := range sb.Suites {
			if s == want {
				found = true
				break
			}
		}
		if !found {
			t.Fatalf("scoreboard suites missing %q", want)
		}
	}

	first := sb.Models[0]
	if first.Model != "candidate" {
		t.Fatalf("first model = %q", first.Model)
	}
	requireApprox(t, first.Suites[SuiteDeepSWE], 48.2, "candidate suite_deepswe")
	requireApprox(t, first.Suites[SuiteLiveCodeBench], 80.2, "candidate suite_livecodebench")
	requireApprox(t, first.Suites[SuiteSWEBenchProV2], 77.9, "candidate suite_swebench_pro_v2")
	requireApprox(t, first.Suites[SuiteTerminalBench], 71.6, "candidate suite_terminal_bench")
	requireApprox(t, first.Suites[SuiteCodeFresh2026Q4], 55.5, "candidate suite_codefresh_2026q4")
	requireApprox(t, first.Suites[SuiteAiderPolyglot], 72.0, "candidate suite_aider_polyglot")
	requireApprox(t, first.Suites[SuiteBigCodeBenchHard], 40.0, "candidate suite_bigcodebench_hard")
	// Fallbacks from the typed fields when no suite_* entry is present.
	requireApprox(t, first.Suites[SuiteHumanEvalPlus], 87.2, "candidate suite_humaneval_plus fallback")
	requireApprox(t, first.Suites[SuiteMBPPPlus], 75, "candidate suite_mbpp_plus fallback")
	// Scalar mirrors.
	requireApprox(t, first.DeepSWE, 48.2, "candidate DeepSWE")
	requireApprox(t, first.LiveCodeBenchV6, 80.2, "candidate LiveCodeBenchV6")
	requireApprox(t, first.SWEBenchProV2Hard, 77.9, "candidate SWEBenchProV2Hard")
	requireApprox(t, first.HumanEvalPlus, 87.2, "candidate HumanEvalPlus")
	requireApprox(t, first.MBPPPlus, 75, "candidate MBPPPlus")

	requireApprox(t, sb.Models[1].Suites[SuiteDeepSWE], 42.2, "second suite_deepswe")

	// Reference rows carry the verified 2026 figures.
	var inkling *Frontier2026Row
	for i := range sb.References {
		if sb.References[i].Model == "Inkling-2-Mini (Upstream External Target)" {
			inkling = &sb.References[i]
			break
		}
	}
	if inkling == nil {
		t.Fatal("missing Inkling reference row")
	}
	requireApprox(t, inkling.DeepSWE, 48.2, "reference Inkling DeepSWE")
	requireApprox(t, inkling.Suites[SuiteDeepSWE], 48.2, "reference Inkling Suites[deepswe]")
	if !inkling.IsReference {
		t.Fatal("Inkling row should be marked as reference")
	}

	// Inputs must not be mutated.
	if reports[0].Extra["suite_"+SuiteDeepSWE] != 48.2 {
		t.Fatal("Build2026Scoreboard mutated its input reports")
	}
	if baselines[0].DeepSWE != 48.2 {
		t.Fatal("Build2026Scoreboard mutated its input baselines")
	}

	// Nil baselines fall back to the 2026 defaults.
	sbDefault := Build2026Scoreboard(reports, nil)
	if len(sbDefault.Baselines) != 10 || len(sbDefault.References) != 10 {
		t.Fatalf("nil baselines: got %d baselines / %d references want 10/10", len(sbDefault.Baselines), len(sbDefault.References))
	}

	if !strings.Contains(sb.Markdown, "candidate") || !strings.Contains(sb.Markdown, "Inkling-2-Mini") {
		t.Fatalf("markdown missing expected rows:\n%s", sb.Markdown)
	}
}
