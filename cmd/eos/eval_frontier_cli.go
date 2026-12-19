package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"

	"m31labs.dev/eos/runtime/evalfrontier"
)

// runEvalFrontier handles eval-frontier subcommands.
func runEvalFrontier(args []string) error {
	if len(args) == 0 {
		return fmt.Errorf("usage: eos eval-frontier <run|compare|baselines> ...")
	}
	switch args[0] {
	case "run":
		return runEvalFrontierRun(args[1:])
	case "compare":
		return runEvalFrontierCompare(args[1:])
	case "baselines":
		return runEvalFrontierBaselines(args[1:])
	case "-h", "--help", "help":
		fmt.Fprintln(os.Stdout, "usage: eos eval-frontier <run|compare|baselines> ...")
		return nil
	default:
		return fmt.Errorf("usage: eos eval-frontier <run|compare|baselines>: unknown subcommand %q", args[0])
	}
}

// runEvalFrontierRun evaluates one endpoint.
func runEvalFrontierRun(args []string) error {
	fs := flag.NewFlagSet("eval-frontier run", flag.ContinueOnError)
	fs.SetOutput(flag.CommandLine.Output())
	endpoint := fs.String("endpoint", "http://127.0.0.1:18080", "endpoint base URL")
	model := fs.String("model", "", "model name")
	baseModel := fs.String("base-model", "", "base model name")
	class := fs.String("class", "", "model class")
	mode := fs.String("mode", "auto", "mode: auto|completion|chat")
	suite := fs.String("suite", "", "filter tasks by suite")
	tasksPath := fs.String("tasks", "", "frontier tasks JSON/JSONL path")
	vramGiB := fs.Float64("vram-gib", 0, "model VRAM in GiB")
	maxTokens := fs.Int("max-tokens", 384, "maximum generation tokens per task")
	concurrency := fs.Int("concurrency", 1, "maximum number of tasks to run concurrently")
	timeoutRaw := fs.String("timeout", "120", "per-task timeout in seconds or duration")
	outPath := fs.String("out", "", "write ModelReport JSON to path")
	jsonOut := fs.Bool("json", false, "print JSON report")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("usage: eos eval-frontier run [--endpoint URL] [--model NAME] [--base-model NAME] [--class CLASS] [--mode auto|completion|chat] [--suite SUITE] [--tasks PATH] [--vram-gib GIB] [--max-tokens N] [--concurrency N] [--timeout SECONDS|DURATION] [--out PATH] [--json]")
	}
	modeNorm := strings.ToLower(strings.TrimSpace(*mode))
	switch modeNorm {
	case "", "auto":
		modeNorm = "auto"
	case "completions":
		modeNorm = evalfrontier.ModeCompletion
	case "chat_completions", "chat-completions":
		modeNorm = evalfrontier.ModeChat
	case evalfrontier.ModeCompletion, evalfrontier.ModeChat:
	default:
		return fmt.Errorf("invalid --mode %q: want auto|completion|chat", *mode)
	}
	timeout, err := parseEvalFrontierTimeout(*timeoutRaw)
	if err != nil {
		return fmt.Errorf("invalid --timeout %q: %w", *timeoutRaw, err)
	}
	if *maxTokens < 1 {
		return fmt.Errorf("invalid --max-tokens %d: want at least 1", *maxTokens)
	}
	if *concurrency < 1 {
		return fmt.Errorf("invalid --concurrency %d: want at least 1", *concurrency)
	}
	if *vramGiB < 0 {
		return fmt.Errorf("invalid --vram-gib %v: want >= 0", *vramGiB)
	}
	cfg := evalfrontier.EvalConfig{
		BaseURL:       strings.TrimSpace(*endpoint),
		Endpoint:      strings.TrimSpace(*endpoint),
		Model:         strings.TrimSpace(*model),
		ModelName:     strings.TrimSpace(*model),
		BaseModelName: strings.TrimSpace(*baseModel),
		Class:         strings.TrimSpace(*class),
		VRAMGiB:       *vramGiB,
		MaxTokens:     *maxTokens,
		Concurrency:   *concurrency,
		Timeout:       timeout,
	}
	if strings.TrimSpace(*tasksPath) != "" {
		tasks, err := evalfrontier.LoadFrontierTasks(strings.TrimSpace(*tasksPath))
		if err != nil {
			return fmt.Errorf("load --tasks: %w", err)
		}
		cfg.Tasks = filterEvalFrontierTasks(tasks, strings.TrimSpace(*suite), modeNorm)
	}
	report, err := evalfrontier.EvaluateEndpoint(context.Background(), cfg)
	if err != nil {
		return err
	}
	if strings.TrimSpace(*outPath) != "" {
		if err := writeEvalFrontierJSON(strings.TrimSpace(*outPath), report); err != nil {
			return err
		}
	}
	_ = *jsonOut
	return writeJSON(os.Stdout, report)
}

// runEvalFrontierCompare builds a scoreboard.
func runEvalFrontierCompare(args []string) error {
	fs := flag.NewFlagSet("eval-frontier compare", flag.ContinueOnError)
	fs.SetOutput(flag.CommandLine.Output())
	reportsRaw := fs.String("reports", "", "comma-separated ModelReport JSON paths (required)")
	outPath := fs.String("out", "", "write Scoreboard JSON to path")
	markdownPath := fs.String("markdown", "", "write Scoreboard Markdown to path")
	frontier2026 := fs.Bool("2026", false, "compare against December 2026 frontier baselines")
	jsonOut := fs.Bool("json", false, "print Scoreboard JSON instead of Markdown")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("usage: eos eval-frontier compare --reports <a.json,b.json> [--2026] [--out PATH] [--markdown PATH] [--json]")
	}
	paths := splitEvalFrontierCSV(*reportsRaw)
	if len(paths) == 0 {
		return fmt.Errorf("usage: eos eval-frontier compare --reports <a.json,b.json> [--2026] [--out PATH] [--markdown PATH] [--json]")
	}
	reports, err := loadEvalFrontierReports(paths)
	if err != nil {
		return err
	}
	if *frontier2026 {
		board2026 := evalfrontier.Build2026Scoreboard(reports, evalfrontier.DefaultFrontier2026Baselines())
		if strings.TrimSpace(*outPath) != "" {
			if err := writeEvalFrontierJSON(strings.TrimSpace(*outPath), board2026); err != nil {
				return err
			}
		}
		md := board2026.Markdown
		if md == "" {
			md = evalfrontier.FormatFrontier2026ScoreboardMarkdown(board2026)
		}
		if strings.TrimSpace(*markdownPath) != "" {
			if err := writeEvalFrontierText(strings.TrimSpace(*markdownPath), md); err != nil {
				return err
			}
		}
		if *jsonOut {
			return writeJSON(os.Stdout, board2026)
		}
		fmt.Fprint(os.Stdout, evalFrontierTrailingNewline(md))
		return nil
	}
	board := evalfrontier.BuildScoreboard(reports)
	if strings.TrimSpace(*outPath) != "" {
		if err := writeEvalFrontierJSON(strings.TrimSpace(*outPath), board); err != nil {
			return err
		}
	}
	markdown := board.Markdown
	if markdown == "" {
		markdown = evalfrontier.FormatScoreboardMarkdown(board)
	}
	if strings.TrimSpace(*markdownPath) != "" {
		if err := writeEvalFrontierText(strings.TrimSpace(*markdownPath), markdown); err != nil {
			return err
		}
	}
	if *jsonOut {
		return writeJSON(os.Stdout, board)
	}
	fmt.Fprint(os.Stdout, evalFrontierTrailingNewline(markdown))
	return nil
}

// runEvalFrontierBaselines prints frontier baselines.
func runEvalFrontierBaselines(args []string) error {
	fs := flag.NewFlagSet("eval-frontier baselines", flag.ContinueOnError)
	fs.SetOutput(flag.CommandLine.Output())
	frontier2026 := fs.Bool("2026", false, "print December 2026 frontier baselines")
	jsonOut := fs.Bool("json", false, "print baselines as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("usage: eos eval-frontier baselines [--2026] [--json]")
	}
	var baselines []evalfrontier.FrontierBaseline
	if *frontier2026 {
		baselines = evalfrontier.DefaultFrontier2026Baselines()
	} else {
		baselines = evalfrontier.DefaultFrontierBaselines()
	}
	if *jsonOut {
		return writeJSON(os.Stdout, baselines)
	}
	fmt.Fprint(os.Stdout, formatEvalFrontierBaselinesMarkdown(baselines))
	return nil
}

func parseEvalFrontierTimeout(raw string) (time.Duration, error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return 0, fmt.Errorf("want positive seconds or duration")
	}
	last := s[len(s)-1]
	if (last >= 'a' && last <= 'z') || (last >= 'A' && last <= 'Z') {
		d, err := time.ParseDuration(s)
		if err != nil {
			return 0, err
		}
		if d <= 0 {
			return 0, fmt.Errorf("want positive seconds or duration")
		}
		return d, nil
	}
	secs, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return 0, err
	}
	if secs <= 0 {
		return 0, fmt.Errorf("want positive seconds or duration")
	}
	return time.Duration(secs * float64(time.Second)), nil
}

func filterEvalFrontierTasks(tasks []evalfrontier.FrontierTask, suite, mode string) []evalfrontier.FrontierTask {
	wantSuite := evalFrontierKey(suite)
	out := make([]evalfrontier.FrontierTask, 0, len(tasks))
	for _, task := range tasks {
		if wantSuite != "" && evalFrontierKey(task.Suite) != wantSuite {
			continue
		}
		if mode == evalfrontier.ModeCompletion || mode == evalfrontier.ModeChat {
			task.Mode = mode
		}
		out = append(out, task)
	}
	return out
}

func evalFrontierKey(s string) string {
	s = strings.ToLower(strings.TrimSpace(s))
	var b strings.Builder
	for _, r := range s {
		if r == '_' || r == '-' || r == ' ' {
			continue
		}
		b.WriteRune(r)
	}
	return b.String()
}

func loadEvalFrontierReports(paths []string) ([]evalfrontier.ModelReport, error) {
	var reports []evalfrontier.ModelReport
	for _, path := range paths {
		loaded, err := loadEvalFrontierReportFile(path)
		if err != nil {
			return nil, err
		}
		reports = append(reports, loaded...)
	}
	return reports, nil
}

func loadEvalFrontierReportFile(path string) ([]evalfrontier.ModelReport, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	trimmed := strings.TrimSpace(string(data))
	if trimmed == "" {
		return nil, fmt.Errorf("load --reports %q: empty file", path)
	}
	if strings.HasPrefix(trimmed, "[") {
		var arr []evalfrontier.ModelReport
		if err := json.Unmarshal(data, &arr); err != nil {
			return nil, fmt.Errorf("load --reports %q: %w", path, err)
		}
		return arr, nil
	}
	var probe struct {
		Models []evalfrontier.ModelReport `json:"models"`
	}
	if err := json.Unmarshal(data, &probe); err == nil && len(probe.Models) > 0 {
		return probe.Models, nil
	}
	var single evalfrontier.ModelReport
	if err := json.Unmarshal(data, &single); err == nil {
		return []evalfrontier.ModelReport{single}, nil
	}
	var reports []evalfrontier.ModelReport
	for i, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		var report evalfrontier.ModelReport
		if err := json.Unmarshal([]byte(line), &report); err != nil {
			return nil, fmt.Errorf("load --reports %q line %d: %w", path, i+1, err)
		}
		reports = append(reports, report)
	}
	if len(reports) == 0 {
		return nil, fmt.Errorf("load --reports %q: no reports", path)
	}
	return reports, nil
}

func formatEvalFrontierBaselinesMarkdown(baselines []evalfrontier.FrontierBaseline) string {
	var b strings.Builder
	b.WriteString("# Eval Frontier Baselines\n\n")
	b.WriteString("| Model | Provider | Params (B) | HumanEval | HumanEvalPlus | MBPP | MBPPPlus | Source |\n")
	b.WriteString("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |\n")
	for _, baseline := range baselines {
		fmt.Fprintf(&b, "| %s | %s | %s | %s | %s | %s | %s | %s |\n",
			strings.ReplaceAll(baseline.Model, "|", `\|`),
			strings.ReplaceAll(baseline.Provider, "|", `\|`),
			evalFrontierNumber(baseline.ParamsBillions),
			evalFrontierNumber(baseline.HumanEval),
			evalFrontierNumber(baseline.HumanEvalPlus),
			evalFrontierNumber(baseline.MBPP),
			evalFrontierNumber(baseline.MBPPPlus),
			baseline.Source)
	}
	return b.String()
}

func evalFrontierNumber(v float64) string {
	if v == 0 {
		return "-"
	}
	return strconv.FormatFloat(v, 'f', -1, 64)
}

func splitEvalFrontierCSV(raw string) []string {
	var out []string
	for _, part := range strings.Split(raw, ",") {
		if p := strings.TrimSpace(part); p != "" {
			out = append(out, p)
		}
	}
	return out
}

func writeEvalFrontierJSON(path string, v interface{}) error {
	file, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := writeJSON(file, v); err != nil {
		_ = file.Close()
		return err
	}
	return file.Close()
}

func writeEvalFrontierText(path, text string) error {
	return os.WriteFile(path, []byte(evalFrontierTrailingNewline(text)), 0o644)
}

func evalFrontierTrailingNewline(s string) string {
	if strings.HasSuffix(s, "\n") {
		return s
	}
	return s + "\n"
}
