// Package evalfrontier provides frontier evaluation harness.
package evalfrontier

// FrontierBaseline holds one leaderboard entry.
type FrontierBaseline struct {
	Model                string  `json:"model"`
	Provider             string  `json:"provider"`
	ParamsBillions       float64 `json:"params_billions"`
	ActiveParamsBillions float64 `json:"active_params_billions"`
	ResidentGiB          float64 `json:"resident_gib"`
	HumanEval            float64 `json:"human_eval"`
	HumanEvalPlus        float64 `json:"human_eval_plus"`
	MBPP                 float64 `json:"mbpp"`
	MBPPPlus             float64 `json:"mbpp_plus"`
	Source               string  `json:"source"`
	Year                 int     `json:"year,omitempty"`
	DeepSWE              float64 `json:"deep_swe,omitempty"`
	SWEBenchProV2Hard    float64 `json:"swe_bench_pro_v2_hard,omitempty"`
	TerminalBench21      float64 `json:"terminal_bench_2_1,omitempty"`
	TerminalBench41      float64 `json:"terminal_bench_4_1,omitempty"`
	LiveCodeBenchV6      float64 `json:"live_code_bench_v6,omitempty"`
	AiderPolyglot        float64 `json:"aider_polyglot,omitempty"`
	BigCodeBenchHard     float64 `json:"big_code_bench_hard,omitempty"`
	FrontierCodeV2       float64 `json:"frontier_code_v2,omitempty"`
	MCPAtlas             float64 `json:"mcp_atlas,omitempty"`
}

// DefaultFrontierBaselines returns verified EvalPlus frontier entries.
func DefaultFrontierBaselines() []FrontierBaseline {
	const source = "https://evalplus.github.io/results.json"
	return []FrontierBaseline{
		{Model: "O1 Preview (Sept 2024)", Provider: "OpenAI", HumanEval: 96.3, HumanEvalPlus: 89.0, MBPP: 95.5, MBPPPlus: 80.2, Source: source},
		{Model: "GPT 4o (Aug 2024)", Provider: "OpenAI", HumanEval: 92.7, HumanEvalPlus: 87.2, MBPP: 87.6, MBPPPlus: 72.2, Source: source},
		{Model: "Qwen2.5-Coder-32B-Instruct", Provider: "Qwen", ParamsBillions: 32, ActiveParamsBillions: 32, HumanEval: 92.1, HumanEvalPlus: 87.2, MBPP: 90.5, MBPPPlus: 77.0, Source: source},
		{Model: "DeepSeek-V3 (Nov 2024)", Provider: "DeepSeek", ParamsBillions: 37, ActiveParamsBillions: 37, HumanEval: 91.5, HumanEvalPlus: 86.6, MBPP: 87.6, MBPPPlus: 73.0, Source: source},
		{Model: "GPT 4o Mini (July 2024)", Provider: "OpenAI", HumanEval: 88.4, HumanEvalPlus: 83.5, MBPP: 85.4, MBPPPlus: 72.2, Source: source},
		{Model: "DeepSeek-Coder-V2-Instruct", Provider: "DeepSeek", ParamsBillions: 21, ActiveParamsBillions: 21, HumanEval: 85.4, HumanEvalPlus: 82.3, MBPP: 89.4, MBPPPlus: 75.1, Source: source},
		{Model: "CodeQwen1.5-7B-Chat", Provider: "Qwen", ParamsBillions: 7, ActiveParamsBillions: 7, HumanEval: 83.5, HumanEvalPlus: 78.7, MBPP: 79.4, MBPPPlus: 69.0, Source: source},
		{Model: "OpenCoder-8B-Instruct", Provider: "OpenCoder", ParamsBillions: 8, ActiveParamsBillions: 8, HumanEval: 81.7, HumanEvalPlus: 77.4, MBPP: 82.0, MBPPPlus: 71.4, Source: source},
		{Model: "Codestral-22B-v0.1", Provider: "Mistral", ParamsBillions: 22, ActiveParamsBillions: 22, HumanEval: 79.9, HumanEvalPlus: 73.8, MBPP: 72.5, MBPPPlus: 61.9, Source: source},
		{Model: "Llama3.1-8B-instruct", Provider: "Meta", ParamsBillions: 8, ActiveParamsBillions: 8, HumanEval: 69.5, HumanEvalPlus: 62.8, MBPP: 68.3, MBPPPlus: 55.6, Source: source},
		{Model: "DeepSeek-Coder-1.3B-instruct", Provider: "DeepSeek", ParamsBillions: 1.3, ActiveParamsBillions: 1.3, HumanEval: 65.9, HumanEvalPlus: 60.4, MBPP: 65.3, MBPPPlus: 54.8, Source: source},
		{Model: "Phi-3-mini-4k-instruct", Provider: "Microsoft", ParamsBillions: 3.8, ActiveParamsBillions: 3.8, HumanEval: 64.6, HumanEvalPlus: 59.1, MBPP: 65.9, MBPPPlus: 54.2, Source: source},
	}
}

// DefaultFrontier2026Baselines returns verified December 2026 frontier entries.
// Only published/consultation-verified figures are populated; unverified
// metrics are left at zero (and omitted from JSON).
func DefaultFrontier2026Baselines() []FrontierBaseline {
	const source = "2026-frontier-benchmarks"
	return []FrontierBaseline{
		{Model: "Inkling-2-Mini (Upstream External Target)", Provider: "Thinking Machines", Year: 2026, ResidentGiB: 10.42, DeepSWE: 48.2, SWEBenchProV2Hard: 77.9, TerminalBench21: 71.6, FrontierCodeV2: 15.1, MCPAtlas: 82.7, Source: source},
		{Model: "Qwen3.8-27B", Provider: "Qwen", Year: 2026, ParamsBillions: 27, ActiveParamsBillions: 27, DeepSWE: 42.2, SWEBenchProV2Hard: 73.8, TerminalBench21: 73.0, FrontierCodeV2: 6.1, MCPAtlas: 77.3, Source: source},
		{Model: "Qwen3.8-Max", Provider: "Qwen", Year: 2026, TerminalBench21: 86.6, Source: source},
		{Model: "Qwen4-35B-A3B", Provider: "Qwen", Year: 2026, ParamsBillions: 35, ActiveParamsBillions: 3, ResidentGiB: 13.96, DeepSWE: 61.8, TerminalBench41: 21.2, Source: source},
		{Model: "o4-mini (High)", Provider: "OpenAI", Year: 2026, LiveCodeBenchV6: 80.2, AiderPolyglot: 72.0, Source: source},
		{Model: "DeepSeek-R1-0528", Provider: "DeepSeek", Year: 2026, LiveCodeBenchV6: 73.1, AiderPolyglot: 71.4, Source: source},
		{Model: "DeepSeek-V4 Flash", Provider: "DeepSeek", Year: 2026, Source: source},
		{Model: "Gemini 3.8 Flash", Provider: "Google", Year: 2026, TerminalBench21: 89.4, Source: source},
		{Model: "Sonnet 5.5 Max", Provider: "Anthropic", Year: 2026, TerminalBench41: 63.9, Source: source},
		{Model: "GPT-6.2 Sol Max", Provider: "OpenAI", Year: 2026, TerminalBench41: 61.5, Source: source},
	}
}
