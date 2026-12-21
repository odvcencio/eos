package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"m31labs.dev/eos/internal/glimmerserve"
	eosruntime "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/museglimmer"
)

type demoOutput struct {
	VisualTokens       int     `json:"visual_tokens"`
	PromptLen          int     `json:"prompt_len"`
	KVFP32Bytes        int64   `json:"kv_fp32_bytes"`
	KVQ4Bytes          int64   `json:"kv_q4_bytes"`
	Q4VsFP32Cosine     float64 `json:"q4_vs_fp32_cosine"`
	SnapshotExact      bool    `json:"snapshot_exact"`
	DraftTokens        []int   `json:"draft_tokens"`
	AcceptedDraftCount int     `json:"accepted_draft_count"`
	BonusToken         int     `json:"bonus_token"`
	LosslessMatch      bool    `json:"lossless_match"`
	ElapsedMS          float64 `json:"elapsed_ms"`
}

type inspectOutput struct {
	Summary *museglimmer.CheckpointSummary `json:"summary"`
	Budget  museglimmer.MemoryBudget       `json:"budget"`
}

type planOutput struct {
	Hardware museglimmer.CUDAHardwareInfo `json:"hardware"`
	Plan     museglimmer.SplitPlan        `json:"plan"`
}

type glimmerEngine = glimmerserve.GlimmerEngine
type chatMessage = glimmerserve.ChatMessage

const (
	glimmerBOS = glimmerserve.GlimmerBOS
	glimmerEOS = glimmerserve.GlimmerEOS
	glimmerEOM = glimmerserve.GlimmerEOM
	glimmerEOT = glimmerserve.GlimmerEOT
)

var glimmerStopIDs = []int{glimmerEOS, glimmerEOT}

func attachDrafter(eng glimmerEngine, drafter museglimmer.TokenDrafter) bool {
	return glimmerserve.AttachDrafter(eng, drafter)
}

func targetVRAMCapForDFlash(vramGB float64, mode string, hasDFlash bool) float64 {
	return glimmerserve.TargetVRAMCapForDFlash(vramGB, mode, hasDFlash)
}

func attachDFlashDrafter(eng glimmerEngine, df *museglimmer.RealDFlash2Drafter, mode string, stderr io.Writer, quiet bool) museglimmer.TokenDrafter {
	return glimmerserve.AttachDFlashDrafter(eng, df, mode, stderr, quiet)
}

func openGlimmerEngine(modelDir string, vramGB float64, kvBits int) (glimmerEngine, error) {
	return glimmerserve.OpenGlimmerEngineWithOptions(modelDir, museglimmer.SM120Options{
		VRAMCapGiB: vramGB,
		FullKVBits: kvBits,
	})
}

func openGlimmerEngineWithOptions(modelDir string, opts museglimmer.SM120Options) (glimmerEngine, error) {
	return glimmerserve.OpenGlimmerEngineWithOptions(modelDir, opts)
}

func formatChatPrompt(userPrompt string) string {
	return glimmerserve.FormatChatPrompt(userPrompt)
}

func formatChatMessagesWithReasoning(msgs []chatMessage, reasoning string) string {
	return glimmerserve.FormatChatMessagesWithReasoning(msgs, reasoning)
}

func newServeMux(modelID string, eng glimmerEngine, tok *eosruntime.HFBPETokenizer) *http.ServeMux {
	return glimmerserve.NewServeMux(modelID, eng, tok)
}

func cmdServe(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(stderr)
	modelDir := fs.String("model", "", "path to Muse-Glimmer-1.5-30B-NVFP4 directory")
	addr := fs.String("addr", "127.0.0.1:8080", "listen address")
	vramGB := fs.Float64("vram-gb", 0, "optional VRAM cap in GiB (0 uses live free VRAM)")
	pinSpill := fs.Uint64("pin-spill-mib", 0, "maximum MiB of host memory to pin for staged CUDA layers (0 disables)")
	kvBits := fs.Int("kv-bits", 4, "full-attention KV cache bits (4 or 16)")
	maxCtx := fs.Int("max-ctx", 0, "full-attention KV cache context slots (0=auto: 32768 for Q4)")
	prefillBatch := fs.Int("prefill-batch", 64, "prefill tile batch size (8..128)")
	slotPrefill := fs.Bool("slot-prefill", false, "use batched CUDA prompt prefill inside each server slot")
	maxBatch := fs.Int("max-batch", 4, "maximum concurrent continuous batching slots (1..8)")
	dflashDir := fs.String("dflash", "", "optional DFlash-2 assistant directory for speculative drafting")
	dflashMode := fs.String("dflash-mode", "auto", "DFlash-2 execution mode: auto|gpu|staged|cpu")
	tq3Fit := fs.Bool("tq3-fit", false, "CUDA: compress minimum middle-layer MLPs to TQ3 Hadamard to fit 52L zero-spill")
	prefillNode := fs.String("prefill-node", os.Getenv("EOS_PREFILL_NODE"), "optional remote prefill node URL for disaggregated serving")
	if err := fs.Parse(reorderArgs(args, map[string]bool{
		"model": true, "addr": true, "vram-gb": true, "pin-spill-mib": true, "kv-bits": true,
		"max-ctx": true, "prefill-batch": true, "max-batch": true, "dflash": true, "dflash-mode": true,
		"prefill-node": true,
	})); err != nil {
		return 2
	}
	if *modelDir == "" {
		fmt.Fprintln(stderr, "usage: eos-glimmer serve --model <dir> [--addr 127.0.0.1:8080] [--max-batch 4] [--slot-prefill] [--max-ctx 32768] [--prefill-batch 64] [--vram-gb 0] [--pin-spill-mib 0] [--kv-bits 4]")
		return 2
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if err := glimmerserve.Serve(ctx, glimmerserve.Config{
		ModelDir:     *modelDir,
		ModelID:      "muse-glimmer-1.5-30b-nvfp4",
		Addr:         *addr,
		VRAMCapGiB:   *vramGB,
		PinSpillMiB:  *pinSpill,
		KVBits:       *kvBits,
		MaxCtx:       *maxCtx,
		PrefillBatch: *prefillBatch,
		SlotPrefill:  *slotPrefill,
		MaxBatch:     *maxBatch,
		DFlashDir:    *dflashDir,
		DFlashMode:   *dflashMode,
		TQ3Fit:       *tq3Fit,
		PrefillNode:  *prefillNode,
		Stderr:       stderr,
	}); err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: serve: %v\n", err)
		return 1
	}
	return 0
}

type generateOutput struct {
	Prompt   string                    `json:"prompt"`
	Response string                    `json:"response"`
	TokenIDs []int                     `json:"token_ids"`
	Stats    museglimmer.GenerateStats `json:"stats"`
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		printUsage(stderr)
		return 2
	}
	switch args[0] {
	case "budget":
		return cmdBudget(args[1:], stdout, stderr)
	case "inspect":
		return cmdInspect(args[1:], stdout, stderr)
	case "plan":
		return cmdPlan(args[1:], stdout, stderr)
	case "bench-sm120":
		return cmdBenchSM120(args[1:], stdout, stderr)
	case "generate":
		return cmdGenerate(args[1:], stdout, stderr)
	case "serve":
		return cmdServe(args[1:], stdout, stderr)
	case "audit-logits":
		return cmdAuditLogits(args[1:], stdout, stderr)
	case "demo":
		return cmdDemo(args[1:], stdout, stderr)
	case "-h", "--help", "help":
		printUsage(stdout)
		return 0
	default:
		fmt.Fprintf(stderr, "eos-glimmer: unknown subcommand %q\n", args[0])
		printUsage(stderr)
		return 2
	}
}

func printUsage(w io.Writer) {
	fmt.Fprintln(w, "usage:")
	fmt.Fprintln(w, "  eos-glimmer budget [--ctx 131072] [--kv-bits 4] [--vision-gpu] [--offload-embeds] [--json]")
	fmt.Fprintln(w, "  eos-glimmer inspect <dir> [--ctx 131072] [--kv-bits 4] [--json]")
	fmt.Fprintln(w, "  eos-glimmer plan [--vram-gb 0] [--ctx 131072] [--kv-bits 4] [--json]")
	fmt.Fprintln(w, "  eos-glimmer bench-sm120 [--hidden 6656] [--inter 19968] [--tokens 1] [--iters 20] [--json]")
	fmt.Fprintln(w, "  eos-glimmer generate --model <dir> (--prompt <text> | --prompt-file <path>) [--max-tokens 64] [--max-ctx 32768] [--prefill-batch 64] [--image <png|jpg>] [--dflash <dir>] [--vram-gb 0] [--pin-spill-mib 0] [--kv-bits 4] [--temp 0] [--chat=true] [--json]")
	fmt.Fprintln(w, "  eos-glimmer serve --model <dir> [--addr 127.0.0.1:8080] [--max-batch 4] [--slot-prefill] [--max-ctx 32768] [--prefill-batch 64] [--vram-gb 0] [--pin-spill-mib 0] [--kv-bits 4]")
	fmt.Fprintln(w, "  eos-glimmer audit-logits --model <dir> (--tokens <ids> | --tokens-file <path> | --batch <manifest.json>) [--out <logits.bin>] [--kv-bits 4|16] [--vram-gb 0] [--max-ctx 4096] [--eval-start 0] [--eval-tail 0]")
	fmt.Fprintln(w, "  eos-glimmer demo [--json]")
}

func resolvePromptText(prompt, promptFile string) (string, error) {
	if promptFile == "" {
		return prompt, nil
	}
	data, err := os.ReadFile(promptFile)
	if err != nil {
		return "", fmt.Errorf("read prompt file %q: %w", promptFile, err)
	}
	if len(data) == 0 {
		return "", fmt.Errorf("prompt file %q is empty", promptFile)
	}
	return string(data), nil
}

func cmdGenerate(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("generate", flag.ContinueOnError)
	fs.SetOutput(stderr)
	modelDir := fs.String("model", "", "path to Muse-Glimmer-1.5-30B-NVFP4 directory")
	prompt := fs.String("prompt", "", "input prompt text")
	promptFile := fs.String("prompt-file", "", "path to a file containing input prompt text")
	maxTokens := fs.Int("max-tokens", 48, "maximum generated tokens")
	vramGB := fs.Float64("vram-gb", 0, "optional VRAM cap in GiB (0 uses live free VRAM)")
	pinSpill := fs.Uint64("pin-spill-mib", 0, "maximum MiB of host memory to pin for staged CUDA layers (0 disables)")
	kvBits := fs.Int("kv-bits", 4, "full-attention KV cache bits (4 or 16)")
	maxCtx := fs.Int("max-ctx", 0, "full-attention KV cache context slots (0=auto: 32768 for Q4)")
	prefillBatch := fs.Int("prefill-batch", 64, "prefill tile batch size (8..128)")
	imagePath := fs.String("image", "", "optional PNG/JPEG image path to encode via vision_tower")
	imageMaxDim := fs.Int("image-max-dim", 224, "max resized image edge before patchify (multiple of 28)")
	dflashDir := fs.String("dflash", "", "optional DFlash-2 assistant directory for speculative drafting")
	dflashMode := fs.String("dflash-mode", "auto", "DFlash-2 execution mode: auto|gpu|staged|cpu")
	tq3Fit := fs.Bool("tq3-fit", false, "CUDA: compress minimum middle-layer MLPs to TQ3 Hadamard to fit 52L zero-spill")
	temp := fs.Float64("temp", 0, "sampling temperature (0 = greedy)")
	topP := fs.Float64("top-p", 0.95, "top-p nucleus cutoff")
	chat := fs.Bool("chat", true, "wrap prompt in Muse Glimmer 1.5 chat template")
	reasoning := fs.String("reasoning", "off", "reasoning effort: off|low|medium|high|xhigh")
	speculate := fs.Bool("speculate", false, "enable greedy prompt lookup, including CUDA with host-staged layers")
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(reorderArgs(args, map[string]bool{
		"model": true, "prompt": true, "prompt-file": true, "max-tokens": true, "vram-gb": true, "pin-spill-mib": true, "kv-bits": true,
		"max-ctx": true, "prefill-batch": true, "image": true, "image-max-dim": true, "dflash": true, "dflash-mode": true,
		"temp": true, "top-p": true, "reasoning": true,
	})); err != nil {
		return 2
	}
	promptText, err := resolvePromptText(*prompt, *promptFile)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	if *modelDir == "" || promptText == "" {
		fmt.Fprintln(stderr, "usage: eos-glimmer generate --model <dir> (--prompt <text> | --prompt-file <path>) [--max-tokens 48] [--max-ctx 32768] [--prefill-batch 64] [--image <png|jpg>] [--dflash <dir>] [--vram-gb 0] [--pin-spill-mib 0] [--kv-bits 4] [--temp 0] [--chat=true] [--reasoning off] [--speculate] [--json]")
		return 2
	}
	tok, err := eosruntime.LoadHFBPETokenizerFromDir(*modelDir)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: load tokenizer: %v\n", err)
		return 1
	}
	cfg, _ := museglimmer.LoadConfigFile(*modelDir + "/config.json")
	var overrides map[int][]float32
	var imgIDs []int
	if *imagePath != "" {
		if !*asJSON {
			fmt.Fprintf(stderr, "loading vision_tower from %s...\n", *modelDir)
		}
		vt, verr := museglimmer.LoadVisionTowerFromDir(*modelDir)
		if verr != nil {
			fmt.Fprintf(stderr, "eos-glimmer: load vision_tower: %v\n", verr)
			return 1
		}
		patches, gh, gw, perr := museglimmer.PreprocessImageFile(*imagePath, vt.Config.VisionConfig, *imageMaxDim)
		if perr != nil {
			fmt.Fprintf(stderr, "eos-glimmer: preprocess image: %v\n", perr)
			return 1
		}
		if !*asJSON {
			fmt.Fprintf(stderr, "encoding image %s (%dx%d patches -> %d visual tokens across %d layers)...\n",
				*imagePath, gh, gw, (gh/2)*(gw/2), vt.LayerCount())
		}
		embeds, eerr := vt.EncodeImage(patches, gh, gw)
		if eerr != nil {
			fmt.Fprintf(stderr, "eos-glimmer: encode image: %v\n", eerr)
			return 1
		}
		overrides = make(map[int][]float32, len(embeds))
		imgTok := cfg.ImageTokenID
		if imgTok <= 0 {
			imgTok = 200092
		}
		for i, emb := range embeds {
			overrides[1+i] = emb
			imgIDs = append(imgIDs, imgTok)
		}
	}
	var loadedDF *museglimmer.RealDFlash2Drafter
	var drafter museglimmer.TokenDrafter
	if *dflashDir != "" {
		df, derr := museglimmer.LoadDFlash2Assistant(*dflashDir)
		if derr != nil {
			fmt.Fprintf(stderr, "eos-glimmer: load dflash: %v\n", derr)
			return 1
		}
		loadedDF = df
		if !*asJSON {
			fmt.Fprintf(stderr, "loaded DFlash-2 assistant from %s (%d tensors, taps=%v)\n", *dflashDir, df.TensorCount(), df.TargetLayerIDs())
		}
	}
	promptForJSON := promptText
	if *chat {
		promptText = formatChatMessagesWithReasoning([]chatMessage{{Role: "user", Content: promptText}}, *reasoning)
	}
	enc := tok.Encode(promptText)
	promptIDs := make([]int, 0, len(enc)+1+len(imgIDs))
	if cfg.TextConfig.BOSTokenID > 0 {
		promptIDs = append(promptIDs, cfg.TextConfig.BOSTokenID)
	}
	promptIDs = append(promptIDs, imgIDs...)
	for _, id := range enc {
		promptIDs = append(promptIDs, int(id))
	}
	if cfg.TextConfig.BOSTokenID > 0 && len(imgIDs) == 0 && len(promptIDs) > 1 && promptIDs[1] == cfg.TextConfig.BOSTokenID {
		promptIDs = promptIDs[1:]
	}

	targetVRAM := targetVRAMCapForDFlash(*vramGB, *dflashMode, loadedDF != nil)
	eng, err := openGlimmerEngineWithOptions(*modelDir, museglimmer.SM120Options{
		PinSpillMiB:  *pinSpill,
		VRAMCapGiB:   targetVRAM,
		FullKVBits:   *kvBits,
		MaxFullSlots: *maxCtx,
		PrefillBatch: *prefillBatch,
		TQ3Fit:       *tq3Fit,
	})
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: open engine: %v\n", err)
		return 1
	}
	defer eng.Close()
	if loadedDF != nil {
		drafter = attachDFlashDrafter(eng, loadedDF, *dflashMode, stderr, *asJSON)
		*speculate = true
	}

	st0 := eng.Stats()
	if !*asJSON {
		fmt.Fprintf(stderr, "loaded %s: gpu_layers=%d tq3_layers=%d cpu_layers=%d lm_head_gpu=%v kv=Q%d ctx=%d prefill_b=%d dflash=%s gpu_used=%.1fMiB load=%.1fms\n",
			st0.DeviceName, st0.GPULayers, st0.TQ3Layers, st0.CPULayers, st0.LMHeadOnGPU, st0.FullKVBits, st0.MaxFullSlots, st0.PrefillBatch, st0.DFlashMode, st0.GPUUsedMiB, st0.LoadMS)
	}
	reply := glimmerserve.NewChatReply(*chat, *reasoning, tok.Decode)
	opts := museglimmer.GenerateOptions{
		MaxTokens:          *maxTokens,
		Temperature:        *temp,
		TopP:               *topP,
		VRAMCapGiB:         *vramGB,
		FullKVBits:         *kvBits,
		StopIDs:            reply.Stops(),
		SpeculateLookup:    *speculate,
		EmbeddingOverrides: overrides,
		Drafter:            drafter,
	}
	if !*asJSON {
		opts.OnToken = func(id int) {
			if !reply.Accept(id) {
				return
			}
			fmt.Fprint(stdout, tok.Decode([]int32{int32(id)}))
		}
	}
	genIDs, stats, err := eng.Generate(promptIDs, opts)
	if err != nil {
		fmt.Fprintf(stderr, "\neos-glimmer: generate: %v\n", err)
		return 1
	}
	if *asJSON {
		gen32 := reply.Content(genIDs)
		resp := tok.Decode(gen32)
		if reply.Routed() {
			genIDs = make([]int, len(gen32))
			for i, id := range gen32 {
				genIDs[i] = int(id)
			}
		}
		return writeJSON(stdout, stderr, generateOutput{
			Prompt:   promptForJSON,
			Response: resp,
			TokenIDs: genIDs,
			Stats:    stats,
		})
	}
	fmt.Fprintf(stdout, "\n\n[prefill: %d tok in %.1fms (%.1f tok/s) | decode: %d tok in %.1fms (%.2f tok/s) | graph=%v",
		stats.PromptTokens, stats.PrefillMS, stats.PrefillTokPerSec,
		stats.GeneratedTokens, stats.DecodeMS, stats.DecodeTokPerSec, stats.GraphCaptured)
	if stats.SpecRounds > 0 {
		fmt.Fprintf(stdout, " | spec: %d rounds %d/%d accepted (%.2f commits/round)",
			stats.SpecRounds, stats.SpecAccepted, stats.SpecProposed, stats.MeanCommitsPerRound)
	}
	fmt.Fprintln(stdout, "]")
	return 0
}

func cmdPlan(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("plan", flag.ContinueOnError)
	fs.SetOutput(stderr)
	vramGB := fs.Float64("vram-gb", 0, "available VRAM in GiB (0 queries CUDA device 0)")
	ctxLen := fs.Int("ctx", 131072, "context length")
	kvBits := fs.Int("kv-bits", 4, "full-attention KV quantization bits")
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(reorderArgs(args, map[string]bool{"vram-gb": true, "ctx": true, "kv-bits": true})); err != nil {
		return 2
	}
	if fs.NArg() != 0 {
		printUsage(stderr)
		return 2
	}
	hw, _ := museglimmer.QueryCUDAHardware(0)
	avail := *vramGB
	var metalName string
	var metalMemoryBytes uint64
	if !hw.Available {
		mhw, merr := museglimmer.QueryMetalHardware()
		if merr == nil && mhw.Available && mhw.UnifiedMemoryBytes > 0 {
			metalName = mhw.DeviceName
			metalMemoryBytes = mhw.UnifiedMemoryBytes
		}
	}
	if avail <= 0 {
		if hw.Available && hw.FreeVRAMBytes > 0 {
			avail = float64(hw.FreeVRAMBytes) / (1 << 30)
		} else if metalMemoryBytes > 0 {
			avail = float64(metalMemoryBytes) / (1 << 30)
		} else {
			avail = 13.0
		}
	}
	plan := museglimmer.PlanVRAMSplit(museglimmer.DefaultGlimmer15Config(), avail, *ctxLen, *kvBits)
	out := planOutput{Hardware: hw, Plan: plan}
	if *asJSON {
		return writeJSON(stdout, stderr, out)
	}
	fmt.Fprintf(stdout, "Muse Glimmer 1.5 Split Plan (avail=%.2fGiB ctx=%d full_kv=%dbit)\n", avail, *ctxLen, *kvBits)
	if hw.Available {
		fmt.Fprintf(stdout, "  gpu=%s (sm_%d%d) free=%.2fGiB / total=%.2fGiB\n",
			hw.DeviceName, hw.SMMajor, hw.SMMinor, float64(hw.FreeVRAMBytes)/(1<<30), float64(hw.TotalVRAMBytes)/(1<<30))
	} else if metalMemoryBytes > 0 {
		fmt.Fprintf(stdout, "  apple_silicon=%s unified_memory=%.2fGiB\n", metalName, float64(metalMemoryBytes)/(1<<30))
	}
	fmt.Fprintf(stdout, "  gpu_layers=%d cpu_layers=%d offload_embeds=%v vision_cpu=%v\n",
		plan.GPULayers, plan.CPULayers, plan.OffloadEmbeds, plan.VisionOnCPU)
	fmt.Fprintf(stdout, "  gpu_used=%.2fGiB cpu_used=%.2fGiB est_solo=%.1ftok/s est_dflash=%.1ftok/s\n",
		plan.GPUUsedGiB, plan.CPUUsedGiB, plan.EstSoloTokPerSec5070Ti, plan.EstDFlashTokPerSec5070Ti)
	return 0
}

func cmdBenchSM120(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("bench-sm120", flag.ContinueOnError)
	fs.SetOutput(stderr)
	hidden := fs.Int("hidden", 6656, "hidden size")
	inter := fs.Int("inter", 19968, "intermediate size")
	tokens := fs.Int("tokens", 1, "tokens per verify/decode step")
	iters := fs.Int("iters", 20, "benchmark iterations")
	warmupMS := fs.Int("warmup-ms", 120, "SM120 P-state boost clock-ramp warmup (ms)")
	coldL2MB := fs.Int("cold-l2-mb", 168, "cold-L2 flush buffer size (MiB, 0 disables)")
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(reorderArgs(args, map[string]bool{
		"hidden": true, "inter": true, "tokens": true, "iters": true,
		"warmup-ms": true, "cold-l2-mb": true,
	})); err != nil {
		return 2
	}
	if fs.NArg() != 0 {
		printUsage(stderr)
		return 2
	}
	runner, err := museglimmer.NewCUDANVFP4Runner(0)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	defer runner.Close()
	res, err := runner.BenchmarkGlimmerLayerWithOptions(*hidden, *inter, *tokens, *iters, museglimmer.BenchOptions{
		WarmupMS:  *warmupMS,
		ColdL2MiB: *coldL2MB,
	})
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeJSON(stdout, stderr, res)
	}
	fmt.Fprintf(stdout, "SM120 NVFP4 Layer Bench: %s (sm_%d%d) hidden=%d inter=%d tokens=%d iters=%d warmup=%dms cold_l2=%dMiB fused=%v\n",
		res.DeviceName, res.SMMajor, res.SMMinor, res.Hidden, res.Inter, res.Tokens, res.Iters, res.WarmupMS, res.ColdL2MiB, res.FusedPromoted)
	fmt.Fprintf(stdout, "  layer_weights=%.1fMiB ms_per_layer=%.3f (p50=%.3f p95=%.3f min=%.3f max=%.3f) projected_52L=%.1ftok/s eff_bw=%.1fGB/s\n",
		res.LayerWeightMiB, res.MSPerLayer, res.P50MS, res.P95MS, res.MinMS, res.MaxMS, res.Projected52LayerTokPerS, res.EffectiveGBPerSec)
	return 0
}

func cmdBudget(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("budget", flag.ContinueOnError)
	fs.SetOutput(stderr)
	ctxLen := fs.Int("ctx", 131072, "context length")
	kvBits := fs.Int("kv-bits", 4, "full-attention KV quantization bits")
	visionGPU := fs.Bool("vision-gpu", false, "keep vision tower resident on GPU")
	offloadEmbeds := fs.Bool("offload-embeds", false, "offload embed_tokens and lm_head from GPU")
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(reorderArgs(args, map[string]bool{"ctx": true, "kv-bits": true})); err != nil {
		return 2
	}
	if fs.NArg() != 0 {
		printUsage(stderr)
		return 2
	}
	budget := museglimmer.EstimateMemoryBudget(museglimmer.DefaultGlimmer15Config(), *ctxLen, *kvBits, *visionGPU, *offloadEmbeds)
	if *asJSON {
		return writeJSON(stdout, stderr, budget)
	}
	fmt.Fprintf(stdout, "Muse Glimmer 1.5 Memory Budget (ctx=%d full_kv=%dbit vision_gpu=%v offload_embeds=%v)\n",
		budget.ContextLen, budget.FullKVBits, budget.IncludeVisionOnGPU, budget.OffloadEmbeds)
	fmt.Fprintf(stdout, "  text=%.2fGiB embed=%.2fGiB vision=%.2fGiB sliding_kv=%.3fGiB full_kv=%.3fGiB act=%.2fGiB\n",
		budget.TextWeightsGiB, budget.EmbedWeightsGiB, budget.VisionWeightsGiB,
		budget.SlidingKVCacheGiB, budget.FullKVCacheGiB, budget.ActivationOverheadGiB)
	fmt.Fprintf(stdout, "  total_gpu=%.2fGiB fits_16g=%v fits_24g=%v fits_32g=%v est_solo=%.1ftok/s est_dflash=%.1ftok/s\n",
		budget.TotalGPUGiB, budget.Fits16GB, budget.Fits24GB, budget.Fits32GB,
		budget.EstSoloTokPerSec5070Ti, budget.EstDFlashTokPerSec5070Ti)
	return 0
}

func cmdInspect(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("inspect", flag.ContinueOnError)
	fs.SetOutput(stderr)
	ctxLen := fs.Int("ctx", 131072, "context length")
	kvBits := fs.Int("kv-bits", 4, "full-attention KV quantization bits")
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(reorderArgs(args, map[string]bool{"ctx": true, "kv-bits": true})); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		fmt.Fprintln(stderr, "usage: eos-glimmer inspect <dir> [--ctx 131072] [--kv-bits 4] [--json]")
		return 2
	}
	summary, err := museglimmer.InspectCheckpointDir(fs.Arg(0))
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	budget := museglimmer.EstimateMemoryBudget(summary.Config, *ctxLen, *kvBits, false, true)
	out := inspectOutput{Summary: summary, Budget: budget}
	if *asJSON {
		return writeJSON(stdout, stderr, out)
	}
	fmt.Fprintf(stdout, "shards=%d total_bytes=%d text_nvfp4=%d text_w4a16=%d text_other=%d vision=%d\n",
		summary.ShardCount, summary.TotalBytes, summary.TextNVFP4Tensors, summary.TextW4A16Tensors, summary.TextOtherTensors, summary.VisionTensors)
	fmt.Fprintf(stdout, "total_gpu(text+q%d,offload_embeds)=%.2fGiB fits_16g=%v\n",
		budget.FullKVBits, budget.TotalGPUGiB, budget.Fits16GB)
	return 0
}

func cmdDemo(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("demo", flag.ContinueOnError)
	fs.SetOutput(stderr)
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 0 {
		printUsage(stderr)
		return 2
	}
	start := time.Now()
	const imgToken = 60
	tcfg := museglimmer.TextConfig{
		HiddenSize:            32,
		IntermediateSize:      64,
		NumHiddenLayers:       4,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               8,
		VocabSize:             64,
		MaxPositionEmbeddings: 64,
		SlidingWindow:         8,
		LayerTypes:            []string{"sliding_attention", "sliding_attention", "sliding_attention", "full_attention"},
		LayerRopeTheta:        []float64{500000, 500000, 500000, 0},
		FinalLogitSoftcapping: 20,
		OutputMultiplier:      0.25,
		QKScaleFactor:         1.0,
		RMSNormEps:            1e-5,
		PostNormEps:           1e-8,
	}
	vcfg := museglimmer.VisionConfig{
		HiddenAct:         "gelu",
		HiddenSize:        16,
		IntermediateSize:  32,
		LayerNormEps:      1e-5,
		LayerTypes:        []string{"window_attention", "full_attention"},
		MergeSize:         2,
		NumAttentionHeads: 4,
		NumHiddenLayers:   2,
		PatchSize:         4,
		PatchTemporal:     2,
		PosEmbHeight:      4,
		PosEmbWidth:       4,
		UseIJPosEncoding:  true,
	}
	acfg := museglimmer.AssistantConfig{
		HiddenSize:        32,
		IntermediateSize:  64,
		NumHiddenLayers:   1,
		NumAttentionHeads: 4,
		NumKeyValueHeads:  2,
		HeadDim:           8,
		VocabSize:         64,
		NumTargetLayers:   4,
		DFlashConfig: museglimmer.DFlash2Config{
			BlockSize:      4,
			MaskTokenID:    63,
			TargetLayerIDs: []int{0, 2},
			ConvKernelSize: 2,
			ConvGroupSize:  8,
			SelectorRank:   8,
			SelectorTopK:   4,
		},
	}

	model, err := museglimmer.NewSyntheticTextModel(tcfg, 42)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	vision, err := museglimmer.NewSyntheticVisionTower(vcfg, tcfg.HiddenSize, 24, 16, 7)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	drafter, err := museglimmer.NewSyntheticDFlash2Drafter(acfg, 99)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}

	rgb := make([]float32, 16*16*3)
	for i := range rgb {
		rgb[i] = float32(i%19) / 19.0
	}
	visEmbeds, err := vision.EncodeImage(rgb, 16, 16)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	prompt := []int{1, imgToken, imgToken, imgToken, imgToken, 5, 9}
	embeds, err := model.SpliceVisualEmbeddings(prompt, imgToken, visEmbeds)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}

	tapSet := map[int]bool{0: true, 2: true}
	kvFP32, err := museglimmer.NewHybridKVCache(tcfg, museglimmer.KVModeFP32)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	logitsFP32, taps, err := model.ForwardEmbeddings(embeds, kvFP32, tapSet)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}

	kvQ4, err := museglimmer.NewHybridKVCache(tcfg, museglimmer.KVModeQ4)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	logitsQ4, _, err := model.ForwardEmbeddings(embeds, kvQ4, nil)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	cos := cosineSimilarity(logitsFP32[len(logitsFP32)-1], logitsQ4[len(logitsQ4)-1])

	snap := kvQ4.Snapshot()
	wantNext, _, err := model.ForwardTokens([]int{3}, kvQ4, nil)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	if err := kvQ4.Restore(snap); err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	gotNext, _, err := model.ForwardTokens([]int{3}, kvQ4, nil)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	snapExact := slicesEqual(wantNext[0], gotNext[0])
	_ = kvQ4.Restore(snap)

	// Anchor token = argmax of prompt's last position.
	anchorTok := argmax(logitsFP32[len(logitsFP32)-1])
	anchorEmbed := model.EmbedTokens[anchorTok*tcfg.HiddenSize : (anchorTok+1)*tcfg.HiddenSize]
	draftTokens, err := drafter.Propose(anchorEmbed, taps)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}

	// Verify draft block against target model (exact greedy speculative verification).
	verifySeq := append([]int{anchorTok}, draftTokens...)
	verifyLogits, _, err := model.ForwardTokens(verifySeq, kvFP32, nil)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	accepted, bonus, acceptedCount := museglimmer.VerifyDraftBlock(draftTokens, verifyLogits)

	// Confirm 100% lossless match against solo greedy decoding from the same prefix.
	kvSolo, _ := museglimmer.NewHybridKVCache(tcfg, museglimmer.KVModeFP32)
	_, _, _ = model.ForwardEmbeddings(embeds, kvSolo, nil)
	soloSeq := make([]int, 0, acceptedCount+1)
	curTok := anchorTok
	for i := 0; i <= acceptedCount; i++ {
		sl, _, _ := model.ForwardTokens([]int{curTok}, kvSolo, nil)
		curTok = argmax(sl[0])
		soloSeq = append(soloSeq, curTok)
	}
	specSeq := append(append([]int(nil), accepted...), bonus)
	lossless := len(specSeq) == len(soloSeq)
	for i := 0; lossless && i < len(specSeq); i++ {
		if specSeq[i] != soloSeq[i] {
			lossless = false
		}
	}

	out := demoOutput{
		VisualTokens:       len(visEmbeds),
		PromptLen:          len(embeds),
		KVFP32Bytes:        kvFP32.MemoryBytes(),
		KVQ4Bytes:          kvQ4.MemoryBytes(),
		Q4VsFP32Cosine:     cos,
		SnapshotExact:      snapExact,
		DraftTokens:        draftTokens,
		AcceptedDraftCount: acceptedCount,
		BonusToken:         bonus,
		LosslessMatch:      lossless,
		ElapsedMS:          float64(time.Since(start)) / float64(time.Millisecond),
	}
	if *asJSON {
		return writeJSON(stdout, stderr, out)
	}
	fmt.Fprintf(stdout, "Muse Glimmer 1.5 Multimodal + DFlash-2 Demo (%.2fms)\n", out.ElapsedMS)
	fmt.Fprintf(stdout, "  visual_tokens=%d prompt_len=%d kv_fp32=%dB kv_q4=%dB q4_vs_fp32_cos=%.6f snapshot_exact=%v\n",
		out.VisualTokens, out.PromptLen, out.KVFP32Bytes, out.KVQ4Bytes, out.Q4VsFP32Cosine, out.SnapshotExact)
	fmt.Fprintf(stdout, "  draft=%v accepted=%d bonus=%d lossless_match=%v\n",
		out.DraftTokens, out.AcceptedDraftCount, out.BonusToken, out.LosslessMatch)
	return 0
}

func argmax(x []float32) int {
	best := 0
	for i := 1; i < len(x); i++ {
		if x[i] > x[best] {
			best = i
		}
	}
	return best
}

func cosineSimilarity(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func slicesEqual(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func reorderArgs(args []string, valueFlags map[string]bool) []string {
	var flags, pos []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			pos = append(pos, args[i+1:]...)
			break
		}
		if strings.HasPrefix(a, "-") && a != "-" {
			flags = append(flags, a)
			name := strings.TrimLeft(a, "-")
			if !strings.Contains(name, "=") && valueFlags[name] && i+1 < len(args) {
				i++
				flags = append(flags, args[i])
			}
			continue
		}
		pos = append(pos, a)
	}
	return append(flags, pos...)
}

func writeJSON(stdout, stderr io.Writer, v any) int {
	enc := json.NewEncoder(stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(v); err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: encode json: %v\n", err)
		return 1
	}
	return 0
}
