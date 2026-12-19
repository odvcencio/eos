package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"strings"
	"time"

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
	fmt.Fprintln(w, "  eos-glimmer generate --model <dir> --prompt <text> [--max-tokens 64] [--vram-gb 0] [--kv-bits 4] [--temp 0] [--json]")
	fmt.Fprintln(w, "  eos-glimmer demo [--json]")
}

func cmdGenerate(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("generate", flag.ContinueOnError)
	fs.SetOutput(stderr)
	modelDir := fs.String("model", "", "path to Muse-Glimmer-1.5-30B-NVFP4 directory")
	prompt := fs.String("prompt", "", "input prompt text")
	maxTokens := fs.Int("max-tokens", 48, "maximum generated tokens")
	vramGB := fs.Float64("vram-gb", 0, "optional VRAM cap in GiB (0 uses live free VRAM)")
	kvBits := fs.Int("kv-bits", 4, "full-attention KV cache bits (4 or 16)")
	temp := fs.Float64("temp", 0, "sampling temperature (0 = greedy)")
	topP := fs.Float64("top-p", 0.95, "top-p nucleus cutoff")
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(reorderArgs(args, map[string]bool{
		"model": true, "prompt": true, "max-tokens": true, "vram-gb": true, "kv-bits": true, "temp": true, "top-p": true,
	})); err != nil {
		return 2
	}
	if *modelDir == "" || *prompt == "" {
		fmt.Fprintln(stderr, "usage: eos-glimmer generate --model <dir> --prompt <text> [--max-tokens 48] [--vram-gb 0] [--kv-bits 4] [--temp 0] [--json]")
		return 2
	}
	tok, err := eosruntime.LoadHFBPETokenizerFromDir(*modelDir)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: load tokenizer: %v\n", err)
		return 1
	}
	enc := tok.Encode(*prompt)
	promptIDs := make([]int, len(enc))
	for i, id := range enc {
		promptIDs[i] = int(id)
	}
	// Prepend BOS if tokenizer didn't.
	cfg, _ := museglimmer.LoadConfigFile(*modelDir + "/config.json")
	if cfg.TextConfig.BOSTokenID > 0 && (len(promptIDs) == 0 || promptIDs[0] != cfg.TextConfig.BOSTokenID) {
		promptIDs = append([]int{cfg.TextConfig.BOSTokenID}, promptIDs...)
	}

	eng, err := museglimmer.OpenSM120Engine(*modelDir, *vramGB, *kvBits)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: open engine: %v\n", err)
		return 1
	}
	defer eng.Close()

	st0 := eng.Stats()
	if !*asJSON {
		fmt.Fprintf(stderr, "loaded %s: gpu_layers=%d cpu_layers=%d lm_head_gpu=%v gpu_used=%.1fMiB load=%.1fms\n",
			st0.DeviceName, st0.GPULayers, st0.CPULayers, st0.LMHeadOnGPU, st0.GPUUsedMiB, st0.LoadMS)
	}
	opts := museglimmer.GenerateOptions{
		MaxTokens:   *maxTokens,
		Temperature: *temp,
		TopP:        *topP,
		VRAMCapGiB:  *vramGB,
		FullKVBits:  *kvBits,
	}
	if !*asJSON {
		opts.OnToken = func(id int) {
			fmt.Fprint(stdout, tok.Decode([]int32{int32(id)}))
		}
	}
	genIDs, stats, err := eng.Generate(promptIDs, opts)
	if err != nil {
		fmt.Fprintf(stderr, "\neos-glimmer: generate: %v\n", err)
		return 1
	}
	gen32 := make([]int32, len(genIDs))
	for i, id := range genIDs {
		gen32[i] = int32(id)
	}
	resp := tok.Decode(gen32)
	if *asJSON {
		return writeJSON(stdout, stderr, generateOutput{
			Prompt:   *prompt,
			Response: resp,
			TokenIDs: genIDs,
			Stats:    stats,
		})
	}
	fmt.Fprintf(stdout, "\n\n[prefill: %d tok in %.1fms (%.1f tok/s) | decode: %d tok in %.1fms (%.2f tok/s) | attn=%.1fms ffn=%.1fms lm=%.1fms]\n",
		stats.PromptTokens, stats.PrefillMS, stats.PrefillTokPerSec,
		stats.GeneratedTokens, stats.DecodeMS, stats.DecodeTokPerSec,
		stats.AttnMSPerTok, stats.FFNMSPerTok, stats.LMHeadMSPerTok)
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
	if avail <= 0 {
		if hw.Available && hw.FreeVRAMBytes > 0 {
			avail = float64(hw.FreeVRAMBytes) / (1 << 30)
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
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(reorderArgs(args, map[string]bool{"hidden": true, "inter": true, "tokens": true, "iters": true})); err != nil {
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
	res, err := runner.BenchmarkGlimmerLayer(*hidden, *inter, *tokens, *iters)
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeJSON(stdout, stderr, res)
	}
	fmt.Fprintf(stdout, "SM120 NVFP4 Layer Bench: %s (sm_%d%d) hidden=%d inter=%d tokens=%d iters=%d\n",
		res.DeviceName, res.SMMajor, res.SMMinor, res.Hidden, res.Inter, res.Tokens, res.Iters)
	fmt.Fprintf(stdout, "  layer_weights=%.1fMiB ms_per_layer=%.3f projected_52L=%.1ftok/s eff_bw=%.1fGB/s\n",
		res.LayerWeightMiB, res.MSPerLayer, res.Projected52LayerTokPerS, res.EffectiveGBPerSec)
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
