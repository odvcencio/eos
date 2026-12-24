package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"math/rand"
	"net/http"
	"os"
	"os/signal"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"m31labs.dev/eos/internal/eosserve"
	eosruntime "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/nemotronh"
)

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	var err error
	switch os.Args[1] {
	case "inspect":
		err = cmdInspect(os.Args[2:])
	case "pack-q4":
		err = cmdPack(os.Args[2:], "q4")
	case "pack-tq3":
		err = cmdPack(os.Args[2:], "tq3")
	case "bench":
		err = cmdBench(os.Args[2:])
	case "serve":
		err = cmdServe(os.Args[2:])
	case "-h", "--help", "help":
		usage()
		return
	default:
		err = fmt.Errorf("unknown subcommand %q", os.Args[1])
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "eos-nemotron: %v\n", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Println("usage: eos-nemotron <inspect|pack-q4|pack-tq3|bench|serve> [flags]")
}

func cmdInspect(args []string) error {
	fs := flag.NewFlagSet("inspect", flag.ContinueOnError)
	cfgPath := fs.String("config", "", "path to config.json (default: Cascade-3-30B-A3B)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	var cfg nemotronh.NemotronHConfig
	var err error
	if *cfgPath != "" {
		cfg, err = nemotronh.LoadConfigFile(*cfgPath)
		if err != nil {
			return err
		}
	} else {
		cfg = nemotronh.DefaultCascade3Config()
	}
	pc, err := cfg.CountLayers()
	if err != nil {
		return err
	}
	out := map[string]any{
		"model_type":          cfg.ModelType,
		"hidden_size":         cfg.HiddenSize,
		"num_hidden_layers":   cfg.NumHiddenLayers,
		"pattern":             cfg.HybridOverridePattern,
		"layer_counts":        pc,
		"mamba_intermediate":  cfg.MambaIntermediateSize(),
		"mamba_group_size":    cfg.MambaGroupSize(),
		"mamba_conv_dim":      cfg.MambaConvDim(),
		"mamba_in_proj_dim":   cfg.MambaInProjDim(),
		"state_memory":        cfg.EstimateStateMemory(),
		"n_routed_experts":    cfg.NRoutedExperts,
		"num_experts_per_tok": cfg.NumExpertsPerTok,
		"moe_intermediate":    cfg.MoeIntermediateSize,
		"shared_intermediate": cfg.MoeSharedExpertIntermediateSize,
		"num_attention_heads": cfg.NumAttentionHeads,
		"num_key_value_heads": cfg.NumKeyValueHeads,
		"head_dim":            cfg.HeadDim,
		"vocab_size":          cfg.VocabSize,
		"max_position_emb":    cfg.MaxPositionEmbeddings,
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(out)
}

func cmdPack(args []string, mode string) error {
	fs := flag.NewFlagSet("pack-"+mode, flag.ContinueOnError)
	inDir := fs.String("in", "", "input safetensors directory")
	outPath := fs.String("out", "", "output packed file path")
	hadamard := fs.Bool("hadamard", true, "apply 32-pt Walsh-Hadamard transform (TQ3)")
	limit := fs.Int("limit", 0, "optional max number of tensors to pack (0 = all)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *inDir == "" || *outPath == "" {
		return fmt.Errorf("--in and --out are required")
	}
	sr, err := nemotronh.OpenSafetensors(*inDir)
	if err != nil {
		return err
	}
	defer sr.Close()

	f, err := os.Create(*outPath)
	if err != nil {
		return err
	}
	defer f.Close()

	magic := "EOSQ4NH1"
	if mode == "tq3" {
		magic = "EOST3NH1"
	}
	if _, err := f.WriteString(magic); err != nil {
		return err
	}
	names := sr.TensorNames()
	packed := 0
	var inBytes, outBytes int64
	for _, name := range names {
		if *limit > 0 && packed >= *limit {
			break
		}
		tm, ok := sr.Info(name)
		if !ok || len(tm.Shape) != 2 {
			continue
		}
		vals, shape, err := sr.ReadFloat32(name)
		if err != nil {
			return fmt.Errorf("read %s: %w", name, err)
		}
		inBytes += int64(len(vals) * 4)
		var nameLen [4]byte
		binary.LittleEndian.PutUint32(nameLen[:], uint32(len(name)))
		_, _ = f.Write(nameLen[:])
		_, _ = f.WriteString(name)
		var dimBuf [8]byte
		binary.LittleEndian.PutUint32(dimBuf[0:4], uint32(shape[0]))
		binary.LittleEndian.PutUint32(dimBuf[4:8], uint32(shape[1]))
		_, _ = f.Write(dimBuf[:])

		if mode == "q4" {
			m, err := nemotronh.PackQ4_0(vals, shape[0], shape[1])
			if err != nil {
				return err
			}
			_, _ = f.Write(m.Codes)
			for _, sc := range m.Scales {
				var sb [2]byte
				binary.LittleEndian.PutUint16(sb[:], sc)
				_, _ = f.Write(sb[:])
			}
			outBytes += int64(len(m.Codes) + len(m.Scales)*2)
		} else {
			m, err := nemotronh.PackTQ3(vals, shape[0], shape[1], *hadamard)
			if err != nil {
				return err
			}
			var hflag [1]byte
			if m.Hadamard {
				hflag[0] = 1
			}
			_, _ = f.Write(hflag[:])
			_, _ = f.Write(m.Codes)
			for _, sc := range m.Scales {
				var sb [2]byte
				binary.LittleEndian.PutUint16(sb[:], sc)
				_, _ = f.Write(sb[:])
			}
			outBytes += int64(1 + len(m.Codes) + len(m.Scales)*2)
		}
		packed++
	}
	ratio := 0.0
	if outBytes > 0 {
		ratio = float64(inBytes) / float64(outBytes)
	}
	fmt.Printf("packed %d 2D tensors (%s): fp32_bytes=%d out_bytes=%d ratio=%.2fx\n",
		packed, mode, inBytes, outBytes, ratio)
	return nil
}

func cmdBench(args []string) error {
	fs := flag.NewFlagSet("bench", flag.ContinueOnError)
	seqLen := fs.Int("seq", 512, "sequence length for Mamba-2 SSD benchmark")
	sparsity := fs.Float64("sparsity", 0.85, "target ReLU^2 sparsity for MoE down_proj")
	iters := fs.Int("iters", 10, "benchmark iterations")
	if err := fs.Parse(args); err != nil {
		return err
	}
	cfg := nemotronh.DefaultCascade3Config()
	rng := rand.New(rand.NewSource(42))
	inter := cfg.MambaIntermediateSize()

	mkRand := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(rng.NormFloat64()) * scale
		}
		return out
	}

	cache, err := nemotronh.NewHybridStateCache(cfg, true)
	if err != nil {
		return err
	}
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	for _, li := range cache.AttnOrder {
		kv := cache.AttnCaches[li]
		for tok := 0; tok < 16; tok++ {
			_ = kv.AppendToken(mkRand(kvDim, 0.3), mkRand(kvDim, 0.3))
		}
	}
	t0 := time.Now()
	snap, err := cache.ExportEOSKV2(101, true)
	if err != nil {
		return err
	}
	var buf bytes.Buffer
	if err := nemotronh.EncodeHybridState(&buf, snap); err != nil {
		return err
	}
	encMS := float64(time.Since(t0).Microseconds()) / 1000.0
	t1 := time.Now()
	if _, err := nemotronh.DecodeHybridState(bytes.NewReader(buf.Bytes())); err != nil {
		return err
	}
	decMS := float64(time.Since(t1).Microseconds()) / 1000.0

	res := map[string]any{
		"eoskv2_seq":       16,
		"eoskv2_bytes":     buf.Len(),
		"eoskv2_encode_ms": encMS,
		"eoskv2_decode_ms": decMS,
		"seq":              *seqLen,
		"sparsity":         *sparsity,
		"backend":          "cpu",
	}

	x := mkRand(*seqLen*inter, 0.25)
	B := mkRand(*seqLen*cfg.NGroups*cfg.SSMStateSize, 0.15)
	C := mkRand(*seqLen*cfg.NGroups*cfg.SSMStateSize, 0.15)
	dt := mkRand(*seqLen*cfg.MambaNumHeads, 0.3)
	dtB := mkRand(cfg.MambaNumHeads, 0.2)
	aLog := make([]float32, cfg.MambaNumHeads)
	for h := range aLog {
		aLog[h] = float32(math.Log(float64(h+1) * 0.05))
	}
	D := mkRand(cfg.MambaNumHeads, 0.5)
	upOut := make([]float32, cfg.NumExpertsPerTok*cfg.MoeIntermediateSize)
	for i := range upOut {
		if rng.Float64() >= *sparsity {
			upOut[i] = float32(rng.Float64()*1.5 + 0.05)
		} else {
			upOut[i] = -float32(rng.Float64() * 1.5)
		}
	}
	wDownT := mkRand(cfg.NumExpertsPerTok*cfg.MoeIntermediateSize*cfg.HiddenSize, 0.05)
	eW := mkRand(cfg.NumExpertsPerTok, 0.5)

	if err := runGPUBench(res, x, B, C, dt, dtB, aLog, D, upOut, wDownT, eW, cfg, *seqLen, *iters); err != nil {
		res["gpu_note"] = err.Error()
	}

	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(res)
}

type chatMessage struct {
	Role             string `json:"role"`
	Content          string `json:"content"`
	ReasoningContent string `json:"reasoning_content,omitempty"`
}

func formatChatML(messages []chatMessage, enableThinking bool) string {
	var b strings.Builder
	loop := messages
	sysMsg := ""
	if len(messages) > 0 && messages[0].Role == "system" {
		sysMsg = messages[0].Content
		loop = messages[1:]
	}
	b.WriteString("<|im_start|>system\n")
	b.WriteString(sysMsg)
	b.WriteString("<|im_end|>\n")
	for _, m := range loop {
		switch m.Role {
		case "assistant":
			content := m.Content
			if strings.TrimSpace(m.ReasoningContent) != "" {
				content = "<think>" + strings.TrimSpace(m.ReasoningContent) + "</think>" + strings.TrimSpace(m.Content)
			} else if !strings.Contains(content, "<think>") && !strings.Contains(content, "</think>") {
				content = "<think></think>" + content
			}
			b.WriteString("<|im_start|>assistant\n")
			b.WriteString(strings.TrimSpace(content))
			b.WriteString("<|im_end|>\n")
		case "user", "system":
			b.WriteString("<|im_start|>")
			b.WriteString(m.Role)
			b.WriteByte('\n')
			b.WriteString(m.Content)
			b.WriteString("<|im_end|>\n")
		default:
			b.WriteString("<|im_start|>")
			b.WriteString(m.Role)
			b.WriteByte('\n')
			b.WriteString(m.Content)
			b.WriteString("<|im_end|>\n")
		}
	}
	if enableThinking {
		b.WriteString("<|im_start|>assistant\n<think>")
	} else {
		b.WriteString("<|im_start|>assistant\n<think></think>")
	}
	return b.String()
}

func sampleTemperature(logits []float32, temp float64, rng *rand.Rand) int {
	if temp <= 0 || len(logits) == 0 {
		best := 0
		bv := logits[0]
		for i := 1; i < len(logits); i++ {
			if logits[i] > bv {
				bv = logits[i]
				best = i
			}
		}
		return best
	}
	invT := 1.0 / temp
	maxL := float64(logits[0]) * invT
	for i := 1; i < len(logits); i++ {
		v := float64(logits[i]) * invT
		if v > maxL {
			maxL = v
		}
	}
	sum := 0.0
	probs := make([]float64, len(logits))
	for i, l := range logits {
		p := math.Exp(float64(l)*invT - maxL)
		probs[i] = p
		sum += p
	}
	target := rng.Float64() * sum
	run := 0.0
	for i, p := range probs {
		run += p
		if run >= target {
			return i
		}
	}
	return len(logits) - 1
}

func splitThinkContent(raw string, startedInThink bool) (reasoning, content string) {
	if startedInThink {
		raw = "<think>" + raw
	}
	if idx := strings.Index(raw, "</think>"); idx >= 0 {
		left := raw[:idx]
		left = strings.TrimPrefix(left, "<think>")
		return strings.TrimSpace(left), strings.TrimSpace(raw[idx+len("</think>"):])
	}
	if strings.HasPrefix(raw, "<think>") {
		return strings.TrimSpace(strings.TrimPrefix(raw, "<think>")), ""
	}
	return "", raw
}

type cascadeEngine interface {
	Config() nemotronh.NemotronHConfig
	SeqLen() int
	UsedBytes() uint64
	Reset()
	Close() error
	StepToken(tokID int, wantLogits bool) (int, []float32, error)
	PrefillTokens(tokIDs []int, wantLogits bool) (int, []float32, error)
}

type realServeEngine struct {
	mu              sync.Mutex
	model           cascadeEngine
	cudaModel       *nemotronh.ResidentCUDAModel
	tok             *eosruntime.HFBPETokenizer
	eosSet          map[int]bool
	defaultThinking bool
	maxCtx          int
	backendName     string
	modelName       string
}

type realServeOpts struct {
	modelDir        string
	maxCtx          int
	defaultThinking bool
	backend         string
	vramGB          float64
	hostRAMGB       float64
	kvBits          int
	expertQuant     string
	tq3Cache        string
}

func newRealServeEngine(opts realServeOpts) (*realServeEngine, error) {
	tok, err := eosruntime.LoadHFBPETokenizerFromDir(opts.modelDir)
	if err != nil {
		return nil, fmt.Errorf("load tokenizer: %w", err)
	}
	backend := strings.ToLower(strings.TrimSpace(opts.backend))
	if backend == "" || backend == "auto" {
		if runtime.GOOS == "darwin" {
			backend = "metal"
		} else {
			backend = "cuda"
		}
	}
	var model cascadeEngine
	var cudaModel *nemotronh.ResidentCUDAModel
	var bName string
	switch backend {
	case "metal":
		mm, merr := nemotronh.OpenResidentMLX4Metal(opts.modelDir, opts.maxCtx)
		if merr != nil {
			return nil, merr
		}
		model = mm
		bName = "metal4-mlx4"
	case "cuda":
		cm, cerr := nemotronh.OpenResidentMLX4CUDA(opts.modelDir, nemotronh.ResidentCUDAOptions{
			VRAMCapGiB:    opts.vramGB,
			HostRAMCapGiB: opts.hostRAMGB,
			MaxCtx:        opts.maxCtx,
			KVBits:        opts.kvBits,
			ExpertQuant:   opts.expertQuant,
			TQ3Cache:      opts.tq3Cache,
		})
		if cerr != nil {
			return nil, cerr
		}
		model = cm
		cudaModel = cm
		bName = fmt.Sprintf("cuda-%s-kv%d", opts.expertQuant, opts.kvBits)
	default:
		return nil, fmt.Errorf("unsupported backend %q (want auto|metal|cuda)", opts.backend)
	}
	cfg := model.Config()
	eosSet := make(map[int]bool, len(cfg.EOSTokenIDs)+2)
	for _, id := range cfg.EOSTokenIDs {
		eosSet[id] = true
	}
	if len(eosSet) == 0 {
		eosSet[2] = true
		eosSet[11] = true
	}
	return &realServeEngine{
		model:           model,
		cudaModel:       cudaModel,
		tok:             tok,
		eosSet:          eosSet,
		defaultThinking: opts.defaultThinking,
		maxCtx:          opts.maxCtx,
		backendName:     bName,
		modelName:       "nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
	}, nil
}

func newServeMux(cfg nemotronh.NemotronHConfig, eng *realServeEngine) *http.ServeMux {
	mux := http.NewServeMux()
	var mu sync.Mutex

	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		pc, _ := cfg.CountLayers()
		resp := map[string]any{
			"ok":          true,
			"status":      "ok",
			"model":       "nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
			"layers":      cfg.NumHiddenLayers,
			"counts":      pc,
			"state_codec": "EOSKV2",
			"mode":        "synthetic",
		}
		if eng != nil {
			resp["mode"] = "real"
			resp["backend"] = eng.backendName
			resp["max_ctx"] = eng.maxCtx
			resp["used_bytes"] = eng.model.UsedBytes()
			resp["default_thinking"] = eng.defaultThinking
			if eng.cudaModel != nil {
				resp["cuda_stats"] = eng.cudaModel.Stats()
			}
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	})

	mux.HandleFunc("/v1/internal/prefill_kv", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		var req struct {
			PromptIDs []int `json:"prompt_ids"`
			Q4KV      *bool `json:"q4_kv,omitempty"`
			MambaFP16 *bool `json:"mamba_fp16,omitempty"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 16<<20)).Decode(&req); err != nil {
			http.Error(w, fmt.Sprintf("invalid json: %v", err), http.StatusBadRequest)
			return
		}
		if len(req.PromptIDs) == 0 {
			http.Error(w, "prompt_ids must be non-empty", http.StatusBadRequest)
			return
		}
		q4KV := true
		if req.Q4KV != nil {
			q4KV = *req.Q4KV
		}
		mFP16 := true
		if req.MambaFP16 != nil {
			mFP16 = *req.MambaFP16
		}

		mu.Lock()
		defer mu.Unlock()
		start := time.Now()
		cache, err := nemotronh.NewHybridStateCache(cfg, q4KV)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
		kRow := make([]float32, kvDim)
		vRow := make([]float32, kvDim)
		for pos, tid := range req.PromptIDs {
			f := float32((tid%1024)-512) / 512.0
			for d := 0; d < kvDim; d++ {
				kRow[d] = f * float32(math.Cos(float64(pos+d)*0.01))
				vRow[d] = f * float32(math.Sin(float64(pos+d)*0.01))
			}
			for _, li := range cache.AttnOrder {
				if err := cache.AttnCaches[li].AppendToken(kRow, vRow); err != nil {
					http.Error(w, err.Error(), http.StatusInternalServerError)
					return
				}
			}
		}
		for i, li := range cache.MambaOrder {
			st := cache.MambaStates[li]
			last := float32(req.PromptIDs[len(req.PromptIDs)-1]%257) / 257.0
			st.ConvState[0] = last + float32(i)*1e-3
			st.SSMState[0] = last * 0.5
		}
		firstTok := (req.PromptIDs[len(req.PromptIDs)-1] + 1) % cfg.VocabSize
		snap, err := cache.ExportEOSKV2(firstTok, mFP16)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		var buf bytes.Buffer
		if err := nemotronh.EncodeHybridState(&buf, snap); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		elapsedMS := float64(time.Since(start).Microseconds()) / 1000.0
		w.Header().Set("Content-Type", "application/octet-stream")
		w.Header().Set("X-Eos-Format", "EOSKV2")
		w.Header().Set("X-Eos-First-Token", strconv.Itoa(firstTok))
		w.Header().Set("X-Eos-Seq-Len", strconv.Itoa(len(req.PromptIDs)))
		w.Header().Set("X-Eos-Wire-Bytes", strconv.Itoa(buf.Len()))
		w.Header().Set("X-Eos-Prefill-Ms", fmt.Sprintf("%.3f", elapsedMS))
		w.Header().Set("X-Eos-Mode", "synthetic")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(buf.Bytes())
	})

	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		var req struct {
			Model              string        `json:"model"`
			Messages           []chatMessage `json:"messages"`
			MaxTokens          int           `json:"max_tokens,omitempty"`
			Temperature        *float64      `json:"temperature,omitempty"`
			Stream             bool          `json:"stream,omitempty"`
			EnableThinking     *bool         `json:"enable_thinking,omitempty"`
			ReasoningEffort    string        `json:"reasoning_effort,omitempty"`
			ChatTemplateKwargs struct {
				EnableThinking *bool `json:"enable_thinking,omitempty"`
			} `json:"chat_template_kwargs,omitempty"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 8<<20)).Decode(&req); err != nil {
			http.Error(w, fmt.Sprintf("invalid json: %v", err), http.StatusBadRequest)
			return
		}
		model := req.Model
		if model == "" {
			model = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"
		}
		created := time.Now().Unix()

		if eng == nil {
			lastMsg := ""
			if len(req.Messages) > 0 {
				lastMsg = req.Messages[len(req.Messages)-1].Content
			}
			reply := fmt.Sprintf("[eos-nemotron dry-run] Cascade-3 (52L: 23M/23E/6*) received %d chars: %s",
				len(lastMsg), strings.TrimSpace(lastMsg))
			if req.Stream {
				w.Header().Set("Content-Type", "text/event-stream")
				w.Header().Set("Cache-Control", "no-cache")
				chunk := map[string]any{
					"id": "chatcmpl-nemotronh-0", "object": "chat.completion.chunk",
					"created": created, "model": model,
					"choices": []map[string]any{{
						"index": 0, "delta": map[string]string{"role": "assistant", "content": reply},
						"finish_reason": "stop",
					}},
				}
				b, _ := json.Marshal(chunk)
				fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", b)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"id": "chatcmpl-nemotronh-0", "object": "chat.completion",
				"created": created, "model": model,
				"choices": []map[string]any{{
					"index": 0, "message": map[string]string{"role": "assistant", "content": reply},
					"finish_reason": "stop",
				}},
				"usage": map[string]int{
					"prompt_tokens": len(lastMsg), "completion_tokens": len(reply),
					"total_tokens": len(lastMsg) + len(reply),
				},
			})
			return
		}

		// Real Cascade-3 MLX-4bit Metal 4 inference path.
		enableThinking := eng.defaultThinking
		if req.EnableThinking != nil {
			enableThinking = *req.EnableThinking
		} else if req.ChatTemplateKwargs.EnableThinking != nil {
			enableThinking = *req.ChatTemplateKwargs.EnableThinking
		} else if req.ReasoningEffort != "" {
			re := strings.ToLower(strings.TrimSpace(req.ReasoningEffort))
			enableThinking = re != "none" && re != "off" && re != "direct"
		}
		maxTokens := req.MaxTokens
		if maxTokens <= 0 {
			maxTokens = 512
		}
		temp := 0.0
		if req.Temperature != nil {
			temp = *req.Temperature
		}

		promptText := formatChatML(req.Messages, enableThinking)
		promptIDs := eng.tok.Encode(promptText)
		if len(promptIDs) == 0 {
			http.Error(w, "empty encoded prompt", http.StatusBadRequest)
			return
		}
		if len(promptIDs)+1 >= eng.maxCtx {
			http.Error(w, fmt.Sprintf("prompt length %d exceeds max_ctx %d", len(promptIDs), eng.maxCtx), http.StatusBadRequest)
			return
		}

		eng.mu.Lock()
		defer eng.mu.Unlock()
		eng.model.Reset()

		wantLogits := temp > 0
		pInts := make([]int, len(promptIDs))
		for i, id := range promptIDs {
			pInts[i] = int(id)
		}
		tPrefill := time.Now()
		nextTok, logits, err := eng.model.PrefillTokens(pInts, wantLogits)
		if err != nil {
			http.Error(w, fmt.Sprintf("prefill: %v", err), http.StatusInternalServerError)
			return
		}
		prefillMS := float64(time.Since(tPrefill).Microseconds()) / 1000.0
		rng := rand.New(rand.NewSource(time.Now().UnixNano()))
		if wantLogits {
			nextTok = sampleTemperature(logits, temp, rng)
		}

		var flusher http.Flusher
		if req.Stream {
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			w.Header().Set("X-Accel-Buffering", "no")
			flusher, _ = w.(http.Flusher)
		}

		emitChunk := func(delta map[string]string, finish any) {
			chunk := map[string]any{
				"id": "chatcmpl-cascade3", "object": "chat.completion.chunk",
				"created": created, "model": model,
				"choices": []map[string]any{{
					"index": 0, "delta": delta, "finish_reason": finish,
				}},
			}
			b, _ := json.Marshal(chunk)
			fmt.Fprintf(w, "data: %s\n\n", b)
			if flusher != nil {
				flusher.Flush()
			}
		}

		tDecode := time.Now()
		genIDs := make([]int32, 0, maxTokens)
		finishReason := "length"
		prevText := ""
		inThink := enableThinking
		for step := 0; step < maxTokens; step++ {
			if eng.eosSet[nextTok] {
				finishReason = "stop"
				break
			}
			genIDs = append(genIDs, int32(nextTok))
			if req.Stream {
				curText := eng.tok.DecodeWithOptions(genIDs, true)
				if len(curText) > len(prevText) {
					diff := curText[len(prevText):]
					prevText = curText
					if inThink {
						if idx := strings.Index(diff, "</think>"); idx >= 0 {
							if idx > 0 {
								emitChunk(map[string]string{"reasoning_content": diff[:idx]}, nil)
							}
							inThink = false
							after := diff[idx+len("</think>"):]
							if after != "" {
								emitChunk(map[string]string{"content": after}, nil)
							}
						} else {
							emitChunk(map[string]string{"reasoning_content": diff}, nil)
						}
					} else {
						emitChunk(map[string]string{"content": diff}, nil)
					}
				}
			}
			if step == maxTokens-1 || eng.model.SeqLen() >= eng.maxCtx {
				break
			}
			nextTok, logits, err = eng.model.StepToken(nextTok, wantLogits)
			if err != nil {
				if req.Stream {
					fmt.Fprintf(w, "data: [DONE]\n\n")
					if flusher != nil {
						flusher.Flush()
					}
					return
				}
				http.Error(w, fmt.Sprintf("decode step %d: %v", step, err), http.StatusInternalServerError)
				return
			}
			if wantLogits {
				nextTok = sampleTemperature(logits, temp, rng)
			}
		}
		decodeMS := float64(time.Since(tDecode).Microseconds()) / 1000.0
		prefillTPS := 0.0
		if prefillMS > 0 {
			prefillTPS = float64(len(promptIDs)) * 1000.0 / prefillMS
		}
		decodeTPS := 0.0
		if decodeMS > 0 && len(genIDs) > 0 {
			decodeTPS = float64(len(genIDs)) * 1000.0 / decodeMS
		}

		if req.Stream {
			emitChunk(map[string]string{}, finishReason)
			fmt.Fprintf(w, "data: [DONE]\n\n")
			if flusher != nil {
				flusher.Flush()
			}
			return
		}

		fullText := eng.tok.DecodeWithOptions(genIDs, true)
		reasoning, content := splitThinkContent(fullText, enableThinking)
		msg := map[string]any{"role": "assistant", "content": content}
		if reasoning != "" {
			msg["reasoning_content"] = reasoning
		}
		statsMap := map[string]any{
			"prefill_ms":          prefillMS,
			"decode_ms":           decodeMS,
			"prefill_tok_per_sec": prefillTPS,
			"decode_tok_per_sec":  decodeTPS,
			"prompt_tokens":       len(promptIDs),
			"generated_tokens":    len(genIDs),
			"used_bytes":          eng.model.UsedBytes(),
			"backend":             eng.backendName,
			"thinking_enabled":    enableThinking,
		}
		if eng.cudaModel != nil {
			statsMap["cuda_stats"] = eng.cudaModel.Stats()
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id": "chatcmpl-cascade3", "object": "chat.completion",
			"created": created, "model": model,
			"choices": []map[string]any{{
				"index": 0, "message": msg, "finish_reason": finishReason,
			}},
			"usage": map[string]any{
				"prompt_tokens":     len(promptIDs),
				"completion_tokens": len(genIDs),
				"total_tokens":      len(promptIDs) + len(genIDs),
				"prompt_tokens_details": map[string]any{
					"cached_tokens": 0,
				},
			},
			"eos_stats": statsMap,
		})
	})

	return mux
}

func cmdServe(args []string) error {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	addr := fs.String("addr", ":8080", "HTTP listen address")
	cfgPath := fs.String("config", "", "optional config.json path")
	modelDir := fs.String("model", "", "optional MLX-4bit Cascade-3 model directory for real GPU serving")
	maxCtx := fs.Int("max-ctx", 32768, "maximum context length (KV cache allocated for 6 NoPE GQA layers)")
	defaultThinking := fs.Bool("default-thinking", false, "enable <think> mode by default when request omits enable_thinking")
	backend := fs.String("backend", "auto", "inference backend: auto|metal|cuda")
	vramGB := fs.Float64("vram-gb", 0, "CUDA VRAM budget in GiB (0 uses live free VRAM minus 1 GiB headroom)")
	hostRAMGB := fs.Float64("host-ram-gb", 4.0, "CUDA max host RAM GiB for cold-expert LRU cache (streams from disk when exceeded)")
	kvBits := fs.Int("kv-bits", 4, "NoPE GQA KV cache precision: 4 or 16")
	expertQuant := fs.String("expert-quant", "", "routed expert mode: mlx4 (exact 4-bit) or tq3 (3-bit Hadamard; empty=auto)")
	tq3Cache := fs.String("tq3-cache", "", "optional path to cache/load packed TQ3 experts on disk")
	prefixCacheMiB := fs.Int("prefix-cache-mib", 0, "hybrid prefix cache budget in MiB (0=auto, -1=disable)")
	speculative := fs.String("speculative", "auto", "speculative decoding mode: auto|off|prompt")
	if err := fs.Parse(args); err != nil {
		return err
	}
	cfg := nemotronh.DefaultCascade3Config()
	if *cfgPath != "" {
		var err error
		cfg, err = nemotronh.LoadConfigFile(*cfgPath)
		if err != nil {
			return err
		}
	}
	if *modelDir != "" {
		info, ierr := eosruntime.DetectCheckpoint(*modelDir)
		if ierr != nil {
			return ierr
		}
		opts := eosserve.ServeOptions{
			ListenAddr:      *addr,
			Backend:         *backend,
			VRAMCapGiB:      *vramGB,
			HostRAMCapGiB:   *hostRAMGB,
			KVBits:          *kvBits,
			MaxCtx:          *maxCtx,
			ExpertQuant:     *expertQuant,
			TQ3Cache:        *tq3Cache,
			PrefixCacheMiB:  *prefixCacheMiB,
			Speculative:     *speculative,
			DefaultThinking: *defaultThinking,
		}
		hw := eosserve.DetectHardware(opts.VRAMCapGiB)
		plan := eosserve.PlanConsumerServing(info, hw, opts)
		eng, err := eosserve.OpenNemotronEngine(*modelDir, "", plan, opts)
		if err != nil {
			return err
		}
		defer eng.Close()
		ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
		defer stop()
		return eosserve.Serve(ctx, *addr, eng, os.Stderr)
	}
	var eng *realServeEngine
	srv := &http.Server{
		Addr:              *addr,
		Handler:           newServeMux(cfg, eng),
		ReadHeaderTimeout: 10 * time.Second,
	}
	fmt.Printf("eos-nemotron listening on %s (EOSKV2 enabled, mode=%s)\n", *addr, func() string {
		if eng != nil {
			return "real"
		}
		return "synthetic"
	}())
	return srv.ListenAndServe()
}
