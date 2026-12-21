package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"math/rand"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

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

	// EOSKV2 encode/decode microbenchmark on full Cascade-3 state (23M FP16 + 6* Q4, seq=16).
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

	// Optional GPU bench via platform helper.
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

func newServeMux(cfg nemotronh.NemotronHConfig) *http.ServeMux {
	mux := http.NewServeMux()
	var mu sync.Mutex

	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		pc, _ := cfg.CountLayers()
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"status":      "ok",
			"model":       "nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
			"layers":      cfg.NumHiddenLayers,
			"counts":      pc,
			"state_codec": "EOSKV2",
		})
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
		// Seed deterministic hybrid state from prompt IDs (weights not loaded in skeleton mode).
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
			Model    string `json:"model"`
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
			Stream bool `json:"stream,omitempty"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 4<<20)).Decode(&req); err != nil {
			http.Error(w, fmt.Sprintf("invalid json: %v", err), http.StatusBadRequest)
			return
		}
		model := req.Model
		if model == "" {
			model = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"
		}
		lastMsg := ""
		if len(req.Messages) > 0 {
			lastMsg = req.Messages[len(req.Messages)-1].Content
		}
		reply := fmt.Sprintf("[eos-nemotron dry-run] Cascade-3 (52L: 23M/23E/6*) received %d chars: %s",
			len(lastMsg), strings.TrimSpace(lastMsg))
		created := time.Now().Unix()

		if req.Stream {
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			chunk := map[string]any{
				"id":      "chatcmpl-nemotronh-0",
				"object":  "chat.completion.chunk",
				"created": created,
				"model":   model,
				"choices": []map[string]any{{
					"index":         0,
					"delta":         map[string]string{"role": "assistant", "content": reply},
					"finish_reason": "stop",
				}},
			}
			b, _ := json.Marshal(chunk)
			fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", b)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":      "chatcmpl-nemotronh-0",
			"object":  "chat.completion",
			"created": created,
			"model":   model,
			"choices": []map[string]any{{
				"index":         0,
				"message":       map[string]string{"role": "assistant", "content": reply},
				"finish_reason": "stop",
			}},
			"usage": map[string]int{
				"prompt_tokens":     len(lastMsg),
				"completion_tokens": len(reply),
				"total_tokens":      len(lastMsg) + len(reply),
			},
		})
	})

	return mux
}

func cmdServe(args []string) error {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	addr := fs.String("addr", ":8080", "HTTP listen address")
	cfgPath := fs.String("config", "", "optional config.json path")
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
	srv := &http.Server{
		Addr:              *addr,
		Handler:           newServeMux(cfg),
		ReadHeaderTimeout: 10 * time.Second,
	}
	fmt.Printf("eos-nemotron listening on %s (EOSKV2 enabled)\n", *addr)
	return srv.ListenAndServe()
}
