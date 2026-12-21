package main

import (
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"m31labs.dev/eos/runtime/museglimmer"
)

var auditLogitsMagic = [8]byte{'E', 'O', 'S', 'L', 'G', 'T', '0', '1'}

// auditLogitsDump holds captured logits for a sequence of token positions.
// Binary wire layout (little-endian):
//   - magic:     [8]byte ("EOSLGT01")
//   - nPos:      uint32
//   - vocabSize: uint32
//   - kvBits:    uint32
//   - reserved:  uint32 (0)
//   - positions: [nPos]int32
//   - logits:    [nPos * vocabSize]float32 (row-major)
//   - argmax:    [nPos]int32
type auditLogitsDump struct {
	KVBits    uint32
	VocabSize uint32
	Positions []int32
	Logits    []float32
	Argmax    []int32
}

type auditBatchItem struct {
	Name          string `json:"name"`
	Tokens        []int  `json:"tokens"`
	EvalPositions []int  `json:"eval_positions,omitempty"`
	EvalTail      int    `json:"eval_tail,omitempty"`
	EvalStart     int    `json:"eval_start,omitempty"`
	Out           string `json:"out"`
}

type auditLogitsSummary struct {
	Name        string  `json:"name,omitempty"`
	ModelDir    string  `json:"model_dir"`
	Out         string  `json:"out"`
	DeviceName  string  `json:"device_name"`
	KVBits      int     `json:"kv_bits"`
	MaxCtx      int     `json:"max_ctx"`
	GPULayers   int     `json:"gpu_layers"`
	CPULayers   int     `json:"cpu_layers"`
	LMHeadGPU   bool    `json:"lm_head_gpu"`
	TotalTokens int     `json:"total_tokens"`
	NPos        int     `json:"n_pos"`
	VocabSize   int     `json:"vocab_size"`
	Positions   []int32 `json:"positions"`
	Argmax      []int32 `json:"argmax"`
	LoadMS      float64 `json:"load_ms"`
	ForwardMS   float64 `json:"forward_ms"`
	TokPerSec   float64 `json:"tok_per_sec"`
}

func encodeAuditLogits(w io.Writer, d auditLogitsDump) error {
	nPos := len(d.Positions)
	if len(d.Argmax) != nPos {
		return fmt.Errorf("audit logits: argmax len %d != positions len %d", len(d.Argmax), nPos)
	}
	wantLogits := nPos * int(d.VocabSize)
	if len(d.Logits) != wantLogits {
		return fmt.Errorf("audit logits: logits len %d != %d*%d (%d)", len(d.Logits), nPos, d.VocabSize, wantLogits)
	}
	if _, err := w.Write(auditLogitsMagic[:]); err != nil {
		return err
	}
	hdr := [4]uint32{uint32(nPos), d.VocabSize, d.KVBits, 0}
	if err := binary.Write(w, binary.LittleEndian, hdr); err != nil {
		return err
	}
	if nPos > 0 {
		if err := binary.Write(w, binary.LittleEndian, d.Positions); err != nil {
			return err
		}
		if err := binary.Write(w, binary.LittleEndian, d.Logits); err != nil {
			return err
		}
		if err := binary.Write(w, binary.LittleEndian, d.Argmax); err != nil {
			return err
		}
	}
	return nil
}

func decodeAuditLogits(r io.Reader) (auditLogitsDump, error) {
	var magic [8]byte
	if _, err := io.ReadFull(r, magic[:]); err != nil {
		return auditLogitsDump{}, err
	}
	if magic != auditLogitsMagic {
		return auditLogitsDump{}, fmt.Errorf("audit logits: bad magic %q", string(magic[:]))
	}
	var hdr [4]uint32
	if err := binary.Read(r, binary.LittleEndian, &hdr); err != nil {
		return auditLogitsDump{}, err
	}
	nPos := int(hdr[0])
	vocab := hdr[1]
	d := auditLogitsDump{
		KVBits:    hdr[2],
		VocabSize: vocab,
		Positions: make([]int32, nPos),
		Logits:    make([]float32, nPos*int(vocab)),
		Argmax:    make([]int32, nPos),
	}
	if nPos > 0 {
		if err := binary.Read(r, binary.LittleEndian, d.Positions); err != nil {
			return auditLogitsDump{}, err
		}
		if err := binary.Read(r, binary.LittleEndian, d.Logits); err != nil {
			return auditLogitsDump{}, err
		}
		if err := binary.Read(r, binary.LittleEndian, d.Argmax); err != nil {
			return auditLogitsDump{}, err
		}
	}
	return d, nil
}

func writeAuditLogitsFile(path string, d auditLogitsDump) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	encErr := encodeAuditLogits(f, d)
	closeErr := f.Close()
	if encErr != nil {
		return encErr
	}
	return closeErr
}

func parseTokenIDList(s string) ([]int, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil, fmt.Errorf("token list is empty")
	}
	fields := strings.FieldsFunc(s, func(r rune) bool {
		return r == ',' || r == ' ' || r == '\t' || r == '\n' || r == '\r'
	})
	ids := make([]int, 0, len(fields))
	for _, f := range fields {
		id, err := strconv.Atoi(f)
		if err != nil {
			return nil, fmt.Errorf("invalid token id %q: %w", f, err)
		}
		if id < 0 {
			return nil, fmt.Errorf("negative token id %d", id)
		}
		ids = append(ids, id)
	}
	if len(ids) == 0 {
		return nil, fmt.Errorf("token list is empty")
	}
	return ids, nil
}

func resolveEvalPositionSet(total int, evalPositions []int, evalStart, evalTail int) (map[int]bool, error) {
	if total <= 0 {
		return nil, fmt.Errorf("total tokens must be positive")
	}
	set := make(map[int]bool)
	if len(evalPositions) > 0 {
		for _, p := range evalPositions {
			if p < 0 || p >= total {
				return nil, fmt.Errorf("eval position %d out of range [0,%d)", p, total)
			}
			set[p] = true
		}
		return set, nil
	}
	start := evalStart
	if start < 0 {
		start = 0
	}
	if evalTail > 0 && total-evalTail > start {
		start = total - evalTail
	}
	if start >= total {
		return nil, fmt.Errorf("eval start %d >= total tokens %d", start, total)
	}
	for p := start; p < total; p++ {
		set[p] = true
	}
	return set, nil
}

func argmaxFloat32(x []float32) int32 {
	best := 0
	bestVal := float64(x[0])
	for i := 1; i < len(x); i++ {
		v := float64(x[i])
		if math.IsNaN(bestVal) && !math.IsNaN(v) {
			best = i
			bestVal = v
		} else if v > bestVal {
			best = i
			bestVal = v
		}
	}
	return int32(best)
}

func runAuditSequence(eng glimmerEngine, tokens []int, evalSet map[int]bool, kvBits int, vocabSize int) (auditLogitsDump, float64, error) {
	eng.Reset()
	nEval := len(evalSet)
	dump := auditLogitsDump{
		KVBits:    uint32(kvBits),
		VocabSize: uint32(vocabSize),
		Positions: make([]int32, 0, nEval),
		Logits:    make([]float32, 0, nEval*vocabSize),
		Argmax:    make([]int32, 0, nEval),
	}
	t0 := time.Now()
	for pos, tokID := range tokens {
		if evalSet[pos] {
			logits, err := eng.ForwardToken(tokID)
			if err != nil {
				return auditLogitsDump{}, 0, fmt.Errorf("ForwardToken(pos=%d, id=%d): %w", pos, tokID, err)
			}
			if vocabSize == 0 {
				vocabSize = len(logits)
				dump.VocabSize = uint32(vocabSize)
			} else if len(logits) != vocabSize {
				return auditLogitsDump{}, 0, fmt.Errorf("unexpected logit length %d != %d at pos %d", len(logits), vocabSize, pos)
			}
			dump.Positions = append(dump.Positions, int32(pos))
			dump.Logits = append(dump.Logits, logits...)
			dump.Argmax = append(dump.Argmax, argmaxFloat32(logits))
		} else {
			if _, err := eng.ForwardTokenGreedy(tokID); err != nil {
				return auditLogitsDump{}, 0, fmt.Errorf("ForwardTokenGreedy(pos=%d, id=%d): %w", pos, tokID, err)
			}
		}
	}
	elapsedMS := float64(time.Since(t0)) / float64(time.Millisecond)
	return dump, elapsedMS, nil
}

func parseAuditLogitsArgs(args []string, stderr io.Writer) (
	modelDir, tokensArg, tokensFile, outPath, batchPath string,
	kvBits int, vramGB float64, pinSpill uint64, maxCtx, evalStart, evalTail int,
	ok bool, exitCode int,
) {
	fs := flag.NewFlagSet("audit-logits", flag.ContinueOnError)
	fs.SetOutput(stderr)
	m := fs.String("model", "", "path to Muse-Glimmer-1.5-30B-NVFP4 directory")
	t := fs.String("tokens", "", "comma-separated token IDs")
	tf := fs.String("tokens-file", "", "path to file containing comma/whitespace-separated token IDs")
	o := fs.String("out", "", "output binary logit dump path")
	b := fs.String("batch", "", "optional JSON manifest of audit items to run in one engine load")
	kv := fs.Int("kv-bits", 4, "full-attention KV cache bits (4 or 16)")
	vr := fs.Float64("vram-gb", 0, "optional VRAM cap in GiB (0 uses live free VRAM)")
	ps := fs.Uint64("pin-spill-mib", 0, "maximum MiB of host memory to pin for staged CUDA layers")
	mc := fs.Int("max-ctx", 4096, "full-attention KV cache context slots")
	es := fs.Int("eval-start", 0, "first position index to record logits for")
	et := fs.Int("eval-tail", 0, "record logits only for the last N positions (0=all from eval-start)")
	if err := fs.Parse(reorderArgs(args, map[string]bool{
		"model": true, "tokens": true, "tokens-file": true, "out": true, "batch": true,
		"kv-bits": true, "vram-gb": true, "pin-spill-mib": true, "max-ctx": true,
		"eval-start": true, "eval-tail": true,
	})); err != nil {
		return "", "", "", "", "", 0, 0, 0, 0, 0, 0, false, 2
	}
	if *m == "" {
		fmt.Fprintln(stderr, "usage: eos-glimmer audit-logits --model <dir> (--tokens <ids> | --tokens-file <path> | --batch <manifest.json>) [--out <logits.bin>] [--kv-bits 4|16] [--vram-gb 0] [--max-ctx 4096] [--eval-start 0] [--eval-tail 0]")
		return "", "", "", "", "", 0, 0, 0, 0, 0, 0, false, 2
	}
	if *kv != 4 && *kv != 16 {
		fmt.Fprintf(stderr, "eos-glimmer: audit-logits: invalid --kv-bits %d (must be 4 or 16)\n", *kv)
		return "", "", "", "", "", 0, 0, 0, 0, 0, 0, false, 2
	}
	if *b == "" && (*o == "" || (*t == "" && *tf == "")) {
		fmt.Fprintln(stderr, "eos-glimmer: audit-logits: require --batch <manifest.json> OR (--out <logits.bin> and (--tokens | --tokens-file))")
		return "", "", "", "", "", 0, 0, 0, 0, 0, 0, false, 2
	}
	if *t != "" && *tf != "" {
		fmt.Fprintln(stderr, "eos-glimmer: audit-logits: specify only one of --tokens or --tokens-file")
		return "", "", "", "", "", 0, 0, 0, 0, 0, 0, false, 2
	}
	return *m, *t, *tf, *o, *b, *kv, *vr, *ps, *mc, *es, *et, true, 0
}

func cmdAuditLogits(args []string, stdout, stderr io.Writer) int {
	modelDir, tokensArg, tokensFile, outPath, batchPath, kvBits, vramGB, pinSpill, maxCtx, evalStart, evalTail, ok, code := parseAuditLogitsArgs(args, stderr)
	if !ok {
		return code
	}

	var items []auditBatchItem
	if batchPath != "" {
		raw, err := os.ReadFile(batchPath)
		if err != nil {
			fmt.Fprintf(stderr, "eos-glimmer: audit-logits: read batch: %v\n", err)
			return 1
		}
		if err := json.Unmarshal(raw, &items); err != nil {
			fmt.Fprintf(stderr, "eos-glimmer: audit-logits: parse batch: %v\n", err)
			return 1
		}
		if len(items) == 0 {
			fmt.Fprintln(stderr, "eos-glimmer: audit-logits: empty batch manifest")
			return 1
		}
	} else {
		var tokenStr string
		if tokensFile != "" {
			raw, err := os.ReadFile(tokensFile)
			if err != nil {
				fmt.Fprintf(stderr, "eos-glimmer: audit-logits: read tokens-file: %v\n", err)
				return 1
			}
			tokenStr = string(raw)
		} else {
			tokenStr = tokensArg
		}
		ids, err := parseTokenIDList(tokenStr)
		if err != nil {
			fmt.Fprintf(stderr, "eos-glimmer: audit-logits: %v\n", err)
			return 1
		}
		items = []auditBatchItem{{
			Tokens:    ids,
			EvalStart: evalStart,
			EvalTail:  evalTail,
			Out:       outPath,
		}}
	}

	eng, err := openGlimmerEngineWithOptions(modelDir, museglimmer.SM120Options{
		VRAMCapGiB:    vramGB,
		PinSpillMiB:   pinSpill,
		FullKVBits:    kvBits,
		MaxFullSlots:  maxCtx,
		MaxBatchSlots: 1,
	})
	if err != nil {
		fmt.Fprintf(stderr, "eos-glimmer: audit-logits: open engine: %v\n", err)
		return 1
	}
	defer eng.Close()

	st := eng.Stats()
	cfg := eng.Config()
	vocab := cfg.TextConfig.VocabSize
	fmt.Fprintf(stderr, "audit-logits loaded %s: gpu_layers=%d cpu_layers=%d lm_head_gpu=%v kv=Q%d ctx=%d vocab=%d gpu_used=%.1fMiB load=%.1fms\n",
		st.DeviceName, st.GPULayers, st.CPULayers, st.LMHeadOnGPU, st.FullKVBits, st.MaxFullSlots, vocab, st.GPUUsedMiB, st.LoadMS)

	summaries := make([]auditLogitsSummary, 0, len(items))
	for idx, it := range items {
		evalSet, err := resolveEvalPositionSet(len(it.Tokens), it.EvalPositions, it.EvalStart, it.EvalTail)
		if err != nil {
			fmt.Fprintf(stderr, "eos-glimmer: audit-logits: item %d (%s): %v\n", idx, it.Name, err)
			return 1
		}
		if len(it.Tokens) > st.MaxFullSlots {
			fmt.Fprintf(stderr, "eos-glimmer: audit-logits: item %d (%s): %d tokens exceeds max_ctx %d\n", idx, it.Name, len(it.Tokens), st.MaxFullSlots)
			return 1
		}
		dump, fwdMS, err := runAuditSequence(eng, it.Tokens, evalSet, st.FullKVBits, vocab)
		if err != nil {
			fmt.Fprintf(stderr, "eos-glimmer: audit-logits: item %d (%s): %v\n", idx, it.Name, err)
			return 1
		}
		if err := writeAuditLogitsFile(it.Out, dump); err != nil {
			fmt.Fprintf(stderr, "eos-glimmer: audit-logits: write %s: %v\n", it.Out, err)
			return 1
		}
		tps := 0.0
		if fwdMS > 0 {
			tps = float64(len(it.Tokens)) / (fwdMS / 1000.0)
		}
		fmt.Fprintf(stderr, "  [%d/%d] %s: tokens=%d eval=%d forward=%.1fms (%.2f tok/s) -> %s\n",
			idx+1, len(items), it.Name, len(it.Tokens), len(dump.Positions), fwdMS, tps, it.Out)
		summaries = append(summaries, auditLogitsSummary{
			Name:        it.Name,
			ModelDir:    modelDir,
			Out:         it.Out,
			DeviceName:  st.DeviceName,
			KVBits:      st.FullKVBits,
			MaxCtx:      st.MaxFullSlots,
			GPULayers:   st.GPULayers,
			CPULayers:   st.CPULayers,
			LMHeadGPU:   st.LMHeadOnGPU,
			TotalTokens: len(it.Tokens),
			NPos:        len(dump.Positions),
			VocabSize:   int(dump.VocabSize),
			Positions:   dump.Positions,
			Argmax:      dump.Argmax,
			LoadMS:      st.LoadMS,
			ForwardMS:   fwdMS,
			TokPerSec:   tps,
		})
	}
	if batchPath != "" {
		return writeJSON(stdout, stderr, summaries)
	}
	return writeJSON(stdout, stderr, summaries[0])
}
