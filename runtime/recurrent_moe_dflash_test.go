package eosruntime

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

func TestRecurrentMoEDFlashSyntheticForwardAndSelector(t *testing.T) {
	cfg := backend.RecurrentMoEDFlashConfig{
		HiddenSize:       32,
		VocabSize:        64,
		NumLayers:        2,
		IntermediateSize: 48,
		NumHeads:         4,
		NumKVHeads:       2,
		HeadDim:          8,
		SlidingWindow:    8,
		BlockSize:        4,
		MaskTokenID:      63,
		TargetLayerIDs:   []int{1, 3},
		ConvKernelSize:   2,
		ConvGroupSize:    8,
		SelectorRank:     8,
		SelectorTopK:     4,
		RoPETheta:        10000.0,
		RMSNormEps:       1e-6,
		IsCausal:         true,
		OutputMultiplier: 1.0,
	}
	fillMat := func(rows, cols int, seed float32) backend.RecurrentMoEDFlashMatrix {
		vals := make([]float32, rows*cols)
		for i := range vals {
			vals[i] = float32(math.Sin(float64(i+1)*0.17+float64(seed))) * 0.1
		}
		return backend.RecurrentMoEDFlashMatrix{Rows: rows, Cols: cols, BF16: dflashEncodeF32ToBF16Bytes(vals)}
	}
	ones := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = 1.0
		}
		return out
	}
	convBase := func(h int) []float32 {
		out := make([]float32, 2*2*h)
		for d := range h {
			out[0*2*h+0*h+d] = 1.0
			out[1*2*h+0*h+d] = 1.0
			out[0*2*h+1*h+d] = 0.05
			out[1*2*h+1*h+d] = -0.03
		}
		return out
	}

	var w backend.RecurrentMoEDFlashWeights
	w.Config = cfg
	w.FC = fillMat(cfg.HiddenSize, len(cfg.TargetLayerIDs)*cfg.HiddenSize, 1)
	w.HiddenNorm = ones(cfg.HiddenSize)
	w.FinalNorm = ones(cfg.HiddenSize)
	w.Layers = make([]backend.RecurrentMoEDFlashLayerWeights, cfg.NumLayers)
	for l := range cfg.NumLayers {
		s := float32(l+1) * 10
		w.Layers[l] = backend.RecurrentMoEDFlashLayerWeights{
			InputNorm:    ones(cfg.HiddenSize),
			PostAttnNorm: ones(cfg.HiddenSize),
			QNorm:        ones(cfg.HeadDim),
			KNorm:        ones(cfg.HeadDim),
			AttnConvBase: convBase(cfg.HiddenSize),
			AttnConvProj: fillMat(2*cfg.ConvKernelSize*(cfg.HiddenSize/cfg.ConvGroupSize), cfg.HiddenSize, s+1),
			MLPConvBase:  convBase(cfg.HiddenSize),
			MLPConvProj:  fillMat(2*cfg.ConvKernelSize*(cfg.HiddenSize/cfg.ConvGroupSize), cfg.HiddenSize, s+2),
			QProj:        fillMat(cfg.NumHeads*cfg.HeadDim, cfg.HiddenSize, s+3),
			KProj:        fillMat(cfg.NumKVHeads*cfg.HeadDim, cfg.HiddenSize, s+4),
			VProj:        fillMat(cfg.NumKVHeads*cfg.HeadDim, cfg.HiddenSize, s+5),
			OProj:        fillMat(cfg.HiddenSize, cfg.NumHeads*cfg.HeadDim, s+6),
			GateProj:     fillMat(cfg.IntermediateSize, cfg.HiddenSize, s+7),
			UpProj:       fillMat(cfg.IntermediateSize, cfg.HiddenSize, s+8),
			DownProj:     fillMat(cfg.HiddenSize, cfg.IntermediateSize, s+9),
		}
	}

	cpu := NewRecurrentMoEDFlashCPU(w)
	// Commit 10 tokens so ring buffer wraps past SlidingWindow=8.
	taps := make([]float32, 10*len(cfg.TargetLayerIDs)*cfg.HiddenSize)
	for i := range taps {
		taps[i] = float32(math.Cos(float64(i)*0.11)) * 0.2
	}
	if err := cpu.CommitContext(taps, 0, 10); err != nil {
		t.Fatalf("CommitContext: %v", err)
	}
	blk := make([]float32, cfg.BlockSize*cfg.HiddenSize)
	for i := range blk {
		blk[i] = float32(math.Sin(float64(i)*0.23)) * 0.2
	}
	out, err := cpu.ForwardBlock(blk, 10, cfg.BlockSize)
	if err != nil {
		t.Fatalf("ForwardBlock: %v", err)
	}
	if len(out) != len(blk) {
		t.Fatalf("out len=%d want %d", len(out), len(blk))
	}
	for i, v := range out {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite output at %d: %v", i, v)
		}
	}

	// Verify selector transition beats lower unary logit when successor aligns.
	predCB := make([]float32, cfg.VocabSize*cfg.SelectorRank)
	succCB := make([]float32, cfg.VocabSize*cfg.SelectorRank)
	hProj := make([]float32, cfg.SelectorRank*cfg.HiddenSize)
	for r := range cfg.SelectorRank {
		predCB[5*cfg.SelectorRank+r] = 1.0
		succCB[12*cfg.SelectorRank+r] = 2.0
		hProj[r*cfg.HiddenSize+r] = 1.0
	}
	sel := &RecurrentMoEDFlashSelector{
		VocabSize:    cfg.VocabSize,
		HiddenSize:   cfg.HiddenSize,
		Rank:         cfg.SelectorRank,
		TopK:         cfg.SelectorTopK,
		OutputMult:   1.0,
		HiddenProj:   hProj,
		PredCodebook: dflashEncodeF32ToBF16Bytes(predCB),
		SuccCodebook: dflashEncodeF32ToBF16Bytes(succCB),
	}
	predHidden := make([]float32, (cfg.BlockSize-1)*cfg.HiddenSize)
	for s := range cfg.BlockSize - 1 {
		for r := range cfg.SelectorRank {
			predHidden[s*cfg.HiddenSize+r] = 1.0
		}
	}
	candIDs := []int32{
		1, 12, 3, 4,
		2, 3, 4, 5,
		6, 7, 8, 9,
	}
	candLogits := []float32{
		5.0, 1.0, 0.5, 0.0, // slot 0: cand 12 gets +16 transition -> wins over 5.0
		0.1, 4.0, 0.2, 0.3, // slot 1: cand 3 wins (4.0)
		0.2, 0.1, 3.5, 0.0, // slot 2: cand 8 wins (3.5)
	}
	path, err := sel.SelectGreedyPath(5, candIDs, candLogits, predHidden, cfg.BlockSize-1)
	if err != nil {
		t.Fatalf("SelectGreedyPath: %v", err)
	}
	want := []int32{12, 3, 8}
	for i := range want {
		if path[i] != want[i] {
			t.Fatalf("path[%d]=%d want %d (full=%v)", i, path[i], want[i], path)
		}
	}
}

func TestRecurrentMoEDFlashGoldenParity(t *testing.T) {
	dir := os.Getenv("EOS_TEST_DFLASH2_DIR")
	goldenPath := os.Getenv("EOS_TEST_DFLASH2_GOLDEN")
	if dir == "" || goldenPath == "" {
		t.Skip("set EOS_TEST_DFLASH2_DIR and EOS_TEST_DFLASH2_GOLDEN for real checkpoint parity test")
	}
	raw, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g struct {
		CtxLen       int       `json:"ctx_len"`
		BlockSize    int       `json:"block_size"`
		TapsIn       []float32 `json:"taps_in"`
		BlkIn        []float32 `json:"blk_in"`
		Out          []float32 `json:"out"`
		AnchorTok    int32     `json:"anchor_tok"`
		CandIDs      []int32   `json:"cand_ids"`
		UnaryLogits  []float32 `json:"unary_logits"`
		SelectedPath []int32   `json:"selected_path"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	bundle, err := LoadRecurrentMoEDFlashDir(filepath.Clean(dir), WeightFormatF32)
	if err != nil {
		t.Fatalf("LoadRecurrentMoEDFlashDir(BF16): %v", err)
	}
	cpu := NewRecurrentMoEDFlashCPU(bundle.Weights)
	if err := cpu.CommitContext(g.TapsIn, 0, g.CtxLen); err != nil {
		t.Fatalf("CommitContext: %v", err)
	}
	got, err := cpu.ForwardBlock(g.BlkIn, g.CtxLen, g.BlockSize)
	if err != nil {
		t.Fatalf("ForwardBlock: %v", err)
	}
	var diffSq, refSq float64
	for i := range g.Out {
		d := float64(got[i] - g.Out[i])
		diffSq += d * d
		refSq += float64(g.Out[i]) * float64(g.Out[i])
	}
	relDiff := math.Sqrt(diffSq / refSq)
	t.Logf("DFlash2 BF16 parity relDiff=%.3e", relDiff)
	if relDiff > 1e-4 {
		t.Fatalf("DFlash2 BF16 relDiff=%.3e > 1e-4", relDiff)
	}
	predHidden := got[bundle.Weights.Config.HiddenSize:]
	gotPath, err := bundle.Selector.SelectGreedyPath(g.AnchorTok, g.CandIDs, g.UnaryLogits, predHidden, g.BlockSize-1)
	if err != nil {
		t.Fatalf("SelectGreedyPath: %v", err)
	}
	for i := range g.SelectedPath {
		if gotPath[i] != g.SelectedPath[i] {
			t.Fatalf("selector path[%d]=%d want %d (got=%v want=%v)", i, gotPath[i], g.SelectedPath[i], gotPath, g.SelectedPath)
		}
	}
	t.Logf("DFlash2 BF16 selector path exact match: %v", gotPath)

	// Also verify Q4 quantized DFlash2 stays tightly aligned with BF16.
	bundleQ4, err := LoadRecurrentMoEDFlashDir(filepath.Clean(dir), WeightFormatQ4)
	if err != nil {
		t.Fatalf("LoadRecurrentMoEDFlashDir(Q4): %v", err)
	}
	cpuQ4 := NewRecurrentMoEDFlashCPU(bundleQ4.Weights)
	if err := cpuQ4.CommitContext(g.TapsIn, 0, g.CtxLen); err != nil {
		t.Fatalf("CommitContext(Q4): %v", err)
	}
	gotQ4, err := cpuQ4.ForwardBlock(g.BlkIn, g.CtxLen, g.BlockSize)
	if err != nil {
		t.Fatalf("ForwardBlock(Q4): %v", err)
	}
	var dotQ4, normQ4Sq float64
	for i := range g.Out {
		dotQ4 += float64(gotQ4[i]) * float64(g.Out[i])
		normQ4Sq += float64(gotQ4[i]) * float64(gotQ4[i])
	}
	cosSim := dotQ4 / math.Sqrt(normQ4Sq*refSq)
	t.Logf("DFlash2 Q4 cosine similarity=%.4f", cosSim)
	if cosSim < 0.60 {
		t.Fatalf("DFlash2 Q4 cosine similarity=%.4f too low", cosSim)
	}
}

func TestRecurrentMoEDFlashAdaptiveControllerAndConfidenceTrim(t *testing.T) {
	ctrl := newRecurrentMoEDFlashController(8)
	if got := ctrl.NextDraftCount(7); got != 7 {
		t.Fatalf("initial NextDraftCount=%d want 7", got)
	}
	// Repeatedly accepting only 1 token should step down cleanly toward minDraft=3.
	for range 6 {
		ctrl.Observe(ctrl.NextDraftCount(7), 1)
	}
	if got := ctrl.NextDraftCount(7); got > 4 || got < 3 {
		t.Fatalf("after low-accept steps curDraft=%d want in [3,4]", got)
	}
	// Full block acceptance should ramp back up by +2 per step.
	before := ctrl.NextDraftCount(7)
	ctrl.Observe(before, before)
	after := ctrl.NextDraftCount(7)
	if after != min(7, before+2) {
		t.Fatalf("after full-accept ramp curDraft=%d want %d", after, min(7, before+2))
	}

	// Confidence early-trim stops once cumulative probability drops below threshold (slot >= 2).
	sel := &RecurrentMoEDFlashSelector{
		VocabSize:    32,
		HiddenSize:   4,
		Rank:         4,
		TopK:         4,
		OutputMult:   1.0,
		PredCodebook: make([]byte, 32*4*2),
		SuccCodebook: make([]byte, 32*4*2),
	}
	// Zero codebooks -> pure unary logits determine candidate probs.
	// Slots 0..2: unambiguous winner (10 vs -10 -> p~1.0 each); slot 3: 4-way tie (p=0.25 -> cumProb=0.25 < 0.30).
	candIDs := []int32{
		1, 2, 3, 4,
		5, 6, 7, 8,
		9, 10, 11, 12,
		13, 14, 15, 16,
		17, 18, 19, 20,
	}
	candLogits := []float32{
		10, -10, -10, -10,
		10, -10, -10, -10,
		10, -10, -10, -10,
		1, 1, 1, 1,
		10, -10, -10, -10,
	}
	predHidden := make([]float32, 5*4)
	full, err := sel.SelectGreedyPath(1, candIDs, candLogits, predHidden, 5)
	if err != nil {
		t.Fatalf("SelectGreedyPath: %v", err)
	}
	if len(full) != 5 {
		t.Fatalf("full len=%d want 5", len(full))
	}
	trimmed, err := sel.SelectGreedyPathWithConfidence(1, candIDs, candLogits, predHidden, 5, 0.30, make([]float32, 4))
	if err != nil {
		t.Fatalf("SelectGreedyPathWithConfidence: %v", err)
	}
	// Slot 3 has cumProb=0.25 < 0.30 and slot=3 >= 2 -> includes slot 3, stops before slot 4!
	if len(trimmed) != 4 || trimmed[0] != 1 || trimmed[1] != 5 || trimmed[2] != 9 || trimmed[3] != 13 {
		t.Fatalf("trimmed=%v want [1 5 9 13]", trimmed)
	}
}

func TestRecurrentMoEDFlashSelectorScratchReuse(t *testing.T) {
	sel := &RecurrentMoEDFlashSelector{VocabSize: 16, HiddenSize: 2, Rank: 2, TopK: 2, HiddenProj: []float32{1, 0, 0, 1}, PredCodebook: make([]byte, 16*2*2), SuccCodebook: make([]byte, 16*2*2)}
	ids := []int32{3, 4, 5, 6, 7, 8}
	logits := []float32{2, 1, 3, 1, 4, 1}
	hidden := []float32{1, 0, 1, 0, 1, 0}
	var firstPath []int32
	var firstTree backend.RecurrentMoEDraftTree
	for i := 0; i < 20; i++ {
		path, err := sel.SelectGreedyPathWithConfidence(1, ids, logits, hidden, 3, 0, nil)
		if err != nil {
			t.Fatal(err)
		}
		tree, err := sel.SelectTreePathWithConfidence(1, ids, logits, hidden, 3, 0, nil)
		if err != nil {
			t.Fatal(err)
		}
		if i == 0 {
			firstPath = append([]int32(nil), path...)
			firstTree = backend.RecurrentMoEDraftTree{Tokens: append([]int32(nil), tree.Tokens...), Parents: append([]int32(nil), tree.Parents...), Depths: append([]int32(nil), tree.Depths...)}
		} else if !slices.Equal(path, firstPath) || !slices.Equal(tree.Tokens, firstTree.Tokens) || !slices.Equal(tree.Parents, firstTree.Parents) || !slices.Equal(tree.Depths, firstTree.Depths) {
			t.Fatalf("selector result changed: path=%v tree=%+v", path, tree)
		}
		path[0] = 15
		tree.Tokens[0] = 15
		if i > 0 && firstPath[0] != 3 {
			t.Fatalf("returned path aliases caller-owned storage")
		}
	}
}

func TestRecurrentMoEDFlashDirModeQ4MLP(t *testing.T) {
	dir := os.Getenv("EOS_TEST_DFLASH2_DIR")
	if dir == "" {
		t.Skip("set EOS_TEST_DFLASH2_DIR to test mixed-precision q4mlp loading")
	}
	bundle, err := LoadRecurrentMoEDFlashDirMode(filepath.Clean(dir), "q4mlp")
	if err != nil {
		t.Fatalf("LoadRecurrentMoEDFlashDirMode(q4mlp): %v", err)
	}
	if !bundle.Weights.FC.IsQ4() {
		t.Fatalf("q4mlp: expected FC to be Q4")
	}
	for l, lw := range bundle.Weights.Layers {
		if lw.QProj.IsQ4() || lw.KProj.IsQ4() || lw.VProj.IsQ4() || lw.OProj.IsQ4() {
			t.Fatalf("q4mlp layer %d: expected attention Q/K/V/O to remain BF16", l)
		}
		if !lw.GateProj.IsQ4() || !lw.UpProj.IsQ4() || !lw.DownProj.IsQ4() {
			t.Fatalf("q4mlp layer %d: expected MLP Gate/Up/Down to be Q4", l)
		}
	}
}
