package eosruntime

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"m31labs.dev/eos/runtime/backend"
)

type recurrentMoEDFlashConfigJSON struct {
	Architectures    []string `json:"architectures"`
	HiddenSize       int      `json:"hidden_size"`
	VocabSize        int      `json:"vocab_size"`
	NumHiddenLayers  int      `json:"num_hidden_layers"`
	IntermediateSize int      `json:"intermediate_size"`
	NumAttnHeads     int      `json:"num_attention_heads"`
	NumKVHeads       int      `json:"num_key_value_heads"`
	HeadDim          int      `json:"head_dim"`
	SlidingWindow    int      `json:"sliding_window"`
	BlockSize        int      `json:"block_size"`
	RoPETheta        float64  `json:"rope_theta"`
	RMSNormEps       float32  `json:"rms_norm_eps"`
	UseGemmaNorm     bool     `json:"use_gemma_norm"`
	IsCausal         *bool    `json:"is_causal"`
	DFlashConfig     struct {
		BlockSize           int      `json:"block_size"`
		TargetLayerIDs      []int    `json:"target_layer_ids"`
		MaskTokenID         int32    `json:"mask_token_id"`
		ConvKernelSize      int      `json:"conv_kernel_size"`
		ConvGroupSize       int      `json:"conv_group_size"`
		SelectorRank        int      `json:"selector_rank"`
		SelectorTopK        int      `json:"selector_top_k"`
		OutputMultiplier    float32  `json:"output_multiplier"`
		FinalLogitSoftcap   *float32 `json:"final_logit_softcapping"`
		AttentionSinkBias   bool     `json:"attention_sink_bias"`
		AttentionValueScale *float32 `json:"attention_value_scale"`
		AttentionMode       string   `json:"attention_mode"`
	} `json:"dflash_config"`
}

// RecurrentMoEDFlashSelector holds the host-side low-rank transition scorer for DFlash2.
// Because only ~119 rows of the [vocab, rank] codebooks are touched per draft step,
// running the path walk on CPU takes <20 microseconds and saves ~254 MiB of VRAM.
type RecurrentMoEDFlashSelector struct {
	VocabSize    int
	HiddenSize   int
	Rank         int
	TopK         int
	OutputMult   float32
	HiddenProj   []float32 // [Rank, HiddenSize] row-major
	PredCodebook []byte    // [VocabSize, Rank] BF16 little-endian
	SuccCodebook []byte    // [VocabSize, Rank] BF16 little-endian
}

// RecurrentMoEDFlashBundle holds a loaded DFlash2 checkpoint ready to install onto a
// device executor and/or drive the host-side selector & CPU reference engine.
type RecurrentMoEDFlashBundle struct {
	Weights  backend.RecurrentMoEDFlashWeights
	Selector *RecurrentMoEDFlashSelector
}

// ParseRecurrentMoEDFlashConfig reads and validates a DFlash2 config.json file.
func ParseRecurrentMoEDFlashConfig(path string) (backend.RecurrentMoEDFlashConfig, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return backend.RecurrentMoEDFlashConfig{}, fmt.Errorf("read DFlash2 config: %w", err)
	}
	var j recurrentMoEDFlashConfigJSON
	if err := json.Unmarshal(raw, &j); err != nil {
		return backend.RecurrentMoEDFlashConfig{}, fmt.Errorf("parse DFlash2 config: %w", err)
	}
	if j.UseGemmaNorm {
		return backend.RecurrentMoEDFlashConfig{}, fmt.Errorf("DFlash2 use_gemma_norm=true is unsupported")
	}
	if j.DFlashConfig.AttentionMode != "" && j.DFlashConfig.AttentionMode != "gqa" {
		return backend.RecurrentMoEDFlashConfig{}, fmt.Errorf("DFlash2 attention_mode %q is unsupported (want gqa)", j.DFlashConfig.AttentionMode)
	}
	if j.DFlashConfig.AttentionSinkBias || j.DFlashConfig.AttentionValueScale != nil || j.DFlashConfig.FinalLogitSoftcap != nil {
		return backend.RecurrentMoEDFlashConfig{}, fmt.Errorf("DFlash2 sink bias / value scale / logit softcap are unsupported")
	}
	blockSize := j.DFlashConfig.BlockSize
	if blockSize <= 0 {
		blockSize = j.BlockSize
	}
	if blockSize < 2 || blockSize > backend.RecurrentMoEMaxDraftTokens+1 {
		return backend.RecurrentMoEDFlashConfig{}, fmt.Errorf("DFlash2 block_size %d out of range [2, %d]", blockSize, backend.RecurrentMoEMaxDraftTokens+1)
	}
	if j.HiddenSize <= 0 || j.NumHiddenLayers <= 0 || j.NumAttnHeads <= 0 || j.NumKVHeads <= 0 || j.HeadDim <= 0 || j.IntermediateSize <= 0 {
		return backend.RecurrentMoEDFlashConfig{}, fmt.Errorf("invalid DFlash2 model dimensions")
	}
	if j.NumAttnHeads%j.NumKVHeads != 0 {
		return backend.RecurrentMoEDFlashConfig{}, fmt.Errorf("DFlash2 num_attention_heads %d not divisible by num_key_value_heads %d", j.NumAttnHeads, j.NumKVHeads)
	}
	if len(j.DFlashConfig.TargetLayerIDs) == 0 {
		return backend.RecurrentMoEDFlashConfig{}, fmt.Errorf("DFlash2 target_layer_ids is empty")
	}
	convK := j.DFlashConfig.ConvKernelSize
	convG := j.DFlashConfig.ConvGroupSize
	if convK > 0 && (convG <= 0 || j.HiddenSize%convG != 0) {
		return backend.RecurrentMoEDFlashConfig{}, fmt.Errorf("invalid DFlash2 conv_group_size %d for hidden_size %d", convG, j.HiddenSize)
	}
	outMult := j.DFlashConfig.OutputMultiplier
	if outMult == 0 {
		outMult = 1.0
	}
	isCausal := true
	if j.IsCausal != nil {
		isCausal = *j.IsCausal
	}
	window := j.SlidingWindow
	if window <= 0 {
		window = 2048
	}
	eps := j.RMSNormEps
	if eps <= 0 {
		eps = 1e-6
	}
	theta := j.RoPETheta
	if theta <= 0 {
		theta = 10000000.0
	}
	return backend.RecurrentMoEDFlashConfig{
		HiddenSize:       j.HiddenSize,
		VocabSize:        j.VocabSize,
		NumLayers:        j.NumHiddenLayers,
		IntermediateSize: j.IntermediateSize,
		NumHeads:         j.NumAttnHeads,
		NumKVHeads:       j.NumKVHeads,
		HeadDim:          j.HeadDim,
		SlidingWindow:    window,
		BlockSize:        blockSize,
		MaskTokenID:      j.DFlashConfig.MaskTokenID,
		TargetLayerIDs:   slices.Clone(j.DFlashConfig.TargetLayerIDs),
		ConvKernelSize:   convK,
		ConvGroupSize:    convG,
		SelectorRank:     j.DFlashConfig.SelectorRank,
		SelectorTopK:     j.DFlashConfig.SelectorTopK,
		RoPETheta:        theta,
		RMSNormEps:       eps,
		IsCausal:         isCausal,
		OutputMultiplier: outMult,
	}, nil
}

// LoadRecurrentMoEDFlashDir reads a DFlash2 directory (config.json + model.safetensors)
// and packs matrices according to weightFormat ("" / WeightFormatF32 keeps BF16;
// WeightFormatQ4 quantizes FC and the 5-layer attention/MLP projections to Q4 while
// preserving norms, dynamic convs, and selector tables in full precision).
func LoadRecurrentMoEDFlashDir(dir string, weightFormat WeightQuantFormat) (*RecurrentMoEDFlashBundle, error) {
	mode := "bf16"
	if weightFormat == WeightFormatQ4 {
		mode = "q4"
	}
	return LoadRecurrentMoEDFlashDirMode(dir, mode)
}

// LoadRecurrentMoEDFlashDirMode reads a DFlash2 directory (config.json + model.safetensors)
// with precision mode "bf16", "q4mlp", "q4", "nvfp4mlp", "nvfp4q4", or "nvfp4".
func LoadRecurrentMoEDFlashDirMode(dir, mode string) (*RecurrentMoEDFlashBundle, error) {
	mode = strings.ToLower(strings.TrimSpace(mode))
	if mode == "" {
		mode = "bf16"
	}
	switch mode {
	case "bf16", "q4mlp", "q4", "nvfp4mlp", "nvfp4q4", "nvfp4":
	default:
		return nil, fmt.Errorf("unsupported DFlash2 weight mode %q (want bf16, q4mlp, q4, nvfp4mlp, nvfp4q4, or nvfp4)", mode)
	}
	q4Attn := mode == "q4" || mode == "nvfp4q4"
	q4MLP := mode == "q4" || mode == "q4mlp"
	nvAttn := mode == "nvfp4"
	nvMLP := mode == "nvfp4" || mode == "nvfp4mlp" || mode == "nvfp4q4"
	cfg, err := ParseRecurrentMoEDFlashConfig(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	names := []string{
		"fc.weight",
		"hidden_norm.weight",
		"norm.weight",
	}
	if cfg.SelectorRank > 0 {
		names = append(names,
			"candidate_selector.hidden_projection.weight",
			"candidate_selector.predecessor_codebook",
			"candidate_selector.successor_codebook",
		)
	}
	for l := range cfg.NumLayers {
		p := fmt.Sprintf("layers.%d.", l)
		names = append(names,
			p+"input_layernorm.weight",
			p+"post_attention_layernorm.weight",
			p+"self_attn.q_norm.weight",
			p+"self_attn.k_norm.weight",
			p+"self_attn.q_proj.weight",
			p+"self_attn.k_proj.weight",
			p+"self_attn.v_proj.weight",
			p+"self_attn.o_proj.weight",
			p+"mlp.gate_proj.weight",
			p+"mlp.up_proj.weight",
			p+"mlp.down_proj.weight",
		)
		if cfg.ConvKernelSize > 0 {
			names = append(names,
				p+"attention_conv.base_kernel",
				p+"attention_conv.kernel_projection.weight",
				p+"mlp_conv.base_kernel",
				p+"mlp_conv.kernel_projection.weight",
			)
		}
	}
	rawMap, _, err := LoadSafeTensorDataFromDir(dir, names)
	if err != nil {
		return nil, fmt.Errorf("load DFlash2 safetensors from %s: %w", dir, err)
	}

	needShape := func(name string, want ...int64) (SafeTensorData, error) {
		d, ok := rawMap[name]
		if !ok {
			return SafeTensorData{}, fmt.Errorf("missing DFlash2 tensor %q", name)
		}
		if !slices.Equal(d.Shape, want) {
			return SafeTensorData{}, fmt.Errorf("DFlash2 tensor %q shape %v, want %v", name, d.Shape, want)
		}
		return d, nil
	}
	readF32 := func(name string, want ...int64) ([]float32, error) {
		d, err := needShape(name, want...)
		if err != nil {
			return nil, err
		}
		return decodeSafeTensorFloat32Values(d)
	}
	readBF16Matrix := func(name string, rows, cols int) (backend.RecurrentMoEDFlashMatrix, error) {
		d, err := needShape(name, int64(rows), int64(cols))
		if err != nil {
			return backend.RecurrentMoEDFlashMatrix{}, err
		}
		if d.DType == "BF16" {
			return backend.RecurrentMoEDFlashMatrix{Rows: rows, Cols: cols, BF16: d.Bytes}, nil
		}
		vals, err := decodeSafeTensorFloat32Values(d)
		if err != nil {
			return backend.RecurrentMoEDFlashMatrix{}, err
		}
		return backend.RecurrentMoEDFlashMatrix{Rows: rows, Cols: cols, BF16: dflashEncodeF32ToBF16Bytes(vals)}, nil
	}
	readProjMatrix := func(name string, rows, cols int, allowQ4, allowNVFP4 bool) (backend.RecurrentMoEDFlashMatrix, error) {
		if !allowQ4 && !allowNVFP4 {
			return readBF16Matrix(name, rows, cols)
		}
		d, err := needShape(name, int64(rows), int64(cols))
		if err != nil {
			return backend.RecurrentMoEDFlashMatrix{}, err
		}
		vals, err := decodeSafeTensorFloat32Values(d)
		if err != nil {
			return backend.RecurrentMoEDFlashMatrix{}, err
		}
		if allowNVFP4 {
			nv, err := QuantizeF32ToNVFP4(rows, cols, vals)
			if err != nil {
				return backend.RecurrentMoEDFlashMatrix{}, fmt.Errorf("quantize DFlash2 %s to NVFP4: %w", name, err)
			}
			return backend.RecurrentMoEDFlashMatrix{Rows: rows, Cols: cols, NVFP4: nv}, nil
		}
		lw, err := QuantizeLinearWeight(rows, cols, vals, WeightFormatQ4, RecurrentMoEQ4GroupSize)
		if err != nil {
			return backend.RecurrentMoEDFlashMatrix{}, fmt.Errorf("quantize DFlash2 %s to Q4: %w", name, err)
		}
		q4, err := recurrentMoEQ4Projection(lw)
		if err != nil {
			return backend.RecurrentMoEDFlashMatrix{}, err
		}
		return backend.RecurrentMoEDFlashMatrix{Rows: rows, Cols: cols, Q4: q4}, nil
	}

	var weights backend.RecurrentMoEDFlashWeights
	weights.Config = cfg
	fcCols := len(cfg.TargetLayerIDs) * cfg.HiddenSize
	if weights.FC, err = readProjMatrix("fc.weight", cfg.HiddenSize, fcCols, q4MLP, nvMLP); err != nil {
		return nil, err
	}
	if weights.HiddenNorm, err = readF32("hidden_norm.weight", int64(cfg.HiddenSize)); err != nil {
		return nil, err
	}
	if weights.FinalNorm, err = readF32("norm.weight", int64(cfg.HiddenSize)); err != nil {
		return nil, err
	}

	qDim := cfg.NumHeads * cfg.HeadDim
	kvDim := cfg.NumKVHeads * cfg.HeadDim
	convProjRows := 0
	if cfg.ConvKernelSize > 0 {
		convProjRows = 2 * cfg.ConvKernelSize * (cfg.HiddenSize / cfg.ConvGroupSize)
	}
	weights.Layers = make([]backend.RecurrentMoEDFlashLayerWeights, cfg.NumLayers)
	for l := range cfg.NumLayers {
		p := fmt.Sprintf("layers.%d.", l)
		lw := &weights.Layers[l]
		if lw.InputNorm, err = readF32(p+"input_layernorm.weight", int64(cfg.HiddenSize)); err != nil {
			return nil, err
		}
		if lw.PostAttnNorm, err = readF32(p+"post_attention_layernorm.weight", int64(cfg.HiddenSize)); err != nil {
			return nil, err
		}
		if lw.QNorm, err = readF32(p+"self_attn.q_norm.weight", int64(cfg.HeadDim)); err != nil {
			return nil, err
		}
		if lw.KNorm, err = readF32(p+"self_attn.k_norm.weight", int64(cfg.HeadDim)); err != nil {
			return nil, err
		}
		if lw.QProj, err = readProjMatrix(p+"self_attn.q_proj.weight", qDim, cfg.HiddenSize, q4Attn, nvAttn); err != nil {
			return nil, err
		}
		if lw.KProj, err = readProjMatrix(p+"self_attn.k_proj.weight", kvDim, cfg.HiddenSize, q4Attn, nvAttn); err != nil {
			return nil, err
		}
		if lw.VProj, err = readProjMatrix(p+"self_attn.v_proj.weight", kvDim, cfg.HiddenSize, q4Attn, nvAttn); err != nil {
			return nil, err
		}
		if lw.OProj, err = readProjMatrix(p+"self_attn.o_proj.weight", cfg.HiddenSize, qDim, q4Attn, nvAttn); err != nil {
			return nil, err
		}
		if lw.GateProj, err = readProjMatrix(p+"mlp.gate_proj.weight", cfg.IntermediateSize, cfg.HiddenSize, q4MLP, nvMLP); err != nil {
			return nil, err
		}
		if lw.UpProj, err = readProjMatrix(p+"mlp.up_proj.weight", cfg.IntermediateSize, cfg.HiddenSize, q4MLP, nvMLP); err != nil {
			return nil, err
		}
		if lw.DownProj, err = readProjMatrix(p+"mlp.down_proj.weight", cfg.HiddenSize, cfg.IntermediateSize, q4MLP, nvMLP); err != nil {
			return nil, err
		}
		if cfg.ConvKernelSize > 0 {
			if lw.AttnConvBase, err = readF32(p+"attention_conv.base_kernel", 2, int64(cfg.ConvKernelSize), int64(cfg.HiddenSize)); err != nil {
				return nil, err
			}
			if lw.AttnConvProj, err = readBF16Matrix(p+"attention_conv.kernel_projection.weight", convProjRows, cfg.HiddenSize); err != nil {
				return nil, err
			}
			if lw.MLPConvBase, err = readF32(p+"mlp_conv.base_kernel", 2, int64(cfg.ConvKernelSize), int64(cfg.HiddenSize)); err != nil {
				return nil, err
			}
			if lw.MLPConvProj, err = readBF16Matrix(p+"mlp_conv.kernel_projection.weight", convProjRows, cfg.HiddenSize); err != nil {
				return nil, err
			}
		}
	}

	var sel *RecurrentMoEDFlashSelector
	if cfg.SelectorRank > 0 {
		hProj, err := readF32("candidate_selector.hidden_projection.weight", int64(cfg.SelectorRank), int64(cfg.HiddenSize))
		if err != nil {
			return nil, err
		}
		if weights.SelectorHiddenProj, err = readBF16Matrix("candidate_selector.hidden_projection.weight", cfg.SelectorRank, cfg.HiddenSize); err != nil {
			return nil, err
		}
		predD, err := needShape("candidate_selector.predecessor_codebook", int64(cfg.VocabSize), int64(cfg.SelectorRank))
		if err != nil {
			return nil, err
		}
		succD, err := needShape("candidate_selector.successor_codebook", int64(cfg.VocabSize), int64(cfg.SelectorRank))
		if err != nil {
			return nil, err
		}
		predBytes := predD.Bytes
		if predD.DType != "BF16" {
			vals, err := decodeSafeTensorFloat32Values(predD)
			if err != nil {
				return nil, err
			}
			predBytes = dflashEncodeF32ToBF16Bytes(vals)
		}
		succBytes := succD.Bytes
		if succD.DType != "BF16" {
			vals, err := decodeSafeTensorFloat32Values(succD)
			if err != nil {
				return nil, err
			}
			succBytes = dflashEncodeF32ToBF16Bytes(vals)
		}
		sel = &RecurrentMoEDFlashSelector{
			VocabSize:    cfg.VocabSize,
			HiddenSize:   cfg.HiddenSize,
			Rank:         cfg.SelectorRank,
			TopK:         cfg.SelectorTopK,
			OutputMult:   cfg.OutputMultiplier,
			HiddenProj:   hProj,
			PredCodebook: predBytes,
			SuccCodebook: succBytes,
		}
	}

	return &RecurrentMoEDFlashBundle{Weights: weights, Selector: sel}, nil
}

func dflashEncodeF32ToBF16Bytes(vals []float32) []byte {
	out := make([]byte, len(vals)*2)
	for i, v := range vals {
		binary.LittleEndian.PutUint16(out[2*i:], float32ToBF16Bits(v))
	}
	return out
}

func dflashBF16ToF32(b []byte) float32 {
	bits := uint32(binary.LittleEndian.Uint16(b)) << 16
	return math.Float32frombits(bits)
}

type dflashSelectScratch struct {
	hProj  []float32
	ctx    []float32
	scores []float32
}

var dflashSelectScratchPool = sync.Pool{New: func() any { return &dflashSelectScratch{} }}

func getDFlashSelectScratch(rank, count, topK int) *dflashSelectScratch {
	s := dflashSelectScratchPool.Get().(*dflashSelectScratch)
	if cap(s.hProj) < count*rank {
		s.hProj = make([]float32, count*rank)
	} else {
		s.hProj = s.hProj[:count*rank]
	}
	if cap(s.ctx) < rank {
		s.ctx = make([]float32, rank)
	} else {
		s.ctx = s.ctx[:rank]
	}
	if cap(s.scores) < topK {
		s.scores = make([]float32, topK)
	} else {
		s.scores = s.scores[:topK]
	}
	return s
}

func putDFlashSelectScratch(s *dflashSelectScratch) {
	clear(s.hProj)
	clear(s.ctx)
	clear(s.scores)
	dflashSelectScratchPool.Put(s)
}

// SelectGreedyPath traces the greedy DFlash2 candidate path from anchorToken
// over count proposal slots given unary top-K candidate IDs, unary logits, and
// draft hidden states predHidden [count * HiddenSize].
func (s *RecurrentMoEDFlashSelector) SelectGreedyPath(anchorToken int32, candIDs []int32, candLogits []float32, predHidden []float32, count int) ([]int32, error) {
	return s.SelectGreedyPathWithConfidence(anchorToken, candIDs, candLogits, predHidden, count, 0, nil)
}

// SelectGreedyPathWithConfidence traces the greedy DFlash2 candidate path using optional
// reusable ctxScratch and stops drafting tail slots (for slot >= 2) if cumulative
// top-16 candidate survival probability falls below minCumProb.
func (s *RecurrentMoEDFlashSelector) SelectGreedyPathWithConfidence(anchorToken int32, candIDs []int32, candLogits []float32,
	predHidden []float32, count int, minCumProb float32, ctxScratch []float32) ([]int32, error) {
	if s == nil {
		// Plain unary DFlash fallback (no selector): take rank-0 candidate per slot.
		out := make([]int32, count)
		for i := range count {
			out[i] = candIDs[i]
		}
		return out, nil
	}
	if count < 1 {
		return nil, nil
	}
	k := s.TopK
	if len(candIDs) < count*k || len(candLogits) < count*k {
		return nil, fmt.Errorf("DFlash2 selector candidate slice too short: ids=%d logits=%d want %d", len(candIDs), len(candLogits), count*k)
	}
	preProjected := len(predHidden) == count*s.Rank
	if !preProjected && len(predHidden) < count*s.HiddenSize {
		return nil, fmt.Errorf("DFlash2 selector hidden slice too short: %d want %d (or projected %d)", len(predHidden), count*s.HiddenSize, count*s.Rank)
	}
	rank := s.Rank
	hidden := s.HiddenSize
	scratch := getDFlashSelectScratch(rank, count, k)
	defer putDFlashSelectScratch(scratch)
	hProj := scratch.hProj[:rank]
	ctx := ctxScratch
	if cap(ctx) < rank {
		ctx = scratch.ctx
	} else {
		ctx = ctx[:rank]
	}
	draft := make([]int32, 0, count)
	scores := scratch.scores
	prev := anchorToken
	mult := s.OutputMult
	if mult == 0 {
		mult = 1.0
	}
	cumProb := float32(1.0)

	for slot := range count {
		if prev < 0 || int(prev) >= s.VocabSize {
			return nil, fmt.Errorf("DFlash2 selector predecessor token %d out of vocab [0,%d)", prev, s.VocabSize)
		}
		if preProjected {
			hProj = predHidden[slot*rank : (slot+1)*rank]
		} else {
			h := predHidden[slot*hidden : (slot+1)*hidden]
			for r := range rank {
				row := s.HiddenProj[r*hidden : (r+1)*hidden]
				var sum float32
				for c := range hidden {
					sum += row[c] * h[c]
				}
				hProj[r] = sum
			}
		}
		predRow := s.PredCodebook[int(prev)*rank*2 : (int(prev)+1)*rank*2]
		r := 0
		for ; r+3 < rank; r += 4 {
			ctx[r+0] = dflashBF16ToF32(predRow[2*(r+0):]) * hProj[r+0]
			ctx[r+1] = dflashBF16ToF32(predRow[2*(r+1):]) * hProj[r+1]
			ctx[r+2] = dflashBF16ToF32(predRow[2*(r+2):]) * hProj[r+2]
			ctx[r+3] = dflashBF16ToF32(predRow[2*(r+3):]) * hProj[r+3]
		}
		for ; r < rank; r++ {
			ctx[r] = dflashBF16ToF32(predRow[2*r:]) * hProj[r]
		}

		bestIdx := 0
		bestScore := float32(math.Inf(-1))
		base := slot * k
		for ci := range k {
			cid := candIDs[base+ci]
			if cid < 0 || int(cid) >= s.VocabSize {
				scores[ci] = float32(math.Inf(-1))
				continue
			}
			succRow := s.SuccCodebook[int(cid)*rank*2 : (int(cid)+1)*rank*2]
			var s0, s1, s2, s3 float32
			rr := 0
			for ; rr+3 < rank; rr += 4 {
				s0 += ctx[rr+0] * dflashBF16ToF32(succRow[2*(rr+0):])
				s1 += ctx[rr+1] * dflashBF16ToF32(succRow[2*(rr+1):])
				s2 += ctx[rr+2] * dflashBF16ToF32(succRow[2*(rr+2):])
				s3 += ctx[rr+3] * dflashBF16ToF32(succRow[2*(rr+3):])
			}
			trans := (s0 + s2) + (s1 + s3)
			for ; rr < rank; rr++ {
				trans += ctx[rr] * dflashBF16ToF32(succRow[2*rr:])
			}
			score := candLogits[base+ci]*mult + trans
			scores[ci] = score
			if score > bestScore {
				bestScore = score
				bestIdx = ci
			}
		}
		chosen := candIDs[base+bestIdx]
		draft = append(draft, chosen)
		prev = chosen

		if minCumProb > 0 && !math.IsInf(float64(bestScore), -1) {
			var sumExp float32
			for ci := range k {
				sc := scores[ci]
				if !math.IsInf(float64(sc), -1) {
					sumExp += float32(math.Exp(float64(sc - bestScore)))
				}
			}
			if sumExp > 0 {
				cumProb *= 1.0 / sumExp
				if slot >= 2 && cumProb < minCumProb {
					break
				}
			}
		}
	}
	return draft, nil
}

// SelectTreePathWithConfidence chooses a greedy linear path and optionally adds
// one high-uncertainty 2-token alternative branch (canonical 1-fork tree within <= 8 nodes).
func (s *RecurrentMoEDFlashSelector) SelectTreePathWithConfidence(anchorToken int32, candIDs []int32, candLogits []float32,
	predHidden []float32, count int, minCumProb float32, ctxScratch []float32) (backend.RecurrentMoEDraftTree, error) {
	if s == nil {
		tokens := make([]int32, count+1)
		parents := make([]int32, count+1)
		depths := make([]int32, count+1)
		tokens[0] = anchorToken
		parents[0] = -1
		for i := range count {
			tokens[i+1] = candIDs[i]
			parents[i+1] = int32(i)
			depths[i+1] = int32(i + 1)
		}
		return backend.RecurrentMoEDraftTree{Tokens: tokens, Parents: parents, Depths: depths}, nil
	}
	if count < 1 {
		return backend.RecurrentMoEDraftTree{}, nil
	}
	k := s.TopK
	if len(candIDs) < count*k || len(candLogits) < count*k {
		return backend.RecurrentMoEDraftTree{}, fmt.Errorf("DFlash2 selector candidate slice too short: ids=%d logits=%d want %d", len(candIDs), len(candLogits), count*k)
	}
	preProjected := len(predHidden) == count*s.Rank
	if !preProjected && len(predHidden) < count*s.HiddenSize {
		return backend.RecurrentMoEDraftTree{}, fmt.Errorf("DFlash2 selector hidden slice too short: %d want %d (or projected %d)", len(predHidden), count*s.HiddenSize, count*s.Rank)
	}
	rank := s.Rank
	hidden := s.HiddenSize
	scratch := getDFlashSelectScratch(rank, count, k)
	defer putDFlashSelectScratch(scratch)
	var hProjAll []float32
	if preProjected {
		hProjAll = predHidden
	} else {
		hProjAll = scratch.hProj
		for slot := range count {
			h := predHidden[slot*hidden : (slot+1)*hidden]
			dst := hProjAll[slot*rank : (slot+1)*rank]
			for r := range rank {
				row := s.HiddenProj[r*hidden : (r+1)*hidden]
				var sum float32
				for c := range hidden {
					sum += row[c] * h[c]
				}
				dst[r] = sum
			}
		}
	}
	ctx := ctxScratch
	if cap(ctx) < rank {
		ctx = scratch.ctx
	} else {
		ctx = ctx[:rank]
	}
	mult := s.OutputMult
	if mult == 0 {
		mult = 1.0
	}
	scores := scratch.scores
	evalSlot := func(prev int32, slot int) (bestID, secondID int32, bestScore, secondScore, topProb float32, err error) {
		if prev < 0 || int(prev) >= s.VocabSize {
			return 0, -1, 0, 0, 0, fmt.Errorf("DFlash2 selector predecessor token %d out of vocab [0,%d)", prev, s.VocabSize)
		}
		hProj := hProjAll[slot*rank : (slot+1)*rank]
		predRow := s.PredCodebook[int(prev)*rank*2 : (int(prev)+1)*rank*2]
		r := 0
		for ; r+3 < rank; r += 4 {
			ctx[r+0] = dflashBF16ToF32(predRow[2*(r+0):]) * hProj[r+0]
			ctx[r+1] = dflashBF16ToF32(predRow[2*(r+1):]) * hProj[r+1]
			ctx[r+2] = dflashBF16ToF32(predRow[2*(r+2):]) * hProj[r+2]
			ctx[r+3] = dflashBF16ToF32(predRow[2*(r+3):]) * hProj[r+3]
		}
		for ; r < rank; r++ {
			ctx[r] = dflashBF16ToF32(predRow[2*r:]) * hProj[r]
		}
		bestScore = float32(math.Inf(-1))
		secondScore = float32(math.Inf(-1))
		secondID = -1
		base := slot * k
		for ci := range k {
			cid := candIDs[base+ci]
			if cid < 0 || int(cid) >= s.VocabSize {
				scores[ci] = float32(math.Inf(-1))
				continue
			}
			succRow := s.SuccCodebook[int(cid)*rank*2 : (int(cid)+1)*rank*2]
			var s0, s1, s2, s3 float32
			rr := 0
			for ; rr+3 < rank; rr += 4 {
				s0 += ctx[rr+0] * dflashBF16ToF32(succRow[2*(rr+0):])
				s1 += ctx[rr+1] * dflashBF16ToF32(succRow[2*(rr+1):])
				s2 += ctx[rr+2] * dflashBF16ToF32(succRow[2*(rr+2):])
				s3 += ctx[rr+3] * dflashBF16ToF32(succRow[2*(rr+3):])
			}
			trans := (s0 + s2) + (s1 + s3)
			for ; rr < rank; rr++ {
				trans += ctx[rr] * dflashBF16ToF32(succRow[2*rr:])
			}
			score := candLogits[base+ci]*mult + trans
			scores[ci] = score
			if score > bestScore {
				secondScore = bestScore
				secondID = bestID
				bestScore = score
				bestID = cid
			} else if cid != bestID && score > secondScore {
				secondScore = score
				secondID = cid
			}
		}
		topProb = 1.0
		if !math.IsInf(float64(bestScore), -1) {
			var sumExp float32
			for ci := range k {
				sc := scores[ci]
				if !math.IsInf(float64(sc), -1) {
					sumExp += float32(math.Exp(float64(sc - bestScore)))
				}
			}
			if sumExp > 0 {
				topProb = 1.0 / sumExp
			}
		}
		return bestID, secondID, bestScore, secondScore, topProb, nil
	}

	primary := make([]int32, 0, count)
	forkSlot := -1
	forkSecondID := int32(-1)
	tightMargin := float32(1.5)
	prev := anchorToken
	cumProb := float32(1.0)
	for slot := range count {
		bID, sID, bSc, sSc, tp, err := evalSlot(prev, slot)
		if err != nil {
			return backend.RecurrentMoEDraftTree{}, err
		}
		primary = append(primary, bID)
		prev = bID
		if slot <= 2 && sID >= 0 && !math.IsInf(float64(sSc), -1) {
			margin := bSc - sSc
			if margin < tightMargin && math.Exp(float64(sSc-bSc)) >= 0.15 {
				tightMargin = margin
				forkSlot = slot
				forkSecondID = sID
			}
		}
		if minCumProb > 0 {
			cumProb *= tp
			if slot >= 2 && cumProb < minCumProb {
				break
			}
		}
	}

	maxNodes := min(count+1, backend.RecurrentMoEMaxDraftTokens+1)
	buildLinear := func() backend.RecurrentMoEDraftTree {
		tokens := make([]int32, 1+len(primary))
		parents := make([]int32, 1+len(primary))
		depths := make([]int32, 1+len(primary))
		tokens[0] = anchorToken
		parents[0] = -1
		for i, id := range primary {
			tokens[i+1] = id
			parents[i+1] = int32(i)
			depths[i+1] = int32(i + 1)
		}
		return backend.RecurrentMoEDraftTree{Tokens: tokens, Parents: parents, Depths: depths}
	}
	if forkSlot < 0 || forkSecondID < 0 || forkSlot >= len(primary)-1 || maxNodes < 5 {
		return buildLinear(), nil
	}
	bBudget := min(2, maxNodes-2-forkSlot)
	if bBudget < 1 {
		return buildLinear(), nil
	}
	aLen := min(len(primary), maxNodes-1-bBudget)
	if aLen <= forkSlot+1 {
		return buildLinear(), nil
	}
	total := 1 + aLen + bBudget
	tokens := make([]int32, 0, total)
	parents := make([]int32, 0, total)
	depths := make([]int32, 0, total)
	tokens = append(tokens, anchorToken)
	parents = append(parents, -1)
	depths = append(depths, 0)
	for i := range aLen {
		tokens = append(tokens, primary[i])
		parents = append(parents, int32(i))
		depths = append(depths, int32(i+1))
	}
	bParent := int32(forkSlot)
	bPrev := forkSecondID
	for bi := range bBudget {
		tokens = append(tokens, bPrev)
		parents = append(parents, bParent)
		depths = append(depths, int32(forkSlot+1+bi))
		bParent = int32(len(tokens) - 1)
		if bi+1 < bBudget && forkSlot+1+bi < count {
			nextID, _, _, _, _, err := evalSlot(bPrev, forkSlot+1+bi)
			if err != nil {
				return backend.RecurrentMoEDraftTree{}, err
			}
			bPrev = nextID
		}
	}
	return backend.RecurrentMoEDraftTree{Tokens: tokens, Parents: parents, Depths: depths}, nil
}

type recurrentMoEDFlashController struct {
	minDraft int
	maxDraft int
	curDraft int
	ema      float64
	alpha    []float64
	roundMS  []float64
}

func newRecurrentMoEDFlashController(blockSize int) *recurrentMoEDFlashController {
	maxDraft := max(1, blockSize-1)
	minDraft := min(3, maxDraft)
	alpha := make([]float64, maxDraft)
	for i := range alpha {
		v := 0.96 - 0.005*float64(i)
		if v < 0.75 {
			v = 0.75
		}
		alpha[i] = v
	}
	roundMS := make([]float64, maxDraft+1)
	for k := range roundMS {
		roundMS[k] = 4.0 + 0.55*float64(k)
	}
	return &recurrentMoEDFlashController{
		minDraft: minDraft,
		maxDraft: maxDraft,
		curDraft: maxDraft,
		ema:      float64(maxDraft),
		alpha:    alpha,
		roundMS:  roundMS,
	}
}

func (c *recurrentMoEDFlashController) NextDraftCount(limit int) int {
	if c == nil {
		return limit
	}
	return min(limit, c.curDraft)
}

func (c *recurrentMoEDFlashController) Observe(proposed, accepted int) {
	c.ObserveTimed(proposed, accepted, 0)
}

// ObserveTimed updates conditional survival probability EMAs and per-block
// round latencies, picking the block length that maximizes expected tokens/ms.
// Untimed calls (roundDuration <= 0) preserve deterministic EMA step-down and
// +2 full-accept ramp semantics.
func (c *recurrentMoEDFlashController) ObserveTimed(proposed, accepted int, roundDuration time.Duration) {
	if c == nil || proposed <= 0 {
		return
	}
	if proposed > c.maxDraft {
		proposed = c.maxDraft
	}
	if accepted < 0 {
		accepted = 0
	}
	c.ema = 0.65*c.ema + 0.35*float64(accepted)
	const alphaDecay = 0.70
	limit := min(accepted, proposed)
	for i := 0; i < limit && i < len(c.alpha); i++ {
		c.alpha[i] = alphaDecay*c.alpha[i] + (1.0-alphaDecay)*1.0
	}
	if accepted < proposed && accepted < len(c.alpha) {
		c.alpha[accepted] = alphaDecay*c.alpha[accepted] + (1.0-alphaDecay)*0.0
	}
	if roundDuration <= 0 {
		if accepted >= proposed {
			c.curDraft = min(c.maxDraft, c.curDraft+2)
			return
		}
		target := int(math.Round(c.ema))
		if target < c.minDraft {
			target = c.minDraft
		}
		if target > c.maxDraft {
			target = c.maxDraft
		}
		if target < c.curDraft {
			step := max(1, (c.curDraft-target+1)/2)
			c.curDraft = max(c.minDraft, c.curDraft-step)
		} else if target > c.curDraft {
			c.curDraft = min(c.maxDraft, c.curDraft+1)
		}
		return
	}
	if proposed < len(c.roundMS) {
		ms := float64(roundDuration) / float64(time.Millisecond)
		if ms > 0.05 {
			c.roundMS[proposed] = 0.65*c.roundMS[proposed] + 0.35*ms
		}
	}
	bestK := c.minDraft
	bestRate := -1.0
	for k := c.minDraft; k <= c.maxDraft; k++ {
		expectedTokens := 1.0
		prod := 1.0
		for i := 0; i < k && i < len(c.alpha); i++ {
			prod *= c.alpha[i]
			expectedTokens += prod
		}
		denom := 1.0
		if k < len(c.roundMS) && c.roundMS[k] > 0 {
			denom = c.roundMS[k]
		}
		rate := expectedTokens / denom
		if rate > bestRate {
			bestRate = rate
			bestK = k
		}
	}
	if accepted >= proposed {
		if bestK < proposed {
			bestK = proposed
		}
		if proposed == c.curDraft && bestK < c.maxDraft && c.alpha[min(proposed, len(c.alpha)-1)] >= 0.70 {
			bestK++
		}
	}
	c.curDraft = bestK
}

var (
	dflashMinCumProbOnce sync.Once
	dflashMinCumProbVal  float32 = 0.08
)

func dflashMinCumProb() float32 {
	dflashMinCumProbOnce.Do(func() {
		raw := strings.TrimSpace(os.Getenv("EOS_DFLASH_MIN_CUM_PROB"))
		if raw == "" {
			return
		}
		if v, err := strconv.ParseFloat(raw, 32); err == nil && v >= 0 && v <= 1 {
			dflashMinCumProbVal = float32(v)
		}
	})
	return dflashMinCumProbVal
}

// RecurrentMoEDFlashCPU is a pure-Go exact float32 reference implementation of the
// DFlash2 draft backbone used for PyTorch parity tests and GPU kernel validation.
type RecurrentMoEDFlashCPU struct {
	cfg     backend.RecurrentMoEDFlashConfig
	weights backend.RecurrentMoEDFlashWeights
	invFreq []float64
	// Per-layer ring KV cache: [layer][slot * kvDim + dim]
	ringK  [][]float32
	ringV  [][]float32
	kvPos  int
	window int
}

// NewRecurrentMoEDFlashCPU constructs a CPU reference engine for a loaded DFlash2 model.
func NewRecurrentMoEDFlashCPU(weights backend.RecurrentMoEDFlashWeights) *RecurrentMoEDFlashCPU {
	cfg := weights.Config
	half := cfg.HeadDim / 2
	invFreq := make([]float64, half)
	for i := range half {
		invFreq[i] = math.Pow(cfg.RoPETheta, -float64(2*i)/float64(cfg.HeadDim))
	}
	kvDim := cfg.NumKVHeads * cfg.HeadDim
	ringK := make([][]float32, cfg.NumLayers)
	ringV := make([][]float32, cfg.NumLayers)
	for l := range cfg.NumLayers {
		ringK[l] = make([]float32, cfg.SlidingWindow*kvDim)
		ringV[l] = make([]float32, cfg.SlidingWindow*kvDim)
	}
	return &RecurrentMoEDFlashCPU{
		cfg:     cfg,
		weights: weights,
		invFreq: invFreq,
		ringK:   ringK,
		ringV:   ringV,
		window:  cfg.SlidingWindow,
	}
}

func dflashMatVec(dst []float32, m backend.RecurrentMoEDFlashMatrix, x []float32) {
	rows, cols := m.Rows, m.Cols
	if m.IsNVFP4() {
		MatVecNVFP4(dst, m.NVFP4, x[:cols])
		return
	}
	if m.IsQ4() {
		lw := LinearWeight{
			Rows:      rows,
			Cols:      cols,
			Format:    WeightFormatQ4,
			GroupSize: backend.RoutedQ4GroupSize,
			Q4:        m.Q4.Codes,
			Scales:    m.Q4.Scales,
		}
		lw.MatVec(dst, x, nil)
		return
	}
	for r := range rows {
		rowOff := r * cols * 2
		var sum float32
		for c := range cols {
			sum += dflashBF16ToF32(m.BF16[rowOff+2*c:]) * x[c]
		}
		dst[r] = sum
	}
}

func (c *RecurrentMoEDFlashCPU) applyRoPE(vec []float32, pos int) {
	half := len(c.invFreq)
	for i, f := range c.invFreq {
		s, cs := math.Sincos(float64(pos) * f)
		sin32, cos32 := float32(s), float32(cs)
		x0, x1 := vec[i], vec[i+half]
		vec[i] = x0*cos32 - x1*sin32
		vec[i+half] = x1*cos32 + x0*sin32
	}
}

// CommitContext projects concatenated target hidden taps [tokens * K * hidden]
// through FC + hidden_norm and materializes per-layer K/V into the sliding ring cache.
func (c *RecurrentMoEDFlashCPU) CommitContext(targetTaps []float32, startPos int, tokens int) error {
	cfg := c.cfg
	inCols := len(cfg.TargetLayerIDs) * cfg.HiddenSize
	if len(targetTaps) != tokens*inCols {
		return fmt.Errorf("DFlash2 CommitContext len=%d want %d", len(targetTaps), tokens*inCols)
	}
	kvDim := cfg.NumKVHeads * cfg.HeadDim
	ctx := make([]float32, cfg.HiddenSize)
	kTmp := make([]float32, kvDim)
	vTmp := make([]float32, kvDim)
	for t := range tokens {
		pos := startPos + t
		dflashMatVec(ctx, c.weights.FC, targetTaps[t*inCols:(t+1)*inCols])
		rmsNormInto(ctx, ctx, c.weights.HiddenNorm, cfg.RMSNormEps)
		slot := pos % c.window
		for l := range cfg.NumLayers {
			lw := &c.weights.Layers[l]
			dflashMatVec(kTmp, lw.KProj, ctx)
			dflashMatVec(vTmp, lw.VProj, ctx)
			for h := range cfg.NumKVHeads {
				head := kTmp[h*cfg.HeadDim : (h+1)*cfg.HeadDim]
				rmsNormInto(head, head, lw.KNorm, cfg.RMSNormEps)
				c.applyRoPE(head, pos)
			}
			copy(c.ringK[l][slot*kvDim:(slot+1)*kvDim], kTmp)
			copy(c.ringV[l][slot*kvDim:(slot+1)*kvDim], vTmp)
		}
	}
	c.kvPos = startPos + tokens
	return nil
}

func dflashGroupedConvCPU(out, x, delta, base []float32, blockSize, hidden, taps, groupSize int) {
	numGroups := hidden / groupSize
	for t := range blockSize {
		for g := range numGroups {
			c0Delta := delta[t*taps*numGroups+0*numGroups+g]
			var c1Delta float32
			if taps > 1 {
				c1Delta = delta[t*taps*numGroups+1*numGroups+g]
			}
			for m := range groupSize {
				d := g*groupSize + m
				val := (base[0*hidden+d] + c0Delta) * x[t*hidden+d]
				if taps > 1 && t >= 1 {
					val += (base[1*hidden+d] + c1Delta) * x[(t-1)*hidden+d]
				}
				out[t*hidden+d] = val
			}
		}
	}
}

// ForwardBlock runs the 5-layer DFlash2 draft backbone over blockEmbeds [blockSize * hidden]
// at sequence positions [startPos .. startPos+blockSize-1] attending over the committed
// context KV [max(0, p-window+1)..startPos-1] plus ephemeral self-block KV.
func (c *RecurrentMoEDFlashCPU) ForwardBlock(blockEmbeds []float32, startPos int, blockSize int) ([]float32, error) {
	cfg := c.cfg
	h := cfg.HiddenSize
	if len(blockEmbeds) != blockSize*h {
		return nil, fmt.Errorf("DFlash2 ForwardBlock embeds len=%d want %d", len(blockEmbeds), blockSize*h)
	}
	if startPos != c.kvPos {
		return nil, fmt.Errorf("DFlash2 ForwardBlock startPos=%d != kvPos=%d", startPos, c.kvPos)
	}
	x := slices.Clone(blockEmbeds)
	normed := make([]float32, blockSize*h)
	convIn := make([]float32, blockSize*h)
	subOut := make([]float32, blockSize*h)
	convOut := make([]float32, blockSize*h)
	qDim := cfg.NumHeads * cfg.HeadDim
	kvDim := cfg.NumKVHeads * cfg.HeadDim
	qBlk := make([]float32, blockSize*qDim)
	kBlk := make([]float32, blockSize*kvDim)
	vBlk := make([]float32, blockSize*kvDim)
	attnOut := make([]float32, blockSize*qDim)
	gateBuf := make([]float32, cfg.IntermediateSize)
	upBuf := make([]float32, cfg.IntermediateSize)

	taps := cfg.ConvKernelSize
	numGroups := 0
	var convProjBuf, convInDelta, convOutDelta []float32
	if taps > 0 {
		numGroups = h / cfg.ConvGroupSize
		convProjBuf = make([]float32, 2*taps*numGroups)
		convInDelta = make([]float32, blockSize*taps*numGroups)
		convOutDelta = make([]float32, blockSize*taps*numGroups)
	}
	scale := float32(1.0 / math.Sqrt(float64(cfg.HeadDim)))
	headsPerKV := cfg.NumHeads / cfg.NumKVHeads

	for l := range cfg.NumLayers {
		lw := &c.weights.Layers[l]
		// 1. Pre-attention RMSNorm
		for t := range blockSize {
			rmsNormInto(normed[t*h:(t+1)*h], x[t*h:(t+1)*h], lw.InputNorm, cfg.RMSNormEps)
		}
		// 2. Attention input dynamic conv
		attnIn := normed
		if taps > 0 {
			for t := range blockSize {
				dflashMatVec(convProjBuf, lw.AttnConvProj, normed[t*h:(t+1)*h])
				copy(convInDelta[t*taps*numGroups:], convProjBuf[:taps*numGroups])
				copy(convOutDelta[t*taps*numGroups:], convProjBuf[taps*numGroups:])
			}
			dflashGroupedConvCPU(convIn, normed, convInDelta, lw.AttnConvBase[:taps*h], blockSize, h, taps, cfg.ConvGroupSize)
			attnIn = convIn
		}
		// 3. Q, K, V projections + QK-Norm + NeoX RoPE
		for t := range blockSize {
			pos := startPos + t
			dflashMatVec(qBlk[t*qDim:(t+1)*qDim], lw.QProj, attnIn[t*h:(t+1)*h])
			dflashMatVec(kBlk[t*kvDim:(t+1)*kvDim], lw.KProj, attnIn[t*h:(t+1)*h])
			dflashMatVec(vBlk[t*kvDim:(t+1)*kvDim], lw.VProj, attnIn[t*h:(t+1)*h])
			for qh := range cfg.NumHeads {
				head := qBlk[t*qDim+qh*cfg.HeadDim : t*qDim+(qh+1)*cfg.HeadDim]
				rmsNormInto(head, head, lw.QNorm, cfg.RMSNormEps)
				c.applyRoPE(head, pos)
			}
			for kh := range cfg.NumKVHeads {
				head := kBlk[t*kvDim+kh*cfg.HeadDim : t*kvDim+(kh+1)*cfg.HeadDim]
				rmsNormInto(head, head, lw.KNorm, cfg.RMSNormEps)
				c.applyRoPE(head, pos)
			}
		}
		// 4. Sliding-window GQA attention over [ring context KV, block self KV]
		for t := range blockSize {
			posQ := startPos + t
			minPos := max(0, posQ-cfg.SlidingWindow+1)
			maxBlk := blockSize - 1
			if cfg.IsCausal {
				maxBlk = t
			}
			ctxCount := max(0, startPos-minPos)
			totalKeys := ctxCount + maxBlk + 1
			scores := make([]float32, totalKeys)
			for qh := range cfg.NumHeads {
				kh := qh / headsPerKV
				qVec := qBlk[t*qDim+qh*cfg.HeadDim : t*qDim+(qh+1)*cfg.HeadDim]
				maxScore := float32(math.Inf(-1))
				for ki := range ctxCount {
					kPos := minPos + ki
					slot := kPos % c.window
					kVec := c.ringK[l][slot*kvDim+kh*cfg.HeadDim : slot*kvDim+(kh+1)*cfg.HeadDim]
					var dot float32
					for d := range cfg.HeadDim {
						dot += qVec[d] * kVec[d]
					}
					sc := dot * scale
					scores[ki] = sc
					if sc > maxScore {
						maxScore = sc
					}
				}
				for j := 0; j <= maxBlk; j++ {
					kVec := kBlk[j*kvDim+kh*cfg.HeadDim : j*kvDim+(kh+1)*cfg.HeadDim]
					var dot float32
					for d := range cfg.HeadDim {
						dot += qVec[d] * kVec[d]
					}
					sc := dot * scale
					scores[ctxCount+j] = sc
					if sc > maxScore {
						maxScore = sc
					}
				}
				var sumExp float32
				for i := range totalKeys {
					w := float32(math.Exp(float64(scores[i] - maxScore)))
					scores[i] = w
					sumExp += w
				}
				invSum := float32(1.0) / sumExp
				dst := attnOut[t*qDim+qh*cfg.HeadDim : t*qDim+(qh+1)*cfg.HeadDim]
				clear(dst)
				for ki := range ctxCount {
					w := scores[ki] * invSum
					kPos := minPos + ki
					slot := kPos % c.window
					vVec := c.ringV[l][slot*kvDim+kh*cfg.HeadDim : slot*kvDim+(kh+1)*cfg.HeadDim]
					for d := range cfg.HeadDim {
						dst[d] += w * vVec[d]
					}
				}
				for j := 0; j <= maxBlk; j++ {
					w := scores[ctxCount+j] * invSum
					vVec := vBlk[j*kvDim+kh*cfg.HeadDim : j*kvDim+(kh+1)*cfg.HeadDim]
					for d := range cfg.HeadDim {
						dst[d] += w * vVec[d]
					}
				}
			}
			dflashMatVec(subOut[t*h:(t+1)*h], lw.OProj, attnOut[t*qDim:(t+1)*qDim])
		}
		// 5. Attention output dynamic conv + residual
		attnAdd := subOut
		if taps > 0 {
			dflashGroupedConvCPU(convOut, subOut, convOutDelta, lw.AttnConvBase[taps*h:2*taps*h], blockSize, h, taps, cfg.ConvGroupSize)
			attnAdd = convOut
		}
		for i := range x {
			x[i] += attnAdd[i]
		}
		// 6. Post-attention RMSNorm + MLP input dynamic conv
		for t := range blockSize {
			rmsNormInto(normed[t*h:(t+1)*h], x[t*h:(t+1)*h], lw.PostAttnNorm, cfg.RMSNormEps)
		}
		mlpIn := normed
		if taps > 0 {
			for t := range blockSize {
				dflashMatVec(convProjBuf, lw.MLPConvProj, normed[t*h:(t+1)*h])
				copy(convInDelta[t*taps*numGroups:], convProjBuf[:taps*numGroups])
				copy(convOutDelta[t*taps*numGroups:], convProjBuf[taps*numGroups:])
			}
			dflashGroupedConvCPU(convIn, normed, convInDelta, lw.MLPConvBase[:taps*h], blockSize, h, taps, cfg.ConvGroupSize)
			mlpIn = convIn
		}
		// 7. SwiGLU MLP
		for t := range blockSize {
			dflashMatVec(gateBuf, lw.GateProj, mlpIn[t*h:(t+1)*h])
			dflashMatVec(upBuf, lw.UpProj, mlpIn[t*h:(t+1)*h])
			for i := range cfg.IntermediateSize {
				g := gateBuf[i]
				sig := float32(1.0 / (1.0 + math.Exp(float64(-g))))
				gateBuf[i] = g * sig * upBuf[i]
			}
			dflashMatVec(subOut[t*h:(t+1)*h], lw.DownProj, gateBuf)
		}
		// 8. MLP output dynamic conv + residual
		mlpAdd := subOut
		if taps > 0 {
			dflashGroupedConvCPU(convOut, subOut, convOutDelta, lw.MLPConvBase[taps*h:2*taps*h], blockSize, h, taps, cfg.ConvGroupSize)
			mlpAdd = convOut
		}
		for i := range x {
			x[i] += mlpAdd[i]
		}
	}

	// Final RMSNorm
	out := make([]float32, blockSize*h)
	for t := range blockSize {
		rmsNormInto(out[t*h:(t+1)*h], x[t*h:(t+1)*h], c.weights.FinalNorm, cfg.RMSNormEps)
	}
	return out, nil
}

// proposeDFlash runs one parallel DFlash2 block draft + candidate path walk for
// current anchor token, overlapping anchor PLE row prefetching with GPU draft execution.
func (m *RecurrentMoETextModel) proposeDFlash(current int32, limit int, state *RecurrentMoETextState,
	device *recurrentMoEDeviceDecode, stops []int32) ([]int32, error) {
	if device.dflash == nil || m.dflashSelector == nil {
		return nil, nil
	}
	count := min(limit, m.dflashBlockSize-1)
	if count < 1 {
		return nil, nil
	}
	idx := int64(current)
	anchorEmbed, err := recurrentMoETensor(m.draftRead, m.embedTensorName(), &idx, int64(m.cfg.HiddenSize))
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("read RecurrentMoE DFlash2 anchor embedding: %w", err)
	}
	// Cache the immutable <|MASK|> embedding vector once on the model.
	maskEmbed, err := m.dflashMaskEmbedding()
	if err != nil {
		return nil, err
	}
	minProb := float32(0)
	if m.dflashAdaptive {
		minProb = dflashMinCumProb()
	}
	// Overlap anchor token's 16 PLE row reads with the GPU DFlash2 forward pass.
	pre := m.startDraftPrefetch(current, anchorEmbed, state, device)
	var draft []int32
	if gpuSel, ok := device.dflash.(backend.RecurrentMoEDFlashGPUSelectorSession); ok {
		var gErr error
		draft, gErr = gpuSel.DraftResidentDFlashGreedy(current, anchorEmbed, maskEmbed, count, minProb)
		if gErr != nil && !strings.Contains(gErr.Error(), "not loaded") {
			pre.wait()
			return nil, gErr
		}
	}
	if draft == nil {
		candIDs, candLogits, predHidden, err := device.dflash.DraftResidentDFlash(anchorEmbed, maskEmbed, count)
		if err != nil {
			pre.wait()
			return nil, err
		}
		if cap(device.dflashCtxScratch) < m.dflashSelector.Rank {
			device.dflashCtxScratch = make([]float32, m.dflashSelector.Rank)
		}
		draft, err = m.dflashSelector.SelectGreedyPathWithConfidence(current, candIDs, candLogits, predHidden, count, minProb, device.dflashCtxScratch)
		if err != nil {
			pre.wait()
			return nil, err
		}
	}
	// Trim any tokens after an end/stop token so we don't waste verification slots.
	for i, id := range draft {
		if id == int32(m.cfg.EndToken) || slices.Contains(stops, id) {
			draft = draft[:i+1]
			break
		}
	}
	if len(draft) > 0 {
		state.draftPre = pre
	} else {
		pre.wait()
	}
	return draft, nil
}

func (m *RecurrentMoETextModel) proposeDFlashTree(current int32, limit int, state *RecurrentMoETextState,
	device *recurrentMoEDeviceDecode, stops []int32) (backend.RecurrentMoEDraftTree, error) {
	if device.dflash == nil || m.dflashSelector == nil {
		return backend.RecurrentMoEDraftTree{}, nil
	}
	count := min(limit, m.dflashBlockSize-1)
	if count < 1 {
		return backend.RecurrentMoEDraftTree{}, nil
	}
	idx := int64(current)
	anchorEmbed, err := recurrentMoETensor(m.draftRead, m.embedTensorName(), &idx, int64(m.cfg.HiddenSize))
	if errors.Is(err, fs.ErrNotExist) {
		return backend.RecurrentMoEDraftTree{}, nil
	}
	if err != nil {
		return backend.RecurrentMoEDraftTree{}, fmt.Errorf("read RecurrentMoE DFlash2 anchor embedding: %w", err)
	}
	maskEmbed, err := m.dflashMaskEmbedding()
	if err != nil {
		return backend.RecurrentMoEDraftTree{}, err
	}
	minProb := float32(0)
	if m.dflashAdaptive {
		minProb = dflashMinCumProb()
	}
	pre := m.startDraftPrefetch(current, anchorEmbed, state, device)
	candIDs, candLogits, predHidden, err := device.dflash.DraftResidentDFlash(anchorEmbed, maskEmbed, count)
	if err != nil {
		pre.wait()
		return backend.RecurrentMoEDraftTree{}, err
	}
	if cap(device.dflashCtxScratch) < m.dflashSelector.Rank {
		device.dflashCtxScratch = make([]float32, m.dflashSelector.Rank)
	}
	tree, err := m.dflashSelector.SelectTreePathWithConfidence(current, candIDs, candLogits, predHidden, count, minProb, device.dflashCtxScratch)
	if err != nil {
		pre.wait()
		return backend.RecurrentMoEDraftTree{}, err
	}
	if len(tree.Tokens) > 1 {
		isStop := func(id int32) bool { return id == int32(m.cfg.EndToken) || slices.Contains(stops, id) }
		bStart := len(tree.Tokens)
		for i := 1; i < len(tree.Tokens); i++ {
			if tree.Parents[i] != int32(i-1) {
				bStart = i
				break
			}
		}
		aEnd := bStart
		for i := 1; i < bStart; i++ {
			if isStop(tree.Tokens[i]) {
				aEnd = i + 1
				break
			}
		}
		bEnd := len(tree.Tokens)
		if bStart < len(tree.Tokens) {
			if int(tree.Parents[bStart]) >= aEnd-1 {
				bStart = len(tree.Tokens)
			} else {
				for i := bStart; i < len(tree.Tokens); i++ {
					if isStop(tree.Tokens[i]) {
						bEnd = i + 1
						break
					}
				}
			}
		}
		if aEnd != bStart || bEnd != len(tree.Tokens) {
			outToks := append([]int32(nil), tree.Tokens[:aEnd]...)
			outPars := append([]int32(nil), tree.Parents[:aEnd]...)
			outDeps := append([]int32(nil), tree.Depths[:aEnd]...)
			if bStart < bEnd && bStart < len(tree.Tokens) {
				outToks = append(outToks, tree.Tokens[bStart:bEnd]...)
				outDeps = append(outDeps, tree.Depths[bStart:bEnd]...)
				outPars = append(outPars, tree.Parents[bStart])
				for j := bStart + 1; j < bEnd; j++ {
					outPars = append(outPars, int32(len(outPars)-1))
				}
			}
			tree = backend.RecurrentMoEDraftTree{Tokens: outToks, Parents: outPars, Depths: outDeps}
		}
		state.draftPre = pre
	} else {
		pre.wait()
	}
	return tree, nil
}

func (m *RecurrentMoETextModel) dflashMaskEmbedding() ([]float32, error) {
	m.dflashMaskOnce.Do(func() {
		idx := int64(m.dflashMaskTokenID)
		m.dflashMaskEmb, m.dflashMaskErr = recurrentMoETensor(m.draftRead, m.embedTensorName(), &idx, int64(m.cfg.HiddenSize))
	})
	return m.dflashMaskEmb, m.dflashMaskErr
}
