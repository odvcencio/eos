package nemotronh

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// TinyOptions configures WriteTinyCheckpoint.
type TinyOptions struct {
	Seed               int64
	Groups, TopkGroups int    // expert groups; zero means one
	MaxPositions       int    // zero means 256
	Pattern            string // empty means "ME*"; tensors are named by layer index
}

type stTensor struct {
	dtype string
	shape []int
	data  []byte
}

// writeSafetensors writes tensors to path, with payloads in sorted name order.
func writeSafetensors(path string, tensors map[string]stTensor) error {
	names := make([]string, 0, len(tensors))
	for name := range tensors {
		names = append(names, name)
	}
	slices.Sort(names)
	header := make(map[string]any, len(tensors))
	var payload []byte
	for _, name := range names {
		t := tensors[name]
		start := len(payload)
		payload = append(payload, t.data...)
		header[name] = map[string]any{
			"dtype":        t.dtype,
			"shape":        t.shape,
			"data_offsets": []int{start, len(payload)},
		}
	}
	hb, err := json.Marshal(header)
	if err != nil {
		return err
	}
	out := make([]byte, 8, 8+len(hb)+len(payload))
	binary.LittleEndian.PutUint64(out, uint64(len(hb)))
	out = append(out, hb...)
	out = append(out, payload...)
	return os.WriteFile(path, out, 0o644)
}

func f32Bytes(xs []float32) []byte {
	b := make([]byte, len(xs)*4)
	for i, v := range xs {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
	}
	return b
}

func bf16BytesFromF32(xs []float32) []byte {
	b := make([]byte, len(xs)*2)
	for i, v := range xs {
		binary.LittleEndian.PutUint16(b[i*2:], MLX4F32ToBF16(v))
	}
	return b
}

// WriteTinyCheckpoint writes config.json and model.safetensors for a small
// synthetic NemotronH model into dir. Matrices are MLX affine 4-bit, except the
// router gate (BF16). Vectors and the convolution are F32. The same options
// always give the same weights.
func WriteTinyCheckpoint(dir string, o TinyOptions) (NemotronHConfig, error) {
	if o.Pattern == "" {
		o.Pattern = "ME*"
	}
	if strings.Trim(o.Pattern, "ME*") != "" {
		return NemotronHConfig{}, fmt.Errorf("nemotronh: tiny checkpoint pattern %q: only M, E and * are supported", o.Pattern)
	}
	if o.Groups == 0 {
		o.Groups = 1
	}
	if o.TopkGroups == 0 {
		o.TopkGroups = 1
	}
	if o.MaxPositions == 0 {
		o.MaxPositions = 256
	}

	const (
		H        = 64
		V        = 32
		GS       = 64
		mHeads   = 4
		mHeadDim = 16
		mState   = 16
		mGroups  = 2
		mConvK   = 4
		nExp     = 8
		topK     = 2
		moeInter = 64
		shInter  = 64
		nQHeads  = 4
		nKVHeads = 2
		headDim  = 16
	)
	cfg := NemotronHConfig{
		ModelType:                       "nemotron_h",
		HiddenSize:                      H,
		NumHiddenLayers:                 len(o.Pattern),
		HybridOverridePattern:           o.Pattern,
		VocabSize:                       V,
		MaxPositionEmbeddings:           o.MaxPositions,
		IntermediateSize:                moeInter,
		MambaNumHeads:                   mHeads,
		MambaHeadDim:                    mHeadDim,
		SSMStateSize:                    mState,
		NGroups:                         mGroups,
		ConvKernel:                      mConvK,
		ChunkSize:                       128,
		UseConvBias:                     true,
		MambaHiddenAct:                  "silu",
		TimeStepLimit:                   [2]float64{0.0, 0.0},
		NRoutedExperts:                  nExp,
		NumExpertsPerTok:                topK,
		MoeIntermediateSize:             moeInter,
		MoeSharedExpertIntermediateSize: shInter,
		NGroup:                          o.Groups,
		TopkGroup:                       o.TopkGroups,
		NormTopkProb:                    true,
		RoutedScalingFactor:             2.5,
		MLPHiddenAct:                    "relu2",
		NumAttentionHeads:               nQHeads,
		NumKeyValueHeads:                nKVHeads,
		HeadDim:                         headDim,
		LayerNormEpsilon:                1e-5,
		NormEps:                         1e-5,
		EOSTokenIDRaw:                   FlexIntSlice{2, 11},
		Quantization:                    &QuantizationMeta{GroupSize: GS, Bits: 4, Mode: "affine"},
	}
	if err := cfg.Validate(); err != nil {
		return NemotronHConfig{}, err
	}

	// The order of the draws from rng fixes the weights for a seed.
	rng := rand.New(rand.NewSource(o.Seed))
	mkVec := func(n int, scale float32) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64()) * scale
		}
		return v
	}
	mkNorm := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = 0.8 + float32(rng.Float64())*0.4
		}
		return v
	}

	tensors := make(map[string]stTensor)
	putF32 := func(name string, data []float32, shape ...int) {
		tensors[name] = stTensor{dtype: "F32", shape: shape, data: f32Bytes(data)}
	}
	var packErr error
	// putStacked writes count matrices of shape rows x cols. A count of zero
	// writes one matrix without the leading axis.
	putStacked := func(prefix string, count, rows, cols int, scale float32) {
		var wAll, sAll, bAll []byte
		for range max(count, 1) {
			m, err := PackMLX4Affine(mkVec(rows*cols, scale), rows, cols, GS)
			if err != nil {
				if packErr == nil {
					packErr = fmt.Errorf("nemotronh: pack %s: %w", prefix, err)
				}
				return
			}
			wAll = append(wAll, m.Weights...)
			sAll = append(sAll, m.Scales...)
			bAll = append(bAll, m.Biases...)
		}
		var lead []int
		if count > 0 {
			lead = []int{count}
		}
		shape := func(last int) []int { return append(slices.Clone(lead), rows, last) }
		tensors[prefix+".weight"] = stTensor{dtype: "U32", shape: shape(cols / 8), data: wAll}
		tensors[prefix+".scales"] = stTensor{dtype: "BF16", shape: shape(cols / GS), data: sAll}
		tensors[prefix+".biases"] = stTensor{dtype: "BF16", shape: shape(cols / GS), data: bAll}
	}
	putMLX4 := func(prefix string, rows, cols int, scale float32) {
		putStacked(prefix, 0, rows, cols, scale)
	}

	putMLX4("backbone.embeddings", V, H, 0.2)
	putMLX4("lm_head", V, H, 0.15)
	putF32("backbone.norm_f.weight", mkNorm(H), H)

	mInter := cfg.MambaIntermediateSize()
	mConvDim := cfg.MambaConvDim()
	for i, lt := range cfg.LayersBlockType {
		layer := fmt.Sprintf("backbone.layers.%d.", i)
		mixer := layer + "mixer."
		putF32(layer+"norm.weight", mkNorm(H), H)
		switch lt {
		case LayerMamba:
			putMLX4(mixer+"in_proj", cfg.MambaInProjDim(), H, 0.12)
			putMLX4(mixer+"out_proj", H, mInter, 0.12)
			putF32(mixer+"conv1d.weight", mkVec(mConvDim*mConvK, 0.2), mConvDim, mConvK, 1)
			putF32(mixer+"conv1d.bias", mkVec(mConvDim, 0.1), mConvDim)
			putF32(mixer+"A_log", mkVec(mHeads, 0.4), mHeads)
			putF32(mixer+"D", mkVec(mHeads, 0.3), mHeads)
			putF32(mixer+"dt_bias", mkVec(mHeads, 0.2), mHeads)
			putF32(mixer+"norm.weight", mkNorm(mInter), mInter)
		case LayerMoE:
			tensors[mixer+"gate.weight"] = stTensor{dtype: "BF16", shape: []int{nExp, H}, data: bf16BytesFromF32(mkVec(nExp*H, 0.2))}
			putF32(mixer+"gate.e_score_correction_bias", mkVec(nExp, 0.1), nExp)
			putStacked(mixer+"switch_mlp.fc1", nExp, moeInter, H, 0.12)
			putStacked(mixer+"switch_mlp.fc2", nExp, H, moeInter, 0.12)
			putMLX4(mixer+"shared_experts.up_proj", shInter, H, 0.12)
			putMLX4(mixer+"shared_experts.down_proj", H, shInter, 0.12)
		case LayerAttention:
			putMLX4(mixer+"q_proj", nQHeads*headDim, H, 0.12)
			putMLX4(mixer+"k_proj", nKVHeads*headDim, H, 0.12)
			putMLX4(mixer+"v_proj", nKVHeads*headDim, H, 0.12)
			putMLX4(mixer+"o_proj", H, nQHeads*headDim, 0.12)
		}
	}
	if packErr != nil {
		return NemotronHConfig{}, packErr
	}

	cfgRaw, err := json.Marshal(cfg)
	if err != nil {
		return NemotronHConfig{}, err
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfgRaw, 0o644); err != nil {
		return NemotronHConfig{}, err
	}
	if err := writeSafetensors(filepath.Join(dir, "model.safetensors"), tensors); err != nil {
		return NemotronHConfig{}, err
	}
	return cfg, nil
}
