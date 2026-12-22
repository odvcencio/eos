package nemotronh

import (
	"fmt"
	"path/filepath"
	"slices"
	"strings"
)

// CPUModel is the whole-model CPU reference: every weight is held dequantized in
// memory, and tokens are decoded one at a time. The arithmetic is FP32, except
// that cached attention keys and values are rounded to FP16.
type CPUModel struct {
	cfg    NemotronHConfig
	embed  []float32 // [vocab, hidden]
	lmHead []float32 // [vocab, hidden]
	normF  []float32
	layers []cpuLayer
	cache  *HybridStateCache
}

// cpuLayer is one pre-norm residual block; exactly one mixer is non-nil.
type cpuLayer struct {
	norm  []float32
	mamba *Mamba2Mixer
	moe   *NemotronHMOE
	attn  *NemotronHAttention
}

// OpenCPUModel loads config.json and the safetensors weights in dir. A matrix
// with a .scales companion is read as MLX affine 4-bit, otherwise as floats.
func OpenCPUModel(dir string) (*CPUModel, error) {
	cfg, err := LoadConfigFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	if cfg.UseBias || cfg.MLPBias || cfg.AttentionBias || cfg.MambaProjBias || cfg.TieWordEmbeddings {
		return nil, fmt.Errorf("nemotronh: CPU model does not support projection biases or tied embeddings")
	}
	if cfg.MambaHiddenAct != "silu" {
		return nil, fmt.Errorf("nemotronh: CPU model does not support mamba_hidden_act %q, only silu", cfg.MambaHiddenAct)
	}
	if cfg.MLPHiddenAct != "relu2" {
		return nil, fmt.Errorf("nemotronh: CPU model does not support mlp_hidden_act %q, only relu2", cfg.MLPHiddenAct)
	}
	r, err := OpenSafetensors(dir)
	if err != nil {
		return nil, err
	}
	defer r.Close()
	w := &cpuWeights{r: r}

	H, V := cfg.HiddenSize, cfg.VocabSize
	m := &CPUModel{
		cfg:    cfg,
		embed:  w.matrix("backbone.embeddings", V, H),
		lmHead: w.matrix("lm_head", V, H),
		normF:  w.tensor("backbone.norm_f.weight", H),
		layers: make([]cpuLayer, len(cfg.LayersBlockType)),
	}
	for i, lt := range cfg.LayersBlockType {
		layer := fmt.Sprintf("backbone.layers.%d.", i)
		mixer := layer + "mixer."
		l := &m.layers[i]
		l.norm = w.tensor(layer+"norm.weight", H)
		switch lt {
		case LayerMamba:
			mb := NewMamba2Mixer(cfg, i)
			mb.InProjWeight = w.matrix(mixer+"in_proj", cfg.MambaInProjDim(), H)
			mb.OutProjWeight = w.matrix(mixer+"out_proj", H, mb.InterSize)
			mb.Conv1dWeight = w.tensor(mixer+"conv1d.weight", mb.ConvDim, mb.ConvKernel, 1)
			if cfg.UseConvBias {
				mb.Conv1dBias = w.tensor(mixer+"conv1d.bias", mb.ConvDim)
			}
			mb.ALog = w.tensor(mixer+"A_log", mb.NumHeads)
			mb.D = w.tensor(mixer+"D", mb.NumHeads)
			mb.DTBias = w.tensor(mixer+"dt_bias", mb.NumHeads)
			mb.NormWeight = w.tensor(mixer+"norm.weight", mb.InterSize)
			l.mamba = mb
		case LayerMoE:
			E := cfg.NRoutedExperts
			moe := &NemotronHMOE{
				HiddenSize: H,
				Router: &NemotronHTopkRouter{
					HiddenSize:          H,
					NRoutedExperts:      E,
					TopK:                cfg.NumExpertsPerTok,
					NGroup:              cfg.NGroup,
					TopkGroup:           cfg.TopkGroup,
					NormTopkProb:        cfg.NormTopkProb,
					RoutedScalingFactor: float32(cfg.RoutedScalingFactor),
					Weight:              w.matrix(mixer+"gate", E, H),
					EScoreCorrBias:      w.tensor(mixer+"gate.e_score_correction_bias", E),
				},
				Experts: make([]*NemotronHMLP, E),
			}
			inter := cfg.MoeIntermediateSize
			up := w.stacked(mixer+"switch_mlp.fc1", E, inter, H)
			down := w.stacked(mixer+"switch_mlp.fc2", E, H, inter)
			if w.err != nil {
				return nil, w.err
			}
			for e := range moe.Experts {
				moe.Experts[e] = &NemotronHMLP{HiddenSize: H, InterSize: inter, UpWeight: up[e], DownWeight: down[e]}
			}
			if sh := cfg.MoeSharedExpertIntermediateSize; sh > 0 {
				moe.Shared = &NemotronHMLP{
					HiddenSize: H,
					InterSize:  sh,
					UpWeight:   w.matrix(mixer+"shared_experts.up_proj", sh, H),
					DownWeight: w.matrix(mixer+"shared_experts.down_proj", H, sh),
				}
			} else if slices.ContainsFunc(r.LayerTensorNames(i), func(name string) bool {
				return strings.HasPrefix(name, mixer+"shared_experts.")
			}) {
				return nil, fmt.Errorf("nemotronh: moe_shared_expert_intermediate_size is %d but layer %d has shared_experts tensors", sh, i)
			}
			l.moe = moe
		case LayerAttention:
			a := NewNemotronHAttention(cfg, i)
			qDim, kvDim := a.NumHeads*a.HeadDim, a.NumKVHeads*a.HeadDim
			a.QWeight = w.matrix(mixer+"q_proj", qDim, H)
			a.KWeight = w.matrix(mixer+"k_proj", kvDim, H)
			a.VWeight = w.matrix(mixer+"v_proj", kvDim, H)
			a.OWeight = w.matrix(mixer+"o_proj", H, qDim)
			l.attn = a
		default:
			return nil, fmt.Errorf("nemotronh: CPU model does not support %s layer %d", lt, i)
		}
	}
	if w.err != nil {
		return nil, w.err
	}
	if m.cache, err = NewHybridStateCache(cfg, false); err != nil {
		return nil, err
	}
	return m, nil
}

// StepToken decodes one token at the current position and returns its logits.
func (m *CPUModel) StepToken(token int) ([]float32, error) {
	H, V := m.cfg.HiddenSize, m.cfg.VocabSize
	if token < 0 || token >= V {
		return nil, fmt.Errorf("nemotronh: token %d outside vocabulary of %d", token, V)
	}
	eps := m.cfg.EffectiveRMSNormEps()
	x := slices.Clone(m.embed[token*H : (token+1)*H])
	norm := make([]float32, H)
	for i, l := range m.layers {
		RMSNormF32(x, l.norm, norm, 1, H, eps)
		var out []float32
		switch {
		case l.mamba != nil:
			out = l.mamba.Step(norm, m.cache.MambaStates[i])
		case l.moe != nil:
			out, _, _ = l.moe.Forward(norm, 1, true)
		default:
			var err error
			if out, err = l.attn.Forward(norm, 1, m.cache.AttnCaches[i]); err != nil {
				return nil, fmt.Errorf("nemotronh: layer %d attention: %w", i, err)
			}
		}
		for j := range x {
			x[j] += out[j]
		}
	}
	RMSNormF32(x, m.normF, norm, 1, H, eps)
	logits := make([]float32, V)
	LinearF32(norm, m.lmHead, nil, 1, H, V, logits)
	return logits, nil
}

// Reset clears the decoding state.
func (m *CPUModel) Reset() { m.cache.Reset() }

// cpuWeights reads checkpoint tensors and keeps the first error.
type cpuWeights struct {
	r   *SafetensorsReader
	err error
}

func (w *cpuWeights) shape(name string, want []int) bool {
	if w.err != nil {
		return false
	}
	tm, ok := w.r.Info(name)
	switch {
	case !ok:
		w.err = fmt.Errorf("nemotronh: tensor %q not found", name)
	case !slices.Equal(tm.Shape, want):
		w.err = fmt.Errorf("nemotronh: tensor %q has shape %v, want %v", name, tm.Shape, want)
	}
	return w.err == nil
}

// tensor reads a float tensor of the given shape.
func (w *cpuWeights) tensor(name string, shape ...int) []float32 {
	if !w.shape(name, shape) {
		return nil
	}
	data, _, err := w.r.ReadFloat32(name)
	if err != nil {
		w.err = err
	}
	return data
}

func (w *cpuWeights) bytes(name string) []byte {
	if w.err != nil {
		return nil
	}
	var out []byte
	w.err = w.r.StreamTensor(name, 0, func(chunk []byte, _ int64) error {
		out = append(out, chunk...)
		return nil
	})
	return out
}

// matrix reads prefix as a [rows, cols] matrix in FP32.
func (w *cpuWeights) matrix(prefix string, rows, cols int) []float32 {
	if _, quantized := w.r.Info(prefix + ".scales"); !quantized {
		return w.tensor(prefix+".weight", rows, cols)
	}
	out := w.quantized(prefix, nil, rows, cols)
	if out == nil {
		return nil
	}
	return out[0]
}

// stacked reads prefix as count matrices stacked on a leading axis.
func (w *cpuWeights) stacked(prefix string, count, rows, cols int) [][]float32 {
	if _, quantized := w.r.Info(prefix + ".scales"); quantized {
		return w.quantized(prefix, []int{count}, rows, cols)
	}
	all := w.tensor(prefix+".weight", count, rows, cols)
	if all == nil {
		return nil
	}
	out := make([][]float32, count)
	for i := range out {
		out[i] = all[i*rows*cols : (i+1)*rows*cols]
	}
	return out
}

// quantized dequantizes an MLX 4-bit tensor of shape [lead..., rows, cols].
func (w *cpuWeights) quantized(prefix string, lead []int, rows, cols int) [][]float32 {
	gs := 64
	if q := w.r.tensors[prefix+".scales"].Shape; len(q) > 0 && q[len(q)-1] > 0 {
		gs = cols / q[len(q)-1]
	}
	if gs <= 0 || gs%8 != 0 || cols%gs != 0 {
		if w.err == nil {
			w.err = fmt.Errorf("nemotronh: %s: unsupported MLX4 group size %d for %d columns", prefix, gs, cols)
		}
		return nil
	}
	shape := func(last int) []int { return append(slices.Clone(lead), rows, last) }
	if !w.shape(prefix+".weight", shape(cols/8)) ||
		!w.shape(prefix+".scales", shape(cols/gs)) ||
		!w.shape(prefix+".biases", shape(cols/gs)) {
		return nil
	}
	for suffix, dtype := range map[string]string{".weight": "U32", ".scales": "BF16", ".biases": "BF16"} {
		if got := w.r.tensors[prefix+suffix].DType; got != dtype {
			w.err = fmt.Errorf("nemotronh: tensor %q has dtype %s, want %s", prefix+suffix, got, dtype)
			return nil
		}
	}
	weights, scales, biases := w.bytes(prefix+".weight"), w.bytes(prefix+".scales"), w.bytes(prefix+".biases")
	if w.err != nil {
		return nil
	}
	count := 1
	for _, d := range lead {
		count *= d
	}
	wStride, sStride := rows*(cols/8)*4, rows*(cols/gs)*2
	out := make([][]float32, count)
	for i := range out {
		if len(weights) < (i+1)*wStride || len(scales) < (i+1)*sStride || len(biases) < (i+1)*sStride {
			w.err = fmt.Errorf("nemotronh: %s: truncated MLX4 tensor", prefix)
			return nil
		}
		q := MLX4Matrix{
			Rows: rows, Cols: cols, GroupSize: gs,
			Weights: weights[i*wStride : (i+1)*wStride],
			Scales:  scales[i*sStride : (i+1)*sStride],
			Biases:  biases[i*sStride : (i+1)*sStride],
		}
		if err := q.Validate(); err != nil {
			w.err = fmt.Errorf("nemotronh: %s: %w", prefix, err)
			return nil
		}
		out[i] = make([]float32, rows*cols)
		for row := range rows {
			if err := MLX4AffineDequantRow(q, row, out[i][row*cols:(row+1)*cols]); err != nil {
				w.err = fmt.Errorf("nemotronh: %s: %w", prefix, err)
				return nil
			}
		}
	}
	return out
}
