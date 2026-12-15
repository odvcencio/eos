package eosruntime

import (
	"encoding/gob"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/metal"
	"m31labs.dev/eos/runtime/backends/vulkan"
)

// causalTrainEngine is the part of the training backend used by train-lm.
type causalTrainEngine interface {
	Close()
	TrainStep([]int32, []int32, int, int) (backend.FastTransformerStepResult, error)
	SetLearningRate(float32) error
	SetDocIDs([]int32, int, int) error
	ZeroGrads() error
	AccumulateGradients([]int32, []int32, int, int) (float32, int, error)
	EvalLoss([]int32, []int32, int, int) (float32, int, error)
	StepOptimizer(float32) (int, error)
	LoadWeightsF32(map[string][]float32) error
	ExportWeightsF32() (map[string][]float32, error)
	LoadCheckpoint(string) error
	ExportCheckpoint(string) error
}

func openCausalTrainEngine(device string, c backend.FastTransformerConfig, seed int64) (causalTrainEngine, error) {
	if device == "" || device == "cuda" {
		return backend.NewFastTransformerEngine(c)
	}
	if device != "metal" && device != "vulkan" {
		return nil, fmt.Errorf("unknown train-lm device %q (cuda, metal or vulkan)", device)
	}
	if c.UseBF16 || c.UseCUDAGraph || c.ActivationCheckpointing || c.QATBits != 0 || c.UseQKNorm || c.LoopPasses > 1 || c.SlidingWindowSize > 0 || c.FinalLogitSoftcap != 0 || (c.RoPEScale != 0 && c.RoPEScale != 1) {
		return nil, fmt.Errorf("%s training currently supports dense FP32 causal transformers with GQA, RMSNorm and SwiGLU; requested optional kernels are unavailable", device)
	}
	if c.ModelDim <= 0 || c.NumQHeads <= 0 || c.NumKVHeads <= 0 || c.ModelDim%c.NumQHeads != 0 || c.NumQHeads%c.NumKVHeads != 0 || (c.ModelDim/c.NumQHeads)%2 != 0 {
		return nil, fmt.Errorf("invalid GQA or rotary head dimensions")
	}
	var accel backend.MatMulAccelerator
	var err error
	if device == "metal" {
		accel, err = metal.NewMatMulAccelerator()
	} else {
		accel, err = vulkan.NewMatMulAccelerator()
	}
	if err != nil {
		return nil, err
	}
	if accel == nil {
		return nil, fmt.Errorf("%s matmul device unavailable in this build or on this host", device)
	}
	if id, ok := accel.(interface{ DeviceType() string }); ok && id.DeviceType() == "cpu" {
		accel.Close()
		return nil, fmt.Errorf("%s resolved to a software CPU device; a GPU is required for device training", device)
	}
	return newDeviceLM(c, seed, accel), nil
}

type lmParam struct {
	name string
	w    *lmMatrix
	m, v []float32
}
type deviceLM struct {
	cfg     backend.FastTransformerConfig
	device  backend.MatMulAccelerator
	weights map[string]*lmMatrix
	params  []lmParam
	docs    []int32
	step    int
}

func newDeviceLM(c backend.FastTransformerConfig, seed int64, dev backend.MatMulAccelerator) *deviceLM {
	e := &deviceLM{cfg: c, device: dev, weights: make(map[string]*lmMatrix)}
	rng := rand.New(rand.NewSource(seed))
	add := func(name string, rows, cols int, norm bool) {
		w := lmZeros(rows, cols)
		for i := range w.x {
			if norm {
				w.x[i] = 1
			} else {
				w.x[i] = float32(.02 * rng.NormFloat64())
			}
		}
		e.weights[name] = w
		e.params = append(e.params, lmParam{name, w, make([]float32, len(w.x)), make([]float32, len(w.x))})
	}
	d := c.ModelDim
	kv := d / c.NumQHeads * c.NumKVHeads
	add("tok_embed", c.VocabSize, d, false)
	add("final_norm_w", 1, d, true)
	if !c.TieEmbeddings {
		add("lm_head", c.VocabSize, d, false)
	}
	for i := range c.NumLayers {
		p := fmt.Sprintf("layer.%d.", i)
		add(p+"norm1_w", 1, d, true)
		add(p+"norm2_w", 1, d, true)
		add(p+"wq", d, d, false)
		add(p+"wk", kv, d, false)
		add(p+"wv", kv, d, false)
		add(p+"wo", d, d, false)
		add(p+"wgate_up", 2*c.FFNDim, d, false)
		add(p+"wdown", d, c.FFNDim, false)
	}
	return e
}

func (e *deviceLM) Close()                           { e.device.Close() }
func (e *deviceLM) SetLearningRate(lr float32) error { e.cfg.LearningRate = lr; return nil }
func (e *deviceLM) SetDocIDs(ids []int32, b, s int) error {
	if len(ids) != b*s {
		return fmt.Errorf("invalid document ID count")
	}
	e.docs = append(e.docs[:0], ids...)
	return nil
}
func (e *deviceLM) ZeroGrads() error {
	for _, p := range e.params {
		clear(p.w.grad)
	}
	return nil
}
func (e *deviceLM) EvalLoss(x, y []int32, b, s int) (float32, int, error) {
	return e.batch(x, y, b, s, false)
}
func (e *deviceLM) AccumulateGradients(x, y []int32, b, s int) (float32, int, error) {
	return e.batch(x, y, b, s, true)
}

func (e *deviceLM) batch(tokens, targets []int32, b, s int, training bool) (float32, int, error) {
	c := e.cfg
	n := len(tokens)
	if b <= 0 || s <= 0 || n != b*s || len(targets) != n || (c.UseDocMask && len(e.docs) != n) {
		return 0, 0, fmt.Errorf("invalid training batch")
	}
	valid := 0
	for i, id := range tokens {
		if id < 0 || int(id) >= c.VocabSize {
			return 0, 0, fmt.Errorf("invalid input token %d", id)
		}
		y := targets[i]
		if y == -100 {
			continue
		}
		if y < 0 || int(y) >= c.VocabSize {
			return 0, 0, fmt.Errorf("invalid target %d", y)
		}
		valid++
	}
	if valid == 0 {
		return 0, 0, nil
	}
	t := lmTape{device: e.device, training: training, bindings: make(map[*lmMatrix]string)}
	defer func() {
		for _, name := range t.bindings {
			_ = e.device.UnbindMatrix(name)
		}
	}()
	embed := e.weights["tok_embed"]
	embedding := lmZeros(n, c.ModelDim)
	for i, id := range tokens {
		copy(embedding.x[i*c.ModelDim:(i+1)*c.ModelDim], embed.x[int(id)*c.ModelDim:])
	}
	t.record(func() {
		for i, id := range tokens {
			lmAccumulate(embed.grad[int(id)*c.ModelDim:], embedding.grad[i*c.ModelDim:(i+1)*c.ModelDim])
		}
	})
	hidden := embedding
	head := c.ModelDim / c.NumQHeads
	for i := range c.NumLayers {
		p := fmt.Sprintf("layer.%d.", i)
		z := t.norm(hidden, e.weights[p+"norm1_w"], c.NormEps)
		scale := float64(c.RoPEScale)
		if scale <= 0 {
			scale = 1
		}
		q := t.rotate(t.linear(z, e.weights[p+"wq"]), head, s, float64(c.RoPEBase), scale)
		k := t.rotate(t.linear(z, e.weights[p+"wk"]), head, s, float64(c.RoPEBase), scale)
		v := t.linear(z, e.weights[p+"wv"])
		a := t.attention(q, k, v, s, head, e.docs)
		hidden = t.add(hidden, t.linear(a, e.weights[p+"wo"]))
		z = t.norm(hidden, e.weights[p+"norm2_w"], c.NormEps)
		hidden = t.add(hidden, t.linear(t.swiglu(t.linear(z, e.weights[p+"wgate_up"])), e.weights[p+"wdown"]))
	}
	out := e.weights["lm_head"]
	if c.TieEmbeddings {
		out = embed
	}
	logits := t.linear(t.norm(hidden, e.weights["final_norm_w"], c.NormEps), out)
	if t.err != nil {
		return 0, 0, t.err
	}
	var loss float64
	for row, id := range targets {
		if id < 0 {
			continue
		}
		a := row * c.VocabSize
		values := logits.x[a : a+c.VocabSize]
		peak := slices.Max(values)
		var sum float64
		for _, x := range values {
			sum += math.Exp(float64(x) - float64(peak))
		}
		loss += math.Log(sum) + float64(peak) - float64(values[id])
		if training {
			for j, x := range values {
				logits.grad[a+j] = float32(math.Exp(float64(x)-float64(peak)) / sum / float64(valid))
			}
			logits.grad[a+int(id)] -= 1 / float32(valid)
		}
	}
	for i := len(t.backward) - 1; i >= 0 && t.err == nil; i-- {
		t.backward[i]()
	}
	return float32(loss / float64(valid)), valid, t.err
}

func (e *deviceLM) TrainStep(x, y []int32, b, s int) (backend.FastTransformerStepResult, error) {
	e.ZeroGrads()
	loss, n, err := e.AccumulateGradients(x, y, b, s)
	if err == nil && n > 0 {
		_, err = e.StepOptimizer(1)
	}
	return backend.FastTransformerStepResult{Loss: loss, Step: e.step}, err
}
func (e *deviceLM) StepOptimizer(scale float32) (int, error) {
	var ss float64
	for _, p := range e.params {
		for _, g := range p.w.grad {
			x := float64(g * scale)
			ss += x * x
		}
	}
	if math.IsNaN(ss) || math.IsInf(ss, 0) {
		return e.step, fmt.Errorf("nonfinite LM gradient")
	}
	c := e.cfg
	if c.MaxGradNorm > 0 && math.Sqrt(ss) > float64(c.MaxGradNorm) {
		scale *= float32(float64(c.MaxGradNorm) / math.Sqrt(ss))
	}
	e.step++
	bc1 := 1 - float32(math.Pow(float64(c.Beta1), float64(e.step)))
	bc2 := 1 - float32(math.Pow(float64(c.Beta2), float64(e.step)))
	for _, p := range e.params {
		for i, w := range p.w.x {
			g := p.w.grad[i] * scale
			p.m[i] = c.Beta1*p.m[i] + (1-c.Beta1)*g
			p.v[i] = c.Beta2*p.v[i] + (1-c.Beta2)*g*g
			p.w.x[i] = w - c.LearningRate*(p.m[i]/bc1/(float32(math.Sqrt(float64(p.v[i]/bc2)))+c.AdamEps)+c.WeightDecay*w)
		}
	}
	return e.step, nil
}
func (e *deviceLM) ExportWeightsF32() (map[string][]float32, error) {
	weights := make(map[string][]float32, len(e.params))
	for _, p := range e.params {
		weights[p.name] = slices.Clone(p.w.x)
	}
	return weights, nil
}
func (e *deviceLM) LoadWeightsF32(weights map[string][]float32) error {
	for _, p := range e.params {
		if len(weights[p.name]) != len(p.w.x) {
			return fmt.Errorf("invalid LM weight %s", p.name)
		}
	}
	for _, p := range e.params {
		copy(p.w.x, weights[p.name])
	}
	return nil
}

type lmDeviceCheckpoint struct {
	Version, Step, Heads, KVHeads int
	Weights, M, V                 map[string][]float32
}

func (e *deviceLM) ExportCheckpoint(path string) error {
	w, _ := e.ExportWeightsF32()
	ck := lmDeviceCheckpoint{1, e.step, e.cfg.NumQHeads, e.cfg.NumKVHeads, w, map[string][]float32{}, map[string][]float32{}}
	for _, p := range e.params {
		ck.M[p.name] = p.m
		ck.V[p.name] = p.v
	}
	f, err := os.CreateTemp(filepath.Dir(path), ".eos-lm-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	err = gob.NewEncoder(f).Encode(&ck)
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	return os.Rename(f.Name(), path)
}
func (e *deviceLM) LoadCheckpoint(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	var ck lmDeviceCheckpoint
	if err := gob.NewDecoder(f).Decode(&ck); err != nil {
		return fmt.Errorf("read portable LM checkpoint: %w", err)
	}
	if ck.Version != 1 || ck.Step < 0 || ck.Heads != e.cfg.NumQHeads || ck.KVHeads != e.cfg.NumKVHeads || len(ck.Weights) != len(e.params) {
		return fmt.Errorf("incompatible portable LM checkpoint")
	}
	for _, p := range e.params {
		if len(ck.M[p.name]) != len(p.m) || len(ck.V[p.name]) != len(p.v) {
			return fmt.Errorf("invalid optimizer state %s", p.name)
		}
	}
	if err := e.LoadWeightsF32(ck.Weights); err != nil {
		return err
	}
	for _, p := range e.params {
		copy(p.m, ck.M[p.name])
		copy(p.v, ck.V[p.name])
	}
	e.step = ck.Step
	return nil
}
