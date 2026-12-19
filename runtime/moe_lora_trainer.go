package eosruntime

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

// Holds LoRA training settings.
type MoELoRATrainConfig struct {
	Rank           int
	Steps          int
	BatchSize      int
	GradAccum      int
	SeqLen         int
	WarmupSteps    int
	SaveEvery      int
	LogEvery       int
	TrainLayers    []int
	Alpha          float32
	LR             float32
	MinLR          float32
	WeightDecay    float32
	GradClip       float32
	LambdaKL       float32
	Targets        []backend.MoENeedleTarget
	Seed           int64
	QuantOut       string
	SkipEval       bool
	CheckpointPath string
	ResumePath     string
	CorpusPath     string
	EvalPath       string
	OutPath        string
	NeedleID       string
	BaseModel      string
	Accelerator    backend.LoopedMoETrainAccelerator

	ShuffleEpochs       bool   // Sample each eligible row once per shuffled epoch.
	ShuffleParentSHA256 string // Required for a v1 parent and subsequent resumes of its shuffled run.
}

// Holds one training example.
type MoELoRATrainSample struct {
	PromptIDs []int
	TargetIDs []int
	LossMask  []uint8
	Weight    float32
	HasWeight bool
}

// effectiveWeight returns the per-sample RLVR/ReST-EM gradient weight.
// Unweighted samples (no explicit weight) default to 1; an explicit
// weight of 0 masks the sample out, and negative weights (e.g. GRPO
// advantages) negate its gradient.
func (s MoELoRATrainSample) effectiveWeight() float32 {
	if !s.HasWeight && s.Weight == 0 {
		return 1
	}
	return s.Weight
}

// Reports training outcome.
type MoELoRATrainReport struct {
	Steps                  int
	InitialLoss            float64
	FinalLoss              float64
	EvalLoss               float64
	ElapsedSeconds         float64
	TokensPerSec           float64 // All next-token positions, including masked prompts.
	SupervisedTokens       int64   // Loss-bearing positions in this invocation only.
	SupervisedTokensPerSec float64
	GradNorm               float64
	OutputPath             string
	CheckpointPath         string
}

var moeAllTargets = []backend.MoENeedleTarget{
	backend.MoETargetAttnQ, backend.MoETargetAttnK, backend.MoETargetAttnV,
	backend.MoETargetAttnGate, backend.MoETargetAttnOut, backend.MoETargetMLPParallel,
	backend.MoETargetRouter, backend.MoETargetRouterBias,
	backend.MoETargetCtrlAttn, backend.MoETargetCtrlK, backend.MoETargetCtrlV,
	backend.MoETargetCtrlMLP, backend.MoETargetVocabHead,
}

type moeRNG struct{ state uint64 }

func newMoeRNG(seed int64) *moeRNG {
	return &moeRNG{state: uint64(seed) ^ 0x9e3779b97f4a7c15 ^ 0xa5a5a5a55a5a5a5a}
}

func (r *moeRNG) next() uint64 {
	r.state += 0x9e3779b97f4a7c15
	z := r.state
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

func (r *moeRNG) intn(n int) int {
	if n <= 0 {
		return 0
	}
	return int(r.next() % uint64(n))
}

func (r *moeRNG) float64() float64 {
	return float64(r.next()>>11) * (1.0 / 9007199254740992.0)
}

func (r *moeRNG) norm() float64 {
	u1 := 1.0 - r.float64()
	u2 := r.float64()
	return math.Sqrt(-2*math.Log(u1)) * math.Cos(2*math.Pi*u2)
}

type loraParam struct {
	proj  backend.MoELoRAProjection
	dA    []float32
	dB    []float32
	dBias []float32
	mA    []float32
	vA    []float32
	mB    []float32
	vB    []float32
	mBias []float32
	vBias []float32
}

func moeParamKey(layer int, tgt backend.MoENeedleTarget) string {
	return fmt.Sprintf("%d|%s", layer, string(tgt))
}

func moeRouterOutDim(lw *loopedLayerWeights, cfg LoopedMoEConfig) int {
	n := len(lw.routerBias)
	if lw.router != nil && lw.router.Rows > n {
		n = lw.router.Rows
	}
	if n <= 0 {
		n = cfg.numExperts()
	}
	return n
}

func moeProjDims(dec *LoopedMoEDecoder, layer int, tgt backend.MoENeedleTarget) (int, int, bool) {
	if dec == nil {
		return 0, 0, false
	}
	hidden := dec.cfg.HiddenSize
	if tgt == backend.MoETargetVocabHead {
		v := dec.VocabSize()
		return hidden, v, v > 0 && hidden > 0
	}
	if layer < 0 || layer >= len(dec.layers) {
		return 0, 0, false
	}
	lw := &dec.layers[layer]
	switch tgt {
	case backend.MoETargetAttnQ, backend.MoETargetAttnGate:
		return hidden, lw.heads * lw.headDim, lw.heads*lw.headDim > 0
	case backend.MoETargetAttnK, backend.MoETargetAttnV:
		return hidden, lw.kvHeads * lw.headDim, lw.kvHeads*lw.headDim > 0
	case backend.MoETargetAttnOut:
		return lw.heads * lw.headDim, hidden, lw.heads*lw.headDim > 0
	case backend.MoETargetMLPParallel, backend.MoETargetCtrlAttn, backend.MoETargetCtrlK, backend.MoETargetCtrlV, backend.MoETargetCtrlMLP:
		return hidden, hidden, hidden > 0
	case backend.MoETargetRouter, backend.MoETargetRouterBias:
		n := moeRouterOutDim(lw, dec.cfg)
		return hidden, n, n > 0
	}
	return 0, 0, false
}

func moeIsCtrlTarget(tgt backend.MoENeedleTarget) bool {
	switch tgt {
	case backend.MoETargetCtrlAttn, backend.MoETargetCtrlK, backend.MoETargetCtrlV, backend.MoETargetCtrlMLP:
		return true
	}
	return false
}

func newMoELoRAParams(dec *LoopedMoEDecoder, cfg MoELoRATrainConfig, rng *moeRNG) ([]*loraParam, error) {
	if dec == nil {
		return nil, fmt.Errorf("nil decoder")
	}
	layers := cfg.TrainLayers
	if len(layers) == 0 {
		for l := 0; l < len(dec.layers); l++ {
			layers = append(layers, l)
		}
	}
	seenLayer := map[int]bool{}
	uniqLayers := layers[:0]
	// copy first to avoid mutating caller slice backing surprises
	cp := append([]int(nil), layers...)
	uniqLayers = cp[:0]
	for _, l := range cp {
		if l < 0 || l >= len(dec.layers) {
			return nil, fmt.Errorf("train layer %d out of range", l)
		}
		if !seenLayer[l] {
			seenLayer[l] = true
			uniqLayers = append(uniqLayers, l)
		}
	}
	layers = uniqLayers
	requested := map[backend.MoENeedleTarget]bool{}
	if len(cfg.Targets) == 0 {
		for _, t := range moeAllTargets {
			requested[t] = true
		}
	} else {
		for _, t := range cfg.Targets {
			if !backend.ValidMoENeedleTarget(t) {
				return nil, fmt.Errorf("invalid LoRA target %q", string(t))
			}
			requested[t] = true
		}
	}
	rank := cfg.Rank
	if rank <= 0 {
		rank = 8
	}
	alpha := cfg.Alpha
	if alpha <= 0 {
		alpha = float32(rank)
	}
	scale := alpha / float32(rank)
	makeOne := func(layer int, tgt backend.MoENeedleTarget) (*loraParam, error) {
		inDim, outDim, ok := moeProjDims(dec, layer, tgt)
		if !ok {
			return nil, fmt.Errorf("projection %s layer %d has invalid dims", string(tgt), layer)
		}
		if tgt == backend.MoETargetRouterBias {
			// Bias-only projection: no low-rank A/B, the trainable
			// parameter is BiasDelta (see moe_needle_v3 "bias" dtype).
			// outDim here is moeRouterOutDim for this layer.
			return &loraParam{
				proj: backend.MoELoRAProjection{
					Layer: layer, Target: tgt, OutDim: outDim,
					Rank: 0, Scale: 0, DType: "bias",
					BiasDelta: make([]float32, outDim),
				},
				dBias: make([]float32, outDim),
				mBias: make([]float32, outDim),
				vBias: make([]float32, outDim),
			}, nil
		}
		a := make([]float32, rank*inDim)
		std := 1.0 / math.Sqrt(float64(inDim))
		for i := range a {
			a[i] = float32(rng.norm() * std)
		}
		b := make([]float32, outDim*rank)
		p := &loraParam{
			proj: backend.MoELoRAProjection{
				Layer: layer, Target: tgt, InDim: inDim, OutDim: outDim,
				Rank: rank, Scale: scale, DType: "f32", AF32: a, BF32: b,
			},
			dA: make([]float32, len(a)), dB: make([]float32, len(b)),
			mA: make([]float32, len(a)), vA: make([]float32, len(a)),
			mB: make([]float32, len(b)), vB: make([]float32, len(b)),
		}
		return p, nil
	}
	var params []*loraParam
	loopLayers := map[int]bool{}
	if dec.cfg.loopPasses() > 1 {
		for l := dec.cfg.loopStart(); l < dec.cfg.loopEnd() && l < len(dec.layers); l++ {
			if l >= 0 {
				loopLayers[l] = true
			}
		}
	}
	for _, layer := range layers {
		for _, tgt := range moeAllTargets {
			if tgt == backend.MoETargetVocabHead {
				continue
			}
			if !requested[tgt] {
				continue
			}
			if moeIsCtrlTarget(tgt) && !loopLayers[layer] {
				continue
			}
			p, err := makeOne(layer, tgt)
			if err != nil {
				return nil, err
			}
			params = append(params, p)
		}
	}
	if requested[backend.MoETargetVocabHead] {
		p, err := makeOne(-1, backend.MoETargetVocabHead)
		if err != nil {
			return nil, err
		}
		params = append(params, p)
	}
	if len(params) == 0 {
		return nil, fmt.Errorf("no LoRA projections selected")
	}
	return params, nil
}

const maxMoEBaseCacheEntries = 32

type moeTrainer struct {
	dec       *LoopedMoEDecoder
	tok       *HFBPETokenizer
	cfg       MoELoRATrainConfig
	params    []*loraParam
	byKey     map[string]*loraParam
	rng       *moeRNG
	baseCache map[string][][]float32
	baseOrder []string
	// Each token finishes its backward pass before the next loss. The
	// vocabulary-sized derivatives never need to live in a token trace.
	logitGrad, softcapGrad []float32
}

func newMoELoRATrainer(dec *LoopedMoEDecoder, tok *HFBPETokenizer, cfg MoELoRATrainConfig, rng *moeRNG) (*moeTrainer, error) {
	if rng == nil {
		rng = newMoeRNG(cfg.Seed)
	}
	params, err := newMoELoRAParams(dec, cfg, rng)
	if err != nil {
		return nil, err
	}
	t := &moeTrainer{
		dec: dec, tok: tok, cfg: cfg, params: params,
		byKey: make(map[string]*loraParam, len(params)), rng: rng,
		baseCache: map[string][][]float32{},
	}
	for _, p := range params {
		t.byKey[moeParamKey(p.proj.Layer, p.proj.Target)] = p
	}
	return t, nil
}

func (t *moeTrainer) paramFor(layer int, tgt backend.MoENeedleTarget) *loraParam {
	if t == nil || t.byKey == nil {
		return nil
	}
	return t.byKey[moeParamKey(layer, tgt)]
}

func (t *moeTrainer) backwardLogicalPlan() (int, bool) {
	if t == nil || t.dec == nil {
		return 0, false
	}
	cfg := t.dec.cfg
	loopStart := cfg.loopStart()
	loopEnd := cfg.loopEnd()
	numLayers := len(t.dec.layers)
	if numLayers == 0 {
		return 0, false
	}
	if loopStart < 0 {
		loopStart = 0
	}
	if loopStart > numLayers {
		loopStart = numLayers
	}
	if loopEnd < loopStart {
		loopEnd = loopStart
	}
	if loopEnd > numLayers {
		loopEnd = numLayers
	}
	loopPasses := cfg.LoopPasses
	if loopEnd <= loopStart {
		loopPasses = 0
	} else if loopPasses <= 0 {
		loopPasses = 1
	}
	trained := make(map[int]bool)
	for _, p := range t.params {
		if p == nil || p.proj.Target == backend.MoETargetVocabHead {
			continue
		}
		trained[p.proj.Layer] = true
	}
	if len(trained) == 0 {
		for _, p := range t.byKey {
			if p != nil && p.proj.Target != backend.MoETargetVocabHead {
				trained[p.proj.Layer] = true
			}
		}
	}
	logical := make([]int, 0, numLayers+loopPasses*(loopEnd-loopStart))
	for layer := 0; layer < loopStart; layer++ {
		logical = append(logical, layer)
	}
	for pass := 0; pass < loopPasses; pass++ {
		for layer := loopStart; layer < loopEnd; layer++ {
			logical = append(logical, layer)
		}
	}
	for layer := loopEnd; layer < numLayers; layer++ {
		logical = append(logical, layer)
	}
	totalLogical := len(logical)
	minLogical := totalLogical
	for idx, layer := range logical {
		if trained[layer] {
			minLogical = idx
			break
		}
	}
	captureAttn := false
	if minLogical < totalLogical {
		if minLogical < totalLogical-1 {
			captureAttn = true
		} else {
			last := logical[totalLogical-1]
			attnTargets := []backend.MoENeedleTarget{
				backend.MoETargetAttnQ, backend.MoETargetAttnK, backend.MoETargetAttnV,
				backend.MoETargetAttnGate, backend.MoETargetAttnOut,
				backend.MoETargetCtrlAttn, backend.MoETargetCtrlK, backend.MoETargetCtrlV, backend.MoETargetCtrlMLP,
			}
			for _, tgt := range attnTargets {
				if t.paramFor(last, tgt) != nil {
					captureAttn = true
					break
				}
			}
		}
	}
	return minLogical, captureAttn
}

func (t *moeTrainer) buildNeedle() *MoENeedleV3 {
	id := strings.TrimSpace(t.cfg.NeedleID)
	if id == "" {
		id = "moe-lora"
	}
	alpha := t.cfg.Alpha
	if alpha <= 0 && t.cfg.Rank > 0 {
		alpha = float32(t.cfg.Rank)
	}
	if alpha <= 0 && len(t.params) > 0 {
		for _, p := range t.params {
			if p.proj.Rank > 0 {
				alpha = float32(p.proj.Rank)
				break
			}
		}
	}
	rank := t.cfg.Rank
	if rank <= 0 && len(t.params) > 0 {
		for _, p := range t.params {
			if p.proj.Rank > 0 {
				rank = p.proj.Rank
				break
			}
		}
	}
	targetSeen := map[string]bool{}
	var targets []string
	projs := make([]backend.MoELoRAProjection, 0, len(t.params))
	for _, p := range t.params {
		cp := p.proj
		cp.AF32 = append([]float32(nil), p.proj.AF32...)
		cp.BF32 = append([]float32(nil), p.proj.BF32...)
		cp.ABF16 = nil
		cp.BBF16 = nil
		cp.BiasDelta = append([]float32(nil), p.proj.BiasDelta...)
		cp.DType = "f32"
		if cp.Rank <= 0 && len(cp.BiasDelta) > 0 {
			cp.DType = "bias"
		}
		projs = append(projs, cp)
		ts := string(cp.Target)
		if !targetSeen[ts] {
			targetSeen[ts] = true
			targets = append(targets, ts)
		}
	}
	spec := MoENeedleV3Spec{
		FormatVersion:  int(moENeedleV3Version),
		InferenceClass: InferenceClassLoopedHybridMoE,
		BaseModel:      t.cfg.BaseModel,
		GeometryHash:   ComputeLoopedGeometryHash(t.dec.cfg),
		OperatorABI:    loopedMoELoRAOperatorABI,
		QuantFormat:    "f32",
		Rank:           rank,
		Alpha:          alpha,
	}
	spec.ID = id
	spec.Name = id
	spec.BaseModel = t.cfg.BaseModel
	spec.BaseGeometryHash = spec.GeometryHash
	spec.Rank = rank
	spec.Alpha = alpha
	spec.Targets = targets
	return &MoENeedleV3{
		Spec: spec,
		Weights: backend.MoELoRAWeights{
			AdapterID:      id,
			InferenceClass: string(InferenceClassLoopedHybridMoE),
			Projections:    projs,
		},
	}
}

func (t *moeTrainer) attachNeedle() error {
	return t.dec.AttachNeedle(t.buildNeedle())
}

func (t *moeTrainer) zeroGrads() {
	for _, p := range t.params {
		clear(p.dA)
		clear(p.dB)
		clear(p.dBias)
	}
}

// The epoch and cursor follow from the optimizer step and samples per step.
// Rebuild only the current permutation when resuming, even in mid-epoch.
type moeEpochSampler struct {
	seed, startStep int64
	parent          []byte
	fingerprint     []byte
	order           []int
	epoch           uint64
}

func newMoEEpochSampler(cfg MoELoRATrainConfig, corpus []MoELoRATrainSample, model LoopedMoEConfig) (*moeEpochSampler, error) {
	if cfg.ShuffleParentSHA256 != "" && (!cfg.ShuffleEpochs || strings.TrimSpace(cfg.ResumePath) == "") {
		return nil, fmt.Errorf("--shuffle-parent-sha256 requires --shuffle-epochs and --resume")
	}
	if !cfg.ShuffleEpochs {
		return nil, nil
	}
	parent, err := hex.DecodeString(cfg.ShuffleParentSHA256)
	if err != nil || (len(parent) != 0 && len(parent) != sha256.Size) {
		return nil, fmt.Errorf("--shuffle-parent-sha256 must be a 64-digit SHA-256 hex digest")
	}
	// Bind the order to the effective tokenized rows, including masks and
	// weights. Hash one row at a time to avoid another copy of the corpus.
	h := sha256.New()
	enc := json.NewEncoder(h)
	if err := enc.Encode([]any{cfg.BatchSize, cfg.GradAccum, cfg.BaseModel, ComputeLoopedGeometryHash(model), parent}); err != nil {
		return nil, err
	}
	for i := range corpus {
		if err := enc.Encode(&corpus[i]); err != nil {
			return nil, err
		}
	}
	return &moeEpochSampler{
		seed: cfg.Seed, parent: parent, fingerprint: h.Sum(nil),
		order: make([]int, len(corpus)), epoch: math.MaxUint64,
	}, nil
}

func (s *moeEpochSampler) index(draw uint64) int {
	n := uint64(len(s.order))
	epoch := draw / n
	if epoch != s.epoch {
		s.epoch = epoch
		for i := range s.order {
			s.order[i] = i
		}
		// Use a separate deterministic RNG stream for every Fisher-Yates shuffle.
		stream := newMoeRNG(s.seed)
		stream.state += epoch * 0x9e3779b97f4a7c15
		r := moeRNG{state: stream.next()}
		for i := len(s.order) - 1; i > 0; i-- {
			j := r.intn(i + 1)
			s.order[i], s.order[j] = s.order[j], s.order[i]
		}
	}
	return s.order[draw%n]
}

const moeCkptMagic = "EOSCKPT1"

func saveMoELoRACheckpoint(path string, params []*loraParam, step int64, rngState uint64) error {
	return saveMoELoRASamplerCheckpoint(path, params, step, rngState, nil)
}

func saveMoELoRASamplerCheckpoint(path string, params []*loraParam, step int64, rngState uint64, sampler *moeEpochSampler) error {
	if strings.TrimSpace(path) == "" {
		return fmt.Errorf("checkpoint path is required")
	}
	var buf []byte
	buf = append(buf, moeCkptMagic...)
	version := uint32(1)
	if sampler != nil {
		version = 2 // Older readers must reject a shuffled checkpoint.
	}
	buf = v3AppendU32(buf, version)
	buf = v3AppendU64(buf, uint64(step))
	buf = v3AppendU64(buf, rngState)
	if sampler != nil {
		buf = v3AppendU64(buf, uint64(sampler.startStep))
		buf = v3AppendU64(buf, uint64(sampler.seed))
		buf = append(buf, sampler.fingerprint...)
	}
	buf = v3AppendU32(buf, uint32(len(params)))
	for _, p := range params {
		var tmp [4]byte
		binary.LittleEndian.PutUint32(tmp[:], uint32(int32(p.proj.Layer)))
		buf = append(buf, tmp[:]...)
		tgt := string(p.proj.Target)
		buf = append(buf, byte(len(tgt)))
		buf = append(buf, tgt...)
		putI := func(v int32) {
			var b [4]byte
			binary.LittleEndian.PutUint32(b[:], uint32(v))
			buf = append(buf, b[:]...)
		}
		putI(int32(p.proj.Rank))
		putI(int32(p.proj.InDim))
		putI(int32(p.proj.OutDim))
		putI(int32(math.Float32bits(p.proj.Scale)))
		putSlice := func(vals []float32) {
			buf = v3AppendU32(buf, uint32(len(vals)))
			buf = v3AppendF32(buf, vals)
		}
		putSlice(p.proj.AF32)
		putSlice(p.proj.BF32)
		putSlice(p.proj.BiasDelta)
		putSlice(p.mA)
		putSlice(p.vA)
		putSlice(p.mB)
		putSlice(p.vB)
		putSlice(p.mBias)
		putSlice(p.vBias)
	}
	dir := filepath.Dir(path)
	if dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("create checkpoint dir: %w", err)
		}
	}
	tmp, err := os.CreateTemp(dir, ".eosckpt-*.tmp")
	if err != nil {
		return fmt.Errorf("create checkpoint temp: %w", err)
	}
	tmpName := tmp.Name()
	ok := false
	defer func() {
		if !ok {
			_ = os.Remove(tmpName)
		}
	}()
	if _, err := tmp.Write(buf); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpName, path); err != nil {
		return err
	}
	ok = true
	return nil
}

type moeCkptReader struct {
	data []byte
	off  int
	err  error
}

func (r *moeCkptReader) bytes(n int) []byte {
	if r.err != nil {
		return nil
	}
	if n < 0 || r.off+n > len(r.data) {
		r.err = fmt.Errorf("checkpoint truncated")
		return nil
	}
	b := r.data[r.off : r.off+n]
	r.off += n
	return b
}

func (r *moeCkptReader) u32() uint32 {
	b := r.bytes(4)
	if b == nil {
		return 0
	}
	return binary.LittleEndian.Uint32(b)
}

func (r *moeCkptReader) u64() uint64 {
	b := r.bytes(8)
	if b == nil {
		return 0
	}
	return binary.LittleEndian.Uint64(b)
}

func (r *moeCkptReader) f32slice() []float32 {
	n := int(r.u32())
	if r.err != nil {
		return nil
	}
	if n < 0 || n > 1<<28 {
		r.err = fmt.Errorf("checkpoint slice length %d invalid", n)
		return nil
	}
	b := r.bytes(4 * n)
	if b == nil {
		return nil
	}
	out := make([]float32, n)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return out
}

func loadMoELoRACheckpoint(path string, params []*loraParam, byKey map[string]*loraParam) (int64, uint64, error) {
	return loadMoELoRASamplerCheckpoint(path, params, byKey, nil)
}

func loadMoELoRASamplerCheckpoint(path string, params []*loraParam, byKey map[string]*loraParam, sampler *moeEpochSampler) (int64, uint64, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return 0, 0, fmt.Errorf("read checkpoint: %w", err)
	}
	r := &moeCkptReader{data: data}
	magic := r.bytes(8)
	if r.err == nil && string(magic) != moeCkptMagic {
		r.err = fmt.Errorf("checkpoint magic mismatch")
	}
	version := r.u32()
	step := int64(r.u64())
	rngState := r.u64()
	if r.err != nil {
		return 0, 0, r.err
	}
	switch version {
	case 1:
		if sampler != nil {
			digest := sha256.Sum256(data)
			if !bytes.Equal(sampler.parent, digest[:]) {
				return 0, 0, fmt.Errorf("starting shuffled epochs from v1 requires a matching --shuffle-parent-sha256")
			}
			sampler.startStep = step
		}
	case 2:
		if sampler == nil {
			return 0, 0, fmt.Errorf("shuffled checkpoint requires --shuffle-epochs")
		}
		sampler.startStep = int64(r.u64())
		seed := int64(r.u64())
		fingerprint := r.bytes(sha256.Size)
		if r.err != nil {
			return 0, 0, r.err
		}
		if sampler.startStep < 0 || sampler.startStep > step || seed != sampler.seed || !bytes.Equal(fingerprint, sampler.fingerprint) {
			return 0, 0, fmt.Errorf("shuffled checkpoint mismatch: check start step, seed, corpus, batch size, gradient accumulation, base model and parent digest")
		}
	default:
		return 0, 0, fmt.Errorf("checkpoint version unsupported")
	}
	n := int(r.u32())
	if r.err != nil {
		return 0, 0, r.err
	}
	if n != len(params) {
		return 0, 0, fmt.Errorf("checkpoint projection count %d, want %d", n, len(params))
	}
	for i := 0; i < n; i++ {
		layer := int(int32(r.u32()))
		lb := r.bytes(1)
		if r.err != nil {
			return 0, 0, r.err
		}
		tlen := int(lb[0])
		tb := r.bytes(tlen)
		if r.err != nil {
			return 0, 0, r.err
		}
		tgt := backend.MoENeedleTarget(string(tb))
		rank := int(int32(r.u32()))
		inDim := int(int32(r.u32()))
		outDim := int(int32(r.u32()))
		scaleBits := r.u32()
		a := r.f32slice()
		b := r.f32slice()
		bias := r.f32slice()
		ma := r.f32slice()
		va := r.f32slice()
		mb := r.f32slice()
		vb := r.f32slice()
		mbias := r.f32slice()
		vbias := r.f32slice()
		if r.err != nil {
			return 0, 0, r.err
		}
		p := byKey[moeParamKey(layer, tgt)]
		if p == nil {
			return 0, 0, fmt.Errorf("checkpoint projection %s layer %d not in config", string(tgt), layer)
		}
		if p.proj.Rank != rank || p.proj.InDim != inDim || p.proj.OutDim != outDim {
			return 0, 0, fmt.Errorf("checkpoint projection %s layer %d dims mismatch", string(tgt), layer)
		}
		if len(a) != len(p.proj.AF32) || len(b) != len(p.proj.BF32) {
			return 0, 0, fmt.Errorf("checkpoint projection %s layer %d payload mismatch", string(tgt), layer)
		}
		copy(p.proj.AF32, a)
		copy(p.proj.BF32, b)
		p.proj.BiasDelta = append([]float32(nil), bias...)
		p.proj.Scale = math.Float32frombits(scaleBits)
		if p.proj.Target == backend.MoETargetRouterBias && p.proj.Rank == 0 && len(p.proj.BiasDelta) > 0 {
			// Keep bias-only grad/optimizer state aligned with BiasDelta
			// so a resumed run continues updating it (and checkpoint
			// round-trips preserve it cleanly).
			if len(p.dBias) != len(p.proj.BiasDelta) {
				p.dBias = moeZeroF32(len(p.proj.BiasDelta))
			}
			if len(p.mBias) != len(p.proj.BiasDelta) {
				p.mBias = moeZeroF32(len(p.proj.BiasDelta))
			}
			if len(p.vBias) != len(p.proj.BiasDelta) {
				p.vBias = moeZeroF32(len(p.proj.BiasDelta))
			}
		}
		if len(ma) == len(p.mA) {
			copy(p.mA, ma)
		}
		if len(va) == len(p.vA) {
			copy(p.vA, va)
		}
		if len(mb) == len(p.mB) {
			copy(p.mB, mb)
		}
		if len(vb) == len(p.vB) {
			copy(p.vB, vb)
		}
		if len(mbias) == len(p.mBias) {
			copy(p.mBias, mbias)
		}
		if len(vbias) == len(p.vBias) {
			copy(p.vBias, vbias)
		}
	}
	if r.err != nil {
		return 0, 0, r.err
	}
	return step, rngState, nil
}

func moeSampleSequence(s MoELoRATrainSample) []int {
	seq := make([]int, 0, len(s.PromptIDs)+len(s.TargetIDs))
	seq = append(seq, s.PromptIDs...)
	seq = append(seq, s.TargetIDs...)
	return seq
}

func moeSampleValidCount(s MoELoRATrainSample) int {
	seqLen := len(s.PromptIDs) + len(s.TargetIDs)
	n := 0
	for t := 0; t < len(s.LossMask) && t < seqLen-1; t++ {
		if s.LossMask[t] != 0 {
			n++
		}
	}
	return n
}

func moeBuildSample(prompt, target []int, mask []uint8) MoELoRATrainSample {
	seqLen := len(prompt) + len(target)
	if len(mask) < seqLen {
		grown := make([]uint8, seqLen)
		copy(grown, mask)
		mask = grown
	}
	mask = append([]uint8(nil), mask[:seqLen]...)
	if seqLen > 0 {
		mask[seqLen-1] = 0
	}
	return MoELoRATrainSample{
		PromptIDs: append([]int(nil), prompt...),
		TargetIDs: append([]int(nil), target...),
		LossMask:  mask,
	}
}

func moeBoundaryMask(seqLen, promptLen int) []uint8 {
	mask := make([]uint8, seqLen)
	start := promptLen - 1
	if start < 0 {
		start = 0
	}
	for t := start; t < seqLen-1; t++ {
		mask[t] = 1
	}
	return mask
}

func moeEncodeText(tok *HFBPETokenizer, text string) ([]int, error) {
	if tok == nil {
		return nil, fmt.Errorf("tokenizer required for text corpus")
	}
	ids32 := tok.Encode(text)
	out := make([]int, 0, len(ids32))
	for _, id := range ids32 {
		if id < 0 {
			return nil, fmt.Errorf("tokenizer produced negative id")
		}
		out = append(out, int(id))
	}
	return out, nil
}

func moeParseIDArray(raw json.RawMessage) ([]int, error) {
	var ints []int
	if err := json.Unmarshal(raw, &ints); err == nil {
		return ints, nil
	}
	var floats []float64
	if err := json.Unmarshal(raw, &floats); err == nil {
		out := make([]int, len(floats))
		for i, f := range floats {
			out[i] = int(f)
		}
		return out, nil
	}
	return nil, fmt.Errorf("invalid token id array")
}

func moeRawIDsOrText(raw json.RawMessage, tok *HFBPETokenizer) ([]int, error) {
	trimmed := strings.TrimSpace(string(raw))
	if strings.HasPrefix(trimmed, "[") {
		return moeParseIDArray(raw)
	}
	var s string
	if err := json.Unmarshal(raw, &s); err != nil {
		return nil, fmt.Errorf("expected string or id array")
	}
	return moeEncodeText(tok, s)
}

type moeMsg struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

func moeMessageText(raw json.RawMessage) (string, error) {
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s, nil
	}
	var parts []struct {
		Text string `json:"text"`
	}
	if err := json.Unmarshal(raw, &parts); err == nil {
		var b strings.Builder
		for _, p := range parts {
			b.WriteString(p.Text)
		}
		return b.String(), nil
	}
	var obj struct {
		Text string `json:"text"`
	}
	if err := json.Unmarshal(raw, &obj); err == nil && obj.Text != "" {
		return obj.Text, nil
	}
	return "", fmt.Errorf("unsupported message content")
}

// moeSampleWeight extracts an optional per-sample RLVR/ReST-EM weight
// from a corpus object: "weight" wins, falling back to "advantage"
// and then "reward". Absent (or null) fields yield HasWeight=false.
func moeSampleWeight(obj map[string]json.RawMessage) (float32, bool, error) {
	for _, k := range []string{"weight", "advantage", "reward"} {
		raw, ok := obj[k]
		if !ok {
			continue
		}
		trimmed := strings.TrimSpace(string(raw))
		if trimmed == "" || trimmed == "null" {
			continue
		}
		var f float64
		if err := json.Unmarshal(raw, &f); err != nil {
			var f32 float32
			if err2 := json.Unmarshal(raw, &f32); err2 != nil {
				return 0, false, fmt.Errorf("parse %s: %w", k, err)
			}
			f = float64(f32)
		}
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return 0, false, fmt.Errorf("parse %s: non-finite weight %v", k, f)
		}
		return float32(f), true, nil
	}
	return 0, false, nil
}

func moeParseCorpusObject(obj map[string]json.RawMessage, tok *HFBPETokenizer) (MoELoRATrainSample, bool, error) {
	get := func(keys ...string) (json.RawMessage, bool) {
		for _, k := range keys {
			if v, ok := obj[k]; ok {
				return v, true
			}
		}
		return nil, false
	}
	sampleWeight, sampleHasWeight, werr := moeSampleWeight(obj)
	if werr != nil {
		return MoELoRATrainSample{}, false, werr
	}
	withWeight := func(s MoELoRATrainSample) MoELoRATrainSample {
		s.Weight = sampleWeight
		s.HasWeight = sampleHasWeight
		return s
	}
	if raw, ok := get("messages"); ok {
		var msgs []moeMsg
		if err := json.Unmarshal(raw, &msgs); err != nil {
			return MoELoRATrainSample{}, false, fmt.Errorf("parse messages: %w", err)
		}
		if len(msgs) == 0 {
			return MoELoRATrainSample{}, false, nil
		}
		texts := make([]string, len(msgs))
		roles := make([]string, len(msgs))
		for i, m := range msgs {
			txt, err := moeMessageText(m.Content)
			if err != nil {
				return MoELoRATrainSample{}, false, err
			}
			texts[i] = txt
			roles[i] = strings.ToLower(m.Role)
		}
		last := -1
		for i := len(msgs) - 1; i >= 0; i-- {
			if roles[i] == "assistant" {
				last = i
				break
			}
		}
		var promptMsgs []int
		var completionIdx int
		if last >= 0 {
			completionIdx = last
			for i := 0; i < last; i++ {
				promptMsgs = append(promptMsgs, i)
			}
		} else if len(msgs) >= 2 {
			completionIdx = len(msgs) - 1
			for i := 0; i < completionIdx; i++ {
				promptMsgs = append(promptMsgs, i)
			}
		} else {
			completionIdx = 0
		}
		var promptIDs []int
		for _, i := range promptMsgs {
			chunk, err := moeEncodeText(tok, roles[i]+":"+texts[i]+"\n")
			if err != nil {
				return MoELoRATrainSample{}, false, err
			}
			promptIDs = append(promptIDs, chunk...)
		}
		targetIDs, err := moeEncodeText(tok, texts[completionIdx])
		if err != nil {
			return MoELoRATrainSample{}, false, err
		}
		seqLen := len(promptIDs) + len(targetIDs)
		return withWeight(moeBuildSample(promptIDs, targetIDs, moeBoundaryMask(seqLen, len(promptIDs)))), true, nil
	}
	if raw, ok := get("prefix"); ok {
		pfx, err := moeRawIDsOrText(raw, tok)
		if err != nil {
			return MoELoRATrainSample{}, false, err
		}
		var mid, sfx []int
		if r2, ok2 := get("middle"); ok2 {
			mid, err = moeRawIDsOrText(r2, tok)
			if err != nil {
				return MoELoRATrainSample{}, false, err
			}
		}
		if r3, ok3 := get("suffix"); ok3 {
			sfx, err = moeRawIDsOrText(r3, tok)
			if err != nil {
				return MoELoRATrainSample{}, false, err
			}
		}
		seq := append(append(append([]int(nil), pfx...), mid...), sfx...)
		mask := make([]uint8, len(seq))
		for t := 0; t < len(seq)-1; t++ {
			if t+1 >= len(pfx) && t+1 < len(pfx)+len(mid) {
				mask[t] = 1
			}
		}
		target := append(append([]int(nil), mid...), sfx...)
		return withWeight(moeBuildSample(pfx, target, mask)), true, nil
	}
	if rawPrompt, hasPrompt := get("prompt", "prompt_ids", "input", "instruction"); hasPrompt {
		promptIDs, err := moeRawIDsOrText(rawPrompt, tok)
		if err != nil {
			return MoELoRATrainSample{}, false, err
		}
		// Prefer explicit id fields for the completion side.
		var targetIDs []int
		found := false
		for _, k := range []string{"completion_ids", "target_ids", "completion", "output", "response", "answer"} {
			if r2, ok2 := obj[k]; ok2 {
				targetIDs, err = moeRawIDsOrText(r2, tok)
				if err != nil {
					return MoELoRATrainSample{}, false, err
				}
				found = true
				break
			}
		}
		if !found {
			return MoELoRATrainSample{}, false, nil
		}
		seqLen := len(promptIDs) + len(targetIDs)
		return withWeight(moeBuildSample(promptIDs, targetIDs, moeBoundaryMask(seqLen, len(promptIDs)))), true, nil
	}
	if raw, ok := get("input_ids", "tokens", "ids", "token_ids"); ok {
		ids, err := moeParseIDArray(raw)
		if err != nil {
			return MoELoRATrainSample{}, false, err
		}
		mask := make([]uint8, len(ids))
		for t := 0; t < len(ids)-1; t++ {
			mask[t] = 1
		}
		return withWeight(moeBuildSample(nil, ids, mask)), true, nil
	}
	if raw, ok := get("text", "content"); ok {
		ids, err := moeRawIDsOrText(raw, tok)
		if err != nil {
			return MoELoRATrainSample{}, false, err
		}
		mask := make([]uint8, len(ids))
		for t := 0; t < len(ids)-1; t++ {
			mask[t] = 1
		}
		return withWeight(moeBuildSample(nil, ids, mask)), true, nil
	}
	return MoELoRATrainSample{}, false, fmt.Errorf("unrecognized corpus record")
}

func moeParseCorpusLine(line string, tok *HFBPETokenizer) (MoELoRATrainSample, bool, error) {
	trimmed := strings.TrimSpace(line)
	if trimmed == "" {
		return MoELoRATrainSample{}, false, nil
	}
	if strings.HasPrefix(trimmed, "{") {
		var obj map[string]json.RawMessage
		if err := json.Unmarshal([]byte(trimmed), &obj); err == nil {
			return moeParseCorpusObject(obj, tok)
		}
	}
	var s string
	if err := json.Unmarshal([]byte(trimmed), &s); err == nil {
		ids, err := moeEncodeText(tok, s)
		if err != nil {
			return MoELoRATrainSample{}, false, err
		}
		mask := make([]uint8, len(ids))
		for t := 0; t < len(ids)-1; t++ {
			mask[t] = 1
		}
		return moeBuildSample(nil, ids, mask), true, nil
	}
	ids, err := moeEncodeText(tok, trimmed)
	if err != nil {
		return MoELoRATrainSample{}, false, err
	}
	mask := make([]uint8, len(ids))
	for t := 0; t < len(ids)-1; t++ {
		mask[t] = 1
	}
	return moeBuildSample(nil, ids, mask), true, nil
}

// Loads corpus samples.
func LoadMoELoRACorpus(path string, tok *HFBPETokenizer, maxSeq int) ([]MoELoRATrainSample, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read corpus: %w", err)
	}
	var samples []MoELoRATrainSample
	lines := strings.Split(string(data), "\n")
	for i, line := range lines {
		sample, ok, err := moeParseCorpusLine(line, tok)
		if err != nil {
			return nil, fmt.Errorf("corpus line %d: %w", i+1, err)
		}
		if !ok {
			continue
		}
		if maxSeq > 0 {
			seq := moeSampleSequence(sample)
			if len(seq) > maxSeq {
				promptLen := len(sample.PromptIDs)
				if promptLen > maxSeq {
					promptLen = maxSeq
				}
				seq = seq[:maxSeq]
				mask := append([]uint8(nil), sample.LossMask[:len(seq)]...)
				w, hasW := sample.Weight, sample.HasWeight
				sample = moeBuildSample(seq[:promptLen], seq[promptLen:], mask)
				sample.Weight, sample.HasWeight = w, hasW
			}
		}
		seqLen := len(sample.PromptIDs) + len(sample.TargetIDs)
		if seqLen < 2 || moeSampleValidCount(sample) == 0 {
			continue
		}
		bad := false
		for _, id := range moeSampleSequence(sample) {
			if id < 0 {
				bad = true
				break
			}
		}
		if bad {
			continue
		}
		samples = append(samples, sample)
	}
	if len(samples) == 0 {
		return nil, fmt.Errorf("corpus %s contains no valid samples", path)
	}
	return samples, nil
}

func moeZeroF32(n int) []float32 {
	if n < 0 {
		n = 0
	}
	return make([]float32, n)
}

func moeCloneF32(v []float32) []float32 {
	return append([]float32(nil), v...)
}

func moeAddInto(dst, src []float32) {
	for i := range dst {
		if i < len(src) {
			dst[i] += src[i]
		}
	}
}

func moeRMSNormBackward(dy, x, w []float32, eps float32) []float32 {
	n := len(x)
	dx := moeZeroF32(n)
	if n == 0 || len(dy) == 0 {
		return dx
	}
	var sum float64
	for i := 0; i < n; i++ {
		v := float64(x[i])
		sum += v * v
	}
	scale := 1.0 / math.Sqrt(sum/float64(n)+float64(eps))
	if math.IsInf(scale, 0) || math.IsNaN(scale) {
		return dx
	}
	var cross float64
	for i := 0; i < n && i < len(dy); i++ {
		wi := float32(1)
		if w != nil && i < len(w) {
			wi = w[i]
		}
		cross += float64(dy[i]) * float64(wi) * float64(x[i])
	}
	coef := cross * scale * scale * scale / float64(n)
	for i := 0; i < n; i++ {
		wi := float32(1)
		if w != nil && i < len(w) {
			wi = w[i]
		}
		var dvi float32
		if i < len(dy) {
			dvi = dy[i]
		}
		dx[i] = float32(float64(wi)*scale*float64(dvi) - float64(x[i])*coef)
	}
	return dx
}

func moeBlockResBackward(outs, queries, states [][]float32, eps float32) [][]float32 {
	dStates := make([][]float32, len(states))
	if len(states) == 0 {
		return dStates
	}
	hidden := len(states[0])
	if hidden == 0 && len(outs) > 0 {
		hidden = len(outs[0])
	}
	norms := make([][]float32, len(states))
	dNorms := make([][]float32, len(states))
	for i, st := range states {
		buf := moeZeroF32(hidden)
		if st != nil {
			unweightedRMSNorm(buf, st, eps)
		}
		norms[i] = buf
		dNorms[i] = moeZeroF32(hidden)
	}
	denom := math.Sqrt(float64(hidden))
	if denom == 0 {
		denom = 1
	}
	for qi, query := range queries {
		if qi >= len(outs) || outs[qi] == nil {
			continue
		}
		scores := make([]float64, len(states))
		maxScore := math.Inf(-1)
		for i, st := range norms {
			n := hidden
			if len(query) < n {
				n = len(query)
			}
			if len(st) < n {
				n = len(st)
			}
			var dot float64
			for j := 0; j < n; j++ {
				dot += float64(query[j]) * float64(st[j])
			}
			scores[i] = dot / denom
			if scores[i] > maxScore {
				maxScore = scores[i]
			}
		}
		weights := make([]float64, len(scores))
		var total float64
		for i, s := range scores {
			weights[i] = math.Exp(s - maxScore)
			total += weights[i]
		}
		if total == 0 || math.IsInf(total, 0) || math.IsNaN(total) {
			continue
		}
		for i := range weights {
			weights[i] /= total
		}
		dW := make([]float64, len(states))
		for i, st := range norms {
			var dot float64
			for j := 0; j < hidden && j < len(outs[qi]) && j < len(st); j++ {
				dot += float64(outs[qi][j]) * float64(st[j])
			}
			dW[i] = dot
		}
		var sumWD float64
		for i := range weights {
			sumWD += weights[i] * dW[i]
		}
		for i := range states {
			dScore := weights[i] * (dW[i] - sumWD)
			wi := weights[i]
			for j := 0; j < hidden; j++ {
				var dv float32
				if j < len(outs[qi]) {
					dv = outs[qi][j]
				}
				var qv float64
				if j < len(query) {
					qv = float64(query[j])
				}
				dNorms[i][j] += float32(wi*float64(dv) + dScore*qv/denom)
			}
		}
	}
	for i, st := range states {
		dStates[i] = moeRMSNormBackward(dNorms[i], st, nil, eps)
	}
	return dStates
}

func moeL2ClipBackward(dy, pre []float32, heads, dim int, thr float32) []float32 {
	dx := moeCloneF32(dy)
	if thr <= 0 || heads <= 0 || dim <= 0 {
		// Pad dx to len(pre) if needed.
		if len(dx) < len(pre) {
			grown := moeZeroF32(len(pre))
			copy(grown, dx)
			dx = grown
		}
		return dx
	}
	if len(dx) < len(pre) {
		grown := moeZeroF32(len(pre))
		copy(grown, dx)
		dx = grown
	}
	for h := 0; h < heads; h++ {
		start := h * dim
		if start >= len(pre) {
			break
		}
		end := start + dim
		if end > len(pre) {
			end = len(pre)
		}
		var sum float64
		for _, v := range pre[start:end] {
			sum += float64(v) * float64(v)
		}
		norm := math.Sqrt(sum)
		if norm+1e-6 <= float64(thr) || norm == 0 {
			continue
		}
		f := float64(thr) / (norm + 1e-6)
		var coef float64
		for i := start; i < end; i++ {
			coef += float64(pre[i]) * float64(dx[i])
		}
		c := f / (norm * (norm + 1e-6)) * coef
		for i := start; i < end; i++ {
			dx[i] = float32(f*float64(dx[i]) - float64(pre[i])*c)
		}
	}
	return dx
}

func moeStaticConvBackward(dy, weight []float32, channels, kernel int) []float32 {
	dx := moeZeroF32(channels)
	if kernel <= 0 || channels <= 0 {
		return dx
	}
	hist := kernel - 1
	scale := float32(1 / math.Sqrt(float64(kernel+1)))
	for c := 0; c < channels; c++ {
		var dyc float32
		if c < len(dy) {
			dyc = dy[c]
		}
		coeff := float32(1)
		if idx := c*kernel + hist; idx >= 0 && idx < len(weight) {
			coeff += weight[idx]
		}
		dx[c] = dyc * scale * coeff
	}
	return dx
}

func moeStaticConvForward(x, weight, preState []float32, channels, kernel int) []float32 {
	dst := moeZeroF32(channels)
	state := moeCloneF32(preState)
	staticShortConvStep(dst, x, weight, state, channels, kernel)
	return dst
}

func moeDynConvForward(x, dynInput, staticW []float32, wp *LinearWeight, preState []float32, channels, kvHeads, kernel int) []float32 {
	dst := moeZeroF32(channels)
	state := moeCloneF32(preState)
	dynamicShortConvStep(dst, x, dynInput, staticW, wp, state, channels, kvHeads, kernel)
	return dst
}

func moeDynConvBackward(dy, x, dynInput, staticW []float32, wp *LinearWeight, preState []float32, channels, kvHeads, kernel int, needDynGrad bool) ([]float32, []float32) {
	dx := moeZeroF32(channels)
	var dDynInput []float32
	if needDynGrad && dynInput != nil {
		dDynInput = moeZeroF32(len(dynInput))
	}
	if kernel <= 0 || channels <= 0 {
		return dx, dDynInput
	}
	hist := kernel - 1
	scale := float64(1 / math.Sqrt(float64(2*kernel+1)))
	var dyn []float32
	if wp != nil && kvHeads > 0 && dynInput != nil {
		dyn = applyDenseLinear(wp, dynInput, kvHeads*kernel)
	}
	var dDyn []float32
	if needDynGrad {
		dDyn = moeZeroF32(len(dyn))
	}
	headDim := channels
	if kvHeads > 0 {
		headDim = channels / kvHeads
		if headDim <= 0 {
			headDim = 1
		}
	}
	for c := 0; c < channels; c++ {
		var dyc float64
		if c < len(dy) {
			dyc = float64(dy[c])
		}
		head := 0
		if kvHeads > 0 {
			head = c / headDim
			if head >= kvHeads {
				head = kvHeads - 1
			}
		}
		if head < 0 {
			head = 0
		}
		for lag := 0; lag < kernel; lag++ {
			combined := float64(0)
			if idx := lag*channels + c; idx >= 0 && idx < len(staticW) {
				combined += float64(staticW[idx])
			}
			if dyn != nil {
				if idx := head*kernel + lag; idx >= 0 && idx < len(dyn) {
					combined += float64(dyn[idx])
				}
			}
			// Only lag zero depends on this token's K or V projection.
			if lag == 0 {
				dx[c] = float32(dyc * scale * (combined + 1))
			}
			if !needDynGrad {
				break
			}
			var token float64
			if lag == 0 {
				if c < len(x) {
					token = float64(x[c])
				}
			} else if idx := c*hist + (kernel - 1 - lag); idx >= 0 && idx < len(preState) {
				token = float64(preState[idx])
			}
			if dyn != nil {
				if idx := head*kernel + lag; idx >= 0 && idx < len(dDyn) {
					dDyn[idx] += float32(dyc * scale * token)
				}
			}
		}
	}
	if wp != nil && dyn != nil && dDynInput != nil {
		dDynInput = moeLinearTranspose(wp, dDyn, len(dynInput))
	}
	return dx, dDynInput
}

func moeLinearTranspose(w *LinearWeight, dy []float32, cols int) []float32 {
	out := moeZeroF32(cols)
	if w == nil || cols <= 0 {
		return out
	}
	if w.Cols > 0 && w.Cols < cols {
		cols = w.Cols
		out = out[:cols]
		// keep full requested length by returning padded slice below if needed
	}
	rows := w.Rows
	if rows <= 0 {
		if w.Cols > 0 {
			rows = len(dy)
		}
		if len(w.F32) > 0 && w.Cols > 0 {
			rows = len(w.F32) / w.Cols
		}
	}
	limitCols := cols
	if w.Cols > 0 && w.Cols < limitCols {
		limitCols = w.Cols
	}
	useCols := limitCols
	if useCols <= 0 {
		useCols = cols
	}
	result := moeZeroF32(cols)
	if len(w.F32) == rows*useCols && rows > 0 && useCols > 0 && w.Cols == useCols || (len(w.F32) > 0 && w.Cols > 0 && len(w.F32) == rows*w.Cols) {
		cc := w.Cols
		for r := 0; r < rows && r < len(dy); r++ {
			dyr := float64(dy[r])
			if dyr == 0 {
				continue
			}
			row := w.F32[r*cc : (r+1)*cc]
			for j := 0; j < cc && j < len(result); j++ {
				result[j] += float32(float64(row[j]) * dyr)
			}
		}
		return result
	}
	if w.Format == WeightFormatQ4 && len(w.Q4) > 0 && len(w.Scales) > 0 && rows > 0 && useCols > 0 {
		gs := w.GroupSize
		if gs <= 0 {
			gs = 64
		}
		packedCols := w.Cols
		if packedCols <= 0 {
			packedCols = useCols
		}
		packedLen := (packedCols + 1) / 2
		numGroups := (packedCols + gs - 1) / gs
		if packedLen > 0 && len(w.Q4) >= rows*packedLen && (len(w.Scales) == rows || len(w.Scales) == rows*numGroups) {
			for r := 0; r < rows; r++ {
				var dyr float32
				if r < len(dy) {
					dyr = dy[r]
				}
				if dyr == 0 {
					continue
				}
				rowOff := r * packedLen
				for j := 0; j < useCols && j < packedCols && j < len(result); j++ {
					b := w.Q4[rowOff+j/2]
					var nib float32
					if j%2 == 0 {
						nib = float32(b & 0x0f)
					} else {
						nib = float32(b >> 4)
					}
					var scale float32
					if len(w.Scales) == rows {
						scale = w.Scales[r]
					} else {
						scale = w.Scales[r*numGroups+j/gs]
					}
					// Q4 stores zero as 8. Match LinearWeight.LookupRow before
					// multiplying by the output gradient.
					weight := float32((nib - 8) * scale)
					result[j] += float32(weight * dyr)
				}
			}
			return result
		}
	}
	if rows > 0 && useCols > 0 {
		row := moeZeroF32(useCols)
		ok := true
		for r := 0; r < rows; r++ {
			if err := w.LookupRow(r, row); err != nil {
				ok = false
				break
			}
			dyr := float64(0)
			if r < len(dy) {
				dyr = float64(dy[r])
			}
			if dyr == 0 {
				continue
			}
			for j := 0; j < useCols && j < len(result); j++ {
				result[j] += float32(float64(row[j]) * dyr)
			}
		}
		if ok {
			return result
		}
	}
	// Fallback: probe columns through MatVec.
	if w.Cols > 0 && rows > 0 {
		tmp := moeZeroF32(rows)
		probe := moeZeroF32(w.Cols)
		for j := 0; j < w.Cols && j < len(result); j++ {
			for i := range probe {
				probe[i] = 0
			}
			probe[j] = 1
			for i := range tmp {
				tmp[i] = 0
			}
			w.MatVec(tmp, probe, nil)
			var dot float64
			for r := 0; r < rows && r < len(tmp) && r < len(dy); r++ {
				dot += float64(tmp[r]) * float64(dy[r])
			}
			result[j] = float32(dot)
		}
	}
	return result
}

func (bw *moeBackCtx) linearTranspose(layer int, proj string, w *LinearWeight, dy []float32, cols int) []float32 {
	if bw.dec != nil && bw.dec.gpuActive && bw.dec.deviceExec != nil {
		if tex, ok := bw.dec.deviceExec.(backend.LoopedMoEDeviceTraceExecutor); ok {
			dx := moeZeroF32(cols)
			used, err := tex.BackwardLoopedProjGPU(layer, proj, dy, dx)
			if err == nil && used {
				return dx
			}
		}
	}
	return moeLinearTranspose(w, dy, cols)
}

func (bw *moeBackCtx) hasParam(layer int, tgt backend.MoENeedleTarget) bool {
	if bw == nil || bw.byKey == nil {
		return false
	}
	return bw.byKey[moeParamKey(layer, tgt)] != nil
}

func (bw *moeBackCtx) layerHasAttnOrEarlierTarget(layer int) bool {
	targets := []backend.MoENeedleTarget{
		backend.MoETargetAttnOut, backend.MoETargetAttnQ, backend.MoETargetAttnK, backend.MoETargetAttnV, backend.MoETargetAttnGate,
		backend.MoETargetCtrlAttn, backend.MoETargetCtrlK, backend.MoETargetCtrlV, backend.MoETargetCtrlMLP,
	}
	for _, tgt := range targets {
		if bw.hasParam(layer, tgt) {
			return true
		}
	}
	return false
}

func (bw *moeBackCtx) layerHasPreAttnOutTarget(layer int) bool {
	targets := []backend.MoENeedleTarget{
		backend.MoETargetAttnQ, backend.MoETargetAttnK, backend.MoETargetAttnV, backend.MoETargetAttnGate,
		backend.MoETargetCtrlAttn, backend.MoETargetCtrlK, backend.MoETargetCtrlV,
	}
	for _, tgt := range targets {
		if bw.hasParam(layer, tgt) {
			return true
		}
	}
	return false
}

func (bw *moeBackCtx) minLogicalIdx() int {
	if bw == nil || bw.trace == nil {
		return 0
	}
	for idx, lt := range bw.trace.Layers {
		layer := lt.Layer
		for _, p := range bw.byKey {
			if p != nil && p.proj.Layer == layer && p.proj.Target != backend.MoETargetVocabHead {
				return idx
			}
		}
	}
	return len(bw.trace.Layers)
}

type moeConvSnap struct {
	kConv []float32
	vConv []float32
}

func moeSnapshotConv(state *LoopedMoEState) map[int]moeConvSnap {
	out := map[int]moeConvSnap{}
	if state == nil {
		return out
	}
	for i, slot := range state.slots {
		out[i] = moeConvSnap{
			kConv: moeCloneF32(slot.kConv), vConv: moeCloneF32(slot.vConv),
		}
	}
	return out
}

type moeLayerMeta struct {
	inVer      int
	outVer     int
	blocks     []int
	boundary   bool
	messages   [][]float32
	prevBlocks []int
	prevHidden int
	loopIdx    int
}

type moeBackCtx struct {
	dec      *LoopedMoEDecoder
	state    *LoopedMoEState
	trace    *LoopedTokenTrace
	byKey    map[string]*loraParam
	acc      backend.LoopedMoETrainAccelerator
	preConv  map[int]moeConvSnap
	versions [][]float32
	grads    [][]float32
	metas    []moeLayerMeta
	finalVer int
	finalBlk []int
	tokenPos int
}

func (bw *moeBackCtx) addGrad(ver int, g []float32) {
	if ver < 0 || ver >= len(bw.grads) || g == nil {
		return
	}
	moeAddInto(bw.grads[ver], g)
}

func (bw *moeBackCtx) loraForwardAdd(dst, x []float32, layer int, tgt backend.MoENeedleTarget) {
	p := bw.byKey[moeParamKey(layer, tgt)]
	if p == nil {
		return
	}
	if p.proj.Rank <= 0 {
		if tgt == backend.MoETargetRouterBias && len(p.proj.BiasDelta) > 0 {
			for i := 0; i < len(dst) && i < len(p.proj.BiasDelta); i++ {
				dst[i] += p.proj.BiasDelta[i]
			}
		}
		return
	}
	rank := p.proj.Rank
	inDim := p.proj.InDim
	mid := moeZeroF32(rank)
	for k := 0; k < rank; k++ {
		var dot float32
		row := p.proj.AF32[k*inDim : (k+1)*inDim]
		for j := 0; j < inDim && j < len(x); j++ {
			dot += row[j] * x[j]
		}
		mid[k] = dot
	}
	scale := p.proj.Scale
	for r := 0; r < p.proj.OutDim && r < len(dst); r++ {
		var dot float32
		row := p.proj.BF32[r*rank : (r+1)*rank]
		for k := 0; k < rank; k++ {
			dot += row[k] * mid[k]
		}
		dst[r] += scale * dot
	}
	if tgt == backend.MoETargetRouterBias && len(p.proj.BiasDelta) > 0 {
		for i := 0; i < len(dst) && i < len(p.proj.BiasDelta); i++ {
			dst[i] += p.proj.BiasDelta[i]
		}
	}
}

func (bw *moeBackCtx) basePlusLoRA(w *LinearWeight, x []float32, layer int, tgt backend.MoENeedleTarget, outDim int) []float32 {
	out := moeZeroF32(outDim)
	if w != nil && outDim > 0 {
		tmp := out
		if w.Rows != outDim {
			// MatVec writes Rows entries; guard by using a temp when mismatched.
			t2 := moeZeroF32(w.Rows)
			w.MatVec(t2, x, nil)
			copy(tmp, t2)
		} else {
			w.MatVec(tmp, x, nil)
		}
	}
	bw.loraForwardAdd(out, x, layer, tgt)
	return out
}

func (bw *moeBackCtx) loraAccum(layer int, tgt backend.MoENeedleTarget, x, dy, dxAcc []float32) error {
	p := bw.byKey[moeParamKey(layer, tgt)]
	if p == nil {
		return nil
	}
	if p.proj.Rank <= 0 {
		if tgt == backend.MoETargetRouterBias {
			if len(p.dBias) != len(p.proj.BiasDelta) && len(p.proj.BiasDelta) > 0 {
				p.dBias = moeZeroF32(len(p.proj.BiasDelta))
			}
			for j := 0; j < len(dy) && j < len(p.dBias); j++ {
				p.dBias[j] += dy[j]
			}
		}
		return nil
	}
	rank := p.proj.Rank
	inDim := p.proj.InDim
	outDim := p.proj.OutDim
	scale := p.proj.Scale
	mid := moeZeroF32(rank)
	for k := 0; k < rank; k++ {
		var dot float32
		row := p.proj.AF32[k*inDim : (k+1)*inDim]
		for j := 0; j < inDim && j < len(x); j++ {
			dot += row[j] * x[j]
		}
		mid[k] = dot
	}
	for r := 0; r < outDim && r < len(dy); r++ {
		scaled := scale * dy[r]
		row := p.dB[r*rank : (r+1)*rank]
		for k := 0; k < rank; k++ {
			row[k] += scaled * mid[k]
		}
	}
	dMid := moeZeroF32(rank)
	for k := 0; k < rank; k++ {
		var dot float32
		for r := 0; r < outDim && r < len(dy); r++ {
			dot += p.proj.BF32[r*rank+k] * dy[r]
		}
		dMid[k] = scale * dot
	}
	for k := 0; k < rank; k++ {
		row := p.dA[k*inDim : (k+1)*inDim]
		for j := 0; j < inDim && j < len(x); j++ {
			row[j] += dMid[k] * x[j]
		}
	}
	for j := 0; j < inDim && j < len(dxAcc); j++ {
		var dot float32
		for k := 0; k < rank; k++ {
			dot += p.proj.AF32[k*inDim+j] * dMid[k]
		}
		dxAcc[j] += dot
	}
	return nil
}

func (bw *moeBackCtx) attentionBackward(lt *LoopedLayerTrace, lw *loopedLayerWeights, slotIdx int, dAttnRaw []float32, slidingEff int) (dQ, dRel, dSink, dKcur, dVcur []float32) {
	heads := lw.heads
	kvHeads := lw.kvHeads
	headDim := lw.headDim
	dRelDim := lw.dRel
	qDim := heads * headDim
	kvDim := kvHeads * headDim
	dQ = moeZeroF32(qDim)
	dRel = moeZeroF32(heads * dRelDim)
	dSink = moeZeroF32(heads)
	dKcur = moeZeroF32(kvDim)
	dVcur = moeZeroF32(kvDim)
	if bw.state == nil || bw.state.kvRings == nil || heads <= 0 || kvHeads <= 0 || headDim <= 0 {
		return dQ, dRel, dSink, dKcur, dVcur
	}
	ring := bw.state.kvRings.Ring(slotIdx)
	if ring == nil || ring.count <= 0 || ring.capacity <= 0 {
		return dQ, dRel, dSink, dKcur, dVcur
	}
	pos := bw.tokenPos
	type entry struct {
		idx  int
		pos  int
		dist int
	}
	startVisit := ring.visitCount - ring.count
	entries := make([]entry, 0, ring.count)
	curCI := -1
	for ci := 0; ci < ring.count; ci++ {
		visit := startVisit + ci
		idx := visit % ring.capacity
		if idx < 0 {
			idx += ring.capacity
		}
		epos := 0
		if idx < len(ring.posCache) {
			epos = ring.posCache[idx]
		}
		entries = append(entries, entry{idx: idx, pos: epos, dist: pos - epos})
		if epos == pos {
			curCI = ci
		}
	}
	if curCI < 0 {
		curCI = len(entries) - 1
	}
	group := heads / kvHeads
	if group <= 0 {
		group = 1
	}
	attnScale := 1.0
	if headDim > 0 {
		attnScale = 1 / math.Sqrt(float64(headDim))
	}
	for head := 0; head < heads; head++ {
		kh := head / group
		if kh >= kvHeads {
			kh = kvHeads - 1
		}
		if kh < 0 {
			kh = 0
		}
		qStart := head * headDim
		kStart := kh * headDim
		maxScore := math.Inf(-1)
		hasScore := false
		sinkVal := float64(0)
		if head < len(lt.Sinks) {
			sinkVal = float64(lt.Sinks[head])
			maxScore = sinkVal
			hasScore = true
		}
		scores := make([]float64, len(entries))
		included := make([]bool, len(entries))
		for ci, e := range entries {
			if slidingEff > 0 && e.dist >= slidingEff {
				continue
			}
			var dot float64
			for j := 0; j < headDim; j++ {
				qi := qStart + j
				var qv float64
				if qi >= 0 && qi < len(lt.Q) {
					qv = float64(lt.Q[qi])
				}
				dot += qv * float64(ring.kValue(e.idx, kStart+j))
			}
			score := dot * attnScale
			if e.dist >= 0 && e.dist < lw.relExtent && dRelDim > 0 {
				var rdot float64
				for j := 0; j < dRelDim; j++ {
					ri := head*dRelDim + j
					projIdx := j*lw.relExtent + e.dist
					if ri >= 0 && ri < len(lt.Rel) && projIdx >= 0 && projIdx < len(lw.relProj) {
						rdot += float64(lt.Rel[ri]) * float64(lw.relProj[projIdx])
					}
				}
				score += rdot
			}
			scores[ci] = score
			included[ci] = true
			if !hasScore || score > maxScore {
				maxScore = score
				hasScore = true
			}
		}
		if !hasScore {
			continue
		}
		var denom float64
		if head < len(lt.Sinks) {
			denom += math.Exp(sinkVal - maxScore)
		}
		for ci := range entries {
			if included[ci] {
				denom += math.Exp(scores[ci] - maxScore)
			}
		}
		if denom == 0 || math.IsInf(denom, 0) || math.IsNaN(denom) {
			continue
		}
		weights := make([]float64, len(entries))
		wsink := 0.0
		if head < len(lt.Sinks) {
			wsink = math.Exp(sinkVal-maxScore) / denom
		}
		for ci := range entries {
			if included[ci] {
				weights[ci] = math.Exp(scores[ci]-maxScore) / denom
			}
		}
		dotDo := make([]float64, len(entries))
		for ci, e := range entries {
			if !included[ci] {
				continue
			}
			var dot float64
			for j := 0; j < headDim; j++ {
				oi := qStart + j
				var dv float64
				if oi >= 0 && oi < len(dAttnRaw) {
					dv = float64(dAttnRaw[oi])
				}
				dot += dv * float64(ring.vValue(e.idx, kStart+j))
			}
			dotDo[ci] = dot
		}
		var common float64
		for ci := range entries {
			common += weights[ci] * dotDo[ci]
		}
		if head < len(dSink) {
			dSink[head] = float32(-wsink * common)
		}
		for ci, e := range entries {
			if !included[ci] {
				continue
			}
			dScore := weights[ci] * (dotDo[ci] - common)
			for j := 0; j < headDim; j++ {
				qi := qStart + j
				if qi >= 0 && qi < len(dQ) {
					dQ[qi] += float32(dScore * attnScale * float64(ring.kValue(e.idx, kStart+j)))
				}
			}
			if e.dist >= 0 && e.dist < lw.relExtent && dRelDim > 0 {
				for j := 0; j < dRelDim; j++ {
					ri := head*dRelDim + j
					projIdx := j*lw.relExtent + e.dist
					if ri >= 0 && ri < len(dRel) && projIdx >= 0 && projIdx < len(lw.relProj) {
						dRel[ri] += float32(dScore * float64(lw.relProj[projIdx]))
					}
				}
			}
			if ci == curCI {
				for j := 0; j < headDim; j++ {
					qi := qStart + j
					var qv float64
					if qi >= 0 && qi < len(lt.Q) {
						qv = float64(lt.Q[qi])
					}
					ki := kStart + j
					if ki >= 0 && ki < len(dKcur) {
						dKcur[ki] += float32(dScore * attnScale * qv)
					}
					if ki >= 0 && ki < len(dVcur) {
						var dv float64
						if qi >= 0 && qi < len(dAttnRaw) {
							dv = float64(dAttnRaw[qi])
						}
						dVcur[ki] += float32(weights[ci] * dv)
					}
				}
			}
		}
	}
	return dQ, dRel, dSink, dKcur, dVcur
}

func (bw *moeBackCtx) expertSingle(layer, expertID int, x []float32) ([]float32, error) {
	hidden := bw.dec.cfg.HiddenSize
	dst := moeZeroF32(hidden)
	if bw.dec.experts == nil {
		return dst, fmt.Errorf("nil expert executor")
	}
	err := bw.dec.experts.ForwardResident(layer, dst, x, []backend.ExpertRoute{{Expert: expertID, Weight: 1}})
	return dst, err
}

func moeSynthExpertWeights(exec backend.ResidentExpertExecutor, layer, expertID int) (gate, up, down *LinearWeight, gateCap, upCap float32, ok bool) {
	defer func() {
		if recover() != nil {
			ok = false
		}
	}()
	v := reflect.ValueOf(exec)
	if v.Kind() != reflect.Ptr || v.IsNil() {
		return nil, nil, nil, 0, 0, false
	}
	el := v.Elem()
	if el.Kind() != reflect.Struct {
		return nil, nil, nil, 0, 0, false
	}
	expField := el.FieldByName("experts")
	if !expField.IsValid() {
		return nil, nil, nil, 0, 0, false
	}
	expVal := reflect.NewAt(expField.Type(), unsafe.Pointer(expField.UnsafeAddr())).Elem()
	if layer < 0 || layer >= expVal.Len() {
		return nil, nil, nil, 0, 0, false
	}
	row := expVal.Index(layer)
	if expertID < 0 || expertID >= row.Len() {
		return nil, nil, nil, 0, 0, false
	}
	expStruct := row.Index(expertID)
	getPtr := func(name string) *LinearWeight {
		f := expStruct.FieldByName(name)
		if !f.IsValid() {
			return nil
		}
		fv := reflect.NewAt(f.Type(), unsafe.Pointer(f.UnsafeAddr())).Elem()
		if fv.IsNil() {
			return nil
		}
		lw, _ := fv.Interface().(*LinearWeight)
		return lw
	}
	gate = getPtr("gate")
	up = getPtr("up")
	down = getPtr("down")
	if gate == nil || up == nil || down == nil {
		return nil, nil, nil, 0, 0, false
	}
	getF := func(name string) float32 {
		f := el.FieldByName(name)
		if !f.IsValid() {
			return 0
		}
		fv := reflect.NewAt(f.Type(), unsafe.Pointer(f.UnsafeAddr())).Elem()
		if val, isF := fv.Interface().(float32); isF {
			return val
		}
		return 0
	}
	gateCap = getF("gateCap")
	upCap = getF("upCap")
	return gate, up, down, gateCap, upCap, true
}

func moeExpertTransposeAnalytic(gateW, upW, downW *LinearWeight, gateCap, upCap float32, cfg LoopedMoEConfig, x, dy []float32) []float32 {
	hidden := len(x)
	width := gateW.Rows
	if width <= 0 || len(upW.F32) == 0 && upW.Rows <= 0 {
	}
	if gateCap == 0 {
		gateCap = cfg.gateSoftcap()
	}
	if upCap == 0 {
		upCap = cfg.upSoftcap()
	}
	gatePre := moeZeroF32(width)
	upPre := moeZeroF32(width)
	gateW.MatVec(gatePre, x, nil)
	upW.MatVec(upPre, x, nil)
	dAct := moeLinearTranspose(downW, dy, width)
	dGate := moeZeroF32(width)
	dUp := moeZeroF32(width)
	for i := 0; i < width; i++ {
		g := gatePre[i]
		u := upPre[i]
		tg := tanhSoftcap(g, gateCap)
		tu := tanhSoftcap(u, upCap)
		sg := sigmoid32(g)
		dtg := float32(1)
		if gateCap != 0 {
			ratio := float64(tg) / float64(gateCap)
			dtg = float32(1 - ratio*ratio)
		}
		dtu := float32(1)
		if upCap != 0 {
			ratio := float64(tu) / float64(upCap)
			dtu = float32(1 - ratio*ratio)
		}
		var da float32
		if i < len(dAct) {
			da = dAct[i]
		}
		dGate[i] = da * tu * (dtg*sg + tg*sg*(1-sg))
		dUp[i] = da * tg * sg * dtu
	}
	dx := moeLinearTranspose(gateW, dGate, hidden)
	du := moeLinearTranspose(upW, dUp, hidden)
	moeAddInto(dx, du)
	return dx
}

func (bw *moeBackCtx) expertTranspose(layer, expertID int, x, dy []float32) ([]float32, error) {
	if gateW, upW, downW, gc, uc, ok := moeSynthExpertWeights(bw.dec.experts, layer, expertID); ok {
		return moeExpertTransposeAnalytic(gateW, upW, downW, gc, uc, bw.dec.cfg, x, dy), nil
	}
	hidden := len(x)
	result := moeZeroF32(hidden)
	const eps = float32(1e-3)
	workers := 8
	if hidden < workers {
		workers = hidden
	}
	if workers <= 0 {
		return result, nil
	}
	var wg sync.WaitGroup
	sem := make(chan struct{}, workers)
	var firstErr error
	var errMu sync.Mutex
	for j := 0; j < hidden; j++ {
		wg.Add(1)
		sem <- struct{}{}
		go func(j int) {
			defer wg.Done()
			defer func() { <-sem }()
			xp := moeCloneF32(x)
			xm := moeCloneF32(x)
			xp[j] += eps
			xm[j] -= eps
			fp, err1 := bw.expertSingle(layer, expertID, xp)
			fm, err2 := bw.expertSingle(layer, expertID, xm)
			if err1 != nil || err2 != nil {
				errMu.Lock()
				if firstErr == nil {
					if err1 != nil {
						firstErr = err1
					} else {
						firstErr = err2
					}
				}
				errMu.Unlock()
				return
			}
			var dot float64
			for i := range fp {
				if i < len(fm) && i < len(dy) {
					dot += (float64(fp[i]) - float64(fm[i])) * float64(dy[i])
				}
			}
			result[j] = float32(dot / (2 * float64(eps)))
		}(j)
	}
	wg.Wait()
	if firstErr != nil {
		return result, firstErr
	}
	return result, nil
}

func (bw *moeBackCtx) recGateBackward(dDst, hSrc, msg []float32, ctrl gateController, dxAcc, dMsgAcc []float32, hidden, rank int, eps float32) {
	if hidden <= 0 {
		return
	}
	hiddenH := moeZeroF32(hidden)
	hiddenMsg := moeZeroF32(hidden)
	unweightedRMSNorm(hiddenH, hSrc, eps)
	unweightedRMSNorm(hiddenMsg, msg, eps)
	combined := make([]float32, 2*hidden)
	copy(combined, hiddenH)
	copy(combined[hidden:], hiddenMsg)
	gateInput := combined
	if ctrl.down != nil {
		wantRows := rank
		if wantRows <= 0 {
			wantRows = ctrl.down.Rows
		}
		gateInput = applyDenseLinear(ctrl.down, combined, wantRows)
	}
	applyProj := func(projection *LinearWeight) ([]float32, bool) {
		if projection == nil {
			return moeZeroF32(hidden), false
		}
		if projection.Cols == len(gateInput) {
			return applyDenseLinear(projection, gateInput, hidden), false
		}
		if projection.Cols == len(combined) {
			return applyDenseLinear(projection, combined, hidden), true
		}
		return applyDenseLinear(projection, gateInput, hidden), false
	}
	forgetVals, forgetCombined := applyProj(ctrl.forget)
	gainVals, gainCombined := applyProj(ctrl.gain)
	dForget := moeZeroF32(hidden)
	dGain := moeZeroF32(hidden)
	for i := 0; i < hidden; i++ {
		var dd, hh, mm float32
		if i < len(dDst) {
			dd = dDst[i]
		}
		if i < len(hSrc) {
			hh = hSrc[i]
		}
		if i < len(msg) {
			mm = msg[i]
		}
		var fv, gv float32
		if i < len(forgetVals) {
			fv = float32(math.Tanh(float64(forgetVals[i])))
		}
		if i < len(gainVals) {
			gv = float32(math.Tanh(float64(gainVals[i])))
		}
		dForget[i] = -dd * (1 - fv*fv) * hh
		dGain[i] = dd * (1 - gv*gv) * mm
		if i < len(dxAcc) {
			dxAcc[i] += dd * (1 - fv)
		}
		if i < len(dMsgAcc) {
			dMsgAcc[i] += dd * gv
		}
	}
	dGateInput := moeZeroF32(len(gateInput))
	dCombined := moeZeroF32(len(combined))
	addProjGrad := func(proj *LinearWeight, dVec []float32, fromCombined bool) {
		if proj == nil {
			return
		}
		if fromCombined {
			t := moeLinearTranspose(proj, dVec, len(combined))
			moeAddInto(dCombined, t)
		} else {
			srcLen := len(gateInput)
			t := moeLinearTranspose(proj, dVec, srcLen)
			moeAddInto(dGateInput, t)
		}
	}
	addProjGrad(ctrl.forget, dForget, forgetCombined)
	addProjGrad(ctrl.gain, dGain, gainCombined)
	if ctrl.down != nil {
		t := moeLinearTranspose(ctrl.down, dGateInput, len(combined))
		moeAddInto(dCombined, t)
	} else {
		moeAddInto(dCombined, dGateInput)
	}
	if len(dCombined) >= 2*hidden {
		dhh := moeRMSNormBackward(dCombined[:hidden], hSrc, nil, eps)
		dhm := moeRMSNormBackward(dCombined[hidden:2*hidden], msg, nil, eps)
		moeAddInto(dxAcc, dhh)
		moeAddInto(dMsgAcc, dhm)
	}
}

func (bw *moeBackCtx) computeMessages(loopIdx int, prevBlocks []int, prevHidden int) [][]float32 {
	hidden := bw.dec.cfg.HiddenSize
	if loopIdx < 0 || loopIdx >= len(bw.dec.msgQueries) {
		return nil
	}
	outs := make([][]float32, 4)
	for i := range outs {
		outs[i] = moeZeroF32(hidden)
	}
	var blockVals [][]float32
	for _, v := range prevBlocks {
		if v >= 0 && v < len(bw.versions) {
			blockVals = append(blockVals, bw.versions[v])
		}
	}
	var partial []float32
	if prevHidden >= 0 && prevHidden < len(bw.versions) {
		partial = bw.versions[prevHidden]
	}
	blockAttentionResidual(outs, bw.dec.msgQueries[loopIdx], blockVals, partial, hidden, bw.dec.cfg.RMSNormEpsilon)
	return outs
}

func (bw *moeBackCtx) buildVersions(minIdx int) {
	hidden := bw.dec.cfg.HiddenSize
	cfg := bw.dec.cfg
	// Frozen outputs still participate in block attention. Only the trainable
	// suffix needs gradient buffers, layer metadata and recurrent messages.
	bw.versions = make([][]float32, len(bw.trace.Layers)+1)
	bw.versions[0] = bw.trace.Hidden
	bw.grads = make([][]float32, len(bw.versions))
	cur := 0
	var blocks []int
	preLoopVer := -1
	preLoopLen := 0
	var prevBlocksGlobal []int
	prevHiddenGlobal := -1
	bw.metas = make([]moeLayerMeta, len(bw.trace.Layers))
	for i := range bw.trace.Layers {
		lt := &bw.trace.Layers[i]
		if lt.Pass > 0 && (i == 0 || bw.trace.Layers[i-1].Pass != lt.Pass) {
			var pb []int
			if preLoopLen+1 <= len(blocks) {
				pb = append([]int(nil), blocks[preLoopLen+1:]...)
			}
			prevBlocksGlobal = pb
			prevHiddenGlobal = cur
			cur = preLoopVer
			if cur < 0 {
				cur = 0
			}
			if preLoopLen <= len(blocks) {
				blocks = append([]int(nil), blocks[:preLoopLen]...)
			} else {
				blocks = []int{}
			}
		}
		if lt.Pass == 0 && preLoopVer < 0 && cfg.loopEnd() > cfg.loopStart() && lt.Layer == cfg.loopStart() {
			preLoopVer = cur
			preLoopLen = len(blocks)
		}
		outVer := i + 1
		bw.versions[outVer] = lt.Output
		boundary := cfg.IsBlockBoundary(lt.Layer)
		if i >= minIdx {
			bw.grads[outVer] = moeZeroF32(hidden)
			meta := moeLayerMeta{
				inVer: cur, outVer: outVer, blocks: append([]int(nil), blocks...),
				boundary: boundary, prevHidden: -1, loopIdx: -1,
			}
			if lt.Pass > 0 {
				meta.prevBlocks = prevBlocksGlobal
				meta.prevHidden = prevHiddenGlobal
				meta.loopIdx = lt.Layer - cfg.loopStart()
				meta.messages = bw.computeMessages(meta.loopIdx, meta.prevBlocks, meta.prevHidden)
			}
			bw.metas[i] = meta
		}
		if boundary {
			blocks = append(blocks, cur)
		}
		cur = outVer
	}
	bw.finalVer = cur
	bw.finalBlk = append([]int(nil), blocks...)
}

func (bw *moeBackCtx) versionVals(vers []int) [][]float32 {
	out := make([][]float32, 0, len(vers))
	for _, v := range vers {
		if v >= 0 && v < len(bw.versions) {
			out = append(out, bw.versions[v])
		} else {
			out = append(out, moeZeroF32(bw.dec.cfg.HiddenSize))
		}
	}
	return out
}

func (bw *moeBackCtx) layerBackward(idx int, isEarliest bool) error {
	dec := bw.dec
	cfg := dec.cfg
	hidden := cfg.HiddenSize
	eps := cfg.RMSNormEpsilon
	lt := &bw.trace.Layers[idx]
	meta := bw.metas[idx]
	lw := &dec.layers[lt.Layer]
	layer := lt.Layer
	slotIdx := cfg.LogicalCacheSlot(layer, lt.Pass)
	snap := bw.preConv[slotIdx]
	dOut := bw.grads[meta.outVer]
	var dMsgs [][]float32
	if meta.messages != nil {
		dMsgs = make([][]float32, len(meta.messages))
		for i := range dMsgs {
			dMsgs[i] = moeZeroF32(hidden)
		}
	}
	kvDim := lw.kvHeads * lw.headDim
	qDim := lw.heads * lw.headDim

	dMoeOut := moeStaticConvBackward(dOut, lw.mlpSconv, hidden, dec.convKernel)
	dMlpNormed := moeZeroF32(hidden)
	if err := bw.loraAccum(layer, backend.MoETargetMLPParallel, lt.MLPNormed, dMoeOut, dMlpNormed); err != nil {
		return err
	}
	dRouterLogits := moeZeroF32(len(lt.RouterLogits))
	routes, rerr := biasedTopKRoute(lt.RouterLogits, lt.RouterBias, cfg.expertsPerToken(), cfg.scoringFunc(), dec.routeScale)
	if rerr == nil && len(routes) > 0 {
		type routeTmp struct {
			id     int
			weight float32
			dW     float64
			score  float64
		}
		var rts []routeTmp
		skipExpert := isEarliest && !bw.layerHasAttnOrEarlierTarget(layer) && !bw.hasParam(layer, backend.MoETargetRouter) && !bw.hasParam(layer, backend.MoETargetRouterBias)
		rbe, isRBE := dec.experts.(backend.ResidentExpertBackwardExecutor)
		if skipExpert {
		} else if isRBE {
			dxExp := moeZeroF32(hidden)
			dW := moeZeroF32(len(routes))
			if err := rbe.BackwardResident(layer, dxExp, dW, lt.MLPNormed, dMoeOut, routes); err != nil {
				return err
			}
			moeAddInto(dMlpNormed, dxExp)
			for i, route := range routes {
				rts = append(rts, routeTmp{id: route.Expert, weight: route.Weight, dW: float64(dW[i])})
			}
		} else {
			for _, route := range routes {
				er, err := bw.expertSingle(layer, route.Expert, lt.MLPNormed)
				if err != nil {
					return fmt.Errorf("expert forward layer %d: %w", layer, err)
				}
				var dw float64
				for i := range er {
					if i < len(dMoeOut) {
						dw += float64(er[i]) * float64(dMoeOut[i])
					}
				}
				if isEarliest && !bw.layerHasAttnOrEarlierTarget(layer) {
					rts = append(rts, routeTmp{id: route.Expert, weight: route.Weight, dW: dw})
					continue
				}
				dx, err := bw.expertTranspose(layer, route.Expert, lt.MLPNormed, dMoeOut)
				if err != nil {
					return fmt.Errorf("expert transpose layer %d: %w", layer, err)
				}
				for i := range dx {
					dx[i] *= route.Weight
				}
				moeAddInto(dMlpNormed, dx)
				rts = append(rts, routeTmp{id: route.Expert, weight: route.Weight, dW: dw})
			}
		}
		scoring := cfg.scoringFunc()
		maxLogit := math.Inf(-1)
		if scoring == "softmax" {
			for _, v := range lt.RouterLogits {
				if float64(v) > maxLogit {
					maxLogit = float64(v)
				}
			}
		}
		scoreOf := func(id int) float64 {
			if id < 0 || id >= len(lt.RouterLogits) {
				return 0
			}
			if scoring == "softmax" {
				return math.Exp(float64(lt.RouterLogits[id]) - maxLogit)
			}
			return float64(sigmoid32(lt.RouterLogits[id]))
		}
		var sSum, dwScoreSum float64
		for i := range rts {
			rts[i].score = scoreOf(rts[i].id)
			sSum += rts[i].score
			dwScoreSum += rts[i].dW * rts[i].score
		}
		if sSum != 0 && !math.IsInf(sSum, 0) && !math.IsNaN(sSum) {
			routeScale := float64(dec.routeScale)
			for _, rt := range rts {
				dS := routeScale * (rt.dW*sSum - dwScoreSum) / (sSum * sSum)
				var dl float64
				if scoring == "softmax" {
					dl = dS * rt.score
				} else {
					dl = dS * rt.score * (1 - rt.score)
				}
				if rt.id >= 0 && rt.id < len(dRouterLogits) {
					dRouterLogits[rt.id] = float32(dl)
				}
			}
		}
	}
	moeAddInto(dMlpNormed, moeLinearTranspose(lw.router, dRouterLogits, hidden))
	if err := bw.loraAccum(layer, backend.MoETargetRouter, lt.MLPNormed, dRouterLogits, dMlpNormed); err != nil {
		return err
	}
	if p := bw.byKey[moeParamKey(layer, backend.MoETargetRouterBias)]; p != nil && len(p.dBias) > 0 {
		// Bias-only router-bias projection: BiasDelta enters routing
		// through the (discrete) top-k bias, so use the straight-through
		// gradient dL/dBiasDelta = dL/dRouterLogits. This keeps
		// hasRouterBiasDelta / needle-v3 BiasDelta semantics intact
		// while still training the bias.
		for j := 0; j < len(dRouterLogits) && j < len(p.dBias); j++ {
			p.dBias[j] += dRouterLogits[j]
		}
	} else if !dec.hasRouterBiasDelta(layer) {
		if err := bw.loraAccum(layer, backend.MoETargetRouterBias, lt.MLPNormed, dRouterLogits, dMlpNormed); err != nil {
			return err
		}
	}
	if isEarliest && !bw.layerHasAttnOrEarlierTarget(layer) {
		return nil
	}
	dHMLP := moeRMSNormBackward(dMlpNormed, lt.HMLP, lw.mlpNorm, eps)

	mlpBlockVers := append([]int(nil), meta.blocks...)
	if meta.boundary {
		mlpBlockVers = append(mlpBlockVers, meta.inVer)
	}
	mlpBlockVals := bw.versionVals(mlpBlockVers)
	var partialVal []float32
	if meta.boundary {
		partialVal = lt.PostAttn
	} else {
		partialVal = vecAdd(lt.Input, lt.PostAttn)
	}
	var dHMLP0 []float32
	if meta.messages != nil && len(meta.messages) > 3 && len(dMsgs) > 3 {
		h0 := moeZeroF32(hidden)
		blockAttentionResidual([][]float32{h0}, [][]float32{lw.mlpQuery}, mlpBlockVals, partialVal, hidden, eps)
		dxSrc := moeZeroF32(hidden)
		bw.recGateBackward(dHMLP, h0, meta.messages[3], lw.ctrlMLP, dxSrc, dMsgs[3], hidden, cfg.effectiveGateRank(), eps)
		if err := bw.loraAccum(layer, backend.MoETargetCtrlMLP, h0, dHMLP, dxSrc); err != nil {
			return err
		}
		dHMLP0 = dxSrc
	} else {
		dHMLP0 = dHMLP
	}
	mlpStatesVals := append(append([][]float32(nil), mlpBlockVals...), partialVal)
	dMlpStates := moeBlockResBackward([][]float32{dHMLP0}, [][]float32{lw.mlpQuery}, mlpStatesVals, eps)
	var dPartial []float32
	if len(dMlpStates) > 0 {
		dPartial = dMlpStates[len(dMlpStates)-1]
		for i, ver := range mlpBlockVers {
			if i < len(dMlpStates) {
				bw.addGrad(ver, dMlpStates[i])
			}
		}
	}
	dRes := moeCloneF32(dOut)
	var dPostAttn []float32
	if meta.boundary {
		dPostAttn = moeCloneF32(dRes)
		moeAddInto(dPostAttn, dPartial)
	} else {
		moeAddInto(dRes, dPartial)
		bw.addGrad(meta.inVer, dRes)
		dPostAttn = moeCloneF32(dRes)
	}
	dAttnProj := moeStaticConvBackward(dPostAttn, lw.attnSconv, hidden, dec.convKernel)
	if isEarliest && !bw.layerHasPreAttnOutTarget(layer) {
		if err := bw.loraAccum(layer, backend.MoETargetAttnOut, lt.AttnOut, dAttnProj, nil); err != nil {
			return err
		}
		return nil
	}
	dAttnOut := bw.linearTranspose(layer, "wo", lw.wo, dAttnProj, len(lt.AttnOut))
	if err := bw.loraAccum(layer, backend.MoETargetAttnOut, lt.AttnOut, dAttnProj, dAttnOut); err != nil {
		return err
	}
	dAttnRaw := moeZeroF32(len(lt.AttnOut))
	dGate := moeZeroF32(len(lt.Gate))
	for i := 0; i < len(lt.AttnOut); i++ {
		var gateVal float32
		if i < len(lt.Gate) {
			gateVal = lt.Gate[i]
		}
		sig := sigmoid32(gateVal)
		var dao float32
		if i < len(dAttnOut) {
			dao = dAttnOut[i]
		}
		dAttnRaw[i] = dao * sig
		attnRaw := float32(0)
		if sig > 1e-12 {
			attnRaw = lt.AttnOut[i] / sig
		}
		if i < len(dGate) {
			dGate[i] = dao * attnRaw * sig * (1 - sig)
		}
	}
	// At the first trained layer only adapter gradients are consumed.
	// Recurrent gates can also train on Q/K/V input gradients, so retain
	// the full path when this invocation carries messages.
	needInputs := !isEarliest || meta.messages != nil
	var dQIn []float32
	if needInputs {
		dQIn = bw.linearTranspose(layer, "gate_attn", lw.gateAttn, dGate, hidden)
	}
	if err := bw.loraAccum(layer, backend.MoETargetAttnGate, lt.QIn, dGate, dQIn); err != nil {
		return err
	}
	slidingEff := 0
	if lw.sliding {
		slidingEff = cfg.slidingWindowSize()
		if slidingEff <= 0 {
			slidingEff = lw.relExtent
		}
	}
	dQ, dRel, dSink, dKcur, dVcur := bw.attentionBackward(lt, lw, slotIdx, dAttnRaw, slidingEff)
	ls := float32(1)
	if !lw.sliding {
		ls = positionLogScale(bw.tokenPos, cfg.LogScalingNFloor, cfg.LogScalingAlpha)
	}
	// Q path.
	dQadj := moeCloneF32(dQ)
	if !lw.sliding {
		for i := range dQadj {
			dQadj[i] *= ls
		}
	}
	qProj := bw.basePlusLoRA(lw.wq, lt.QIn, layer, backend.MoETargetAttnQ, qDim)
	qPre := moeCloneF32(qProj)
	for i := range qPre {
		if i < len(lw.qL2Scale) {
			qPre[i] *= lw.qL2Scale[i]
		}
	}
	dQclip := moeL2ClipBackward(dQadj, qPre, lw.heads, lw.headDim, cfg.QKL2ClipThreshold)
	dQproj := moeCloneF32(dQclip)
	for i := range dQproj {
		if i < len(lw.qL2Scale) {
			dQproj[i] *= lw.qL2Scale[i]
		}
	}
	if needInputs {
		moeAddInto(dQIn, bw.linearTranspose(layer, "wq", lw.wq, dQproj, hidden))
	}
	if err := bw.loraAccum(layer, backend.MoETargetAttnQ, lt.QIn, dQproj, dQIn); err != nil {
		return err
	}
	if needInputs {
		// Rel and sink paths flow into QIn.
		dRelAdj := moeCloneF32(dRel)
		if !lw.sliding {
			for i := range dRelAdj {
				dRelAdj[i] *= ls
			}
		}
		relBase := moeZeroF32(len(lt.Rel))
		if lw.wr != nil && len(lt.Rel) > 0 {
			lw.wr.MatVec(relBase, lt.QIn, nil)
		}
		relPre := moeCloneF32(relBase)
		for i := range relPre {
			if i < len(lw.relL2Scale) {
				relPre[i] *= lw.relL2Scale[i]
			}
		}
		dRelClip := moeL2ClipBackward(dRelAdj, relPre, lw.heads, lw.dRel, cfg.RelL2ClipThreshold)
		dRelProj := moeCloneF32(dRelClip)
		for i := range dRelProj {
			if i < len(lw.relL2Scale) {
				dRelProj[i] *= lw.relL2Scale[i]
			}
		}
		moeAddInto(dQIn, bw.linearTranspose(layer, "wr", lw.wr, dRelProj, hidden))
		moeAddInto(dQIn, moeLinearTranspose(lw.sinkProj, dSink, hidden))
	}
	// K path.
	kProj := bw.basePlusLoRA(lw.wk, lt.KIn, layer, backend.MoETargetAttnK, kvDim)
	var kConvPre []float32
	if lw.sliding {
		kConvPre = moeStaticConvForward(kProj, lw.kSconv, snap.kConv, kvDim, dec.sconvKernel)
	} else {
		kConvPre = moeDynConvForward(kProj, lt.KIn, lw.kStaticW, lw.kWeightProj, snap.kConv, kvDim, lw.kvHeads, dec.sconvKernel)
	}
	dKconv := moeL2ClipBackward(dKcur, kConvPre, lw.kvHeads, lw.headDim, cfg.QKL2ClipThreshold)
	var dKIn []float32
	if needInputs {
		dKIn = moeZeroF32(hidden)
	}
	var dKproj []float32
	if lw.sliding {
		dKproj = moeStaticConvBackward(dKconv, lw.kSconv, kvDim, dec.sconvKernel)
	} else {
		var dDynIn []float32
		dKproj, dDynIn = moeDynConvBackward(dKconv, kProj, lt.KIn, lw.kStaticW, lw.kWeightProj, snap.kConv, kvDim, lw.kvHeads, dec.sconvKernel, needInputs)
		moeAddInto(dKIn, dDynIn)
	}
	if needInputs {
		moeAddInto(dKIn, bw.linearTranspose(layer, "wk", lw.wk, dKproj, hidden))
	}
	if err := bw.loraAccum(layer, backend.MoETargetAttnK, lt.KIn, dKproj, dKIn); err != nil {
		return err
	}
	// V path.
	vProj := bw.basePlusLoRA(lw.wv, lt.VIn, layer, backend.MoETargetAttnV, kvDim)
	var vConvPre []float32
	if lw.sliding {
		vConvPre = moeStaticConvForward(vProj, lw.vSconv, snap.vConv, kvDim, dec.sconvKernel)
	} else {
		vConvPre = moeDynConvForward(vProj, lt.VIn, lw.vStaticW, lw.vWeightProj, snap.vConv, kvDim, lw.kvHeads, dec.sconvKernel)
	}
	dVconv := moeZeroF32(kvDim)
	for kh := 0; kh < lw.kvHeads; kh++ {
		start := kh * lw.headDim
		end := start + lw.headDim
		if start >= kvDim {
			break
		}
		if end > kvDim {
			end = kvDim
		}
		seg := moeRMSNormBackward(dVcur[start:end], vConvPre[start:end], nil, eps)
		copy(dVconv[start:end], seg)
	}
	var dVIn []float32
	if needInputs {
		dVIn = moeZeroF32(hidden)
	}
	var dVproj []float32
	if lw.sliding {
		dVproj = moeStaticConvBackward(dVconv, lw.vSconv, kvDim, dec.sconvKernel)
	} else {
		var dDynIn []float32
		dVproj, dDynIn = moeDynConvBackward(dVconv, vProj, lt.VIn, lw.vStaticW, lw.vWeightProj, snap.vConv, kvDim, lw.kvHeads, dec.sconvKernel, needInputs)
		moeAddInto(dVIn, dDynIn)
	}
	if needInputs {
		moeAddInto(dVIn, bw.linearTranspose(layer, "wv", lw.wv, dVproj, hidden))
	}
	if err := bw.loraAccum(layer, backend.MoETargetAttnV, lt.VIn, dVproj, dVIn); err != nil {
		return err
	}

	if !needInputs {
		return nil
	}
	blocksVals := bw.versionVals(meta.blocks)
	rank := cfg.effectiveGateRank()
	if lw.sliding {
		var dHAttn []float32
		if meta.messages == nil {
			dNormSum := moeCloneF32(dQIn)
			moeAddInto(dNormSum, dKIn)
			moeAddInto(dNormSum, dVIn)
			dHAttn = moeRMSNormBackward(dNormSum, lt.HAttn, lw.attnNorm, eps)
		} else {
			dHAttn = moeZeroF32(hidden)
			type branch struct {
				tgt  backend.MoENeedleTarget
				d    []float32
				idx  int
				ctrl gateController
			}
			branches := []branch{
				{backend.MoETargetCtrlAttn, dQIn, 0, lw.ctrlAttn},
				{backend.MoETargetCtrlK, dKIn, 1, lw.ctrlK},
				{backend.MoETargetCtrlV, dVIn, 2, lw.ctrlV},
			}
			for _, br := range branches {
				if br.idx >= len(meta.messages) || br.idx >= len(dMsgs) {
					continue
				}
				tmp := moeZeroF32(hidden)
				recurrentMessageGate(tmp, lt.HAttn, meta.messages[br.idx], br.ctrl.down, br.ctrl.forget, br.ctrl.gain, hidden, rank, eps)
				bw.loraForwardAdd(tmp, lt.HAttn, layer, br.tgt)
				dTmp := moeRMSNormBackward(br.d, tmp, lw.attnNorm, eps)
				dxSrc := moeZeroF32(hidden)
				bw.recGateBackward(dTmp, lt.HAttn, meta.messages[br.idx], br.ctrl, dxSrc, dMsgs[br.idx], hidden, rank, eps)
				if err := bw.loraAccum(layer, br.tgt, lt.HAttn, dTmp, dxSrc); err != nil {
					return err
				}
				moeAddInto(dHAttn, dxSrc)
			}
		}
		if layer > 0 && len(lw.attnQueries) > 0 {
			statesVals := append(append([][]float32(nil), blocksVals...), lt.Input)
			dSt := moeBlockResBackward([][]float32{dHAttn}, lw.attnQueries, statesVals, eps)
			for i, ver := range meta.blocks {
				if i < len(dSt) {
					bw.addGrad(ver, dSt[i])
				}
			}
			if len(dSt) > 0 {
				bw.addGrad(meta.inVer, dSt[len(dSt)-1])
			}
		} else {
			bw.addGrad(meta.inVer, dHAttn)
		}
	} else {
		useBlock := layer > 0 && len(lw.attnQueries) > 0
		queries := lw.attnQueries
		if len(queries) > 3 {
			queries = queries[:3]
		}
		var rawPre [3][]float32
		if useBlock {
			outs := [][]float32{moeZeroF32(hidden), moeZeroF32(hidden), moeZeroF32(hidden)}
			blockAttentionResidual(outs, queries, blocksVals, lt.Input, hidden, eps)
			rawPre = [3][]float32{outs[0], outs[1], outs[2]}
		} else {
			rawPre = [3][]float32{lt.Input, lt.Input, lt.Input}
		}
		var dRaws [3][]float32
		if meta.messages == nil {
			dRaws[0] = moeRMSNormBackward(dQIn, rawPre[0], lw.qInputNorm, eps)
			dRaws[1] = moeRMSNormBackward(dKIn, rawPre[1], lw.kInputNorm, eps)
			dRaws[2] = moeRMSNormBackward(dVIn, rawPre[2], lw.vInputNorm, eps)
		} else {
			type branch struct {
				tgt  backend.MoENeedleTarget
				d    []float32
				idx  int
				ctrl gateController
				norm []float32
			}
			branches := []branch{
				{backend.MoETargetCtrlAttn, dQIn, 0, lw.ctrlAttn, lw.qInputNorm},
				{backend.MoETargetCtrlK, dKIn, 1, lw.ctrlK, lw.kInputNorm},
				{backend.MoETargetCtrlV, dVIn, 2, lw.ctrlV, lw.vInputNorm},
			}
			for bi, br := range branches {
				if br.idx >= len(meta.messages) || br.idx >= len(dMsgs) {
					dRaws[bi] = moeZeroF32(hidden)
					continue
				}
				tmp := moeZeroF32(hidden)
				recurrentMessageGate(tmp, rawPre[bi], meta.messages[br.idx], br.ctrl.down, br.ctrl.forget, br.ctrl.gain, hidden, rank, eps)
				bw.loraForwardAdd(tmp, rawPre[bi], layer, br.tgt)
				dTmp := moeRMSNormBackward(br.d, tmp, br.norm, eps)
				dxRaw := moeZeroF32(hidden)
				bw.recGateBackward(dTmp, rawPre[bi], meta.messages[br.idx], br.ctrl, dxRaw, dMsgs[br.idx], hidden, rank, eps)
				if err := bw.loraAccum(layer, br.tgt, rawPre[bi], dTmp, dxRaw); err != nil {
					return err
				}
				dRaws[bi] = dxRaw
			}
		}
		if useBlock {
			statesVals := append(append([][]float32(nil), blocksVals...), lt.Input)
			outs := [][]float32{dRaws[0], dRaws[1], dRaws[2]}
			dSt := moeBlockResBackward(outs, queries, statesVals, eps)
			for i, ver := range meta.blocks {
				if i < len(dSt) {
					bw.addGrad(ver, dSt[i])
				}
			}
			if len(dSt) > 0 {
				bw.addGrad(meta.inVer, dSt[len(dSt)-1])
			}
		} else {
			sum := moeCloneF32(dRaws[0])
			moeAddInto(sum, dRaws[1])
			moeAddInto(sum, dRaws[2])
			bw.addGrad(meta.inVer, sum)
		}
	}
	if meta.messages != nil && len(dMsgs) > 0 && meta.loopIdx >= 0 && meta.loopIdx < len(dec.msgQueries) {
		prevVals := bw.versionVals(meta.prevBlocks)
		var partial []float32
		if meta.prevHidden >= 0 && meta.prevHidden < len(bw.versions) {
			partial = bw.versions[meta.prevHidden]
		}
		statesVals := append(append([][]float32(nil), prevVals...), partial)
		dSt := moeBlockResBackward(dMsgs, dec.msgQueries[meta.loopIdx], statesVals, eps)
		for i, ver := range meta.prevBlocks {
			if i < len(dSt) {
				bw.addGrad(ver, dSt[i])
			}
		}
		if len(dSt) > 0 && meta.prevHidden >= 0 {
			bw.addGrad(meta.prevHidden, dSt[len(dSt)-1])
		}
	}
	return nil
}

func moeBackwardToken(t *moeTrainer, state *LoopedMoEState, trace *LoopedTokenTrace, dLogitsPost []float32, preConv map[int]moeConvSnap) error {
	dec := t.dec
	hidden := dec.cfg.HiddenSize
	eps := dec.cfg.RMSNormEpsilon
	bw := &moeBackCtx{
		dec: dec, state: state, trace: trace, byKey: t.byKey,
		acc: t.cfg.Accelerator, preConv: preConv, tokenPos: trace.Pos,
	}
	dPre := dLogitsPost
	if capVal := dec.cfg.FinalLogitSoftcapping; capVal > 0 && trace.Logits != nil {
		if len(t.softcapGrad) != len(dLogitsPost) {
			t.softcapGrad = make([]float32, len(dLogitsPost))
		}
		dPre = t.softcapGrad
		for i := range dPre {
			dPre[i] = dLogitsPost[i]
			if i < len(trace.Logits) {
				r := float64(trace.Logits[i]) / float64(capVal)
				f := 1 - r*r
				if f < 0 {
					f = 0
				}
				dPre[i] = float32(float64(dPre[i]) * f)
			}
		}
	}
	dNormed := moeZeroF32(hidden)
	if dec.unembed != nil {
		moeAddInto(dNormed, moeLinearTranspose(dec.unembed, dPre, hidden))
	} else if dec.vocabHead != nil {
		if vbt, ok := dec.vocabHead.(backend.VocabHeadTransposeExecutor); ok {
			if err := vbt.BackwardVocabHead(dNormed, dPre); err != nil {
				return err
			}
		} else {
			const fdEps = float32(1e-3)
			base := trace.Normed
			for j := 0; j < hidden; j++ {
				xp := moeCloneF32(base)
				xm := moeCloneF32(base)
				if j < len(xp) {
					xp[j] += fdEps
				}
				if j < len(xm) {
					xm[j] -= fdEps
				}
				lp := moeZeroF32(dec.VocabSize())
				lm := moeZeroF32(dec.VocabSize())
				if err := dec.vocabHead.ForwardVocabHead(lp, xp); err != nil {
					return err
				}
				if err := dec.vocabHead.ForwardVocabHead(lm, xm); err != nil {
					return err
				}
				var dot float64
				for i := range lp {
					if i < len(lm) && i < len(dPre) {
						dot += (float64(lp[i]) - float64(lm[i])) * float64(dPre[i])
					}
				}
				dNormed[j] = float32(dot / (2 * float64(fdEps)))
			}
		}
	} else {
		return fmt.Errorf("missing vocab head")
	}
	if err := bw.loraAccum(-1, backend.MoETargetVocabHead, trace.Normed, dPre, dNormed); err != nil {
		return err
	}
	minIdx := bw.minLogicalIdx()
	if minIdx >= len(bw.trace.Layers) {
		return nil
	}
	finalIn := trace.Final
	if len(finalIn) < hidden && len(trace.FinalHidden) >= hidden {
		finalIn = trace.FinalHidden
	}
	dFinal := moeRMSNormBackward(dNormed, finalIn, dec.finalNorm, eps)
	bw.buildVersions(minIdx)
	finalVers := append(append([]int(nil), bw.finalBlk...), bw.finalVer)
	finalVals := bw.versionVals(finalVers)
	dSt := moeBlockResBackward([][]float32{dFinal}, [][]float32{dec.outputQuery}, finalVals, eps)
	for i, ver := range finalVers {
		if i < len(dSt) {
			bw.addGrad(ver, dSt[i])
		}
	}
	for idx := len(bw.trace.Layers) - 1; idx >= minIdx; idx-- {
		if err := bw.layerBackward(idx, idx == minIdx); err != nil {
			return err
		}
	}
	return nil
}

// The returned gradient is borrowed until the next loss on this trainer.
func (t *moeTrainer) moeCEKLBackward(logits, base []float32, label int, lambdaKL float32, acc backend.LoopedMoETrainAccelerator) ([]float32, float64, float64, error) {
	vocab := len(logits)
	if len(t.logitGrad) != vocab {
		t.logitGrad = make([]float32, vocab)
	} else {
		clear(t.logitGrad)
	}
	dLogits := t.logitGrad
	if vocab == 0 || label < 0 || label >= vocab {
		return dLogits, 0, 0, fmt.Errorf("invalid CE label %d for vocab %d", label, vocab)
	}
	if acc != nil {
		var baseArg []float32
		if lambdaKL > 0 {
			baseArg = base
		}
		ce, kl, valid, err := acc.CrossEntropyKLBackward(logits, baseArg, []int32{int32(label)}, []uint8{1}, lambdaKL, dLogits)
		if err != nil {
			return dLogits, 0, 0, fmt.Errorf("accelerator CE/KL: %w", err)
		}
		if valid <= 0 {
			return dLogits, 0, 0, nil
		}
		return dLogits, ce, kl, nil
	}
	maxLogit := float64(logits[0])
	for _, v := range logits[1:] {
		if float64(v) > maxLogit {
			maxLogit = float64(v)
		}
	}
	probs := make([]float64, vocab)
	var denom float64
	for i, v := range logits {
		e := math.Exp(float64(v) - maxLogit)
		probs[i] = e
		denom += e
	}
	logZ := maxLogit + math.Log(denom)
	logpLabel := float64(logits[label]) - logZ
	ce := -logpLabel
	var qprobs []float64
	kl := 0.0
	if lambdaKL > 0 && len(base) == vocab {
		qmax := float64(base[0])
		for _, v := range base[1:] {
			if float64(v) > qmax {
				qmax = float64(v)
			}
		}
		qprobs = make([]float64, vocab)
		var qden float64
		for i, v := range base {
			e := math.Exp(float64(v) - qmax)
			qprobs[i] = e
			qden += e
		}
		qlogZ := qmax + math.Log(qden)
		for i := range probs {
			q := qprobs[i] / qden
			qprobs[i] = q
			logq := float64(base[i]) - qlogZ
			logp := float64(logits[i]) - logZ
			kl += q * (logq - logp)
		}
	}
	lam := float64(lambdaKL)
	for i := range probs {
		p := probs[i] / denom
		d := p
		if i == label {
			d -= 1
		}
		if qprobs != nil {
			d += lam * (p - qprobs[i])
		}
		dLogits[i] = float32(d)
	}
	return dLogits, ce, kl, nil
}

func (t *moeTrainer) sampleLossGrad(sample MoELoRATrainSample, baseLogits [][]float32, accGrad bool) (float64, float64, int, error) {
	seq := moeSampleSequence(sample)
	validTotal := moeSampleValidCount(sample)
	if validTotal == 0 || len(seq) < 2 {
		return 0, 0, 0, fmt.Errorf("sample has no supervised positions")
	}
	minTrace, captureAttn := t.backwardLogicalPlan()
	state := t.dec.NewState()
	var ceSum, klSum float64
	valid := 0
	prefixEnd := 0
	for prefixEnd < len(seq)-1 && prefixEnd < len(sample.LossMask) && sample.LossMask[prefixEnd] == 0 {
		prefixEnd++
	}
	if prefixEnd > 0 {
		if err := t.dec.prefillPromptPrefix(state, seq[:prefixEnd]); err != nil {
			return 0, 0, 0, err
		}
	}
	for pos := prefixEnd; pos < len(seq)-1; pos++ {
		masked := pos < len(sample.LossMask) && sample.LossMask[pos] != 0
		if !masked {
			if err := t.dec.stepTokenNoLogits(state, seq[pos]); err != nil {
				return 0, 0, 0, err
			}
			continue
		}
		var logits []float32
		var trace *LoopedTokenTrace
		var pre map[int]moeConvSnap
		if accGrad {
			var err error
			logits, trace, pre, err = t.dec.ForwardLoopedTokenTrainRange(state, seq[pos], 0, minTrace, captureAttn)
			if err != nil {
				return 0, 0, 0, err
			}
		} else {
			logits = make([]float32, t.dec.VocabSize())
			if err := t.dec.stepToken(state, seq[pos], logits); err != nil {
				return 0, 0, 0, err
			}
		}
		var basePos []float32
		if baseLogits != nil && pos < len(baseLogits) {
			basePos = baseLogits[pos]
		}
		dLogits, ce, kl, err := t.moeCEKLBackward(logits, basePos, seq[pos+1], t.cfg.LambdaKL, t.cfg.Accelerator)
		if err != nil {
			return 0, 0, 0, err
		}
		ceSum += ce
		klSum += kl
		valid++
		if accGrad {
			// Scale only the gradient (ce/kl metrics above stay
			// unweighted) by the per-sample RLVR weight before it
			// accumulates into trainer params: >1 amplifies,
			// 0 masks out, negative (GRPO advantage) negates.
			scale := float32(1.0/float64(validTotal)) * sample.effectiveWeight()
			for i := range dLogits {
				dLogits[i] *= scale
			}
			if err := moeBackwardToken(t, state, trace, dLogits, pre); err != nil {
				return 0, 0, 0, err
			}
		}
	}
	if valid == 0 {
		return 0, 0, 0, nil
	}
	return ceSum / float64(validTotal), klSum / float64(validTotal), valid, nil
}

func moeBaseCacheKey(idx int, sample MoELoRATrainSample) string {
	seq := moeSampleSequence(sample)
	return fmt.Sprintf("%d|%d|%v", idx, len(seq), seq)
}

func (t *moeTrainer) cachedBaseLogits(idx int, sample MoELoRATrainSample) ([][]float32, bool) {
	if t == nil || t.baseCache == nil {
		return nil, false
	}
	out, ok := t.baseCache[moeBaseCacheKey(idx, sample)]
	return out, ok
}

func (t *moeTrainer) cacheBaseLogits(key string, out [][]float32) {
	if t.baseCache == nil {
		t.baseCache = map[string][][]float32{}
	}
	if _, exists := t.baseCache[key]; !exists {
		for len(t.baseCache) >= maxMoEBaseCacheEntries {
			evicted := false
			for len(t.baseOrder) > 0 {
				oldest := t.baseOrder[0]
				t.baseOrder = t.baseOrder[1:]
				if _, ok := t.baseCache[oldest]; ok {
					delete(t.baseCache, oldest)
					evicted = true
					break
				}
			}
			if !evicted {
				for k := range t.baseCache {
					delete(t.baseCache, k)
					break
				}
			}
		}
		present := false
		for _, k := range t.baseOrder {
			if k == key {
				present = true
				break
			}
		}
		if !present {
			t.baseOrder = append(t.baseOrder, key)
		}
	}
	t.baseCache[key] = out
}

func (t *moeTrainer) baseLogitsForDetached(idx int, sample MoELoRATrainSample, mask []uint8) ([][]float32, error) {
	seq := moeSampleSequence(sample)
	key := moeBaseCacheKey(idx, sample)
	if cached, ok := t.cachedBaseLogits(idx, sample); ok {
		return cached, nil
	}
	if len(seq) < 2 {
		out := make([][]float32, 0)
		t.cacheBaseLogits(key, out)
		return out, nil
	}
	state := t.dec.NewState()
	out := make([][]float32, 0, len(seq)-1)
	prefixEnd := 0
	for prefixEnd < len(seq)-1 && prefixEnd < len(mask) && mask[prefixEnd] == 0 {
		prefixEnd++
	}
	if prefixEnd > 0 {
		if err := t.dec.prefillPromptPrefix(state, seq[:prefixEnd]); err != nil {
			return nil, err
		}
		for i := 0; i < prefixEnd; i++ {
			out = append(out, nil)
		}
	}
	for pos := prefixEnd; pos < len(seq)-1; pos++ {
		if pos < len(mask) && mask[pos] == 0 {
			if err := t.dec.stepTokenNoLogits(state, seq[pos]); err != nil {
				return nil, err
			}
			out = append(out, nil)
			continue
		}
		logits := make([]float32, t.dec.VocabSize())
		if err := t.dec.stepToken(state, seq[pos], logits); err != nil {
			return nil, err
		}
		out = append(out, logits)
	}
	t.cacheBaseLogits(key, out)
	return out, nil
}

func (t *moeTrainer) baseLogitsFor(idx int, sample MoELoRATrainSample) ([][]float32, error) {
	if err := t.dec.DetachNeedle(); err != nil {
		return nil, err
	}
	out, err := t.baseLogitsForDetached(idx, sample, sample.LossMask)
	if err != nil {
		return nil, err
	}
	if err := t.attachNeedle(); err != nil {
		return nil, err
	}
	return out, nil
}

func (t *moeTrainer) evalLoss(samples []MoELoRATrainSample) (float64, error) {
	if err := t.attachNeedle(); err != nil {
		return 0, err
	}
	bases := make([][][]float32, len(samples))
	if t.cfg.LambdaKL > 0 {
		if err := t.dec.DetachNeedle(); err != nil {
			return 0, err
		}
		for i, sample := range samples {
			if cached, ok := t.cachedBaseLogits(i, sample); ok {
				bases[i] = cached
				continue
			}
			b, err := t.baseLogitsForDetached(i, sample, sample.LossMask)
			if err != nil {
				_ = t.attachNeedle()
				return 0, err
			}
			bases[i] = b
		}
		if err := t.attachNeedle(); err != nil {
			return 0, err
		}
	}
	var total float64
	var validTotal int
	for i, sample := range samples {
		ce, kl, valid, err := t.sampleLossGrad(sample, bases[i], false)
		if err != nil {
			return 0, err
		}
		total += (ce + float64(t.cfg.LambdaKL)*kl) * float64(valid)
		validTotal += valid
	}
	if validTotal == 0 {
		return 0, fmt.Errorf("no valid eval tokens")
	}
	return total / float64(validTotal), nil
}

func moeLRForStep(cfg MoELoRATrainConfig, gstep int64, scheduleTotal int64) float32 {
	lr := float64(cfg.LR)
	if lr <= 0 {
		lr = 1e-3
	}
	warm := int64(cfg.WarmupSteps)
	if warm > 0 && gstep < warm {
		return float32(lr * float64(gstep+1) / float64(warm))
	}
	if scheduleTotal > warm && scheduleTotal > 0 {
		prog := float64(gstep-warm) / float64(scheduleTotal-warm)
		if prog < 0 {
			prog = 0
		}
		if prog > 1 {
			prog = 1
		}
		minLR := float64(cfg.MinLR)
		return float32(minLR + 0.5*(lr-minLR)*(1+math.Cos(math.Pi*prog)))
	}
	return float32(lr)
}

func moeAdamWUpdate(acc backend.LoopedMoETrainAccelerator, param, grad, m, v []float32, lr, wd float32, step int) error {
	if len(param) == 0 {
		return nil
	}
	if acc != nil {
		return acc.AdamWUpdate(param, grad, m, v, lr, 0.9, 0.999, 1e-8, wd, step)
	}
	const b1 = 0.9
	const b2 = 0.999
	const eps = 1e-8
	bc1 := 1 - math.Pow(b1, float64(step))
	bc2 := 1 - math.Pow(b2, float64(step))
	for i := range param {
		var g float32
		if i < len(grad) {
			g = grad[i]
		}
		m[i] = float32(float64(b1)*float64(m[i]) + (1-b1)*float64(g))
		v[i] = float32(float64(b2)*float64(v[i]) + (1-b2)*float64(g)*float64(g))
		mhat := float64(m[i]) / bc1
		vhat := float64(v[i]) / bc2
		update := mhat/(math.Sqrt(vhat)+eps) + float64(wd)*float64(param[i])
		param[i] = float32(float64(param[i]) - float64(lr)*update)
	}
	return nil
}

func moeScaleParamGrads(p *loraParam, scale float32) {
	for i := range p.dA {
		p.dA[i] *= scale
	}
	for i := range p.dB {
		p.dB[i] *= scale
	}
	for i := range p.dBias {
		p.dBias[i] *= scale
	}
}

// Runs adapter training.
func TrainMoELoRA(ctx context.Context, dec *LoopedMoEDecoder, tok *HFBPETokenizer, cfg MoELoRATrainConfig) (MoELoRATrainReport, *MoENeedleV3, error) {
	var report MoELoRATrainReport
	if dec == nil {
		return report, nil, fmt.Errorf("nil decoder")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if cfg.Rank <= 0 {
		cfg.Rank = 8
	}
	if cfg.Alpha <= 0 {
		cfg.Alpha = float32(cfg.Rank)
	}
	if cfg.LR <= 0 {
		cfg.LR = 1e-3
	}
	if cfg.BatchSize <= 0 {
		cfg.BatchSize = 1
	}
	if cfg.GradAccum <= 0 {
		cfg.GradAccum = 1
	}
	if strings.TrimSpace(cfg.CorpusPath) == "" {
		return report, nil, fmt.Errorf("corpus path is required")
	}
	corpus, err := LoadMoELoRACorpus(cfg.CorpusPath, tok, cfg.SeqLen)
	if err != nil {
		return report, nil, err
	}
	sampler, err := newMoEEpochSampler(cfg, corpus, dec.cfg)
	if err != nil {
		return report, nil, err
	}
	rng := newMoeRNG(cfg.Seed)
	trainer, err := newMoELoRATrainer(dec, tok, cfg, rng)
	if err != nil {
		return report, nil, err
	}
	var savedStep int64
	resumed := false
	if strings.TrimSpace(cfg.ResumePath) != "" {
		step, rngState, err := loadMoELoRASamplerCheckpoint(cfg.ResumePath, trainer.params, trainer.byKey, sampler)
		if err != nil {
			return report, nil, err
		}
		savedStep = step
		rng.state = rngState
		resumed = true
	}
	var runSteps int64
	var scheduleTotal int64
	if cfg.Steps <= 0 {
		if !resumed {
			return report, nil, fmt.Errorf("steps must be positive")
		}
		runSteps = 0
		scheduleTotal = savedStep
	} else if resumed && int64(cfg.Steps) > savedStep {
		runSteps = int64(cfg.Steps) - savedStep
		scheduleTotal = int64(cfg.Steps)
	} else {
		runSteps = int64(cfg.Steps)
		scheduleTotal = savedStep + runSteps
	}
	evalSubset := corpus
	if len(evalSubset) > 32 {
		evalSubset = evalSubset[:32]
	}
	var initialLoss float64
	if !cfg.SkipEval && runSteps > 0 {
		var err error
		initialLoss, err = trainer.evalLoss(evalSubset)
		if err != nil {
			return report, nil, err
		}
	}
	start := time.Now()
	var tokensTrained int64
	lastGradNorm := 0.0
	samplesPerStep := cfg.GradAccum * cfg.BatchSize
	divisor := float32(samplesPerStep)
	save := func(step int64) error {
		return saveMoELoRASamplerCheckpoint(cfg.CheckpointPath, trainer.params, step, rng.state, sampler)
	}
	for local := int64(0); local < runSteps; local++ {
		if err := ctx.Err(); err != nil {
			if cfg.CheckpointPath != "" {
				_ = save(savedStep + local)
			}
			return report, trainer.buildNeedle(), err
		}
		gstep := savedStep + local
		trainer.zeroGrads()
		var ceSum, klSum float64
		var validSum int
		type stepPair struct {
			idx    int
			sample MoELoRATrainSample
			base   [][]float32
		}
		stepPairs := make([]stepPair, 0, samplesPerStep)
		for n := range samplesPerStep {
			var idx int
			if sampler != nil {
				draw := uint64(gstep-sampler.startStep)*uint64(samplesPerStep) + uint64(n)
				idx = sampler.index(draw)
			} else {
				idx = rng.intn(len(corpus))
			}
			stepPairs = append(stepPairs, stepPair{idx: idx, sample: corpus[idx]})
		}
		if cfg.LambdaKL > 0 {
			if err := trainer.dec.DetachNeedle(); err != nil {
				return report, nil, err
			}
			for i := range stepPairs {
				if cached, ok := trainer.cachedBaseLogits(stepPairs[i].idx, stepPairs[i].sample); ok {
					stepPairs[i].base = cached
					continue
				}
				bl, err := trainer.baseLogitsForDetached(stepPairs[i].idx, stepPairs[i].sample, stepPairs[i].sample.LossMask)
				if err != nil {
					_ = trainer.attachNeedle()
					return report, nil, err
				}
				stepPairs[i].base = bl
			}
		}
		if err := trainer.attachNeedle(); err != nil {
			return report, nil, err
		}
		for _, pair := range stepPairs {
			sample := pair.sample
			seqLen := len(sample.PromptIDs) + len(sample.TargetIDs)
			if seqLen > 1 {
				tokensTrained += int64(seqLen - 1)
			}
			ce, kl, valid, err := trainer.sampleLossGrad(sample, pair.base, true)
			if err != nil {
				return report, nil, err
			}
			ceSum += ce * float64(valid)
			klSum += kl * float64(valid)
			validSum += valid
			report.SupervisedTokens += int64(valid)
		}
		if divisor > 0 && divisor != 1 {
			for _, p := range trainer.params {
				moeScaleParamGrads(p, 1/divisor)
			}
		}
		var normSq float64
		for _, p := range trainer.params {
			for _, g := range p.dA {
				normSq += float64(g) * float64(g)
			}
			for _, g := range p.dB {
				normSq += float64(g) * float64(g)
			}
			for _, g := range p.dBias {
				normSq += float64(g) * float64(g)
			}
		}
		gradNorm := math.Sqrt(normSq)
		lastGradNorm = gradNorm
		if cfg.GradClip > 0 && gradNorm > float64(cfg.GradClip) {
			s := float32(float64(cfg.GradClip) / gradNorm)
			for _, p := range trainer.params {
				moeScaleParamGrads(p, s)
			}
		}
		lr := moeLRForStep(cfg, gstep, scheduleTotal)
		adamStep := int(gstep + 1)
		for _, p := range trainer.params {
			if err := moeAdamWUpdate(cfg.Accelerator, p.proj.AF32, p.dA, p.mA, p.vA, lr, cfg.WeightDecay, adamStep); err != nil {
				return report, nil, err
			}
			if err := moeAdamWUpdate(cfg.Accelerator, p.proj.BF32, p.dB, p.mB, p.vB, lr, cfg.WeightDecay, adamStep); err != nil {
				return report, nil, err
			}
			if len(p.dBias) > 0 {
				nBias := len(p.dBias)
				if len(p.proj.BiasDelta) != nBias {
					resized := moeZeroF32(nBias)
					copy(resized, p.proj.BiasDelta)
					p.proj.BiasDelta = resized
				}
				if len(p.mBias) != nBias {
					resized := moeZeroF32(nBias)
					copy(resized, p.mBias)
					p.mBias = resized
				}
				if len(p.vBias) != nBias {
					resized := moeZeroF32(nBias)
					copy(resized, p.vBias)
					p.vBias = resized
				}
				if err := moeAdamWUpdate(cfg.Accelerator, p.proj.BiasDelta, p.dBias, p.mBias, p.vBias, lr, cfg.WeightDecay, adamStep); err != nil {
					return report, nil, err
				}
			}
		}
		if cfg.LogEvery > 0 && (local+1)%int64(cfg.LogEvery) == 0 {
			loss := 0.0
			if validSum > 0 {
				loss = (ceSum + float64(cfg.LambdaKL)*klSum) / float64(validSum)
			}
			fmt.Printf("moe-lora step %d loss %.6f grad_norm %.6f lr %.6g\n", gstep+1, loss, gradNorm, lr)
		}
		if cfg.CheckpointPath != "" && cfg.SaveEvery > 0 && (gstep+1)%int64(cfg.SaveEvery) == 0 {
			if err := save(gstep + 1); err != nil {
				return report, nil, err
			}
		}
	}
	finalStep := savedStep + runSteps
	if cfg.CheckpointPath != "" {
		if err := save(finalStep); err != nil {
			return report, nil, err
		}
	}
	var finalLoss, evalLoss float64
	if !cfg.SkipEval && runSteps > 0 {
		var err error
		finalLoss, err = trainer.evalLoss(evalSubset)
		if err != nil {
			return report, nil, err
		}
		evalLoss = finalLoss
		if strings.TrimSpace(cfg.EvalPath) != "" {
			evalCorpus, err := LoadMoELoRACorpus(cfg.EvalPath, tok, cfg.SeqLen)
			if err != nil {
				return report, nil, err
			}
			evalLoss, err = trainer.evalLoss(evalCorpus)
			if err != nil {
				return report, nil, err
			}
		}
	}
	needle := trainer.buildNeedle()
	if strings.TrimSpace(cfg.OutPath) != "" {
		outNeedle := needle
		if strings.EqualFold(cfg.QuantOut, "q4") {
			qn, err := QuantizeMoENeedleToQ4(needle)
			if err != nil {
				return report, nil, err
			}
			outNeedle = qn
		}
		if err := SaveMoENeedleV3(cfg.OutPath, outNeedle); err != nil {
			return report, nil, err
		}
		report.OutputPath = cfg.OutPath
	}
	if err := trainer.attachNeedle(); err != nil {
		return report, nil, err
	}
	elapsed := time.Since(start).Seconds()
	report.Steps = int(runSteps)
	report.InitialLoss = initialLoss
	report.FinalLoss = finalLoss
	report.EvalLoss = evalLoss
	report.ElapsedSeconds = elapsed
	if elapsed > 0 {
		report.TokensPerSec = float64(tokensTrained) / elapsed
		report.SupervisedTokensPerSec = float64(report.SupervisedTokens) / elapsed
	}
	report.GradNorm = lastGradNorm
	report.CheckpointPath = cfg.CheckpointPath
	return report, needle, nil
}
