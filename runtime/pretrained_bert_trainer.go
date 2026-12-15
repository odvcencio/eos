package eosruntime

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
)

// PretrainedBERTTrainConfig configures pure-Go/CUDA native training and
// distillation of Hugging Face BERT encoders (including DFlash2 grouped
// dynamic convolutions, gated tap fusion, LoRA adapters, self-distillation
// anchor regularization, Matryoshka InfoNCE+MarginMSE+KL, and Block-FWHT QAT)
// followed by direct .mll sealing with zero Python/PyTorch dependency.
type PretrainedBERTTrainConfig struct {
	SourceDir            string   `json:"source_dir"`
	ModelName            string   `json:"model_name,omitempty"`
	TeacherCachePath     string   `json:"teacher_cache_path"`
	OutputDir            string   `json:"output_dir"`
	WeightDTypes         []string `json:"weight_dtypes,omitempty"`
	NumLayers            int      `json:"num_layers,omitempty"`
	Pooling              string   `json:"pooling,omitempty"`
	MaxLength            int      `json:"max_length,omitempty"`
	MaxRows              int      `json:"max_rows,omitempty"`
	Epochs               int      `json:"epochs,omitempty"`
	Steps                int      `json:"steps,omitempty"`
	BatchSize            int      `json:"batch_size,omitempty"`
	LoRARank             int      `json:"lora_rank,omitempty"`
	LoRAAlpha            float64  `json:"lora_alpha,omitempty"`
	AnchorWeight         float64  `json:"anchor_weight,omitempty"`
	DFlashConvKernelSize int      `json:"dflash_conv_kernel_size,omitempty"`
	DFlashConvGroupSize  int      `json:"dflash_conv_group_size,omitempty"`
	DFlashConvCausal     bool     `json:"dflash_conv_causal,omitempty"`
	DFlashTapLayerIDs    []int    `json:"dflash_tap_layer_ids,omitempty"`
	QueryPrefix          string   `json:"query_prefix,omitempty"`
	DocumentPrefix       string   `json:"document_prefix,omitempty"`
	LR                   float64  `json:"lr,omitempty"`
	WeightDecay          float64  `json:"weight_decay,omitempty"`
	WarmupRatio          float64  `json:"warmup_ratio,omitempty"`
	GradClip             float64  `json:"grad_clip,omitempty"`
	Temperature          float64  `json:"temperature,omitempty"`
	MarginWeight         float64  `json:"margin_weight,omitempty"`
	KLWeight             float64  `json:"kl_weight,omitempty"`
	IsotropyWeight       float64  `json:"isotropy_weight,omitempty"`
	TQBits               int      `json:"tq_bits,omitempty"`
	TQBlockDims          []int    `json:"tq_block_dims,omitempty"`
	TQBandBits           []int    `json:"tq_band_bits,omitempty"`
	TQFwhtRounds         int      `json:"tq_fwht_rounds,omitempty"`
	TQSeed               int64    `json:"tq_seed,omitempty"`
	QATStartFraction     float64  `json:"qat_start_fraction,omitempty"`
	Seed                 int64    `json:"seed,omitempty"`
	Resume               bool     `json:"resume,omitempty"`
	SaveEverySteps       int      `json:"save_every_steps,omitempty"`
	HostOnly             bool     `json:"host_only,omitempty"`
}

// PretrainedBERTTrainReport summarizes a native BERT training and sealing run.
type PretrainedBERTTrainReport struct {
	ModelName        string            `json:"model_name"`
	Backend          string            `json:"backend"`
	ExportDir        string            `json:"export_dir"`
	SealedPackages   map[string]string `json:"sealed_packages,omitempty"`
	NumLayers        int               `json:"num_layers"`
	HiddenSize       int               `json:"hidden_size"`
	Pooling          string            `json:"pooling"`
	TrainableParams  int64             `json:"trainable_params"`
	TotalParams      int64             `json:"total_params"`
	StepsCompleted   int               `json:"steps_completed"`
	InitialLoss      float64           `json:"initial_loss"`
	FinalLoss        float64           `json:"final_loss"`
	ElapsedSeconds   float64           `json:"elapsed_seconds"`
	DFlashConvKernel int               `json:"dflash_conv_kernel_size,omitempty"`
	DFlashTapLayers  []int             `json:"dflash_tap_layer_ids,omitempty"`
}

// BERTDistillRow holds one teacher-scored training group from JSONL shards.
type BERTDistillRow struct {
	Query             string    `json:"query"`
	Positive          string    `json:"positive"`
	Negatives         []string  `json:"negatives,omitempty"`
	RerankerPosLogit  float64   `json:"reranker_pos_logit"`
	RerankerNegLogits []float64 `json:"reranker_neg_logits,omitempty"`
}

type bertTrainParam struct {
	name      string
	shape     []int
	data      []float32
	grad      []float32
	m1        []float32
	m2        []float32
	trainable bool
}

func newBERTTrainParam(name string, shape []int, data []float32, trainable bool) *bertTrainParam {
	n := 1
	for _, d := range shape {
		n *= d
	}
	cp := make([]float32, n)
	copy(cp, data)
	p := &bertTrainParam{
		name:      name,
		shape:     append([]int(nil), shape...),
		data:      cp,
		trainable: trainable,
	}
	if trainable {
		p.grad = make([]float32, n)
		p.m1 = make([]float32, n)
		p.m2 = make([]float32, n)
	}
	return p
}

func (p *bertTrainParam) zeroGrad() {
	if p == nil || !p.trainable {
		return
	}
	for i := range p.grad {
		p.grad[i] = 0
	}
}

type bertTrainLinear struct {
	w          *bertTrainParam // [out, in]
	b          *bertTrainParam // [out] (optional)
	loraA      *bertTrainParam // [r, in]
	loraB      *bertTrainParam // [out, r]
	loraScale  float32
	loraRank   int
	out, in    int
	boundName  string
}

func newBERTTrainLinear(name string, out, in int, wData, bData []float32, trainBase bool, loraRank int, loraAlpha float64, rng *rand.Rand) *bertTrainLinear {
	lin := &bertTrainLinear{
		w:        newBERTTrainParam(name+".weight", []int{out, in}, wData, trainBase),
		out:      out,
		in:       in,
		loraRank: loraRank,
	}
	if bData != nil {
		lin.b = newBERTTrainParam(name+".bias", []int{out}, bData, trainBase)
	}
	if loraRank > 0 {
		lin.loraScale = float32(loraAlpha) / float32(loraRank)
		aVals := make([]float32, loraRank*in)
		// Match PyTorch nn.init.kaiming_uniform_(a, a=sqrt(5)): bound = 1 / sqrt(in).
		bound := float32(1.0 / math.Sqrt(float64(in)))
		for i := range aVals {
			aVals[i] = (rng.Float32()*2 - 1) * bound
		}
		lin.loraA = newBERTTrainParam(name+".lora_a", []int{loraRank, in}, aVals, true)
		lin.loraB = newBERTTrainParam(name+".lora_b", []int{out, loraRank}, make([]float32, out*loraRank), true)
	}
	return lin
}

func (l *bertTrainLinear) bindBase(accel backend.MatMulAccelerator) {
	if l == nil || accel == nil || l.w.trainable {
		return
	}
	t := backend.NewTensorF32([]int{l.out, l.in}, l.w.data)
	if err := accel.BindMatrix(l.w.name, t); err == nil {
		l.boundName = l.w.name
	}
}

func (l *bertTrainLinear) unbindBase(accel backend.MatMulAccelerator) {
	if l == nil || accel == nil || l.boundName == "" {
		return
	}
	_ = accel.UnbindMatrix(l.boundName)
	l.boundName = ""
}

func bertAccelMatMul(accel backend.MatMulAccelerator, boundRightName string, lhs []float32, lhsRows, lhsCols int, rhs []float32, rhsRows, rhsCols int, tLeft, tRight bool) []float32 {
	outRows, _, outCols, ok := trainerMatMulDims(lhsRows, lhsCols, rhsRows, rhsCols, tLeft, tRight)
	if !ok {
		return nil
	}
	if accel != nil && lhsRows > 0 && lhsCols > 0 && rhsRows > 0 && rhsCols > 0 {
		vt := eosartifact.ValueType{Kind: eosartifact.ValueTensor, Tensor: &eosartifact.TensorType{DType: "f32"}}
		if boundRightName != "" {
			res, err := accel.RunMatMulWithBoundRight(tensorF32View([]int{lhsRows, lhsCols}, lhs), boundRightName, vt, tLeft, tRight)
			if err == nil && len(res.Outputs) == 1 && res.Outputs[0] != nil && len(res.Outputs[0].F32) == outRows*outCols {
				return append([]float32(nil), res.Outputs[0].F32...)
			}
		} else {
			res, err := accel.RunMatMulWithTranspose([]*backend.Tensor{tensorF32View([]int{lhsRows, lhsCols}, lhs), tensorF32View([]int{rhsRows, rhsCols}, rhs)}, vt, tLeft, tRight)
			if err == nil && len(res.Outputs) == 1 && res.Outputs[0] != nil && len(res.Outputs[0].F32) == outRows*outCols {
				return append([]float32(nil), res.Outputs[0].F32...)
			}
		}
	}
	out := make([]float32, outRows*outCols)
	fillHostMatMulTranspose(lhs, lhsRows, lhsCols, rhs, rhsRows, rhsCols, tLeft, tRight, out)
	return out
}

func (l *bertTrainLinear) forward(x []float32, rows int, accel backend.MatMulAccelerator, loraEnabled bool) (y []float32, loraH []float32) {
	// x [rows, in] @ w^T [in, out] -> [rows, out]
	y = bertAccelMatMul(accel, l.boundName, x, rows, l.in, l.w.data, l.out, l.in, false, true)
	if l.b != nil {
		for r := 0; r < rows; r++ {
			row := y[r*l.out : (r+1)*l.out]
			for c := 0; c < l.out; c++ {
				row[c] += l.b.data[c]
			}
		}
	}
	if l.loraRank > 0 && loraEnabled {
		// h = x @ loraA^T [rows, r], delta = h @ loraB^T [rows, out]
		loraH = bertAccelMatMul(accel, "", x, rows, l.in, l.loraA.data, l.loraRank, l.in, false, true)
		delta := bertAccelMatMul(accel, "", loraH, rows, l.loraRank, l.loraB.data, l.out, l.loraRank, false, true)
		scale := l.loraScale
		for i := range y {
			y[i] += scale * delta[i]
		}
	}
	return y, loraH
}

func (l *bertTrainLinear) backward(dy, x, loraH []float32, rows int, accel backend.MatMulAccelerator, loraEnabled bool) []float32 {
	// dx = dy @ w ([rows, out] @ [out, in])
	dx := bertAccelMatMul(accel, l.boundName, dy, rows, l.out, l.w.data, l.out, l.in, false, false)
	if l.w.trainable {
		// gw += dy^T @ x ([out, rows] @ [rows, in])
		gwStep := bertAccelMatMul(accel, "", dy, rows, l.out, x, rows, l.in, true, false)
		addFloat32Slice(l.w.grad, gwStep)
	}
	if l.b != nil && l.b.trainable {
		for r := 0; r < rows; r++ {
			row := dy[r*l.out : (r+1)*l.out]
			for c := 0; c < l.out; c++ {
				l.b.grad[c] += row[c]
			}
		}
	}
	if l.loraRank > 0 && loraEnabled {
		scale := l.loraScale
		// gB += scale * (dy^T @ loraH)
		gbStep := bertAccelMatMul(accel, "", dy, rows, l.out, loraH, rows, l.loraRank, true, false)
		for i, v := range gbStep {
			l.loraB.grad[i] += scale * v
		}
		// dh = scale * (dy @ loraB)
		dh := bertAccelMatMul(accel, "", dy, rows, l.out, l.loraB.data, l.out, l.loraRank, false, false)
		for i := range dh {
			dh[i] *= scale
		}
		// gA += dh^T @ x
		gaStep := bertAccelMatMul(accel, "", dh, rows, l.loraRank, x, rows, l.in, true, false)
		addFloat32Slice(l.loraA.grad, gaStep)
		// dx += dh @ loraA
		dxLoRA := bertAccelMatMul(accel, "", dh, rows, l.loraRank, l.loraA.data, l.loraRank, l.in, false, false)
		addFloat32Slice(dx, dxLoRA)
	}
	return dx
}

func bertParallelRanges(n int, fn func(start, end int)) {
	if n <= 0 {
		return
	}
	workers := runtime.GOMAXPROCS(0)
	if workers < 1 {
		workers = 1
	}
	if workers > n {
		workers = n
	}
	if workers == 1 {
		fn(0, n)
		return
	}
	var wg sync.WaitGroup
	wg.Add(workers)
	for w := 0; w < workers; w++ {
		start := w * n / workers
		end := (w + 1) * n / workers
		go func(s, e int) {
			defer wg.Done()
			fn(s, e)
		}(start, end)
	}
	wg.Wait()
}

func (l *bertTrainLinear) mergedWeightCopy() []float32 {
	if l == nil {
		return nil
	}
	out := append([]float32(nil), l.w.data...)
	if l.loraRank <= 0 {
		return out
	}
	// out[out, in] += scale * (loraB[out, r] @ loraA[r, in])
	for o := 0; o < l.out; o++ {
		wRow := out[o*l.in : (o+1)*l.in]
		bRow := l.loraB.data[o*l.loraRank : (o+1)*l.loraRank]
		for i := 0; i < l.in; i++ {
			var acc float64
			for r := 0; r < l.loraRank; r++ {
				acc += float64(bRow[r]) * float64(l.loraA.data[r*l.in+i])
			}
			wRow[i] += l.loraScale * float32(acc)
		}
	}
	return out
}

func (l *bertTrainLinear) mergeLoRA() {
	if l == nil || l.loraRank <= 0 {
		return
	}
	// w[out, in] += scale * (loraB[out, r] @ loraA[r, in])
	for o := 0; o < l.out; o++ {
		wRow := l.w.data[o*l.in : (o+1)*l.in]
		bRow := l.loraB.data[o*l.loraRank : (o+1)*l.loraRank]
		for i := 0; i < l.in; i++ {
			var acc float64
			for r := 0; r < l.loraRank; r++ {
				acc += float64(bRow[r]) * float64(l.loraA.data[r*l.in+i])
			}
			wRow[i] += l.loraScale * float32(acc)
		}
	}
}

func (l *bertTrainLinear) params() []*bertTrainParam {
	out := []*bertTrainParam{l.w}
	if l.b != nil {
		out = append(out, l.b)
	}
	if l.loraA != nil {
		out = append(out, l.loraA, l.loraB)
	}
	return out
}

type bertTrainLayer struct {
	query        *bertTrainLinear
	key          *bertTrainLinear
	value        *bertTrainLinear
	attnOut      *bertTrainLinear
	attnLNW      *bertTrainParam
	attnLNB      *bertTrainParam
	intermediate *bertTrainLinear
	output       *bertTrainLinear
	outLNW       *bertTrainParam
	outLNB       *bertTrainParam

	attnConvBase *bertTrainParam
	attnConvProj *bertTrainLinear
	mlpConvBase  *bertTrainParam
	mlpConvProj  *bertTrainLinear
}

type bertTrainLayerCache struct {
	input         []float32
	attnDelta     []float32
	attnProjH     []float32
	attnIn        []float32
	qH, kH, vH    []float32
	q, k, v       []float32
	attnProbs     []float32 // [B*heads*T*T]
	attnContext   []float32
	attnOutPreCnv []float32
	attnOutH      []float32
	attnLNCache   bertLayerNormCache
	attnLayer     []float32
	mlpDelta      []float32
	mlpProjH      []float32
	mlpIn         []float32
	interPre      []float32
	interH        []float32
	activated     []float32
	ffnOutPreCnv  []float32
	ffnOutH       []float32
	outLNCache    bertLayerNormCache
}

type bertLayerNormCache struct {
	xHat   []float32
	invStd []float64
}

func bertTrainLayerNormForward(input []float32, rows, hidden int, gamma, beta []float32, eps float64) ([]float32, bertLayerNormCache) {
	out := make([]float32, rows*hidden)
	xHat := make([]float32, rows*hidden)
	invStd := make([]float64, rows)
	for r := 0; r < rows; r++ {
		base := r * hidden
		var mean float64
		for d := 0; d < hidden; d++ {
			mean += float64(input[base+d])
		}
		mean /= float64(hidden)
		var variance float64
		for d := 0; d < hidden; d++ {
			diff := float64(input[base+d]) - mean
			variance += diff * diff
		}
		variance /= float64(hidden)
		is := 1.0 / math.Sqrt(variance+eps)
		invStd[r] = is
		for d := 0; d < hidden; d++ {
			xh := (float64(input[base+d]) - mean) * is
			xHat[base+d] = float32(xh)
			out[base+d] = float32(xh*float64(gamma[d]) + float64(beta[d]))
		}
	}
	return out, bertLayerNormCache{xHat: xHat, invStd: invStd}
}

func bertTrainLayerNormBackward(gradOut []float32, cache bertLayerNormCache, gamma, gradGamma, gradBeta []float32, rows, hidden int, trainNorm bool) []float32 {
	gradIn := make([]float32, rows*hidden)
	dxHat := make([]float64, hidden)
	for r := 0; r < rows; r++ {
		base := r * hidden
		var meanDX, meanDXX float64
		for d := 0; d < hidden; d++ {
			goVal := float64(gradOut[base+d])
			xh := float64(cache.xHat[base+d])
			if trainNorm {
				gradGamma[d] += float32(goVal * xh)
				gradBeta[d] += float32(goVal)
			}
			dx := goVal * float64(gamma[d])
			dxHat[d] = dx
			meanDX += dx
			meanDXX += dx * xh
		}
		meanDX /= float64(hidden)
		meanDXX /= float64(hidden)
		is := cache.invStd[r]
		for d := 0; d < hidden; d++ {
			xh := float64(cache.xHat[base+d])
			gradIn[base+d] = float32(is * (dxHat[d] - meanDX - xh*meanDXX))
		}
	}
	return gradIn
}

func exactGELUGrad(x float32) float32 {
	xd := float64(x)
	cdf := 0.5 * (1.0 + math.Erf(xd/math.Sqrt2))
	pdf := math.Exp(-0.5*xd*xd) / math.Sqrt(2.0*math.Pi)
	return float32(cdf + xd*pdf)
}

// PretrainedBERTTrainer holds parameters, optimizer state, and optional CUDA
// MatMul accelerator for native HF BERT + DFlash2 + LoRA + TQ-QAT fine-tuning.
type PretrainedBERTTrainer struct {
	cfg        PretrainedBERTTrainConfig
	bertCfg    PretrainedBERTConfig
	sourceDir  string
	vocabBytes []byte
	tokCfgJSON []byte
	tokSpecMap []byte
	tokJSON    []byte
	stConfig   []byte
	tokenizer  *HFWordPieceTokenizer
	accel      backend.MatMulAccelerator

	wordEmb *bertTrainParam
	posEmb  *bertTrainParam
	ttEmb   *bertTrainParam
	embLNW  *bertTrainParam
	embLNB  *bertTrainParam

	layers []*bertTrainLayer

	tapFC   *bertTrainLinear
	tapLNW  *bertTrainParam
	tapLNB  *bertTrainParam
	tapGate *bertTrainParam

	tqRot *bertQATRotation

	step         int
	epoch        int
	totalSteps   int
	warmupSteps  int
	dflashActive bool
	loraActive   bool
}

type bertTrainSeqCache struct {
	batch, tokens int
	inputIDs      []int32
	attnMask      []int32
	tokenTypeIDs  []int32
	embLNCache    bertLayerNormCache
	layerCaches   []bertTrainLayerCache
	tapped        [][]float32
	preFusion     []float32
	tapCache      dflashTapFusionCache
	tapEnabled    bool
	pooled        []float32
	norms         []float32
	normalized    []float32
	activeCounts  []int
}

// NewPretrainedBERTTrainer loads a HF BERT directory into a native trainable
// model (with optional LoRA, DFlash2 grouped dynamic convs, and tap fusion).
func NewPretrainedBERTTrainer(cfg PretrainedBERTTrainConfig) (*PretrainedBERTTrainer, error) {
	if cfg.SourceDir == "" {
		return nil, fmt.Errorf("source_dir is required")
	}
	bertCfg, err := LoadPretrainedBERTConfig(filepath.Join(cfg.SourceDir, "config.json"))
	if err != nil {
		return nil, err
	}
	if cfg.NumLayers > 0 && cfg.NumLayers < bertCfg.NumHiddenLayers {
		bertCfg.NumHiddenLayers = cfg.NumLayers
	}
	if cfg.LayerNormEps() == 0 {
		bertCfg.LayerNormEps = 1e-12
	}
	if cfg.Pooling == "" {
		stMeta, _ := LoadPretrainedBERTSentenceTransformersMetadata(cfg.SourceDir)
		if stMeta != nil && stMeta.Pooling != "" {
			cfg.Pooling = stMeta.Pooling
		} else {
			cfg.Pooling = "cls"
		}
	}
	if cfg.Pooling != "cls" && cfg.Pooling != "masked_mean" {
		return nil, fmt.Errorf("unsupported pooling %q; want cls or masked_mean", cfg.Pooling)
	}
	if cfg.BatchSize <= 0 {
		cfg.BatchSize = 16
	}
	if cfg.MaxLength <= 0 {
		cfg.MaxLength = 256
	}
	if cfg.MaxLength > bertCfg.MaxPositionEmbeddings {
		cfg.MaxLength = bertCfg.MaxPositionEmbeddings
	}
	if cfg.LR <= 0 {
		cfg.LR = 5e-5
	}
	if cfg.WeightDecay < 0 {
		cfg.WeightDecay = 0
	}
	if cfg.WarmupRatio <= 0 {
		cfg.WarmupRatio = 0.08
	}
	if cfg.GradClip <= 0 {
		cfg.GradClip = 1.0
	}
	if cfg.Temperature <= 0 {
		cfg.Temperature = 0.05
	}
	if cfg.LoRARank > 0 && cfg.LoRAAlpha == 0 {
		cfg.LoRAAlpha = 16.0
	}
	if cfg.Seed == 0 {
		cfg.Seed = 42
	}
	if cfg.DFlashConvKernelSize > 0 {
		if cfg.DFlashConvGroupSize <= 0 {
			cfg.DFlashConvGroupSize = 32
		}
		bertCfg.DFlashConvKernelSize = cfg.DFlashConvKernelSize
		bertCfg.DFlashConvGroupSize = cfg.DFlashConvGroupSize
		bidi := !cfg.DFlashConvCausal
		bertCfg.DFlashConvBidirectional = &bidi
	}
	if len(cfg.DFlashTapLayerIDs) > 0 {
		sorted := append([]int(nil), cfg.DFlashTapLayerIDs...)
		sort.Ints(sorted)
		bertCfg.DFlashTapLayerIDs = sorted
	}
	if err := bertCfg.Validate(); err != nil {
		return nil, err
	}

	// Build import plan for the base (or already-DFlash) source weights first.
	basePlanCfg := bertCfg
	srcHasDFlash := false
	rawCfgCheck, _ := LoadPretrainedBERTConfig(filepath.Join(cfg.SourceDir, "config.json"))
	if rawCfgCheck.DFlashConvKernelSize > 0 || len(rawCfgCheck.DFlashTapLayerIDs) > 0 {
		srcHasDFlash = true
	}
	if !srcHasDFlash {
		basePlanCfg.DFlashConvKernelSize = 0
		basePlanCfg.DFlashConvGroupSize = 0
		basePlanCfg.DFlashConvBidirectional = nil
		basePlanCfg.DFlashTapLayerIDs = nil
	}
	plan, err := PlanPretrainedBERTImport(basePlanCfg, cfg.ModelName)
	if err != nil {
		return nil, err
	}
	decoded, _, err := LoadPretrainedBERTDecodedWeightsFromDir(cfg.SourceDir, plan)
	if err != nil {
		return nil, err
	}
	byRole := make(map[string][]float32, len(decoded.Tensors))
	for _, dt := range decoded.Tensors {
		byRole[dt.Role] = dt.Values
	}

	tokenizer, err := LoadHFWordPieceTokenizerFromDir(cfg.SourceDir)
	if err != nil {
		return nil, err
	}
	vocabBytes, _ := os.ReadFile(filepath.Join(cfg.SourceDir, "vocab.txt"))
	tokCfgJSON, _ := os.ReadFile(filepath.Join(cfg.SourceDir, "tokenizer_config.json"))
	tokSpecMap, _ := os.ReadFile(filepath.Join(cfg.SourceDir, "special_tokens_map.json"))
	tokJSON, _ := os.ReadFile(filepath.Join(cfg.SourceDir, "tokenizer.json"))
	stConfig, _ := os.ReadFile(filepath.Join(cfg.SourceDir, "config_sentence_transformers.json"))
	if cfg.QueryPrefix == "" && cfg.DocumentPrefix == "" && len(stConfig) > 0 {
		var parsed struct {
			Prompts map[string]string `json:"prompts"`
		}
		if json.Unmarshal(stConfig, &parsed) == nil && parsed.Prompts != nil {
			if qp, ok := parsed.Prompts["query"]; ok {
				cfg.QueryPrefix = qp
			}
			if dp, ok := parsed.Prompts["document"]; ok {
				cfg.DocumentPrefix = dp
			}
		}
	}

	var accel backend.MatMulAccelerator
	if !cfg.HostOnly {
		a, _, err := newTrainerMatMulAccelerator()
		if err == nil && a != nil {
			accel = a
		}
	}

	rng := rand.New(rand.NewSource(cfg.Seed))
	H := bertCfg.HiddenSize
	I := bertCfg.IntermediateSize
	trainBase := cfg.LoRARank == 0

	tr := &PretrainedBERTTrainer{
		cfg:          cfg,
		bertCfg:      bertCfg,
		sourceDir:    cfg.SourceDir,
		vocabBytes:   vocabBytes,
		tokCfgJSON:   tokCfgJSON,
		tokSpecMap:   tokSpecMap,
		tokJSON:      tokJSON,
		stConfig:     stConfig,
		tokenizer:    tokenizer,
		accel:        accel,
		wordEmb:      newBERTTrainParam("embeddings.word_embeddings.weight", []int{bertCfg.VocabSize, H}, byRole["token_embeddings"], trainBase),
		posEmb:       newBERTTrainParam("embeddings.position_embeddings.weight", []int{bertCfg.MaxPositionEmbeddings, H}, byRole["position_embeddings"], trainBase),
		ttEmb:        newBERTTrainParam("embeddings.token_type_embeddings.weight", []int{bertCfg.TypeVocabSize, H}, byRole["token_type_embeddings"], trainBase),
		embLNW:       newBERTTrainParam("embeddings.LayerNorm.weight", []int{H}, byRole["embedding_layernorm_weight"], trainBase),
		embLNB:       newBERTTrainParam("embeddings.LayerNorm.bias", []int{H}, byRole["embedding_layernorm_bias"], trainBase),
		layers:       make([]*bertTrainLayer, bertCfg.NumHiddenLayers),
		dflashActive: bertCfg.DFlashConvKernelSize > 0 || len(bertCfg.DFlashTapLayerIDs) > 0,
		loraActive:   cfg.LoRARank > 0,
	}

	for l := 0; l < bertCfg.NumHiddenLayers; l++ {
		rp := fmt.Sprintf("encoder_layer_%d_", l)
		np := fmt.Sprintf("encoder.layer.%d.", l)
		layer := &bertTrainLayer{
			query:        newBERTTrainLinear(np+"attention.self.query", H, H, byRole[rp+"attention_query_weight"], byRole[rp+"attention_query_bias"], trainBase, cfg.LoRARank, cfg.LoRAAlpha, rng),
			key:          newBERTTrainLinear(np+"attention.self.key", H, H, byRole[rp+"attention_key_weight"], byRole[rp+"attention_key_bias"], trainBase, cfg.LoRARank, cfg.LoRAAlpha, rng),
			value:        newBERTTrainLinear(np+"attention.self.value", H, H, byRole[rp+"attention_value_weight"], byRole[rp+"attention_value_bias"], trainBase, cfg.LoRARank, cfg.LoRAAlpha, rng),
			attnOut:      newBERTTrainLinear(np+"attention.output.dense", H, H, byRole[rp+"attention_output_weight"], byRole[rp+"attention_output_bias"], trainBase, cfg.LoRARank, cfg.LoRAAlpha, rng),
			attnLNW:      newBERTTrainParam(np+"attention.output.LayerNorm.weight", []int{H}, byRole[rp+"attention_layernorm_weight"], trainBase),
			attnLNB:      newBERTTrainParam(np+"attention.output.LayerNorm.bias", []int{H}, byRole[rp+"attention_layernorm_bias"], trainBase),
			intermediate: newBERTTrainLinear(np+"intermediate.dense", I, H, byRole[rp+"intermediate_weight"], byRole[rp+"intermediate_bias"], trainBase, 0, 0, rng),
			output:       newBERTTrainLinear(np+"output.dense", H, I, byRole[rp+"output_weight"], byRole[rp+"output_bias"], trainBase, cfg.LoRARank, cfg.LoRAAlpha, rng),
			outLNW:       newBERTTrainParam(np+"output.LayerNorm.weight", []int{H}, byRole[rp+"output_layernorm_weight"], trainBase),
			outLNB:       newBERTTrainParam(np+"output.LayerNorm.bias", []int{H}, byRole[rp+"output_layernorm_bias"], trainBase),
		}
		if bertCfg.DFlashConvKernelSize > 0 {
			k := bertCfg.DFlashConvKernelSize
			numGroups := H / bertCfg.DFlashConvGroupSize
			projOut := 2 * k * numGroups
			abInit := byRole[rp+"attention_conv_base_kernel"]
			if len(abInit) == 0 {
				abInit = initDFlashBaseKernel(k, H, bertCfg.DFlashConvIsBidirectional())
			}
			apInit := byRole[rp+"attention_conv_kernel_proj_weight"]
			if len(apInit) == 0 {
				apInit = make([]float32, projOut*H)
			}
			mbInit := byRole[rp+"mlp_conv_base_kernel"]
			if len(mbInit) == 0 {
				mbInit = initDFlashBaseKernel(k, H, bertCfg.DFlashConvIsBidirectional())
			}
			mpInit := byRole[rp+"mlp_conv_kernel_proj_weight"]
			if len(mpInit) == 0 {
				mpInit = make([]float32, projOut*H)
			}
			layer.attnConvBase = newBERTTrainParam(np+"attention_conv.base_kernel", []int{2, k, H}, abInit, true)
			layer.attnConvProj = newBERTTrainLinear(np+"attention_conv.kernel_proj", projOut, H, apInit, nil, true, 0, 0, rng)
			layer.mlpConvBase = newBERTTrainParam(np+"mlp_conv.base_kernel", []int{2, k, H}, mbInit, true)
			layer.mlpConvProj = newBERTTrainLinear(np+"mlp_conv.kernel_proj", projOut, H, mpInit, nil, true, 0, 0, rng)
		}
		if accel != nil && cfg.LoRARank > 0 {
			layer.query.bindBase(accel)
			layer.key.bindBase(accel)
			layer.value.bindBase(accel)
			layer.attnOut.bindBase(accel)
			layer.intermediate.bindBase(accel)
			layer.output.bindBase(accel)
		}
		tr.layers[l] = layer
	}

	if len(bertCfg.DFlashTapLayerIDs) > 0 {
		m := len(bertCfg.DFlashTapLayerIDs)
		fcW, fcB, normW, normB, gate := initDFlashTapFusionTensors(H, m, rng)
		if v := byRole["dflash_tap_fusion_fc_weight"]; len(v) == H*m*H {
			fcW = v
		}
		if v := byRole["dflash_tap_fusion_fc_bias"]; len(v) == H {
			fcB = v
		}
		if v := byRole["dflash_tap_fusion_norm_weight"]; len(v) == H {
			normW = v
		}
		if v := byRole["dflash_tap_fusion_norm_bias"]; len(v) == H {
			normB = v
		}
		if v := byRole["dflash_tap_fusion_gate"]; len(v) == H {
			gate = v
		}
		tr.tapFC = newBERTTrainLinear("dflash_tap_fusion.fc", H, m*H, fcW, fcB, true, 0, 0, rng)
		tr.tapLNW = newBERTTrainParam("dflash_tap_fusion.norm.weight", []int{H}, normW, true)
		tr.tapLNB = newBERTTrainParam("dflash_tap_fusion.norm.bias", []int{H}, normB, true)
		tr.tapGate = newBERTTrainParam("dflash_tap_fusion.gate", []int{H}, gate, true)
	}

	if cfg.TQBits > 0 && len(cfg.TQBlockDims) > 0 {
		rounds := cfg.TQFwhtRounds
		if rounds <= 0 {
			rounds = 3
		}
		seed := cfg.TQSeed
		if seed == 0 {
			seed = 1337
		}
		rot, err := newBertQATRotation(cfg.TQBlockDims, seed, rounds)
		if err != nil {
			tr.Close()
			return nil, err
		}
		tr.tqRot = rot
	}
	return tr, nil
}

func (c PretrainedBERTTrainConfig) LayerNormEps() float64 { return 1e-12 }

// Close releases any resident GPU accelerator bindings.
func (tr *PretrainedBERTTrainer) Close() {
	if tr == nil || tr.accel == nil {
		return
	}
	for _, l := range tr.layers {
		if l != nil {
			l.query.unbindBase(tr.accel)
			l.key.unbindBase(tr.accel)
			l.value.unbindBase(tr.accel)
			l.attnOut.unbindBase(tr.accel)
			l.intermediate.unbindBase(tr.accel)
			l.output.unbindBase(tr.accel)
		}
	}
	tr.accel.Close()
	tr.accel = nil
}

func (tr *PretrainedBERTTrainer) allParams() []*bertTrainParam {
	params := []*bertTrainParam{tr.wordEmb, tr.posEmb, tr.ttEmb, tr.embLNW, tr.embLNB}
	for _, l := range tr.layers {
		params = append(params, l.query.params()...)
		params = append(params, l.key.params()...)
		params = append(params, l.value.params()...)
		params = append(params, l.attnOut.params()...)
		params = append(params, l.attnLNW, l.attnLNB)
		params = append(params, l.intermediate.params()...)
		params = append(params, l.output.params()...)
		params = append(params, l.outLNW, l.outLNB)
		if l.attnConvBase != nil {
			params = append(params, l.attnConvBase)
			params = append(params, l.attnConvProj.params()...)
			params = append(params, l.mlpConvBase)
			params = append(params, l.mlpConvProj.params()...)
		}
	}
	if tr.tapFC != nil {
		params = append(params, tr.tapFC.params()...)
		params = append(params, tr.tapLNW, tr.tapLNB, tr.tapGate)
	}
	return params
}

func (tr *PretrainedBERTTrainer) trainableParams() []*bertTrainParam {
	all := tr.allParams()
	out := make([]*bertTrainParam, 0, len(all))
	for _, p := range all {
		if p != nil && p.trainable {
			out = append(out, p)
		}
	}
	return out
}

func (tr *PretrainedBERTTrainer) paramCounts() (trainable, total int64) {
	for _, p := range tr.allParams() {
		if p == nil {
			continue
		}
		n := int64(len(p.data))
		total += n
		if p.trainable {
			trainable += n
		}
	}
	return trainable, total
}

func (tr *PretrainedBERTTrainer) zeroGrads() {
	for _, p := range tr.trainableParams() {
		p.zeroGrad()
	}
}

func (tr *PretrainedBERTTrainer) forward(inputIDs, attnMask, tokenTypeIDs []int32, batch, tokens int, training bool) ([]float32, *bertTrainSeqCache, error) {
	H := tr.bertCfg.HiddenSize
	I := tr.bertCfg.IntermediateSize
	heads := tr.bertCfg.NumAttentionHeads
	headDim := H / heads
	eps := tr.bertCfg.LayerNormEps
	if eps == 0 {
		eps = 1e-12
	}
	rows := batch * tokens
	if len(inputIDs) != rows || len(attnMask) != rows || len(tokenTypeIDs) != rows {
		return nil, nil, fmt.Errorf("input shape mismatch: rows=%d", rows)
	}

	embSum := make([]float32, rows*H)
	for b := 0; b < batch; b++ {
		for t := 0; t < tokens; t++ {
			r := b*tokens + t
			tok := int(inputIDs[r])
			tt := int(tokenTypeIDs[r])
			if tok < 0 || tok >= tr.bertCfg.VocabSize {
				return nil, nil, fmt.Errorf("token id %d out of vocab [0,%d)", tok, tr.bertCfg.VocabSize)
			}
			if tt < 0 || tt >= tr.bertCfg.TypeVocabSize {
				return nil, nil, fmt.Errorf("token_type_id %d out of [0,%d)", tt, tr.bertCfg.TypeVocabSize)
			}
			dst := embSum[r*H : (r+1)*H]
			wSrc := tr.wordEmb.data[tok*H : (tok+1)*H]
			pSrc := tr.posEmb.data[t*H : (t+1)*H]
			tSrc := tr.ttEmb.data[tt*H : (tt+1)*H]
			for d := 0; d < H; d++ {
				dst[d] = wSrc[d] + pSrc[d] + tSrc[d]
			}
		}
	}

	hidden, embLNCache := bertTrainLayerNormForward(embSum, rows, H, tr.embLNW.data, tr.embLNB.data, eps)
	cache := &bertTrainSeqCache{
		batch:        batch,
		tokens:       tokens,
		inputIDs:     append([]int32(nil), inputIDs...),
		attnMask:     append([]int32(nil), attnMask...),
		tokenTypeIDs: append([]int32(nil), tokenTypeIDs...),
		embLNCache:   embLNCache,
		layerCaches:  make([]bertTrainLayerCache, len(tr.layers)),
	}

	tapSet := map[int]bool{}
	for _, tid := range tr.bertCfg.DFlashTapLayerIDs {
		tapSet[tid] = true
	}
	var tapped [][]float32
	if len(tapSet) > 0 && tr.dflashActive {
		tapped = make([][]float32, 0, len(tapSet))
	}

	scale := 1.0 / math.Sqrt(float64(headDim))
	for lIdx, l := range tr.layers {
		lc := bertTrainLayerCache{}
		if training {
			lc.input = append([]float32(nil), hidden...)
		}
		useConv := tr.dflashActive && l.attnConvBase != nil && l.attnConvProj != nil
		attnIn := hidden
		if useConv {
			lc.attnDelta, lc.attnProjH = l.attnConvProj.forward(hidden, rows, tr.accel, false)
			attnIn = dflashConvForwardSide(hidden, lc.attnDelta, attnMask, batch, tokens, H, tr.bertCfg.DFlashConvKernelSize, tr.bertCfg.DFlashConvGroupSize, tr.bertCfg.DFlashConvIsBidirectional(), l.attnConvBase.data, 0)
			if training {
				lc.attnIn = attnIn
			}
		}
		q, qH := l.query.forward(attnIn, rows, tr.accel, tr.loraActive)
		k, kH := l.key.forward(attnIn, rows, tr.accel, tr.loraActive)
		v, vH := l.value.forward(attnIn, rows, tr.accel, tr.loraActive)
		if training {
			lc.q, lc.k, lc.v = q, k, v
			lc.qH, lc.kH, lc.vH = qH, kH, vH
		}

		context := make([]float32, rows*H)
		var probs []float32
		if training {
			probs = make([]float32, batch*heads*tokens*tokens)
		}
		bertParallelRanges(batch*heads, func(startBH, endBH int) {
			logits := make([]float64, tokens)
			for bh := startBH; bh < endBH; bh++ {
				b := bh / heads
				h := bh % heads
				bMask := attnMask[b*tokens : (b+1)*tokens]
				hOff := h * headDim
				for qt := 0; qt < tokens; qt++ {
					qVec := q[(b*tokens+qt)*H+hOff : (b*tokens+qt)*H+hOff+headDim]
					maxLogit := math.Inf(-1)
					hasValid := false
					for kt := 0; kt < tokens; kt++ {
						if bMask[kt] == 0 {
							logits[kt] = math.Inf(-1)
							continue
						}
						kVec := k[(b*tokens+kt)*H+hOff : (b*tokens+kt)*H+hOff+headDim]
						var dot float64
						for d := 0; d < headDim; d++ {
							dot += float64(qVec[d]) * float64(kVec[d])
						}
						sc := dot * scale
						logits[kt] = sc
						if !hasValid || sc > maxLogit {
							maxLogit = sc
							hasValid = true
						}
					}
					if !hasValid {
						continue
					}
					var sumExp float64
					for kt := 0; kt < tokens; kt++ {
						if math.IsInf(logits[kt], -1) {
							logits[kt] = 0
						} else {
							logits[kt] = math.Exp(logits[kt] - maxLogit)
							sumExp += logits[kt]
						}
					}
					invSum := 1.0 / sumExp
					ctxDst := context[(b*tokens+qt)*H+hOff : (b*tokens+qt)*H+hOff+headDim]
					var pRow []float32
					if training {
						pRow = probs[((b*heads+h)*tokens+qt)*tokens : ((b*heads+h)*tokens+qt+1)*tokens]
					}
					for kt := 0; kt < tokens; kt++ {
						if bMask[kt] == 0 {
							continue
						}
						w := logits[kt] * invSum
						if training {
							pRow[kt] = float32(w)
						}
						vVec := v[(b*tokens+kt)*H+hOff : (b*tokens+kt)*H+hOff+headDim]
						for d := 0; d < headDim; d++ {
							ctxDst[d] += float32(w) * vVec[d]
						}
					}
				}
			}
		})
		if training {
			lc.attnProbs = probs
			lc.attnContext = context
		}

		attnOutProj, attnOutH := l.attnOut.forward(context, rows, tr.accel, tr.loraActive)
		if training {
			lc.attnOutH = attnOutH
		}
		if useConv {
			if training {
				lc.attnOutPreCnv = append([]float32(nil), attnOutProj...)
			}
			attnOutProj = dflashConvForwardSide(attnOutProj, lc.attnDelta, attnMask, batch, tokens, H, tr.bertCfg.DFlashConvKernelSize, tr.bertCfg.DFlashConvGroupSize, tr.bertCfg.DFlashConvIsBidirectional(), l.attnConvBase.data, 1)
		}
		for i := range attnOutProj {
			attnOutProj[i] += hidden[i]
		}
		attnLayer, attnLNCache := bertTrainLayerNormForward(attnOutProj, rows, H, l.attnLNW.data, l.attnLNB.data, eps)
		if training {
			lc.attnLNCache = attnLNCache
			lc.attnLayer = attnLayer
		}

		mlpIn := attnLayer
		if useConv {
			lc.mlpDelta, lc.mlpProjH = l.mlpConvProj.forward(attnLayer, rows, tr.accel, false)
			mlpIn = dflashConvForwardSide(attnLayer, lc.mlpDelta, attnMask, batch, tokens, H, tr.bertCfg.DFlashConvKernelSize, tr.bertCfg.DFlashConvGroupSize, tr.bertCfg.DFlashConvIsBidirectional(), l.mlpConvBase.data, 0)
			if training {
				lc.mlpIn = mlpIn
			}
		}
		interPre, interH := l.intermediate.forward(mlpIn, rows, tr.accel, false)
		activated := make([]float32, len(interPre))
		bertParallelRanges(rows, func(startR, endR int) {
			for idx := startR * I; idx < endR*I; idx++ {
				v := interPre[idx]
				activated[idx] = float32(0.5 * float64(v) * (1.0 + math.Erf(float64(v)/math.Sqrt2)))
			}
		})
		if training {
			lc.interPre = interPre
			lc.interH = interH
			lc.activated = activated
		}
		ffnOut, ffnOutH := l.output.forward(activated, rows, tr.accel, tr.loraActive)
		if training {
			lc.ffnOutH = ffnOutH
		}
		if useConv {
			if training {
				lc.ffnOutPreCnv = append([]float32(nil), ffnOut...)
			}
			ffnOut = dflashConvForwardSide(ffnOut, lc.mlpDelta, attnMask, batch, tokens, H, tr.bertCfg.DFlashConvKernelSize, tr.bertCfg.DFlashConvGroupSize, tr.bertCfg.DFlashConvIsBidirectional(), l.mlpConvBase.data, 1)
		}
		for i := range ffnOut {
			ffnOut[i] += attnLayer[i]
		}
		layerOut, outLNCache := bertTrainLayerNormForward(ffnOut, rows, H, l.outLNW.data, l.outLNB.data, eps)
		if training {
			lc.outLNCache = outLNCache
		}
		hidden = layerOut
		if training {
			cache.layerCaches[lIdx] = lc
		}
		if tapped != nil && tapSet[lIdx] {
			snap := make([]float32, len(hidden))
			copy(snap, hidden)
			tapped = append(tapped, snap)
		}
	}

	if tapped != nil && tr.tapFC != nil && tr.dflashActive {
		if training {
			cache.tapped = tapped
			cache.preFusion = hidden
		}
		fused, tapCache := dflashTapFusionForward(hidden, tapped, rows, H, tr.tapFC.w.data, tr.tapFC.b.data, tr.tapLNW.data, tr.tapLNB.data, tr.tapGate.data, eps)
		hidden = fused
		if training {
			cache.tapCache = tapCache
			cache.tapEnabled = true
		}
	}

	pooled := make([]float32, batch*H)
	activeCounts := make([]int, batch)
	if tr.cfg.Pooling == "cls" {
		for b := 0; b < batch; b++ {
			copy(pooled[b*H:(b+1)*H], hidden[b*tokens*H:b*tokens*H+H])
			activeCounts[b] = 1
		}
	} else {
		for b := 0; b < batch; b++ {
			cnt := 0
			dst := pooled[b*H : (b+1)*H]
			for t := 0; t < tokens; t++ {
				if attnMask[b*tokens+t] == 0 {
					continue
				}
				cnt++
				src := hidden[(b*tokens+t)*H : (b*tokens+t+1)*H]
				for d := 0; d < H; d++ {
					dst[d] += src[d]
				}
			}
			if cnt > 0 {
				inv := float32(1.0 / float64(cnt))
				for d := 0; d < H; d++ {
					dst[d] *= inv
				}
			}
			activeCounts[b] = cnt
		}
	}
	normalized := make([]float32, batch*H)
	norms := make([]float32, batch)
	for b := 0; b < batch; b++ {
		p := pooled[b*H : (b+1)*H]
		nrm := vectorNorm(p)
		norms[b] = nrm
		if nrm > 0 {
			for d := 0; d < H; d++ {
				normalized[b*H+d] = p[d] / nrm
			}
		}
	}
	if training {
		cache.pooled = pooled
		cache.norms = norms
		cache.normalized = normalized
		cache.activeCounts = activeCounts
	}
	return normalized, cache, nil
}

func (tr *PretrainedBERTTrainer) backward(gradNormed []float32, cache *bertTrainSeqCache) {
	H := tr.bertCfg.HiddenSize
	heads := tr.bertCfg.NumAttentionHeads
	headDim := H / heads
	batch, tokens := cache.batch, cache.tokens
	rows := batch * tokens
	I := tr.bertCfg.IntermediateSize
	trainBase := tr.cfg.LoRARank == 0

	// L2 normalization backward
	gradPooled := make([]float32, batch*H)
	for b := 0; b < batch; b++ {
		nrm := cache.norms[b]
		if nrm == 0 {
			continue
		}
		base := b * H
		var dotYG float64
		for d := 0; d < H; d++ {
			dotYG += float64(cache.normalized[base+d]) * float64(gradNormed[base+d])
		}
		for d := 0; d < H; d++ {
			gradPooled[base+d] = float32((float64(gradNormed[base+d]) - float64(cache.normalized[base+d])*dotYG) / float64(nrm))
		}
	}

	// Pooling backward
	gradHidden := make([]float32, rows*H)
	if tr.cfg.Pooling == "cls" {
		for b := 0; b < batch; b++ {
			copy(gradHidden[b*tokens*H:b*tokens*H+H], gradPooled[b*H:(b+1)*H])
		}
	} else {
		for b := 0; b < batch; b++ {
			cnt := cache.activeCounts[b]
			if cnt <= 0 {
				continue
			}
			inv := float32(1.0 / float64(cnt))
			gp := gradPooled[b*H : (b+1)*H]
			for t := 0; t < tokens; t++ {
				if cache.attnMask[b*tokens+t] == 0 {
					continue
				}
				dst := gradHidden[(b*tokens+t)*H : (b*tokens+t+1)*H]
				for d := 0; d < H; d++ {
					dst[d] = gp[d] * inv
				}
			}
		}
	}

	var gradTaps [][]float32
	tapSlot := map[int]int{}
	if cache.tapEnabled && tr.tapFC != nil {
		gradHidden, gradTaps = dflashTapFusionBackward(
			gradHidden,
			cache.tapCache,
			rows,
			H,
			tr.tapFC.w.data,
			tr.tapLNW.data,
			tr.tapFC.w.grad,
			tr.tapFC.b.grad,
			tr.tapLNW.grad,
			tr.tapLNB.grad,
			tr.tapGate.grad,
		)
		for m, lid := range tr.bertCfg.DFlashTapLayerIDs {
			tapSlot[lid] = m
		}
	}

	scale := 1.0 / math.Sqrt(float64(headDim))
	for lIdx := len(tr.layers) - 1; lIdx >= 0; lIdx-- {
		if slot, ok := tapSlot[lIdx]; ok && slot < len(gradTaps) {
			addFloat32Slice(gradHidden, gradTaps[slot])
		}
		l := tr.layers[lIdx]
		lc := &cache.layerCaches[lIdx]
		useConv := tr.dflashActive && l.attnConvBase != nil && l.attnConvProj != nil

		gradOutRes := bertTrainLayerNormBackward(gradHidden, lc.outLNCache, l.outLNW.data, l.outLNW.grad, l.outLNB.grad, rows, H, trainBase)
		gradAttnLayer := append([]float32(nil), gradOutRes...)
		gradFFNOut := gradOutRes
		var gradMLPDelta []float32
		if useConv {
			gradMLPDelta = make([]float32, len(lc.mlpDelta))
			gradFFNOut = dflashConvBackwardSide(gradOutRes, lc.ffnOutPreCnv, lc.mlpDelta, cache.attnMask, batch, tokens, H, tr.bertCfg.DFlashConvKernelSize, tr.bertCfg.DFlashConvGroupSize, tr.bertCfg.DFlashConvIsBidirectional(), l.mlpConvBase.data, 1, l.mlpConvBase.grad, gradMLPDelta)
		}
		gradActivated := l.output.backward(gradFFNOut, lc.activated, lc.ffnOutH, rows, tr.accel, tr.loraActive)
		gradInterPre := make([]float32, rows*I)
		bertParallelRanges(rows, func(startR, endR int) {
			for idx := startR * I; idx < endR*I; idx++ {
				gradInterPre[idx] = gradActivated[idx] * exactGELUGrad(lc.interPre[idx])
			}
		})
		mlpIn := lc.attnLayer
		if useConv {
			mlpIn = lc.mlpIn
		}
		gradMLPIn := l.intermediate.backward(gradInterPre, mlpIn, lc.interH, rows, tr.accel, false)
		if useConv {
			gradFromSide0 := dflashConvBackwardSide(gradMLPIn, lc.attnLayer, lc.mlpDelta, cache.attnMask, batch, tokens, H, tr.bertCfg.DFlashConvKernelSize, tr.bertCfg.DFlashConvGroupSize, tr.bertCfg.DFlashConvIsBidirectional(), l.mlpConvBase.data, 0, l.mlpConvBase.grad, gradMLPDelta)
			addFloat32Slice(gradAttnLayer, gradFromSide0)
			gradCtrl := l.mlpConvProj.backward(gradMLPDelta, lc.attnLayer, lc.mlpProjH, rows, tr.accel, false)
			addFloat32Slice(gradAttnLayer, gradCtrl)
		} else {
			addFloat32Slice(gradAttnLayer, gradMLPIn)
		}

		gradAttnRes := bertTrainLayerNormBackward(gradAttnLayer, lc.attnLNCache, l.attnLNW.data, l.attnLNW.grad, l.attnLNB.grad, rows, H, trainBase)
		gradIn := append([]float32(nil), gradAttnRes...)
		gradAttnOut := gradAttnRes
		var gradAttnDelta []float32
		if useConv {
			gradAttnDelta = make([]float32, len(lc.attnDelta))
			gradAttnOut = dflashConvBackwardSide(gradAttnRes, lc.attnOutPreCnv, lc.attnDelta, cache.attnMask, batch, tokens, H, tr.bertCfg.DFlashConvKernelSize, tr.bertCfg.DFlashConvGroupSize, tr.bertCfg.DFlashConvIsBidirectional(), l.attnConvBase.data, 1, l.attnConvBase.grad, gradAttnDelta)
		}

		gradContext := l.attnOut.backward(gradAttnOut, lc.attnContext, lc.attnOutH, rows, tr.accel, tr.loraActive)
		gradQ := make([]float32, rows*H)
		gradK := make([]float32, rows*H)
		gradV := make([]float32, rows*H)
		bertParallelRanges(batch*heads, func(startBH, endBH int) {
			gradScores := make([]float64, tokens)
			for bh := startBH; bh < endBH; bh++ {
				b := bh / heads
				h := bh % heads
				bMask := cache.attnMask[b*tokens : (b+1)*tokens]
				hOff := h * headDim
				for qt := 0; qt < tokens; qt++ {
					gCtx := gradContext[(b*tokens+qt)*H+hOff : (b*tokens+qt)*H+hOff+headDim]
					pRow := lc.attnProbs[((b*heads+h)*tokens+qt)*tokens : ((b*heads+h)*tokens+qt+1)*tokens]
					var dotSP float64
					for kt := 0; kt < tokens; kt++ {
						if bMask[kt] == 0 {
							gradScores[kt] = 0
							continue
						}
						vVec := lc.v[(b*tokens+kt)*H+hOff : (b*tokens+kt)*H+hOff+headDim]
						var s float64
						for d := 0; d < headDim; d++ {
							s += float64(gCtx[d]) * float64(vVec[d])
						}
						gradScores[kt] = s
						dotSP += float64(pRow[kt]) * s
						gV := gradV[(b*tokens+kt)*H+hOff : (b*tokens+kt)*H+hOff+headDim]
						pw := pRow[kt]
						for d := 0; d < headDim; d++ {
							gV[d] += pw * gCtx[d]
						}
					}
					gQ := gradQ[(b*tokens+qt)*H+hOff : (b*tokens+qt)*H+hOff+headDim]
					for kt := 0; kt < tokens; kt++ {
						if bMask[kt] == 0 {
							continue
						}
						gPre := float64(pRow[kt]) * (gradScores[kt] - dotSP) * scale
						kVec := lc.k[(b*tokens+kt)*H+hOff : (b*tokens+kt)*H+hOff+headDim]
						qVec := lc.q[(b*tokens+qt)*H+hOff : (b*tokens+qt)*H+hOff+headDim]
						gK := gradK[(b*tokens+kt)*H+hOff : (b*tokens+kt)*H+hOff+headDim]
						for d := 0; d < headDim; d++ {
							gQ[d] += float32(gPre * float64(kVec[d]))
							gK[d] += float32(gPre * float64(qVec[d]))
						}
					}
				}
			}
		})

		attnIn := lc.input
		if useConv {
			attnIn = lc.attnIn
		}
		gAttnIn := l.query.backward(gradQ, attnIn, lc.qH, rows, tr.accel, tr.loraActive)
		addFloat32Slice(gAttnIn, l.key.backward(gradK, attnIn, lc.kH, rows, tr.accel, tr.loraActive))
		addFloat32Slice(gAttnIn, l.value.backward(gradV, attnIn, lc.vH, rows, tr.accel, tr.loraActive))
		if useConv {
			gSide0 := dflashConvBackwardSide(gAttnIn, lc.input, lc.attnDelta, cache.attnMask, batch, tokens, H, tr.bertCfg.DFlashConvKernelSize, tr.bertCfg.DFlashConvGroupSize, tr.bertCfg.DFlashConvIsBidirectional(), l.attnConvBase.data, 0, l.attnConvBase.grad, gradAttnDelta)
			addFloat32Slice(gradIn, gSide0)
			gCtrl := l.attnConvProj.backward(gradAttnDelta, lc.input, lc.attnProjH, rows, tr.accel, false)
			addFloat32Slice(gradIn, gCtrl)
		} else {
			addFloat32Slice(gradIn, gAttnIn)
		}
		gradHidden = gradIn
	}

	if !trainBase {
		return
	}
	gradEmbSum := bertTrainLayerNormBackward(gradHidden, cache.embLNCache, tr.embLNW.data, tr.embLNW.grad, tr.embLNB.grad, rows, H, true)
	for b := 0; b < batch; b++ {
		for t := 0; t < tokens; t++ {
			r := b*tokens + t
			tok := int(cache.inputIDs[r])
			tt := int(cache.tokenTypeIDs[r])
			gRow := gradEmbSum[r*H : (r+1)*H]
			gw := tr.wordEmb.grad[tok*H : (tok+1)*H]
			gp := tr.posEmb.grad[t*H : (t+1)*H]
			gt := tr.ttEmb.grad[tt*H : (tt+1)*H]
			for d := 0; d < H; d++ {
				v := gRow[d]
				gw[d] += v
				gp[d] += v
				gt[d] += v
			}
		}
	}
}

func (tr *PretrainedBERTTrainer) lrForStep(step, totalSteps, warmupSteps int) float64 {
	if totalSteps <= 0 {
		totalSteps = 1
	}
	var ratio float64
	if warmupSteps > 0 && step < warmupSteps {
		ratio = float64(step+1) / float64(warmupSteps)
	} else {
		decaySteps := totalSteps - warmupSteps
		if decaySteps < 1 {
			decaySteps = 1
		}
		progress := float64(step-warmupSteps) / float64(decaySteps)
		if progress > 1 {
			progress = 1
		}
		cosine := 0.5 * (1.0 + math.Cos(math.Pi*progress))
		ratio = 0.1 + 0.9*cosine
	}
	return tr.cfg.LR * ratio
}

func (tr *PretrainedBERTTrainer) adamWStep(lr float64) {
	tr.step++
	trainable := tr.trainableParams()
	var sqNorm float64
	for _, p := range trainable {
		for _, g := range p.grad {
			sqNorm += float64(g) * float64(g)
		}
	}
	clipScale := 1.0
	if tr.cfg.GradClip > 0 && sqNorm > 0 {
		norm := math.Sqrt(sqNorm)
		if norm > tr.cfg.GradClip {
			clipScale = tr.cfg.GradClip / norm
		}
	}
	const beta1, beta2, eps = 0.9, 0.999, 1e-8
	bc1 := 1.0 - math.Pow(beta1, float64(tr.step))
	bc2 := 1.0 - math.Pow(beta2, float64(tr.step))
	wd := tr.cfg.WeightDecay
	for _, p := range trainable {
		for i := range p.data {
			g := float64(p.grad[i]) * clipScale
			m1 := beta1*float64(p.m1[i]) + (1.0-beta1)*g
			m2 := beta2*float64(p.m2[i]) + (1.0-beta2)*g*g
			p.m1[i] = float32(m1)
			p.m2[i] = float32(m2)
			mHat := m1 / bc1
			vHat := m2 / bc2
			w := float64(p.data[i])
			w -= lr * (wd*w + mHat/(math.Sqrt(vHat)+eps))
			p.data[i] = float32(w)
		}
	}
}

type bertQATBand struct {
	dim    int
	offset int
	bits   int
	rounds []bertQATRound
}

type bertQATRound struct {
	perm    []int
	invPerm []int
	s1, s2  []float32
}

type bertQATRotation struct {
	totalDim int
	bands    []bertQATBand
}

func newBertQATRotation(blockDims []int, seed int64, rounds int) (*bertQATRotation, error) {
	if rounds < 1 {
		rounds = 3
	}
	rot := &bertQATRotation{bands: make([]bertQATBand, 0, len(blockDims))}
	off := 0
	for bIdx, bdim := range blockDims {
		if bdim <= 0 || bdim&(bdim-1) != 0 {
			return nil, fmt.Errorf("tq_block_dims entry %d (%d) must be a positive power of two", bIdx, bdim)
		}
		rng := rand.New(rand.NewSource(seed ^ int64((bIdx+1)*0x9E3779B97F4A)))
		band := bertQATBand{dim: bdim, offset: off, rounds: make([]bertQATRound, rounds)}
		for r := 0; r < rounds; r++ {
			perm := rng.Perm(bdim)
			inv := make([]int, bdim)
			for i, p := range perm {
				inv[p] = i
			}
			s1 := make([]float32, bdim)
			s2 := make([]float32, bdim)
			for i := 0; i < bdim; i++ {
				if rng.Intn(2) == 0 {
					s1[i] = -1
				} else {
					s1[i] = 1
				}
				if rng.Intn(2) == 0 {
					s2[i] = -1
				} else {
					s2[i] = 1
				}
			}
			band.rounds[r] = bertQATRound{perm: perm, invPerm: inv, s1: s1, s2: s2}
		}
		rot.bands = append(rot.bands, band)
		off += bdim
	}
	rot.totalDim = off
	return rot, nil
}

func fwhtInPlace(x []float32) {
	n := len(x)
	for step := 1; step < n; step <<= 1 {
		for i := 0; i < n; i += step << 1 {
			for j := 0; j < step; j++ {
				a := x[i+j]
				b := x[i+j+step]
				x[i+j] = a + b
				x[i+j+step] = a - b
			}
		}
	}
	scale := float32(1.0 / math.Sqrt(float64(n)))
	for i := range x {
		x[i] *= scale
	}
}

func (r *bertQATRotation) applySTE(x []float32, batch, dim int, defaultBits int, bandBits []int) []float32 {
	out := make([]float32, batch*dim)
	if r == nil || r.totalDim != dim {
		copy(out, x)
		return out
	}
	for b := 0; b < batch; b++ {
		src := x[b*dim : (b+1)*dim]
		dst := out[b*dim : (b+1)*dim]
		var sq float64
		for bi, band := range r.bands {
			bits := defaultBits
			if bi < len(bandBits) {
				bits = bandBits[bi]
			}
			levels := float64((int(1) << uint(bits)) - 1)
			bound := 3.5 / math.Sqrt(float64(band.dim))
			step := (2.0 * bound) / levels
			vec := append([]float32(nil), src[band.offset:band.offset+band.dim]...)
			tmp := make([]float32, band.dim)
			for _, rd := range band.rounds {
				for i, p := range rd.perm {
					tmp[i] = vec[p] * rd.s1[i]
				}
				fwhtInPlace(tmp)
				for i := range vec {
					vec[i] = tmp[i] * rd.s2[i]
				}
			}
			for i := range vec {
				v := float64(vec[i])
				if v < -bound {
					v = -bound
				} else if v > bound {
					v = bound
				}
				q := math.Round((v+bound)/step)*step - bound
				vec[i] = float32(q)
			}
			for ri := len(band.rounds) - 1; ri >= 0; ri-- {
				rd := band.rounds[ri]
				for i := range vec {
					tmp[i] = vec[i] * rd.s2[i]
				}
				fwhtInPlace(tmp)
				for i, p := range rd.perm {
					vec[p] = tmp[i] * rd.s1[i]
				}
			}
			for i, v := range vec {
				dst[band.offset+i] = v
				sq += float64(v) * float64(v)
			}
		}
		if nrm := float32(math.Sqrt(sq)); nrm > 0 {
			for d := 0; d < dim; d++ {
				dst[d] /= nrm
			}
		}
	}
	return out
}

func bertL2NormPrefixForwardAndBackward(emb []float32, batch, fullDim, prefixDim int, gradNormed []float32, gradFull []float32) ([]float32, bool) {
	if gradNormed == nil {
		out := make([]float32, batch*prefixDim)
		for b := 0; b < batch; b++ {
			src := emb[b*fullDim : b*fullDim+prefixDim]
			nrm := vectorNorm(src)
			if nrm > 0 {
				for d := 0; d < prefixDim; d++ {
					out[b*prefixDim+d] = src[d] / nrm
				}
			}
		}
		return out, true
	}
	for b := 0; b < batch; b++ {
		src := emb[b*fullDim : b*fullDim+prefixDim]
		nrm := vectorNorm(src)
		if nrm == 0 {
			continue
		}
		gn := gradNormed[b*prefixDim : (b+1)*prefixDim]
		gf := gradFull[b*fullDim : b*fullDim+prefixDim]
		var dotYG float64
		for d := 0; d < prefixDim; d++ {
			dotYG += (float64(src[d]) / float64(nrm)) * float64(gn[d])
		}
		for d := 0; d < prefixDim; d++ {
			yd := float64(src[d]) / float64(nrm)
			gf[d] += float32((float64(gn[d]) - yd*dotYG) / float64(nrm))
		}
	}
	return nil, true
}

// computeBERTDistillLosses calculates averaged multi-prefix Matryoshka
// InfoNCE + MarginMSE + listwise KL + isotropy loss and exact gradients wrt Q, P, N.
func computeBERTDistillLosses(
	qEmb, pEmb, nEmb []float32,
	bsz, kNegs, dim int,
	tPos, tNegs []float64,
	mrlDims []int,
	temp, marginW, klW, isoW float64,
) (loss float64, gradQ, gradP, gradN []float32) {
	validDims := make([]int, 0, len(mrlDims))
	for _, d := range mrlDims {
		if d > 0 && d <= dim {
			validDims = append(validDims, d)
		}
	}
	if len(validDims) == 0 {
		validDims = []int{dim}
	}
	if temp < 1e-4 {
		temp = 1e-4
	}
	gradQ = make([]float32, bsz*dim)
	gradP = make([]float32, bsz*dim)
	if kNegs > 0 {
		gradN = make([]float32, bsz*kNegs*dim)
	}
	dimW := 1.0 / float64(len(validDims))

	// Teacher targets when hard negatives are present.
	var tMargins []float64
	var tProbs []float64
	if kNegs > 0 && (marginW > 0 || klW > 0) {
		tMargins = make([]float64, bsz*kNegs)
		tProbs = make([]float64, bsz*(1+kNegs))
		for b := 0; b < bsz; b++ {
			pProb := 1.0 / (1.0 + math.Exp(-tPos[b]))
			maxT := tPos[b] / 2.0
			for k := 0; k < kNegs; k++ {
				nProb := 1.0 / (1.0 + math.Exp(-tNegs[b*kNegs+k]))
				tMargins[b*kNegs+k] = pProb - nProb
				if v := tNegs[b*kNegs+k] / 2.0; v > maxT {
					maxT = v
				}
			}
			var sumT float64
			tProbs[b*(1+kNegs)] = math.Exp(tPos[b]/2.0 - maxT)
			sumT += tProbs[b*(1+kNegs)]
			for k := 0; k < kNegs; k++ {
				e := math.Exp(tNegs[b*kNegs+k]/2.0 - maxT)
				tProbs[b*(1+kNegs)+1+k] = e
				sumT += e
			}
			for j := 0; j <= kNegs; j++ {
				tProbs[b*(1+kNegs)+j] /= sumT
			}
		}
	}

	for _, d := range validDims {
		qd, _ := bertL2NormPrefixForwardAndBackward(qEmb, bsz, dim, d, nil, nil)
		pd, _ := bertL2NormPrefixForwardAndBackward(pEmb, bsz, dim, d, nil, nil)
		var nd []float32
		if kNegs > 0 {
			nd, _ = bertL2NormPrefixForwardAndBackward(nEmb, bsz*kNegs, dim, d, nil, nil)
		}
		gqd := make([]float32, bsz*d)
		gpd := make([]float32, bsz*d)
		var gnd []float32
		if kNegs > 0 {
			gnd = make([]float32, bsz*kNegs*d)
		}

		// 1. InfoNCE over in-batch positives (B) + hard negatives (K)
		cols := bsz + kNegs
		probs := make([]float64, bsz*cols)
		for i := 0; i < bsz; i++ {
			qr := qd[i*d : (i+1)*d]
			maxL := math.Inf(-1)
			logits := make([]float64, cols)
			for j := 0; j < bsz; j++ {
				pr := pd[j*d : (j+1)*d]
				var dot float64
				for x := 0; x < d; x++ {
					dot += float64(qr[x]) * float64(pr[x])
				}
				logits[j] = dot / temp
				if logits[j] > maxL {
					maxL = logits[j]
				}
			}
			for k := 0; k < kNegs; k++ {
				nr := nd[(i*kNegs+k)*d : (i*kNegs+k+1)*d]
				var dot float64
				for x := 0; x < d; x++ {
					dot += float64(qr[x]) * float64(nr[x])
				}
				logits[bsz+k] = dot / temp
				if logits[bsz+k] > maxL {
					maxL = logits[bsz+k]
				}
			}
			var sumE float64
			for c := 0; c < cols; c++ {
				probs[i*cols+c] = math.Exp(logits[c] - maxL)
				sumE += probs[i*cols+c]
			}
			for c := 0; c < cols; c++ {
				probs[i*cols+c] /= sumE
			}
			loss += dimW * (-math.Log(math.Max(probs[i*cols+i], 1e-12))) / float64(bsz)
			gScale := dimW / (float64(bsz) * temp)
			for j := 0; j < bsz; j++ {
				g := probs[i*cols+j]
				if j == i {
					g -= 1.0
				}
				gw := gScale * g
				pr := pd[j*d : (j+1)*d]
				gq := gqd[i*d : (i+1)*d]
				gp := gpd[j*d : (j+1)*d]
				for x := 0; x < d; x++ {
					gq[x] += float32(gw * float64(pr[x]))
					gp[x] += float32(gw * float64(qr[x]))
				}
			}
			for k := 0; k < kNegs; k++ {
				gw := gScale * probs[i*cols+bsz+k]
				nr := nd[(i*kNegs+k)*d : (i*kNegs+k+1)*d]
				gq := gqd[i*d : (i+1)*d]
				gn := gnd[(i*kNegs+k)*d : (i*kNegs+k+1)*d]
				for x := 0; x < d; x++ {
					gq[x] += float32(gw * float64(nr[x]))
					gn[x] += float32(gw * float64(qr[x]))
				}
			}
		}

		// 2. MarginMSE and Listwise KL
		if kNegs > 0 && (marginW > 0 || klW > 0) {
			for i := 0; i < bsz; i++ {
				qr := qd[i*d : (i+1)*d]
				pr := pd[i*d : (i+1)*d]
				gq := gqd[i*d : (i+1)*d]
				gp := gpd[i*d : (i+1)*d]
				var posSim float64
				for x := 0; x < d; x++ {
					posSim += float64(qr[x]) * float64(pr[x])
				}
				negSims := make([]float64, kNegs)
				for k := 0; k < kNegs; k++ {
					nr := nd[(i*kNegs+k)*d : (i*kNegs+k+1)*d]
					var s float64
					for x := 0; x < d; x++ {
						s += float64(qr[x]) * float64(nr[x])
					}
					negSims[k] = s
				}
				if marginW > 0 {
					mseScale := (dimW * marginW) / float64(bsz*kNegs)
					for k := 0; k < kNegs; k++ {
						diff := (posSim - negSims[k]) - tMargins[i*kNegs+k]
						loss += mseScale * diff * diff
						gDiff := 2.0 * mseScale * diff
						nr := nd[(i*kNegs+k)*d : (i*kNegs+k+1)*d]
						gn := gnd[(i*kNegs+k)*d : (i*kNegs+k+1)*d]
						for x := 0; x < d; x++ {
							gq[x] += float32(gDiff * (float64(pr[x]) - float64(nr[x])))
							gp[x] += float32(gDiff * float64(qr[x]))
							gn[x] -= float32(gDiff * float64(qr[x]))
						}
					}
				}
				if klW > 0 {
					sLogits := make([]float64, 1+kNegs)
					sLogits[0] = posSim / temp
					maxS := sLogits[0]
					for k := 0; k < kNegs; k++ {
						sLogits[1+k] = negSims[k] / temp
						if sLogits[1+k] > maxS {
							maxS = sLogits[1+k]
						}
					}
					var sumS float64
					sProbs := make([]float64, 1+kNegs)
					for j := 0; j <= kNegs; j++ {
						sProbs[j] = math.Exp(sLogits[j] - maxS)
						sumS += sProbs[j]
					}
					klScale := (dimW * klW) / float64(bsz)
					for j := 0; j <= kNegs; j++ {
						sProbs[j] /= sumS
						tp := tProbs[i*(1+kNegs)+j]
						if tp > 0 {
							loss += klScale * tp * (math.Log(math.Max(tp, 1e-12)) - math.Log(math.Max(sProbs[j], 1e-12)))
						}
					}
					gPos := (klScale / temp) * (sProbs[0] - tProbs[i*(1+kNegs)])
					for x := 0; x < d; x++ {
						gq[x] += float32(gPos * float64(pr[x]))
						gp[x] += float32(gPos * float64(qr[x]))
					}
					for k := 0; k < kNegs; k++ {
						gNeg := (klScale / temp) * (sProbs[1+k] - tProbs[i*(1+kNegs)+1+k])
						nr := nd[(i*kNegs+k)*d : (i*kNegs+k+1)*d]
						gn := gnd[(i*kNegs+k)*d : (i*kNegs+k+1)*d]
						for x := 0; x < d; x++ {
							gq[x] += float32(gNeg * float64(nr[x]))
							gn[x] += float32(gNeg * float64(qr[x]))
						}
					}
				}
			}
		}

		// 3. Isotropy penalty on [qd, pd]
		if isoW > 0 {
			meanCol := make([]float64, d)
			nVecs := float64(2 * bsz)
			for i := 0; i < bsz; i++ {
				for x := 0; x < d; x++ {
					meanCol[x] += float64(qd[i*d+x]) + float64(pd[i*d+x])
				}
			}
			for x := 0; x < d; x++ {
				meanCol[x] /= nVecs
				loss += dimW * isoW * meanCol[x] * meanCol[x]
			}
			gIso := 2.0 * dimW * isoW / nVecs
			for i := 0; i < bsz; i++ {
				for x := 0; x < d; x++ {
					dv := float32(gIso * meanCol[x])
					gqd[i*d+x] += dv
					gpd[i*d+x] += dv
				}
			}
		}

		bertL2NormPrefixForwardAndBackward(qEmb, bsz, dim, d, gqd, gradQ)
		bertL2NormPrefixForwardAndBackward(pEmb, bsz, dim, d, gpd, gradP)
		if kNegs > 0 {
			bertL2NormPrefixForwardAndBackward(nEmb, bsz*kNegs, dim, d, gnd, gradN)
		}
	}
	return loss, gradQ, gradP, gradN
}

func loadBERTDistillRows(cachePath string, maxRows int) ([]BERTDistillRow, error) {
	if cachePath == "" {
		return nil, fmt.Errorf("teacher_cache_path is required")
	}
	info, err := os.Stat(cachePath)
	if err != nil {
		return nil, err
	}
	var files []string
	if info.IsDir() {
		matches, _ := filepath.Glob(filepath.Join(cachePath, "teacher_cache_shard_*.jsonl"))
		if len(matches) == 0 {
			matches, _ = filepath.Glob(filepath.Join(cachePath, "*.jsonl"))
		}
		sort.Strings(matches)
		files = matches
	} else {
		files = []string{cachePath}
	}
	if len(files) == 0 {
		return nil, fmt.Errorf("no .jsonl shards found at %q", cachePath)
	}
	rows := make([]BERTDistillRow, 0, 1024)
	for _, fpath := range files {
		f, err := os.Open(fpath)
		if err != nil {
			return nil, err
		}
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 64*1024), 16*1024*1024)
		for sc.Scan() {
			line := strings.TrimSpace(sc.Text())
			if line == "" {
				continue
			}
			var r BERTDistillRow
			if err := json.Unmarshal([]byte(line), &r); err != nil {
				_ = f.Close()
				return nil, fmt.Errorf("parse %s: %w", fpath, err)
			}
			if strings.TrimSpace(r.Query) == "" || strings.TrimSpace(r.Positive) == "" {
				continue
			}
			rows = append(rows, r)
			if maxRows > 0 && len(rows) >= maxRows {
				_ = f.Close()
				return rows, nil
			}
		}
		if err := sc.Err(); err != nil {
			_ = f.Close()
			return nil, err
		}
		_ = f.Close()
	}
	if len(rows) == 0 {
		return nil, fmt.Errorf("loaded 0 training rows from %q", cachePath)
	}
	return rows, nil
}

func tokenizeBERTBatch(tok *HFWordPieceTokenizer, texts []string, maxLen int) (ids, mask, tt []int32, tokens int, err error) {
	if len(texts) == 0 {
		return nil, nil, nil, 0, nil
	}
	encs := make([][]int32, len(texts))
	maxT := 0
	for i, text := range texts {
		enc, err := tok.Encode(text, HFWordPieceEncodeOptions{MaxLength: maxLen})
		if err != nil {
			return nil, nil, nil, 0, err
		}
		encs[i] = enc.IDs
		if len(enc.IDs) > maxT {
			maxT = len(enc.IDs)
		}
	}
	if maxT < 1 {
		maxT = 1
	}
	B := len(texts)
	ids = make([]int32, B*maxT)
	mask = make([]int32, B*maxT)
	tt = make([]int32, B*maxT)
	for b, seq := range encs {
		for t, id := range seq {
			ids[b*maxT+t] = id
			mask[b*maxT+t] = 1
		}
	}
	return ids, mask, tt, maxT, nil
}

const bertTrainMicroBatch = 16

func (tr *PretrainedBERTTrainer) encodeTextsChunked(texts []string, chunkSize int) ([]float32, error) {
	if len(texts) == 0 {
		return nil, nil
	}
	if chunkSize <= 0 {
		chunkSize = len(texts)
	}
	H := tr.bertCfg.HiddenSize
	out := make([]float32, len(texts)*H)
	for start := 0; start < len(texts); start += chunkSize {
		end := start + chunkSize
		if end > len(texts) {
			end = len(texts)
		}
		ids, mask, tt, tokens, err := tokenizeBERTBatch(tr.tokenizer, texts[start:end], tr.cfg.MaxLength)
		if err != nil {
			return nil, err
		}
		emb, _, err := tr.forward(ids, mask, tt, end-start, tokens, false)
		if err != nil {
			return nil, err
		}
		copy(out[start*H:end*H], emb)
	}
	return out, nil
}

func (tr *PretrainedBERTTrainer) backwardTextsChunked(texts []string, grads []float32, chunkSize int) error {
	if len(texts) == 0 {
		return nil
	}
	if chunkSize <= 0 {
		chunkSize = len(texts)
	}
	H := tr.bertCfg.HiddenSize
	for start := 0; start < len(texts); start += chunkSize {
		end := start + chunkSize
		if end > len(texts) {
			end = len(texts)
		}
		ids, mask, tt, tokens, err := tokenizeBERTBatch(tr.tokenizer, texts[start:end], tr.cfg.MaxLength)
		if err != nil {
			return err
		}
		_, cache, err := tr.forward(ids, mask, tt, end-start, tokens, true)
		if err != nil {
			return err
		}
		tr.backward(grads[start*H:end*H], cache)
	}
	return nil
}

// TrainOneBatch runs a single optimization step over a slice of teacher rows
// using gradient-checkpointed micro-batching so large negative pools fit
// comfortably within memory without changing the exact full-batch gradient.
func (tr *PretrainedBERTTrainer) TrainOneBatch(batch []BERTDistillRow, lr float64, useQAT bool) (float64, error) {
	if len(batch) < 2 {
		return 0, fmt.Errorf("batch needs at least 2 rows, got %d", len(batch))
	}
	B := len(batch)
	kNegs := len(batch[0].Negatives)
	for _, r := range batch[1:] {
		if len(r.Negatives) < kNegs {
			kNegs = len(r.Negatives)
		}
	}
	qTexts := make([]string, B)
	pTexts := make([]string, B)
	nTexts := make([]string, 0, B*kNegs)
	tPos := make([]float64, B)
	tNegs := make([]float64, B*kNegs)
	for i, r := range batch {
		qTexts[i] = tr.cfg.QueryPrefix + r.Query
		pTexts[i] = tr.cfg.DocumentPrefix + r.Positive
		tPos[i] = r.RerankerPosLogit
		for k := 0; k < kNegs; k++ {
			nTexts = append(nTexts, tr.cfg.DocumentPrefix+r.Negatives[k])
			if k < len(r.RerankerNegLogits) {
				tNegs[i*kNegs+k] = r.RerankerNegLogits[k]
			}
		}
	}

	var err error
	var anchorQ, anchorP, anchorN []float32
	if tr.cfg.AnchorWeight > 0 && (tr.loraActive || tr.dflashActive) {
		wasLoRA, wasDF := tr.loraActive, tr.dflashActive
		tr.loraActive, tr.dflashActive = false, false
		anchorQ, err = tr.encodeTextsChunked(qTexts, bertTrainMicroBatch)
		if err == nil {
			anchorP, err = tr.encodeTextsChunked(pTexts, bertTrainMicroBatch)
		}
		if err == nil && kNegs > 0 {
			anchorN, err = tr.encodeTextsChunked(nTexts, bertTrainMicroBatch)
		}
		tr.loraActive, tr.dflashActive = wasLoRA, wasDF
		if err != nil {
			return 0, err
		}
	}

	// Pass 1: activation-free micro-batched encodings for exact full-batch contrastive loss.
	qEmb, err := tr.encodeTextsChunked(qTexts, bertTrainMicroBatch)
	if err != nil {
		return 0, err
	}
	pEmb, err := tr.encodeTextsChunked(pTexts, bertTrainMicroBatch)
	if err != nil {
		return 0, err
	}
	var nEmb []float32
	if kNegs > 0 {
		nEmb, err = tr.encodeTextsChunked(nTexts, bertTrainMicroBatch)
		if err != nil {
			return 0, err
		}
	}

	qEval, pEval, nEval := qEmb, pEmb, nEmb
	if useQAT && tr.tqRot != nil {
		qEval = tr.tqRot.applySTE(qEmb, B, tr.bertCfg.HiddenSize, tr.cfg.TQBits, tr.cfg.TQBandBits)
		pEval = tr.tqRot.applySTE(pEmb, B, tr.bertCfg.HiddenSize, tr.cfg.TQBits, tr.cfg.TQBandBits)
		if kNegs > 0 {
			nEval = tr.tqRot.applySTE(nEmb, B*kNegs, tr.bertCfg.HiddenSize, tr.cfg.TQBits, tr.cfg.TQBandBits)
		}
	}

	mrlDims := tr.resolvedMatryoshkaDims()
	loss, gQ, gP, gN := computeBERTDistillLosses(
		qEval, pEval, nEval,
		B, kNegs, tr.bertCfg.HiddenSize,
		tPos, tNegs,
		mrlDims, tr.cfg.Temperature, tr.cfg.MarginWeight, tr.cfg.KLWeight, tr.cfg.IsotropyWeight,
	)

	// Anchor regularization on pre-QAT unit embeddings
	if tr.cfg.AnchorWeight > 0 && anchorQ != nil {
		totalRows := B + B + B*kNegs
		aw := tr.cfg.AnchorWeight / float64(totalRows)
		H := tr.bertCfg.HiddenSize
		addAnchor := func(stu, anc, gStu []float32, count int) {
			for r := 0; r < count; r++ {
				var dot float64
				for d := 0; d < H; d++ {
					dot += float64(stu[r*H+d]) * float64(anc[r*H+d])
				}
				loss += aw * (1.0 - dot)
				for d := 0; d < H; d++ {
					gStu[r*H+d] -= float32(aw * float64(anc[r*H+d]))
				}
			}
		}
		addAnchor(qEmb, anchorQ, gQ, B)
		addAnchor(pEmb, anchorP, gP, B)
		if kNegs > 0 && anchorN != nil {
			addAnchor(nEmb, anchorN, gN, B*kNegs)
		}
	}

	// Pass 2: micro-batched gradient checkpointing backward pass.
	tr.zeroGrads()
	if err := tr.backwardTextsChunked(qTexts, gQ, bertTrainMicroBatch); err != nil {
		return 0, err
	}
	if err := tr.backwardTextsChunked(pTexts, gP, bertTrainMicroBatch); err != nil {
		return 0, err
	}
	if kNegs > 0 {
		if err := tr.backwardTextsChunked(nTexts, gN, bertTrainMicroBatch); err != nil {
			return 0, err
		}
	}
	tr.adamWStep(lr)
	return loss, nil
}

func (tr *PretrainedBERTTrainer) resolvedMatryoshkaDims() []int {
	H := tr.bertCfg.HiddenSize
	if len(tr.cfg.TQBlockDims) > 0 {
		out := make([]int, 0, len(tr.cfg.TQBlockDims))
		acc := 0
		for _, b := range tr.cfg.TQBlockDims {
			acc += b
			if acc <= H {
				out = append(out, acc)
			}
		}
		if len(out) > 0 {
			return out
		}
	}
	var out []int
	for _, d := range []int{64, 128, 256, 384, 512, 768, 1024} {
		if d <= H {
			out = append(out, d)
		}
	}
	if len(out) == 0 || out[len(out)-1] != H {
		out = append(out, H)
	}
	return out
}

func (tr *PretrainedBERTTrainer) SaveCheckpoint(dir string) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tensors := map[string]*backend.Tensor{}
	for _, p := range tr.trainableParams() {
		tensors[p.name] = backend.NewTensorF32(p.shape, p.data)
		tensors[p.name+".m1"] = backend.NewTensorF32(p.shape, p.m1)
		tensors[p.name+".m2"] = backend.NewTensorF32(p.shape, p.m2)
	}
	ckptPath := filepath.Join(dir, "checkpoint_pretrained_bert.safetensors")
	tmpPath := ckptPath + ".tmp"
	if err := writeBERTSafeTensorsF32(tmpPath, tensors); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, ckptPath); err != nil {
		return err
	}
	meta := struct {
		Step  int `json:"step"`
		Epoch int `json:"epoch"`
	}{Step: tr.step, Epoch: tr.epoch}
	metaBytes, _ := json.MarshalIndent(meta, "", "  ")
	metaPath := filepath.Join(dir, "checkpoint_pretrained_bert.json")
	tmpMeta := metaPath + ".tmp"
	if err := os.WriteFile(tmpMeta, append(metaBytes, '\n'), 0o644); err != nil {
		return err
	}
	return os.Rename(tmpMeta, metaPath)
}

func (tr *PretrainedBERTTrainer) LoadCheckpoint(dir string) error {
	metaPath := filepath.Join(dir, "checkpoint_pretrained_bert.json")
	ckptPath := filepath.Join(dir, "checkpoint_pretrained_bert.safetensors")
	metaBytes, err := os.ReadFile(metaPath)
	if err != nil {
		return err
	}
	var meta struct {
		Step  int `json:"step"`
		Epoch int `json:"epoch"`
	}
	if err := json.Unmarshal(metaBytes, &meta); err != nil {
		return err
	}
	st, err := ReadSafeTensorsMetadata(ckptPath)
	if err != nil {
		return err
	}
	col := SafeTensorsCollection{
		Path:     ckptPath,
		Metadata: cloneSafeTensorsStringMap(st.Metadata),
		Files:    []string{filepath.Base(ckptPath)},
		Tensors:  cloneSafeTensorInfoMap(st.Tensors),
		Shards:   map[string]SafeTensorsMetadata{filepath.Base(ckptPath): st},
	}
	var names []string
	for _, p := range tr.trainableParams() {
		if _, ok := st.Tensors[p.name]; ok {
			names = append(names, p.name)
		}
		if _, ok := st.Tensors[p.name+".m1"]; ok {
			names = append(names, p.name+".m1")
		}
		if _, ok := st.Tensors[p.name+".m2"]; ok {
			names = append(names, p.name+".m2")
		}
	}
	if len(names) > 0 {
		decoded, err := LoadSafeTensorFloat32Data(col, dir, names)
		if err != nil {
			return err
		}
		for _, p := range tr.trainableParams() {
			if tv, ok := decoded[p.name]; ok && len(tv.Values) == len(p.data) {
				copy(p.data, tv.Values)
			}
			if tv, ok := decoded[p.name+".m1"]; ok && len(tv.Values) == len(p.m1) {
				copy(p.m1, tv.Values)
			}
			if tv, ok := decoded[p.name+".m2"]; ok && len(tv.Values) == len(p.m2) {
				copy(p.m2, tv.Values)
			}
		}
	}
	tr.step = meta.Step
	tr.epoch = meta.Epoch
	return nil
}

// ExportAndSeal merges LoRA into base F32 weights, exports the HF BERT
// snapshot directory, and seals .mll packages for each requested weight dtype.
func (tr *PretrainedBERTTrainer) ExportAndSeal() (string, map[string]string, error) {
	if err := os.MkdirAll(tr.cfg.OutputDir, 0o755); err != nil {
		return "", nil, err
	}
	exportDir := filepath.Join(tr.cfg.OutputDir, "hf_bert_export")
	if err := os.MkdirAll(exportDir, 0o755); err != nil {
		return "", nil, err
	}

	// Merge LoRA weights non-destructively into export copies so repeated
	// calls to forward() or ExportAndSeal() never double-apply LoRA.
	mergedByName := make(map[string][]float32, len(tr.layers)*6)
	for _, l := range tr.layers {
		for _, lin := range []*bertTrainLinear{l.query, l.key, l.value, l.attnOut, l.intermediate, l.output} {
			if lin != nil && lin.loraRank > 0 {
				mergedByName[lin.w.name] = lin.mergedWeightCopy()
			}
		}
	}

	cfgCopy := tr.bertCfg
	cfgCopy.Architectures = []string{"BertModel"}
	cfgCopy.ModelType = "bert"
	cfgBytes, err := json.MarshalIndent(cfgCopy, "", "  ")
	if err != nil {
		return "", nil, err
	}
	if err := os.WriteFile(filepath.Join(exportDir, "config.json"), append(cfgBytes, '\n'), 0o644); err != nil {
		return "", nil, err
	}
	if err := os.WriteFile(filepath.Join(exportDir, "vocab.txt"), tr.vocabBytes, 0o644); err != nil {
		return "", nil, err
	}
	for _, opt := range []struct {
		name string
		data []byte
	}{
		{"tokenizer_config.json", tr.tokCfgJSON},
		{"special_tokens_map.json", tr.tokSpecMap},
		{"tokenizer.json", tr.tokJSON},
	} {
		if len(opt.data) > 0 {
			if err := os.WriteFile(filepath.Join(exportDir, opt.name), opt.data, 0o644); err != nil {
				return "", nil, err
			}
		}
	}
	poolingDir := filepath.Join(exportDir, "1_Pooling")
	if err := os.MkdirAll(poolingDir, 0o755); err != nil {
		return "", nil, err
	}
	poolDoc := map[string]any{
		"word_embedding_dimension":     tr.bertCfg.HiddenSize,
		"pooling_mode_cls_token":       tr.cfg.Pooling == "cls",
		"pooling_mode_mean_tokens":     tr.cfg.Pooling == "masked_mean",
		"pooling_mode_max_tokens":      false,
		"pooling_mode_mean_sqrt_len_tokens": false,
	}
	poolBytes, _ := json.MarshalIndent(poolDoc, "", "  ")
	if err := os.WriteFile(filepath.Join(poolingDir, "config.json"), append(poolBytes, '\n'), 0o644); err != nil {
		return "", nil, err
	}
	sbBytes, _ := json.MarshalIndent(map[string]any{"max_seq_length": tr.cfg.MaxLength}, "", "  ")
	if err := os.WriteFile(filepath.Join(exportDir, "sentence_bert_config.json"), append(sbBytes, '\n'), 0o644); err != nil {
		return "", nil, err
	}
	stPrompts := map[string]any{
		"prompts": map[string]string{
			"query":    tr.cfg.QueryPrefix,
			"document": tr.cfg.DocumentPrefix,
		},
	}
	stBytes, _ := json.MarshalIndent(stPrompts, "", "  ")
	if err := os.WriteFile(filepath.Join(exportDir, "config_sentence_transformers.json"), append(stBytes, '\n'), 0o644); err != nil {
		return "", nil, err
	}

	tensors := map[string]*backend.Tensor{}
	for _, p := range tr.allParams() {
		if strings.HasSuffix(p.name, ".lora_a") || strings.HasSuffix(p.name, ".lora_b") {
			continue
		}
		data := p.data
		if merged, ok := mergedByName[p.name]; ok {
			data = merged
		}
		tensors[p.name] = backend.NewTensorF32(p.shape, data)
	}
	stPath := filepath.Join(exportDir, "model.safetensors")
	if err := writeBERTSafeTensorsF32(stPath, tensors); err != nil {
		return "", nil, err
	}

	modelName := tr.cfg.ModelName
	if modelName == "" {
		modelName = "M31-Labs/eos-embed-omni-v2"
	}
	plan, err := PlanPretrainedBERTImportFromDir(exportDir, modelName)
	if err != nil {
		return "", nil, err
	}
	dtypes := tr.cfg.WeightDTypes
	if len(dtypes) == 0 {
		dtypes = []string{"f32"}
	}
	sealed := make(map[string]string, len(dtypes))
	baseName := modelName
	if idx := strings.LastIndex(baseName, "/"); idx >= 0 {
		baseName = baseName[idx+1:]
	}
	for _, dt := range dtypes {
		pkgName := fmt.Sprintf("%s-%s.mll", baseName, dt)
		pkgPath := filepath.Join(tr.cfg.OutputDir, pkgName)
		if _, err := ExportPretrainedBERTPackageFromDirWithOptions(exportDir, plan, pkgPath, PretrainedBERTPackageExportOptions{
			WeightDType: dt,
		}); err != nil {
			return "", nil, fmt.Errorf("seal %s: %w", dt, err)
		}
		sealed[dt] = pkgPath
	}
	return exportDir, sealed, nil
}

// RunPretrainedBERTTraining runs native Go/CUDA distillation on teacher JSONL
// shards and seals the resulting model to .mll packages.
func RunPretrainedBERTTraining(cfg PretrainedBERTTrainConfig) (PretrainedBERTTrainReport, error) {
	started := time.Now()
	if cfg.OutputDir == "" {
		return PretrainedBERTTrainReport{}, fmt.Errorf("output_dir is required")
	}
	rows, err := loadBERTDistillRows(cfg.TeacherCachePath, cfg.MaxRows)
	if err != nil {
		return PretrainedBERTTrainReport{}, err
	}
	tr, err := NewPretrainedBERTTrainer(cfg)
	if err != nil {
		return PretrainedBERTTrainReport{}, err
	}
	defer tr.Close()

	if tr.cfg.Resume {
		ckptMeta := filepath.Join(tr.cfg.OutputDir, "checkpoint_pretrained_bert.json")
		if _, err := os.Stat(ckptMeta); err == nil {
			if err := tr.LoadCheckpoint(tr.cfg.OutputDir); err != nil {
				return PretrainedBERTTrainReport{}, fmt.Errorf("resume checkpoint: %w", err)
			}
		}
	}

	batchesPerEpoch := (len(rows) + tr.cfg.BatchSize - 1) / tr.cfg.BatchSize
	if batchesPerEpoch < 1 {
		batchesPerEpoch = 1
	}
	epochs := tr.cfg.Epochs
	if epochs <= 0 {
		epochs = 1
	}
	totalSteps := tr.cfg.Steps
	if totalSteps <= 0 {
		totalSteps = epochs * batchesPerEpoch
	}
	warmupSteps := int(math.Round(float64(totalSteps) * tr.cfg.WarmupRatio))
	qatFrac := tr.cfg.QATStartFraction
	if qatFrac <= 0 {
		qatFrac = 0.80
	}
	qatStart := int(math.Round(qatFrac * float64(totalSteps)))

	rng := rand.New(rand.NewSource(tr.cfg.Seed + 1))
	order := rng.Perm(len(rows))
	cursor := 0
	var initialLoss, finalLoss float64
	hasInitial := false
	startStep := tr.step

	for step := tr.step; step < totalSteps; step++ {
		batch := make([]BERTDistillRow, 0, tr.cfg.BatchSize)
		for len(batch) < tr.cfg.BatchSize {
			if cursor >= len(order) {
				order = rng.Perm(len(rows))
				cursor = 0
			}
			batch = append(batch, rows[order[cursor]])
			cursor++
		}
		if len(batch) < 2 {
			batch = append(batch, rows[0])
		}
		lr := tr.lrForStep(step, totalSteps, warmupSteps)
		useQAT := tr.tqRot != nil && step >= qatStart
		loss, err := tr.TrainOneBatch(batch, lr, useQAT)
		if err != nil {
			return PretrainedBERTTrainReport{}, fmt.Errorf("step %d: %w", step, err)
		}
		if !hasInitial {
			initialLoss = loss
			hasInitial = true
		}
		finalLoss = loss
		if tr.cfg.SaveEverySteps > 0 && tr.step%tr.cfg.SaveEverySteps == 0 {
			if err := tr.SaveCheckpoint(tr.cfg.OutputDir); err != nil {
				return PretrainedBERTTrainReport{}, err
			}
		}
		if tr.step == 1 || tr.step%10 == 0 || tr.step == totalSteps {
			elapsed := time.Since(started).Seconds()
			stepsDone := tr.step - startStep
			rate := float64(stepsDone) / math.Max(elapsed, 1e-6)
			fmt.Fprintf(os.Stderr, "[train-pretrained-bert step %d/%d qat=%v lr=%.3e] loss=%.4f elapsed=%.1fs (%.2f steps/s)\n",
				tr.step, totalSteps, useQAT, lr, loss, elapsed, rate)
		}
	}
	if err := tr.SaveCheckpoint(tr.cfg.OutputDir); err != nil {
		return PretrainedBERTTrainReport{}, err
	}
	exportDir, sealed, err := tr.ExportAndSeal()
	if err != nil {
		return PretrainedBERTTrainReport{}, err
	}
	trainable, total := tr.paramCounts()
	backendName := "host"
	if tr.accel != nil {
		backendName = string(tr.accel.Backend())
	}
	return PretrainedBERTTrainReport{
		ModelName:        tr.cfg.ModelName,
		Backend:          backendName,
		ExportDir:        exportDir,
		SealedPackages:   sealed,
		NumLayers:        tr.bertCfg.NumHiddenLayers,
		HiddenSize:       tr.bertCfg.HiddenSize,
		Pooling:          tr.cfg.Pooling,
		TrainableParams:  trainable,
		TotalParams:      total,
		StepsCompleted:   tr.step,
		InitialLoss:      initialLoss,
		FinalLoss:        finalLoss,
		ElapsedSeconds:   time.Since(started).Seconds(),
		DFlashConvKernel: tr.bertCfg.DFlashConvKernelSize,
		DFlashTapLayers:  append([]int(nil), tr.bertCfg.DFlashTapLayerIDs...),
	}, nil
}

func writeBERTSafeTensorsF32(path string, tensors map[string]*backend.Tensor) error {
	names := make([]string, 0, len(tensors))
	for name := range tensors {
		names = append(names, name)
	}
	sort.Strings(names)
	header := make(map[string]any, len(names))
	var offset uint64
	payloadLen := 0
	for _, name := range names {
		t := tensors[name]
		byteLen := len(t.F32) * 4
		shape64 := make([]int64, len(t.Shape))
		for i, d := range t.Shape {
			shape64[i] = int64(d)
		}
		header[name] = map[string]any{
			"dtype":        "F32",
			"shape":        shape64,
			"data_offsets": []uint64{offset, offset + uint64(byteLen)},
		}
		offset += uint64(byteLen)
		payloadLen += byteLen
	}
	headerBytes, err := json.Marshal(header)
	if err != nil {
		return err
	}
	buf := make([]byte, 8+len(headerBytes)+payloadLen)
	binary.LittleEndian.PutUint64(buf[:8], uint64(len(headerBytes)))
	copy(buf[8:8+len(headerBytes)], headerBytes)
	cursor := 8 + len(headerBytes)
	for _, name := range names {
		for _, v := range tensors[name].F32 {
			binary.LittleEndian.PutUint32(buf[cursor:cursor+4], math.Float32bits(v))
			cursor += 4
		}
	}
	return os.WriteFile(path, buf, 0o644)
}

func ParseCSVInts(raw string) ([]int, error) {
	if strings.TrimSpace(raw) == "" {
		return nil, nil
	}
	parts := strings.Split(raw, ",")
	out := make([]int, 0, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		v, err := strconv.Atoi(p)
		if err != nil {
			return nil, fmt.Errorf("invalid integer %q: %w", p, err)
		}
		out = append(out, v)
	}
	return out, nil
}
