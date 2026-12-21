//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"bytes"
	_ "embed"
	"errors"
	"fmt"
	"math"
	"os"
	"runtime"
	"sync"
	"unsafe"
)

//go:generate sh -c "nvcc -arch=compute_75 -ptx -O3 -std=c++11 qwen3tts_codec.cu -o qwen3tts_codec.ptx && gzip -9 -n -f qwen3tts_codec.ptx"
//go:embed qwen3tts_codec.ptx.gz
var qwen3TTSCodecPTX []byte

type q3tLinearDev struct {
	weight uint64
	bias   uint64
	in     int
	out    int
}

type q3tConv1dDev struct {
	weight     uint64
	bias       uint64
	inCh       int
	outCh      int
	kernelSize int
	dilation   int
	groups     int
}

type q3tConvTransDev struct {
	weight     uint64
	bias       uint64
	inCh       int
	outCh      int
	kernelSize int
	stride     int
}

type q3tSnakeDev struct {
	alpha uint64
	beta  uint64
}

type q3tConvNeXtDev struct {
	dwconv  q3tConv1dDev
	normW   uint64
	normB   uint64
	pwconv1 q3tLinearDev
	pwconv2 q3tLinearDev
	gamma   uint64
}

type q3tUpsampleDev struct {
	transConv q3tConvTransDev
	convNeXt  q3tConvNeXtDev
}

type q3tPreLayerDev struct {
	norm1   uint64
	qProj   q3tLinearDev
	kProj   q3tLinearDev
	vProj   q3tLinearDev
	oProj   q3tLinearDev
	attnLS  uint64
	norm2   uint64
	gate    q3tLinearDev
	up      q3tLinearDev
	down    q3tLinearDev
	mlpLS   uint64
}

type q3tResUnitDev struct {
	act1  q3tSnakeDev
	conv1 q3tConv1dDev
	act2  q3tSnakeDev
	conv2 q3tConv1dDev
}

type q3tDecBlockDev struct {
	act       q3tSnakeDev
	transConv q3tConvTransDev
	resUnits  [3]q3tResUnitDev
}

const q3tCodecMaxGraphCache = 8

type q3tCodecGraphEntry struct {
	frames   int
	exec     uintptr
	outBuf   uint64
	lastUsed uint64
}

// Qwen3TTSCodec12HzCUDA runs the Qwen3-TTS 12Hz (TokenizerV2) waveform decoder
// on CUDA using embedded PTX and purego (no CGO or cuBLAS dependency).
type Qwen3TTSCodec12HzCUDA struct {
	mu       sync.Mutex
	d        routedQ4Driver
	gd       q3cpGraphDriver
	lib      uintptr
	ctx      uintptr
	module   uintptr
	tcModule uintptr
	stream   uintptr
	device   int32
	devName  string
	smMajor  int32
	smMinor  int32
	hasTC    bool
	hasGraph bool

	graphCache []q3tCodecGraphEntry
	graphClock uint64

	rvqGatherFn uintptr
	convK1Fn    uintptr
	convK1TCFn  uintptr
	conv1dFn    uintptr
	conv1dTCFn  uintptr
	dwconv1dFn     uintptr
	convTransFn    uintptr
	convTransTCFn  uintptr
	snakeBetaFn    uintptr
	transposeFn uintptr
	layerNormFn uintptr
	geluFn      uintptr
	scaledResFn uintptr
	linearFn    uintptr
	rmsNormFn   uintptr
	ropeFn      uintptr
	attnFn      uintptr
	swigluFn    uintptr

	cfg Qwen3TTSCodec12HzConfig

	firstCB      uint64
	firstOutProj uint64
	restCB       uint64
	restOutProj  uint64

	preConv      q3tConv1dDev
	preInProj    q3tLinearDev
	preLayers    []q3tPreLayerDev
	preNorm      uint64
	preOutProj   q3tLinearDev
	upsample     []q3tUpsampleDev
	decInConv    q3tConv1dDev
	decBlocks    []q3tDecBlockDev
	decAct       q3tSnakeDev
	decOutConv   q3tConv1dDev

	weightsAlloc uint64
	weightsBytes uint64

	scratchAlloc     uint64
	scratchBytes     uint64
	scratchCapFrames int

	// Scratch pointers inside scratchAlloc
	codesBuf uint64
	bufA     uint64
	bufB     uint64
	bufC     uint64
	bufD     uint64
	bufE     uint64
	bufF     uint64
	bufG     uint64
	bufH     uint64
}

// NewQwen3TTSCodec12HzCUDA uploads Qwen3-TTS 12Hz decoder weights to GPU and loads PTX kernels.
func NewQwen3TTSCodec12HzCUDA(deviceID int, w Qwen3TTSCodec12HzWeights) (_ *Qwen3TTSCodec12HzCUDA, setupErr error) {
	if deviceID < 0 {
		return nil, fmt.Errorf("qwen3tts codec: invalid deviceID=%d", deviceID)
	}
	cfg := w.Config.withDefaults()
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	if len(w.RVQFirst.Codebooks) != 1 {
		return nil, fmt.Errorf("qwen3tts codec: RVQFirst.Codebooks len=%d, want 1", len(w.RVQFirst.Codebooks))
	}
	if len(w.RVQRest.Codebooks) != cfg.NumQuantizers-1 {
		return nil, fmt.Errorf("qwen3tts codec: RVQRest.Codebooks len=%d, want %d", len(w.RVQRest.Codebooks), cfg.NumQuantizers-1)
	}
	if len(w.PreTransformer.Layers) != cfg.NumHiddenLayers {
		return nil, fmt.Errorf("qwen3tts codec: PreTransformer.Layers len=%d, want %d", len(w.PreTransformer.Layers), cfg.NumHiddenLayers)
	}
	if len(w.Upsample) != len(cfg.UpsamplingRatios) {
		return nil, fmt.Errorf("qwen3tts codec: Upsample len=%d, want %d", len(w.Upsample), len(cfg.UpsamplingRatios))
	}
	if len(w.DecoderBlocks) != len(cfg.UpsampleRates) {
		return nil, fmt.Errorf("qwen3tts codec: DecoderBlocks len=%d, want %d", len(w.DecoderBlocks), len(cfg.UpsampleRates))
	}

	vqDim := cfg.CodebookDim / 2
	cbElems := cfg.CodebookSize * vqDim
	if len(w.RVQFirst.Codebooks[0]) != cbElems {
		return nil, fmt.Errorf("qwen3tts codec: RVQFirst codebook len=%d, want %d", len(w.RVQFirst.Codebooks[0]), cbElems)
	}
	if len(w.RVQFirst.OutputProj) != cfg.CodebookDim*vqDim {
		return nil, fmt.Errorf("qwen3tts codec: RVQFirst output_proj len=%d, want %d", len(w.RVQFirst.OutputProj), cfg.CodebookDim*vqDim)
	}
	for i, cb := range w.RVQRest.Codebooks {
		if len(cb) != cbElems {
			return nil, fmt.Errorf("qwen3tts codec: RVQRest codebook[%d] len=%d, want %d", i, len(cb), cbElems)
		}
	}
	if len(w.RVQRest.OutputProj) != cfg.CodebookDim*vqDim {
		return nil, fmt.Errorf("qwen3tts codec: RVQRest output_proj len=%d, want %d", len(w.RVQRest.OutputProj), cfg.CodebookDim*vqDim)
	}

	lib, err := openCUDADriverLib()
	if err != nil {
		return nil, fmt.Errorf("load CUDA driver: %w", err)
	}
	release := true
	defer func() {
		if release {
			_ = closeCUDADriverLib(lib)
		}
	}()

	c := &Qwen3TTSCodec12HzCUDA{
		lib:       lib,
		cfg:       cfg,
		preLayers: make([]q3tPreLayerDev, cfg.NumHiddenLayers),
		upsample:  make([]q3tUpsampleDev, len(cfg.UpsamplingRatios)),
		decBlocks: make([]q3tDecBlockDev, len(cfg.UpsampleRates)),
	}
	for _, s := range []struct {
		name string
		fn   any
	}{
		{"cuInit", &c.d.init}, {"cuDeviceGet", &c.d.device}, {"cuDeviceGetAttribute", &c.d.devAttr}, {"cuDeviceGetName", &c.d.name},
		{"cuDevicePrimaryCtxRetain", &c.d.retain}, {"cuDevicePrimaryCtxRelease_v2", &c.d.release},
		{"cuCtxPushCurrent_v2", &c.d.push}, {"cuCtxPopCurrent_v2", &c.d.pop},
		{"cuMemAlloc_v2", &c.d.alloc}, {"cuMemFree_v2", &c.d.free},
		{"cuMemcpyHtoD_v2", &c.d.upload}, {"cuMemcpyDtoH_v2", &c.d.download},
		{"cuModuleLoadData", &c.d.load}, {"cuModuleGetFunction", &c.d.function}, {"cuModuleUnload", &c.d.unload},
		{"cuLaunchKernel", &c.d.launch},
	} {
		addr, err := lookupCUDASym(lib, s.name)
		if err != nil {
			return nil, fmt.Errorf("load CUDA symbol %s: %w", s.name, err)
		}
		registerCUDAFunc(s.fn, addr)
	}
	if os.Getenv("EOS_Q3T_CODEC_NO_GRAPH") != "1" {
		graphOK := true
		for _, s := range []struct {
			name string
			fn   any
		}{
			{"cuStreamCreate", &c.d.streamCreate},
			{"cuStreamDestroy_v2", &c.d.streamDestroy},
			{"cuStreamSynchronize", &c.d.streamSync},
			{"cuMemcpyHtoDAsync_v2", &c.d.uploadAsync},
			{"cuMemcpyDtoHAsync_v2", &c.d.downloadAsync},
			{"cuStreamBeginCapture_v2", &c.gd.beginCapture},
			{"cuStreamEndCapture", &c.gd.endCapture},
			{"cuGraphInstantiateWithFlags", &c.gd.instantiate},
			{"cuGraphDestroy", &c.gd.destroyGraph},
			{"cuGraphLaunch", &c.gd.launch},
			{"cuGraphExecDestroy", &c.gd.destroyExec},
		} {
			addr, err := lookupCUDASym(lib, s.name)
			if err != nil {
				graphOK = false
				break
			}
			registerCUDAFunc(s.fn, addr)
		}
		c.hasGraph = graphOK
	}
	if err := routedCUDAError("cuInit", c.d.init(0)); err != nil {
		return nil, err
	}
	if err := routedCUDAError("cuDeviceGet", c.d.device(&c.device, int32(deviceID))); err != nil {
		return nil, err
	}
	const (
		q3tCuAttrComputeCapMajor = 75
		q3tCuAttrComputeCapMinor = 76
	)
	_ = c.d.devAttr(&c.smMajor, q3tCuAttrComputeCapMajor, c.device)
	_ = c.d.devAttr(&c.smMinor, q3tCuAttrComputeCapMinor, c.device)
	var name [256]byte
	if err := routedCUDAError("cuDeviceGetName", c.d.name(&name[0], int32(len(name)), c.device)); err != nil {
		return nil, err
	}
	c.devName = string(bytes.TrimRight(name[:], "\x00"))
	if err := routedCUDAError("cuDevicePrimaryCtxRetain", c.d.retain(&c.ctx, c.device)); err != nil {
		return nil, err
	}
	release = false
	defer func() {
		if setupErr != nil {
			_ = c.Close()
		}
	}()

	type uploadSlice struct {
		dst  *uint64
		data []float32
	}
	var uploads []uploadSlice
	addSlice := func(dst *uint64, data []float32) {
		if len(data) == 0 {
			return
		}
		uploads = append(uploads, uploadSlice{dst: dst, data: data})
	}
	addLinear := func(dst *q3tLinearDev, src Qwen3TTSLinearWeight, inDim, outDim int) error {
		if len(src.Weight) != outDim*inDim {
			return fmt.Errorf("qwen3tts codec: linear weight len=%d, want %d (%dx%d)", len(src.Weight), outDim*inDim, outDim, inDim)
		}
		if len(src.Bias) != 0 && len(src.Bias) != outDim {
			return fmt.Errorf("qwen3tts codec: linear bias len=%d, want %d", len(src.Bias), outDim)
		}
		dst.in, dst.out = inDim, outDim
		addSlice(&dst.weight, src.Weight)
		addSlice(&dst.bias, src.Bias)
		return nil
	}
	addConv1d := func(dst *q3tConv1dDev, src Qwen3TTSConv1dWeight, inCh, outCh, k, dilation, groups int) error {
		if src.InCh > 0 {
			inCh = src.InCh
		}
		if src.OutCh > 0 {
			outCh = src.OutCh
		}
		if src.KernelSize > 0 {
			k = src.KernelSize
		}
		if src.Dilation > 0 {
			dilation = src.Dilation
		}
		if src.Groups > 0 {
			groups = src.Groups
		}
		if groups <= 0 {
			groups = 1
		}
		if dilation <= 0 {
			dilation = 1
		}
		wantW := outCh * (inCh / groups) * k
		if len(src.Weight) != wantW {
			return fmt.Errorf("qwen3tts codec: conv1d weight len=%d, want %d (out=%d in=%d g=%d k=%d)", len(src.Weight), wantW, outCh, inCh, groups, k)
		}
		if len(src.Bias) != 0 && len(src.Bias) != outCh {
			return fmt.Errorf("qwen3tts codec: conv1d bias len=%d, want %d", len(src.Bias), outCh)
		}
		dst.inCh, dst.outCh, dst.kernelSize, dst.dilation, dst.groups = inCh, outCh, k, dilation, groups
		addSlice(&dst.weight, src.Weight)
		addSlice(&dst.bias, src.Bias)
		return nil
	}
	addConvTrans := func(dst *q3tConvTransDev, src Qwen3TTSConvTranspose1dWeight, inCh, outCh, k, stride int) error {
		if src.InCh > 0 {
			inCh = src.InCh
		}
		if src.OutCh > 0 {
			outCh = src.OutCh
		}
		if src.KernelSize > 0 {
			k = src.KernelSize
		}
		if src.Stride > 0 {
			stride = src.Stride
		}
		wantW := inCh * outCh * k
		if len(src.Weight) != wantW {
			return fmt.Errorf("qwen3tts codec: convTrans1d weight len=%d, want %d (in=%d out=%d k=%d)", len(src.Weight), wantW, inCh, outCh, k)
		}
		if len(src.Bias) != 0 && len(src.Bias) != outCh {
			return fmt.Errorf("qwen3tts codec: convTrans1d bias len=%d, want %d", len(src.Bias), outCh)
		}
		dst.inCh, dst.outCh, dst.kernelSize, dst.stride = inCh, outCh, k, stride
		addSlice(&dst.weight, src.Weight)
		addSlice(&dst.bias, src.Bias)
		return nil
	}
	addSnake := func(dst *q3tSnakeDev, src Qwen3TTSSnakeBetaWeights, ch int) error {
		if len(src.Alpha) != ch || len(src.Beta) != ch {
			return fmt.Errorf("qwen3tts codec: snakebeta len=(%d,%d), want %d", len(src.Alpha), len(src.Beta), ch)
		}
		expAlpha := make([]float32, ch)
		invExpBeta := make([]float32, ch)
		for i := 0; i < ch; i++ {
			expAlpha[i] = float32(math.Exp(float64(src.Alpha[i])))
			invExpBeta[i] = float32(1.0 / (math.Exp(float64(src.Beta[i])) + 1e-9))
		}
		addSlice(&dst.alpha, expAlpha)
		addSlice(&dst.beta, invExpBeta)
		return nil
	}

	// Pack RVQ codebooks contiguously.
	restCBFlat := make([]float32, len(w.RVQRest.Codebooks)*cbElems)
	for i, cb := range w.RVQRest.Codebooks {
		copy(restCBFlat[i*cbElems:], cb)
	}
	addSlice(&c.firstCB, w.RVQFirst.Codebooks[0])
	addSlice(&c.firstOutProj, w.RVQFirst.OutputProj)
	addSlice(&c.restCB, restCBFlat)
	addSlice(&c.restOutProj, w.RVQRest.OutputProj)

	if err := addConv1d(&c.preConv, w.PreConv, cfg.CodebookDim, cfg.LatentDim, 3, 1, 1); err != nil {
		return nil, err
	}
	if err := addLinear(&c.preInProj, w.PreTransformer.InputProj, cfg.LatentDim, cfg.HiddenSize); err != nil {
		return nil, err
	}
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	for i, l := range w.PreTransformer.Layers {
		dl := &c.preLayers[i]
		addSlice(&dl.norm1, l.InputLayernorm)
		if err := addLinear(&dl.qProj, l.QProj, cfg.HiddenSize, qDim); err != nil {
			return nil, err
		}
		if err := addLinear(&dl.kProj, l.KProj, cfg.HiddenSize, kvDim); err != nil {
			return nil, err
		}
		if err := addLinear(&dl.vProj, l.VProj, cfg.HiddenSize, kvDim); err != nil {
			return nil, err
		}
		if err := addLinear(&dl.oProj, l.OProj, qDim, cfg.HiddenSize); err != nil {
			return nil, err
		}
		addSlice(&dl.attnLS, l.SelfAttnLayerScale)
		addSlice(&dl.norm2, l.PostAttentionLayernorm)
		if err := addLinear(&dl.gate, l.GateProj, cfg.HiddenSize, cfg.IntermediateSize); err != nil {
			return nil, err
		}
		if err := addLinear(&dl.up, l.UpProj, cfg.HiddenSize, cfg.IntermediateSize); err != nil {
			return nil, err
		}
		if err := addLinear(&dl.down, l.DownProj, cfg.IntermediateSize, cfg.HiddenSize); err != nil {
			return nil, err
		}
		addSlice(&dl.mlpLS, l.MLPLayerScale)
	}
	addSlice(&c.preNorm, w.PreTransformer.Norm)
	if err := addLinear(&c.preOutProj, w.PreTransformer.OutputProj, cfg.HiddenSize, cfg.LatentDim); err != nil {
		return nil, err
	}

	for i, st := range w.Upsample {
		r := cfg.UpsamplingRatios[i]
		if err := addConvTrans(&c.upsample[i].transConv, st.TransConv, cfg.LatentDim, cfg.LatentDim, r, r); err != nil {
			return nil, err
		}
		cn := &c.upsample[i].convNeXt
		if err := addConv1d(&cn.dwconv, st.ConvNeXt.DWConv, cfg.LatentDim, cfg.LatentDim, 7, 1, cfg.LatentDim); err != nil {
			return nil, err
		}
		addSlice(&cn.normW, st.ConvNeXt.NormW)
		addSlice(&cn.normB, st.ConvNeXt.NormB)
		if err := addLinear(&cn.pwconv1, st.ConvNeXt.PWConv1, cfg.LatentDim, 4*cfg.LatentDim); err != nil {
			return nil, err
		}
		if err := addLinear(&cn.pwconv2, st.ConvNeXt.PWConv2, 4*cfg.LatentDim, cfg.LatentDim); err != nil {
			return nil, err
		}
		addSlice(&cn.gamma, st.ConvNeXt.Gamma)
	}

	if err := addConv1d(&c.decInConv, w.DecoderInConv, cfg.LatentDim, cfg.DecoderDim, 7, 1, 1); err != nil {
		return nil, err
	}
	dilations := [3]int{1, 3, 9}
	for i, blk := range w.DecoderBlocks {
		inDim := cfg.DecoderDim >> i
		outDim := cfg.DecoderDim >> (i + 1)
		rate := cfg.UpsampleRates[i]
		db := &c.decBlocks[i]
		if err := addSnake(&db.act, blk.Act, inDim); err != nil {
			return nil, err
		}
		if err := addConvTrans(&db.transConv, blk.TransConv, inDim, outDim, 2*rate, rate); err != nil {
			return nil, err
		}
		for rIdx, ru := range blk.ResUnits {
			dr := &db.resUnits[rIdx]
			if err := addSnake(&dr.act1, ru.Act1, outDim); err != nil {
				return nil, err
			}
			if err := addConv1d(&dr.conv1, ru.Conv1, outDim, outDim, 7, dilations[rIdx], 1); err != nil {
				return nil, err
			}
			if err := addSnake(&dr.act2, ru.Act2, outDim); err != nil {
				return nil, err
			}
			if err := addConv1d(&dr.conv2, ru.Conv2, outDim, outDim, 1, 1, 1); err != nil {
				return nil, err
			}
		}
	}
	outCh := cfg.DecoderDim >> len(cfg.UpsampleRates)
	if err := addSnake(&c.decAct, w.DecoderAct, outCh); err != nil {
		return nil, err
	}
	if err := addConv1d(&c.decOutConv, w.DecoderOutConv, outCh, 1, 7, 1, 1); err != nil {
		return nil, err
	}

	align256 := func(n int) int { return (n + 255) &^ 255 }
	weightBytes := 0
	for _, u := range uploads {
		weightBytes += align256(4 * len(u.data))
	}

	if err := c.withContext(func() error {
		if err := routedCUDAError("load Qwen3TTS codec PTX", loadPTXGZ(c.d.load, &c.module, qwen3TTSCodecPTX)); err != nil {
			return err
		}
		for _, k := range []struct {
			name string
			fn   *uintptr
		}{
			{"q3t_rvq_gather_sum_f32", &c.rvqGatherFn},
			{"q3t_conv1d_k1_f32", &c.convK1Fn},
			{"q3t_causal_conv1d_f32", &c.conv1dFn},
			{"q3t_causal_dwconv1d_f32", &c.dwconv1dFn},
			{"q3t_causal_conv_transpose1d_f32", &c.convTransFn},
			{"q3t_snake_beta_f32", &c.snakeBetaFn},
			{"q3t_transpose_f32", &c.transposeFn},
			{"q3t_layernorm_f32", &c.layerNormFn},
			{"q3t_gelu_f32", &c.geluFn},
			{"q3t_scaled_residual_f32", &c.scaledResFn},
			{"q3t_linear_f32", &c.linearFn},
			{"q3t_rmsnorm_f32", &c.rmsNormFn},
			{"q3t_rope_f32", &c.ropeFn},
			{"q3t_sliding_attn_f32", &c.attnFn},
			{"q3t_swiglu_f32", &c.swigluFn},
		} {
			if err := routedCUDAError(k.name, c.d.function(k.fn, c.module, k.name)); err != nil {
				return err
			}
		}
		if c.hasGraph {
			if err := routedCUDAError("create Qwen3TTS codec stream", c.d.streamCreate(&c.stream, 0)); err != nil {
				c.hasGraph = false
				c.stream = 0
			}
		}
		if os.Getenv("EOS_Q3T_CODEC_NO_TC") != "1" && c.smMajor >= 8 {
			if mod, err := compileQ3TCodecTCModule(c.d.load, c.smMajor, c.smMinor); err == nil {
				var k1Fn, c1Fn, ctFn uintptr
				if c.d.function(&k1Fn, mod, "q3t_conv1d_k1_tc") == 0 &&
					c.d.function(&c1Fn, mod, "q3t_causal_conv1d_tc") == 0 &&
					c.d.function(&ctFn, mod, "q3t_causal_conv_transpose1d_tc") == 0 {
					c.tcModule = mod
					c.convK1TCFn = k1Fn
					c.conv1dTCFn = c1Fn
					c.convTransTCFn = ctFn
					c.hasTC = true
				} else {
					_ = c.d.unload(mod)
				}
			}
		}
		if err := routedCUDAError("allocate Qwen3TTS codec weights", c.d.alloc(&c.weightsAlloc, uintptr(weightBytes))); err != nil {
			return err
		}
		addr := c.weightsAlloc
		for _, u := range uploads {
			*u.dst = addr
			n := 4 * len(u.data)
			if err := routedCUDAError("upload Qwen3TTS codec weights", c.d.upload(addr, unsafe.Pointer(&u.data[0]), uintptr(n))); err != nil {
				return err
			}
			addr += uint64(align256(n))
		}
		c.weightsBytes = uint64(weightBytes)
		return nil
	}); err != nil {
		return nil, err
	}
	return c, nil
}

func (c *Qwen3TTSCodec12HzCUDA) DeviceName() string { return c.devName }
func (c *Qwen3TTSCodec12HzCUDA) VRAMBytes() uint64  { return c.weightsBytes + c.scratchBytes }

func (c *Qwen3TTSCodec12HzCUDA) withContext(fn func() error) (err error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := routedCUDAError("cuCtxPushCurrent", c.d.push(c.ctx)); err != nil {
		return err
	}
	defer func() {
		var popped uintptr
		err = errors.Join(err, routedCUDAError("cuCtxPopCurrent", c.d.pop(&popped)))
	}()
	return fn()
}

func (c *Qwen3TTSCodec12HzCUDA) launch3D(fn uintptr, gx, gy, gz, bx, by int, args ...unsafe.Pointer) error {
	return routedCUDAError("cuLaunchKernel", c.d.launch(
		fn, uint32(gx), uint32(gy), uint32(gz), uint32(bx), uint32(by), 1, 0, c.stream,
		unsafe.Pointer(&args[0]), nil,
	))
}

func (c *Qwen3TTSCodec12HzCUDA) clearGraphCacheLocked() error {
	var err error
	for _, e := range c.graphCache {
		if e.exec != 0 {
			err = errors.Join(err, routedCUDAError("destroy codec graph exec", c.gd.destroyExec(e.exec)))
		}
	}
	c.graphCache = c.graphCache[:0]
	return err
}

func (c *Qwen3TTSCodec12HzCUDA) ensureScratchLocked(frames int) error {
	if frames <= c.scratchCapFrames && c.scratchAlloc != 0 {
		return nil
	}
	if err := c.clearGraphCacheLocked(); err != nil {
		return err
	}
	if c.scratchAlloc != 0 {
		if err := routedCUDAError("free Qwen3TTS scratch", c.d.free(c.scratchAlloc)); err != nil {
			return err
		}
		c.scratchAlloc = 0
		c.scratchBytes = 0
		c.scratchCapFrames = 0
	}
	align256 := func(n int) int { return (n + 255) &^ 255 }
	cfg := c.cfg
	vqDim := cfg.CodebookDim / 2
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim

	// Peak waveform-scale buffer elements (A, B, C)
	peakWave := frames * max(cfg.CodebookDim, max(cfg.LatentDim, cfg.DecoderDim))
	tUp := frames
	for _, r := range cfg.UpsamplingRatios {
		tUp *= r
		if e := tUp * cfg.LatentDim; e > peakWave {
			peakWave = e
		}
	}
	tDec := tUp
	if e := tDec * cfg.DecoderDim; e > peakWave {
		peakWave = e
	}
	for i, r := range cfg.UpsampleRates {
		tDec *= r
		outDim := cfg.DecoderDim >> (i + 1)
		if e := tDec * outDim; e > peakWave {
			peakWave = e
		}
	}
	if e := tUp * 4 * cfg.LatentDim; e > peakWave {
		peakWave = e
	}
	if e := frames * vqDim; e > peakWave {
		peakWave = e
	}

	// PreTransformer buffers
	trElems := frames * max(cfg.HiddenSize, cfg.LatentDim)
	qElems := frames * qDim
	kvElems := frames * kvDim
	mlpElems := frames * cfg.IntermediateSize

	parts := []struct {
		dst   *uint64
		bytes int
	}{
		{&c.codesBuf, align256(4 * frames * cfg.NumQuantizers)},
		{&c.bufA, align256(4 * peakWave)},
		{&c.bufB, align256(4 * peakWave)},
		{&c.bufC, align256(4 * peakWave)},
		{&c.bufD, align256(4 * trElems)},
		{&c.bufE, align256(4 * max(qElems, mlpElems))},
		{&c.bufF, align256(4 * max(kvElems, mlpElems))},
		{&c.bufG, align256(4 * kvElems)},
		{&c.bufH, align256(4 * max(qElems, trElems))},
	}
	total := 0
	for _, p := range parts {
		total += p.bytes
	}
	if err := routedCUDAError("allocate Qwen3TTS scratch", c.d.alloc(&c.scratchAlloc, uintptr(total))); err != nil {
		return err
	}
	addr := c.scratchAlloc
	for _, p := range parts {
		*p.dst = addr
		addr += uint64(p.bytes)
	}
	c.scratchBytes = uint64(total)
	c.scratchCapFrames = frames
	return nil
}

func (c *Qwen3TTSCodec12HzCUDA) launchConvK1(x, w, bias, out uint64, inCh, outCh, T, accum int) error {
	ic, oc, t32, acc32 := int32(inCh), int32(outCh), int32(T), int32(accum)
	if c.hasTC && T >= 16 && outCh >= 16 && inCh >= 8 {
		return c.launch3D(c.convK1TCFn, (T+63)/64, (outCh+63)/64, 1, 128, 1,
			unsafe.Pointer(&x), unsafe.Pointer(&w), unsafe.Pointer(&bias), unsafe.Pointer(&out),
			unsafe.Pointer(&ic), unsafe.Pointer(&oc), unsafe.Pointer(&t32), unsafe.Pointer(&acc32))
	}
	return c.launch3D(c.convK1Fn, (T+31)/32, (outCh+31)/32, 1, 16, 16,
		unsafe.Pointer(&x), unsafe.Pointer(&w), unsafe.Pointer(&bias), unsafe.Pointer(&out),
		unsafe.Pointer(&ic), unsafe.Pointer(&oc), unsafe.Pointer(&t32), unsafe.Pointer(&acc32))
}

func (c *Qwen3TTSCodec12HzCUDA) launchConv1d(d q3tConv1dDev, x, out uint64, T, addResidual, clampOut int) error {
	if d.groups == d.inCh && d.inCh == d.outCh && d.dilation == 1 {
		total := d.inCh * T
		c32, t32, k32 := int32(d.inCh), int32(T), int32(d.kernelSize)
		return c.launch3D(c.dwconv1dFn, (total+255)/256, 1, 1, 256, 1,
			unsafe.Pointer(&x), unsafe.Pointer(&d.weight), unsafe.Pointer(&d.bias), unsafe.Pointer(&out),
			unsafe.Pointer(&c32), unsafe.Pointer(&t32), unsafe.Pointer(&k32))
	}
	if d.kernelSize == 1 && d.groups == 1 && clampOut == 0 {
		return c.launchConvK1(x, d.weight, d.bias, out, d.inCh, d.outCh, T, addResidual)
	}
	ic, oc, t32, k32, dil32 := int32(d.inCh), int32(d.outCh), int32(T), int32(d.kernelSize), int32(d.dilation)
	res32, clp32 := int32(addResidual), int32(clampOut)
	if c.hasTC && d.groups == 1 && T >= 16 && d.outCh >= 32 && d.inCh >= 32 {
		return c.launch3D(c.conv1dTCFn, (T+63)/64, (d.outCh+63)/64, 1, 128, 1,
			unsafe.Pointer(&x), unsafe.Pointer(&d.weight), unsafe.Pointer(&d.bias), unsafe.Pointer(&out),
			unsafe.Pointer(&ic), unsafe.Pointer(&oc), unsafe.Pointer(&t32), unsafe.Pointer(&k32),
			unsafe.Pointer(&dil32), unsafe.Pointer(&res32), unsafe.Pointer(&clp32))
	}
	return c.launch3D(c.conv1dFn, (T+31)/32, (d.outCh+31)/32, 1, 16, 16,
		unsafe.Pointer(&x), unsafe.Pointer(&d.weight), unsafe.Pointer(&d.bias), unsafe.Pointer(&out),
		unsafe.Pointer(&ic), unsafe.Pointer(&oc), unsafe.Pointer(&t32), unsafe.Pointer(&k32),
		unsafe.Pointer(&dil32), unsafe.Pointer(&res32), unsafe.Pointer(&clp32))
}

func (c *Qwen3TTSCodec12HzCUDA) launchConvTrans(d q3tConvTransDev, x, out uint64, inT int) error {
	ic, oc, t32, k32, s32 := int32(d.inCh), int32(d.outCh), int32(inT), int32(d.kernelSize), int32(d.stride)
	if c.hasTC && inT >= 16 && d.outCh >= 32 && d.inCh >= 32 {
		return c.launch3D(c.convTransTCFn, (inT+63)/64, (d.outCh+63)/64, d.stride, 128, 1,
			unsafe.Pointer(&x), unsafe.Pointer(&d.weight), unsafe.Pointer(&d.bias), unsafe.Pointer(&out),
			unsafe.Pointer(&ic), unsafe.Pointer(&oc), unsafe.Pointer(&t32), unsafe.Pointer(&k32), unsafe.Pointer(&s32))
	}
	return c.launch3D(c.convTransFn, (inT+31)/32, (d.outCh+31)/32, d.stride, 16, 16,
		unsafe.Pointer(&x), unsafe.Pointer(&d.weight), unsafe.Pointer(&d.bias), unsafe.Pointer(&out),
		unsafe.Pointer(&ic), unsafe.Pointer(&oc), unsafe.Pointer(&t32), unsafe.Pointer(&k32), unsafe.Pointer(&s32))
}

func (c *Qwen3TTSCodec12HzCUDA) launchSnake(s q3tSnakeDev, x, out uint64, ch, T int) error {
	total := ch * T
	if (T&3) == 0 && (x&15) == 0 && (out&15) == 0 {
		total = ch * (T >> 2)
	}
	c32, t32 := int32(ch), int32(T)
	return c.launch3D(c.snakeBetaFn, (total+255)/256, 1, 1, 256, 1,
		unsafe.Pointer(&x), unsafe.Pointer(&s.alpha), unsafe.Pointer(&s.beta), unsafe.Pointer(&out),
		unsafe.Pointer(&c32), unsafe.Pointer(&t32))
}

func (c *Qwen3TTSCodec12HzCUDA) launchTranspose(src, dst uint64, srcRows, srcCols int) error {
	r32, c32 := int32(srcRows), int32(srcCols)
	return c.launch3D(c.transposeFn, (srcCols+31)/32, (srcRows+31)/32, 1, 32, 8,
		unsafe.Pointer(&src), unsafe.Pointer(&dst), unsafe.Pointer(&r32), unsafe.Pointer(&c32))
}

func (c *Qwen3TTSCodec12HzCUDA) launchLinear(l q3tLinearDev, x, out uint64, T int) error {
	t32, in32, out32 := int32(T), int32(l.in), int32(l.out)
	return c.launch3D(c.linearFn, (l.out+31)/32, (T+31)/32, 1, 16, 16,
		unsafe.Pointer(&x), unsafe.Pointer(&l.weight), unsafe.Pointer(&l.bias), unsafe.Pointer(&out),
		unsafe.Pointer(&t32), unsafe.Pointer(&in32), unsafe.Pointer(&out32))
}

func (c *Qwen3TTSCodec12HzCUDA) launchRMSNorm(x, w, out uint64, T, C int, eps float32) error {
	t32, c32 := int32(T), int32(C)
	return c.launch3D(c.rmsNormFn, T, 1, 1, 256, 1,
		unsafe.Pointer(&x), unsafe.Pointer(&w), unsafe.Pointer(&out),
		unsafe.Pointer(&t32), unsafe.Pointer(&c32), unsafe.Pointer(&eps))
}

// Decode decodes [frames, NumQuantizers] row-major RVQ codes into mono PCM samples
// clamped to [-1, 1]. Output length is frames * cfg.TotalUpsample().
func (c *Qwen3TTSCodec12HzCUDA) Decode(codes []int32, frames int) ([]float32, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.lib == 0 {
		return nil, fmt.Errorf("CUDA Qwen3TTS codec is closed")
	}
	if frames <= 0 || len(codes) != frames*c.cfg.NumQuantizers {
		return nil, fmt.Errorf("qwen3tts codec: invalid codes len=%d for frames=%d numQ=%d", len(codes), frames, c.cfg.NumQuantizers)
	}
	cfg := c.cfg
	vqDim := cfg.CodebookDim / 2
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	outLen := frames * cfg.TotalUpsample()
	out := make([]float32, outLen)

	err := c.withContext(func() error {
		if err := c.ensureScratchLocked(frames); err != nil {
			return err
		}
		if c.hasGraph && c.stream != 0 {
			c.graphClock++
			if err := routedCUDAError("upload Qwen3TTS codes async", c.d.uploadAsync(c.codesBuf, unsafe.Pointer(&codes[0]), uintptr(4*len(codes)), c.stream)); err != nil {
				return err
			}
			var entry *q3tCodecGraphEntry
			for i := range c.graphCache {
				if c.graphCache[i].frames == frames {
					entry = &c.graphCache[i]
					break
				}
			}
			if entry == nil {
				exec, outBuf, err := c.captureDecodeGraphLocked(frames, outLen, vqDim, qDim, kvDim)
				if err != nil {
					return err
				}
				if len(c.graphCache) >= q3tCodecMaxGraphCache {
					evictIdx := 0
					for i := 1; i < len(c.graphCache); i++ {
						if c.graphCache[i].lastUsed < c.graphCache[evictIdx].lastUsed {
							evictIdx = i
						}
					}
					if c.graphCache[evictIdx].exec != 0 {
						_ = c.gd.destroyExec(c.graphCache[evictIdx].exec)
					}
					c.graphCache[evictIdx] = q3tCodecGraphEntry{frames: frames, exec: exec, outBuf: outBuf, lastUsed: c.graphClock}
					entry = &c.graphCache[evictIdx]
				} else {
					c.graphCache = append(c.graphCache, q3tCodecGraphEntry{frames: frames, exec: exec, outBuf: outBuf, lastUsed: c.graphClock})
					entry = &c.graphCache[len(c.graphCache)-1]
				}
			}
			entry.lastUsed = c.graphClock
			if err := routedCUDAError("launch Qwen3TTS codec graph", c.gd.launch(entry.exec, c.stream)); err != nil {
				return err
			}
			if err := routedCUDAError("download Qwen3TTS waveform async", c.d.downloadAsync(unsafe.Pointer(&out[0]), entry.outBuf, uintptr(4*outLen), c.stream)); err != nil {
				return err
			}
			return routedCUDAError("sync Qwen3TTS codec stream", c.d.streamSync(c.stream))
		}
		if err := routedCUDAError("upload Qwen3TTS codes", c.d.upload(c.codesBuf, unsafe.Pointer(&codes[0]), uintptr(4*len(codes)))); err != nil {
			return err
		}
		curBuf, err := c.launchDecodeLocked(frames, outLen, vqDim, qDim, kvDim)
		if err != nil {
			return err
		}
		return routedCUDAError("download Qwen3TTS waveform", c.d.download(unsafe.Pointer(&out[0]), curBuf, uintptr(4*outLen)))
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

func (c *Qwen3TTSCodec12HzCUDA) captureDecodeGraphLocked(frames, outLen, vqDim, qDim, kvDim int) (exec uintptr, outBuf uint64, err error) {
	const threadLocalCapture = 1
	if err := routedCUDAError("begin codec graph capture", c.gd.beginCapture(c.stream, threadLocalCapture)); err != nil {
		return 0, 0, err
	}
	var graph uintptr
	captured := true
	defer func() {
		if captured {
			_ = c.gd.endCapture(c.stream, &graph)
		}
		if graph != 0 {
			err = errors.Join(err, routedCUDAError("destroy codec graph", c.gd.destroyGraph(graph)))
		}
	}()
	curBuf, launchErr := c.launchDecodeLocked(frames, outLen, vqDim, qDim, kvDim)
	captured = false
	endErr := routedCUDAError("end codec graph capture", c.gd.endCapture(c.stream, &graph))
	if err := errors.Join(launchErr, endErr); err != nil {
		return 0, 0, err
	}
	if err := routedCUDAError("instantiate codec graph", c.gd.instantiate(&exec, graph, 0)); err != nil {
		return 0, 0, err
	}
	return exec, curBuf, nil
}

func (c *Qwen3TTSCodec12HzCUDA) launchDecodeLocked(frames, outLen, vqDim, qDim, kvDim int) (uint64, error) {
	cfg := c.cfg
	{

		// Stage 1: SplitResidualVectorQuantizer decode -> bufA [CodebookDim, frames]
		f32 := int32(frames)
		nq32 := int32(cfg.NumQuantizers)
		cbSize32 := int32(cfg.CodebookSize)
		vqDim32 := int32(vqDim)
		vqTotal := vqDim * frames
		var zero uint64

		qStart0, qCnt0 := int32(0), int32(1)
		if err := c.launch3D(c.rvqGatherFn, (vqTotal+255)/256, 1, 1, 256, 1,
			unsafe.Pointer(&c.codesBuf), unsafe.Pointer(&c.firstCB), unsafe.Pointer(&c.bufB),
			unsafe.Pointer(&f32), unsafe.Pointer(&nq32), unsafe.Pointer(&qStart0), unsafe.Pointer(&qCnt0),
			unsafe.Pointer(&cbSize32), unsafe.Pointer(&vqDim32)); err != nil {
			return 0, err
		}
		if err := c.launchConvK1(c.bufB, c.firstOutProj, zero, c.bufA, vqDim, cfg.CodebookDim, frames, 0); err != nil {
			return 0, err
		}
		qStart1, qCnt1 := int32(1), int32(cfg.NumQuantizers-1)
		if err := c.launch3D(c.rvqGatherFn, (vqTotal+255)/256, 1, 1, 256, 1,
			unsafe.Pointer(&c.codesBuf), unsafe.Pointer(&c.restCB), unsafe.Pointer(&c.bufB),
			unsafe.Pointer(&f32), unsafe.Pointer(&nq32), unsafe.Pointer(&qStart1), unsafe.Pointer(&qCnt1),
			unsafe.Pointer(&cbSize32), unsafe.Pointer(&vqDim32)); err != nil {
			return 0, err
		}
		if err := c.launchConvK1(c.bufB, c.restOutProj, zero, c.bufA, vqDim, cfg.CodebookDim, frames, 1); err != nil {
			return 0, err
		}

		// Stage 2: pre_conv -> bufB [LatentDim, frames], transpose -> bufD [frames, LatentDim]
		if err := c.launchConv1d(c.preConv, c.bufA, c.bufB, frames, 0, 0); err != nil {
			return 0, err
		}
		if err := c.launchTranspose(c.bufB, c.bufD, cfg.LatentDim, frames); err != nil {
			return 0, err
		}

		// Stage 3: PreTransformer (bufD -> bufA [frames, Hidden] -> ... -> bufH [frames, LatentDim])
		if err := c.launchLinear(c.preInProj, c.bufD, c.bufA, frames); err != nil {
			return 0, err
		}
		invThetaLog := float32(math.Log(cfg.RopeTheta))
		attnScale := float32(1.0 / math.Sqrt(float64(cfg.HeadDim)))
		qh32, kvh32, hd32, win32 := int32(cfg.NumAttentionHeads), int32(cfg.NumKeyValueHeads), int32(cfg.HeadDim), int32(cfg.SlidingWindow)
		half := cfg.HeadDim / 2
		for _, dl := range c.preLayers {
			if err := c.launchRMSNorm(c.bufA, dl.norm1, c.bufD, frames, cfg.HiddenSize, cfg.RMSNormEps); err != nil {
				return 0, err
			}
			if err := c.launchLinear(dl.qProj, c.bufD, c.bufE, frames); err != nil {
				return 0, err
			}
			if err := c.launchLinear(dl.kProj, c.bufD, c.bufF, frames); err != nil {
				return 0, err
			}
			if err := c.launchLinear(dl.vProj, c.bufD, c.bufG, frames); err != nil {
				return 0, err
			}
			qRopeN := frames * cfg.NumAttentionHeads * half
			if err := c.launch3D(c.ropeFn, (qRopeN+255)/256, 1, 1, 256, 1,
				unsafe.Pointer(&c.bufE), unsafe.Pointer(&f32), unsafe.Pointer(&qh32), unsafe.Pointer(&hd32), unsafe.Pointer(&invThetaLog)); err != nil {
				return 0, err
			}
			kRopeN := frames * cfg.NumKeyValueHeads * half
			if err := c.launch3D(c.ropeFn, (kRopeN+255)/256, 1, 1, 256, 1,
				unsafe.Pointer(&c.bufF), unsafe.Pointer(&f32), unsafe.Pointer(&kvh32), unsafe.Pointer(&hd32), unsafe.Pointer(&invThetaLog)); err != nil {
				return 0, err
			}
			if err := c.launch3D(c.attnFn, frames*cfg.NumAttentionHeads, 1, 1, 128, 1,
				unsafe.Pointer(&c.bufE), unsafe.Pointer(&c.bufF), unsafe.Pointer(&c.bufG), unsafe.Pointer(&c.bufH),
				unsafe.Pointer(&f32), unsafe.Pointer(&qh32), unsafe.Pointer(&kvh32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&attnScale), unsafe.Pointer(&win32)); err != nil {
				return 0, err
			}
			if err := c.launchLinear(dl.oProj, c.bufH, c.bufB, frames); err != nil {
				return 0, err
			}
			h32 := int32(cfg.HiddenSize)
			totH := frames * cfg.HiddenSize
			if err := c.launch3D(c.scaledResFn, (totH+255)/256, 1, 1, 256, 1,
				unsafe.Pointer(&c.bufA), unsafe.Pointer(&c.bufB), unsafe.Pointer(&dl.attnLS),
				unsafe.Pointer(&f32), unsafe.Pointer(&h32)); err != nil {
				return 0, err
			}

			// MLP
			if err := c.launchRMSNorm(c.bufA, dl.norm2, c.bufD, frames, cfg.HiddenSize, cfg.RMSNormEps); err != nil {
				return 0, err
			}
			if err := c.launchLinear(dl.gate, c.bufD, c.bufE, frames); err != nil {
				return 0, err
			}
			if err := c.launchLinear(dl.up, c.bufD, c.bufF, frames); err != nil {
				return 0, err
			}
			totI := int32(frames * cfg.IntermediateSize)
			if err := c.launch3D(c.swigluFn, (int(totI)+255)/256, 1, 1, 256, 1,
				unsafe.Pointer(&c.bufE), unsafe.Pointer(&c.bufF), unsafe.Pointer(&totI)); err != nil {
				return 0, err
			}
			if err := c.launchLinear(dl.down, c.bufE, c.bufB, frames); err != nil {
				return 0, err
			}
			if err := c.launch3D(c.scaledResFn, (totH+255)/256, 1, 1, 256, 1,
				unsafe.Pointer(&c.bufA), unsafe.Pointer(&c.bufB), unsafe.Pointer(&dl.mlpLS),
				unsafe.Pointer(&f32), unsafe.Pointer(&h32)); err != nil {
				return 0, err
			}
		}
		if err := c.launchRMSNorm(c.bufA, c.preNorm, c.bufD, frames, cfg.HiddenSize, cfg.RMSNormEps); err != nil {
			return 0, err
		}
		if err := c.launchLinear(c.preOutProj, c.bufD, c.bufH, frames); err != nil {
			return 0, err
		}
		if err := c.launchTranspose(c.bufH, c.bufA, frames, cfg.LatentDim); err != nil {
			return 0, err
		}

		// Stage 4: upsample blocks (CausalTransConv1d + ConvNeXtBlock)
		curT := frames
		for i, st := range c.upsample {
			if err := c.launchConvTrans(st.transConv, c.bufA, c.bufB, curT); err != nil {
				return 0, err
			}
			curT *= cfg.UpsamplingRatios[i]
			cn := st.convNeXt
			if err := c.launchConv1d(cn.dwconv, c.bufB, c.bufA, curT, 0, 0); err != nil {
				return 0, err
			}
			if err := c.launchTranspose(c.bufA, c.bufC, cfg.LatentDim, curT); err != nil {
				return 0, err
			}
			t32 := int32(curT)
			lat32 := int32(cfg.LatentDim)
			epsLN := float32(1e-6)
			if err := c.launch3D(c.layerNormFn, curT, 1, 1, 256, 1,
				unsafe.Pointer(&c.bufC), unsafe.Pointer(&cn.normW), unsafe.Pointer(&cn.normB), unsafe.Pointer(&c.bufA),
				unsafe.Pointer(&t32), unsafe.Pointer(&lat32), unsafe.Pointer(&epsLN)); err != nil {
				return 0, err
			}
			if err := c.launchLinear(cn.pwconv1, c.bufA, c.bufC, curT); err != nil {
				return 0, err
			}
			nWide := int32(curT * 4 * cfg.LatentDim)
			if err := c.launch3D(c.geluFn, (int(nWide)+255)/256, 1, 1, 256, 1,
				unsafe.Pointer(&c.bufC), unsafe.Pointer(&nWide)); err != nil {
				return 0, err
			}
			if err := c.launchLinear(cn.pwconv2, c.bufC, c.bufA, curT); err != nil {
				return 0, err
			}
			if err := c.launchTranspose(c.bufB, c.bufC, cfg.LatentDim, curT); err != nil {
				return 0, err
			}
			totLat := curT * cfg.LatentDim
			if err := c.launch3D(c.scaledResFn, (totLat+255)/256, 1, 1, 256, 1,
				unsafe.Pointer(&c.bufC), unsafe.Pointer(&c.bufA), unsafe.Pointer(&cn.gamma),
				unsafe.Pointer(&t32), unsafe.Pointer(&lat32)); err != nil {
				return 0, err
			}
			if err := c.launchTranspose(c.bufC, c.bufA, curT, cfg.LatentDim); err != nil {
				return 0, err
			}
		}

		// Stage 5: decoder blocks
		if err := c.launchConv1d(c.decInConv, c.bufA, c.bufB, curT, 0, 0); err != nil {
			return 0, err
		}
		curBuf, tmp1, tmp2 := c.bufB, c.bufA, c.bufC
		for i, blk := range c.decBlocks {
			inDim := cfg.DecoderDim >> i
			outDim := cfg.DecoderDim >> (i + 1)
			if err := c.launchSnake(blk.act, curBuf, tmp1, inDim, curT); err != nil {
				return 0, err
			}
			if err := c.launchConvTrans(blk.transConv, tmp1, curBuf, curT); err != nil {
				return 0, err
			}
			curT *= cfg.UpsampleRates[i]
			for rIdx := range blk.resUnits {
				ru := blk.resUnits[rIdx]
				if err := c.launchSnake(ru.act1, curBuf, tmp1, outDim, curT); err != nil {
					return 0, err
				}
				if err := c.launchConv1d(ru.conv1, tmp1, tmp2, curT, 0, 0); err != nil {
					return 0, err
				}
				if err := c.launchSnake(ru.act2, tmp2, tmp1, outDim, curT); err != nil {
					return 0, err
				}
				if err := c.launchConv1d(ru.conv2, tmp1, curBuf, curT, 1, 0); err != nil {
					return 0, err
				}
			}
		}
		outCh := cfg.DecoderDim >> len(cfg.UpsampleRates)
		if err := c.launchSnake(c.decAct, curBuf, tmp1, outCh, curT); err != nil {
			return 0, err
		}
		if err := c.launchConv1d(c.decOutConv, tmp1, curBuf, curT, 0, 1); err != nil {
			return 0, err
		}

		if curT != outLen {
			return 0, fmt.Errorf("qwen3tts codec: internal length mismatch curT=%d outLen=%d", curT, outLen)
		}
		_ = qDim
		_ = kvDim
		return curBuf, nil
	}
}

func (c *Qwen3TTSCodec12HzCUDA) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.lib == 0 {
		return nil
	}
	var err error
	if c.ctx != 0 {
		err = errors.Join(err, c.withContext(func() error {
			var inner error
			inner = errors.Join(inner, c.clearGraphCacheLocked())
			if c.stream != 0 {
				inner = errors.Join(inner, routedCUDAError("destroy Qwen3TTS codec stream", c.d.streamDestroy(c.stream)))
				c.stream = 0
			}
			if c.scratchAlloc != 0 {
				inner = errors.Join(inner, routedCUDAError("free Qwen3TTS scratch", c.d.free(c.scratchAlloc)))
				c.scratchAlloc = 0
				c.scratchBytes = 0
				c.scratchCapFrames = 0
			}
			if c.weightsAlloc != 0 {
				inner = errors.Join(inner, routedCUDAError("free Qwen3TTS weights", c.d.free(c.weightsAlloc)))
				c.weightsAlloc = 0
				c.weightsBytes = 0
			}
			if c.tcModule != 0 {
				inner = errors.Join(inner, routedCUDAError("unload Qwen3TTS TC module", c.d.unload(c.tcModule)))
				c.tcModule = 0
				c.hasTC = false
			}
			if c.module != 0 {
				inner = errors.Join(inner, routedCUDAError("unload Qwen3TTS module", c.d.unload(c.module)))
				c.module = 0
			}
			return inner
		}))
		err = errors.Join(err, routedCUDAError("release CUDA context", c.d.release(c.device)))
		c.ctx = 0
	}
	err = errors.Join(err, closeCUDADriverLib(c.lib))
	c.lib = 0
	return err
}
