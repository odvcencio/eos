//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"bytes"
	_ "embed"
	"errors"
	"fmt"
	"math"
	"runtime"
	"sync"
	"unsafe"
)

//go:generate sh -c "nvcc -arch=compute_75 -ptx -O3 -std=c++11 qwen3tts_codepred.cu -o qwen3tts_codepred.ptx && gzip -9 -n -f qwen3tts_codepred.ptx"
//go:embed qwen3tts_codepred.ptx.gz
var qwen3TTSCodePredPTX []byte

type q3cpFormat uint8

const (
	q3cpFmtF32 q3cpFormat = iota
	q3cpFmtQ8
	q3cpFmtQ4
)

type q3cpLinearDev struct {
	format    q3cpFormat
	rows      int
	cols      int
	groupSize int
	data      uint64
	scales    uint64
	bias      uint64
}

type q3cpLayerDev struct {
	norm1 uint64
	qProj q3cpLinearDev
	kProj q3cpLinearDev
	vProj q3cpLinearDev
	oProj q3cpLinearDev
	qNorm uint64
	kNorm uint64
	norm2 uint64
	gate  q3cpLinearDev
	up    q3cpLinearDev
	down  q3cpLinearDev
}

type q3cpEmbedDev struct {
	vocab int
	raw   uint64
	proj  uint64
}

type q3cpGraphDriver struct {
	beginCapture  func(uintptr, int32) int32
	endCapture    func(uintptr, *uintptr) int32
	instantiate   func(*uintptr, uintptr, uint64) int32
	destroyGraph  func(uintptr) int32
	launch        func(uintptr, uintptr) int32
	destroyExec   func(uintptr) int32
}

type q3cpParamsHost struct {
	code0       int32
	doSample    int32
	temperature float32
	topK        int32
	topP        float32
	pad         int32
	seed        uint64
}

// Qwen3TTSCodePredictorCUDA runs the entire Qwen3-TTS 12Hz CodePredictor
// (T=2 prefill + NumSubCodes-1 decode steps + Top-K/Top-P/greedy sampling +
// sumEmbed accumulation) inside ONE captured CUDA Graph using purego.
type Qwen3TTSCodePredictorCUDA struct {
	mu      sync.Mutex
	d       routedQ4Driver
	gd      q3cpGraphDriver
	lib     uintptr
	ctx     uintptr
	module  uintptr
	stream  uintptr
	graphEx uintptr
	device  int32
	devName string

	projTableF32Fn uintptr
	projTableQ8Fn  uintptr
	projTableQ4Fn  uintptr
	gatherEmbedFn       uintptr
	accumEmbedFn        uintptr
	rmsNormFn           uintptr
	addRMSNormFn        uintptr
	gemvF32Fn           uintptr
	gemvQ8Fn            uintptr
	gemvQ8TwoRowFn      uintptr
	gemvQ4Fn            uintptr
	gemvQ4TwoRowFn      uintptr
	gemvGateUpSwiGLUQ8  uintptr
	gemvGateUpSwiGLUQ4  uintptr
	quantXQ464Fn        uintptr
	addRMSNormQ4Fn      uintptr
	gemvQ4DP4AFn        uintptr
	gemvQKVQ4DP4AFn     uintptr
	gemvGateUpQ4DP4AFn  uintptr
	quantXQ864Fn        uintptr
	addRMSNormQ8Fn      uintptr
	gemvQ8DP4AFn        uintptr
	gemvQKVQ8DP4AFn     uintptr
	gemvGateUpQ8DP4AFn  uintptr
	gemmT2F32Fn         uintptr
	gemmT2Q8Fn     uintptr
	gemmT2Q4Fn     uintptr
	qkNormRopeKVFn uintptr
	attnFn         uintptr
	attnQ8Fn       uintptr
	swigluFn       uintptr
	sampleFn       uintptr

	cfg        Qwen3TTSCodePredictorConfig
	maxSeq     int
	hasSmallP  bool
	smallProj  q3cpLinearDev
	talkerEmb  q3cpEmbedDev
	cpEmbeds   []q3cpEmbedDev
	layers     []q3cpLayerDev
	finalNorm  uint64
	lmHeads    []q3cpLinearDev
	cosTable   uint64
	sinTable   uint64

	weightsAlloc uint64
	weightsBytes uint64
	projAlloc    uint64
	projBytes    uint64
	workAlloc    uint64
	workBytes    uint64

	// Static graph-addressed buffers inside workAlloc
	dParams        uint64
	dPastHidden    uint64
	dOutSub        uint64
	dSumEmbed      uint64
	dHidden        uint64 // [2, HiddenSize]
	dNorm          uint64 // [2, HiddenSize]
	dDelta         uint64 // [HiddenSize] scratch for fused Add+RMSNorm
	dQ             uint64 // [2, qDim]
	dK             uint64 // [2, kvDim]
	dV             uint64 // [2, kvDim]
	dAttnOut       uint64 // [2, qDim]
	dGate          uint64 // [2, IntermediateSize]
	dUp            uint64 // [2, IntermediateSize]
	dLogits        uint64 // [maxVocab]
	dSampleWork    uint64 // [maxVocab]
	dSampleTopVal  uint64 // [maxVocab]
	dSampleTopIdx  uint64 // [maxVocab]
	dQXE           uint64
	dQXO           uint64
	dQX8           uint64
	dQXS           uint64
	dQXSum         uint64
	dKCache        []uint64
	dVCache        []uint64
	maxLMVocab     int
	hostParams     q3cpParamsHost

	// Pinned host staging slab (cuMemHostAlloc) for async HtoD/DtoH DMA.
	hSlab        unsafe.Pointer
	hParams      *q3cpParamsHost
	hPastHidden  []float32
	hOutSub      []int32
	hSumEmbed    []float32
}

func q3cpAlign256(n int) int { return (n + 255) &^ 255 }

func q3cpParseLinear(src Qwen3TTSCodePredictorLinear, wantRows, wantCols int, name string) (q3cpFormat, []byte, []float32, []float32, int, error) {
	if src.Rows != wantRows || src.Cols != wantCols {
		return 0, nil, nil, nil, 0, fmt.Errorf("qwen3tts codepred: %s shape=(%d,%d), want (%d,%d)", name, src.Rows, src.Cols, wantRows, wantCols)
	}
	if len(src.Bias) != 0 && len(src.Bias) != wantRows {
		return 0, nil, nil, nil, 0, fmt.Errorf("qwen3tts codepred: %s bias len=%d, want %d", name, len(src.Bias), wantRows)
	}
	fmtStr := src.Format
	if fmtStr == "" {
		fmtStr = "f32"
	}
	switch fmtStr {
	case "f32":
		want := wantRows * wantCols
		if len(src.F32) != want {
			return 0, nil, nil, nil, 0, fmt.Errorf("qwen3tts codepred: %s f32 len=%d, want %d", name, len(src.F32), want)
		}
		var raw []byte
		if want > 0 {
			raw = unsafe.Slice((*byte)(unsafe.Pointer(&src.F32[0])), want*4)
		}
		return q3cpFmtF32, raw, nil, src.Bias, 0, nil
	case "q8":
		if src.GroupSize <= 0 {
			return 0, nil, nil, nil, 0, fmt.Errorf("qwen3tts codepred: %s q8 invalid groupSize=%d", name, src.GroupSize)
		}
		want := wantRows * wantCols
		groupsPerRow := (wantCols + src.GroupSize - 1) / src.GroupSize
		wantScales := wantRows * groupsPerRow
		if len(src.Q8) != want {
			return 0, nil, nil, nil, 0, fmt.Errorf("qwen3tts codepred: %s q8 len=%d, want %d", name, len(src.Q8), want)
		}
		if len(src.Scales) != wantScales {
			return 0, nil, nil, nil, 0, fmt.Errorf("qwen3tts codepred: %s q8 scales len=%d, want %d", name, len(src.Scales), wantScales)
		}
		var raw []byte
		if want > 0 {
			raw = unsafe.Slice((*byte)(unsafe.Pointer(&src.Q8[0])), want)
		}
		return q3cpFmtQ8, raw, src.Scales, src.Bias, src.GroupSize, nil
	case "q4":
		if src.GroupSize <= 0 {
			return 0, nil, nil, nil, 0, fmt.Errorf("qwen3tts codepred: %s q4 invalid groupSize=%d", name, src.GroupSize)
		}
		bytesPerRow := (wantCols + 1) >> 1
		groupsPerRow := (wantCols + src.GroupSize - 1) / src.GroupSize
		wantBytes := wantRows * bytesPerRow
		wantScales := wantRows * groupsPerRow
		if len(src.Q4) != wantBytes {
			return 0, nil, nil, nil, 0, fmt.Errorf("qwen3tts codepred: %s q4 len=%d, want %d", name, len(src.Q4), wantBytes)
		}
		if len(src.Scales) != wantScales {
			return 0, nil, nil, nil, 0, fmt.Errorf("qwen3tts codepred: %s q4 scales len=%d, want %d", name, len(src.Scales), wantScales)
		}
		return q3cpFmtQ4, src.Q4, src.Scales, src.Bias, src.GroupSize, nil
	default:
		return 0, nil, nil, nil, 0, fmt.Errorf("qwen3tts codepred: %s unsupported format %q", name, fmtStr)
	}
}

// NewQwen3TTSCodePredictorCUDA uploads weights, pre-projects codec embeddings once on GPU
// (if SmallToMTPProj != nil), and captures a single CUDA Graph for PredictFrame.
func NewQwen3TTSCodePredictorCUDA(deviceID int, cfg Qwen3TTSCodePredictorConfig, w Qwen3TTSCodePredictorWeights) (_ *Qwen3TTSCodePredictorCUDA, setupErr error) {
	if deviceID < 0 {
		return nil, fmt.Errorf("qwen3tts codepred: invalid deviceID=%d", deviceID)
	}
	if cfg.TalkerHiddenSize <= 0 || cfg.HiddenSize <= 0 || cfg.IntermediateSize <= 0 ||
		cfg.NumHiddenLayers <= 0 || cfg.NumAttentionHeads <= 0 || cfg.NumKeyValueHeads <= 0 ||
		cfg.HeadDim <= 0 || cfg.VocabSize <= 0 || cfg.NumSubCodes <= 0 {
		return nil, fmt.Errorf("qwen3tts codepred: invalid config %+v", cfg)
	}
	if cfg.NumAttentionHeads%cfg.NumKeyValueHeads != 0 {
		return nil, fmt.Errorf("qwen3tts codepred: numAttentionHeads=%d not divisible by numKeyValueHeads=%d", cfg.NumAttentionHeads, cfg.NumKeyValueHeads)
	}
	if cfg.HeadDim > 256 || (cfg.HeadDim&1) != 0 {
		return nil, fmt.Errorf("qwen3tts codepred: headDim=%d must be even and <= 256", cfg.HeadDim)
	}
	if cfg.RMSNormEps <= 0 {
		cfg.RMSNormEps = 1e-6
	}
	if cfg.RopeTheta <= 0 {
		cfg.RopeTheta = 1000000.0
	}
	if w.SmallToMTPProj == nil && cfg.TalkerHiddenSize != cfg.HiddenSize {
		return nil, fmt.Errorf("qwen3tts codepred: SmallToMTPProj is nil but TalkerHiddenSize=%d != HiddenSize=%d", cfg.TalkerHiddenSize, cfg.HiddenSize)
	}
	if len(w.Layers) != cfg.NumHiddenLayers {
		return nil, fmt.Errorf("qwen3tts codepred: Layers len=%d, want %d", len(w.Layers), cfg.NumHiddenLayers)
	}
	if len(w.FinalNorm) != cfg.HiddenSize {
		return nil, fmt.Errorf("qwen3tts codepred: FinalNorm len=%d, want %d", len(w.FinalNorm), cfg.HiddenSize)
	}
	if len(w.LMHeads) != cfg.NumSubCodes {
		return nil, fmt.Errorf("qwen3tts codepred: LMHeads len=%d, want %d", len(w.LMHeads), cfg.NumSubCodes)
	}
	if len(w.CPCodecEmbeds) < cfg.NumSubCodes-1 {
		return nil, fmt.Errorf("qwen3tts codepred: CPCodecEmbeds len=%d, want >= %d", len(w.CPCodecEmbeds), cfg.NumSubCodes-1)
	}
	if len(w.TalkerCodecEmbed) == 0 || len(w.TalkerCodecEmbed)%cfg.TalkerHiddenSize != 0 {
		return nil, fmt.Errorf("qwen3tts codepred: TalkerCodecEmbed len=%d not positive multiple of TalkerHiddenSize=%d", len(w.TalkerCodecEmbed), cfg.TalkerHiddenSize)
	}
	talkerVocab := len(w.TalkerCodecEmbed) / cfg.TalkerHiddenSize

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

	cp := &Qwen3TTSCodePredictorCUDA{
		lib:       lib,
		cfg:       cfg,
		maxSeq:    cfg.NumSubCodes + 1, // 2 prefill tokens + (NumSubCodes-1) decode tokens
		hasSmallP: w.SmallToMTPProj != nil,
		cpEmbeds:  make([]q3cpEmbedDev, len(w.CPCodecEmbeds)),
		layers:    make([]q3cpLayerDev, cfg.NumHiddenLayers),
		lmHeads:   make([]q3cpLinearDev, cfg.NumSubCodes),
		dKCache:   make([]uint64, cfg.NumHiddenLayers),
		dVCache:   make([]uint64, cfg.NumHiddenLayers),
	}
	for _, s := range []struct {
		name string
		fn   any
	}{
		{"cuInit", &cp.d.init}, {"cuDeviceGet", &cp.d.device}, {"cuDeviceGetName", &cp.d.name},
		{"cuDevicePrimaryCtxRetain", &cp.d.retain}, {"cuDevicePrimaryCtxRelease_v2", &cp.d.release},
		{"cuCtxPushCurrent_v2", &cp.d.push}, {"cuCtxPopCurrent_v2", &cp.d.pop},
		{"cuMemAlloc_v2", &cp.d.alloc}, {"cuMemFree_v2", &cp.d.free},
		{"cuMemHostAlloc", &cp.d.hostAlloc}, {"cuMemFreeHost", &cp.d.hostFree},
		{"cuMemcpyHtoD_v2", &cp.d.upload}, {"cuMemcpyHtoDAsync_v2", &cp.d.uploadAsync},
		{"cuMemcpyDtoHAsync_v2", &cp.d.downloadAsync}, {"cuMemcpyDtoDAsync_v2", &cp.d.copyAsync},
		{"cuStreamCreate", &cp.d.streamCreate}, {"cuStreamDestroy_v2", &cp.d.streamDestroy},
		{"cuStreamSynchronize", &cp.d.streamSync},
		{"cuStreamBeginCapture_v2", &cp.gd.beginCapture}, {"cuStreamEndCapture", &cp.gd.endCapture},
		{"cuGraphInstantiateWithFlags", &cp.gd.instantiate}, {"cuGraphDestroy", &cp.gd.destroyGraph},
		{"cuGraphLaunch", &cp.gd.launch}, {"cuGraphExecDestroy", &cp.gd.destroyExec},
		{"cuModuleLoadData", &cp.d.load}, {"cuModuleGetFunction", &cp.d.function}, {"cuModuleUnload", &cp.d.unload},
		{"cuLaunchKernel", &cp.d.launch},
	} {
		addr, err := lookupCUDASym(lib, s.name)
		if err != nil {
			return nil, fmt.Errorf("load CUDA symbol %s: %w", s.name, err)
		}
		registerCUDAFunc(s.fn, addr)
	}
	if err := routedCUDAError("cuInit", cp.d.init(0)); err != nil {
		return nil, err
	}
	if err := routedCUDAError("cuDeviceGet", cp.d.device(&cp.device, int32(deviceID))); err != nil {
		return nil, err
	}
	var devNameBuf [256]byte
	if err := routedCUDAError("cuDeviceGetName", cp.d.name(&devNameBuf[0], int32(len(devNameBuf)), cp.device)); err != nil {
		return nil, err
	}
	cp.devName = string(bytes.TrimRight(devNameBuf[:], "\x00"))
	if err := routedCUDAError("cuDevicePrimaryCtxRetain", cp.d.retain(&cp.ctx, cp.device)); err != nil {
		return nil, err
	}
	release = false
	defer func() {
		if setupErr != nil {
			_ = cp.Close()
		}
	}()

	type uploadItem struct {
		dst  *uint64
		data []byte
	}
	var uploads []uploadItem
	addBytes := func(dst *uint64, data []byte) {
		if len(data) == 0 {
			return
		}
		uploads = append(uploads, uploadItem{dst: dst, data: data})
	}
	addF32 := func(dst *uint64, data []float32) {
		if len(data) == 0 {
			return
		}
		addBytes(dst, unsafe.Slice((*byte)(unsafe.Pointer(&data[0])), len(data)*4))
	}
	addLinear := func(dst *q3cpLinearDev, src Qwen3TTSCodePredictorLinear, rows, cols int, name string) error {
		f, raw, scales, bias, gs, err := q3cpParseLinear(src, rows, cols, name)
		if err != nil {
			return err
		}
		dst.format = f
		dst.rows = rows
		dst.cols = cols
		dst.groupSize = gs
		addBytes(&dst.data, raw)
		addF32(&dst.scales, scales)
		addF32(&dst.bias, bias)
		return nil
	}

	cp.talkerEmb.vocab = talkerVocab
	addF32(&cp.talkerEmb.raw, w.TalkerCodecEmbed)
	for g, emb := range w.CPCodecEmbeds {
		if len(emb) == 0 || len(emb)%cfg.TalkerHiddenSize != 0 {
			return nil, fmt.Errorf("qwen3tts codepred: CPCodecEmbeds[%d] len=%d not positive multiple of TalkerHiddenSize=%d", g, len(emb), cfg.TalkerHiddenSize)
		}
		cp.cpEmbeds[g].vocab = len(emb) / cfg.TalkerHiddenSize
		addF32(&cp.cpEmbeds[g].raw, emb)
	}
	if w.SmallToMTPProj != nil {
		if err := addLinear(&cp.smallProj, *w.SmallToMTPProj, cfg.HiddenSize, cfg.TalkerHiddenSize, "SmallToMTPProj"); err != nil {
			return nil, err
		}
	}
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	for i, l := range w.Layers {
		dl := &cp.layers[i]
		if len(l.InputLayernorm) != cfg.HiddenSize || len(l.PostAttentionLayernorm) != cfg.HiddenSize {
			return nil, fmt.Errorf("qwen3tts codepred: layer %d layernorm len mismatch", i)
		}
		if len(l.QNorm) != cfg.HeadDim || len(l.KNorm) != cfg.HeadDim {
			return nil, fmt.Errorf("qwen3tts codepred: layer %d q/k norm len mismatch", i)
		}
		addF32(&dl.norm1, l.InputLayernorm)
		if err := addLinear(&dl.qProj, l.QProj, qDim, cfg.HiddenSize, fmt.Sprintf("layer[%d].q_proj", i)); err != nil {
			return nil, err
		}
		if err := addLinear(&dl.kProj, l.KProj, kvDim, cfg.HiddenSize, fmt.Sprintf("layer[%d].k_proj", i)); err != nil {
			return nil, err
		}
		if err := addLinear(&dl.vProj, l.VProj, kvDim, cfg.HiddenSize, fmt.Sprintf("layer[%d].v_proj", i)); err != nil {
			return nil, err
		}
		if err := addLinear(&dl.oProj, l.OProj, cfg.HiddenSize, qDim, fmt.Sprintf("layer[%d].o_proj", i)); err != nil {
			return nil, err
		}
		addF32(&dl.qNorm, l.QNorm)
		addF32(&dl.kNorm, l.KNorm)
		addF32(&dl.norm2, l.PostAttentionLayernorm)
		if err := addLinear(&dl.gate, l.GateProj, cfg.IntermediateSize, cfg.HiddenSize, fmt.Sprintf("layer[%d].gate_proj", i)); err != nil {
			return nil, err
		}
		if err := addLinear(&dl.up, l.UpProj, cfg.IntermediateSize, cfg.HiddenSize, fmt.Sprintf("layer[%d].up_proj", i)); err != nil {
			return nil, err
		}
		if err := addLinear(&dl.down, l.DownProj, cfg.HiddenSize, cfg.IntermediateSize, fmt.Sprintf("layer[%d].down_proj", i)); err != nil {
			return nil, err
		}
	}
	addF32(&cp.finalNorm, w.FinalNorm)
	cp.maxLMVocab = cfg.VocabSize
	for g, h := range w.LMHeads {
		if h.Rows <= 0 {
			return nil, fmt.Errorf("qwen3tts codepred: lm_head[%d] invalid rows=%d", g, h.Rows)
		}
		if h.Rows > cp.maxLMVocab {
			cp.maxLMVocab = h.Rows
		}
		if err := addLinear(&cp.lmHeads[g], h, h.Rows, cfg.HiddenSize, fmt.Sprintf("lm_head[%d]", g)); err != nil {
			return nil, err
		}
	}

	// Precompute NeoX RoPE tables for positions [0, maxSeq-1].
	half := cfg.HeadDim / 2
	cosTbl := make([]float32, cp.maxSeq*half)
	sinTbl := make([]float32, cp.maxSeq*half)
	for pos := 0; pos < cp.maxSeq; pos++ {
		for i := 0; i < half; i++ {
			invFreq := 1.0 / math.Pow(cfg.RopeTheta, float64(2*i)/float64(cfg.HeadDim))
			ang := float64(pos) * invFreq
			cosTbl[pos*half+i] = float32(math.Cos(ang))
			sinTbl[pos*half+i] = float32(math.Sin(ang))
		}
	}
	addF32(&cp.cosTable, cosTbl)
	addF32(&cp.sinTable, sinTbl)

	weightBytes := 0
	for _, u := range uploads {
		weightBytes += q3cpAlign256(len(u.data))
	}

	// Pre-projected embedding buffer size (only needed when SmallToMTPProj != nil).
	projBytes := 0
	if cp.hasSmallP {
		projBytes += q3cpAlign256(talkerVocab * cfg.HiddenSize * 4)
		for g := range cp.cpEmbeds {
			projBytes += q3cpAlign256(cp.cpEmbeds[g].vocab * cfg.HiddenSize * 4)
		}
	}

	// Working + KV cache buffer layout.
	qxCap := (max(cfg.TalkerHiddenSize, max(cfg.HiddenSize, max(qDim, cfg.IntermediateSize))) + 63) &^ 63
	workParts := []struct {
		dst   *uint64
		bytes int
	}{
		{&cp.dParams, q3cpAlign256(int(unsafe.Sizeof(q3cpParamsHost{})))},
		{&cp.dPastHidden, q3cpAlign256(cfg.TalkerHiddenSize * 4)},
		{&cp.dOutSub, q3cpAlign256(cfg.NumSubCodes * 4)},
		{&cp.dSumEmbed, q3cpAlign256(cfg.TalkerHiddenSize * 4)},
		{&cp.dHidden, q3cpAlign256(2 * cfg.HiddenSize * 4)},
		{&cp.dNorm, q3cpAlign256(2 * cfg.HiddenSize * 4)},
		{&cp.dDelta, q3cpAlign256(cfg.HiddenSize * 4)},
		{&cp.dQ, q3cpAlign256(2 * qDim * 4)},
		{&cp.dK, q3cpAlign256(2 * kvDim * 4)},
		{&cp.dV, q3cpAlign256(2 * kvDim * 4)},
		{&cp.dAttnOut, q3cpAlign256(2 * qDim * 4)},
		{&cp.dGate, q3cpAlign256(2 * cfg.IntermediateSize * 4)},
		{&cp.dUp, q3cpAlign256(2 * cfg.IntermediateSize * 4)},
		{&cp.dLogits, q3cpAlign256(cp.maxLMVocab * 4)},
		{&cp.dSampleWork, q3cpAlign256(cp.maxLMVocab * 4)},
		{&cp.dSampleTopVal, q3cpAlign256(cp.maxLMVocab * 4)},
		{&cp.dSampleTopIdx, q3cpAlign256(cp.maxLMVocab * 4)},
		{&cp.dQXE, q3cpAlign256(qxCap / 2)},
		{&cp.dQXO, q3cpAlign256(qxCap / 2)},
		{&cp.dQX8, q3cpAlign256(qxCap)},
		{&cp.dQXS, q3cpAlign256((qxCap / 64) * 4)},
		{&cp.dQXSum, q3cpAlign256((qxCap / 32) * 4)},
	}
	for l := 0; l < cfg.NumHiddenLayers; l++ {
		kvBytes := q3cpAlign256(cp.maxSeq * kvDim * 4)
		workParts = append(workParts,
			struct {
				dst   *uint64
				bytes int
			}{&cp.dKCache[l], kvBytes},
			struct {
				dst   *uint64
				bytes int
			}{&cp.dVCache[l], kvBytes},
		)
	}
	workBytes := 0
	for _, p := range workParts {
		workBytes += p.bytes
	}

	if err := cp.withContext(func() error {
		if err := routedCUDAError("load Qwen3TTS codepred PTX", loadPTXGZ(cp.d.load, &cp.module, qwen3TTSCodePredPTX)); err != nil {
			return err
		}
		for _, k := range []struct {
			name string
			fn   *uintptr
		}{
			{"q3cp_project_table_f32", &cp.projTableF32Fn},
			{"q3cp_project_table_q8", &cp.projTableQ8Fn},
			{"q3cp_project_table_q4", &cp.projTableQ4Fn},
			{"q3cp_gather_embed_f32", &cp.gatherEmbedFn},
			{"q3cp_accum_embed_f32", &cp.accumEmbedFn},
			{"q3cp_rmsnorm_f32", &cp.rmsNormFn},
			{"q3cp_add_rmsnorm_f32", &cp.addRMSNormFn},
			{"q3cp_gemv_f32", &cp.gemvF32Fn},
			{"q3cp_gemv_q8", &cp.gemvQ8Fn},
			{"q3cp_gemv_q8_2row", &cp.gemvQ8TwoRowFn},
			{"q3cp_gemv_q4", &cp.gemvQ4Fn},
			{"q3cp_gemv_q4_2row", &cp.gemvQ4TwoRowFn},
			{"q3cp_gemv_gate_up_swiglu_q8_2row", &cp.gemvGateUpSwiGLUQ8},
			{"q3cp_gemv_gate_up_swiglu_q4_2row", &cp.gemvGateUpSwiGLUQ4},
			{"q3cp_quant_x_q4_64", &cp.quantXQ464Fn},
			{"q3cp_add_rmsnorm_q4_f32", &cp.addRMSNormQ4Fn},
			{"q3cp_gemv_q4_dp4a", &cp.gemvQ4DP4AFn},
			{"q3cp_gemv_qkv_q4_dp4a", &cp.gemvQKVQ4DP4AFn},
			{"q3cp_gemv_gate_up_swiglu_q4_dp4a", &cp.gemvGateUpQ4DP4AFn},
			{"q3cp_quant_x_q8_64", &cp.quantXQ864Fn},
			{"q3cp_add_rmsnorm_q8_f32", &cp.addRMSNormQ8Fn},
			{"q3cp_gemv_q8_dp4a", &cp.gemvQ8DP4AFn},
			{"q3cp_gemv_qkv_q8_dp4a", &cp.gemvQKVQ8DP4AFn},
			{"q3cp_gemv_gate_up_swiglu_q8_dp4a", &cp.gemvGateUpQ8DP4AFn},
			{"q3cp_gemm_t2_f32", &cp.gemmT2F32Fn},
			{"q3cp_gemm_t2_q8", &cp.gemmT2Q8Fn},
			{"q3cp_gemm_t2_q4", &cp.gemmT2Q4Fn},
			{"q3cp_qknorm_rope_kv_f32", &cp.qkNormRopeKVFn},
			{"q3cp_attn_f32", &cp.attnFn},
			{"q3cp_attn_q8_f32", &cp.attnQ8Fn},
			{"q3cp_swiglu_f32", &cp.swigluFn},
			{"q3cp_sample_f32", &cp.sampleFn},
		} {
			if err := routedCUDAError(k.name, cp.d.function(k.fn, cp.module, k.name)); err != nil {
				return err
			}
		}
		if err := routedCUDAError("create Qwen3TTS codepred stream", cp.d.streamCreate(&cp.stream, 0)); err != nil {
			return err
		}
		if err := routedCUDAError("allocate Qwen3TTS codepred weights", cp.d.alloc(&cp.weightsAlloc, uintptr(weightBytes))); err != nil {
			return err
		}
		addr := cp.weightsAlloc
		for _, u := range uploads {
			*u.dst = addr
			if err := routedCUDAError("upload Qwen3TTS codepred weights", cp.d.upload(addr, unsafe.Pointer(&u.data[0]), uintptr(len(u.data)))); err != nil {
				return err
			}
			addr += uint64(q3cpAlign256(len(u.data)))
		}
		cp.weightsBytes = uint64(weightBytes)

		// Pre-project codec embeddings ONCE on GPU (or alias directly when no projection).
		if cp.hasSmallP {
			if err := routedCUDAError("allocate Qwen3TTS codepred projected embeds", cp.d.alloc(&cp.projAlloc, uintptr(projBytes))); err != nil {
				return err
			}
			paddr := cp.projAlloc
			cp.talkerEmb.proj = paddr
			paddr += uint64(q3cpAlign256(cp.talkerEmb.vocab * cfg.HiddenSize * 4))
			if err := cp.launchProjectTable(cp.talkerEmb.raw, cp.talkerEmb.proj, cp.talkerEmb.vocab); err != nil {
				return err
			}
			for g := range cp.cpEmbeds {
				cp.cpEmbeds[g].proj = paddr
				paddr += uint64(q3cpAlign256(cp.cpEmbeds[g].vocab * cfg.HiddenSize * 4))
				if err := cp.launchProjectTable(cp.cpEmbeds[g].raw, cp.cpEmbeds[g].proj, cp.cpEmbeds[g].vocab); err != nil {
					return err
				}
			}
			cp.projBytes = uint64(projBytes)
		} else {
			cp.talkerEmb.proj = cp.talkerEmb.raw
			for g := range cp.cpEmbeds {
				cp.cpEmbeds[g].proj = cp.cpEmbeds[g].raw
			}
		}

		if err := routedCUDAError("allocate Qwen3TTS codepred work buffers", cp.d.alloc(&cp.workAlloc, uintptr(workBytes))); err != nil {
			return err
		}
		waddr := cp.workAlloc
		for _, p := range workParts {
			*p.dst = waddr
			waddr += uint64(p.bytes)
		}
		cp.workBytes = uint64(workBytes)

		// Allocate single pinned host staging slab for async HtoD/DtoH DMA.
		paramsBytes := q3cpAlign256(int(unsafe.Sizeof(q3cpParamsHost{})))
		pastBytes := q3cpAlign256(cfg.TalkerHiddenSize * 4)
		outSubBytes := q3cpAlign256(cfg.NumSubCodes * 4)
		sumBytes := q3cpAlign256(cfg.TalkerHiddenSize * 4)
		slabBytes := paramsBytes + pastBytes + outSubBytes + sumBytes
		if err := routedCUDAError("alloc pinned codepred staging", cp.d.hostAlloc(&cp.hSlab, uintptr(slabBytes), 0)); err != nil {
			return err
		}
		hBase := uintptr(cp.hSlab)
		cp.hParams = (*q3cpParamsHost)(unsafe.Pointer(hBase))
		hBase += uintptr(paramsBytes)
		cp.hPastHidden = unsafe.Slice((*float32)(unsafe.Pointer(hBase)), cfg.TalkerHiddenSize)
		hBase += uintptr(pastBytes)
		cp.hOutSub = unsafe.Slice((*int32)(unsafe.Pointer(hBase)), cfg.NumSubCodes)
		hBase += uintptr(outSubBytes)
		cp.hSumEmbed = unsafe.Slice((*float32)(unsafe.Pointer(hBase)), cfg.TalkerHiddenSize)

		// Capture the ENTIRE frame prediction into ONE CUDA Graph.
		if err := cp.captureGraphLocked(); err != nil {
			return err
		}
		return routedCUDAError("sync Qwen3TTS codepred init", cp.d.streamSync(cp.stream))
	}); err != nil {
		return nil, err
	}
	return cp, nil
}

func (cp *Qwen3TTSCodePredictorCUDA) DeviceName() string { return cp.devName }
func (cp *Qwen3TTSCodePredictorCUDA) VRAMBytes() uint64 {
	return cp.weightsBytes + cp.projBytes + cp.workBytes
}

func (cp *Qwen3TTSCodePredictorCUDA) withContext(fn func() error) (err error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := routedCUDAError("cuCtxPushCurrent", cp.d.push(cp.ctx)); err != nil {
		return err
	}
	defer func() {
		var popped uintptr
		err = errors.Join(err, routedCUDAError("cuCtxPopCurrent", cp.d.pop(&popped)))
	}()
	return fn()
}

func (cp *Qwen3TTSCodePredictorCUDA) launchOn(fn uintptr, gx, gy, bx int, args ...unsafe.Pointer) error {
	return routedCUDAError("cuLaunchKernel", cp.d.launch(
		fn, uint32(gx), uint32(gy), 1, uint32(bx), 1, 1, 0, cp.stream,
		unsafe.Pointer(&args[0]), nil,
	))
}

func (cp *Qwen3TTSCodePredictorCUDA) launchProjectTable(rawTbl, projTbl uint64, V int) error {
	sp := cp.smallProj
	v32, in32, out32 := int32(V), int32(sp.cols), int32(sp.rows)
	gs32 := int32(sp.groupSize)
	gx := (sp.rows + 3) / 4
	switch sp.format {
	case q3cpFmtF32:
		return cp.launchOn(cp.projTableF32Fn, gx, V, 128,
			unsafe.Pointer(&rawTbl), unsafe.Pointer(&sp.data), unsafe.Pointer(&sp.bias), unsafe.Pointer(&projTbl),
			unsafe.Pointer(&v32), unsafe.Pointer(&in32), unsafe.Pointer(&out32))
	case q3cpFmtQ8:
		return cp.launchOn(cp.projTableQ8Fn, gx, V, 128,
			unsafe.Pointer(&rawTbl), unsafe.Pointer(&sp.data), unsafe.Pointer(&sp.scales), unsafe.Pointer(&sp.bias), unsafe.Pointer(&projTbl),
			unsafe.Pointer(&v32), unsafe.Pointer(&in32), unsafe.Pointer(&out32), unsafe.Pointer(&gs32))
	case q3cpFmtQ4:
		return cp.launchOn(cp.projTableQ4Fn, gx, V, 128,
			unsafe.Pointer(&rawTbl), unsafe.Pointer(&sp.data), unsafe.Pointer(&sp.scales), unsafe.Pointer(&sp.bias), unsafe.Pointer(&projTbl),
			unsafe.Pointer(&v32), unsafe.Pointer(&in32), unsafe.Pointer(&out32), unsafe.Pointer(&gs32))
	default:
		return fmt.Errorf("qwen3tts codepred: unsupported projection format %d", sp.format)
	}
}

func (cp *Qwen3TTSCodePredictorCUDA) launchLinearT1(l q3cpLinearDev, x, residual, out uint64) error {
	rows32, cols32, gs32 := int32(l.rows), int32(l.cols), int32(l.groupSize)
	gx := (l.rows + 3) / 4
	switch l.format {
	case q3cpFmtF32:
		return cp.launchOn(cp.gemvF32Fn, gx, 1, 128,
			unsafe.Pointer(&l.data), unsafe.Pointer(&x), unsafe.Pointer(&l.bias), unsafe.Pointer(&residual), unsafe.Pointer(&out),
			unsafe.Pointer(&rows32), unsafe.Pointer(&cols32))
	case q3cpFmtQ8:
		if l.rows >= 1024 && (l.cols&15) == 0 && l.groupSize >= 16 && (l.groupSize&(l.groupSize-1)) == 0 &&
			(l.data&15) == 0 && (x&15) == 0 {
			gx2 := (l.rows + 7) / 8
			return cp.launchOn(cp.gemvQ8TwoRowFn, gx2, 1, 128,
				unsafe.Pointer(&l.data), unsafe.Pointer(&l.scales), unsafe.Pointer(&x), unsafe.Pointer(&l.bias), unsafe.Pointer(&residual), unsafe.Pointer(&out),
				unsafe.Pointer(&rows32), unsafe.Pointer(&cols32), unsafe.Pointer(&gs32))
		}
		return cp.launchOn(cp.gemvQ8Fn, gx, 1, 128,
			unsafe.Pointer(&l.data), unsafe.Pointer(&l.scales), unsafe.Pointer(&x), unsafe.Pointer(&l.bias), unsafe.Pointer(&residual), unsafe.Pointer(&out),
			unsafe.Pointer(&rows32), unsafe.Pointer(&cols32), unsafe.Pointer(&gs32))
	case q3cpFmtQ4:
		if l.rows >= 1024 && (l.cols&15) == 0 && l.groupSize >= 16 && (l.groupSize&(l.groupSize-1)) == 0 &&
			(l.data&3) == 0 && (x&15) == 0 {
			gx2 := (l.rows + 7) / 8
			return cp.launchOn(cp.gemvQ4TwoRowFn, gx2, 1, 128,
				unsafe.Pointer(&l.data), unsafe.Pointer(&l.scales), unsafe.Pointer(&x), unsafe.Pointer(&l.bias), unsafe.Pointer(&residual), unsafe.Pointer(&out),
				unsafe.Pointer(&rows32), unsafe.Pointer(&cols32), unsafe.Pointer(&gs32))
		}
		return cp.launchOn(cp.gemvQ4Fn, gx, 1, 128,
			unsafe.Pointer(&l.data), unsafe.Pointer(&l.scales), unsafe.Pointer(&x), unsafe.Pointer(&l.bias), unsafe.Pointer(&residual), unsafe.Pointer(&out),
			unsafe.Pointer(&rows32), unsafe.Pointer(&cols32), unsafe.Pointer(&gs32))
	default:
		return fmt.Errorf("qwen3tts codepred: unsupported linear format %d", l.format)
	}
}

func (cp *Qwen3TTSCodePredictorCUDA) launchLinearT2(l q3cpLinearDev, x, residual, out uint64) error {
	rows32, cols32, gs32 := int32(l.rows), int32(l.cols), int32(l.groupSize)
	gx := (l.rows + 3) / 4
	switch l.format {
	case q3cpFmtF32:
		return cp.launchOn(cp.gemmT2F32Fn, gx, 1, 128,
			unsafe.Pointer(&l.data), unsafe.Pointer(&x), unsafe.Pointer(&l.bias), unsafe.Pointer(&residual), unsafe.Pointer(&out),
			unsafe.Pointer(&rows32), unsafe.Pointer(&cols32))
	case q3cpFmtQ8:
		return cp.launchOn(cp.gemmT2Q8Fn, gx, 1, 128,
			unsafe.Pointer(&l.data), unsafe.Pointer(&l.scales), unsafe.Pointer(&x), unsafe.Pointer(&l.bias), unsafe.Pointer(&residual), unsafe.Pointer(&out),
			unsafe.Pointer(&rows32), unsafe.Pointer(&cols32), unsafe.Pointer(&gs32))
	case q3cpFmtQ4:
		return cp.launchOn(cp.gemmT2Q4Fn, gx, 1, 128,
			unsafe.Pointer(&l.data), unsafe.Pointer(&l.scales), unsafe.Pointer(&x), unsafe.Pointer(&l.bias), unsafe.Pointer(&residual), unsafe.Pointer(&out),
			unsafe.Pointer(&rows32), unsafe.Pointer(&cols32), unsafe.Pointer(&gs32))
	default:
		return fmt.Errorf("qwen3tts codepred: unsupported linear format %d", l.format)
	}
}

func (cp *Qwen3TTSCodePredictorCUDA) launchRMSNorm(x, w, out uint64, T, C int) error {
	t32, c32 := int32(T), int32(C)
	eps := cp.cfg.RMSNormEps
	return cp.launchOn(cp.rmsNormFn, T, 1, 256,
		unsafe.Pointer(&x), unsafe.Pointer(&w), unsafe.Pointer(&out),
		unsafe.Pointer(&t32), unsafe.Pointer(&c32), unsafe.Pointer(&eps))
}

func (cp *Qwen3TTSCodePredictorCUDA) launchAddRMSNorm(x, delta, w, out uint64, C int) error {
	c32 := int32(C)
	eps := cp.cfg.RMSNormEps
	return cp.launchOn(cp.addRMSNormFn, 1, 1, 256,
		unsafe.Pointer(&x), unsafe.Pointer(&delta), unsafe.Pointer(&w), unsafe.Pointer(&out),
		unsafe.Pointer(&c32), unsafe.Pointer(&eps))
}

func (cp *Qwen3TTSCodePredictorCUDA) useQ4DP4A() bool {
	cfg := cp.cfg
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	if cfg.HiddenSize < 1024 || (cfg.HiddenSize&63) != 0 || (qDim&63) != 0 || (cfg.IntermediateSize&63) != 0 ||
		qDim < 1024 || kvDim < 1024 || cfg.IntermediateSize < 1024 {
		return false
	}
	for _, dl := range cp.layers {
		if dl.qProj.format != q3cpFmtQ4 || dl.kProj.format != q3cpFmtQ4 || dl.vProj.format != q3cpFmtQ4 ||
			dl.oProj.format != q3cpFmtQ4 || dl.gate.format != q3cpFmtQ4 || dl.up.format != q3cpFmtQ4 || dl.down.format != q3cpFmtQ4 ||
			dl.qProj.groupSize != 64 || dl.kProj.groupSize != 64 || dl.vProj.groupSize != 64 ||
			dl.oProj.groupSize != 64 || dl.gate.groupSize != 64 || dl.up.groupSize != 64 || dl.down.groupSize != 64 ||
			((dl.qProj.data|dl.kProj.data|dl.vProj.data|dl.oProj.data|dl.gate.data|dl.up.data|dl.down.data)&15) != 0 {
			return false
		}
	}
	return true
}

func (cp *Qwen3TTSCodePredictorCUDA) useQ8DP4A() bool {
	cfg := cp.cfg
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	if cfg.HiddenSize < 1024 || (cfg.HiddenSize&63) != 0 || (qDim&63) != 0 || (cfg.IntermediateSize&63) != 0 ||
		qDim < 1024 || kvDim < 1024 || cfg.IntermediateSize < 1024 {
		return false
	}
	for _, dl := range cp.layers {
		if dl.qProj.format != q3cpFmtQ8 || dl.kProj.format != q3cpFmtQ8 || dl.vProj.format != q3cpFmtQ8 ||
			dl.oProj.format != q3cpFmtQ8 || dl.gate.format != q3cpFmtQ8 || dl.up.format != q3cpFmtQ8 || dl.down.format != q3cpFmtQ8 ||
			dl.qProj.groupSize != 64 || dl.kProj.groupSize != 64 || dl.vProj.groupSize != 64 ||
			dl.oProj.groupSize != 64 || dl.gate.groupSize != 64 || dl.up.groupSize != 64 || dl.down.groupSize != 64 ||
			((dl.qProj.data|dl.kProj.data|dl.vProj.data|dl.oProj.data|dl.gate.data|dl.up.data|dl.down.data)&15) != 0 {
			return false
		}
	}
	return true
}

func (cp *Qwen3TTSCodePredictorCUDA) launchQuantXQ4(src uint64, cols int) error {
	c32 := int32(cols)
	gx := ((cols >> 6) + 3) / 4
	return cp.launchOn(cp.quantXQ464Fn, gx, 1, 128,
		unsafe.Pointer(&src), unsafe.Pointer(&cp.dQXE), unsafe.Pointer(&cp.dQXO),
		unsafe.Pointer(&cp.dQXS), unsafe.Pointer(&cp.dQXSum), unsafe.Pointer(&c32))
}

func (cp *Qwen3TTSCodePredictorCUDA) launchQuantXQ8(src uint64, cols int) error {
	c32 := int32(cols)
	gx := ((cols >> 6) + 3) / 4
	return cp.launchOn(cp.quantXQ864Fn, gx, 1, 128,
		unsafe.Pointer(&src), unsafe.Pointer(&cp.dQX8),
		unsafe.Pointer(&cp.dQXS), unsafe.Pointer(&c32))
}

func (cp *Qwen3TTSCodePredictorCUDA) launchAddRMSNormQ4(x, delta, w, out uint64, C int) error {
	c32 := int32(C)
	eps := cp.cfg.RMSNormEps
	return cp.launchOn(cp.addRMSNormQ4Fn, 1, 1, 256,
		unsafe.Pointer(&x), unsafe.Pointer(&delta), unsafe.Pointer(&w), unsafe.Pointer(&out),
		unsafe.Pointer(&cp.dQXE), unsafe.Pointer(&cp.dQXO), unsafe.Pointer(&cp.dQXS), unsafe.Pointer(&cp.dQXSum),
		unsafe.Pointer(&c32), unsafe.Pointer(&eps))
}

func (cp *Qwen3TTSCodePredictorCUDA) launchAddRMSNormQ8(x, delta, w, out uint64, C int) error {
	c32 := int32(C)
	eps := cp.cfg.RMSNormEps
	return cp.launchOn(cp.addRMSNormQ8Fn, 1, 1, 256,
		unsafe.Pointer(&x), unsafe.Pointer(&delta), unsafe.Pointer(&w), unsafe.Pointer(&out),
		unsafe.Pointer(&cp.dQX8), unsafe.Pointer(&cp.dQXS),
		unsafe.Pointer(&c32), unsafe.Pointer(&eps))
}

func (cp *Qwen3TTSCodePredictorCUDA) launchLayers(startPos, T int, fuseFinalNorm bool) error {
	cfg := cp.cfg
	sp32, t32 := int32(startPos), int32(T)
	qh32, kvh32, hd32 := int32(cfg.NumAttentionHeads), int32(cfg.NumKeyValueHeads), int32(cfg.HeadDim)
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	qDim32, kvDim32 := int32(qDim), int32(kvDim)
	eps := cfg.RMSNormEps
	scale := float32(1.0 / math.Sqrt(float64(cfg.HeadDim)))
	qkBlocks := (T*(cfg.NumAttentionHeads+cfg.NumKeyValueHeads) + 3) / 4
	attnBlocks := (T*cfg.NumAttentionHeads + 3) / 4
	swiN := int32(T * cfg.IntermediateSize)
	swiBlocks := (int(swiN) + 255) / 256
	inter32, hidden32 := int32(cfg.IntermediateSize), int32(cfg.HiddenSize)
	mlpGrid2 := (cfg.IntermediateSize + 7) / 8
	qkvGrid2 := (qDim + 2*kvDim + 7) / 8
	useDP4A := (T == 1) && cp.useQ4DP4A()
	useQ8DP4A := (T == 1) && !useDP4A && cp.useQ8DP4A()

	lin := cp.launchLinearT1
	if T == 2 {
		lin = cp.launchLinearT2
	}
	fusedPrevAddNorm := false
	for i, dl := range cp.layers {
		if !fusedPrevAddNorm {
			if err := cp.launchRMSNorm(cp.dHidden, dl.norm1, cp.dNorm, T, cfg.HiddenSize); err != nil {
				return err
			}
			if useDP4A {
				if err := cp.launchQuantXQ4(cp.dNorm, cfg.HiddenSize); err != nil {
					return err
				}
			} else if useQ8DP4A {
				if err := cp.launchQuantXQ8(cp.dNorm, cfg.HiddenSize); err != nil {
					return err
				}
			}
		}
		if useDP4A {
			if err := cp.launchOn(cp.gemvQKVQ4DP4AFn, qkvGrid2, 1, 128,
				unsafe.Pointer(&dl.qProj.data), unsafe.Pointer(&dl.qProj.scales), unsafe.Pointer(&dl.qProj.bias),
				unsafe.Pointer(&dl.kProj.data), unsafe.Pointer(&dl.kProj.scales), unsafe.Pointer(&dl.kProj.bias),
				unsafe.Pointer(&dl.vProj.data), unsafe.Pointer(&dl.vProj.scales), unsafe.Pointer(&dl.vProj.bias),
				unsafe.Pointer(&cp.dQXE), unsafe.Pointer(&cp.dQXO), unsafe.Pointer(&cp.dQXS), unsafe.Pointer(&cp.dQXSum),
				unsafe.Pointer(&cp.dQ), unsafe.Pointer(&cp.dK), unsafe.Pointer(&cp.dV),
				unsafe.Pointer(&qDim32), unsafe.Pointer(&kvDim32), unsafe.Pointer(&hidden32)); err != nil {
				return err
			}
		} else if useQ8DP4A {
			if err := cp.launchOn(cp.gemvQKVQ8DP4AFn, qkvGrid2, 1, 128,
				unsafe.Pointer(&dl.qProj.data), unsafe.Pointer(&dl.qProj.scales), unsafe.Pointer(&dl.qProj.bias),
				unsafe.Pointer(&dl.kProj.data), unsafe.Pointer(&dl.kProj.scales), unsafe.Pointer(&dl.kProj.bias),
				unsafe.Pointer(&dl.vProj.data), unsafe.Pointer(&dl.vProj.scales), unsafe.Pointer(&dl.vProj.bias),
				unsafe.Pointer(&cp.dQX8), unsafe.Pointer(&cp.dQXS),
				unsafe.Pointer(&cp.dQ), unsafe.Pointer(&cp.dK), unsafe.Pointer(&cp.dV),
				unsafe.Pointer(&qDim32), unsafe.Pointer(&kvDim32), unsafe.Pointer(&hidden32)); err != nil {
				return err
			}
		} else {
			if err := lin(dl.qProj, cp.dNorm, 0, cp.dQ); err != nil {
				return err
			}
			if err := lin(dl.kProj, cp.dNorm, 0, cp.dK); err != nil {
				return err
			}
			if err := lin(dl.vProj, cp.dNorm, 0, cp.dV); err != nil {
				return err
			}
		}
		if err := cp.launchOn(cp.qkNormRopeKVFn, qkBlocks, 1, 128,
			unsafe.Pointer(&cp.dQ), unsafe.Pointer(&cp.dK), unsafe.Pointer(&cp.dV),
			unsafe.Pointer(&cp.dKCache[i]), unsafe.Pointer(&cp.dVCache[i]),
			unsafe.Pointer(&dl.qNorm), unsafe.Pointer(&dl.kNorm),
			unsafe.Pointer(&cp.cosTable), unsafe.Pointer(&cp.sinTable),
			unsafe.Pointer(&sp32), unsafe.Pointer(&t32), unsafe.Pointer(&qh32), unsafe.Pointer(&kvh32),
			unsafe.Pointer(&hd32), unsafe.Pointer(&eps)); err != nil {
			return err
		}
		attnQuantized := useQ8DP4A && cfg.HeadDim == 128
		if attnQuantized {
			if err := cp.launchOn(cp.attnQ8Fn, attnBlocks, 1, 128,
				unsafe.Pointer(&cp.dQ), unsafe.Pointer(&cp.dKCache[i]), unsafe.Pointer(&cp.dVCache[i]), unsafe.Pointer(&cp.dAttnOut),
				unsafe.Pointer(&cp.dQX8), unsafe.Pointer(&cp.dQXS),
				unsafe.Pointer(&sp32), unsafe.Pointer(&qh32), unsafe.Pointer(&kvh32),
				unsafe.Pointer(&scale)); err != nil {
				return err
			}
		} else {
			if err := cp.launchOn(cp.attnFn, attnBlocks, 1, 128,
				unsafe.Pointer(&cp.dQ), unsafe.Pointer(&cp.dKCache[i]), unsafe.Pointer(&cp.dVCache[i]), unsafe.Pointer(&cp.dAttnOut),
				unsafe.Pointer(&sp32), unsafe.Pointer(&t32), unsafe.Pointer(&qh32), unsafe.Pointer(&kvh32),
				unsafe.Pointer(&hd32), unsafe.Pointer(&scale)); err != nil {
				return err
			}
		}
		if T == 1 {
			if useDP4A {
				if err := cp.launchQuantXQ4(cp.dAttnOut, qDim); err != nil {
					return err
				}
				gxO := (cfg.HiddenSize + 3) / 4
				if err := cp.launchOn(cp.gemvQ4DP4AFn, gxO, 1, 128,
					unsafe.Pointer(&dl.oProj.data), unsafe.Pointer(&dl.oProj.scales),
					unsafe.Pointer(&cp.dQXE), unsafe.Pointer(&cp.dQXO), unsafe.Pointer(&cp.dQXS), unsafe.Pointer(&cp.dQXSum),
					unsafe.Pointer(&dl.oProj.bias), unsafe.Pointer(&cp.dDelta),
					unsafe.Pointer(&hidden32), unsafe.Pointer(&qDim32)); err != nil {
					return err
				}
				if err := cp.launchAddRMSNormQ4(cp.dHidden, cp.dDelta, dl.norm2, cp.dNorm, cfg.HiddenSize); err != nil {
					return err
				}
			} else if useQ8DP4A {
				if !attnQuantized {
					if err := cp.launchQuantXQ8(cp.dAttnOut, qDim); err != nil {
						return err
					}
				}
				gxO := (cfg.HiddenSize + 3) / 4
				if err := cp.launchOn(cp.gemvQ8DP4AFn, gxO, 1, 128,
					unsafe.Pointer(&dl.oProj.data), unsafe.Pointer(&dl.oProj.scales),
					unsafe.Pointer(&cp.dQX8), unsafe.Pointer(&cp.dQXS),
					unsafe.Pointer(&dl.oProj.bias), unsafe.Pointer(&cp.dDelta),
					unsafe.Pointer(&hidden32), unsafe.Pointer(&qDim32)); err != nil {
					return err
				}
				if err := cp.launchAddRMSNormQ8(cp.dHidden, cp.dDelta, dl.norm2, cp.dNorm, cfg.HiddenSize); err != nil {
					return err
				}
			} else {
				if err := lin(dl.oProj, cp.dAttnOut, 0, cp.dDelta); err != nil {
					return err
				}
				if err := cp.launchAddRMSNorm(cp.dHidden, cp.dDelta, dl.norm2, cp.dNorm, cfg.HiddenSize); err != nil {
					return err
				}
			}
		} else {
			if err := lin(dl.oProj, cp.dAttnOut, cp.dHidden, cp.dHidden); err != nil {
				return err
			}
			if err := cp.launchRMSNorm(cp.dHidden, dl.norm2, cp.dNorm, T, cfg.HiddenSize); err != nil {
				return err
			}
		}

		fusedMLP := false
		if useDP4A && dl.gate.bias == 0 && dl.up.bias == 0 {
			if err := cp.launchOn(cp.gemvGateUpQ4DP4AFn, mlpGrid2, 1, 128,
				unsafe.Pointer(&dl.gate.data), unsafe.Pointer(&dl.gate.scales),
				unsafe.Pointer(&dl.up.data), unsafe.Pointer(&dl.up.scales),
				unsafe.Pointer(&cp.dQXE), unsafe.Pointer(&cp.dQXO), unsafe.Pointer(&cp.dQXS), unsafe.Pointer(&cp.dQXSum),
				unsafe.Pointer(&cp.dGate), unsafe.Pointer(&inter32), unsafe.Pointer(&hidden32)); err != nil {
				return err
			}
			fusedMLP = true
		} else if useQ8DP4A && dl.gate.bias == 0 && dl.up.bias == 0 {
			if err := cp.launchOn(cp.gemvGateUpQ8DP4AFn, mlpGrid2, 1, 128,
				unsafe.Pointer(&dl.gate.data), unsafe.Pointer(&dl.gate.scales),
				unsafe.Pointer(&dl.up.data), unsafe.Pointer(&dl.up.scales),
				unsafe.Pointer(&cp.dQX8), unsafe.Pointer(&cp.dQXS),
				unsafe.Pointer(&cp.dGate), unsafe.Pointer(&inter32), unsafe.Pointer(&hidden32)); err != nil {
				return err
			}
			fusedMLP = true
		} else if T == 1 && dl.gate.bias == 0 && dl.up.bias == 0 &&
			(cfg.HiddenSize&15) == 0 && (cp.dNorm&15) == 0 &&
			dl.gate.format == dl.up.format && dl.gate.groupSize == dl.up.groupSize &&
			dl.gate.groupSize >= 16 && (dl.gate.groupSize&(dl.gate.groupSize-1)) == 0 {
			gs32 := int32(dl.gate.groupSize)
			switch dl.gate.format {
			case q3cpFmtQ8:
				if ((dl.gate.data | dl.up.data) & 15) == 0 {
					if err := cp.launchOn(cp.gemvGateUpSwiGLUQ8, mlpGrid2, 1, 128,
						unsafe.Pointer(&dl.gate.data), unsafe.Pointer(&dl.gate.scales),
						unsafe.Pointer(&dl.up.data), unsafe.Pointer(&dl.up.scales),
						unsafe.Pointer(&cp.dNorm), unsafe.Pointer(&cp.dGate),
						unsafe.Pointer(&inter32), unsafe.Pointer(&hidden32), unsafe.Pointer(&gs32)); err != nil {
						return err
					}
					fusedMLP = true
				}
			case q3cpFmtQ4:
				if ((dl.gate.data | dl.up.data) & 3) == 0 {
					if err := cp.launchOn(cp.gemvGateUpSwiGLUQ4, mlpGrid2, 1, 128,
						unsafe.Pointer(&dl.gate.data), unsafe.Pointer(&dl.gate.scales),
						unsafe.Pointer(&dl.up.data), unsafe.Pointer(&dl.up.scales),
						unsafe.Pointer(&cp.dNorm), unsafe.Pointer(&cp.dGate),
						unsafe.Pointer(&inter32), unsafe.Pointer(&hidden32), unsafe.Pointer(&gs32)); err != nil {
						return err
					}
					fusedMLP = true
				}
			}
		}
		if !fusedMLP {
			if err := lin(dl.gate, cp.dNorm, 0, cp.dGate); err != nil {
				return err
			}
			if err := lin(dl.up, cp.dNorm, 0, cp.dUp); err != nil {
				return err
			}
			if err := cp.launchOn(cp.swigluFn, swiBlocks, 1, 256,
				unsafe.Pointer(&cp.dGate), unsafe.Pointer(&cp.dUp), unsafe.Pointer(&swiN)); err != nil {
				return err
			}
		}

		if T == 1 && (i+1 < len(cp.layers) || fuseFinalNorm) {
			nextW := cp.finalNorm
			if i+1 < len(cp.layers) {
				nextW = cp.layers[i+1].norm1
			}
			if useDP4A {
				if err := cp.launchQuantXQ4(cp.dGate, cfg.IntermediateSize); err != nil {
					return err
				}
				gxD := (cfg.HiddenSize + 3) / 4
				if err := cp.launchOn(cp.gemvQ4DP4AFn, gxD, 1, 128,
					unsafe.Pointer(&dl.down.data), unsafe.Pointer(&dl.down.scales),
					unsafe.Pointer(&cp.dQXE), unsafe.Pointer(&cp.dQXO), unsafe.Pointer(&cp.dQXS), unsafe.Pointer(&cp.dQXSum),
					unsafe.Pointer(&dl.down.bias), unsafe.Pointer(&cp.dDelta),
					unsafe.Pointer(&hidden32), unsafe.Pointer(&inter32)); err != nil {
					return err
				}
				if err := cp.launchAddRMSNormQ4(cp.dHidden, cp.dDelta, nextW, cp.dNorm, cfg.HiddenSize); err != nil {
					return err
				}
			} else if useQ8DP4A {
				if err := cp.launchQuantXQ8(cp.dGate, cfg.IntermediateSize); err != nil {
					return err
				}
				gxD := (cfg.HiddenSize + 3) / 4
				if err := cp.launchOn(cp.gemvQ8DP4AFn, gxD, 1, 128,
					unsafe.Pointer(&dl.down.data), unsafe.Pointer(&dl.down.scales),
					unsafe.Pointer(&cp.dQX8), unsafe.Pointer(&cp.dQXS),
					unsafe.Pointer(&dl.down.bias), unsafe.Pointer(&cp.dDelta),
					unsafe.Pointer(&hidden32), unsafe.Pointer(&inter32)); err != nil {
					return err
				}
				if err := cp.launchAddRMSNormQ8(cp.dHidden, cp.dDelta, nextW, cp.dNorm, cfg.HiddenSize); err != nil {
					return err
				}
			} else {
				if err := lin(dl.down, cp.dGate, 0, cp.dDelta); err != nil {
					return err
				}
				if err := cp.launchAddRMSNorm(cp.dHidden, cp.dDelta, nextW, cp.dNorm, cfg.HiddenSize); err != nil {
					return err
				}
			}
			fusedPrevAddNorm = true
		} else {
			if err := lin(dl.down, cp.dGate, cp.dHidden, cp.dHidden); err != nil {
				return err
			}
			fusedPrevAddNorm = false
		}
	}
	return nil
}

func (cp *Qwen3TTSCodePredictorCUDA) captureGraphLocked() (err error) {
	const threadLocalCapture = 1
	if err := routedCUDAError("begin codepred graph capture", cp.gd.beginCapture(cp.stream, threadLocalCapture)); err != nil {
		return err
	}
	var graph uintptr
	captured := true
	defer func() {
		if captured {
			_ = cp.gd.endCapture(cp.stream, &graph)
		}
		if graph != 0 {
			err = errors.Join(err, routedCUDAError("destroy codepred graph", cp.gd.destroyGraph(graph)))
		}
	}()

	cfg := cp.cfg
	talkerH32 := int32(cfg.TalkerHiddenSize)
	cpH32 := int32(cfg.HiddenSize)
	embBlocks := (max(cfg.TalkerHiddenSize, cfg.HiddenSize) + 255) / 256

	enqueueErr := func() error {
		// 1. Slot 0: project dPastHidden (or copy if no SmallToMTPProj).
		if cp.hasSmallP {
			if err := cp.launchLinearT1(cp.smallProj, cp.dPastHidden, 0, cp.dHidden); err != nil {
				return err
			}
		} else {
			if err := routedCUDAError("copy pastHidden", cp.d.copyAsync(cp.dHidden, cp.dPastHidden, uintptr(cfg.HiddenSize*4), cp.stream)); err != nil {
				return err
			}
		}
		// Slot 1: gather pre-projected talkerEmbed[code0]; initialize dSumEmbed with raw talkerEmbed[code0].
		slot1 := cp.dHidden + uint64(cfg.HiddenSize*4)
		tv32 := int32(cp.talkerEmb.vocab)
		acc0 := int32(0)
		if err := cp.launchOn(cp.gatherEmbedFn, embBlocks, 1, 256,
			unsafe.Pointer(&cp.dParams), unsafe.Pointer(&cp.talkerEmb.raw), unsafe.Pointer(&cp.talkerEmb.proj),
			unsafe.Pointer(&slot1), unsafe.Pointer(&cp.dSumEmbed),
			unsafe.Pointer(&tv32), unsafe.Pointer(&talkerH32), unsafe.Pointer(&cpH32), unsafe.Pointer(&acc0)); err != nil {
			return err
		}

		// 2. T=2 prefill at pos 0,1.
		if err := cp.launchLayers(0, 2, false); err != nil {
			return err
		}

		// 3. Final RMSNorm on token 1 -> LMHeads[0] -> sample outSub[0].
		if err := cp.launchRMSNorm(slot1, cp.finalNorm, cp.dNorm, 1, cfg.HiddenSize); err != nil {
			return err
		}
		if err := cp.launchLinearT1(cp.lmHeads[0], cp.dNorm, 0, cp.dLogits); err != nil {
			return err
		}
		v0 := int32(cp.lmHeads[0].rows)
		step0 := int32(0)
		out0 := cp.dOutSub
		if err := cp.launchOn(cp.sampleFn, 1, 1, 256,
			unsafe.Pointer(&cp.dLogits), unsafe.Pointer(&cp.dParams),
			unsafe.Pointer(&cp.dSampleWork), unsafe.Pointer(&cp.dSampleTopVal), unsafe.Pointer(&cp.dSampleTopIdx),
			unsafe.Pointer(&out0), unsafe.Pointer(&v0), unsafe.Pointer(&step0)); err != nil {
			return err
		}

		// 4. Autoregressive sub-code steps g = 1..NumSubCodes-1 at pos = g+1.
		// launchLayers(..., T=1, fuseFinalNorm=true) fuses the last layer's residual add + finalNorm into cp.dNorm.
		acc1 := int32(1)
		for g := 1; g < cfg.NumSubCodes; g++ {
			prevTokPtr := cp.dOutSub + uint64((g-1)*4)
			emb := cp.cpEmbeds[g-1]
			ev32 := int32(emb.vocab)
			if err := cp.launchOn(cp.gatherEmbedFn, embBlocks, 1, 256,
				unsafe.Pointer(&prevTokPtr), unsafe.Pointer(&emb.raw), unsafe.Pointer(&emb.proj),
				unsafe.Pointer(&cp.dHidden), unsafe.Pointer(&cp.dSumEmbed),
				unsafe.Pointer(&ev32), unsafe.Pointer(&talkerH32), unsafe.Pointer(&cpH32), unsafe.Pointer(&acc1)); err != nil {
				return err
			}
			if err := cp.launchLayers(g+1, 1, true); err != nil {
				return err
			}
			if cp.useQ4DP4A() && cp.lmHeads[g].format == q3cpFmtQ4 && cp.lmHeads[g].groupSize == 64 &&
				(cp.lmHeads[g].data&15) == 0 && (cp.lmHeads[g].cols&63) == 0 {
				vg := int32(cp.lmHeads[g].rows)
				gxL := (cp.lmHeads[g].rows + 3) / 4
				if err := cp.launchOn(cp.gemvQ4DP4AFn, gxL, 1, 128,
					unsafe.Pointer(&cp.lmHeads[g].data), unsafe.Pointer(&cp.lmHeads[g].scales),
					unsafe.Pointer(&cp.dQXE), unsafe.Pointer(&cp.dQXO), unsafe.Pointer(&cp.dQXS), unsafe.Pointer(&cp.dQXSum),
					unsafe.Pointer(&cp.lmHeads[g].bias), unsafe.Pointer(&cp.dLogits),
					unsafe.Pointer(&vg), unsafe.Pointer(&cpH32)); err != nil {
					return err
				}
			} else if !cp.useQ4DP4A() && cp.useQ8DP4A() && cp.lmHeads[g].format == q3cpFmtQ8 && cp.lmHeads[g].groupSize == 64 &&
				(cp.lmHeads[g].data&15) == 0 && (cp.lmHeads[g].cols&63) == 0 {
				vg := int32(cp.lmHeads[g].rows)
				gxL := (cp.lmHeads[g].rows + 3) / 4
				if err := cp.launchOn(cp.gemvQ8DP4AFn, gxL, 1, 128,
					unsafe.Pointer(&cp.lmHeads[g].data), unsafe.Pointer(&cp.lmHeads[g].scales),
					unsafe.Pointer(&cp.dQX8), unsafe.Pointer(&cp.dQXS),
					unsafe.Pointer(&cp.lmHeads[g].bias), unsafe.Pointer(&cp.dLogits),
					unsafe.Pointer(&vg), unsafe.Pointer(&cpH32)); err != nil {
					return err
				}
			} else {
				if err := cp.launchLinearT1(cp.lmHeads[g], cp.dNorm, 0, cp.dLogits); err != nil {
					return err
				}
			}
			vg := int32(cp.lmHeads[g].rows)
			stepG := int32(g)
			outG := cp.dOutSub + uint64(g*4)
			if err := cp.launchOn(cp.sampleFn, 1, 1, 256,
				unsafe.Pointer(&cp.dLogits), unsafe.Pointer(&cp.dParams),
				unsafe.Pointer(&cp.dSampleWork), unsafe.Pointer(&cp.dSampleTopVal), unsafe.Pointer(&cp.dSampleTopIdx),
				unsafe.Pointer(&outG), unsafe.Pointer(&vg), unsafe.Pointer(&stepG)); err != nil {
				return err
			}
		}

		// 5. Add final sub-code's raw embedding into dSumEmbed if provided.
		lastG := cfg.NumSubCodes - 1
		if lastG < len(cp.cpEmbeds) {
			lastTokPtr := cp.dOutSub + uint64(lastG*4)
			emb := cp.cpEmbeds[lastG]
			ev32 := int32(emb.vocab)
			sumBlocks := (cfg.TalkerHiddenSize + 255) / 256
			if err := cp.launchOn(cp.accumEmbedFn, sumBlocks, 1, 256,
				unsafe.Pointer(&lastTokPtr), unsafe.Pointer(&emb.raw), unsafe.Pointer(&cp.dSumEmbed),
				unsafe.Pointer(&ev32), unsafe.Pointer(&talkerH32)); err != nil {
				return err
			}
		}
		return nil
	}()

	captured = false
	endErr := routedCUDAError("end codepred graph capture", cp.gd.endCapture(cp.stream, &graph))
	if err := errors.Join(enqueueErr, endErr); err != nil {
		return err
	}
	return routedCUDAError("instantiate codepred graph", cp.gd.instantiate(&cp.graphEx, graph, 0))
}

// PredictFrame predicts NumSubCodes sub-code tokens for one talker frame using a single
// CUDA Graph launch. If sumEmbed is non-nil (len == TalkerHiddenSize), it receives
// talker_codec_embed[code0] + sum_g cp_codec_embed[g][outSub[g]] (guarded for g < len(CPCodecEmbeds)).
func (cp *Qwen3TTSCodePredictorCUDA) PredictFrame(
	pastHidden []float32,
	code0 int32,
	outSub []int32,
	sumEmbed []float32,
	doSample bool,
	temperature float64,
	topK int,
	topP float64,
	seed uint64,
) error {
	cp.mu.Lock()
	defer cp.mu.Unlock()
	if cp.lib == 0 {
		return fmt.Errorf("CUDA Qwen3TTS code predictor is closed")
	}
	if len(pastHidden) != cp.cfg.TalkerHiddenSize {
		return fmt.Errorf("qwen3tts codepred: pastHidden len=%d, want %d", len(pastHidden), cp.cfg.TalkerHiddenSize)
	}
	if len(outSub) != cp.cfg.NumSubCodes {
		return fmt.Errorf("qwen3tts codepred: outSub len=%d, want %d", len(outSub), cp.cfg.NumSubCodes)
	}
	if sumEmbed != nil && len(sumEmbed) != cp.cfg.TalkerHiddenSize {
		return fmt.Errorf("qwen3tts codepred: sumEmbed len=%d, want %d", len(sumEmbed), cp.cfg.TalkerHiddenSize)
	}

	var ds int32
	if doSample {
		ds = 1
	}
	*cp.hParams = q3cpParamsHost{
		code0:       code0,
		doSample:    ds,
		temperature: float32(temperature),
		topK:        int32(topK),
		topP:        float32(topP),
		seed:        seed,
	}
	copy(cp.hPastHidden, pastHidden)

	err := cp.withContext(func() error {
		if err := routedCUDAError("upload codepred params", cp.d.uploadAsync(
			cp.dParams, unsafe.Pointer(cp.hParams), unsafe.Sizeof(*cp.hParams), cp.stream,
		)); err != nil {
			return err
		}
		if err := routedCUDAError("upload codepred pastHidden", cp.d.uploadAsync(
			cp.dPastHidden, unsafe.Pointer(&cp.hPastHidden[0]), uintptr(len(cp.hPastHidden)*4), cp.stream,
		)); err != nil {
			return err
		}
		if err := routedCUDAError("launch codepred graph", cp.gd.launch(cp.graphEx, cp.stream)); err != nil {
			return err
		}
		if err := routedCUDAError("download codepred outSub", cp.d.downloadAsync(
			unsafe.Pointer(&cp.hOutSub[0]), cp.dOutSub, uintptr(len(cp.hOutSub)*4), cp.stream,
		)); err != nil {
			return err
		}
		if sumEmbed != nil {
			if err := routedCUDAError("download codepred sumEmbed", cp.d.downloadAsync(
				unsafe.Pointer(&cp.hSumEmbed[0]), cp.dSumEmbed, uintptr(len(cp.hSumEmbed)*4), cp.stream,
			)); err != nil {
				return err
			}
		}
		return routedCUDAError("sync codepred stream", cp.d.streamSync(cp.stream))
	})
	if err != nil {
		return err
	}
	copy(outSub, cp.hOutSub)
	if sumEmbed != nil {
		copy(sumEmbed, cp.hSumEmbed)
	}
	return nil
}

// Close releases all GPU resources held by the code predictor.
func (cp *Qwen3TTSCodePredictorCUDA) Close() error {
	cp.mu.Lock()
	defer cp.mu.Unlock()
	if cp.lib == 0 {
		return nil
	}
	var err error
	if cp.ctx != 0 {
		err = errors.Join(err, cp.withContext(func() error {
			var inner error
			if cp.graphEx != 0 {
				inner = errors.Join(inner, routedCUDAError("destroy codepred graph exec", cp.gd.destroyExec(cp.graphEx)))
				cp.graphEx = 0
			}
			if cp.stream != 0 {
				inner = errors.Join(inner, routedCUDAError("destroy codepred stream", cp.d.streamDestroy(cp.stream)))
				cp.stream = 0
			}
			if cp.hSlab != nil {
				inner = errors.Join(inner, routedCUDAError("free pinned codepred staging", cp.d.hostFree(cp.hSlab)))
				cp.hSlab = nil
				cp.hParams = nil
				cp.hPastHidden = nil
				cp.hOutSub = nil
				cp.hSumEmbed = nil
			}
			if cp.workAlloc != 0 {
				inner = errors.Join(inner, routedCUDAError("free codepred work", cp.d.free(cp.workAlloc)))
				cp.workAlloc = 0
				cp.workBytes = 0
			}
			if cp.projAlloc != 0 {
				inner = errors.Join(inner, routedCUDAError("free codepred proj embeds", cp.d.free(cp.projAlloc)))
				cp.projAlloc = 0
				cp.projBytes = 0
			}
			if cp.weightsAlloc != 0 {
				inner = errors.Join(inner, routedCUDAError("free codepred weights", cp.d.free(cp.weightsAlloc)))
				cp.weightsAlloc = 0
				cp.weightsBytes = 0
			}
			if cp.module != 0 {
				inner = errors.Join(inner, routedCUDAError("unload codepred module", cp.d.unload(cp.module)))
				cp.module = 0
			}
			return inner
		}))
		err = errors.Join(err, routedCUDAError("release CUDA context", cp.d.release(cp.device)))
		cp.ctx = 0
	}
	err = errors.Join(err, closeCUDADriverLib(cp.lib))
	cp.lib = 0
	return err
}
