//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"runtime"
	"slices"
	"sort"
	"sync"
	"time"
	"unsafe"

	"github.com/ebitengine/purego"
	"m31labs.dev/eos/runtime/backends/cuda"
)

const (
	glimmerMaxBatch         = 8
	glimmerMaxStagedVerify  = 16
	glimmerLMHeadArgmaxGrid = 560 // 8 * 70 SMs on RTX 5070 Ti
	glimmerGQASplits        = 32  // 256 CTAs for nQ=32, QGROUP=4
	glimmerVerifySplits     = 16  // 16 * 8 * 8 = 1024 CTAs max for B=8 verify
	glimmerVerifyArgGrid    = 64  // 64 * 8 = 512 CTAs across 70 SMs
	cuStreamCaptureThread   = 2
	cuHostAllocPortable     = 1
)

// GenerateOptions configures real SM 12.0 NVFP4 token generation.
type GenerateOptions struct {
	MaxTokens          int
	Temperature        float64
	TopP               float64
	VRAMCapGiB         float64
	FullKVBits         int
	StopIDs            []int
	SpeculateLookup    bool
	ReusePrefix        bool
	EmbeddingOverrides map[int][]float32
	Drafter            TokenDrafter
	Constraint         TokenConstraint
	OnToken            func(tokenID int)
	Cancel             <-chan struct{}
}

// GenerateStats summarizes VRAM placement and throughput for a generation run.
type GenerateStats struct {
	KudaNormPair        bool    `json:"kuda_norm_pair,omitempty"`
	KudaNVFP4           bool    `json:"kuda_nvfp4,omitempty"`
	KudaMMA             bool    `json:"kuda_mma,omitempty"`
	KudaFlashPrefill    bool    `json:"kuda_flash_prefill,omitempty"`
	KudaMixedFlash      bool    `json:"kuda_mixed_flash,omitempty"`
	KudaMixedFlashRows  uint64  `json:"kuda_mixed_flash_rows,omitempty"`
	KudaAttention       bool    `json:"kuda_attention,omitempty"`
	KudaVocab           bool    `json:"kuda_vocab,omitempty"`
	KudaSplitMerge      bool    `json:"kuda_split_merge,omitempty"`
	KudaKVAppend        bool    `json:"kuda_kv_append,omitempty"`
	DeviceName          string  `json:"device_name"`
	GPULayers           int     `json:"gpu_layers"`
	TQ3Layers           int     `json:"tq3_layers,omitempty"`
	CPULayers           int     `json:"cpu_layers"`
	SpillMiB            float64 `json:"spill_mib,omitempty"`
	PinnedSpillMiB      float64 `json:"pinned_spill_mib,omitempty"`
	AsyncSpill          bool    `json:"async_spill,omitempty"`
	DFlashMode          string  `json:"dflash_mode,omitempty"`
	LoadMS              float64 `json:"load_ms"`
	PrefillMS           float64 `json:"prefill_ms"`
	DecodeMS            float64 `json:"decode_ms"`
	PromptTokens        int     `json:"prompt_tokens"`
	PrefixCachedTokens  int     `json:"prefix_cached_tokens,omitempty"`
	GeneratedTokens     int     `json:"generated_tokens"`
	PrefillTokPerSec    float64 `json:"prefill_tok_per_sec"`
	DecodeTokPerSec     float64 `json:"decode_tok_per_sec"`
	GPUUsedMiB          float64 `json:"gpu_used_mib"`
	LMHeadOnGPU         bool    `json:"lm_head_on_gpu"`
	GraphCaptured       bool    `json:"graph_captured"`
	FullKVBits          int     `json:"full_kv_bits,omitempty"`
	MaxFullSlots        int     `json:"max_full_slots,omitempty"`
	PrefillBatch        int     `json:"prefill_batch,omitempty"`
	MaxBatchSlots       int     `json:"max_batch_slots,omitempty"`
	SpecRounds          int     `json:"spec_rounds,omitempty"`
	SpecProposed        int     `json:"spec_proposed,omitempty"`
	SpecAccepted        int     `json:"spec_accepted,omitempty"`
	MeanCommitsPerRound float64 `json:"mean_commits_per_round,omitempty"`
	AttnMSPerTok        float64 `json:"attn_ms_per_tok,omitempty"`
	FFNMSPerTok         float64 `json:"ffn_ms_per_tok,omitempty"`
	LMHeadMSPerTok      float64 `json:"lm_head_ms_per_tok,omitempty"`
}

type hostNVFP4 struct {
	codes  []byte
	scales []byte
	scale2 float32
	rows   int
	cols   int
}

type devNVFP4 struct {
	codes  uint64
	scales uint64
	scale2 float32
	rows   int
	cols   int
}

type hostLayer struct {
	pinned                                           unsafe.Pointer
	spillBytes                                       int
	inputNorm, postAttnNorm, preFFNNorm, postFFNNorm []float32
	q, k, v, gate, o                                 hostNVFP4
	mlpGate, mlpUp, mlpDown                          hostNVFP4
}

type devLayer struct {
	inputNorm, postAttnNorm, preFFNNorm, postFFNNorm uint64
	q, k, v, gate, o                                 devNVFP4
	mlpGate, mlpUp, mlpDown                          devNVFP4
	tq3Gate, tq3Up, tq3Down                          devTQ3Matrix
	mlpTQ3                                           bool
	kCache, vCache                                   uint64 // FP16 KV (sliding + optional FP16 full)
	kCodes, kScales, vCodes, vScales                 uint64 // Q4 KV (full-attention layers when fullKVBits == 4)
	isSliding                                        bool
	isQ4KV                                           bool
	ropeTheta                                        float32
	onGPU                                            bool
}

// SM120Engine runs real 52-layer Muse Glimmer 1.5 NVFP4 weights 100% GPU-resident
// on Blackwell SM 12.0 GPUs using zero-CGo purego + embedded SM120 PTX + NVRTC ops,
// with CUDA Graph decode, batched 8-token prefill, and zero-VRAM prompt-lookup
// speculative decoding verified on SM 12.0 Tensor Cores.
type SM120Engine struct {
	mu       sync.Mutex
	cfg      Config
	d        nvfp4Driver
	lib      uintptr
	ctx      uintptr
	stream   uintptr
	module   uintptr
	ops         *glimmerOps
	b64Ops      *waveYB64Ops
	bk128Ops    *waveZOps
	fa2Ops      *flashPrefillSM120Ops
	verifyB16   *verifyB16Ops
	tq3Ops      *tq3SM120Ops
	prefixGraph *residentPrefixGraph
	dev       int32
	info     CUDAHardwareInfo
	kQuant   uintptr

	kGateUp uintptr
	kDown   uintptr
	closed  bool

	graphGreedy         uintptr
	graphLogits         uintptr
	graphVerify8        uintptr
	graphVerify8Taps    uintptr
	graphVerify8TapsPtr uint64
	graphVerify8TapsCap int
	graphVerify8TapsIDs []int
	graphGreedyOff      bool
	graphLogitsOff      bool
	graphVerifyOff      bool
	graphVerifyTapsOff  bool

	hidden  int
	inter   int
	qDim    int
	kvDim   int
	nQ      int
	nKV     int
	headDim int
	vocab   int

	slidingWindow int
	maxFullSlots  int
	fullKVBits    int
	prefillMaxB   int
	maxBatchSlots int
	slotCapFull   int
	slotCapSlide  int
	slotSeqLens   []int
	slotPrefill   bool
	multiSlotOn   bool
	seqLen        int
	lastKVLen     int
	lastSeqTokens []int

	embedHost  hostNVFP4
	lmHost     hostNVFP4
	lmDev      devNVFP4
	lmOnGPU    bool
	dFinalNorm uint64
	layers     []hostLayer
	devLayers  []devLayer
	gpuLayers  int
	tq3Layers  int
	cpuLayers  int
	gpuUsedB   int64

	// The chunked LM head and the reusable layer slot have distinct storage.
	dStageC, dStageS        uint64
	stageCBytes             int
	stageSBytes             int
	lmChunkRows             int
	spillBase               uint64
	spillBaseAlt            uint64
	spillCapacity           int
	spillBytes, pinnedBytes uint64
	spillPipe               spillPipeline

	// Persistent GPU decode buffers (tokens=1, zero per-token allocations).
	dX, dNorm, dOutH, dOutQ, dOutK, dOutV, dOutGate, dAttn, dAct, dCoeff, dLMOut uint64
	dXC, dXS, dXG                                                                uint64

	dActC, dActS, dActG       uint64
	dBestID, dBestVal         uint64
	dState                    uint64 // [pos, seqLen]
	dVerifyState              uint64 // [basePos, validB]
	dArgmaxVals, dArgmaxIdx   uint64 // 560 winners
	dBestIDs                  uint64 // glimmerMaxBatch winners
	dRoPECosSin               uint64 // [maxRoPEPos, headDim/2, 2] float32
	maxRoPEPos                int
	dSplitM, dSplitL, dSplitO uint64 // Split-KV Flash-Decoding scratch

	// Persistent GPU batched prefill / speculative verify buffers (B <= 8).
	dBX, dBNorm, dBOutH, dBOutQ, dBOutK, dBOutV, dBOutGate, dBAttn, dBAct uint64
	dBXC, dBXS, dBXG                                                      uint64

	dBActC, dBActS, dBActG                      uint64
	dBLMOut                                     uint64
	dVerifySplitM, dVerifySplitL, dVerifySplitO uint64
	dArgmaxBS1Vals, dArgmaxBS1Idx               uint64
	dBCoeff                                     uint64

	// Lazy-allocated large prefill tile arena (B = prefillMaxB, default 64).
	prefillAllocB                                                         int
	dPX, dPNorm, dPOutH, dPOutQ, dPOutK, dPOutV, dPOutGate, dPAttn, dPAct uint64
	dPXC, dPXS, dPXG                                                      uint64
	dPActC, dPActS, dPActG                                                uint64
	dPCoeff                                                               uint64
	pxBuf                                                                 []float32

	// Target layer tap capture buffer for DFlash-2 speculative drafter.
	dflashGPU   *dflash2CUDAEngine
	dflashMask  []float32
	dTaps       uint64
	tapIDs      []int
	tapMap      map[int]int
	tapsHost    [][]float32
	captureTaps bool
	tapRow      int
	tapCapRows  int
	dSlotMeta   uint64
	slotMetaH   []int32
	// Dedicated multi-slot sliding KV pool (allocated lazily on first PrefillSlot if VRAM permits).
	slotSlideK []uint64
	slotSlideV []uint64

	// Host scratch (pinned when cuMemHostAlloc is available).
	xBuf              []float32
	xBufPin           unsafe.Pointer
	bxBuf             []float32
	bxBufPin          unsafe.Pointer
	stateBuf          []int32
	stateBufPin       unsafe.Pointer
	verifyStateBuf    []int32
	verifyStateBufPin unsafe.Pointer
	bestIDBuf         []int32
	bestIDBufPin      unsafe.Pointer
	logitsBuf         []float32

	statsMu    sync.RWMutex // /v1/stats can run during lazy GPU allocation.
	stats      GenerateStats
	fusion     FusionFlags
	profAttnNS int64
	profFFNNS  int64
	profLMNS   int64
	profToks   int64
}

func readNVFP4Checked(store *SafetensorsStore, prefix string) (hostNVFP4, error) {
	c, infoC, err := store.ReadRaw(prefix + ".weight")
	if err != nil {
		return hostNVFP4{}, err
	}
	if len(infoC.Shape) != 2 {
		return hostNVFP4{}, fmt.Errorf("%s.weight must be rank 2, got %v", prefix, infoC.Shape)
	}
	rows := infoC.Shape[0]
	if rows <= 0 || len(c)%rows != 0 {
		return hostNVFP4{}, fmt.Errorf("%s.weight invalid shape %v byteLen=%d", prefix, infoC.Shape, len(c))
	}
	cols := (len(c) / rows) * 2
	s, _, err := store.ReadRaw(prefix + ".weight_scale")
	if err != nil {
		return hostNVFP4{}, err
	}
	if len(s) != rows*(cols/16) {
		return hostNVFP4{}, fmt.Errorf("%s.weight_scale length %d != %d (rows=%d cols=%d)", prefix, len(s), rows*(cols/16), rows, cols)
	}
	s2v, _, err := store.ReadFloat32(prefix + ".weight_scale_2")
	if err != nil {
		return hostNVFP4{}, err
	}
	if len(s2v) != 1 {
		return hostNVFP4{}, fmt.Errorf("%s.weight_scale_2 must be scalar, got len=%d", prefix, len(s2v))
	}
	return hostNVFP4{codes: c, scales: s, scale2: s2v[0], rows: rows, cols: cols}, nil
}

func allocPinnedF32(d nvfp4Driver, count int) ([]float32, unsafe.Pointer) {
	if d.hasPinned && count > 0 {
		var p unsafe.Pointer
		if d.hostAlloc(&p, uintptr(count*4), cuHostAllocPortable) == 0 && p != nil {
			return unsafe.Slice((*float32)(p), count), p
		}
	}
	return make([]float32, count), nil
}

func allocPinnedI32(d nvfp4Driver, count int) ([]int32, unsafe.Pointer) {
	if d.hasPinned && count > 0 {
		var p unsafe.Pointer
		if d.hostAlloc(&p, uintptr(count*4), cuHostAllocPortable) == 0 && p != nil {
			return unsafe.Slice((*int32)(p), count), p
		}
	}
	return make([]int32, count), nil
}

func OpenSM120Engine(modelDir string, vramCapGiB float64, fullKVBits int) (*SM120Engine, error) {
	return OpenSM120EngineWithOptions(modelDir, SM120Options{
		VRAMCapGiB: vramCapGiB,
		FullKVBits: fullKVBits,
	})
}

func OpenSM120EngineWithOptions(modelDir string, opts SM120Options) (*SM120Engine, error) {
	vramCapGiB := opts.VRAMCapGiB
	fullKVBits := opts.FullKVBits
	if fullKVBits != 16 {
		fullKVBits = 4
	}
	prefillMaxB := opts.PrefillBatch
	if prefillMaxB <= 0 {
		prefillMaxB = 64
	}
	if prefillMaxB > 128 {
		prefillMaxB = 128
	}
	if prefillMaxB < glimmerMaxBatch {
		prefillMaxB = glimmerMaxBatch
	}
	maxBatchSlots := opts.MaxBatchSlots
	if maxBatchSlots <= 0 {
		maxBatchSlots = 4
	}
	if maxBatchSlots > glimmerMaxBatch {
		maxBatchSlots = glimmerMaxBatch
	}
	maxFullSlots := opts.MaxFullSlots
	if maxFullSlots <= 0 {
		if fullKVBits == 4 {
			maxFullSlots = 32768
		} else {
			maxFullSlots = 2048
		}
	}

	loadStart := time.Now()
	cfg, err := LoadConfigFile(modelDir + "/config.json")
	if err != nil {
		return nil, err
	}
	if opts.SlotPrefill && opts.MaxFullSlots > 0 {
		if maxFullSlots < maxBatchSlots || (cfg.TextConfig.MaxPositionEmbeddings > 0 && maxFullSlots > cfg.TextConfig.MaxPositionEmbeddings) {
			return nil, fmt.Errorf("glimmer: invalid total context %d for %d slots", maxFullSlots, maxBatchSlots)
		}
	}
	lib, d, dev, info, err := openDriver(0)
	if err != nil {
		return nil, err
	}
	if info.SMMajor < 12 {
		_ = purego.Dlclose(lib)
		return nil, fmt.Errorf("%w: device %q is sm_%d%d; Blackwell NVFP4 requires sm_120+", ErrCUDAUnavailable, info.DeviceName, info.SMMajor, info.SMMinor)
	}
	ptx, err := decompressPTX(cuda.NVFP4SM120PTX())
	if err != nil {
		_ = purego.Dlclose(lib)
		return nil, err
	}

	sw := cfg.TextConfig.SlidingWindow
	if sw <= 0 {
		sw = 2048
	}
	e := &SM120Engine{
		cfg:           cfg,
		d:             d,
		lib:           lib,
		dev:           dev,
		info:          info,
		hidden:        cfg.TextConfig.HiddenSize,
		inter:         cfg.TextConfig.IntermediateSize,
		nQ:            cfg.TextConfig.NumAttentionHeads,
		nKV:           cfg.TextConfig.NumKeyValueHeads,
		headDim:       cfg.TextConfig.HeadDim,
		qDim:          cfg.TextConfig.NumAttentionHeads * cfg.TextConfig.HeadDim,
		kvDim:         cfg.TextConfig.NumKeyValueHeads * cfg.TextConfig.HeadDim,
		vocab:         cfg.TextConfig.VocabSize,
		slidingWindow: sw,
		maxFullSlots:  maxFullSlots,
		fullKVBits:    fullKVBits,
		prefillMaxB:   prefillMaxB,
		maxBatchSlots: maxBatchSlots,
		slotSeqLens:   make([]int, maxBatchSlots),
		slotPrefill:   opts.SlotPrefill,
		slotMetaH:     make([]int32, glimmerMaxBatch*4),
		fusion:        FusionFlagsFromEnv(),
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := cudaErr("cuDevicePrimaryCtxRetain", e.d.retain(&e.ctx, e.dev)); err != nil {
		_ = purego.Dlclose(lib)
		return nil, err
	}
	if err := cudaErr("cuCtxPushCurrent", e.d.push(e.ctx)); err != nil {
		_ = e.d.release(e.dev)
		_ = purego.Dlclose(lib)
		return nil, err
	}
	defer func() { var p uintptr; _ = e.d.pop(&p) }()

	if e.d.hasGraphs {
		if err := cudaErr("cuStreamCreate", e.d.streamCreate(&e.stream, 0)); err != nil {
			e.stream = 0
		}
	}

	var freeB, totalB uintptr
	if e.d.memInfo(&freeB, &totalB) == 0 {
		e.info.FreeVRAMBytes = uint64(freeB)
		e.info.TotalVRAMBytes = uint64(totalB)
	}
	if err := cudaErr("cuModuleLoadData", e.d.load(&e.module, unsafe.Pointer(&ptx[0]))); err != nil {
		_ = e.Close()
		return nil, err
	}
	runtime.KeepAlive(ptx)
	for _, spec := range []struct {
		name string
		dst  *uintptr
	}{
		{"eos_nvfp4_quantize_input", &e.kQuant},

		{"eos_nvfp4_gate_up_swiglu_b8", &e.kGateUp},
		{"eos_nvfp4_down_add_b8", &e.kDown},
	} {
		cname := append([]byte(spec.name), 0)
		ce := cudaErr("cuModuleGetFunction("+spec.name+")", e.d.fn(spec.dst, e.module, &cname[0]))
		runtime.KeepAlive(cname)
		if ce != nil {
			_ = e.Close()
			return nil, ce
		}
	}

	ops, err := compileGlimmerOps(e.d, e.info.SMMajor, e.info.SMMinor)
	if err != nil {
		_ = e.Close()
		return nil, err
	}
	e.ops = ops
	if bo, berr := compileWaveYB64Ops(e.d, e.info.SMMajor, e.info.SMMinor); berr == nil {
		e.b64Ops = bo
	}
	if zo, zerr := compileWaveZOps(e.d, e.info.SMMajor, e.info.SMMinor); zerr == nil {
		e.bk128Ops = zo
	}
	if fo, ferr := compileFlashPrefillSM120Ops(e.d, e.info.SMMajor, e.info.SMMinor); ferr == nil {
		e.fa2Ops = fo
	}
	if vo, verr := openVerifyB16Ops(e.d, e.info); verr == nil {
		e.verifyB16 = vo
	}
	e.prefixGraph = newNVFP4PrefixGraph(e.d)

	store, err := OpenSafetensorsDir(modelDir)
	if err != nil {
		_ = e.Close()
		return nil, err
	}
	defer store.Close()

	if e.embedHost, err = readNVFP4Checked(store, "model.language_model.embed_tokens"); err != nil {
		_ = e.Close()
		return nil, err
	}
	if e.lmHost, err = readNVFP4Checked(store, "lm_head"); err != nil {
		_ = e.Close()
		return nil, err
	}
	finalNorm, _, err := store.ReadFloat32("model.language_model.norm.weight")
	if err != nil {
		_ = e.Close()
		return nil, err
	}

	availBytes := int64(e.info.FreeVRAMBytes)
	if vramCapGiB > 0 && int64(vramCapGiB*(1<<30)) < availBytes {
		availBytes = int64(vramCapGiB * (1 << 30))
	}
	// Tight headroom for driver/CUDA-Graph metadata (all KV + scratch are allocated upfront below).
	const driverHeadroom = int64(192 << 20)
	budgetBytes := availBytes - driverHeadroom
	if budgetBytes < 0 {
		budgetBytes = 0
	}

	alloc := func(dst *uint64, n int) error {
		if err := cudaErr("cuMemAlloc_v2", e.d.alloc(dst, uintptr(n))); err != nil {
			return err
		}
		e.gpuUsedB += int64(n)
		return nil
	}
	uploadF32 := func(data []float32) (uint64, error) {
		var p uint64
		if err := alloc(&p, len(data)*4); err != nil {
			return 0, err
		}
		if err := cudaErr("upload f32", e.d.htoD(p, unsafe.Pointer(&data[0]), uintptr(len(data)*4))); err != nil {
			return 0, err
		}
		return p, nil
	}
	uploadMat := func(h hostNVFP4) (devNVFP4, error) {
		var dm devNVFP4
		dm.scale2, dm.rows, dm.cols = h.scale2, h.rows, h.cols
		if err := alloc(&dm.codes, len(h.codes)); err != nil {
			return dm, err
		}
		if err := alloc(&dm.scales, len(h.scales)); err != nil {
			return dm, err
		}
		if err := cudaErr("upload codes", e.d.htoD(dm.codes, unsafe.Pointer(&h.codes[0]), uintptr(len(h.codes)))); err != nil {
			return dm, err
		}
		if err := cudaErr("upload scales", e.d.htoD(dm.scales, unsafe.Pointer(&h.scales[0]), uintptr(len(h.scales)))); err != nil {
			return dm, err
		}
		return dm, nil
	}

	if e.dFinalNorm, err = uploadF32(finalNorm); err != nil {
		_ = e.Close()
		return nil, err
	}

	// Persistent GPU decode buffers.
	for _, ab := range []struct {
		p *uint64
		n int
	}{
		{&e.dX, e.hidden * 4},
		{&e.dNorm, e.hidden * 4},
		{&e.dOutH, e.hidden * 4},
		{&e.dOutQ, e.qDim * 4},
		{&e.dOutK, e.kvDim * 4},
		{&e.dOutV, e.kvDim * 4},
		{&e.dOutGate, e.qDim * 4},
		{&e.dAttn, e.qDim * 4},
		{&e.dAct, e.inter * 4},
		{&e.dCoeff, 4},
		{&e.dBestID, 4},
		{&e.dBestVal, 4},
		{&e.dState, 8},
		{&e.dVerifyState, 8},
		{&e.dArgmaxVals, glimmerLMHeadArgmaxGrid * 4},
		{&e.dArgmaxIdx, glimmerLMHeadArgmaxGrid * 4},
		{&e.dBestIDs, glimmerMaxBatch * 4},
		{&e.dSplitM, e.nQ * glimmerGQASplits * 4},
		{&e.dSplitL, e.nQ * glimmerGQASplits * 4},
		{&e.dSplitO, e.nQ * glimmerGQASplits * e.headDim * 4},
		// Batched prefill / speculative verify scratch (B <= 16 for staged DFlash-2 verify).
		{&e.dBX, glimmerMaxStagedVerify * e.hidden * 4},
		{&e.dBNorm, glimmerMaxStagedVerify * e.hidden * 4},
		{&e.dBOutH, glimmerMaxStagedVerify * e.hidden * 4},
		{&e.dBOutQ, glimmerMaxStagedVerify * e.qDim * 4},
		{&e.dBOutK, glimmerMaxStagedVerify * e.kvDim * 4},
		{&e.dBOutV, glimmerMaxStagedVerify * e.kvDim * 4},
		{&e.dBOutGate, glimmerMaxStagedVerify * e.qDim * 4},
		{&e.dBAttn, glimmerMaxStagedVerify * e.qDim * 4},
		{&e.dBAct, glimmerMaxStagedVerify * e.inter * 4},
		{&e.dBCoeff, glimmerMaxStagedVerify * 4},
	} {
		if err := alloc(ab.p, ab.n); err != nil {
			_ = e.Close()
			return nil, err
		}
	}
	ones := make([]float32, glimmerMaxStagedVerify)
	for i := range ones {
		ones[i] = 1.0
	}
	if err := cudaErr("upload coeff", e.d.htoD(e.dCoeff, unsafe.Pointer(&ones[0]), 4)); err != nil {
		_ = e.Close()
		return nil, err
	}
	if err := cudaErr("upload bcoeff", e.d.htoD(e.dBCoeff, unsafe.Pointer(&ones[0]), uintptr(glimmerMaxStagedVerify*4))); err != nil {
		_ = e.Close()
		return nil, err
	}
	runtime.KeepAlive(ones)

	for _, qab := range []struct {
		c, s, g *uint64
		dim     int
		batch   int
	}{
		{&e.dXC, &e.dXS, &e.dXG, e.hidden, 1},

		{&e.dActC, &e.dActS, &e.dActG, e.inter, 1},
		{&e.dBXC, &e.dBXS, &e.dBXG, e.hidden, glimmerMaxStagedVerify},

		{&e.dBActC, &e.dBActS, &e.dBActG, e.inter, glimmerMaxStagedVerify},
	} {
		if err := alloc(qab.c, qab.batch*(qab.dim/2)); err != nil {
			_ = e.Close()
			return nil, err
		}
		if err := alloc(qab.s, qab.batch*(qab.dim/16)); err != nil {
			_ = e.Close()
			return nil, err
		}
		if err := alloc(qab.g, qab.batch*4); err != nil {
			_ = e.Close()
			return nil, err
		}
	}

	// Upload lm_head FIRST so the PCIe copy is ALWAYS eliminated.
	lmHeadBytes := int64(len(e.lmHost.codes) + len(e.lmHost.scales) + e.vocab*4)
	if e.gpuUsedB+lmHeadBytes <= budgetBytes {
		dm, uerr := uploadMat(e.lmHost)
		if uerr != nil {
			_ = e.Close()
			return nil, uerr
		}
		if err := alloc(&e.dLMOut, e.vocab*4); err != nil {
			_ = e.Close()
			return nil, err
		}
		// dBLMOut (6.17 MiB) is lazy-allocated on first speculative verify call.
		e.lmDev = dm
		e.lmOnGPU = true
		e.lmHost.codes, e.lmHost.scales = nil, nil
	} else {
		e.lmChunkRows = 32768
		e.stageCBytes = e.lmChunkRows * (e.hidden / 2)
		e.stageSBytes = e.lmChunkRows * (e.hidden / 16)
		if err := alloc(&e.dStageC, e.stageCBytes); err != nil {
			_ = e.Close()
			return nil, err
		}
		if err := alloc(&e.dStageS, e.stageSBytes); err != nil {
			_ = e.Close()
			return nil, err
		}
		if err := alloc(&e.dLMOut, e.lmChunkRows*4); err != nil {
			_ = e.Close()
			return nil, err
		}
	}

	// Pre-allocate all 52 layers' KV caches (FP16 for sliding; Q4 or FP16 for full_attention) + norm vectors.
	nL := cfg.TextConfig.NumHiddenLayers
	e.layers = make([]hostLayer, nL)
	e.devLayers = make([]devLayer, nL)
	numFull := 0
	for li := 0; li < nL; li++ {
		if !(li < len(cfg.TextConfig.LayerTypes) && cfg.TextConfig.LayerTypes[li] == "sliding_attention") {
			numFull++
		}
	}
	// Auto-size the Q4 cache on tight GPUs. For an explicit tiled server
	// context, allocate KV before layer placement so its size is honored.
	if e.fullKVBits == 4 && numFull > 0 && !(e.slotPrefill && opts.MaxFullSlots > 0) {
		perSlotFullBytes := int64(numFull) * 2 * int64(e.nKV*64+e.nKV*8*2)
		const estModelBytes = int64(14250 << 20)
		maxAfford := budgetBytes - estModelBytes
		if maxAfford > 0 {
			affordSlots := int(maxAfford / perSlotFullBytes)
			// Align down to multiple of maxBatchSlots * 1024 (at least 2048).
			align := e.maxBatchSlots * 1024
			if align < 1024 {
				align = 1024
			}
			affordSlots = (affordSlots / align) * align
			if affordSlots < 2048 {
				affordSlots = 2048
			}
			if affordSlots < e.maxFullSlots {
				e.maxFullSlots = affordSlots
			}
		} else if e.maxFullSlots > 2048 {
			e.maxFullSlots = 2048
		}
	}
	for li := 0; li < nL; li++ {
		pfx := fmt.Sprintf("model.language_model.layers.%d", li)
		hl := &e.layers[li]
		dl := &e.devLayers[li]
		if hl.inputNorm, _, err = store.ReadFloat32(pfx + ".input_layernorm.weight"); err != nil {
			_ = e.Close()
			return nil, err
		}
		if hl.postAttnNorm, _, err = store.ReadFloat32(pfx + ".post_attention_layernorm.weight"); err != nil {
			_ = e.Close()
			return nil, err
		}
		if hl.preFFNNorm, _, err = store.ReadFloat32(pfx + ".pre_feedforward_layernorm.weight"); err != nil {
			_ = e.Close()
			return nil, err
		}
		if hl.postFFNNorm, _, err = store.ReadFloat32(pfx + ".post_feedforward_layernorm.weight"); err != nil {
			_ = e.Close()
			return nil, err
		}
		if dl.inputNorm, err = uploadF32(hl.inputNorm); err != nil {
			_ = e.Close()
			return nil, err
		}
		if dl.postAttnNorm, err = uploadF32(hl.postAttnNorm); err != nil {
			_ = e.Close()
			return nil, err
		}
		if dl.preFFNNorm, err = uploadF32(hl.preFFNNorm); err != nil {
			_ = e.Close()
			return nil, err
		}
		if dl.postFFNNorm, err = uploadF32(hl.postFFNNorm); err != nil {
			_ = e.Close()
			return nil, err
		}
		dl.isSliding = li < len(cfg.TextConfig.LayerTypes) && cfg.TextConfig.LayerTypes[li] == "sliding_attention"
		if li < len(cfg.TextConfig.LayerRopeTheta) {
			dl.ropeTheta = float32(cfg.TextConfig.LayerRopeTheta[li])
		}
		if !dl.isSliding && e.fullKVBits == 4 && e.headDim == 128 {
			dl.isQ4KV = true
			codeBytes := e.maxFullSlots * e.nKV * 64
			scaleBytes := e.maxFullSlots * e.nKV * 8 * 2
			if err := alloc(&dl.kCodes, codeBytes); err != nil {
				_ = e.Close()
				return nil, err
			}
			if err := alloc(&dl.kScales, scaleBytes); err != nil {
				_ = e.Close()
				return nil, err
			}
			if err := alloc(&dl.vCodes, codeBytes); err != nil {
				_ = e.Close()
				return nil, err
			}
			if err := alloc(&dl.vScales, scaleBytes); err != nil {
				_ = e.Close()
				return nil, err
			}
		} else {
			slots := e.maxFullSlots
			if dl.isSliding {
				slots = e.slidingWindow
				if e.slotPrefill {
					slots = e.tiledSlidingRows()
				}
			}
			kvBytes := slots * e.kvDim * 2
			if err := alloc(&dl.kCache, kvBytes); err != nil {
				_ = e.Close()
				return nil, err
			}
			if err := alloc(&dl.vCache, kvBytes); err != nil {
				_ = e.Close()
				return nil, err
			}
		}
	}

	// Pre-plan Selective-TQ3 middle layers if requested so all 52 layers fit zero-spill.
	var tq3Plan map[int]bool
	if opts.TQ3Fit {
		// Estimate exact total NVFP4 layer size from layer 0 (identical shape across all 52 layers).
		samplePfx := "model.language_model.layers.0"
		sampleBytes := int64(0)
		for _, sfx := range []string{".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj", ".self_attn.gate_proj", ".self_attn.o_proj", ".mlp.gate_proj", ".mlp.up_proj", ".mlp.down_proj"} {
			if m0, merr := readNVFP4Checked(store, samplePfx+sfx); merr == nil {
				sampleBytes += nvfp4MatrixByteSize(m0)
			}
		}
		need := sampleBytes * int64(nL)
		avail := budgetBytes - e.gpuUsedB
		if need > avail {
			tq3Plan = planSelectiveTQ3MiddleLayers(nL, e.hidden, e.inter, need-avail)
			if len(tq3Plan) > 0 {
				var terr error
				if e.tq3Ops, terr = compileTQ3SM120Ops(e.d, e.info.SMMajor, e.info.SMMinor); terr != nil {
					_ = e.Close()
					return nil, terr
				}
			}
		}
	}

	// Upload as many of the 52 NVFP4 layers as fit, keeping 1 spill slot if any spill.
	for li := 0; li < nL; li++ {
		pfx := fmt.Sprintf("model.language_model.layers.%d", li)
		hl := &e.layers[li]
		if hl.q, err = readNVFP4Checked(store, pfx+".self_attn.q_proj"); err != nil {
			_ = e.Close()
			return nil, err
		}
		if hl.k, err = readNVFP4Checked(store, pfx+".self_attn.k_proj"); err != nil {
			_ = e.Close()
			return nil, err
		}
		if hl.v, err = readNVFP4Checked(store, pfx+".self_attn.v_proj"); err != nil {
			_ = e.Close()
			return nil, err
		}
		if hl.gate, err = readNVFP4Checked(store, pfx+".self_attn.gate_proj"); err != nil {
			_ = e.Close()
			return nil, err
		}
		if hl.o, err = readNVFP4Checked(store, pfx+".self_attn.o_proj"); err != nil {
			_ = e.Close()
			return nil, err
		}
		if hl.mlpGate, err = readNVFP4Checked(store, pfx+".mlp.gate_proj"); err != nil {
			_ = e.Close()
			return nil, err
		}
		if hl.mlpUp, err = readNVFP4Checked(store, pfx+".mlp.up_proj"); err != nil {
			_ = e.Close()
			return nil, err
		}
		if hl.mlpDown, err = readNVFP4Checked(store, pfx+".mlp.down_proj"); err != nil {
			_ = e.Close()
			return nil, err
		}

		useTQ3 := tq3Plan[li] && e.tq3Ops != nil
		layerBytes := int64(hl.spillSize())
		if useTQ3 {
			layerBytes = nvfp4MatrixByteSize(hl.q) + nvfp4MatrixByteSize(hl.k) + nvfp4MatrixByteSize(hl.v) +
				nvfp4MatrixByteSize(hl.gate) + nvfp4MatrixByteSize(hl.o) +
				tq3MatrixByteSize(hl.mlpGate.rows, hl.mlpGate.cols) +
				tq3MatrixByteSize(hl.mlpUp.rows, hl.mlpUp.cols) +
				tq3MatrixByteSize(hl.mlpDown.rows, hl.mlpDown.cols)
		}

		wantAlt := opts.PinSpillMiB > 0 && e.d.hasEvents && e.d.hasGraphs && e.d.hasPinned && os.Getenv("EOS_ASYNC_SPILL") != "0"
		remLayers := int64(nL - li)
		reserveSpill := int64(0)
		if e.cpuLayers == 0 && len(tq3Plan) == 0 && e.gpuUsedB+layerBytes*remLayers > budgetBytes {
			reserveSpill = layerBytes
			if wantAlt && e.gpuUsedB+layerBytes*2 <= budgetBytes {
				reserveSpill = layerBytes * 2
			}
		}
		if e.cpuLayers == 0 && e.gpuUsedB+layerBytes+reserveSpill <= budgetBytes {
			dl := &e.devLayers[li]
			var uerr error
			if dl.q, uerr = uploadMat(hl.q); uerr != nil {
				_ = e.Close()
				return nil, uerr
			}
			if dl.k, uerr = uploadMat(hl.k); uerr != nil {
				_ = e.Close()
				return nil, uerr
			}
			if dl.v, uerr = uploadMat(hl.v); uerr != nil {
				_ = e.Close()
				return nil, uerr
			}
			if dl.gate, uerr = uploadMat(hl.gate); uerr != nil {
				_ = e.Close()
				return nil, uerr
			}
			if dl.o, uerr = uploadMat(hl.o); uerr != nil {
				_ = e.Close()
				return nil, uerr
			}
			if useTQ3 {
				tg, perr := packNVFP4ToTQ3GS64(hl.mlpGate)
				if perr != nil {
					_ = e.Close()
					return nil, perr
				}
				tu, perr := packNVFP4ToTQ3GS64(hl.mlpUp)
				if perr != nil {
					_ = e.Close()
					return nil, perr
				}
				td, perr := packNVFP4ToTQ3GS64(hl.mlpDown)
				if perr != nil {
					_ = e.Close()
					return nil, perr
				}
				if dl.tq3Gate, uerr = e.uploadTQ3(tg); uerr != nil {
					_ = e.Close()
					return nil, uerr
				}
				if dl.tq3Up, uerr = e.uploadTQ3(tu); uerr != nil {
					_ = e.Close()
					return nil, uerr
				}
				if dl.tq3Down, uerr = e.uploadTQ3(td); uerr != nil {
					_ = e.Close()
					return nil, uerr
				}
				dl.mlpTQ3 = true
				e.tq3Layers++
			} else {
				if dl.mlpGate, uerr = uploadMat(hl.mlpGate); uerr != nil {
					_ = e.Close()
					return nil, uerr
				}
				if dl.mlpUp, uerr = uploadMat(hl.mlpUp); uerr != nil {
					_ = e.Close()
					return nil, uerr
				}
				if dl.mlpDown, uerr = uploadMat(hl.mlpDown); uerr != nil {
					_ = e.Close()
					return nil, uerr
				}
			}
			dl.onGPU = true
			hl.q.codes, hl.q.scales = nil, nil
			hl.k.codes, hl.k.scales = nil, nil
			hl.v.codes, hl.v.scales = nil, nil
			hl.gate.codes, hl.gate.scales = nil, nil
			hl.o.codes, hl.o.scales = nil, nil
			hl.mlpGate.codes, hl.mlpGate.scales = nil, nil
			hl.mlpUp.codes, hl.mlpUp.scales = nil, nil
			hl.mlpDown.codes, hl.mlpDown.scales = nil, nil
			e.gpuLayers++
		} else {
			if e.cpuLayers == 0 {
				if e.slotPrefill && (!e.lmOnGPU || e.gpuUsedB+layerBytes > budgetBytes) {
					_ = e.Close()
					return nil, fmt.Errorf("glimmer: insufficient VRAM for server cache and staging, reduce --max-ctx or --max-batch")
				}
				e.spillCapacity = int(layerBytes)
				if err := alloc(&e.spillBase, e.spillCapacity); err != nil {
					_ = e.Close()
					return nil, err
				}
				if wantAlt && e.gpuUsedB+int64(e.spillCapacity) <= budgetBytes {
					if err := alloc(&e.spillBaseAlt, e.spillCapacity); err != nil {
						e.spillBaseAlt = 0
					}
				}
			}
			if err := e.bindSpill(hl, &e.devLayers[li], opts.PinSpillMiB); err != nil {
				_ = e.Close()
				return nil, err
			}
			e.cpuLayers++
		}
	}

	// Precompute FP32 RoPE cos/sin table for sliding layers (1.0 MiB for 2048 slots x 64 pairs).
	var slidingTheta float64
	for _, th := range cfg.TextConfig.LayerRopeTheta {
		if th > 0 {
			slidingTheta = th
			break
		}
	}
	if slidingTheta > 0 && e.headDim == 128 {
		e.maxRoPEPos = e.slidingWindow
		if e.maxRoPEPos < 2048 {
			e.maxRoPEPos = 2048
		}
		half := e.headDim / 2
		tbl := make([]float32, e.maxRoPEPos*half*2)
		for pos := 0; pos < e.maxRoPEPos; pos++ {
			base := pos * half * 2
			for i := 0; i < half; i++ {
				freq := float64(pos) / math.Pow(slidingTheta, float64(2*i)/float64(e.headDim))
				tbl[base+i*2] = float32(math.Cos(freq))
				tbl[base+i*2+1] = float32(math.Sin(freq))
			}
		}
		if e.dRoPECosSin, err = uploadF32(tbl); err != nil {
			_ = e.Close()
			return nil, err
		}
	}

	e.xBuf, e.xBufPin = allocPinnedF32(e.d, e.hidden)
	e.bxBuf, e.bxBufPin = allocPinnedF32(e.d, glimmerMaxStagedVerify*e.hidden)
	e.stateBuf, e.stateBufPin = allocPinnedI32(e.d, 2)
	e.verifyStateBuf, e.verifyStateBufPin = allocPinnedI32(e.d, 2)
	e.bestIDBuf, e.bestIDBufPin = allocPinnedI32(e.d, glimmerMaxBatch)
	e.logitsBuf = make([]float32, e.vocab)
	if e.spillBaseAlt != 0 && e.cpuLayers >= 2 {
		if perr := e.spillPipe.init(&e.d, e.spillBase, e.spillBaseAlt, e.devLayers, e.layers, e.spillCapacity); perr != nil {
			_ = e.d.free(e.spillBaseAlt)
			e.gpuUsedB -= int64(e.spillCapacity)
			e.spillBaseAlt = 0
		}
	}
	e.stats = GenerateStats{
		DeviceName:     e.info.DeviceName,
		GPULayers:      e.gpuLayers,
		TQ3Layers:      e.tq3Layers,
		CPULayers:      e.cpuLayers,
		SpillMiB:       float64(e.spillBytes) / (1 << 20),
		PinnedSpillMiB: float64(e.pinnedBytes) / (1 << 20),
		AsyncSpill:     e.spillPipe.isActive(),
		LoadMS:         float64(time.Since(loadStart)) / float64(time.Millisecond),
		GPUUsedMiB:     float64(e.gpuUsedB) / (1024 * 1024),
		LMHeadOnGPU:    e.lmOnGPU,
		FullKVBits:     e.fullKVBits,
		MaxFullSlots:   e.maxFullSlots,
		PrefillBatch:   e.prefillMaxB,
		MaxBatchSlots:  e.maxBatchSlots,
	}
	return e, nil
}

func (e *SM120Engine) Config() Config { return e.cfg }
func (e *SM120Engine) Stats() GenerateStats {
	e.statsMu.RLock()
	defer e.statsMu.RUnlock()
	return e.stats
}

func (e *SM120Engine) Reset() {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.seqLen = 0
	e.lastKVLen = 0
	e.lastSeqTokens = nil
	e.profAttnNS = 0
	e.profFFNNS = 0
	e.profLMNS = 0
	e.profToks = 0
}

func (e *SM120Engine) launchOn(stream uintptr, k uintptr, gx, gy, threads uint32, params ...unsafe.Pointer) error {
	err := cudaErr("cuLaunchKernel", e.d.launch(k, gx, gy, 1, threads, 1, 1, 0, stream, &params[0], 0))
	runtime.KeepAlive(params)
	return err
}

func (e *SM120Engine) launch(k uintptr, gx, gy, threads uint32, params ...unsafe.Pointer) error {
	return e.launchOn(0, k, gx, gy, threads, params...)
}

// The checkpoint calibrates attention and the LM head for 16-bit activations.
// Only the FFN uses the W4A4 prefill kernels. Keep single-token projections on
// the same float-input GEMV path used by resident decode.
func (e *SM120Engine) projectGEMV(stream uintptr, w devNVFP4, input, output uint64, rows, cols, batch int32) error {
	return e.launchOn(stream, e.ops.kGEMV, uint32((rows+3)/4), uint32(batch), 128,
		unsafe.Pointer(&w.codes), unsafe.Pointer(&w.scales), unsafe.Pointer(&w.scale2),
		unsafe.Pointer(&input), unsafe.Pointer(&output), unsafe.Pointer(&rows), unsafe.Pointer(&cols))
}

func (e *SM120Engine) projectAttention(stream uintptr, w devNVFP4, input, output uint64, rows, cols, batch int32) error {
	if batch == 1 {
		return e.projectGEMV(stream, w, input, output, rows, cols, batch)
	}
	return e.launchOn(stream, e.ops.kGEMMA16, uint32((rows+63)/64), uint32((batch+15)/16), 128,
		unsafe.Pointer(&w.codes), unsafe.Pointer(&w.scales), unsafe.Pointer(&w.scale2),
		unsafe.Pointer(&input), unsafe.Pointer(&output), unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&batch))
}

func (e *SM120Engine) attentionQKVGate(stream uintptr, dl *devLayer, input, q, k, v, gate uint64, qDim, kvDim, hidden, batch int32) error {
	return projectQKVGate(e.projectAttention, stream, dl, input, q, k, v, gate, qDim, kvDim, hidden, batch)
}

type glimmerProjection func(uintptr, devNVFP4, uint64, uint64, int32, int32, int32) error

func projectQKVGate(project glimmerProjection, stream uintptr, dl *devLayer, input, q, k, v, gate uint64, qDim, kvDim, hidden, batch int32) error {
	for _, proj := range []struct {
		w    devNVFP4
		out  uint64
		rows int32
	}{
		{dl.q, q, qDim}, {dl.k, k, kvDim}, {dl.v, v, kvDim}, {dl.gate, gate, qDim},
	} {
		if err := project(stream, proj.w, input, proj.out, proj.rows, hidden, batch); err != nil {
			return err
		}
	}
	return nil
}

func (e *SM120Engine) htoDStream(stream uintptr, dst uint64, src unsafe.Pointer, n uintptr) error {
	if stream != 0 && e.d.hasGraphs {
		return cudaErr("cuMemcpyHtoDAsync_v2", e.d.htoDAsync(dst, src, n, stream))
	}
	return cudaErr("cuMemcpyHtoD_v2", e.d.htoD(dst, src, n))
}

func (e *SM120Engine) dtoHStream(stream uintptr, dst unsafe.Pointer, src uint64, n uintptr) error {
	if stream != 0 && e.d.hasGraphs {
		if err := cudaErr("cuMemcpyDtoHAsync_v2", e.d.dtoHAsync(dst, src, n, stream)); err != nil {
			return err
		}
		return cudaErr("cuStreamSynchronize", e.d.streamSync(stream))
	}
	return cudaErr("cuMemcpyDtoH_v2", e.d.dtoH(dst, src, n))
}

func (e *SM120Engine) dequantEmbedRow(dst []float32, tokenID int) error {
	if tokenID < 0 || tokenID >= e.embedHost.rows {
		return fmt.Errorf("token id %d out of range [0,%d)", tokenID, e.embedHost.rows)
	}
	cols := e.embedHost.cols
	cOff := tokenID * (cols / 2)
	sOff := tokenID * (cols / 16)
	gScale := e.embedHost.scale2
	for g := 0; g < cols/16; g++ {
		s := gScale * DecodeUE4M3(e.embedHost.scales[sOff+g])
		base := g * 16
		cb := cOff + g*8
		for j := 0; j < 8; j++ {
			b := e.embedHost.codes[cb+j]
			dst[base+j*2] = DecodeFP4E2M1(b&0x0f) * s
			dst[base+j*2+1] = DecodeFP4E2M1(b>>4) * s
		}
	}
	return nil
}

// runDecodeStepOnStream runs all 52 layers + optional lm_head using the fused
// L1-bypass .cg vectorized NVFP4 GEMV kernels and device-side [pos, seqLen].
// Safe for both eager execution and CUDA Graph capture!
func (e *SM120Engine) runDecodeStepOnStream(stream uintptr, runLMHead, greedy bool) error {
	h32, q32, kv32, i32 := int32(e.hidden), int32(e.qDim), int32(e.kvDim), int32(e.inter)
	one32, zero32 := int32(1), int32(0)
	nQ32, nKV32, hd32 := int32(e.nQ), int32(e.nKV), int32(e.headDim)
	maxSlots32 := int32(e.maxFullSlots)
	sw32 := int32(e.slidingWindow)
	preEps := float32(e.cfg.TextConfig.RMSNormEps)
	postEps := float32(e.cfg.TextConfig.PostNormEps)
	if postEps <= 0 {
		postEps = preEps
	}
	qkScale := float32(e.cfg.TextConfig.QKScaleFactor)
	if qkScale == 0 {
		qkScale = 1.0
	}
	attnScale := float32(1.0 / math.Sqrt(float64(e.headDim)))

	qkvGateBlocks := uint32((2*e.qDim + 2*e.kvDim + 3) / 4)
	hGEMVBlocks := uint32((e.hidden + 3) / 4)
	iGEMVBlocks := uint32((e.inter + 3) / 4)
	maxRoPE32 := int32(e.maxRoPEPos)
	splits32 := int32(glimmerGQASplits)

	nL := len(e.layers)
	if err := e.launchOn(stream, e.ops.kEmbedNormPrenorm, 1, 1, 256,
		unsafe.Pointer(&e.dX), unsafe.Pointer(&e.devLayers[0].inputNorm), unsafe.Pointer(&e.dNorm),
		unsafe.Pointer(&h32), unsafe.Pointer(&preEps)); err != nil {
		return err
	}

	for li := 0; li < nL; li++ {
		dl := &e.devLayers[li]
		isSlid32 := int32(0)
		if dl.isSliding {
			isSlid32 = 1
		}
		ropeT := dl.ropeTheta
		qs, ks, vs, gs, os2 := dl.q.scale2, dl.k.scale2, dl.v.scale2, dl.gate.scale2, dl.o.scale2
		mgs, mus, mds := dl.mlpGate.scale2, dl.mlpUp.scale2, dl.mlpDown.scale2

		if e.fusion.QKVGate {
			// Fused Q+K+V+Gate GEMV (1 launch!)
			if err := e.launchOn(stream, e.ops.kQKVGateGEMV, qkvGateBlocks, 1, 128,
				unsafe.Pointer(&dl.q.codes), unsafe.Pointer(&dl.q.scales), unsafe.Pointer(&qs),
				unsafe.Pointer(&dl.k.codes), unsafe.Pointer(&dl.k.scales), unsafe.Pointer(&ks),
				unsafe.Pointer(&dl.v.codes), unsafe.Pointer(&dl.v.scales), unsafe.Pointer(&vs),
				unsafe.Pointer(&dl.gate.codes), unsafe.Pointer(&dl.gate.scales), unsafe.Pointer(&gs),
				unsafe.Pointer(&e.dNorm),
				unsafe.Pointer(&e.dOutQ), unsafe.Pointer(&e.dOutK), unsafe.Pointer(&e.dOutV), unsafe.Pointer(&e.dOutGate),
				unsafe.Pointer(&q32), unsafe.Pointer(&kv32), unsafe.Pointer(&h32)); err != nil {
				return err
			}
		} else {
			qBlocks := uint32((e.qDim + 3) / 4)
			kvBlocks := uint32((e.kvDim + 3) / 4)
			if err := e.launchOn(stream, e.ops.kGEMV, qBlocks, 1, 128,
				unsafe.Pointer(&dl.q.codes), unsafe.Pointer(&dl.q.scales), unsafe.Pointer(&qs),
				unsafe.Pointer(&e.dNorm), unsafe.Pointer(&e.dOutQ), unsafe.Pointer(&q32), unsafe.Pointer(&h32)); err != nil {
				return err
			}
			if err := e.launchOn(stream, e.ops.kGEMV, kvBlocks, 1, 128,
				unsafe.Pointer(&dl.k.codes), unsafe.Pointer(&dl.k.scales), unsafe.Pointer(&ks),
				unsafe.Pointer(&e.dNorm), unsafe.Pointer(&e.dOutK), unsafe.Pointer(&kv32), unsafe.Pointer(&h32)); err != nil {
				return err
			}
			if err := e.launchOn(stream, e.ops.kGEMV, kvBlocks, 1, 128,
				unsafe.Pointer(&dl.v.codes), unsafe.Pointer(&dl.v.scales), unsafe.Pointer(&vs),
				unsafe.Pointer(&e.dNorm), unsafe.Pointer(&e.dOutV), unsafe.Pointer(&kv32), unsafe.Pointer(&h32)); err != nil {
				return err
			}
			if err := e.launchOn(stream, e.ops.kGEMV, qBlocks, 1, 128,
				unsafe.Pointer(&dl.gate.codes), unsafe.Pointer(&dl.gate.scales), unsafe.Pointer(&gs),
				unsafe.Pointer(&e.dNorm), unsafe.Pointer(&e.dOutGate), unsafe.Pointer(&q32), unsafe.Pointer(&h32)); err != nil {
				return err
			}
		}
		if dl.isQ4KV {
			if err := e.launchOn(stream, e.ops.kQKNormRoPEQ4Dev, uint32(e.nQ+e.nKV), 1, 32,
				unsafe.Pointer(&e.dOutQ), unsafe.Pointer(&e.dOutK), unsafe.Pointer(&e.dOutV),
				unsafe.Pointer(&dl.kCodes), unsafe.Pointer(&dl.kScales), unsafe.Pointer(&dl.vCodes), unsafe.Pointer(&dl.vScales),
				unsafe.Pointer(&e.dRoPECosSin), unsafe.Pointer(&maxRoPE32),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&e.dState), unsafe.Pointer(&maxSlots32),
				unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&preEps)); err != nil {
				return err
			}
			if err := e.launchOn(stream, e.ops.kGQASplitQ4Dev, uint32(glimmerGQASplits), uint32((e.nQ+3)/4), 128,
				unsafe.Pointer(&e.dOutQ),
				unsafe.Pointer(&dl.kCodes), unsafe.Pointer(&dl.kScales), unsafe.Pointer(&dl.vCodes), unsafe.Pointer(&dl.vScales),
				unsafe.Pointer(&e.dSplitM), unsafe.Pointer(&e.dSplitL), unsafe.Pointer(&e.dSplitO),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&e.dState), unsafe.Pointer(&splits32),
				unsafe.Pointer(&maxSlots32),
				unsafe.Pointer(&attnScale)); err != nil {
				return err
			}
		} else {
			if err := e.launchOn(stream, e.ops.kQKNormRoPEDev, uint32(e.nQ+e.nKV), 1, 32,
				unsafe.Pointer(&e.dOutQ), unsafe.Pointer(&e.dOutK), unsafe.Pointer(&e.dOutV),
				unsafe.Pointer(&dl.kCache), unsafe.Pointer(&dl.vCache),
				unsafe.Pointer(&e.dRoPECosSin), unsafe.Pointer(&maxRoPE32),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&e.dState), unsafe.Pointer(&maxSlots32), unsafe.Pointer(&isSlid32), unsafe.Pointer(&sw32),
				unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&preEps)); err != nil {
				return err
			}
			if err := e.launchOn(stream, e.ops.kGQASplitDev, uint32(glimmerGQASplits), uint32((e.nQ+3)/4), 128,
				unsafe.Pointer(&e.dOutQ), unsafe.Pointer(&dl.kCache), unsafe.Pointer(&dl.vCache),
				unsafe.Pointer(&e.dSplitM), unsafe.Pointer(&e.dSplitL), unsafe.Pointer(&e.dSplitO),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&e.dState), unsafe.Pointer(&splits32),
				unsafe.Pointer(&maxSlots32), unsafe.Pointer(&isSlid32), unsafe.Pointer(&sw32),
				unsafe.Pointer(&attnScale)); err != nil {
				return err
			}
		}
		if err := e.launchOn(stream, e.ops.kGQAMergeGateDev, uint32(e.nQ), 1, uint32(e.headDim),
			unsafe.Pointer(&e.dSplitM), unsafe.Pointer(&e.dSplitL), unsafe.Pointer(&e.dSplitO),
			unsafe.Pointer(&e.dOutGate), unsafe.Pointer(&e.dAttn),
			unsafe.Pointer(&hd32), unsafe.Pointer(&splits32)); err != nil {
			return err
		}
		if err := e.launchOn(stream, e.ops.kGEMV, hGEMVBlocks, 1, 128,
			unsafe.Pointer(&dl.o.codes), unsafe.Pointer(&dl.o.scales), unsafe.Pointer(&os2),
			unsafe.Pointer(&e.dAttn), unsafe.Pointer(&e.dOutH),
			unsafe.Pointer(&h32), unsafe.Pointer(&q32)); err != nil {
			return err
		}
		if err := e.launchOn(stream, e.ops.kPostAddPrenorm, 1, 1, 512,
			unsafe.Pointer(&e.dOutH), unsafe.Pointer(&dl.postAttnNorm), unsafe.Pointer(&e.dX),
			unsafe.Pointer(&dl.preFFNNorm), unsafe.Pointer(&e.dNorm),
			unsafe.Pointer(&h32), unsafe.Pointer(&postEps), unsafe.Pointer(&preEps), unsafe.Pointer(&one32)); err != nil {
			return err
		}
		// Fused Gate+Up+SwiGLU GEMV (reads dNorm ONCE!) or Selective-TQ3 Hadamard
		if dl.mlpTQ3 {
			if err := e.launchTQ3MLP(stream, dl, e.dNorm, e.dAct, e.dOutH, 1); err != nil {
				return err
			}
		} else {
			if err := e.launchOn(stream, e.ops.kGateUpSwiGLUGEMV, iGEMVBlocks, 1, 128,
				unsafe.Pointer(&dl.mlpGate.codes), unsafe.Pointer(&dl.mlpGate.scales), unsafe.Pointer(&mgs),
				unsafe.Pointer(&dl.mlpUp.codes), unsafe.Pointer(&dl.mlpUp.scales), unsafe.Pointer(&mus),
				unsafe.Pointer(&e.dNorm), unsafe.Pointer(&e.dAct),
				unsafe.Pointer(&i32), unsafe.Pointer(&h32)); err != nil {
				return err
			}
			if err := e.launchOn(stream, e.ops.kGEMV, hGEMVBlocks, 1, 128,
				unsafe.Pointer(&dl.mlpDown.codes), unsafe.Pointer(&dl.mlpDown.scales), unsafe.Pointer(&mds),
				unsafe.Pointer(&e.dAct), unsafe.Pointer(&e.dOutH),
				unsafe.Pointer(&h32), unsafe.Pointer(&i32)); err != nil {
				return err
			}
		}
		nextW := e.dFinalNorm
		nextAddOne := zero32
		if li+1 < nL {
			nextW = e.devLayers[li+1].inputNorm
			nextAddOne = one32
		}
		if err := e.launchOn(stream, e.ops.kPostAddPrenorm, 1, 1, 512,
			unsafe.Pointer(&e.dOutH), unsafe.Pointer(&dl.postFFNNorm), unsafe.Pointer(&e.dX),
			unsafe.Pointer(&nextW), unsafe.Pointer(&e.dNorm),
			unsafe.Pointer(&h32), unsafe.Pointer(&postEps), unsafe.Pointer(&preEps), unsafe.Pointer(&nextAddOne)); err != nil {
			return err
		}
		if err := e.captureTap(li, e.dX, 1); err != nil {
			return err
		}
		runtime.KeepAlive(qs)
		runtime.KeepAlive(ks)
		runtime.KeepAlive(vs)
		runtime.KeepAlive(gs)
		runtime.KeepAlive(os2)
		runtime.KeepAlive(mgs)
		runtime.KeepAlive(mus)
		runtime.KeepAlive(mds)
		runtime.KeepAlive(ropeT)
		runtime.KeepAlive(isSlid32)
		runtime.KeepAlive(nextW)
		runtime.KeepAlive(nextAddOne)
	}

	if runLMHead && e.lmOnGPU {
		if err := e.launchLMHeadFromNorm(stream, greedy); err != nil {
			return err
		}
	}

	runtime.KeepAlive(h32)
	runtime.KeepAlive(q32)
	runtime.KeepAlive(kv32)
	runtime.KeepAlive(i32)
	runtime.KeepAlive(one32)
	runtime.KeepAlive(zero32)
	runtime.KeepAlive(nQ32)
	runtime.KeepAlive(nKV32)
	runtime.KeepAlive(hd32)
	runtime.KeepAlive(maxRoPE32)
	runtime.KeepAlive(splits32)
	runtime.KeepAlive(maxSlots32)
	runtime.KeepAlive(sw32)
	runtime.KeepAlive(preEps)
	runtime.KeepAlive(postEps)
	runtime.KeepAlive(qkScale)
	runtime.KeepAlive(attnScale)
	return nil
}

func (e *SM120Engine) launchLMHeadFromNorm(stream uintptr, greedy bool) error {
	h32, v32 := int32(e.hidden), int32(e.vocab)
	lms := e.lmDev.scale2
	if greedy {
		grid32 := int32(glimmerLMHeadArgmaxGrid)
		outMult := float32(e.cfg.TextConfig.OutputMultiplier)
		if outMult == 0 {
			outMult = 1.0
		}
		softcap := float32(e.cfg.TextConfig.FinalLogitSoftcapping)
		if err := e.launchOn(stream, e.ops.kLMHeadArgmax1, uint32(glimmerLMHeadArgmaxGrid), 1, 128,
			unsafe.Pointer(&e.lmDev.codes), unsafe.Pointer(&e.lmDev.scales), unsafe.Pointer(&lms),
			unsafe.Pointer(&e.dNorm), unsafe.Pointer(&v32), unsafe.Pointer(&h32),
			unsafe.Pointer(&e.dArgmaxVals), unsafe.Pointer(&e.dArgmaxIdx)); err != nil {
			return err
		}
		err := e.launchOn(stream, e.ops.kLMHeadArgmax2, 1, 1, 512,
			unsafe.Pointer(&e.dArgmaxVals), unsafe.Pointer(&e.dArgmaxIdx), unsafe.Pointer(&grid32),
			unsafe.Pointer(&outMult), unsafe.Pointer(&softcap),
			unsafe.Pointer(&e.dBestID), unsafe.Pointer(&e.dBestVal))
		runtime.KeepAlive(grid32)
		runtime.KeepAlive(outMult)
		runtime.KeepAlive(softcap)
		runtime.KeepAlive(lms)
		runtime.KeepAlive(h32)
		runtime.KeepAlive(v32)
		return err
	}
	err := e.launchOn(stream, e.ops.kGEMV, uint32((e.vocab+3)/4), 1, 128,
		unsafe.Pointer(&e.lmDev.codes), unsafe.Pointer(&e.lmDev.scales), unsafe.Pointer(&lms),
		unsafe.Pointer(&e.dNorm), unsafe.Pointer(&e.dLMOut),
		unsafe.Pointer(&v32), unsafe.Pointer(&h32))
	runtime.KeepAlive(lms)
	runtime.KeepAlive(h32)
	runtime.KeepAlive(v32)
	return err
}

func (e *SM120Engine) ensureDecodeGraph(greedy bool) uintptr {
	// The shared graph has no request-specific tap copies.
	if e.captureTaps || !e.d.hasGraphs || e.stream == 0 || e.cpuLayers > 0 || !e.lmOnGPU {
		return 0
	}
	if greedy {
		if e.graphGreedy != 0 {
			return e.graphGreedy
		}
		if e.graphGreedyOff {
			return 0
		}
	} else {
		if e.graphLogits != 0 {
			return e.graphLogits
		}
		if e.graphLogitsOff {
			return 0
		}
	}
	if err := cudaErr("cuStreamBeginCapture_v2", e.d.beginCapture(e.stream, cuStreamCaptureThread)); err != nil {
		if greedy {
			e.graphGreedyOff = true
		} else {
			e.graphLogitsOff = true
		}
		return 0
	}
	stepErr := e.runDecodeStepOnStream(e.stream, true, greedy)
	var graph uintptr
	endErr := cudaErr("cuStreamEndCapture", e.d.endCapture(e.stream, &graph))
	if stepErr != nil || endErr != nil || graph == 0 {
		if graph != 0 {
			_ = e.d.graphDestroy(graph)
		}
		if greedy {
			e.graphGreedyOff = true
		} else {
			e.graphLogitsOff = true
		}
		return 0
	}
	var exec uintptr
	instErr := cudaErr("cuGraphInstantiateWithFlags", e.d.graphInst(&exec, graph, 0))
	_ = e.d.graphDestroy(graph)
	if instErr != nil || exec == 0 {
		if exec != 0 {
			_ = e.d.graphExecDest(exec)
		}
		if greedy {
			e.graphGreedyOff = true
		} else {
			e.graphLogitsOff = true
		}
		return 0
	}
	if greedy {
		e.graphGreedy = exec
	} else {
		e.graphLogits = exec
	}
	e.statsMu.Lock()
	e.stats.GraphCaptured = true
	e.statsMu.Unlock()
	return exec
}

// runLayersGPU executes one token through all 52 layers (with fallback for spilled layers).
func (e *SM120Engine) runLayersGPU(tokenID int) error {
	if err := e.dequantEmbedRow(e.xBuf, tokenID); err != nil {
		return err
	}
	if err := cudaErr("upload embed", e.d.htoD(e.dX, unsafe.Pointer(&e.xBuf[0]), uintptr(e.hidden*4))); err != nil {
		return err
	}
	e.stateBuf[0] = int32(e.seqLen)
	e.stateBuf[1] = int32(e.seqLen + 1)
	if err := cudaErr("upload state", e.d.htoD(e.dState, unsafe.Pointer(&e.stateBuf[0]), 8)); err != nil {
		return err
	}

	if e.cpuLayers == 0 && e.lmOnGPU {
		if err := e.runDecodeStepOnStream(0, false, true); err != nil {
			return err
		}
		e.seqLen++
		return nil
	}

	if err := e.runStagedRows(e.dX, 1); err != nil {
		return err
	}
	e.seqLen++
	return nil
}

// runStagedRows shares each layer upload across the proposed tokens. Keep
// the scalar decode kernels and causal KV order for every row. The prefill
// kernels use different reductions that can change the greedy winner.
func (e *SM120Engine) runStagedRows(base uint64, count int) error {
	if e.dflashGPU != nil {
		if err := e.dflashGPU.SyncPrestage(); err != nil {
			return err
		}
	}
	activeStream := e.spillPipe.computeStreamHandle()
	if activeStream != 0 {
		if err := e.spillPipe.beginPass(&e.d, e.layers); err != nil {
			return err
		}
		defer func() { _ = e.spillPipe.syncPass(&e.d) }()
	}
	h32, q32, kv32, i32, one32, zero32 := int32(e.hidden), int32(e.qDim), int32(e.kvDim), int32(e.inter), int32(1), int32(0)
	nQ32, nKV32, hd32 := int32(e.nQ), int32(e.nKV), int32(e.headDim)

	maxSlots32, sw32 := int32(e.maxFullSlots), int32(e.slidingWindow)
	preEps := float32(e.cfg.TextConfig.RMSNormEps)
	postEps := float32(e.cfg.TextConfig.PostNormEps)
	if postEps <= 0 {
		postEps = preEps
	}
	qkScale := float32(e.cfg.TextConfig.QKScaleFactor)
	if qkScale == 0 {
		qkScale = 1.0
	}
	attnScale := float32(1.0 / math.Sqrt(float64(e.headDim)))
	var nullPtr uint64

	hBlocks := uint32((e.hidden + 15) / 16)
	iBlocks := uint32((e.inter + 15) / 16)
	batchGEMV := count >= 2 && e.ops.kGEMVBatch != 0
	gemvBatch := func(w devNVFP4, in, out uint64, rows, cols int32, n int) error {
		n32 := int32(n)
		ws := w.scale2
		kern := e.ops.kGEMVBatch
		gy := uint32((n + 7) / 8)
		if n > 8 && n <= 16 && e.verifyB16 != nil && os.Getenv("EOS_VERIFY_B16") == "1" {
			kern = e.verifyB16.kGEMVB16
			gy = 1
		}
		err := e.launchOn(activeStream, kern, uint32((rows+3)/4), gy, 128,
			unsafe.Pointer(&w.codes), unsafe.Pointer(&w.scales), unsafe.Pointer(&ws),
			unsafe.Pointer(&in), unsafe.Pointer(&out),
			unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&n32))
		runtime.KeepAlive(ws)
		runtime.KeepAlive(n32)
		return err
	}
	normInput := func(n int) error {
		if batchGEMV {
			return e.launchOn(activeStream, e.ops.kRMSNormBatch, 1, uint32(n), 256,
				unsafe.Pointer(&base), unsafe.Pointer(&nullPtr), unsafe.Pointer(&base),
				unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&zero32), unsafe.Pointer(&zero32))
		}
		for row := range n {
			x := base + uint64(row*e.hidden*4)
			if err := e.launchOn(activeStream, e.ops.kRMSNorm, 1, 1, 256,
				unsafe.Pointer(&x), unsafe.Pointer(&nullPtr), unsafe.Pointer(&x),
				unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&zero32), unsafe.Pointer(&zero32)); err != nil {
				return err
			}
		}
		return nil
	}
	step := func(dl *devLayer, x uint64, pos int) error {
		pos32, seq32 := int32(pos), int32(pos+1)
		isSlid32 := int32(0)
		if dl.isSliding {
			isSlid32 = 1
		}
		ropeT := dl.ropeTheta
		mgs, mus, mds := dl.mlpGate.scale2, dl.mlpUp.scale2, dl.mlpDown.scale2
		if err := e.launchOn(activeStream, e.ops.kRMSNorm, 1, 1, 256,
			unsafe.Pointer(&x), unsafe.Pointer(&dl.inputNorm), unsafe.Pointer(&e.dNorm),
			unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&one32), unsafe.Pointer(&one32)); err != nil {
			return err
		}
		if err := e.attentionQKVGate(activeStream, dl, e.dNorm, e.dOutQ, e.dOutK, e.dOutV, e.dOutGate, q32, kv32, h32, one32); err != nil {
			return err
		}
		if dl.isQ4KV {
			maxRoPE32 := int32(e.maxRoPEPos)
			if err := e.launchOn(activeStream, e.ops.kQKNormRoPEQ4Batch, uint32(e.nQ+e.nKV), 1, 32,
				unsafe.Pointer(&e.dOutQ), unsafe.Pointer(&e.dOutK), unsafe.Pointer(&e.dOutV),
				unsafe.Pointer(&dl.kCodes), unsafe.Pointer(&dl.kScales), unsafe.Pointer(&dl.vCodes), unsafe.Pointer(&dl.vScales),
				unsafe.Pointer(&e.dRoPECosSin), unsafe.Pointer(&maxRoPE32),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&pos32), unsafe.Pointer(&maxSlots32),
				unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&preEps)); err != nil {
				return err
			}
			if err := e.launchOn(activeStream, e.ops.kGQAPrefillBatchQ4, uint32(e.nQ), 1, 32,
				unsafe.Pointer(&e.dOutQ), unsafe.Pointer(&e.dOutGate),
				unsafe.Pointer(&dl.kCodes), unsafe.Pointer(&dl.kScales), unsafe.Pointer(&dl.vCodes), unsafe.Pointer(&dl.vScales),
				unsafe.Pointer(&e.dAttn),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&pos32), unsafe.Pointer(&maxSlots32),
				unsafe.Pointer(&attnScale)); err != nil {
				return err
			}
		} else {
			if err := e.launchOn(activeStream, e.ops.kQKNormRoPE, uint32(e.nQ+e.nKV), 1, uint32(e.headDim),
				unsafe.Pointer(&e.dOutQ), unsafe.Pointer(&e.dOutK), unsafe.Pointer(&e.dOutV),
				unsafe.Pointer(&dl.kCache), unsafe.Pointer(&dl.vCache),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&pos32), unsafe.Pointer(&maxSlots32), unsafe.Pointer(&isSlid32), unsafe.Pointer(&sw32),
				unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&preEps)); err != nil {
				return err
			}
			if err := e.launchOn(activeStream, e.ops.kGQAGate, uint32(e.nQ), 1, uint32(e.headDim),
				unsafe.Pointer(&e.dOutQ), unsafe.Pointer(&e.dOutGate),
				unsafe.Pointer(&dl.kCache), unsafe.Pointer(&dl.vCache), unsafe.Pointer(&e.dAttn),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&seq32), unsafe.Pointer(&maxSlots32), unsafe.Pointer(&isSlid32), unsafe.Pointer(&sw32),
				unsafe.Pointer(&attnScale)); err != nil {
				return err
			}
		}
		if err := e.projectAttention(activeStream, dl.o, e.dAttn, e.dOutH, h32, q32, one32); err != nil {
			return err
		}
		if err := e.launchOn(activeStream, e.ops.kPostAdd, 1, 1, 256,
			unsafe.Pointer(&e.dOutH), unsafe.Pointer(&dl.postAttnNorm), unsafe.Pointer(&x),
			unsafe.Pointer(&h32), unsafe.Pointer(&postEps)); err != nil {
			return err
		}
		if err := e.launchOn(activeStream, e.ops.kRMSNorm, 1, 1, 256,
			unsafe.Pointer(&x), unsafe.Pointer(&dl.preFFNNorm), unsafe.Pointer(&e.dNorm),
			unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&one32), unsafe.Pointer(&one32)); err != nil {
			return err
		}
		if dl.mlpTQ3 {
			if err := e.launchTQ3MLP(activeStream, dl, e.dNorm, e.dAct, e.dOutH, 1); err != nil {
				return err
			}
		} else {
			if err := e.launchOn(activeStream, e.kQuant, 1, 1, 256,
				unsafe.Pointer(&e.dNorm), unsafe.Pointer(&e.dXC), unsafe.Pointer(&e.dXS), unsafe.Pointer(&e.dXG), unsafe.Pointer(&h32)); err != nil {
				return err
			}
			if err := e.launchOn(activeStream, e.kGateUp, iBlocks, 1, 128,
				unsafe.Pointer(&dl.mlpGate.codes), unsafe.Pointer(&dl.mlpGate.scales), unsafe.Pointer(&mgs),
				unsafe.Pointer(&dl.mlpUp.codes), unsafe.Pointer(&dl.mlpUp.scales), unsafe.Pointer(&mus),
				unsafe.Pointer(&e.dXC), unsafe.Pointer(&e.dXS), unsafe.Pointer(&e.dXG),
				unsafe.Pointer(&e.dAct), unsafe.Pointer(&i32), unsafe.Pointer(&h32), unsafe.Pointer(&one32)); err != nil {
				return err
			}
			if err := e.launchOn(activeStream, e.kQuant, 1, 1, 256,
				unsafe.Pointer(&e.dAct), unsafe.Pointer(&e.dActC), unsafe.Pointer(&e.dActS), unsafe.Pointer(&e.dActG), unsafe.Pointer(&i32)); err != nil {
				return err
			}
			if err := e.launchOn(activeStream, e.kDown, hBlocks, 1, 128,
				unsafe.Pointer(&dl.mlpDown.codes), unsafe.Pointer(&dl.mlpDown.scales), unsafe.Pointer(&mds),
				unsafe.Pointer(&e.dActC), unsafe.Pointer(&e.dActS), unsafe.Pointer(&e.dActG),
				unsafe.Pointer(&e.dCoeff), unsafe.Pointer(&e.dOutH),
				unsafe.Pointer(&h32), unsafe.Pointer(&i32), unsafe.Pointer(&one32), unsafe.Pointer(&one32)); err != nil {
				return err
			}
		}
		if err := e.launchOn(activeStream, e.ops.kPostAdd, 1, 1, 256,
			unsafe.Pointer(&e.dOutH), unsafe.Pointer(&dl.postFFNNorm), unsafe.Pointer(&x),
			unsafe.Pointer(&h32), unsafe.Pointer(&postEps)); err != nil {
			return err
		}
		return nil
	}
	useFusedQKV := e.verifyB16 != nil && os.Getenv("EOS_VERIFY_B16") != "1" && os.Getenv("EOS_FUSED_QKV_BATCH") != "0"
	qkvTotalBlocks := uint32((2*e.qDim + 2*e.kvDim + 3) / 4)
	runOneLayer := func(dl *devLayer, useDevPos bool, n int) error {
		if batchGEMV {
			n32 := int32(n)
			ngy8 := uint32((n + 7) / 8)
			isSlid32 := int32(0)
			if dl.isSliding {
				isSlid32 = 1
			}
			ropeT := dl.ropeTheta
			mgs, mus, mds := dl.mlpGate.scale2, dl.mlpUp.scale2, dl.mlpDown.scale2
			if err := e.launchOn(activeStream, e.ops.kRMSNormBatch, 1, uint32(n), 256,
				unsafe.Pointer(&base), unsafe.Pointer(&dl.inputNorm), unsafe.Pointer(&e.dBNorm),
				unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&one32), unsafe.Pointer(&one32)); err != nil {
				return err
			}
			if useFusedQKV {
				qs, ks, vs, gs := dl.q.scale2, dl.k.scale2, dl.v.scale2, dl.gate.scale2
				if err := e.launchOn(activeStream, e.verifyB16.kQKVGateBatch, qkvTotalBlocks, ngy8, 128,
					unsafe.Pointer(&dl.q.codes), unsafe.Pointer(&dl.q.scales), unsafe.Pointer(&qs),
					unsafe.Pointer(&dl.k.codes), unsafe.Pointer(&dl.k.scales), unsafe.Pointer(&ks),
					unsafe.Pointer(&dl.v.codes), unsafe.Pointer(&dl.v.scales), unsafe.Pointer(&vs),
					unsafe.Pointer(&dl.gate.codes), unsafe.Pointer(&dl.gate.scales), unsafe.Pointer(&gs),
					unsafe.Pointer(&e.dBNorm),
					unsafe.Pointer(&e.dBOutQ), unsafe.Pointer(&e.dBOutK), unsafe.Pointer(&e.dBOutV), unsafe.Pointer(&e.dBOutGate),
					unsafe.Pointer(&q32), unsafe.Pointer(&kv32), unsafe.Pointer(&h32), unsafe.Pointer(&n32)); err != nil {
					return err
				}
				runtime.KeepAlive(qs)
				runtime.KeepAlive(ks)
				runtime.KeepAlive(vs)
				runtime.KeepAlive(gs)
			} else {
				if err := gemvBatch(dl.q, e.dBNorm, e.dBOutQ, q32, h32, n); err != nil {
					return err
				}
				if err := gemvBatch(dl.k, e.dBNorm, e.dBOutK, kv32, h32, n); err != nil {
					return err
				}
				if err := gemvBatch(dl.v, e.dBNorm, e.dBOutV, kv32, h32, n); err != nil {
					return err
				}
				if err := gemvBatch(dl.gate, e.dBNorm, e.dBOutGate, q32, h32, n); err != nil {
					return err
				}
			}
			if useDevPos {
				maxRoPE32 := int32(e.maxRoPEPos)
				if dl.isQ4KV {
					if err := e.launchOn(activeStream, e.ops.kQKNormRoPEQ4BatchDev, uint32(e.nQ+e.nKV), uint32(n), 32,
						unsafe.Pointer(&e.dBOutQ), unsafe.Pointer(&e.dBOutK), unsafe.Pointer(&e.dBOutV),
						unsafe.Pointer(&dl.kCodes), unsafe.Pointer(&dl.kScales), unsafe.Pointer(&dl.vCodes), unsafe.Pointer(&dl.vScales),
						unsafe.Pointer(&e.dRoPECosSin), unsafe.Pointer(&maxRoPE32),
						unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
						unsafe.Pointer(&e.dVerifyState), unsafe.Pointer(&maxSlots32),
						unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&preEps)); err != nil {
						return err
					}
					if err := e.launchOn(activeStream, e.verifyB16.kGQAPrefillBatchQ4Dev, uint32(e.nQ), uint32(n), 32,
						unsafe.Pointer(&e.dBOutQ), unsafe.Pointer(&e.dBOutGate),
						unsafe.Pointer(&dl.kCodes), unsafe.Pointer(&dl.kScales), unsafe.Pointer(&dl.vCodes), unsafe.Pointer(&dl.vScales),
						unsafe.Pointer(&e.dBAttn),
						unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
						unsafe.Pointer(&e.dVerifyState), unsafe.Pointer(&maxSlots32),
						unsafe.Pointer(&attnScale)); err != nil {
						return err
					}
				} else {
					if err := e.launchOn(activeStream, e.verifyB16.kQKNormRoPEBatchDev128, uint32(e.nQ+e.nKV), uint32(n), uint32(e.headDim),
						unsafe.Pointer(&e.dBOutQ), unsafe.Pointer(&e.dBOutK), unsafe.Pointer(&e.dBOutV),
						unsafe.Pointer(&dl.kCache), unsafe.Pointer(&dl.vCache),
						unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
						unsafe.Pointer(&e.dVerifyState), unsafe.Pointer(&maxSlots32), unsafe.Pointer(&isSlid32), unsafe.Pointer(&sw32),
						unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&preEps)); err != nil {
						return err
					}
					if err := e.launchOn(activeStream, e.verifyB16.kGQADecodeGateBatch128Dev, uint32(e.nQ), uint32(n), uint32(e.headDim),
						unsafe.Pointer(&e.dBOutQ), unsafe.Pointer(&e.dBOutGate),
						unsafe.Pointer(&dl.kCache), unsafe.Pointer(&dl.vCache), unsafe.Pointer(&e.dBAttn),
						unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
						unsafe.Pointer(&e.dVerifyState), unsafe.Pointer(&maxSlots32), unsafe.Pointer(&isSlid32), unsafe.Pointer(&sw32),
						unsafe.Pointer(&attnScale)); err != nil {
						return err
					}
				}
			} else if dl.isQ4KV && os.Getenv("EOS_STAGED_SERIAL_ATTN") != "1" {
				basePos32 := int32(e.seqLen)
				maxRoPE32 := int32(e.maxRoPEPos)
				if err := e.launchOn(activeStream, e.ops.kQKNormRoPEQ4Batch, uint32(e.nQ+e.nKV), uint32(n), 32,
					unsafe.Pointer(&e.dBOutQ), unsafe.Pointer(&e.dBOutK), unsafe.Pointer(&e.dBOutV),
					unsafe.Pointer(&dl.kCodes), unsafe.Pointer(&dl.kScales), unsafe.Pointer(&dl.vCodes), unsafe.Pointer(&dl.vScales),
					unsafe.Pointer(&e.dRoPECosSin), unsafe.Pointer(&maxRoPE32),
					unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
					unsafe.Pointer(&basePos32), unsafe.Pointer(&maxSlots32),
					unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&preEps)); err != nil {
					return err
				}
				if err := e.launchOn(activeStream, e.ops.kGQAPrefillBatchQ4, uint32(e.nQ), uint32(n), 32,
					unsafe.Pointer(&e.dBOutQ), unsafe.Pointer(&e.dBOutGate),
					unsafe.Pointer(&dl.kCodes), unsafe.Pointer(&dl.kScales), unsafe.Pointer(&dl.vCodes), unsafe.Pointer(&dl.vScales),
					unsafe.Pointer(&e.dBAttn),
					unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
					unsafe.Pointer(&basePos32), unsafe.Pointer(&maxSlots32),
					unsafe.Pointer(&attnScale)); err != nil {
					return err
				}
			} else if !dl.isQ4KV && e.verifyB16 != nil && os.Getenv("EOS_STAGED_SERIAL_ATTN") != "1" {
				basePos32 := int32(e.seqLen)
				if err := e.launchOn(activeStream, e.ops.kQKNormRoPEBatch, uint32(e.nQ+e.nKV), uint32(n), uint32(e.headDim),
					unsafe.Pointer(&e.dBOutQ), unsafe.Pointer(&e.dBOutK), unsafe.Pointer(&e.dBOutV),
					unsafe.Pointer(&dl.kCache), unsafe.Pointer(&dl.vCache),
					unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
					unsafe.Pointer(&basePos32), unsafe.Pointer(&maxSlots32), unsafe.Pointer(&isSlid32), unsafe.Pointer(&sw32),
					unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&preEps)); err != nil {
					return err
				}
				if err := e.launchOn(activeStream, e.verifyB16.kGQADecodeGateBatch128, uint32(e.nQ), uint32(n), uint32(e.headDim),
					unsafe.Pointer(&e.dBOutQ), unsafe.Pointer(&e.dBOutGate),
					unsafe.Pointer(&dl.kCache), unsafe.Pointer(&dl.vCache), unsafe.Pointer(&e.dBAttn),
					unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
					unsafe.Pointer(&basePos32), unsafe.Pointer(&maxSlots32), unsafe.Pointer(&isSlid32), unsafe.Pointer(&sw32),
					unsafe.Pointer(&attnScale)); err != nil {
					return err
				}
			} else {
				for row := range n {
					pos := e.seqLen + row
					pos32, seq32 := int32(pos), int32(pos+1)
					rq := e.dBOutQ + uint64(row*e.qDim*4)
					rk := e.dBOutK + uint64(row*e.kvDim*4)
					rv := e.dBOutV + uint64(row*e.kvDim*4)
					rg := e.dBOutGate + uint64(row*e.qDim*4)
					ra := e.dBAttn + uint64(row*e.qDim*4)
					if dl.isQ4KV {
						maxRoPE32 := int32(e.maxRoPEPos)
						if err := e.launchOn(activeStream, e.ops.kQKNormRoPEQ4Batch, uint32(e.nQ+e.nKV), 1, 32,
							unsafe.Pointer(&rq), unsafe.Pointer(&rk), unsafe.Pointer(&rv),
							unsafe.Pointer(&dl.kCodes), unsafe.Pointer(&dl.kScales), unsafe.Pointer(&dl.vCodes), unsafe.Pointer(&dl.vScales),
							unsafe.Pointer(&e.dRoPECosSin), unsafe.Pointer(&maxRoPE32),
							unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
							unsafe.Pointer(&pos32), unsafe.Pointer(&maxSlots32),
							unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&preEps)); err != nil {
							return err
						}
						if err := e.launchOn(activeStream, e.ops.kGQAPrefillBatchQ4, uint32(e.nQ), 1, 32,
							unsafe.Pointer(&rq), unsafe.Pointer(&rg),
							unsafe.Pointer(&dl.kCodes), unsafe.Pointer(&dl.kScales), unsafe.Pointer(&dl.vCodes), unsafe.Pointer(&dl.vScales),
							unsafe.Pointer(&ra),
							unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
							unsafe.Pointer(&pos32), unsafe.Pointer(&maxSlots32),
							unsafe.Pointer(&attnScale)); err != nil {
							return err
						}
					} else {
						if err := e.launchOn(activeStream, e.ops.kQKNormRoPE, uint32(e.nQ+e.nKV), 1, uint32(e.headDim),
							unsafe.Pointer(&rq), unsafe.Pointer(&rk), unsafe.Pointer(&rv),
							unsafe.Pointer(&dl.kCache), unsafe.Pointer(&dl.vCache),
							unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
							unsafe.Pointer(&pos32), unsafe.Pointer(&maxSlots32), unsafe.Pointer(&isSlid32), unsafe.Pointer(&sw32),
							unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&preEps)); err != nil {
							return err
						}
						if err := e.launchOn(activeStream, e.ops.kGQAGate, uint32(e.nQ), 1, uint32(e.headDim),
							unsafe.Pointer(&rq), unsafe.Pointer(&rg),
							unsafe.Pointer(&dl.kCache), unsafe.Pointer(&dl.vCache), unsafe.Pointer(&ra),
							unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
							unsafe.Pointer(&seq32), unsafe.Pointer(&maxSlots32), unsafe.Pointer(&isSlid32), unsafe.Pointer(&sw32),
							unsafe.Pointer(&attnScale)); err != nil {
							return err
						}
					}
				}
			}
			if err := gemvBatch(dl.o, e.dBAttn, e.dBOutH, h32, q32, n); err != nil {
				return err
			}
			if err := e.launchOn(activeStream, e.ops.kPostAddBatch, 1, uint32(n), 256,
				unsafe.Pointer(&e.dBOutH), unsafe.Pointer(&dl.postAttnNorm), unsafe.Pointer(&base),
				unsafe.Pointer(&h32), unsafe.Pointer(&postEps)); err != nil {
				return err
			}
			if err := e.launchOn(activeStream, e.ops.kRMSNormBatch, 1, uint32(n), 256,
				unsafe.Pointer(&base), unsafe.Pointer(&dl.preFFNNorm), unsafe.Pointer(&e.dBNorm),
				unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&one32), unsafe.Pointer(&one32)); err != nil {
				return err
			}
			if dl.mlpTQ3 {
				if err := e.launchTQ3MLP(activeStream, dl, e.dBNorm, e.dBAct, e.dBOutH, n); err != nil {
					return err
				}
			} else {
				if err := e.launchOn(activeStream, e.kQuant, 1, uint32(n), 256,
					unsafe.Pointer(&e.dBNorm), unsafe.Pointer(&e.dBXC), unsafe.Pointer(&e.dBXS), unsafe.Pointer(&e.dBXG), unsafe.Pointer(&h32)); err != nil {
					return err
				}
				if err := e.launchOn(activeStream, e.kGateUp, iBlocks, ngy8, 128,
					unsafe.Pointer(&dl.mlpGate.codes), unsafe.Pointer(&dl.mlpGate.scales), unsafe.Pointer(&mgs),
					unsafe.Pointer(&dl.mlpUp.codes), unsafe.Pointer(&dl.mlpUp.scales), unsafe.Pointer(&mus),
					unsafe.Pointer(&e.dBXC), unsafe.Pointer(&e.dBXS), unsafe.Pointer(&e.dBXG),
					unsafe.Pointer(&e.dBAct), unsafe.Pointer(&i32), unsafe.Pointer(&h32), unsafe.Pointer(&n32)); err != nil {
					return err
				}
				if err := e.launchOn(activeStream, e.kQuant, 1, uint32(n), 256,
					unsafe.Pointer(&e.dBAct), unsafe.Pointer(&e.dBActC), unsafe.Pointer(&e.dBActS), unsafe.Pointer(&e.dBActG), unsafe.Pointer(&i32)); err != nil {
					return err
				}
				if err := e.launchOn(activeStream, e.kDown, hBlocks, ngy8, 128,
					unsafe.Pointer(&dl.mlpDown.codes), unsafe.Pointer(&dl.mlpDown.scales), unsafe.Pointer(&mds),
					unsafe.Pointer(&e.dBActC), unsafe.Pointer(&e.dBActS), unsafe.Pointer(&e.dBActG),
					unsafe.Pointer(&e.dBCoeff), unsafe.Pointer(&e.dBOutH),
					unsafe.Pointer(&h32), unsafe.Pointer(&i32), unsafe.Pointer(&n32), unsafe.Pointer(&one32)); err != nil {
					return err
				}
			}
			if err := e.launchOn(activeStream, e.ops.kPostAddBatch, 1, uint32(n), 256,
				unsafe.Pointer(&e.dBOutH), unsafe.Pointer(&dl.postFFNNorm), unsafe.Pointer(&base),
				unsafe.Pointer(&h32), unsafe.Pointer(&postEps)); err != nil {
				return err
			}
			runtime.KeepAlive(mgs)
			runtime.KeepAlive(mus)
			runtime.KeepAlive(mds)
			runtime.KeepAlive(ropeT)
			runtime.KeepAlive(isSlid32)
			runtime.KeepAlive(n32)
			return nil
		}
		for row := range n {
			if err := step(dl, base+uint64(row*e.hidden*4), e.seqLen+row); err != nil {
				return err
			}
		}
		return nil
	}
	graphB := glimmerMaxBatch
	if count > glimmerMaxBatch {
		graphB = glimmerMaxStagedVerify
	}
	usePrefixGraph := batchGEMV && e.gpuLayers > 0 && e.prefixGraph != nil && activeStream != 0 &&
		base == e.dBX && e.d.dtoDAsync != nil && e.verifyB16 != nil &&
		e.dVerifyState != 0 && len(e.verifyStateBuf) >= 2 && e.dRoPECosSin != 0 &&
		count <= glimmerMaxStagedVerify &&
		(!e.captureTaps || e.tapCapRows >= graphB) &&
		os.Getenv("EOS_PREFIX_GRAPH") != "0" && os.Getenv("EOS_STAGED_SERIAL_ATTN") != "1"
	startLayer := 0
	if usePrefixGraph {
		e.verifyStateBuf[0] = int32(e.seqLen)
		e.verifyStateBuf[1] = int32(count)
		if err := e.htoDStream(activeStream, e.dVerifyState, unsafe.Pointer(&e.verifyStateBuf[0]), 8); err != nil {
			return err
		}
		if _, err := e.prefixGraph.LaunchOrCapture(prefixGraphKey{batch: graphB, greedy: e.captureTaps}, activeStream, func() error {
			if err := normInput(graphB); err != nil {
				return err
			}
			for li := 0; li < e.gpuLayers; li++ {
				if err := runOneLayer(&e.devLayers[li], true, graphB); err != nil {
					return err
				}
				if e.captureTaps {
					if _, ok := e.tapMap[li]; ok {
						if err := e.captureTapOnStream(activeStream, li, base, graphB); err != nil {
							return err
						}
					}
				}
			}
			return nil
		}); err != nil {
			return err
		}
		if e.captureTaps {
			e.tapRow = count - 1
		}
		startLayer = e.gpuLayers
	} else {
		if err := normInput(count); err != nil {
			return err
		}
	}
	for li := startLayer; li < len(e.layers); li++ {
		dl := &e.devLayers[li]
		slot := -1
		if !dl.onGPU {
			var serr error
			if activeStream != 0 && e.layers[li].pinned != nil {
				dl, slot, serr = e.spillPipe.acquire(&e.d, e.layers, e.devLayers, li)
			} else {
				dl, serr = e.stageSpillWeights(&e.layers[li], dl)
			}
			if serr != nil {
				return serr
			}
		}
		if err := runOneLayer(dl, false, count); err != nil {
			return err
		}
		if slot >= 0 {
			if err := e.spillPipe.release(&e.d, slot); err != nil {
				return err
			}
		}
		if e.captureTaps {
			if _, ok := e.tapMap[li]; ok {
				if activeStream != 0 && e.d.dtoDAsync != nil {
					if err := e.captureTapOnStream(activeStream, li, base, count); err != nil {
						return err
					}
				} else {
					if activeStream != 0 {
						if err := e.spillPipe.syncPass(&e.d); err != nil {
							return err
						}
					}
					if err := e.captureTap(li, base, count); err != nil {
						return err
					}
				}
			}
		}
	}

	runtime.KeepAlive(h32)
	runtime.KeepAlive(q32)
	runtime.KeepAlive(kv32)
	runtime.KeepAlive(i32)
	runtime.KeepAlive(one32)
	runtime.KeepAlive(zero32)
	runtime.KeepAlive(nQ32)
	runtime.KeepAlive(nKV32)
	runtime.KeepAlive(hd32)
	runtime.KeepAlive(maxSlots32)
	runtime.KeepAlive(sw32)
	runtime.KeepAlive(preEps)
	runtime.KeepAlive(postEps)
	runtime.KeepAlive(qkScale)
	runtime.KeepAlive(attnScale)
	runtime.KeepAlive(nullPtr)
	return nil
}

// runBatchLayersGPU runs 2 <= len(tokens) <= 8 tokens simultaneously through all
// 52 layers on the SM 12.0 NVFP4 Tensor Core _b8 path. Updates KV at basePos..basePos+B-1.
func (e *SM120Engine) runBatchLayersGPU(tokens []int) error {
	return e.runBatchLayersGPUWithOverrides(tokens, e.seqLen, nil, 0)
}

func (e *SM120Engine) runBatchLayersGPUWithOverrides(tokens []int, basePos int, overrides map[int][]float32, overrideOff int) error {
	B := len(tokens)
	if B < 1 || B > glimmerMaxBatch {
		return fmt.Errorf("batch size %d out of range [1,%d]", B, glimmerMaxBatch)
	}
	for b, tok := range tokens {
		if ov, ok := overrides[overrideOff+b]; ok && len(ov) == e.hidden {
			copy(e.bxBuf[b*e.hidden:(b+1)*e.hidden], ov)
			continue
		}
		if err := e.dequantEmbedRow(e.bxBuf[b*e.hidden:(b+1)*e.hidden], tok); err != nil {
			return err
		}
	}
	if e.dflashGPU != nil {
		if err := e.dflashGPU.SyncPrestage(); err != nil {
			return err
		}
	}
	activeStream := e.spillPipe.computeStreamHandle()
	if activeStream != 0 {
		if err := e.spillPipe.beginPass(&e.d, e.layers); err != nil {
			return err
		}
		defer func() { _ = e.spillPipe.syncPass(&e.d) }()
	}
	if err := e.htoDStream(activeStream, e.dBX, unsafe.Pointer(&e.bxBuf[0]), uintptr(B*e.hidden*4)); err != nil {
		return err
	}

	h32, q32, kv32, i32 := int32(e.hidden), int32(e.qDim), int32(e.kvDim), int32(e.inter)
	one32, zero32, b32 := int32(1), int32(0), int32(B)
	nQ32, nKV32, hd32 := int32(e.nQ), int32(e.nKV), int32(e.headDim)
	basePos32 := int32(basePos)
	maxRoPE32 := int32(e.maxRoPEPos)
	maxSlots32, sw32 := int32(e.maxFullSlots), int32(e.slidingWindow)
	preEps := float32(e.cfg.TextConfig.RMSNormEps)
	postEps := float32(e.cfg.TextConfig.PostNormEps)
	if postEps <= 0 {
		postEps = preEps
	}
	qkScale := float32(e.cfg.TextConfig.QKScaleFactor)
	if qkScale == 0 {
		qkScale = 1.0
	}
	attnScale := float32(1.0 / math.Sqrt(float64(e.headDim)))
	var nullPtr uint64

	if err := e.launchOn(activeStream, e.ops.kRMSNormBatch, 1, uint32(B), 256,
		unsafe.Pointer(&e.dBX), unsafe.Pointer(&nullPtr), unsafe.Pointer(&e.dBX),
		unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&zero32), unsafe.Pointer(&zero32)); err != nil {
		return err
	}

	hBlocks := uint32((e.hidden + 15) / 16)
	iBlocks := uint32((e.inter + 15) / 16)

	for li := range e.layers {
		dl := &e.devLayers[li]
		spillSlot := -1
		if !dl.onGPU {
			var serr error
			if activeStream != 0 && e.layers[li].pinned != nil {
				dl, spillSlot, serr = e.spillPipe.acquire(&e.d, e.layers, e.devLayers, li)
			} else {
				dl, serr = e.stageSpillWeights(&e.layers[li], dl)
			}
			if serr != nil {
				return serr
			}
		}
		isSlid32 := int32(0)
		if dl.isSliding {
			isSlid32 = 1
		}
		ropeT := dl.ropeTheta
		mgs, mus, mds := dl.mlpGate.scale2, dl.mlpUp.scale2, dl.mlpDown.scale2

		if err := e.launchOn(activeStream, e.ops.kRMSNormBatch, 1, uint32(B), 256,
			unsafe.Pointer(&e.dBX), unsafe.Pointer(&dl.inputNorm), unsafe.Pointer(&e.dBNorm),
			unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&one32), unsafe.Pointer(&one32)); err != nil {
			return err
		}
		if err := e.attentionQKVGate(activeStream, dl, e.dBNorm, e.dBOutQ, e.dBOutK, e.dBOutV, e.dBOutGate, q32, kv32, h32, b32); err != nil {
			return err
		}
		if dl.isQ4KV {
			if err := e.launchOn(activeStream, e.ops.kQKNormRoPEQ4Batch, uint32(e.nQ+e.nKV), uint32(B), 32,
				unsafe.Pointer(&e.dBOutQ), unsafe.Pointer(&e.dBOutK), unsafe.Pointer(&e.dBOutV),
				unsafe.Pointer(&dl.kCodes), unsafe.Pointer(&dl.kScales), unsafe.Pointer(&dl.vCodes), unsafe.Pointer(&dl.vScales),
				unsafe.Pointer(&e.dRoPECosSin), unsafe.Pointer(&maxRoPE32),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&basePos32), unsafe.Pointer(&maxSlots32),
				unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&preEps)); err != nil {
				return err
			}
			if err := e.launchOn(activeStream, e.ops.kGQAPrefillBatchQ4, uint32(e.nQ), uint32(B), 32,
				unsafe.Pointer(&e.dBOutQ), unsafe.Pointer(&e.dBOutGate),
				unsafe.Pointer(&dl.kCodes), unsafe.Pointer(&dl.kScales), unsafe.Pointer(&dl.vCodes), unsafe.Pointer(&dl.vScales),
				unsafe.Pointer(&e.dBAttn),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&basePos32), unsafe.Pointer(&maxSlots32),
				unsafe.Pointer(&attnScale)); err != nil {
				return err
			}
		} else {
			if err := e.launchOn(activeStream, e.ops.kQKNormRoPEBatch, uint32(e.nQ+e.nKV), uint32(B), uint32(e.headDim),
				unsafe.Pointer(&e.dBOutQ), unsafe.Pointer(&e.dBOutK), unsafe.Pointer(&e.dBOutV),
				unsafe.Pointer(&dl.kCache), unsafe.Pointer(&dl.vCache),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&basePos32), unsafe.Pointer(&maxSlots32), unsafe.Pointer(&isSlid32), unsafe.Pointer(&sw32),
				unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&preEps)); err != nil {
				return err
			}
			if err := e.launchOn(activeStream, e.ops.kGQAPrefillBatch, uint32(e.nQ), uint32(B), 32,
				unsafe.Pointer(&e.dBOutQ), unsafe.Pointer(&e.dBOutGate),
				unsafe.Pointer(&dl.kCache), unsafe.Pointer(&dl.vCache), unsafe.Pointer(&e.dBAttn),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&basePos32), unsafe.Pointer(&maxSlots32), unsafe.Pointer(&isSlid32), unsafe.Pointer(&sw32),
				unsafe.Pointer(&sw32), unsafe.Pointer(&attnScale)); err != nil {
				return err
			}
		}
		if err := e.projectAttention(activeStream, dl.o, e.dBAttn, e.dBOutH, h32, q32, b32); err != nil {
			return err
		}
		if err := e.launchOn(activeStream, e.ops.kPostAddBatch, 1, uint32(B), 256,
			unsafe.Pointer(&e.dBOutH), unsafe.Pointer(&dl.postAttnNorm), unsafe.Pointer(&e.dBX),
			unsafe.Pointer(&h32), unsafe.Pointer(&postEps)); err != nil {
			return err
		}
		if err := e.launchOn(activeStream, e.ops.kRMSNormBatch, 1, uint32(B), 256,
			unsafe.Pointer(&e.dBX), unsafe.Pointer(&dl.preFFNNorm), unsafe.Pointer(&e.dBNorm),
			unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&one32), unsafe.Pointer(&one32)); err != nil {
			return err
		}
		if dl.mlpTQ3 {
			if err := e.launchTQ3MLP(activeStream, dl, e.dBNorm, e.dBAct, e.dBOutH, B); err != nil {
				return err
			}
		} else {
			if err := e.launchOn(activeStream, e.kQuant, 1, uint32(B), 256,
				unsafe.Pointer(&e.dBNorm), unsafe.Pointer(&e.dBXC), unsafe.Pointer(&e.dBXS), unsafe.Pointer(&e.dBXG), unsafe.Pointer(&h32)); err != nil {
				return err
			}
			if err := e.launchOn(activeStream, e.kGateUp, iBlocks, 1, 128,
				unsafe.Pointer(&dl.mlpGate.codes), unsafe.Pointer(&dl.mlpGate.scales), unsafe.Pointer(&mgs),
				unsafe.Pointer(&dl.mlpUp.codes), unsafe.Pointer(&dl.mlpUp.scales), unsafe.Pointer(&mus),
				unsafe.Pointer(&e.dBXC), unsafe.Pointer(&e.dBXS), unsafe.Pointer(&e.dBXG),
				unsafe.Pointer(&e.dBAct), unsafe.Pointer(&i32), unsafe.Pointer(&h32), unsafe.Pointer(&b32)); err != nil {
				return err
			}
			if err := e.launchOn(activeStream, e.kQuant, 1, uint32(B), 256,
				unsafe.Pointer(&e.dBAct), unsafe.Pointer(&e.dBActC), unsafe.Pointer(&e.dBActS), unsafe.Pointer(&e.dBActG), unsafe.Pointer(&i32)); err != nil {
				return err
			}
			if err := e.launchOn(activeStream, e.kDown, hBlocks, 1, 128,
				unsafe.Pointer(&dl.mlpDown.codes), unsafe.Pointer(&dl.mlpDown.scales), unsafe.Pointer(&mds),
				unsafe.Pointer(&e.dBActC), unsafe.Pointer(&e.dBActS), unsafe.Pointer(&e.dBActG),
				unsafe.Pointer(&e.dBCoeff), unsafe.Pointer(&e.dBOutH),
				unsafe.Pointer(&h32), unsafe.Pointer(&i32), unsafe.Pointer(&b32), unsafe.Pointer(&one32)); err != nil {
				return err
			}
		}
		if err := e.launchOn(activeStream, e.ops.kPostAddBatch, 1, uint32(B), 256,
			unsafe.Pointer(&e.dBOutH), unsafe.Pointer(&dl.postFFNNorm), unsafe.Pointer(&e.dBX),
			unsafe.Pointer(&h32), unsafe.Pointer(&postEps)); err != nil {
			return err
		}
		if spillSlot >= 0 {
			if err := e.spillPipe.release(&e.d, spillSlot); err != nil {
				return err
			}
		}
		if e.captureTaps {
			if _, ok := e.tapMap[li]; ok {
				if activeStream != 0 {
					if err := e.spillPipe.syncPass(&e.d); err != nil {
						return err
					}
				}
				if err := e.captureTap(li, e.dBX, B); err != nil {
					return err
				}
			}
		}
		runtime.KeepAlive(mgs)
		runtime.KeepAlive(mus)
		runtime.KeepAlive(mds)
		runtime.KeepAlive(ropeT)
		runtime.KeepAlive(isSlid32)
	}

	runtime.KeepAlive(h32)
	runtime.KeepAlive(q32)
	runtime.KeepAlive(kv32)
	runtime.KeepAlive(i32)
	runtime.KeepAlive(one32)
	runtime.KeepAlive(zero32)
	runtime.KeepAlive(b32)
	runtime.KeepAlive(nQ32)
	runtime.KeepAlive(nKV32)
	runtime.KeepAlive(hd32)
	runtime.KeepAlive(basePos32)
	runtime.KeepAlive(maxRoPE32)
	runtime.KeepAlive(maxSlots32)
	runtime.KeepAlive(sw32)
	runtime.KeepAlive(preEps)
	runtime.KeepAlive(postEps)
	runtime.KeepAlive(qkScale)
	runtime.KeepAlive(attnScale)
	runtime.KeepAlive(nullPtr)
	return nil
}

func (e *SM120Engine) launchOn3D(stream uintptr, k uintptr, gx, gy, gz, threads uint32, params ...unsafe.Pointer) error {
	err := cudaErr("cuLaunchKernel", e.d.launch(k, gx, gy, gz, threads, 1, 1, 0, stream, &params[0], 0))
	runtime.KeepAlive(params)
	return err
}

// Batched verification streams each spilled layer once for all proposed
// tokens. Graph capture still requires resident layers; DFlash-2 works in both
// resident and partially-resident modes via AttachDFlash2GPU.
func (e *SM120Engine) canSpeculate(opts GenerateOptions, greedy bool) bool {
	if !greedy || !e.lmOnGPU {
		return false
	}
	if opts.Drafter != nil {
		return true
	}
	return opts.SpeculateLookup
}

func (e *SM120Engine) ensureVerifyBuffers() error {
	allocLazy := func(dst *uint64, n int) error {
		if *dst != 0 {
			return nil
		}
		if err := cudaErr("lazy verify alloc", e.d.alloc(dst, uintptr(n))); err != nil {
			return err
		}
		e.gpuUsedB += int64(n)
		return nil
	}
	if err := allocLazy(&e.dBLMOut, glimmerMaxBatch*e.vocab*4); err != nil {
		return err
	}
	if err := allocLazy(&e.dVerifySplitM, glimmerMaxBatch*e.nQ*glimmerVerifySplits*4); err != nil {
		return err
	}
	if err := allocLazy(&e.dVerifySplitL, glimmerMaxBatch*e.nQ*glimmerVerifySplits*4); err != nil {
		return err
	}
	if err := allocLazy(&e.dVerifySplitO, glimmerMaxBatch*e.nQ*glimmerVerifySplits*e.headDim*4); err != nil {
		return err
	}
	if err := allocLazy(&e.dArgmaxBS1Vals, glimmerMaxBatch*glimmerVerifyArgGrid*4); err != nil {
		return err
	}
	if err := allocLazy(&e.dArgmaxBS1Idx, glimmerMaxBatch*glimmerVerifyArgGrid*4); err != nil {
		return err
	}
	e.statsMu.Lock()
	e.stats.GPUUsedMiB = float64(e.gpuUsedB) / (1024 * 1024)
	e.statsMu.Unlock()
	return nil
}

// runVerifyBatch8OnStream runs fixed B=8 Tensor Core verification into dBestIDs.
// Dummy rows b >= dVerifyState[1] never write KV cache. Safe for CUDA Graph capture!
func (e *SM120Engine) runVerifyBatch8OnStream(stream uintptr) error {
	const B = glimmerMaxBatch
	h32, q32, kv32, i32, v32 := int32(e.hidden), int32(e.qDim), int32(e.kvDim), int32(e.inter), int32(e.vocab)
	one32, zero32, b32 := int32(1), int32(0), int32(B)
	nQ32, nKV32, hd32 := int32(e.nQ), int32(e.nKV), int32(e.headDim)
	maxRoPE32 := int32(e.maxRoPEPos)
	maxSlots32, sw32 := int32(e.maxFullSlots), int32(e.slidingWindow)
	preEps := float32(e.cfg.TextConfig.RMSNormEps)
	postEps := float32(e.cfg.TextConfig.PostNormEps)
	if postEps <= 0 {
		postEps = preEps
	}
	qkScale := float32(e.cfg.TextConfig.QKScaleFactor)
	if qkScale == 0 {
		qkScale = 1.0
	}
	attnScale := float32(1.0 / math.Sqrt(float64(e.headDim)))
	var nullPtr uint64

	if err := e.launchOn(stream, e.ops.kRMSNormBatch, 1, uint32(B), 256,
		unsafe.Pointer(&e.dBX), unsafe.Pointer(&nullPtr), unsafe.Pointer(&e.dBX),
		unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&zero32), unsafe.Pointer(&zero32)); err != nil {
		return err
	}
	hBlocks := uint32((e.hidden + 15) / 16)
	iBlocks := uint32((e.inter + 15) / 16)

	for li := range e.layers {
		dl := &e.devLayers[li]
		isSlid32 := int32(0)
		if dl.isSliding {
			isSlid32 = 1
		}
		ropeT := dl.ropeTheta
		mgs, mus, mds := dl.mlpGate.scale2, dl.mlpUp.scale2, dl.mlpDown.scale2

		if err := e.launchOn(stream, e.ops.kRMSNormBatch, 1, uint32(B), 256,
			unsafe.Pointer(&e.dBX), unsafe.Pointer(&dl.inputNorm), unsafe.Pointer(&e.dBNorm),
			unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&one32), unsafe.Pointer(&one32)); err != nil {
			return err
		}
		if err := e.attentionQKVGate(stream, dl, e.dBNorm, e.dBOutQ, e.dBOutK, e.dBOutV, e.dBOutGate, q32, kv32, h32, b32); err != nil {
			return err
		}
		vSplits32 := int32(glimmerVerifySplits)
		if dl.isQ4KV {
			if err := e.launchOn(stream, e.ops.kQKNormRoPEQ4BatchDev, uint32(e.nQ+e.nKV), uint32(B), 32,
				unsafe.Pointer(&e.dBOutQ), unsafe.Pointer(&e.dBOutK), unsafe.Pointer(&e.dBOutV),
				unsafe.Pointer(&dl.kCodes), unsafe.Pointer(&dl.kScales), unsafe.Pointer(&dl.vCodes), unsafe.Pointer(&dl.vScales),
				unsafe.Pointer(&e.dRoPECosSin), unsafe.Pointer(&maxRoPE32),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&e.dVerifyState), unsafe.Pointer(&maxSlots32),
				unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&preEps)); err != nil {
				return err
			}
			if err := e.launchOn3D(stream, e.ops.kGQAVerifySplitQ4Dev, uint32(glimmerVerifySplits), uint32((e.nQ+3)/4), uint32(B), 128,
				unsafe.Pointer(&e.dBOutQ),
				unsafe.Pointer(&dl.kCodes), unsafe.Pointer(&dl.kScales), unsafe.Pointer(&dl.vCodes), unsafe.Pointer(&dl.vScales),
				unsafe.Pointer(&e.dVerifySplitM), unsafe.Pointer(&e.dVerifySplitL), unsafe.Pointer(&e.dVerifySplitO),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&e.dVerifyState), unsafe.Pointer(&vSplits32),
				unsafe.Pointer(&maxSlots32),
				unsafe.Pointer(&attnScale)); err != nil {
				return err
			}
		} else {
			if err := e.launchOn(stream, e.ops.kQKNormRoPEBatchDev, uint32(e.nQ+e.nKV), uint32(B), 32,
				unsafe.Pointer(&e.dBOutQ), unsafe.Pointer(&e.dBOutK), unsafe.Pointer(&e.dBOutV),
				unsafe.Pointer(&dl.kCache), unsafe.Pointer(&dl.vCache),
				unsafe.Pointer(&e.dRoPECosSin), unsafe.Pointer(&maxRoPE32),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&e.dVerifyState), unsafe.Pointer(&maxSlots32), unsafe.Pointer(&isSlid32), unsafe.Pointer(&sw32),
				unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&preEps)); err != nil {
				return err
			}
			if err := e.launchOn3D(stream, e.ops.kGQAVerifySplitDev, uint32(glimmerVerifySplits), uint32((e.nQ+3)/4), uint32(B), 128,
				unsafe.Pointer(&e.dBOutQ), unsafe.Pointer(&dl.kCache), unsafe.Pointer(&dl.vCache),
				unsafe.Pointer(&e.dVerifySplitM), unsafe.Pointer(&e.dVerifySplitL), unsafe.Pointer(&e.dVerifySplitO),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&e.dVerifyState), unsafe.Pointer(&vSplits32),
				unsafe.Pointer(&maxSlots32), unsafe.Pointer(&isSlid32), unsafe.Pointer(&sw32),
				unsafe.Pointer(&attnScale)); err != nil {
				return err
			}
		}
		if err := e.launchOn(stream, e.ops.kGQAVerifyMergeDev, uint32(e.nQ), uint32(B), uint32(e.headDim),
			unsafe.Pointer(&e.dVerifySplitM), unsafe.Pointer(&e.dVerifySplitL), unsafe.Pointer(&e.dVerifySplitO),
			unsafe.Pointer(&e.dBOutGate), unsafe.Pointer(&e.dBAttn),
			unsafe.Pointer(&e.dVerifyState), unsafe.Pointer(&nQ32), unsafe.Pointer(&hd32), unsafe.Pointer(&vSplits32)); err != nil {
			return err
		}
		runtime.KeepAlive(vSplits32)
		if err := e.projectAttention(stream, dl.o, e.dBAttn, e.dBOutH, h32, q32, b32); err != nil {
			return err
		}
		if err := e.launchOn(stream, e.ops.kPostAddBatch, 1, uint32(B), 256,
			unsafe.Pointer(&e.dBOutH), unsafe.Pointer(&dl.postAttnNorm), unsafe.Pointer(&e.dBX),
			unsafe.Pointer(&h32), unsafe.Pointer(&postEps)); err != nil {
			return err
		}
		if err := e.launchOn(stream, e.ops.kRMSNormBatch, 1, uint32(B), 256,
			unsafe.Pointer(&e.dBX), unsafe.Pointer(&dl.preFFNNorm), unsafe.Pointer(&e.dBNorm),
			unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&one32), unsafe.Pointer(&one32)); err != nil {
			return err
		}
		if dl.mlpTQ3 {
			if err := e.launchTQ3MLP(stream, dl, e.dBNorm, e.dBAct, e.dBOutH, B); err != nil {
				return err
			}
		} else {
			if err := e.launchOn(stream, e.kQuant, 1, uint32(B), 256,
				unsafe.Pointer(&e.dBNorm), unsafe.Pointer(&e.dBXC), unsafe.Pointer(&e.dBXS), unsafe.Pointer(&e.dBXG), unsafe.Pointer(&h32)); err != nil {
				return err
			}
			if err := e.launchOn(stream, e.kGateUp, iBlocks, 1, 128,
				unsafe.Pointer(&dl.mlpGate.codes), unsafe.Pointer(&dl.mlpGate.scales), unsafe.Pointer(&mgs),
				unsafe.Pointer(&dl.mlpUp.codes), unsafe.Pointer(&dl.mlpUp.scales), unsafe.Pointer(&mus),
				unsafe.Pointer(&e.dBXC), unsafe.Pointer(&e.dBXS), unsafe.Pointer(&e.dBXG),
				unsafe.Pointer(&e.dBAct), unsafe.Pointer(&i32), unsafe.Pointer(&h32), unsafe.Pointer(&b32)); err != nil {
				return err
			}
			if err := e.launchOn(stream, e.kQuant, 1, uint32(B), 256,
				unsafe.Pointer(&e.dBAct), unsafe.Pointer(&e.dBActC), unsafe.Pointer(&e.dBActS), unsafe.Pointer(&e.dBActG), unsafe.Pointer(&i32)); err != nil {
				return err
			}
			if err := e.launchOn(stream, e.kDown, hBlocks, 1, 128,
				unsafe.Pointer(&dl.mlpDown.codes), unsafe.Pointer(&dl.mlpDown.scales), unsafe.Pointer(&mds),
				unsafe.Pointer(&e.dBActC), unsafe.Pointer(&e.dBActS), unsafe.Pointer(&e.dBActG),
				unsafe.Pointer(&e.dBCoeff), unsafe.Pointer(&e.dBOutH),
				unsafe.Pointer(&h32), unsafe.Pointer(&i32), unsafe.Pointer(&b32), unsafe.Pointer(&one32)); err != nil {
				return err
			}
		}
		if err := e.launchOn(stream, e.ops.kPostAddBatch, 1, uint32(B), 256,
			unsafe.Pointer(&e.dBOutH), unsafe.Pointer(&dl.postFFNNorm), unsafe.Pointer(&e.dBX),
			unsafe.Pointer(&h32), unsafe.Pointer(&postEps)); err != nil {
			return err
		}
		if e.captureTaps {
			if _, ok := e.tapMap[li]; ok {
				if err := e.captureTapOnStream(stream, li, e.dBX, B); err != nil {
					return err
				}
			}
		}
		runtime.KeepAlive(mgs)
		runtime.KeepAlive(mus)
		runtime.KeepAlive(mds)
		runtime.KeepAlive(ropeT)
		runtime.KeepAlive(isSlid32)
	}
	if err := e.launchOn(stream, e.ops.kRMSNormBatch, 1, uint32(B), 256,
		unsafe.Pointer(&e.dBX), unsafe.Pointer(&e.dFinalNorm), unsafe.Pointer(&e.dBNorm),
		unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&one32), unsafe.Pointer(&zero32)); err != nil {
		return err
	}
	if err := e.projectAttention(stream, e.lmDev, e.dBNorm, e.dBLMOut, v32, h32, b32); err != nil {
		return err
	}
	argGrid32 := int32(glimmerVerifyArgGrid)
	if err := e.launchOn(stream, e.ops.kArgmaxBatchS1, uint32(glimmerVerifyArgGrid), uint32(B), 256,
		unsafe.Pointer(&e.dBLMOut), unsafe.Pointer(&v32), unsafe.Pointer(&e.dArgmaxBS1Vals), unsafe.Pointer(&e.dArgmaxBS1Idx)); err != nil {
		return err
	}
	if err := e.launchOn(stream, e.ops.kArgmaxBatchS2, 1, uint32(B), 64,
		unsafe.Pointer(&e.dArgmaxBS1Vals), unsafe.Pointer(&e.dArgmaxBS1Idx), unsafe.Pointer(&argGrid32), unsafe.Pointer(&e.dBestIDs)); err != nil {
		return err
	}
	runtime.KeepAlive(argGrid32)
	runtime.KeepAlive(h32)
	runtime.KeepAlive(q32)
	runtime.KeepAlive(kv32)
	runtime.KeepAlive(i32)
	runtime.KeepAlive(v32)
	runtime.KeepAlive(one32)
	runtime.KeepAlive(zero32)
	runtime.KeepAlive(b32)
	runtime.KeepAlive(nQ32)
	runtime.KeepAlive(nKV32)
	runtime.KeepAlive(hd32)
	runtime.KeepAlive(maxRoPE32)
	runtime.KeepAlive(maxSlots32)
	runtime.KeepAlive(sw32)
	runtime.KeepAlive(preEps)
	runtime.KeepAlive(postEps)
	runtime.KeepAlive(qkScale)
	runtime.KeepAlive(attnScale)
	runtime.KeepAlive(nullPtr)
	return nil
}

func (e *SM120Engine) invalidateVerifyGraph8Taps() {
	if e.graphVerify8Taps != 0 && e.d.hasGraphs {
		_ = e.d.graphExecDest(e.graphVerify8Taps)
	}
	e.graphVerify8Taps = 0
	e.graphVerify8TapsPtr = 0
	e.graphVerify8TapsCap = 0
	e.graphVerify8TapsIDs = nil
	e.graphVerifyTapsOff = false
}

func (e *SM120Engine) captureVerifyGraph8(label string) (uintptr, error) {
	if err := cudaErr("cuStreamBeginCapture_v2("+label+")", e.d.beginCapture(e.stream, cuStreamCaptureThread)); err != nil {
		return 0, err
	}
	stepErr := e.runVerifyBatch8OnStream(e.stream)
	var graph uintptr
	endErr := cudaErr("cuStreamEndCapture("+label+")", e.d.endCapture(e.stream, &graph))
	if stepErr != nil || endErr != nil || graph == 0 {
		if graph != 0 {
			_ = e.d.graphDestroy(graph)
		}
		if stepErr != nil {
			return 0, stepErr
		}
		return 0, endErr
	}
	var exec uintptr
	instErr := cudaErr("cuGraphInstantiateWithFlags("+label+")", e.d.graphInst(&exec, graph, 0))
	_ = e.d.graphDestroy(graph)
	if instErr != nil || exec == 0 {
		if exec != 0 {
			_ = e.d.graphExecDest(exec)
		}
		return 0, instErr
	}
	return exec, nil
}

func (e *SM120Engine) ensureVerifyGraph8() uintptr {
	if !e.d.hasGraphs || e.stream == 0 || e.cpuLayers > 0 || !e.lmOnGPU || e.dBLMOut == 0 || e.dVerifySplitO == 0 || e.dArgmaxBS1Vals == 0 {
		return 0
	}
	if e.captureTaps {
		if os.Getenv("EOS_VERIFY_GRAPH_TAPS") == "0" || e.d.dtoDAsync == nil || e.dTaps == 0 || e.tapCapRows < glimmerMaxBatch || len(e.tapIDs) == 0 {
			return 0
		}
		if e.graphVerify8Taps != 0 {
			if e.graphVerify8TapsPtr == e.dTaps && e.graphVerify8TapsCap == e.tapCapRows && slices.Equal(e.graphVerify8TapsIDs, e.tapIDs) {
				return e.graphVerify8Taps
			}
			e.invalidateVerifyGraph8Taps()
		}
		if e.graphVerifyTapsOff {
			return 0
		}
		exec, err := e.captureVerifyGraph8("verify8_taps")
		if err != nil {
			e.graphVerifyTapsOff = true
			return 0
		}
		e.graphVerify8Taps = exec
		e.graphVerify8TapsPtr = e.dTaps
		e.graphVerify8TapsCap = e.tapCapRows
		e.graphVerify8TapsIDs = append([]int(nil), e.tapIDs...)
		return exec
	}
	if e.graphVerify8 != 0 {
		return e.graphVerify8
	}
	if e.graphVerifyOff {
		return 0
	}
	exec, err := e.captureVerifyGraph8("verify8")
	if err != nil {
		e.graphVerifyOff = true
		return 0
	}
	e.graphVerify8 = exec
	return exec
}

// verifyStaged returns the accepted prefix and the next greedy token.
// The input starts with the committed anchor followed by up to seven guesses.
func (e *SM120Engine) verifyStaged(tokens []int) ([]int, error) {
	if len(tokens) < 1 || len(tokens) > glimmerMaxStagedVerify {
		return nil, fmt.Errorf("invalid staged verification batch size %d", len(tokens))
	}
	for i, tok := range tokens {
		if err := e.dequantEmbedRow(e.bxBuf[i*e.hidden:(i+1)*e.hidden], tok); err != nil {
			return nil, err
		}
	}
	if err := e.htoDStream(0, e.dBX, unsafe.Pointer(&e.bxBuf[0]), uintptr(len(tokens)*e.hidden*4)); err != nil {
		return nil, err
	}
	if err := e.runStagedRows(e.dBX, len(tokens)); err != nil {
		return nil, err
	}
	if e.dflashGPU != nil && e.captureTaps && os.Getenv("EOS_PRESTAGE_FC") != "0" {
		_ = e.dflashGPU.PrestageFCAsync()
	}
	if len(tokens) >= 2 && e.lmOnGPU {
		_ = e.ensureVerifyBuffers()
		if e.dBLMOut != 0 && e.dArgmaxBS1Vals != 0 && e.dArgmaxBS1Idx != 0 {
			h32, v32, one32, zero32 := int32(e.hidden), int32(e.vocab), int32(1), int32(0)
			preEps := float32(e.cfg.TextConfig.RMSNormEps)
			argGrid32 := int32(glimmerVerifyArgGrid)
			out := make([]int, 0, len(tokens))
			for start := 0; start < len(tokens); start += glimmerMaxBatch {
				chunk := min(glimmerMaxBatch, len(tokens)-start)
				b32 := int32(chunk)
				srcX := e.dBX + uint64(start*e.hidden*4)
				if err := e.launch(e.ops.kRMSNormBatch, 1, uint32(chunk), 256,
					unsafe.Pointer(&srcX), unsafe.Pointer(&e.dFinalNorm), unsafe.Pointer(&e.dBNorm),
					unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&one32), unsafe.Pointer(&zero32)); err != nil {
					return nil, err
				}
				if err := e.projectAttention(0, e.lmDev, e.dBNorm, e.dBLMOut, v32, h32, b32); err != nil {
					return nil, err
				}
				if err := e.launch(e.ops.kArgmaxBatchS1, uint32(glimmerVerifyArgGrid), uint32(chunk), 256,
					unsafe.Pointer(&e.dBLMOut), unsafe.Pointer(&v32), unsafe.Pointer(&e.dArgmaxBS1Vals), unsafe.Pointer(&e.dArgmaxBS1Idx)); err != nil {
					return nil, err
				}
				if err := e.launch(e.ops.kArgmaxBatchS2, 1, uint32(chunk), 64,
					unsafe.Pointer(&e.dArgmaxBS1Vals), unsafe.Pointer(&e.dArgmaxBS1Idx), unsafe.Pointer(&argGrid32), unsafe.Pointer(&e.dBestIDs)); err != nil {
					return nil, err
				}
				if err := cudaErr("download bestIDs", e.d.dtoH(unsafe.Pointer(&e.bestIDBuf[0]), e.dBestIDs, uintptr(chunk*4))); err != nil {
					return nil, err
				}
				runtime.KeepAlive(b32)
				runtime.KeepAlive(srcX)
				rejected := false
				for i := 0; i < chunk; i++ {
					id := int(e.bestIDBuf[i])
					out = append(out, id)
					gi := start + i
					if gi+1 < len(tokens) && id != tokens[gi+1] {
						rejected = true
						break
					}
				}
				if rejected {
					break
				}
			}
			runtime.KeepAlive(h32)
			runtime.KeepAlive(v32)
			runtime.KeepAlive(one32)
			runtime.KeepAlive(zero32)
			runtime.KeepAlive(preEps)
			runtime.KeepAlive(argGrid32)
			return out, nil
		}
	}
	// Stop projecting after the first rejection. The caller commits only
	// the accepted prefix and the new greedy winner.
	out := make([]int, 0, len(tokens))
	for i := range tokens {
		id, err := e.runLMHeadFromRow(e.dBX+uint64(i*e.hidden*4), true, false)
		if err != nil {
			return nil, err
		}
		out = append(out, id)
		if i+1 < len(tokens) && id != tokens[i+1] {
			break
		}
	}
	return out, nil
}

// runVerifyBatchGPU predicts through the first mismatch or the whole batch.
func (e *SM120Engine) runVerifyBatchGPU(tokens []int) ([]int, error) {
	if e.cpuLayers > 0 {
		return e.verifyStaged(tokens)
	}
	B := len(tokens)
	if err := e.ensureVerifyBuffers(); err != nil {
		return nil, err
	}
	if g := e.ensureVerifyGraph8(); g != 0 {
		for b, tok := range tokens {
			if err := e.dequantEmbedRow(e.bxBuf[b*e.hidden:(b+1)*e.hidden], tok); err != nil {
				return nil, err
			}
		}
		e.verifyStateBuf[0] = int32(e.seqLen)
		e.verifyStateBuf[1] = int32(B)
		if err := e.htoDStream(e.stream, e.dBX, unsafe.Pointer(&e.bxBuf[0]), uintptr(B*e.hidden*4)); err != nil {
			return nil, err
		}
		if err := e.htoDStream(e.stream, e.dVerifyState, unsafe.Pointer(&e.verifyStateBuf[0]), 8); err != nil {
			return nil, err
		}
		if err := cudaErr("cuGraphLaunch(verify8)", e.d.graphLaunch(g, e.stream)); err != nil {
			return nil, err
		}
		if e.dflashGPU != nil && e.captureTaps && os.Getenv("EOS_PRESTAGE_FC") != "0" {
			_ = e.dflashGPU.PrestageFCAsync()
		}
		if err := e.dtoHStream(e.stream, unsafe.Pointer(&e.bestIDBuf[0]), e.dBestIDs, uintptr(B*4)); err != nil {
			return nil, err
		}
		out := make([]int, B)
		for i := 0; i < B; i++ {
			out[i] = int(e.bestIDBuf[i])
		}
		return out, nil
	}
	if err := e.runBatchLayersGPU(tokens); err != nil {
		return nil, err
	}
	if e.dflashGPU != nil && e.captureTaps && os.Getenv("EOS_PRESTAGE_FC") != "0" {
		_ = e.dflashGPU.PrestageFCAsync()
	}
	h32, v32, b32, one32, zero32 := int32(e.hidden), int32(e.vocab), int32(B), int32(1), int32(0)
	preEps := float32(e.cfg.TextConfig.RMSNormEps)
	if err := e.launch(e.ops.kRMSNormBatch, 1, uint32(B), 256,
		unsafe.Pointer(&e.dBX), unsafe.Pointer(&e.dFinalNorm), unsafe.Pointer(&e.dBNorm),
		unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&one32), unsafe.Pointer(&zero32)); err != nil {
		return nil, err
	}
	if err := e.projectAttention(0, e.lmDev, e.dBNorm, e.dBLMOut, v32, h32, b32); err != nil {
		return nil, err
	}
	if err := e.launch(e.ops.kArgmaxBatch, 1, uint32(B), 256,
		unsafe.Pointer(&e.dBLMOut), unsafe.Pointer(&v32), unsafe.Pointer(&e.dBestIDs)); err != nil {
		return nil, err
	}
	if err := cudaErr("download bestIDs", e.d.dtoH(unsafe.Pointer(&e.bestIDBuf[0]), e.dBestIDs, uintptr(B*4))); err != nil {
		return nil, err
	}
	runtime.KeepAlive(h32)
	runtime.KeepAlive(v32)
	runtime.KeepAlive(b32)
	runtime.KeepAlive(one32)
	runtime.KeepAlive(zero32)
	runtime.KeepAlive(preEps)
	out := make([]int, B)
	for i := 0; i < B; i++ {
		out[i] = int(e.bestIDBuf[i])
	}
	return out, nil
}

// runLMHeadGPU runs finalNorm + lm_head (assuming dNorm already populated when
// using the fused decode path, or computing finalNorm when normReady=false).
func (e *SM120Engine) runLMHeadGPU(greedy bool, normReady bool) (int, error) {
	return e.runLMHeadFromRow(e.dX, greedy, normReady)
}

func (e *SM120Engine) runLMHeadFromRow(x uint64, greedy, normReady bool) (int, error) {
	h32, one32, zero32 := int32(e.hidden), int32(1), int32(0)
	preEps := float32(e.cfg.TextConfig.RMSNormEps)
	outMult := float32(e.cfg.TextConfig.OutputMultiplier)
	if outMult == 0 {
		outMult = 1.0
	}
	softcap := float32(e.cfg.TextConfig.FinalLogitSoftcapping)

	if !normReady {
		if err := e.launch(e.ops.kRMSNorm, 1, 1, 256,
			unsafe.Pointer(&x), unsafe.Pointer(&e.dFinalNorm), unsafe.Pointer(&e.dNorm),
			unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&one32), unsafe.Pointer(&zero32)); err != nil {
			return 0, err
		}
	}
	if e.lmOnGPU {
		if err := e.launchLMHeadFromNorm(0, greedy); err != nil {
			return 0, err
		}
		if greedy {
			if err := cudaErr("download argmax", e.d.dtoH(unsafe.Pointer(&e.bestIDBuf[0]), e.dBestID, 4)); err != nil {
				return 0, err
			}
			return int(e.bestIDBuf[0]), nil
		}
		if err := cudaErr("download lm logits", e.d.dtoH(unsafe.Pointer(&e.logitsBuf[0]), e.dLMOut, uintptr(e.vocab*4))); err != nil {
			return 0, err
		}
	} else {
		lms := e.lmHost.scale2
		for rowStart := 0; rowStart < e.vocab; rowStart += e.lmChunkRows {
			rows := e.lmChunkRows
			if rowStart+rows > e.vocab {
				rows = e.vocab - rowStart
			}
			cOff := rowStart * (e.hidden / 2)
			sOff := rowStart * (e.hidden / 16)
			if err := cudaErr("stage lm codes", e.d.htoD(e.dStageC, unsafe.Pointer(&e.lmHost.codes[cOff]), uintptr(rows*(e.hidden/2)))); err != nil {
				return 0, err
			}
			if err := cudaErr("stage lm scales", e.d.htoD(e.dStageS, unsafe.Pointer(&e.lmHost.scales[sOff]), uintptr(rows*(e.hidden/16)))); err != nil {
				return 0, err
			}
			r32 := int32(rows)
			if err := e.launch(e.ops.kGEMV, uint32((rows+3)/4), 1, 128,
				unsafe.Pointer(&e.dStageC), unsafe.Pointer(&e.dStageS), unsafe.Pointer(&lms),
				unsafe.Pointer(&e.dNorm), unsafe.Pointer(&e.dLMOut), unsafe.Pointer(&r32), unsafe.Pointer(&h32)); err != nil {
				return 0, err
			}
			if err := cudaErr("download lm logits", e.d.dtoH(unsafe.Pointer(&e.logitsBuf[rowStart]), e.dLMOut, uintptr(rows*4))); err != nil {
				return 0, err
			}
			runtime.KeepAlive(r32)
		}
		runtime.KeepAlive(lms)
	}

	best := 0
	bestV := float32(-1e30)
	for i := range e.logitsBuf {
		v := float64(e.logitsBuf[i]) * float64(outMult)
		if softcap > 0 {
			v = float64(softcap) * math.Tanh(v/float64(softcap))
		}
		fv := float32(v)
		e.logitsBuf[i] = fv
		if fv > bestV {
			bestV = fv
			best = i
		}
	}
	return best, nil
}

// stepTokenWithGraph executes embed upload + single cuGraphLaunch (or eager fallback)
// + compact 4-byte greedy download (or logits download).
func (e *SM120Engine) stepTokenWithGraph(tokenID int, greedy bool) (int, error) {
	graph := e.ensureDecodeGraph(greedy)
	if graph == 0 {
		if err := e.runLayersGPU(tokenID); err != nil {
			return 0, err
		}
		return e.runLMHeadGPU(greedy, e.cpuLayers == 0 && e.lmOnGPU)
	}
	if err := e.dequantEmbedRow(e.xBuf, tokenID); err != nil {
		return 0, err
	}
	e.stateBuf[0] = int32(e.seqLen)
	e.stateBuf[1] = int32(e.seqLen + 1)
	if err := e.htoDStream(e.stream, e.dX, unsafe.Pointer(&e.xBuf[0]), uintptr(e.hidden*4)); err != nil {
		return 0, err
	}
	if err := e.htoDStream(e.stream, e.dState, unsafe.Pointer(&e.stateBuf[0]), 8); err != nil {
		return 0, err
	}
	if err := cudaErr("cuGraphLaunch", e.d.graphLaunch(graph, e.stream)); err != nil {
		return 0, err
	}
	e.seqLen++
	if greedy {
		if err := e.dtoHStream(e.stream, unsafe.Pointer(&e.bestIDBuf[0]), e.dBestID, 4); err != nil {
			return 0, err
		}
		return int(e.bestIDBuf[0]), nil
	}
	if err := e.dtoHStream(e.stream, unsafe.Pointer(&e.logitsBuf[0]), e.dLMOut, uintptr(e.vocab*4)); err != nil {
		return 0, err
	}
	outMult := float32(e.cfg.TextConfig.OutputMultiplier)
	if outMult == 0 {
		outMult = 1.0
	}
	softcap := float32(e.cfg.TextConfig.FinalLogitSoftcapping)
	best := 0
	bestV := float32(-1e30)
	for i := range e.logitsBuf {
		v := float64(e.logitsBuf[i]) * float64(outMult)
		if softcap > 0 {
			v = float64(softcap) * math.Tanh(v/float64(softcap))
		}
		fv := float32(v)
		e.logitsBuf[i] = fv
		if fv > bestV {
			bestV = fv
			best = i
		}
	}
	return best, nil
}

// ForwardToken runs one token through all 52 layers on GPU and returns softcapped logits.
func (e *SM120Engine) ForwardToken(tokenID int) ([]float32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return nil, fmt.Errorf("SM120Engine is closed")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := cudaErr("cuCtxPushCurrent", e.d.push(e.ctx)); err != nil {
		return nil, err
	}
	defer func() { var p uintptr; _ = e.d.pop(&p) }()

	if _, err := e.stepTokenWithGraph(tokenID, false); err != nil {
		return nil, err
	}
	return e.logitsBuf, nil
}

// ForwardTokenGreedy runs one token 100% on GPU and downloads ONLY 4 bytes (argmax token ID).
func (e *SM120Engine) ForwardTokenGreedy(tokenID int) (int, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return 0, fmt.Errorf("SM120Engine is closed")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := cudaErr("cuCtxPushCurrent", e.d.push(e.ctx)); err != nil {
		return 0, err
	}
	defer func() { var p uintptr; _ = e.d.pop(&p) }()

	return e.stepTokenWithGraph(tokenID, true)
}

func sampleToken(logits []float32, temp, topP float64, rng *rand.Rand) int {
	if temp <= 0 {
		best := 0
		for i := 1; i < len(logits); i++ {
			if logits[i] > logits[best] {
				best = i
			}
		}
		return best
	}
	type cand struct {
		id int
		p  float64
	}
	maxL := math.Inf(-1)
	for _, v := range logits {
		if float64(v) > maxL {
			maxL = float64(v)
		}
	}
	cands := make([]cand, len(logits))
	sum := 0.0
	for i, v := range logits {
		p := math.Exp((float64(v) - maxL) / temp)
		cands[i] = cand{id: i, p: p}
		sum += p
	}
	sort.Slice(cands, func(i, j int) bool { return cands[i].p > cands[j].p })
	cutoff := sum * topP
	if topP <= 0 || topP > 1 {
		cutoff = sum
	}
	acc := 0.0
	keep := 0
	for i := range cands {
		acc += cands[i].p
		keep = i + 1
		if acc >= cutoff {
			break
		}
	}
	r := rng.Float64() * acc
	cur := 0.0
	for i := 0; i < keep; i++ {
		cur += cands[i].p
		if cur >= r {
			return cands[i].id
		}
	}
	return cands[0].id
}

func (e *SM120Engine) Generate(promptIDs []int, opts GenerateOptions) ([]int, GenerateStats, error) {
	if len(promptIDs) == 0 {
		return nil, e.Stats(), fmt.Errorf("promptIDs is empty")
	}
	maxTok := opts.MaxTokens
	if maxTok <= 0 {
		maxTok = 32
	}
	stopSet := map[int]bool{
		e.cfg.TextConfig.EOSTokenID: true,
		200001:                      true,
		200008:                      true,
	}
	for _, id := range opts.StopIDs {
		stopSet[id] = true
	}
	greedy := opts.Temperature <= 0 && opts.Constraint == nil
	rng := rand.New(rand.NewSource(42))
	var prefixCached int
	var reusedDFlash bool
	useDFlash := opts.Drafter != nil && greedy && e.dflashGPU != nil && e.lmOnGPU && maxTok >= 3 && len(promptIDs)+2 <= e.slidingWindow
	if opts.ReusePrefix && (opts.Drafter == nil || e.dflashGPU != nil) && len(opts.EmbeddingOverrides) == 0 {
		e.mu.Lock()
		if len(e.lastSeqTokens) > 0 && e.lastKVLen > 0 {
			limit := len(promptIDs) - 1
			if len(e.lastSeqTokens) < limit {
				limit = len(e.lastSeqTokens)
			}
			lcp := 0
			for lcp < limit && promptIDs[lcp] == e.lastSeqTokens[lcp] {
				lcp++
			}
			var dflashLen, dflashWin int
			if useDFlash {
				dflashLen = e.dflashGPU.ContextLen()
				dflashWin = e.dflashGPU.ContextWindow()
			}
			if reused, ok := ComputeLongPrefixReuse(e.lastKVLen, e.slidingWindow, e.slidingWindow, e.maxFullSlots, lcp, dflashLen, dflashWin, useDFlash); ok {
				prefixCached = reused
				e.seqLen = reused
				reusedDFlash = useDFlash
			} else {
				e.seqLen = 0
			}
			e.mu.Unlock()
		} else {
			e.seqLen = 0
			e.lastKVLen = 0
			e.lastSeqTokens = nil
			e.profAttnNS = 0
			e.profFFNNS = 0
			e.profLMNS = 0
			e.profToks = 0
			e.mu.Unlock()
		}
	} else {
		e.Reset()
	}

	e.mu.Lock()
	runtime.LockOSThread()
	if err := cudaErr("cuCtxPushCurrent", e.d.push(e.ctx)); err != nil {
		runtime.UnlockOSThread()
		e.mu.Unlock()
		return nil, e.Stats(), err
	}
	unlock := func() {
		if e.dflashGPU != nil {
			_ = e.dflashGPU.SyncPrestage()
		}
		e.captureTaps = false
		var p uintptr
		_ = e.d.pop(&p)
		runtime.UnlockOSThread()
		e.mu.Unlock()
	}

	// Wire optional DFlash-2 target layer taps before prefill/decode.
	dflashWindow := 2048
	if realDF, ok := opts.Drafter.(*RealDFlash2Drafter); ok && realDF != nil {
		dflashWindow = realDF.Config.EffectiveSlidingWindow()
	}
	if opts.Drafter != nil && greedy && e.lmOnGPU && maxTok >= 3 && (e.dflashGPU == nil || len(promptIDs)+2 <= e.slidingWindow) {
		ids := opts.Drafter.TargetLayerIDs()
		e.captureTaps = len(ids) > 0
		tapCap := glimmerMaxStagedVerify
		if e.captureTaps && len(promptIDs) > glimmerMaxStagedVerify && e.prefillMaxB > glimmerMaxStagedVerify {
			tapCap = min(e.prefillMaxB, 128)
		}
		if terr := e.ensureTapsCap(ids, tapCap); terr != nil {
			unlock()
			return nil, e.Stats(), terr
		}
		if reusedDFlash {
			e.truncateDFlashContext(prefixCached)
		} else {
			e.resetDFlashContext(opts.Drafter)
		}
	}
	ctxStartPos := max(0, len(promptIDs)-dflashWindow)
	if reusedDFlash {
		ctxStartPos = prefixCached
	}

	// Batched prefill: uses lazy B=64/128 Tensor Core tile arena for prompts > 8 tokens,
	// falling back cleanly to B<=8 for tail chunks and splicing any EmbeddingOverrides.
	tPrefill := time.Now()
	var nextTok int
	var err error
	maxPrefillB := glimmerMaxBatch
	if len(promptIDs) > glimmerMaxBatch && e.prefillMaxB > glimmerMaxBatch {
		if pB := e.ensurePrefillBuffers(); pB > glimmerMaxBatch {
			maxPrefillB = pB
		}
	}
	off := prefixCached
	for off < len(promptIDs) {
		if opts.Cancel != nil {
			select {
			case <-opts.Cancel:
				unlock()
				return nil, e.Stats(), nil
			default:
			}
		}
		rem := len(promptIDs) - off
		isLast := rem <= maxPrefillB
		batchLen := rem
		if batchLen > maxPrefillB {
			batchLen = maxPrefillB
		}
		if batchLen == 1 {
			if ov, ok := opts.EmbeddingOverrides[off]; ok && len(ov) == e.hidden {
				err = e.runBatchLayersGPUWithOverrides(promptIDs[off:off+1], e.seqLen, opts.EmbeddingOverrides, off)
				if err == nil {
					e.seqLen++
					if isLast {
						if derr := cudaErr("copy last hidden", e.d.dtoD(e.dX, e.dBX, uintptr(e.hidden*4))); derr != nil {
							err = derr
						} else {
							nextTok, err = e.runLMHeadGPU(greedy, false)
						}
					}
				}
			} else if isLast {
				nextTok, err = e.stepTokenWithGraph(promptIDs[off], greedy)
			} else {
				err = e.runLayersGPU(promptIDs[off])
			}
			if err != nil {
				unlock()
				return nil, e.Stats(), err
			}
			if e.captureTaps && off >= ctxStartPos {
				var rerr error
				if e.dflashGPU != nil {
					rerr = e.ingestDFlashContextDevice(0, 1)
				} else {
					rows, err2 := e.readTapRowsHost(0, 1)
					if err2 != nil {
						rerr = err2
					} else {
						rerr = e.ingestDFlashContext(opts.Drafter, rows)
					}
				}
				if rerr != nil {
					unlock()
					return nil, e.Stats(), rerr
				}
			}
			off++
			continue
		}
		var lastHiddenDev uint64
		if batchLen > glimmerMaxBatch && e.prefillAllocB >= batchLen {
			if err := e.runPrefillBatchGPU(promptIDs[off:off+batchLen], e.seqLen, opts.EmbeddingOverrides, off); err != nil {
				unlock()
				return nil, e.Stats(), err
			}
			lastHiddenDev = e.dPX + uint64((batchLen-1)*e.hidden*4)
		} else {
			if batchLen > glimmerMaxBatch {
				batchLen = glimmerMaxBatch
				isLast = rem <= batchLen
			}
			if err := e.runBatchLayersGPUWithOverrides(promptIDs[off:off+batchLen], e.seqLen, opts.EmbeddingOverrides, off); err != nil {
				unlock()
				return nil, e.Stats(), err
			}
			lastHiddenDev = e.dBX + uint64((batchLen-1)*e.hidden*4)
		}
		if e.captureTaps && off+batchLen > ctxStartPos {
			startInTile := max(0, ctxStartPos-off)
			nIngest := batchLen - startInTile
			var rerr error
			if e.dflashGPU != nil && e.dflashGPU.mode != "staged" {
				rerr = e.ingestDFlashContextDevice(startInTile, nIngest)
			} else {
				rows, err2 := e.readTapRowsHost(startInTile, nIngest)
				if err2 != nil {
					rerr = err2
				} else {
					rerr = e.ingestDFlashContext(opts.Drafter, rows)
				}
			}
			if rerr != nil {
				unlock()
				return nil, e.Stats(), rerr
			}
		}
		e.seqLen += batchLen
		if isLast {
			if e.d.hasDtoD {
				if err := cudaErr("cuMemcpyDtoD_v2", e.d.dtoD(e.dX, lastHiddenDev, uintptr(e.hidden*4))); err != nil {
					unlock()
					return nil, e.Stats(), err
				}
			} else {
				if err := cudaErr("download last hidden", e.d.dtoH(unsafe.Pointer(&e.xBuf[0]), lastHiddenDev, uintptr(e.hidden*4))); err != nil {
					unlock()
					return nil, e.Stats(), err
				}
				if err := cudaErr("upload last hidden", e.d.htoD(e.dX, unsafe.Pointer(&e.xBuf[0]), uintptr(e.hidden*4))); err != nil {
					unlock()
					return nil, e.Stats(), err
				}
			}
			nextTok, err = e.runLMHeadGPU(greedy, false)
			if err != nil {
				unlock()
				return nil, e.Stats(), err
			}
		}
		off += batchLen
	}
	if opts.Constraint != nil {
		tok, _, cerr := opts.Constraint.Pick(e.logitsBuf)
		if cerr != nil {
			unlock()
			return nil, e.Stats(), cerr
		}
		nextTok = tok
	} else if !greedy {
		nextTok = sampleToken(e.logitsBuf, opts.Temperature, opts.TopP, rng)
	}
	prefillDur := time.Since(tPrefill)

	// History tracks the prompt and committed tokens for prompt lookup.
	history := make([]int, len(promptIDs), len(promptIDs)+maxTok)
	copy(history, promptIDs)
	gen := make([]int, 0, maxTok)

	var specRounds, specProposed, specAccepted, specCommitted int
	canSpec := e.canSpeculate(opts, greedy)
	// Fall back to ordinary greedy decode if the optional workspace does not fit.
	if canSpec && e.cpuLayers == 0 {
		if verr := e.ensureVerifyBuffers(); verr != nil {
			canSpec = false
		} else {
			_ = e.ensureVerifyGraph8()
		}
	}

	tDecode := time.Now()
	emit := func(tok int) bool {
		gen = append(gen, tok)
		history = append(history, tok)
		if opts.OnToken != nil {
			opts.OnToken(tok)
		}
		return stopSet[tok] || (opts.Constraint != nil && opts.Constraint.Complete())
	}

	pendingNewTaps := 0
	if emit(nextTok) {
		// Stop token emitted on first decode token.
	} else {
		var adaptCtrl *adaptiveDraftController
		if opts.Drafter != nil && e.cpuLayers > 0 {
			adaptCtrl = newAdaptiveDraftController(glimmerMaxStagedVerify - 1)
		}
		for len(gen) < maxTok {
			if opts.Cancel != nil {
				select {
				case <-opts.Cancel:
					goto doneGen
				default:
				}
			}
			rem := maxTok - len(gen)
			// Safe sliding-window check: never let speculative KV writes overwrite live ring entries!
			verifyCap := glimmerMaxBatch
			if opts.Drafter != nil && e.cpuLayers > 0 {
				verifyCap = glimmerMaxStagedVerify
			}
			if canSpec && rem >= 2 && e.seqLen+verifyCap <= e.slidingWindow && e.seqLen+verifyCap <= e.maxFullSlots {
				maxDraft := verifyCap - 1
				if adaptCtrl != nil {
					maxDraft = min(maxDraft, adaptCtrl.NextMaxDraft())
				}
				if e.cpuLayers > 0 && opts.Drafter == nil {
					// Limit wasted compute on cold lookups. Long matches
					// earn longer drafts within the same generation.
					maxDraft = min(maxDraft, 2+specAccepted/max(1, specRounds))
				}
				if rem-1 < maxDraft {
					maxDraft = rem - 1
				}
				var draft []int
				if opts.Drafter != nil {
					if pl := lookupDraft(history, maxDraft); len(pl) >= 4 {
						if e.captureTaps && pendingNewTaps > 0 {
							if e.dflashGPU != nil && e.dflashGPU.mode != "staged" && pendingNewTaps <= e.dflashGPU.maxIngest {
								if ierr := e.ingestDFlashContextDevice(0, pendingNewTaps); ierr != nil {
									unlock()
									return gen, e.Stats(), ierr
								}
							} else {
								rows, terr := e.readTapRowsHost(0, pendingNewTaps)
								if terr != nil {
									unlock()
									return gen, e.Stats(), terr
								}
								if ierr := e.ingestDFlashContext(opts.Drafter, rows); ierr != nil {
									unlock()
									return gen, e.Stats(), ierr
								}
							}
							pendingNewTaps = 0
						}
						draft = pl
					} else if err := e.dequantEmbedRow(e.xBuf, nextTok); err == nil {
						if e.dflashGPU != nil && pendingNewTaps <= e.dflashGPU.maxIngest {
							draft, err = e.proposeDFlashDevice(opts.Drafter, 0, pendingNewTaps, history, maxDraft)
						} else {
							var newTaps [][][]float32
							if pendingNewTaps > 0 {
								var terr error
								newTaps, terr = e.readTapRowsHost(0, pendingNewTaps)
								if terr != nil {
									unlock()
									return gen, e.Stats(), terr
								}
							}
							draft, err = e.proposeDFlash(opts.Drafter, newTaps, history, maxDraft)
						}
						if err != nil {
							unlock()
							return gen, e.Stats(), err
						}
						pendingNewTaps = 0
					}
				} else {
					draft = lookupDraft(history, maxDraft)
				}
				if len(draft) >= 1 {
					if len(draft) > maxDraft {
						draft = draft[:maxDraft]
					}
					basePos := e.seqLen
					batch := make([]int, 1+len(draft))
					batch[0] = nextTok
					copy(batch[1:], draft)
					preds, verr := e.runVerifyBatchGPU(batch)
					if verr != nil {
						unlock()
						return gen, e.Stats(), verr
					}
					specRounds++
					specProposed += len(draft)
					accepted := 0
					stopped := false
					for k := 0; k < len(draft); k++ {
						if preds[k] == draft[k] {
							accepted++
							nextTok = draft[k]
							if emit(nextTok) {
								stopped = true
								break
							}
						} else {
							nextTok = preds[k]
							if emit(nextTok) {
								stopped = true
							}
							break
						}
					}
					if !stopped && accepted == len(draft) {
						nextTok = preds[len(draft)]
						if emit(nextTok) {
							stopped = true
						}
					}
					truncateDraft(opts.Drafter, len(draft), accepted)
					if adaptCtrl != nil {
						adaptCtrl.Observe(len(draft), accepted)
					}
					specAccepted += accepted
					committed := accepted + 1
					specCommitted += committed
					e.seqLen = basePos + committed
					e.tapRow = committed - 1
					pendingNewTaps = committed
					if stopColdDraft(opts.Drafter, specRounds, specAccepted) {
						canSpec = false
						e.captureTaps = false
					}
					if stopped {
						break
					}
					continue
				}
			}

			nextTok, err = e.stepTokenWithGraph(nextTok, greedy)
			if err != nil {
				unlock()
				return gen, e.Stats(), err
			}
			if e.captureTaps {
				pendingNewTaps = 1
			}
			if opts.Constraint != nil {
				tok, _, cerr := opts.Constraint.Pick(e.logitsBuf)
				if cerr != nil {
					unlock()
					return gen, e.Stats(), cerr
				}
				nextTok = tok
			} else if !greedy {
				nextTok = sampleToken(e.logitsBuf, opts.Temperature, opts.TopP, rng)
			}
			if emit(nextTok) {
				break
			}
		}
	}
doneGen:
	decodeDur := time.Since(tDecode)
	e.lastSeqTokens = append(e.lastSeqTokens[:0], history...)
	e.lastKVLen = e.seqLen
	if e.captureTaps && pendingNewTaps > 0 && e.dflashGPU != nil && e.dflashGPU.ContextLen()+pendingNewTaps == e.seqLen {
		if e.dflashGPU.mode != "staged" {
			_ = e.ingestDFlashContextDevice(0, pendingNewTaps)
		} else if rows, err2 := e.readTapRowsHost(0, pendingNewTaps); err2 == nil {
			_ = e.ingestDFlashContext(opts.Drafter, rows)
		}
	}
	unlock()

	st := e.Stats()
	st.PromptTokens = len(promptIDs)
	st.PrefixCachedTokens = prefixCached
	st.GeneratedTokens = len(gen)
	st.PrefillMS = float64(prefillDur) / float64(time.Millisecond)
	if prefillDur > 0 {
		st.PrefillTokPerSec = float64(len(promptIDs)) / prefillDur.Seconds()
	}
	// Prefill has already produced the first output token.
	if decodeDur > 0 && len(gen) > 1 {
		st.DecodeMS = float64(decodeDur) / float64(time.Millisecond)
		st.DecodeTokPerSec = float64(len(gen)-1) / decodeDur.Seconds()
	}
	st.SpecRounds = specRounds
	st.SpecProposed = specProposed
	st.SpecAccepted = specAccepted
	if specRounds > 0 {
		st.MeanCommitsPerRound = float64(specCommitted) / float64(specRounds)
	}
	return gen, st, nil
}

func (e *SM120Engine) Close() error {
	if e == nil {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return nil
	}
	e.closed = true
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if e.ctx != 0 {
		_ = e.d.push(e.ctx)
	}
	if e.graphGreedy != 0 && e.d.hasGraphs {
		_ = e.d.graphExecDest(e.graphGreedy)
		e.graphGreedy = 0
	}
	if e.graphLogits != 0 && e.d.hasGraphs {
		_ = e.d.graphExecDest(e.graphLogits)
		e.graphLogits = 0
	}
	if e.graphVerify8 != 0 && e.d.hasGraphs {
		_ = e.d.graphExecDest(e.graphVerify8)
		e.graphVerify8 = 0
	}
	e.invalidateVerifyGraph8Taps()
	if e.stream != 0 && e.d.hasGraphs {
		_ = e.d.streamDestroy(e.stream)
		e.stream = 0
	}
	for _, p := range []unsafe.Pointer{e.xBufPin, e.bxBufPin, e.stateBufPin, e.verifyStateBufPin, e.bestIDBufPin} {
		if p != nil && e.d.hasPinned {
			_ = e.d.hostFree(p)
		}
	}
	e.xBufPin, e.bxBufPin, e.stateBufPin, e.verifyStateBufPin, e.bestIDBufPin = nil, nil, nil, nil, nil

	freeMat := func(m devNVFP4) {
		if m.codes != 0 {
			_ = e.d.free(m.codes)
		}
		if m.scales != 0 {
			_ = e.d.free(m.scales)
		}
	}
	for _, dl := range e.devLayers {
		for _, p := range []uint64{dl.inputNorm, dl.postAttnNorm, dl.preFFNNorm, dl.postFFNNorm, dl.kCache, dl.vCache, dl.kCodes, dl.kScales, dl.vCodes, dl.vScales} {
			if p != 0 {
				_ = e.d.free(p)
			}
		}
		if dl.onGPU {
			freeMat(dl.q)
			freeMat(dl.k)
			freeMat(dl.v)
			freeMat(dl.gate)
			freeMat(dl.o)
			if dl.mlpTQ3 {
				for _, m := range []devTQ3Matrix{dl.tq3Gate, dl.tq3Up, dl.tq3Down} {
					if m.codes != 0 {
						_ = e.d.free(m.codes)
					}
					if m.scales != 0 {
						_ = e.d.free(m.scales)
					}
				}
			} else {
				freeMat(dl.mlpGate)
				freeMat(dl.mlpUp)
				freeMat(dl.mlpDown)
			}
		}
	}
	if e.tq3Ops != nil && e.tq3Ops.mod != 0 {
		_ = e.d.unload(e.tq3Ops.mod)
		e.tq3Ops = nil
	}
	if e.dflashGPU != nil {
		e.dflashGPU.Close()
		e.dflashGPU = nil
	}
	e.spillPipe.destroy(&e.d)
	e.spillBaseAlt = 0
	e.releaseSpill()
	if e.lmOnGPU {
		freeMat(e.lmDev)
	}
	for _, ptr := range []uint64{
		e.dFinalNorm, e.dStageC, e.dStageS, e.dLMOut, e.dBLMOut,
		e.dVerifySplitM, e.dVerifySplitL, e.dVerifySplitO, e.dArgmaxBS1Vals, e.dArgmaxBS1Idx,
		e.dX, e.dNorm, e.dOutH, e.dOutQ, e.dOutK, e.dOutV, e.dOutGate, e.dAttn, e.dAct, e.dCoeff,
		e.dXC, e.dXS, e.dXG, e.dActC, e.dActS, e.dActG,
		e.dBestID, e.dBestVal, e.dState, e.dVerifyState, e.dArgmaxVals, e.dArgmaxIdx, e.dBestIDs,
		e.dRoPECosSin, e.dSplitM, e.dSplitL, e.dSplitO,
		e.dBX, e.dBNorm, e.dBOutH, e.dBOutQ, e.dBOutK, e.dBOutV, e.dBOutGate, e.dBAttn, e.dBAct, e.dBCoeff,
		e.dBXC, e.dBXS, e.dBXG, e.dBActC, e.dBActS, e.dBActG,
		e.dPX, e.dPNorm, e.dPOutH, e.dPOutQ, e.dPOutK, e.dPOutV, e.dPOutGate, e.dPAttn, e.dPAct, e.dPCoeff,
		e.dPXC, e.dPXS, e.dPXG, e.dPActC, e.dPActS, e.dPActG,
		e.dTaps, e.dSlotMeta,
	} {
		if ptr != 0 {
			_ = e.d.free(ptr)
		}
	}
	for _, p := range e.slotSlideK {
		if p != 0 {
			_ = e.d.free(p)
		}
	}
	for _, p := range e.slotSlideV {
		if p != 0 {
			_ = e.d.free(p)
		}
	}
	if e.prefixGraph != nil {
		e.prefixGraph.Close()
		e.prefixGraph = nil
	}
	e.verifyB16.Close(e.d)
	e.fa2Ops.close(e.d)
	e.bk128Ops.close(e.d)
	e.b64Ops.close(e.d)
	e.ops.close(e.d)
	if e.module != 0 {
		_ = e.d.unload(e.module)
	}
	if e.ctx != 0 {
		var p uintptr
		_ = e.d.pop(&p)
		_ = e.d.release(e.dev)
	}
	if e.lib != 0 {
		_ = purego.Dlclose(e.lib)
	}
	return nil
}
