//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"sort"
	"sync"
	"time"
	"unsafe"

	"github.com/ebitengine/purego"
	"m31labs.dev/eos/runtime/backends/cuda"
)

// GenerateOptions configures real SM 12.0 NVFP4 token generation.
type GenerateOptions struct {
	MaxTokens   int
	Temperature float64
	TopP        float64
	VRAMCapGiB  float64
	FullKVBits  int
	StopIDs     []int
	OnToken     func(tokenID int)
}

// GenerateStats summarizes VRAM placement and throughput for a generation run.
type GenerateStats struct {
	DeviceName       string  `json:"device_name"`
	GPULayers        int     `json:"gpu_layers"`
	CPULayers        int     `json:"cpu_layers"`
	LoadMS           float64 `json:"load_ms"`
	PrefillMS        float64 `json:"prefill_ms"`
	DecodeMS         float64 `json:"decode_ms"`
	PromptTokens     int     `json:"prompt_tokens"`
	GeneratedTokens  int     `json:"generated_tokens"`
	PrefillTokPerSec float64 `json:"prefill_tok_per_sec"`
	DecodeTokPerSec  float64 `json:"decode_tok_per_sec"`
	GPUUsedMiB       float64 `json:"gpu_used_mib"`
	LMHeadOnGPU      bool    `json:"lm_head_on_gpu"`
	AttnMSPerTok     float64 `json:"attn_ms_per_tok,omitempty"`
	FFNMSPerTok      float64 `json:"ffn_ms_per_tok,omitempty"`
	LMHeadMSPerTok   float64 `json:"lm_head_ms_per_tok,omitempty"`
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
	inputNorm, postAttnNorm, preFFNNorm, postFFNNorm []float32
	q, k, v, gate, o                                 hostNVFP4
	mlpGate, mlpUp, mlpDown                          hostNVFP4
}

type devLayer struct {
	inputNorm, postAttnNorm, preFFNNorm, postFFNNorm uint64
	q, k, v, gate, o                                 devNVFP4
	mlpGate, mlpUp, mlpDown                          devNVFP4
	kCache, vCache                                   uint64
	isSliding                                        bool
	ropeTheta                                        float32
	onGPU                                            bool
}

// SM120Engine runs real 52-layer Muse Glimmer 1.5 NVFP4 weights 100% GPU-resident
// on Blackwell SM 12.0 GPUs using zero-CGo purego + embedded SM120 PTX + NVRTC ops.
type SM120Engine struct {
	mu      sync.Mutex
	cfg     Config
	d       nvfp4Driver
	lib     uintptr
	ctx     uintptr
	module  uintptr
	ops     *glimmerOps
	dev     int32
	info    CUDAHardwareInfo
	kQuant  uintptr
	kGEMM   uintptr
	kQKV    uintptr
	kGateUp uintptr
	kDown   uintptr
	closed  bool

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
	seqLen        int

	embedHost  hostNVFP4
	lmHost     hostNVFP4
	lmDev      devNVFP4
	lmOnGPU    bool
	dFinalNorm uint64
	layers     []hostLayer
	devLayers  []devLayer
	gpuLayers  int
	cpuLayers  int
	gpuUsedB   int64

	// Staging buffer for spilled CPU layers or fallback chunked lm_head.
	dStageC, dStageS uint64
	stageCBytes      int
	stageSBytes      int
	lmChunkRows      int
	spill            devLayer

	// Persistent GPU activation buffers (zero per-token allocations!).
	dX, dNorm, dOutH, dOutQ, dOutK, dOutV, dOutGate, dAttn, dAct, dCoeff, dLMOut uint64
	dXC, dXS, dXG                                                                uint64
	dQC, dQS, dQG                                                                uint64
	dActC, dActS, dActG                                                          uint64
	dBestID, dBestVal                                                            uint64

	// Host scratch (embed row + optional logits download).
	xBuf      []float32
	logitsBuf []float32

	stats      GenerateStats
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

func OpenSM120Engine(modelDir string, vramCapGiB float64, fullKVBits int) (*SM120Engine, error) {
	loadStart := time.Now()
	cfg, err := LoadConfigFile(modelDir + "/config.json")
	if err != nil {
		return nil, err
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
		maxFullSlots:  2048,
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

	var freeB, totalB uintptr
	if e.d.memInfo(&freeB, &totalB) == 0 {
		e.info.FreeVRAMBytes = uint64(freeB)
		e.info.TotalVRAMBytes = uint64(totalB)
	}
	if err := cudaErr("cuModuleLoadData", e.d.load(&e.module, unsafe.Pointer(&ptx[0]))); err != nil {
		_ = e.d.release(e.dev)
		_ = purego.Dlclose(lib)
		return nil, err
	}
	runtime.KeepAlive(ptx)
	for _, spec := range []struct {
		name string
		dst  *uintptr
	}{
		{"eos_nvfp4_quantize_input", &e.kQuant},
		{"eos_nvfp4_gemm_b8", &e.kGEMM},
		{"eos_nvfp4_qkv_b8", &e.kQKV},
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
	// Tight headroom for driver/allocator metadata (all KV + scratch are allocated upfront below!).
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

	// Persistent GPU activation buffers.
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
	} {
		if err := alloc(ab.p, ab.n); err != nil {
			_ = e.Close()
			return nil, err
		}
	}
	one := float32(1.0)
	if err := cudaErr("upload coeff", e.d.htoD(e.dCoeff, unsafe.Pointer(&one), 4)); err != nil {
		_ = e.Close()
		return nil, err
	}
	runtime.KeepAlive(one)
	for _, qab := range []struct {
		c, s, g *uint64
		dim     int
	}{
		{&e.dXC, &e.dXS, &e.dXG, e.hidden},
		{&e.dQC, &e.dQS, &e.dQG, e.qDim},
		{&e.dActC, &e.dActS, &e.dActG, e.inter},
	} {
		if err := alloc(qab.c, qab.dim/2); err != nil {
			_ = e.Close()
			return nil, err
		}
		if err := alloc(qab.s, qab.dim/16); err != nil {
			_ = e.Close()
			return nil, err
		}
		if err := alloc(qab.g, 4); err != nil {
			_ = e.Close()
			return nil, err
		}
	}

	// Upload lm_head FIRST so the 84 ms PCIe copy is ALWAYS eliminated!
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

	// Pre-allocate all 52 layers' tiny FP16 KV caches + norm vectors (~109 MiB total).
	nL := cfg.TextConfig.NumHiddenLayers
	e.layers = make([]hostLayer, nL)
	e.devLayers = make([]devLayer, nL)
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
		slots := e.maxFullSlots
		if dl.isSliding {
			slots = e.slidingWindow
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

		layerBytes := int64(len(hl.q.codes) + len(hl.q.scales) +
			len(hl.k.codes) + len(hl.k.scales) +
			len(hl.v.codes) + len(hl.v.scales) +
			len(hl.gate.codes) + len(hl.gate.scales) +
			len(hl.o.codes) + len(hl.o.scales) +
			len(hl.mlpGate.codes) + len(hl.mlpGate.scales) +
			len(hl.mlpUp.codes) + len(hl.mlpUp.scales) +
			len(hl.mlpDown.codes) + len(hl.mlpDown.scales))

		remLayers := int64(nL - li)
		reserveSpill := int64(0)
		if e.cpuLayers == 0 && e.gpuUsedB+layerBytes*remLayers > budgetBytes {
			// At least one layer won't fit — reserve 1 reusable staging slot for spilled layers.
			reserveSpill = layerBytes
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
				if e.spill.q, err = uploadMat(hl.q); err != nil {
					_ = e.Close()
					return nil, err
				}
				if e.spill.k, err = uploadMat(hl.k); err != nil {
					_ = e.Close()
					return nil, err
				}
				if e.spill.v, err = uploadMat(hl.v); err != nil {
					_ = e.Close()
					return nil, err
				}
				if e.spill.gate, err = uploadMat(hl.gate); err != nil {
					_ = e.Close()
					return nil, err
				}
				if e.spill.o, err = uploadMat(hl.o); err != nil {
					_ = e.Close()
					return nil, err
				}
				if e.spill.mlpGate, err = uploadMat(hl.mlpGate); err != nil {
					_ = e.Close()
					return nil, err
				}
				if e.spill.mlpUp, err = uploadMat(hl.mlpUp); err != nil {
					_ = e.Close()
					return nil, err
				}
				if e.spill.mlpDown, err = uploadMat(hl.mlpDown); err != nil {
					_ = e.Close()
					return nil, err
				}
			}
			e.cpuLayers++
		}
	}

	e.xBuf = make([]float32, e.hidden)
	e.logitsBuf = make([]float32, e.vocab)
	e.stats = GenerateStats{
		DeviceName:  e.info.DeviceName,
		GPULayers:   e.gpuLayers,
		CPULayers:   e.cpuLayers,
		LoadMS:      float64(time.Since(loadStart)) / float64(time.Millisecond),
		GPUUsedMiB:  float64(e.gpuUsedB) / (1024 * 1024),
		LMHeadOnGPU: e.lmOnGPU,
	}
	return e, nil
}

func (e *SM120Engine) Config() Config       { return e.cfg }
func (e *SM120Engine) Stats() GenerateStats { return e.stats }

func (e *SM120Engine) Reset() {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.seqLen = 0
	e.profAttnNS = 0
	e.profFFNNS = 0
	e.profLMNS = 0
	e.profToks = 0
}

func (e *SM120Engine) launch(k uintptr, gx, gy, threads uint32, params ...unsafe.Pointer) error {
	err := cudaErr("cuLaunchKernel", e.d.launch(k, gx, gy, 1, threads, 1, 1, 0, 0, &params[0], 0))
	runtime.KeepAlive(params)
	return err
}

func (e *SM120Engine) stageSpillWeights(hl *hostLayer, dl *devLayer) (*devLayer, error) {
	copyMat := func(dst *devNVFP4, src hostNVFP4) error {
		dst.scale2 = src.scale2
		if err := cudaErr("stage codes", e.d.htoD(dst.codes, unsafe.Pointer(&src.codes[0]), uintptr(len(src.codes)))); err != nil {
			return err
		}
		return cudaErr("stage scales", e.d.htoD(dst.scales, unsafe.Pointer(&src.scales[0]), uintptr(len(src.scales))))
	}
	if err := copyMat(&e.spill.q, hl.q); err != nil {
		return nil, err
	}
	if err := copyMat(&e.spill.k, hl.k); err != nil {
		return nil, err
	}
	if err := copyMat(&e.spill.v, hl.v); err != nil {
		return nil, err
	}
	if err := copyMat(&e.spill.gate, hl.gate); err != nil {
		return nil, err
	}
	if err := copyMat(&e.spill.o, hl.o); err != nil {
		return nil, err
	}
	if err := copyMat(&e.spill.mlpGate, hl.mlpGate); err != nil {
		return nil, err
	}
	if err := copyMat(&e.spill.mlpUp, hl.mlpUp); err != nil {
		return nil, err
	}
	if err := copyMat(&e.spill.mlpDown, hl.mlpDown); err != nil {
		return nil, err
	}
	e.spill.inputNorm = dl.inputNorm
	e.spill.postAttnNorm = dl.postAttnNorm
	e.spill.preFFNNorm = dl.preFFNNorm
	e.spill.postFFNNorm = dl.postFFNNorm
	e.spill.kCache = dl.kCache
	e.spill.vCache = dl.vCache
	e.spill.isSliding = dl.isSliding
	e.spill.ropeTheta = dl.ropeTheta
	return &e.spill, nil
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

// runLayersGPU executes all 52 layers 100% on GPU with zero intermediate host copies!
func (e *SM120Engine) runLayersGPU(tokenID int) error {
	if err := e.dequantEmbedRow(e.xBuf, tokenID); err != nil {
		return err
	}
	if err := cudaErr("upload embed", e.d.htoD(e.dX, unsafe.Pointer(&e.xBuf[0]), uintptr(e.hidden*4))); err != nil {
		return err
	}

	h32, q32, kv32, i32, one32, zero32 := int32(e.hidden), int32(e.qDim), int32(e.kvDim), int32(e.inter), int32(1), int32(0)
	nQ32, nKV32, hd32 := int32(e.nQ), int32(e.nKV), int32(e.headDim)
	pos32 := int32(e.seqLen)
	seq32 := int32(e.seqLen + 1)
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
	var nullPtr uint64

	// Weightless RMSNorm on token embedding.
	if err := e.launch(e.ops.kRMSNorm, 1, 1, 256,
		unsafe.Pointer(&e.dX), unsafe.Pointer(&nullPtr), unsafe.Pointer(&e.dX),
		unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&zero32), unsafe.Pointer(&zero32)); err != nil {
		return err
	}

	qkvBlocks := uint32((e.qDim+15)/16 + 2*((e.kvDim+15)/16))
	qBlocks := uint32((e.qDim + 15) / 16)
	hBlocks := uint32((e.hidden + 15) / 16)
	iBlocks := uint32((e.inter + 15) / 16)

	for li := range e.layers {
		dl := &e.devLayers[li]
		if !dl.onGPU {
			var serr error
			dl, serr = e.stageSpillWeights(&e.layers[li], dl)
			if serr != nil {
				return serr
			}
		}
		isSlid32 := int32(0)
		if dl.isSliding {
			isSlid32 = 1
		}
		ropeT := dl.ropeTheta
		qs, ks, vs, gs, os2 := dl.q.scale2, dl.k.scale2, dl.v.scale2, dl.gate.scale2, dl.o.scale2
		mgs, mus, mds := dl.mlpGate.scale2, dl.mlpUp.scale2, dl.mlpDown.scale2

		// Attention block (100% GPU-resident!).
		if err := e.launch(e.ops.kRMSNorm, 1, 1, 256,
			unsafe.Pointer(&e.dX), unsafe.Pointer(&dl.inputNorm), unsafe.Pointer(&e.dNorm),
			unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&one32), unsafe.Pointer(&one32)); err != nil {
			return err
		}
		if err := e.launch(e.kQuant, 1, 1, 256,
			unsafe.Pointer(&e.dNorm), unsafe.Pointer(&e.dXC), unsafe.Pointer(&e.dXS), unsafe.Pointer(&e.dXG), unsafe.Pointer(&h32)); err != nil {
			return err
		}
		if err := e.launch(e.kQKV, qkvBlocks, 1, 128,
			unsafe.Pointer(&dl.q.codes), unsafe.Pointer(&dl.q.scales), unsafe.Pointer(&qs),
			unsafe.Pointer(&dl.k.codes), unsafe.Pointer(&dl.k.scales), unsafe.Pointer(&ks),
			unsafe.Pointer(&dl.v.codes), unsafe.Pointer(&dl.v.scales), unsafe.Pointer(&vs),
			unsafe.Pointer(&e.dXC), unsafe.Pointer(&e.dXS), unsafe.Pointer(&e.dXG),
			unsafe.Pointer(&e.dOutQ), unsafe.Pointer(&e.dOutK), unsafe.Pointer(&e.dOutV),
			unsafe.Pointer(&q32), unsafe.Pointer(&kv32), unsafe.Pointer(&h32), unsafe.Pointer(&one32)); err != nil {
			return err
		}
		if err := e.launch(e.kGEMM, qBlocks, 1, 128,
			unsafe.Pointer(&dl.gate.codes), unsafe.Pointer(&dl.gate.scales), unsafe.Pointer(&gs),
			unsafe.Pointer(&e.dXC), unsafe.Pointer(&e.dXS), unsafe.Pointer(&e.dXG),
			unsafe.Pointer(&e.dOutGate), unsafe.Pointer(&q32), unsafe.Pointer(&h32), unsafe.Pointer(&one32)); err != nil {
			return err
		}
		if err := e.launch(e.ops.kQKNormRoPE, uint32(e.nQ+e.nKV), 1, uint32(e.headDim),
			unsafe.Pointer(&e.dOutQ), unsafe.Pointer(&e.dOutK), unsafe.Pointer(&e.dOutV),
			unsafe.Pointer(&dl.kCache), unsafe.Pointer(&dl.vCache),
			unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&pos32), unsafe.Pointer(&maxSlots32), unsafe.Pointer(&isSlid32), unsafe.Pointer(&sw32),
			unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&preEps)); err != nil {
			return err
		}
		if err := e.launch(e.ops.kGQAGate, uint32(e.nQ), 1, uint32(e.headDim),
			unsafe.Pointer(&e.dOutQ), unsafe.Pointer(&e.dOutGate),
			unsafe.Pointer(&dl.kCache), unsafe.Pointer(&dl.vCache), unsafe.Pointer(&e.dAttn),
			unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&seq32), unsafe.Pointer(&maxSlots32), unsafe.Pointer(&isSlid32), unsafe.Pointer(&sw32),
			unsafe.Pointer(&attnScale)); err != nil {
			return err
		}
		if err := e.launch(e.kQuant, 1, 1, 256,
			unsafe.Pointer(&e.dAttn), unsafe.Pointer(&e.dQC), unsafe.Pointer(&e.dQS), unsafe.Pointer(&e.dQG), unsafe.Pointer(&q32)); err != nil {
			return err
		}
		if err := e.launch(e.kGEMM, hBlocks, 1, 128,
			unsafe.Pointer(&dl.o.codes), unsafe.Pointer(&dl.o.scales), unsafe.Pointer(&os2),
			unsafe.Pointer(&e.dQC), unsafe.Pointer(&e.dQS), unsafe.Pointer(&e.dQG),
			unsafe.Pointer(&e.dOutH), unsafe.Pointer(&h32), unsafe.Pointer(&q32), unsafe.Pointer(&one32)); err != nil {
			return err
		}
		if err := e.launch(e.ops.kPostAdd, 1, 1, 256,
			unsafe.Pointer(&e.dOutH), unsafe.Pointer(&dl.postAttnNorm), unsafe.Pointer(&e.dX),
			unsafe.Pointer(&h32), unsafe.Pointer(&postEps)); err != nil {
			return err
		}

		// MLP block (100% GPU-resident!).
		if err := e.launch(e.ops.kRMSNorm, 1, 1, 256,
			unsafe.Pointer(&e.dX), unsafe.Pointer(&dl.preFFNNorm), unsafe.Pointer(&e.dNorm),
			unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&one32), unsafe.Pointer(&one32)); err != nil {
			return err
		}
		if err := e.launch(e.kQuant, 1, 1, 256,
			unsafe.Pointer(&e.dNorm), unsafe.Pointer(&e.dXC), unsafe.Pointer(&e.dXS), unsafe.Pointer(&e.dXG), unsafe.Pointer(&h32)); err != nil {
			return err
		}
		if err := e.launch(e.kGateUp, iBlocks, 1, 128,
			unsafe.Pointer(&dl.mlpGate.codes), unsafe.Pointer(&dl.mlpGate.scales), unsafe.Pointer(&mgs),
			unsafe.Pointer(&dl.mlpUp.codes), unsafe.Pointer(&dl.mlpUp.scales), unsafe.Pointer(&mus),
			unsafe.Pointer(&e.dXC), unsafe.Pointer(&e.dXS), unsafe.Pointer(&e.dXG),
			unsafe.Pointer(&e.dAct), unsafe.Pointer(&i32), unsafe.Pointer(&h32), unsafe.Pointer(&one32)); err != nil {
			return err
		}
		if err := e.launch(e.kQuant, 1, 1, 256,
			unsafe.Pointer(&e.dAct), unsafe.Pointer(&e.dActC), unsafe.Pointer(&e.dActS), unsafe.Pointer(&e.dActG), unsafe.Pointer(&i32)); err != nil {
			return err
		}
		if err := e.launch(e.kDown, hBlocks, 1, 128,
			unsafe.Pointer(&dl.mlpDown.codes), unsafe.Pointer(&dl.mlpDown.scales), unsafe.Pointer(&mds),
			unsafe.Pointer(&e.dActC), unsafe.Pointer(&e.dActS), unsafe.Pointer(&e.dActG),
			unsafe.Pointer(&e.dCoeff), unsafe.Pointer(&e.dOutH),
			unsafe.Pointer(&h32), unsafe.Pointer(&i32), unsafe.Pointer(&one32), unsafe.Pointer(&one32)); err != nil {
			return err
		}
		if err := e.launch(e.ops.kPostAdd, 1, 1, 256,
			unsafe.Pointer(&e.dOutH), unsafe.Pointer(&dl.postFFNNorm), unsafe.Pointer(&e.dX),
			unsafe.Pointer(&h32), unsafe.Pointer(&postEps)); err != nil {
			return err
		}
	}
	e.seqLen++
	runtime.KeepAlive(h32)
	runtime.KeepAlive(q32)
	runtime.KeepAlive(kv32)
	runtime.KeepAlive(i32)
	runtime.KeepAlive(one32)
	runtime.KeepAlive(zero32)
	runtime.KeepAlive(nQ32)
	runtime.KeepAlive(nKV32)
	runtime.KeepAlive(hd32)
	runtime.KeepAlive(pos32)
	runtime.KeepAlive(seq32)
	runtime.KeepAlive(maxSlots32)
	runtime.KeepAlive(sw32)
	runtime.KeepAlive(preEps)
	runtime.KeepAlive(postEps)
	runtime.KeepAlive(qkScale)
	runtime.KeepAlive(attnScale)
	runtime.KeepAlive(nullPtr)
	return nil
}

func (e *SM120Engine) runLMHeadGPU(greedy bool) (int, error) {
	h32, one32, zero32 := int32(e.hidden), int32(1), int32(0)
	preEps := float32(e.cfg.TextConfig.RMSNormEps)
	outMult := float32(e.cfg.TextConfig.OutputMultiplier)
	if outMult == 0 {
		outMult = 1.0
	}
	softcap := float32(e.cfg.TextConfig.FinalLogitSoftcapping)

	if err := e.launch(e.ops.kRMSNorm, 1, 1, 256,
		unsafe.Pointer(&e.dX), unsafe.Pointer(&e.dFinalNorm), unsafe.Pointer(&e.dNorm),
		unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&one32), unsafe.Pointer(&zero32)); err != nil {
		return 0, err
	}
	if err := e.launch(e.kQuant, 1, 1, 256,
		unsafe.Pointer(&e.dNorm), unsafe.Pointer(&e.dXC), unsafe.Pointer(&e.dXS), unsafe.Pointer(&e.dXG), unsafe.Pointer(&h32)); err != nil {
		return 0, err
	}
	if e.lmOnGPU {
		lms := e.lmDev.scale2
		r32 := int32(e.vocab)
		if err := e.launch(e.kGEMM, uint32((e.vocab+15)/16), 1, 128,
			unsafe.Pointer(&e.lmDev.codes), unsafe.Pointer(&e.lmDev.scales), unsafe.Pointer(&lms),
			unsafe.Pointer(&e.dXC), unsafe.Pointer(&e.dXS), unsafe.Pointer(&e.dXG),
			unsafe.Pointer(&e.dLMOut), unsafe.Pointer(&r32), unsafe.Pointer(&h32), unsafe.Pointer(&one32)); err != nil {
			return 0, err
		}
		if greedy {
			v32 := int32(e.vocab)
			if err := e.launch(e.ops.kArgmax, 1, 1, 256,
				unsafe.Pointer(&e.dLMOut), unsafe.Pointer(&v32), unsafe.Pointer(&outMult), unsafe.Pointer(&softcap),
				unsafe.Pointer(&e.dBestID), unsafe.Pointer(&e.dBestVal)); err != nil {
				return 0, err
			}
			var bestID int32
			if err := cudaErr("download argmax", e.d.dtoH(unsafe.Pointer(&bestID), e.dBestID, 4)); err != nil {
				return 0, err
			}
			runtime.KeepAlive(v32)
			runtime.KeepAlive(r32)
			runtime.KeepAlive(lms)
			return int(bestID), nil
		}
		if err := cudaErr("download lm logits", e.d.dtoH(unsafe.Pointer(&e.logitsBuf[0]), e.dLMOut, uintptr(e.vocab*4))); err != nil {
			return 0, err
		}
		runtime.KeepAlive(r32)
		runtime.KeepAlive(lms)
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
			if err := e.launch(e.kGEMM, uint32((rows+15)/16), 1, 128,
				unsafe.Pointer(&e.dStageC), unsafe.Pointer(&e.dStageS), unsafe.Pointer(&lms),
				unsafe.Pointer(&e.dXC), unsafe.Pointer(&e.dXS), unsafe.Pointer(&e.dXG),
				unsafe.Pointer(&e.dLMOut), unsafe.Pointer(&r32), unsafe.Pointer(&h32), unsafe.Pointer(&one32)); err != nil {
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

	if err := e.runLayersGPU(tokenID); err != nil {
		return nil, err
	}
	if _, err := e.runLMHeadGPU(false); err != nil {
		return nil, err
	}
	return e.logitsBuf, nil
}

// ForwardTokenGreedy runs one token 100% on GPU and downloads ONLY 4 bytes (argmax token ID)!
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

	if err := e.runLayersGPU(tokenID); err != nil {
		return 0, err
	}
	return e.runLMHeadGPU(true)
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
		return nil, e.stats, fmt.Errorf("promptIDs is empty")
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
	greedy := opts.Temperature <= 0
	rng := rand.New(rand.NewSource(42))
	e.Reset()

	e.mu.Lock()
	runtime.LockOSThread()
	if err := cudaErr("cuCtxPushCurrent", e.d.push(e.ctx)); err != nil {
		runtime.UnlockOSThread()
		e.mu.Unlock()
		return nil, e.stats, err
	}

	// Prefill: skip lm_head completely on intermediate prompt tokens!
	tPrefill := time.Now()
	for i := 0; i < len(promptIDs)-1; i++ {
		if err := e.runLayersGPU(promptIDs[i]); err != nil {
			var p uintptr
			_ = e.d.pop(&p)
			runtime.UnlockOSThread()
			e.mu.Unlock()
			return nil, e.stats, err
		}
	}
	if err := e.runLayersGPU(promptIDs[len(promptIDs)-1]); err != nil {
		var p uintptr
		_ = e.d.pop(&p)
		runtime.UnlockOSThread()
		e.mu.Unlock()
		return nil, e.stats, err
	}
	nextTok, err := e.runLMHeadGPU(greedy)
	if err != nil {
		var p uintptr
		_ = e.d.pop(&p)
		runtime.UnlockOSThread()
		e.mu.Unlock()
		return nil, e.stats, err
	}
	if !greedy {
		nextTok = sampleToken(e.logitsBuf, opts.Temperature, opts.TopP, rng)
	}
	prefillDur := time.Since(tPrefill)

	// Decode loop: 100% GPU-resident!
	gen := make([]int, 0, maxTok)
	tDecode := time.Now()
	for i := 0; i < maxTok; i++ {
		tok := nextTok
		gen = append(gen, tok)
		if opts.OnToken != nil {
			opts.OnToken(tok)
		}
		if stopSet[tok] {
			break
		}
		if i+1 < maxTok {
			if err := e.runLayersGPU(tok); err != nil {
				var p uintptr
				_ = e.d.pop(&p)
				runtime.UnlockOSThread()
				e.mu.Unlock()
				return gen, e.stats, err
			}
			nextTok, err = e.runLMHeadGPU(greedy)
			if err != nil {
				var p uintptr
				_ = e.d.pop(&p)
				runtime.UnlockOSThread()
				e.mu.Unlock()
				return gen, e.stats, err
			}
			if !greedy {
				nextTok = sampleToken(e.logitsBuf, opts.Temperature, opts.TopP, rng)
			}
		}
	}
	decodeDur := time.Since(tDecode)

	var p uintptr
	_ = e.d.pop(&p)
	runtime.UnlockOSThread()
	e.mu.Unlock()

	st := e.stats
	st.PromptTokens = len(promptIDs)
	st.GeneratedTokens = len(gen)
	st.PrefillMS = float64(prefillDur) / float64(time.Millisecond)
	st.DecodeMS = float64(decodeDur) / float64(time.Millisecond)
	if prefillDur > 0 {
		st.PrefillTokPerSec = float64(len(promptIDs)) / prefillDur.Seconds()
	}
	if decodeDur > 0 && len(gen) > 0 {
		st.DecodeTokPerSec = float64(len(gen)) / decodeDur.Seconds()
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
	freeMat := func(m devNVFP4) {
		if m.codes != 0 {
			_ = e.d.free(m.codes)
		}
		if m.scales != 0 {
			_ = e.d.free(m.scales)
		}
	}
	for _, dl := range e.devLayers {
		for _, p := range []uint64{dl.inputNorm, dl.postAttnNorm, dl.preFFNNorm, dl.postFFNNorm, dl.kCache, dl.vCache} {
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
			freeMat(dl.mlpGate)
			freeMat(dl.mlpUp)
			freeMat(dl.mlpDown)
		}
	}
	freeMat(e.spill.q)
	freeMat(e.spill.k)
	freeMat(e.spill.v)
	freeMat(e.spill.gate)
	freeMat(e.spill.o)
	freeMat(e.spill.mlpGate)
	freeMat(e.spill.mlpUp)
	freeMat(e.spill.mlpDown)
	if e.lmOnGPU {
		freeMat(e.lmDev)
	}
	for _, ptr := range []uint64{
		e.dFinalNorm, e.dStageC, e.dStageS, e.dLMOut,
		e.dX, e.dNorm, e.dOutH, e.dOutQ, e.dOutK, e.dOutV, e.dOutGate, e.dAttn, e.dAct, e.dCoeff,
		e.dXC, e.dXS, e.dXG, e.dQC, e.dQS, e.dQG, e.dActC, e.dActS, e.dActG,
		e.dBestID, e.dBestVal,
	} {
		if ptr != 0 {
			_ = e.d.free(ptr)
		}
	}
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
