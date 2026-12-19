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
	q, k, v, gate, o        devNVFP4
	mlpGate, mlpUp, mlpDown devNVFP4
	onGPU                   bool
}

// SM120Engine runs real 52-layer Muse Glimmer 1.5 NVFP4 weights on Blackwell SM 12.0 GPUs
// with automatic GPU/CPU layer spilling and zero per-token allocations.
type SM120Engine struct {
	mu      sync.Mutex
	cfg     Config
	d       nvfp4Driver
	lib     uintptr
	ctx     uintptr
	module  uintptr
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

	embedHost  hostNVFP4
	lmHost     hostNVFP4
	lmDev      devNVFP4
	lmOnGPU    bool
	finalNorm  []float32
	layers     []hostLayer
	devLayers  []devLayer
	gpuLayers  int
	cpuLayers  int
	gpuUsedB   int64
	profAttnNS int64
	profFFNNS  int64
	profLMNS   int64
	profToks   int64

	// Staging buffer for spilled CPU layers or chunked lm_head evaluation.
	dStageC, dStageS uint64
	stageCBytes      int
	stageSBytes      int
	lmChunkRows      int

	// Single reusable layer staging pointers when cpuLayers > 0.
	spill devLayer

	// Persistent activation scratch buffers.
	dIn, dOutH, dOutQ, dOutK, dOutV, dOutGate, dAct, dCoeff, dLMOut uint64
	dXC, dXS, dXG                                                   uint64
	dQC, dQS, dQG                                                   uint64
	dActC, dActS, dActG                                             uint64

	// Host scratch slices.
	xBuf, normBuf, qBuf, kBuf, vBuf, gateBuf, attnBuf, oBuf, mlpOutBuf, scoresBuf []float32
	logitsBuf                                                                     []float32

	kv    *HybridKVCache
	stats GenerateStats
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

	e := &SM120Engine{
		cfg:     cfg,
		d:       d,
		lib:     lib,
		dev:     dev,
		info:    info,
		hidden:  cfg.TextConfig.HiddenSize,
		inter:   cfg.TextConfig.IntermediateSize,
		nQ:      cfg.TextConfig.NumAttentionHeads,
		nKV:     cfg.TextConfig.NumKeyValueHeads,
		headDim: cfg.TextConfig.HeadDim,
		qDim:    cfg.TextConfig.NumAttentionHeads * cfg.TextConfig.HeadDim,
		kvDim:   cfg.TextConfig.NumKeyValueHeads * cfg.TextConfig.HeadDim,
		vocab:   cfg.TextConfig.VocabSize,
	}
	kvMode := KVModeQ4
	if fullKVBits >= 16 {
		kvMode = KVModeFP32
	}
	e.kv, err = NewHybridKVCache(cfg.TextConfig, kvMode)
	if err != nil {
		_ = purego.Dlclose(lib)
		return nil, err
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

	store, err := OpenSafetensorsDir(modelDir)
	if err != nil {
		_ = e.Close()
		return nil, err
	}
	defer store.Close()

	// Load embed_tokens, lm_head, and final norm in host RAM.
	if e.embedHost, err = readNVFP4Checked(store, "model.language_model.embed_tokens"); err != nil {
		_ = e.Close()
		return nil, err
	}
	if e.lmHost, err = readNVFP4Checked(store, "lm_head"); err != nil {
		_ = e.Close()
		return nil, err
	}
	if e.finalNorm, _, err = store.ReadFloat32("model.language_model.norm.weight"); err != nil {
		_ = e.Close()
		return nil, err
	}

	availBytes := int64(e.info.FreeVRAMBytes)
	if vramCapGiB > 0 && int64(vramCapGiB*(1<<30)) < availBytes {
		availBytes = int64(vramCapGiB * (1 << 30))
	}
	// Reserve headroom for scratch buffers, KV cache growth, and CUDA driver overhead.
	const headroomBytes = int64(768 << 20)
	budgetBytes := availBytes - headroomBytes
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

	// Allocate persistent activation buffers for tokens=1 decode / prefill.
	lmHeadBytes := int64(len(e.lmHost.codes) + len(e.lmHost.scales))
	lmFullOutBytes := int64(e.vocab * 4)
	e.lmChunkRows = 32768
	e.stageCBytes = e.lmChunkRows * (e.hidden / 2)
	e.stageSBytes = e.lmChunkRows * (e.hidden / 16)
	lmChunkBytes := int64(e.stageCBytes + e.stageSBytes + e.lmChunkRows*4)

	if err := alloc(&e.dIn, e.hidden*4); err != nil {
		_ = e.Close()
		return nil, err
	}
	if err := alloc(&e.dOutH, e.hidden*4); err != nil {
		_ = e.Close()
		return nil, err
	}
	if err := alloc(&e.dOutQ, e.qDim*4); err != nil {
		_ = e.Close()
		return nil, err
	}
	if err := alloc(&e.dOutK, e.kvDim*4); err != nil {
		_ = e.Close()
		return nil, err
	}
	if err := alloc(&e.dOutV, e.kvDim*4); err != nil {
		_ = e.Close()
		return nil, err
	}
	if err := alloc(&e.dOutGate, e.qDim*4); err != nil {
		_ = e.Close()
		return nil, err
	}
	if err := alloc(&e.dAct, e.inter*4); err != nil {
		_ = e.Close()
		return nil, err
	}
	if err := alloc(&e.dCoeff, 4); err != nil {
		_ = e.Close()
		return nil, err
	}
	one := float32(1.0)
	if err := cudaErr("upload coeff", e.d.htoD(e.dCoeff, unsafe.Pointer(&one), 4)); err != nil {
		_ = e.Close()
		return nil, err
	}
	runtime.KeepAlive(one)

	for _, ab := range []struct {
		c, s, g *uint64
		dim     int
	}{
		{&e.dXC, &e.dXS, &e.dXG, e.hidden},
		{&e.dQC, &e.dQS, &e.dQG, e.qDim},
		{&e.dActC, &e.dActS, &e.dActG, e.inter},
	} {
		if err := alloc(ab.c, ab.dim/2); err != nil {
			_ = e.Close()
			return nil, err
		}
		if err := alloc(ab.s, ab.dim/16); err != nil {
			_ = e.Close()
			return nil, err
		}
		if err := alloc(ab.g, 4); err != nil {
			_ = e.Close()
			return nil, err
		}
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

	nL := cfg.TextConfig.NumHiddenLayers
	e.layers = make([]hostLayer, nL)
	e.devLayers = make([]devLayer, nL)
	for li := 0; li < nL; li++ {
		pfx := fmt.Sprintf("model.language_model.layers.%d", li)
		hl := &e.layers[li]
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

		// Keep at least 1 spare layer slot if any layer spills.
		reserveSpill := int64(0)
		if e.cpuLayers == 0 && e.gpuUsedB+layerBytes > budgetBytes-layerBytes {
			// Check if placing all remaining layers fits; if not, keep 1-layer staging buffer room.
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
			// Free host copies of GPU-resident NVFP4 matrices to save system RAM.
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
				// Allocate single reusable 1-layer GPU staging slot using this layer's sizes.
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

	// Keep lm_head fully resident on GPU if it fits alongside all 52 layers!
	// Otherwise fall back to the 32K-row chunked staging buffer (~114 MiB).
	var freeAfterLayers, totalAfterLayers uintptr
	if e.d.memInfo(&freeAfterLayers, &totalAfterLayers) == 0 && e.cpuLayers == 0 && int64(freeAfterLayers) > lmHeadBytes+lmFullOutBytes+(48<<20) {
		dm, uerr := uploadMat(e.lmHost)
		if uerr == nil {
			if aerr := alloc(&e.dLMOut, int(lmFullOutBytes)); aerr == nil {
				e.lmDev = dm
				e.lmOnGPU = true
				e.lmHost.codes, e.lmHost.scales = nil, nil
			} else {
				_ = e.d.free(dm.codes)
				_ = e.d.free(dm.scales)
			}
		}
	}
	if !e.lmOnGPU {
		_ = lmChunkBytes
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

	e.xBuf = make([]float32, e.hidden)
	e.normBuf = make([]float32, e.hidden)
	e.qBuf = make([]float32, e.qDim)
	e.kBuf = make([]float32, e.kvDim)
	e.vBuf = make([]float32, e.kvDim)
	e.gateBuf = make([]float32, e.qDim)
	e.attnBuf = make([]float32, e.qDim)
	e.oBuf = make([]float32, e.hidden)
	e.mlpOutBuf = make([]float32, e.hidden)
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
	kvMode := KVModeQ4
	if e.kv != nil {
		kvMode = e.kv.Mode()
	}
	if kv, err := NewHybridKVCache(e.cfg.TextConfig, kvMode); err == nil {
		e.kv = kv
	}
}

func (e *SM120Engine) launch(k uintptr, gx, gy, threads uint32, params ...unsafe.Pointer) error {
	err := cudaErr("cuLaunchKernel", e.d.launch(k, gx, gy, 1, threads, 1, 1, 0, 0, &params[0], 0))
	runtime.KeepAlive(params)
	return err
}

func (e *SM120Engine) stageSpill(hl *hostLayer) (*devLayer, error) {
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
	return &e.spill, nil
}

func rmsNormWeightless(dst, x []float32, eps float64) {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	inv := float32(1.0 / math.Sqrt(ss/float64(len(x))+eps))
	for i, v := range x {
		dst[i] = v * inv
	}
}

func gemmaRMSNorm(dst, x, w []float32, eps float64) {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	inv := 1.0 / math.Sqrt(ss/float64(len(x))+eps)
	for i, v := range x {
		dst[i] = float32(float64(v) * inv * (1.0 + float64(w[i])))
	}
}

func standardRMSNorm(dst, x, w []float32, eps float64) {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	inv := 1.0 / math.Sqrt(ss/float64(len(x))+eps)
	for i, v := range x {
		dst[i] = float32(float64(v) * inv * float64(w[i]))
	}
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

func (e *SM120Engine) ForwardToken(tokenID int) ([]float32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return nil, fmt.Errorf("SM120Engine is closed")
	}
	if err := e.dequantEmbedRow(e.xBuf, tokenID); err != nil {
		return nil, err
	}
	rmsNormWeightless(e.xBuf, e.xBuf, e.cfg.TextConfig.RMSNormEps)

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := cudaErr("cuCtxPushCurrent", e.d.push(e.ctx)); err != nil {
		return nil, err
	}
	defer func() { var p uintptr; _ = e.d.pop(&p) }()

	pos := e.kv.SeqLen()
	h32, q32, kv32, i32, one32 := int32(e.hidden), int32(e.qDim), int32(e.kvDim), int32(e.inter), int32(1)
	gqaGroup := e.nQ / e.nKV
	attnScale := 1.0 / math.Sqrt(float64(e.headDim))
	qkScale := float32(e.cfg.TextConfig.QKScaleFactor)
	if qkScale == 0 {
		qkScale = 1.0
	}
	preEps := e.cfg.TextConfig.RMSNormEps
	postEps := e.cfg.TextConfig.PostNormEps
	if postEps <= 0 {
		postEps = preEps
	}

	for li := range e.layers {
		hl := &e.layers[li]
		dl := &e.devLayers[li]
		if !dl.onGPU {
			var serr error
			dl, serr = e.stageSpill(hl)
			if serr != nil {
				return nil, serr
			}
		}

		// Input norm -> quantize -> QKV + Gate on SM 12.0 Tensor Cores.
		tLayerAttn := time.Now()
		gemmaRMSNorm(e.normBuf, e.xBuf, hl.inputNorm, preEps)
		if err := cudaErr("upload normBuf", e.d.htoD(e.dIn, unsafe.Pointer(&e.normBuf[0]), uintptr(e.hidden*4))); err != nil {
			return nil, err
		}
		if err := e.launch(e.kQuant, 1, 1, 256,
			unsafe.Pointer(&e.dIn), unsafe.Pointer(&e.dXC), unsafe.Pointer(&e.dXS), unsafe.Pointer(&e.dXG), unsafe.Pointer(&h32)); err != nil {
			return nil, err
		}
		qs, ks, vs, gs := dl.q.scale2, dl.k.scale2, dl.v.scale2, dl.gate.scale2
		qkvBlocks := uint32((e.qDim+15)/16 + 2*((e.kvDim+15)/16))
		if err := e.launch(e.kQKV, qkvBlocks, 1, 128,
			unsafe.Pointer(&dl.q.codes), unsafe.Pointer(&dl.q.scales), unsafe.Pointer(&qs),
			unsafe.Pointer(&dl.k.codes), unsafe.Pointer(&dl.k.scales), unsafe.Pointer(&ks),
			unsafe.Pointer(&dl.v.codes), unsafe.Pointer(&dl.v.scales), unsafe.Pointer(&vs),
			unsafe.Pointer(&e.dXC), unsafe.Pointer(&e.dXS), unsafe.Pointer(&e.dXG),
			unsafe.Pointer(&e.dOutQ), unsafe.Pointer(&e.dOutK), unsafe.Pointer(&e.dOutV),
			unsafe.Pointer(&q32), unsafe.Pointer(&kv32), unsafe.Pointer(&h32), unsafe.Pointer(&one32)); err != nil {
			return nil, err
		}
		if err := e.launch(e.kGEMM, uint32((e.qDim+15)/16), 1, 128,
			unsafe.Pointer(&dl.gate.codes), unsafe.Pointer(&dl.gate.scales), unsafe.Pointer(&gs),
			unsafe.Pointer(&e.dXC), unsafe.Pointer(&e.dXS), unsafe.Pointer(&e.dXG),
			unsafe.Pointer(&e.dOutGate), unsafe.Pointer(&q32), unsafe.Pointer(&h32), unsafe.Pointer(&one32)); err != nil {
			return nil, err
		}
		if err := cudaErr("download q", e.d.dtoH(unsafe.Pointer(&e.qBuf[0]), e.dOutQ, uintptr(e.qDim*4))); err != nil {
			return nil, err
		}
		if err := cudaErr("download k", e.d.dtoH(unsafe.Pointer(&e.kBuf[0]), e.dOutK, uintptr(e.kvDim*4))); err != nil {
			return nil, err
		}
		if err := cudaErr("download v", e.d.dtoH(unsafe.Pointer(&e.vBuf[0]), e.dOutV, uintptr(e.kvDim*4))); err != nil {
			return nil, err
		}
		if err := cudaErr("download gate", e.d.dtoH(unsafe.Pointer(&e.gateBuf[0]), e.dOutGate, uintptr(e.qDim*4))); err != nil {
			return nil, err
		}

		// Per-head weightless QK-norm BEFORE RoPE (matching official vLLM MuseGlimmerAttention).
		for qh := 0; qh < e.nQ; qh++ {
			off := qh * e.headDim
			rmsNormWeightless(e.qBuf[off:off+e.headDim], e.qBuf[off:off+e.headDim], preEps)
		}
		for kvh := 0; kvh < e.nKV; kvh++ {
			off := kvh * e.headDim
			rmsNormWeightless(e.kBuf[off:off+e.headDim], e.kBuf[off:off+e.headDim], preEps)
		}
		if li < len(e.cfg.TextConfig.LayerRopeTheta) && e.cfg.TextConfig.LayerRopeTheta[li] > 0 {
			theta := e.cfg.TextConfig.LayerRopeTheta[li]
			applyRoPE(e.qBuf, e.nQ, e.headDim, pos, theta)
			applyRoPE(e.kBuf, e.nKV, e.headDim, pos, theta)
		}
		for i := range e.qBuf {
			e.qBuf[i] *= qkScale
		}

		if err := e.kv.Append(li, e.kBuf, e.vBuf); err != nil {
			return nil, err
		}
		ksHist, vsHist, err := e.kv.GetReadOnly(li)
		if err != nil {
			return nil, err
		}
		if cap(e.scoresBuf) < len(ksHist) {
			e.scoresBuf = make([]float32, len(ksHist))
		}
		scores := e.scoresBuf[:len(ksHist)]
		for qh := 0; qh < e.nQ; qh++ {
			kvh := qh / gqaGroup
			qOff := qh * e.headDim
			kvOff := kvh * e.headDim
			maxS := math.Inf(-1)
			for j := range ksHist {
				dot := 0.0
				kj := ksHist[j][kvOff : kvOff+e.headDim]
				qj := e.qBuf[qOff : qOff+e.headDim]
				for d := 0; d < e.headDim; d++ {
					dot += float64(qj[d]) * float64(kj[d])
				}
				sc := dot * attnScale
				scores[j] = float32(sc)
				if sc > maxS {
					maxS = sc
				}
			}
			sumExp := 0.0
			for j := range scores {
				ev := math.Exp(float64(scores[j]) - maxS)
				scores[j] = float32(ev)
				sumExp += ev
			}
			invSum := float32(1.0 / sumExp)
			for d := 0; d < e.headDim; d++ {
				acc := float32(0)
				for j := range vsHist {
					acc += scores[j] * invSum * vsHist[j][kvOff+d]
				}
				e.attnBuf[qOff+d] = acc
			}
		}
		// Sigmoid attention output gate.
		for i := range e.attnBuf {
			e.attnBuf[i] *= float32(1.0 / (1.0 + math.Exp(-float64(e.gateBuf[i]))))
		}

		// O projection on GPU.
		if err := cudaErr("upload attnBuf", e.d.htoD(e.dOutQ, unsafe.Pointer(&e.attnBuf[0]), uintptr(e.qDim*4))); err != nil {
			return nil, err
		}
		if err := e.launch(e.kQuant, 1, 1, 256,
			unsafe.Pointer(&e.dOutQ), unsafe.Pointer(&e.dQC), unsafe.Pointer(&e.dQS), unsafe.Pointer(&e.dQG), unsafe.Pointer(&q32)); err != nil {
			return nil, err
		}
		os2 := dl.o.scale2
		if err := e.launch(e.kGEMM, uint32((e.hidden+15)/16), 1, 128,
			unsafe.Pointer(&dl.o.codes), unsafe.Pointer(&dl.o.scales), unsafe.Pointer(&os2),
			unsafe.Pointer(&e.dQC), unsafe.Pointer(&e.dQS), unsafe.Pointer(&e.dQG),
			unsafe.Pointer(&e.dOutH), unsafe.Pointer(&h32), unsafe.Pointer(&q32), unsafe.Pointer(&one32)); err != nil {
			return nil, err
		}
		if err := cudaErr("download o", e.d.dtoH(unsafe.Pointer(&e.oBuf[0]), e.dOutH, uintptr(e.hidden*4))); err != nil {
			return nil, err
		}
		gemmaRMSNorm(e.oBuf, e.oBuf, hl.postAttnNorm, postEps)
		for i := range e.xBuf {
			e.xBuf[i] += e.oBuf[i]
		}

		// Pre-FFN norm -> Gate+Up SwiGLU -> Quant -> Down -> Post-FFN norm -> Residual.
		tLayerFFN := time.Now()
		e.profAttnNS += int64(tLayerFFN.Sub(tLayerAttn))
		gemmaRMSNorm(e.normBuf, e.xBuf, hl.preFFNNorm, preEps)
		if err := cudaErr("upload ffn norm", e.d.htoD(e.dIn, unsafe.Pointer(&e.normBuf[0]), uintptr(e.hidden*4))); err != nil {
			return nil, err
		}
		if err := e.launch(e.kQuant, 1, 1, 256,
			unsafe.Pointer(&e.dIn), unsafe.Pointer(&e.dXC), unsafe.Pointer(&e.dXS), unsafe.Pointer(&e.dXG), unsafe.Pointer(&h32)); err != nil {
			return nil, err
		}
		mgs, mus, mds := dl.mlpGate.scale2, dl.mlpUp.scale2, dl.mlpDown.scale2
		if err := e.launch(e.kGateUp, uint32((e.inter+15)/16), 1, 128,
			unsafe.Pointer(&dl.mlpGate.codes), unsafe.Pointer(&dl.mlpGate.scales), unsafe.Pointer(&mgs),
			unsafe.Pointer(&dl.mlpUp.codes), unsafe.Pointer(&dl.mlpUp.scales), unsafe.Pointer(&mus),
			unsafe.Pointer(&e.dXC), unsafe.Pointer(&e.dXS), unsafe.Pointer(&e.dXG),
			unsafe.Pointer(&e.dAct), unsafe.Pointer(&i32), unsafe.Pointer(&h32), unsafe.Pointer(&one32)); err != nil {
			return nil, err
		}
		if err := e.launch(e.kQuant, 1, 1, 256,
			unsafe.Pointer(&e.dAct), unsafe.Pointer(&e.dActC), unsafe.Pointer(&e.dActS), unsafe.Pointer(&e.dActG), unsafe.Pointer(&i32)); err != nil {
			return nil, err
		}
		if err := e.launch(e.kDown, uint32((e.hidden+15)/16), 1, 128,
			unsafe.Pointer(&dl.mlpDown.codes), unsafe.Pointer(&dl.mlpDown.scales), unsafe.Pointer(&mds),
			unsafe.Pointer(&e.dActC), unsafe.Pointer(&e.dActS), unsafe.Pointer(&e.dActG),
			unsafe.Pointer(&e.dCoeff), unsafe.Pointer(&e.dOutH),
			unsafe.Pointer(&h32), unsafe.Pointer(&i32), unsafe.Pointer(&one32), unsafe.Pointer(&one32)); err != nil {
			return nil, err
		}
		if err := cudaErr("download mlp", e.d.dtoH(unsafe.Pointer(&e.mlpOutBuf[0]), e.dOutH, uintptr(e.hidden*4))); err != nil {
			return nil, err
		}
		gemmaRMSNorm(e.mlpOutBuf, e.mlpOutBuf, hl.postFFNNorm, postEps)
		for i := range e.xBuf {
			e.xBuf[i] += e.mlpOutBuf[i]
		}
		e.profFFNNS += int64(time.Since(tLayerFFN))
	}
	e.kv.seq++

	// Final RMSNorm (weight-as-scale, NO +1 offset).
	tLM := time.Now()
	standardRMSNorm(e.normBuf, e.xBuf, e.finalNorm, preEps)
	if err := cudaErr("upload final norm", e.d.htoD(e.dIn, unsafe.Pointer(&e.normBuf[0]), uintptr(e.hidden*4))); err != nil {
		return nil, err
	}
	if err := e.launch(e.kQuant, 1, 1, 256,
		unsafe.Pointer(&e.dIn), unsafe.Pointer(&e.dXC), unsafe.Pointer(&e.dXS), unsafe.Pointer(&e.dXG), unsafe.Pointer(&h32)); err != nil {
		return nil, err
	}

	// lm_head GEMM on GPU (resident fast path when VRAM permits, chunked fallback otherwise).
	outMult := e.cfg.TextConfig.OutputMultiplier
	if outMult == 0 {
		outMult = 1.0
	}
	capVal := e.cfg.TextConfig.FinalLogitSoftcapping
	lms := e.lmHost.scale2
	if e.lmOnGPU {
		lms = e.lmDev.scale2
		r32 := int32(e.vocab)
		if err := e.launch(e.kGEMM, uint32((e.vocab+15)/16), 1, 128,
			unsafe.Pointer(&e.lmDev.codes), unsafe.Pointer(&e.lmDev.scales), unsafe.Pointer(&lms),
			unsafe.Pointer(&e.dXC), unsafe.Pointer(&e.dXS), unsafe.Pointer(&e.dXG),
			unsafe.Pointer(&e.dLMOut), unsafe.Pointer(&r32), unsafe.Pointer(&h32), unsafe.Pointer(&one32)); err != nil {
			return nil, err
		}
		if err := cudaErr("download lm logits", e.d.dtoH(unsafe.Pointer(&e.logitsBuf[0]), e.dLMOut, uintptr(e.vocab*4))); err != nil {
			return nil, err
		}
		runtime.KeepAlive(r32)
	} else {
		for rowStart := 0; rowStart < e.vocab; rowStart += e.lmChunkRows {
			rows := e.lmChunkRows
			if rowStart+rows > e.vocab {
				rows = e.vocab - rowStart
			}
			cOff := rowStart * (e.hidden / 2)
			sOff := rowStart * (e.hidden / 16)
			cLen := rows * (e.hidden / 2)
			sLen := rows * (e.hidden / 16)
			if err := cudaErr("stage lm codes", e.d.htoD(e.dStageC, unsafe.Pointer(&e.lmHost.codes[cOff]), uintptr(cLen))); err != nil {
				return nil, err
			}
			if err := cudaErr("stage lm scales", e.d.htoD(e.dStageS, unsafe.Pointer(&e.lmHost.scales[sOff]), uintptr(sLen))); err != nil {
				return nil, err
			}
			r32 := int32(rows)
			if err := e.launch(e.kGEMM, uint32((rows+15)/16), 1, 128,
				unsafe.Pointer(&e.dStageC), unsafe.Pointer(&e.dStageS), unsafe.Pointer(&lms),
				unsafe.Pointer(&e.dXC), unsafe.Pointer(&e.dXS), unsafe.Pointer(&e.dXG),
				unsafe.Pointer(&e.dLMOut), unsafe.Pointer(&r32), unsafe.Pointer(&h32), unsafe.Pointer(&one32)); err != nil {
				return nil, err
			}
			if err := cudaErr("download lm logits", e.d.dtoH(unsafe.Pointer(&e.logitsBuf[rowStart]), e.dLMOut, uintptr(rows*4))); err != nil {
				return nil, err
			}
			runtime.KeepAlive(r32)
		}
	}
	e.profLMNS += int64(time.Since(tLM))
	e.profToks++
	for i := range e.logitsBuf {
		v := float64(e.logitsBuf[i]) * outMult
		if capVal > 0 {
			v = capVal * math.Tanh(v/capVal)
		}
		e.logitsBuf[i] = float32(v)
	}
	runtime.KeepAlive(h32)
	runtime.KeepAlive(q32)
	runtime.KeepAlive(kv32)
	runtime.KeepAlive(i32)
	runtime.KeepAlive(one32)
	runtime.KeepAlive(lms)
	return e.logitsBuf, nil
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
	rng := rand.New(rand.NewSource(42))
	e.Reset()

	tPrefill := time.Now()
	var logits []float32
	var err error
	for _, id := range promptIDs {
		logits, err = e.ForwardToken(id)
		if err != nil {
			return nil, e.stats, err
		}
	}
	prefillDur := time.Since(tPrefill)

	eosID := e.cfg.TextConfig.EOSTokenID
	gen := make([]int, 0, maxTok)
	tDecode := time.Now()
	for i := 0; i < maxTok; i++ {
		tok := sampleToken(logits, opts.Temperature, opts.TopP, rng)
		gen = append(gen, tok)
		if opts.OnToken != nil {
			opts.OnToken(tok)
		}
		if tok == eosID || tok == 200008 {
			break
		}
		if i+1 < maxTok {
			logits, err = e.ForwardToken(tok)
			if err != nil {
				return gen, e.stats, err
			}
		}
	}
	decodeDur := time.Since(tDecode)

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
	if e.profToks > 0 {
		n := float64(e.profToks) * float64(time.Millisecond)
		st.AttnMSPerTok = float64(e.profAttnNS) / n
		st.FFNMSPerTok = float64(e.profFFNNS) / n
		st.LMHeadMSPerTok = float64(e.profLMNS) / n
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
		e.dStageC, e.dStageS, e.dLMOut,
		e.dIn, e.dOutH, e.dOutQ, e.dOutK, e.dOutV, e.dOutGate, e.dAct, e.dCoeff,
		e.dXC, e.dXS, e.dXG, e.dQC, e.dQS, e.dQG, e.dActC, e.dActS, e.dActG,
	} {
		if ptr != 0 {
			_ = e.d.free(ptr)
		}
	}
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
