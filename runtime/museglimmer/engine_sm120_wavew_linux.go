//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"fmt"
	"math"
	"os"
	"runtime"
	"slices"
	"sync"
	"unsafe"
)

type slotGraphKey struct {
	dBX, dSlotMeta, dBLMOut uint64
	kvPtr0                  uint64
	slotCapFull             int
	slotCapSlide            int
	slotPrefill             bool
	isSpec                  bool
	batch                   int
}

type slotGraphEntry struct {
	exec     uintptr
	disabled bool
}

var (
	slotGraphsMu sync.Mutex
	slotGraphs   = make(map[*SM120Engine]map[slotGraphKey]*slotGraphEntry)
)

func (e *SM120Engine) canUseSlotGraph(B int, isSpec bool) bool {
	if e.PagedKVEnabled() {
		return false
	}
	if !e.d.hasGraphs || e.stream == 0 || e.cpuLayers > 0 || !e.lmOnGPU || e.spillPipe.isActive() {
		return false
	}
	if os.Getenv("EOS_GLIMMER_NO_SLOT_GRAPH") == "1" {
		return false
	}
	if e.dBX == 0 || e.dSlotMeta == 0 {
		return false
	}
	if !isSpec {
		if B != 2 && B != 4 && B != 8 {
			return false
		}
		if e.dBLMOut == 0 || e.dArgmaxBS1Vals == 0 || e.dArgmaxBS1Idx == 0 || e.dBestIDs == 0 {
			return false
		}
	}
	for li := range e.layers {
		if !e.devLayers[li].onGPU {
			return false
		}
	}
	return true
}

func (e *SM120Engine) slotGraphKeyFor(B int, isSpec bool) slotGraphKey {
	var kv0 uint64
	if len(e.devLayers) > 0 {
		if e.devLayers[0].isQ4KV {
			kv0 = e.devLayers[0].kCodes
		} else {
			kv0 = e.devLayers[0].kCache
		}
	}
	return slotGraphKey{
		dBX:          e.dBX,
		dSlotMeta:    e.dSlotMeta,
		dBLMOut:      e.dBLMOut,
		kvPtr0:       kv0,
		slotCapFull:  e.slotCapFull,
		slotCapSlide: e.slotCapSlide,
		slotPrefill:  e.slotPrefill,
		isSpec:       isSpec,
		batch:        B,
	}
}

func (e *SM120Engine) ensureSlotGraph(B int, isSpec bool, record func() error) uintptr {
	key := e.slotGraphKeyFor(B, isSpec)
	slotGraphsMu.Lock()
	em := slotGraphs[e]
	if em != nil {
		if entry, ok := em[key]; ok {
			slotGraphsMu.Unlock()
			if entry.disabled {
				return 0
			}
			return entry.exec
		}
		// Evict stale entries for the same (isSpec, batch) whose device pointers changed.
		for k, entry := range em {
			if k.isSpec == isSpec && k.batch == B {
				if entry.exec != 0 {
					_ = e.d.graphExecDest(entry.exec)
				}
				delete(em, k)
			}
		}
	}
	slotGraphsMu.Unlock()

	label := fmt.Sprintf("slot_b%d", B)
	if isSpec {
		label = fmt.Sprintf("spec_slot_b%d", B)
	}
	if err := cudaErr("cuStreamBeginCapture_v2("+label+")", e.d.beginCapture(e.stream, cuStreamCaptureThread)); err != nil {
		slotGraphsMu.Lock()
		if slotGraphs[e] == nil {
			slotGraphs[e] = make(map[slotGraphKey]*slotGraphEntry)
		}
		slotGraphs[e][key] = &slotGraphEntry{disabled: true}
		slotGraphsMu.Unlock()
		return 0
	}
	stepErr := record()
	var graph uintptr
	endErr := cudaErr("cuStreamEndCapture("+label+")", e.d.endCapture(e.stream, &graph))
	if stepErr != nil || endErr != nil || graph == 0 {
		if graph != 0 {
			_ = e.d.graphDestroy(graph)
		}
		slotGraphsMu.Lock()
		if slotGraphs[e] == nil {
			slotGraphs[e] = make(map[slotGraphKey]*slotGraphEntry)
		}
		slotGraphs[e][key] = &slotGraphEntry{disabled: true}
		slotGraphsMu.Unlock()
		return 0
	}
	var exec uintptr
	instErr := cudaErr("cuGraphInstantiateWithFlags("+label+")", e.d.graphInst(&exec, graph, 0))
	_ = e.d.graphDestroy(graph)
	if instErr != nil || exec == 0 {
		if exec != 0 {
			_ = e.d.graphExecDest(exec)
		}
		slotGraphsMu.Lock()
		if slotGraphs[e] == nil {
			slotGraphs[e] = make(map[slotGraphKey]*slotGraphEntry)
		}
		slotGraphs[e][key] = &slotGraphEntry{disabled: true}
		slotGraphsMu.Unlock()
		return 0
	}
	slotGraphsMu.Lock()
	if slotGraphs[e] == nil {
		slotGraphs[e] = make(map[slotGraphKey]*slotGraphEntry)
	}
	slotGraphs[e][key] = &slotGraphEntry{exec: exec}
	slotGraphsMu.Unlock()
	return exec
}

// ensurePrefillBuffers lazily allocates the B=64/128 prefill tile arena on first
// prompt > 8 tokens, halving automatically if free VRAM is tight.
func (e *SM120Engine) ensurePrefillBuffers() int {
	if e.prefillAllocB > glimmerMaxBatch {
		return e.prefillAllocB
	}
	var freeB, totalB uintptr
	if e.d.memInfo(&freeB, &totalB) != 0 {
		return glimmerMaxBatch
	}
	// Reserve 96 MiB headroom above prefill arena for driver/graph metadata.
	const headroom = uint64(96 << 20)
	cand := e.prefillMaxB
	for cand > glimmerMaxBatch {
		need := uint64(cand*(2*e.hidden*4+e.hidden*4+2*e.qDim*4+2*e.kvDim*4+e.qDim*4+e.inter*4+4) +
			cand*(e.hidden/2+e.hidden/16+4+e.qDim/2+e.qDim/16+4+e.inter/2+e.inter/16+4))
		if uint64(freeB) > need+headroom {
			break
		}
		cand /= 2
	}
	if cand <= glimmerMaxBatch {
		return glimmerMaxBatch
	}
	alloc := func(dst *uint64, n int) error {
		if err := cudaErr("prefill alloc", e.d.alloc(dst, uintptr(n))); err != nil {
			return err
		}
		e.gpuUsedB += int64(n)
		return nil
	}
	freeAll := func() {
		for _, p := range []*uint64{
			&e.dPX, &e.dPNorm, &e.dPOutH, &e.dPOutQ, &e.dPOutK, &e.dPOutV, &e.dPOutGate, &e.dPAttn, &e.dPAct, &e.dPCoeff,
			&e.dPXC, &e.dPXS, &e.dPXG, &e.dPActC, &e.dPActS, &e.dPActG,
		} {
			if *p != 0 {
				_ = e.d.free(*p)
				*p = 0
			}
		}
	}
	for _, ab := range []struct {
		p *uint64
		n int
	}{
		{&e.dPX, cand * e.hidden * 4},
		{&e.dPNorm, cand * e.hidden * 4},
		{&e.dPOutH, cand * e.hidden * 4},
		{&e.dPOutQ, cand * e.qDim * 4},
		{&e.dPOutK, cand * e.kvDim * 4},
		{&e.dPOutV, cand * e.kvDim * 4},
		{&e.dPOutGate, cand * e.qDim * 4},
		{&e.dPAttn, cand * e.qDim * 4},
		{&e.dPAct, cand * e.inter * 4},
		{&e.dPCoeff, cand * 4},
		{&e.dPXC, cand * (e.hidden / 2)},
		{&e.dPXS, cand * (e.hidden / 16)},
		{&e.dPXG, cand * 4},

		{&e.dPActC, cand * (e.inter / 2)},
		{&e.dPActS, cand * (e.inter / 16)},
		{&e.dPActG, cand * 4},
	} {
		if err := alloc(ab.p, ab.n); err != nil {
			freeAll()
			return glimmerMaxBatch
		}
	}
	ones := make([]float32, cand)
	for i := range ones {
		ones[i] = 1.0
	}
	if err := cudaErr("upload pcoeff", e.d.htoD(e.dPCoeff, unsafe.Pointer(&ones[0]), uintptr(cand*4))); err != nil {
		freeAll()
		return glimmerMaxBatch
	}
	runtime.KeepAlive(ones)
	e.pxBuf = make([]float32, cand*e.hidden)
	e.prefillAllocB = cand
	e.statsMu.Lock()
	e.stats.PrefillBatch = cand
	e.stats.GPUUsedMiB = float64(e.gpuUsedB) / (1024 * 1024)
	e.statsMu.Unlock()
	return cand
}

// runPrefillBatchGPU runs up to prefillAllocB (64/128) tokens simultaneously across
// all layers with BF16 attention inputs and NVFP4 feed-forward activations.
func (e *SM120Engine) runPrefillBatchGPU(tokens []int, basePos int, overrides map[int][]float32, overrideOff int) error {
	return e.runPrefillTile(tokens, basePos, overrides, overrideOff, -1)
}

// A negative slot selects the single-sequence cache. In a serving slot,
// rebase the KV pointers, leaving rotary positions local to the request.
func (e *SM120Engine) runPrefillTile(tokens []int, basePos int, overrides map[int][]float32, overrideOff, slot int) error {
	B := len(tokens)
	if B < 1 || B > e.prefillAllocB {
		return fmt.Errorf("prefill batch %d out of range [1,%d]", B, e.prefillAllocB)
	}
	if slot >= 0 && (slot >= e.maxBatchSlots || basePos < 0 || basePos > e.slotTileLimit(B)-B) {
		return fmt.Errorf("glimmer: prefill tile exceeds slot KV partition")
	}
	for b, tok := range tokens {
		if ov, ok := overrides[overrideOff+b]; ok && len(ov) == e.hidden {
			copy(e.pxBuf[b*e.hidden:(b+1)*e.hidden], ov)
			continue
		}
		if err := e.dequantEmbedRow(e.pxBuf[b*e.hidden:(b+1)*e.hidden], tok); err != nil {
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
	if err := e.htoDStream(activeStream, e.dPX, unsafe.Pointer(&e.pxBuf[0]), uintptr(B*e.hidden*4)); err != nil {
		return err
	}

	h32, q32, kv32, i32 := int32(e.hidden), int32(e.qDim), int32(e.kvDim), int32(e.inter)
	one32, zero32, b32 := int32(1), int32(0), int32(B)
	nQ32, nKV32, hd32 := int32(e.nQ), int32(e.nKV), int32(e.headDim)
	basePos32 := int32(basePos)
	maxRoPE32 := int32(e.maxRoPEPos)
	maxSlots32, sw32 := int32(e.maxFullSlots), int32(e.slidingWindow)
	if slot >= 0 {
		maxSlots32, sw32 = int32(e.slotCapFull), int32(e.slotCapSlide)
	}
	window32 := min(sw32, int32(e.slidingWindow))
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
		unsafe.Pointer(&e.dPX), unsafe.Pointer(&nullPtr), unsafe.Pointer(&e.dPX),
		unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&zero32), unsafe.Pointer(&zero32)); err != nil {
		return err
	}

	useB64 := B >= 16 && e.b64Ops != nil && e.fusion.AllPromoted
	useBK128RM := B >= 16 && e.bk128Ops != nil && e.fusion.AllPromoted && e.hidden%128 == 0 && e.qDim%128 == 0 && e.inter%128 == 0
	var kGateUpPrefill, kDownPrefill uintptr
	if useBK128RM {
		kGateUpPrefill = e.bk128Ops.kGateUpB64BK128RM
		kDownPrefill = e.bk128Ops.kDownB64BK128RM
	} else if useB64 {
		kGateUpPrefill = e.b64Ops.kGateUpB64
		kDownPrefill = e.b64Ops.kDownB64
	}
	useTile64 := useBK128RM || useB64
	gy := uint32((B + 7) / 8)
	gy64 := uint32((B + 63) / 64)
	hBlocks := uint32((e.hidden + 15) / 16)
	iBlocks := uint32((e.inter + 15) / 16)
	hBlocks64 := uint32((e.hidden + 63) / 64)
	iBlocks32 := uint32((e.inter + 31) / 32)

	useFA2 := B >= 16 && e.headDim == 128 && e.nKV > 0 && e.nQ%e.nKV == 0 && e.fa2Ops != nil && os.Getenv("EOS_GLIMMER_CUDA_FA2") != "0"
	var fa2GX, fa2GY uint32
	if useFA2 {
		gqa := e.nQ / e.nKV
		fa2GX = uint32(e.nKV * ((gqa + 3) / 4))
		fa2GY = uint32((B + 3) / 4)
	}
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
		if slot >= 0 {
			local := e.slotLayer(li, slot)
			local.q, local.k, local.v, local.gate, local.o = dl.q, dl.k, dl.v, dl.gate, dl.o
			local.mlpGate, local.mlpUp, local.mlpDown = dl.mlpGate, dl.mlpUp, dl.mlpDown
			dl = &local
		}
		isSlid32 := int32(0)
		if dl.isSliding {
			isSlid32 = 1
		}
		ropeT := dl.ropeTheta
		mgs, mus, mds := dl.mlpGate.scale2, dl.mlpUp.scale2, dl.mlpDown.scale2

		if err := e.launchOn(activeStream, e.ops.kRMSNormBatch, 1, uint32(B), 256,
			unsafe.Pointer(&e.dPX), unsafe.Pointer(&dl.inputNorm), unsafe.Pointer(&e.dPNorm),
			unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&one32), unsafe.Pointer(&one32)); err != nil {
			return err
		}
		if err := e.attentionQKVGate(activeStream, dl, e.dPNorm, e.dPOutQ, e.dPOutK, e.dPOutV, e.dPOutGate, q32, kv32, h32, b32); err != nil {
			return err
		}
		if dl.isQ4KV {
			if err := e.launchOn(activeStream, e.ops.kQKNormRoPEQ4Batch, uint32(e.nQ+e.nKV), uint32(B), 32,
				unsafe.Pointer(&e.dPOutQ), unsafe.Pointer(&e.dPOutK), unsafe.Pointer(&e.dPOutV),
				unsafe.Pointer(&dl.kCodes), unsafe.Pointer(&dl.kScales), unsafe.Pointer(&dl.vCodes), unsafe.Pointer(&dl.vScales),
				unsafe.Pointer(&e.dRoPECosSin), unsafe.Pointer(&maxRoPE32),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&basePos32), unsafe.Pointer(&maxSlots32),
				unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&preEps)); err != nil {
				return err
			}
			if useFA2 {
				if err := e.launchOn(activeStream, e.fa2Ops.kQ4, fa2GX, fa2GY, 128,
					unsafe.Pointer(&e.dPOutQ), unsafe.Pointer(&e.dPOutGate),
					unsafe.Pointer(&dl.kCodes), unsafe.Pointer(&dl.kScales), unsafe.Pointer(&dl.vCodes), unsafe.Pointer(&dl.vScales),
					unsafe.Pointer(&e.dPAttn),
					unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
					unsafe.Pointer(&b32), unsafe.Pointer(&basePos32), unsafe.Pointer(&maxSlots32),
					unsafe.Pointer(&attnScale)); err != nil {
					return err
				}
			} else if err := e.launchOn(activeStream, e.ops.kGQAPrefillBatchQ4, uint32(e.nQ), uint32(B), 32,
				unsafe.Pointer(&e.dPOutQ), unsafe.Pointer(&e.dPOutGate),
				unsafe.Pointer(&dl.kCodes), unsafe.Pointer(&dl.kScales), unsafe.Pointer(&dl.vCodes), unsafe.Pointer(&dl.vScales),
				unsafe.Pointer(&e.dPAttn),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&basePos32), unsafe.Pointer(&maxSlots32),
				unsafe.Pointer(&attnScale)); err != nil {
				return err
			}
		} else {
			if err := e.launchOn(activeStream, e.ops.kQKNormRoPEBatch, uint32(e.nQ+e.nKV), uint32(B), uint32(e.headDim),
				unsafe.Pointer(&e.dPOutQ), unsafe.Pointer(&e.dPOutK), unsafe.Pointer(&e.dPOutV),
				unsafe.Pointer(&dl.kCache), unsafe.Pointer(&dl.vCache),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&basePos32), unsafe.Pointer(&maxSlots32), unsafe.Pointer(&isSlid32), unsafe.Pointer(&sw32),
				unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&preEps)); err != nil {
				return err
			}
			if useFA2 {
				if err := e.launchOn(activeStream, e.fa2Ops.kF16, fa2GX, fa2GY, 128,
					unsafe.Pointer(&e.dPOutQ), unsafe.Pointer(&e.dPOutGate),
					unsafe.Pointer(&dl.kCache), unsafe.Pointer(&dl.vCache), unsafe.Pointer(&e.dPAttn),
					unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
					unsafe.Pointer(&b32), unsafe.Pointer(&basePos32), unsafe.Pointer(&maxSlots32), unsafe.Pointer(&isSlid32), unsafe.Pointer(&window32),
					unsafe.Pointer(&sw32), unsafe.Pointer(&attnScale)); err != nil {
					return err
				}
			} else if err := e.launchOn(activeStream, e.ops.kGQAPrefillBatch, uint32(e.nQ), uint32(B), 32,
				unsafe.Pointer(&e.dPOutQ), unsafe.Pointer(&e.dPOutGate),
				unsafe.Pointer(&dl.kCache), unsafe.Pointer(&dl.vCache), unsafe.Pointer(&e.dPAttn),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&basePos32), unsafe.Pointer(&maxSlots32), unsafe.Pointer(&isSlid32), unsafe.Pointer(&window32),
				unsafe.Pointer(&sw32), unsafe.Pointer(&attnScale)); err != nil {
				return err
			}
		}
		if err := e.projectAttention(activeStream, dl.o, e.dPAttn, e.dPOutH, h32, q32, b32); err != nil {
			return err
		}
		if err := e.launchOn(activeStream, e.ops.kPostAddBatch, 1, uint32(B), 256,
			unsafe.Pointer(&e.dPOutH), unsafe.Pointer(&dl.postAttnNorm), unsafe.Pointer(&e.dPX),
			unsafe.Pointer(&h32), unsafe.Pointer(&postEps)); err != nil {
			return err
		}
		if err := e.launchOn(activeStream, e.ops.kRMSNormBatch, 1, uint32(B), 256,
			unsafe.Pointer(&e.dPX), unsafe.Pointer(&dl.preFFNNorm), unsafe.Pointer(&e.dPNorm),
			unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&one32), unsafe.Pointer(&one32)); err != nil {
			return err
		}
		if dl.mlpTQ3 {
			if err := e.launchTQ3MLP(activeStream, dl, e.dPNorm, e.dPAct, e.dPOutH, B); err != nil {
				return err
			}
		} else {
			if err := e.launchOn(activeStream, e.kQuant, 1, uint32(B), 256,
				unsafe.Pointer(&e.dPNorm), unsafe.Pointer(&e.dPXC), unsafe.Pointer(&e.dPXS), unsafe.Pointer(&e.dPXG), unsafe.Pointer(&h32)); err != nil {
				return err
			}
			if useTile64 {
				if err := e.launchOn(activeStream, kGateUpPrefill, iBlocks32, gy64, 256,
					unsafe.Pointer(&dl.mlpGate.codes), unsafe.Pointer(&dl.mlpGate.scales), unsafe.Pointer(&mgs),
					unsafe.Pointer(&dl.mlpUp.codes), unsafe.Pointer(&dl.mlpUp.scales), unsafe.Pointer(&mus),
					unsafe.Pointer(&e.dPXC), unsafe.Pointer(&e.dPXS), unsafe.Pointer(&e.dPXG),
					unsafe.Pointer(&e.dPAct), unsafe.Pointer(&i32), unsafe.Pointer(&h32), unsafe.Pointer(&b32)); err != nil {
					return err
				}
				if err := e.launchOn(activeStream, e.kQuant, 1, uint32(B), 256,
					unsafe.Pointer(&e.dPAct), unsafe.Pointer(&e.dPActC), unsafe.Pointer(&e.dPActS), unsafe.Pointer(&e.dPActG), unsafe.Pointer(&i32)); err != nil {
					return err
				}
				if err := e.launchOn(activeStream, kDownPrefill, hBlocks64, gy64, 256,
					unsafe.Pointer(&dl.mlpDown.codes), unsafe.Pointer(&dl.mlpDown.scales), unsafe.Pointer(&mds),
					unsafe.Pointer(&e.dPActC), unsafe.Pointer(&e.dPActS), unsafe.Pointer(&e.dPActG),
					unsafe.Pointer(&e.dPCoeff), unsafe.Pointer(&e.dPOutH),
					unsafe.Pointer(&h32), unsafe.Pointer(&i32), unsafe.Pointer(&b32), unsafe.Pointer(&one32)); err != nil {
					return err
				}
			} else {
				if err := e.launchOn(activeStream, e.kGateUp, iBlocks, gy, 128,
					unsafe.Pointer(&dl.mlpGate.codes), unsafe.Pointer(&dl.mlpGate.scales), unsafe.Pointer(&mgs),
					unsafe.Pointer(&dl.mlpUp.codes), unsafe.Pointer(&dl.mlpUp.scales), unsafe.Pointer(&mus),
					unsafe.Pointer(&e.dPXC), unsafe.Pointer(&e.dPXS), unsafe.Pointer(&e.dPXG),
					unsafe.Pointer(&e.dPAct), unsafe.Pointer(&i32), unsafe.Pointer(&h32), unsafe.Pointer(&b32)); err != nil {
					return err
				}
				if err := e.launchOn(activeStream, e.kQuant, 1, uint32(B), 256,
					unsafe.Pointer(&e.dPAct), unsafe.Pointer(&e.dPActC), unsafe.Pointer(&e.dPActS), unsafe.Pointer(&e.dPActG), unsafe.Pointer(&i32)); err != nil {
					return err
				}
				if err := e.launchOn(activeStream, e.kDown, hBlocks, gy, 128,
					unsafe.Pointer(&dl.mlpDown.codes), unsafe.Pointer(&dl.mlpDown.scales), unsafe.Pointer(&mds),
					unsafe.Pointer(&e.dPActC), unsafe.Pointer(&e.dPActS), unsafe.Pointer(&e.dPActG),
					unsafe.Pointer(&e.dPCoeff), unsafe.Pointer(&e.dPOutH),
					unsafe.Pointer(&h32), unsafe.Pointer(&i32), unsafe.Pointer(&b32), unsafe.Pointer(&one32)); err != nil {
					return err
				}
			}
		}
		if err := e.launchOn(activeStream, e.ops.kPostAddBatch, 1, uint32(B), 256,
			unsafe.Pointer(&e.dPOutH), unsafe.Pointer(&dl.postFFNNorm), unsafe.Pointer(&e.dPX),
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
				if err := e.captureTap(li, e.dPX, B); err != nil {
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

// Keep every verification row until the target has decided how many to commit.
func (e *SM120Engine) ensureTaps(layerIDs []int) error {
	return e.ensureTapsCap(layerIDs, glimmerMaxBatch)
}

func (e *SM120Engine) ensureTapsCap(layerIDs []int, capRows int) error {
	if len(layerIDs) == 0 {
		return nil
	}
	if capRows < glimmerMaxBatch {
		capRows = glimmerMaxBatch
	}
	if !e.d.hasDtoD {
		return fmt.Errorf("drafter requires device-to-device copies")
	}
	if e.dTaps != 0 && e.tapCapRows >= capRows && slices.Equal(layerIDs, e.tapIDs) {
		return nil
	}
	indices := make(map[int]int, len(layerIDs))
	for i, id := range layerIDs {
		if _, exists := indices[id]; exists || id < 0 || id >= len(e.layers) {
			return fmt.Errorf("invalid or repeated drafter layer %d", id)
		}
		indices[id] = i
	}
	if e.dTaps != 0 {
		if e.prefixGraph != nil {
			e.prefixGraph.Invalidate()
		}
		e.invalidateVerifyGraph8Taps()
		if err := cudaErr("free dTaps", e.d.free(e.dTaps)); err != nil {
			return err
		}
		oldCap := e.tapCapRows
		if oldCap <= 0 {
			oldCap = glimmerMaxBatch
		}
		e.gpuUsedB -= int64(len(e.tapIDs) * oldCap * e.hidden * 4)
		e.dTaps = 0
	}
	bytes := len(layerIDs) * capRows * e.hidden * 4
	if err := cudaErr("alloc dTaps", e.d.alloc(&e.dTaps, uintptr(bytes))); err != nil {
		return err
	}
	e.gpuUsedB += int64(bytes)
	e.tapCapRows = capRows
	e.tapIDs = append([]int(nil), layerIDs...)
	e.tapMap = indices
	e.tapsHost = make([][]float32, len(layerIDs))
	for i := range layerIDs {
		e.tapsHost[i] = make([]float32, e.hidden)
	}
	return nil
}

func (e *SM120Engine) captureTap(layer int, src uint64, rows int) error {
	return e.captureTapOnStream(0, layer, src, rows)
}

func (e *SM120Engine) captureTapOnStream(stream uintptr, layer int, src uint64, rows int) error {
	if !e.captureTaps {
		return nil
	}
	i, ok := e.tapMap[layer]
	if !ok {
		return nil
	}
	capRows := e.tapCapRows
	if capRows <= 0 {
		capRows = glimmerMaxBatch
	}
	if rows < 1 || rows > capRows {
		return fmt.Errorf("invalid tap row count %d (cap %d)", rows, capRows)
	}
	e.tapRow = rows - 1
	dst := e.dTaps + uint64(i*capRows*e.hidden*4)
	nBytes := uintptr(rows * e.hidden * 4)
	if stream != 0 && e.d.dtoDAsync != nil {
		return cudaErr("capture drafter tap async", e.d.dtoDAsync(dst, src, nBytes, stream))
	}
	return cudaErr("capture drafter tap", e.d.dtoD(dst, src, nBytes))
}

func (e *SM120Engine) readTapRowsHost(startRow, count int) ([][][]float32, error) {
	if !e.captureTaps || count <= 0 {
		return nil, nil
	}
	capRows := e.tapCapRows
	if capRows <= 0 {
		capRows = glimmerMaxBatch
	}
	if startRow < 0 || startRow+count > capRows {
		return nil, fmt.Errorf("tap slice [%d:%d] out of range [0,%d)", startRow, startRow+count, capRows)
	}
	nTaps := len(e.tapIDs)
	out := make([][][]float32, count)
	for r := 0; r < count; r++ {
		out[r] = make([][]float32, nTaps)
	}
	tmp := make([]float32, count*e.hidden)
	for ti := 0; ti < nTaps; ti++ {
		src := e.dTaps + uint64((ti*capRows+startRow)*e.hidden*4)
		if err := cudaErr("read drafter taps", e.d.dtoH(unsafe.Pointer(&tmp[0]), src, uintptr(count*e.hidden*4))); err != nil {
			return nil, err
		}
		for r := 0; r < count; r++ {
			row := make([]float32, e.hidden)
			copy(row, tmp[r*e.hidden:(r+1)*e.hidden])
			out[r][ti] = row
		}
	}
	return out, nil
}

func (e *SM120Engine) readTapsHost() ([][]float32, error) {
	if !e.captureTaps {
		return nil, nil
	}
	capRows := e.tapCapRows
	if capRows <= 0 {
		capRows = glimmerMaxBatch
	}
	for i, row := range e.tapsHost {
		src := e.dTaps + uint64((i*capRows+e.tapRow)*e.hidden*4)
		if err := cudaErr("read drafter tap", e.d.dtoH(unsafe.Pointer(&row[0]), src, uintptr(e.hidden*4))); err != nil {
			return nil, err
		}
	}
	return e.tapsHost, nil
}

// ============================================================================
// Wave W5: Multi-Slot Continuous Batching API (implements BatchEngine)
// ============================================================================

func (e *SM120Engine) MaxBatchSlots() int { return e.maxBatchSlots }

func (e *SM120Engine) SlotContextCap() int {
	capFull := e.maxFullSlots / max(1, e.maxBatchSlots)
	return capFull
}

// SlotSlidingCap returns the per-slot sliding window KV ring capacity.
func (e *SM120Engine) SlotSlidingCap() int {
	return e.slotCapSlide
}

// SlotSlidingWindow returns the logical sliding attention window size.
func (e *SM120Engine) SlotSlidingWindow() int {
	return e.slidingWindow
}

// The same allocation also serves single-sequence generation, which needs
// at least one full sliding window. Divide the rest into equal slot rings.
func (e *SM120Engine) tiledSlidingRows() int {
	// At the end of a tile, the first query can still need the previous
	// window minus one row. Reserve room for the remaining new keys.
	ring := e.slidingWindow + max(0, e.prefillMaxB-1)
	return max(e.slidingWindow, min(ring, e.SlotContextCap())*e.maxBatchSlots)
}

func (e *SM120Engine) slotTileLimit(tile int) int {
	if e.slidingWindow > 0 && e.slotCapSlide >= e.slidingWindow+tile-1 {
		return e.slotCapFull
	}
	return min(e.slotCapFull, e.slotCapSlide)
}

func (e *SM120Engine) ResetSlot(slot int) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if slot >= 0 && slot < len(e.slotSeqLens) {
		e.slotSeqLens[slot] = 0
		e.releasePagedSlotLocked(slot)
	}
}

func (e *SM120Engine) ensureMultiSlotState() error {
	if e.multiSlotOn {
		return nil
	}
	if e.dSlotMeta == 0 {
		if err := cudaErr("alloc dSlotMeta", e.d.alloc(&e.dSlotMeta, uintptr(len(e.slotMetaH)*4))); err != nil {
			return err
		}
		e.gpuUsedB += int64(len(e.slotMetaH) * 4)
	}
	if err := e.ensureVerifyBuffers(); err != nil {
		return err
	}
	e.slotCapFull = e.SlotContextCap()
	if e.slotCapFull == 0 {
		return fmt.Errorf("glimmer: context too small for %d slots", e.maxBatchSlots)
	}
	if e.slotPrefill {
		e.slotCapSlide = e.tiledSlidingRows() / e.maxBatchSlots
		e.multiSlotOn = true
		return nil
	}
	// Legacy serial service grows a separate pool if spare VRAM permits.
	e.slotCapSlide = e.slidingWindow / max(1, e.maxBatchSlots)
	var freeB, totalB uintptr
	if e.maxBatchSlots > 1 && e.d.memInfo(&freeB, &totalB) == 0 {
		nSlide := 0
		for _, dl := range e.devLayers {
			if dl.isSliding {
				nSlide++
			}
		}
		need := uint64(nSlide) * uint64(e.maxBatchSlots) * uint64(e.slidingWindow*e.kvDim*2*2)
		if uint64(freeB) > need+uint64(128<<20) {
			e.slotSlideK = make([]uint64, len(e.devLayers))
			e.slotSlideV = make([]uint64, len(e.devLayers))
			perBytes := e.maxBatchSlots * e.slidingWindow * e.kvDim * 2
			ok := true
			for li, dl := range e.devLayers {
				if !dl.isSliding {
					continue
				}
				if e.d.alloc(&e.slotSlideK[li], uintptr(perBytes)) != 0 {
					ok = false
					break
				}
				if e.d.alloc(&e.slotSlideV[li], uintptr(perBytes)) != 0 {
					ok = false
					break
				}
			}
			if ok {
				e.slotCapSlide = e.slidingWindow
				e.gpuUsedB += int64(need)
				e.statsMu.Lock()
				e.stats.GPUUsedMiB = float64(e.gpuUsedB) / (1024 * 1024)
				e.statsMu.Unlock()
			} else {
				for li := range e.slotSlideK {
					if e.slotSlideK[li] != 0 {
						_ = e.d.free(e.slotSlideK[li])
						e.slotSlideK[li] = 0
					}
					if e.slotSlideV[li] != 0 {
						_ = e.d.free(e.slotSlideV[li])
						e.slotSlideV[li] = 0
					}
				}
				e.slotSlideK = nil
				e.slotSlideV = nil
			}
		}
	}
	e.multiSlotOn = true
	return nil
}

func (e *SM120Engine) slotSlidingKV(li int) (uint64, uint64, int) {
	if e.slotSlideK != nil && e.slotSlideK[li] != 0 {
		return e.slotSlideK[li], e.slotSlideV[li], e.slidingWindow
	}
	return e.devLayers[li].kCache, e.devLayers[li].vCache, e.slotCapSlide
}

// slotLayer returns a copy so the next slot always starts from the base
// pointers. Q4 uses one packed byte per two coordinates and FP16 block scales.
func (e *SM120Engine) slotLayer(li, slot int) devLayer {
	dl := e.devLayers[li]
	rows := slot * e.slotCapFull
	if dl.isSliding {
		dl.kCache, dl.vCache, _ = e.slotSlidingKV(li)
		rows = slot * e.slotCapSlide
	}
	if dl.isQ4KV {
		codes := uint64(rows * e.nKV * 64)
		scales := uint64(rows * e.nKV * 8 * 2)
		dl.kCodes += codes
		dl.vCodes += codes
		dl.kScales += scales
		dl.vScales += scales
	} else {
		offset := uint64(rows * e.kvDim * 2)
		dl.kCache += offset
		dl.vCache += offset
	}
	return dl
}

// PrefillSlot prefills a prompt directly into KV partition `slot` and returns the
// first greedy output token. Leaves all other active slots untouched!
func (e *SM120Engine) PrefillSlot(slot int, promptIDs []int, overrides map[int][]float32) (int, error) {
	return e.PrefillSlotReuse(slot, promptIDs, 0, overrides)
}

// PrefillSlotReuse prefills promptIDs into KV partition `slot`, skipping the
// first `reuse` tokens when they are safely resident in the slot's KV cache.
func (e *SM120Engine) PrefillSlotReuse(slot int, promptIDs []int, reuse int, overrides map[int][]float32) (int, error) {
	if slot < 0 || slot >= e.maxBatchSlots {
		return 0, fmt.Errorf("slot %d out of range [0,%d)", slot, e.maxBatchSlots)
	}
	if len(promptIDs) == 0 {
		return 0, fmt.Errorf("promptIDs is empty")
	}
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

	if err := e.ensureMultiSlotState(); err != nil {
		return 0, err
	}
	e.lastSeqTokens = nil
	e.lastKVLen = 0
	off := 0
	if reuse > 0 && reuse < len(promptIDs) && len(overrides) == 0 {
		if okReuse, ok := ComputeLongPrefixReuse(e.slotSeqLens[slot], e.slotCapSlide, e.slidingWindow, e.slotCapFull, reuse, 0, 0, false); ok && okReuse == reuse {
			off = reuse
			e.slotSeqLens[slot] = reuse
		} else {
			e.slotSeqLens[slot] = 0
		}
	} else {
		e.slotSeqLens[slot] = 0
	}
	// The sliding ring has space for a full tile. When the full-attention
	// cache wraps, switch to the one-token path to avoid overwriting history.
	if e.slotPrefill && len(promptIDs)-off >= 2 {
		if tile := e.ensurePrefillBuffers(); tile > glimmerMaxBatch {
			limit := min(len(promptIDs), e.slotTileLimit(tile))
			for off < limit {
				n := min(tile, limit-off)
				if n == 1 {
					break
				}
				if err := e.runPrefillTile(promptIDs[off:off+n], off, overrides, off, slot); err != nil {
					return 0, err
				}
				off += n
				e.slotSeqLens[slot] = off
				if off == len(promptIDs) {
					return e.runLMHeadFromRow(e.dPX+uint64((n-1)*e.hidden*4), true, false)
				}
			}
		}
	}
	var lastTok int
	for i := off; i < len(promptIDs); i++ {
		tok := promptIDs[i]
		ov := map[int][]float32(nil)
		if v, ok := overrides[i]; ok {
			ov = map[int][]float32{0: v}
		}
		toks, err := e.stepBatchSlotsLocked([]int{slot}, []int{tok}, i == len(promptIDs)-1, ov)
		if err != nil {
			return 0, err
		}
		if i == len(promptIDs)-1 {
			lastTok = toks[0]
		}
	}
	return lastTok, nil
}

// StepBatchSlots advances up to maxBatchSlots active users simultaneously in ONE
// single 52-layer SM 12.0 NVFP4 _b8 Tensor Core forward pass!
func (e *SM120Engine) StepBatchSlots(slots []int, tokenIDs []int) ([]int, error) {
	if len(slots) == 0 || len(slots) != len(tokenIDs) {
		return nil, fmt.Errorf("invalid StepBatchSlots args")
	}
	var seen uint32
	for _, slot := range slots {
		if slot < 0 || slot >= e.maxBatchSlots || seen&(1<<slot) != 0 {
			return nil, fmt.Errorf("invalid or duplicate slot %d", slot)
		}
		seen |= 1 << slot
	}
	if len(slots) > e.maxBatchSlots {
		return nil, fmt.Errorf("batch %d exceeds maxBatchSlots %d", len(slots), e.maxBatchSlots)
	}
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

	if err := e.ensureMultiSlotState(); err != nil {
		return nil, err
	}
	e.lastSeqTokens = nil
	e.lastKVLen = 0
	return e.stepBatchSlotsLocked(slots, tokenIDs, true, nil)
}

func (e *SM120Engine) stepBatchSlotsLocked(slots []int, tokenIDs []int, runLMHead bool, overrides map[int][]float32) ([]int, error) {
	B := len(slots)
	for b := 0; b < B; b++ {
		if ov, ok := overrides[b]; ok && len(ov) == e.hidden {
			copy(e.bxBuf[b*e.hidden:(b+1)*e.hidden], ov)
		} else if err := e.dequantEmbedRow(e.bxBuf[b*e.hidden:(b+1)*e.hidden], tokenIDs[b]); err != nil {
			return nil, err
		}
	}

	// Upload both address tables once per decode step. Switching between
	// sliding and full attention then only changes a kernel argument.
	slideMeta, fullMeta := e.slotMetaH[:2*B], e.slotMetaH[2*B:4*B]
	for b, s := range slots {
		pos := int32(e.slotSeqLens[s])
		slideMeta[2*b], slideMeta[2*b+1] = int32(s*e.slotCapSlide), pos
		fullMeta[2*b], fullMeta[2*b+1] = int32(s*e.slotCapFull), pos
	}
	if e.PagedKVEnabled() {
		if st := pagedKVStateFor(e); st != nil {
			posSlice := make([]int, B)
			for b, s := range slots {
				posSlice[b] = e.slotSeqLens[s]
			}
			activeStream := e.spillPipe.computeStreamHandle()
			if err := e.preparePagedWritesLocked(st, activeStream, slots, posSlice); err != nil {
				return nil, err
			}
		}
	}

	if runLMHead && e.canUseSlotGraph(B, false) {
		if g := e.ensureSlotGraph(B, false, func() error {
			return e.stepBatchSlotsBodyOnStream(e.stream, B, true)
		}); g != 0 {
			if err := e.htoDStream(e.stream, e.dBX, unsafe.Pointer(&e.bxBuf[0]), uintptr(B*e.hidden*4)); err != nil {
				return nil, err
			}
			if err := e.htoDStream(e.stream, e.dSlotMeta, unsafe.Pointer(&e.slotMetaH[0]), uintptr(4*B*4)); err != nil {
				return nil, err
			}
			if err := cudaErr("cuGraphLaunch(slot)", e.d.graphLaunch(g, e.stream)); err != nil {
				return nil, err
			}
			if err := e.dtoHStream(e.stream, unsafe.Pointer(&e.bestIDBuf[0]), e.dBestIDs, uintptr(B*4)); err != nil {
				return nil, err
			}
			for b := 0; b < B; b++ {
				e.slotSeqLens[slots[b]]++
			}
			runtime.KeepAlive(slideMeta)
			runtime.KeepAlive(fullMeta)
			out := make([]int, B)
			for b := 0; b < B; b++ {
				out[b] = int(e.bestIDBuf[b])
			}
			return out, nil
		}
	}

	if err := e.htoDStream(0, e.dBX, unsafe.Pointer(&e.bxBuf[0]), uintptr(B*e.hidden*4)); err != nil {
		return nil, err
	}
	activeStream := e.spillPipe.computeStreamHandle()
	if activeStream != 0 {
		if err := e.spillPipe.beginPass(&e.d, e.layers); err != nil {
			return nil, err
		}
		defer func() { _ = e.spillPipe.syncPass(&e.d) }()
	}
	if err := e.htoDStream(activeStream, e.dSlotMeta, unsafe.Pointer(&e.slotMetaH[0]), uintptr(4*B*4)); err != nil {
		return nil, err
	}
	if err := e.stepBatchSlotsBodyOnStream(activeStream, B, runLMHead); err != nil {
		return nil, err
	}
	for b := 0; b < B; b++ {
		e.slotSeqLens[slots[b]]++
	}
	if !runLMHead {
		return nil, nil
	}
	if activeStream != 0 {
		if err := e.spillPipe.syncPass(&e.d); err != nil {
			return nil, err
		}
	}
	if err := cudaErr("download slot bestIDs", e.d.dtoH(unsafe.Pointer(&e.bestIDBuf[0]), e.dBestIDs, uintptr(B*4))); err != nil {
		return nil, err
	}
	runtime.KeepAlive(slideMeta)
	runtime.KeepAlive(fullMeta)
	out := make([]int, B)
	for b := 0; b < B; b++ {
		out[b] = int(e.bestIDBuf[b])
	}
	return out, nil
}

func (e *SM120Engine) stepBatchSlotsBodyOnStream(activeStream uintptr, B int, runLMHead bool) error {
	// Use identical projection arithmetic as requests enter and leave
	// a continuous batch. Otherwise a one-row GEMV can round differently.
	project := e.projectAttention
	if e.slotPrefill {
		project = e.projectGEMV
	}
	h32, q32, kv32, i32, v32 := int32(e.hidden), int32(e.qDim), int32(e.kvDim), int32(e.inter), int32(e.vocab)
	one32, zero32, b32 := int32(1), int32(0), int32(B)
	nQ32, nKV32, hd32 := int32(e.nQ), int32(e.nKV), int32(e.headDim)
	maxRoPE32 := int32(e.maxRoPEPos)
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
		meta := e.dSlotMeta
		if !dl.isSliding {
			meta += uint64(B * 8)
		}
		ropeT := dl.ropeTheta
		mgs, mus, mds := dl.mlpGate.scale2, dl.mlpUp.scale2, dl.mlpDown.scale2

		if err := e.launchOn(activeStream, e.ops.kRMSNormBatch, 1, uint32(B), 256,
			unsafe.Pointer(&e.dBX), unsafe.Pointer(&dl.inputNorm), unsafe.Pointer(&e.dBNorm),
			unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&one32), unsafe.Pointer(&one32)); err != nil {
			return err
		}
		if err := projectQKVGate(project, activeStream, dl, e.dBNorm, e.dBOutQ, e.dBOutK, e.dBOutV, e.dBOutGate, q32, kv32, h32, b32); err != nil {
			return err
		}

		if !dl.isSliding && e.PagedKVEnabled() {
			if st := pagedKVStateFor(e); st != nil {
				if err := e.launchPagedFullAttnLocked(st, activeStream, dl,
					e.dBOutQ, e.dBOutK, e.dBOutV, e.dBOutGate, e.dBAttn,
					B, nQ32, nKV32, hd32, maxRoPE32, ropeT, qkScale, preEps, attnScale); err != nil {
					return err
				}
			}
		} else if dl.isQ4KV {
			cap32 := int32(e.slotCapFull)
			if err := e.launchOn(activeStream, e.ops.kQKNormRoPEQ4Multislot, uint32(e.nQ+e.nKV), uint32(B), 32,
				unsafe.Pointer(&e.dBOutQ), unsafe.Pointer(&e.dBOutK), unsafe.Pointer(&e.dBOutV),
				unsafe.Pointer(&dl.kCodes), unsafe.Pointer(&dl.kScales), unsafe.Pointer(&dl.vCodes), unsafe.Pointer(&dl.vScales),
				unsafe.Pointer(&e.dRoPECosSin), unsafe.Pointer(&maxRoPE32),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&meta), unsafe.Pointer(&cap32),
				unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&preEps)); err != nil {
				return err
			}
			if err := e.launchOn(activeStream, e.ops.kGQADecodeQ4Multislot, uint32(e.nQ), uint32(B), 32,
				unsafe.Pointer(&e.dBOutQ), unsafe.Pointer(&e.dBOutGate),
				unsafe.Pointer(&dl.kCodes), unsafe.Pointer(&dl.kScales), unsafe.Pointer(&dl.vCodes), unsafe.Pointer(&dl.vScales),
				unsafe.Pointer(&e.dBAttn),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&meta), unsafe.Pointer(&cap32),
				unsafe.Pointer(&attnScale)); err != nil {
				return err
			}
			runtime.KeepAlive(cap32)
		} else {
			kc, vc, sCap := dl.kCache, dl.vCache, e.slotCapFull
			if dl.isSliding {
				kc, vc, sCap = e.slotSlidingKV(li)
			}
			cap32 := int32(sCap)
			window32 := cap32
			if dl.isSliding {
				window32 = min(cap32, int32(e.slidingWindow))
			}
			if err := e.launchOn(activeStream, e.ops.kQKNormRoPEMultislot, uint32(e.nQ+e.nKV), uint32(B), 32,
				unsafe.Pointer(&e.dBOutQ), unsafe.Pointer(&e.dBOutK), unsafe.Pointer(&e.dBOutV),
				unsafe.Pointer(&kc), unsafe.Pointer(&vc),
				unsafe.Pointer(&e.dRoPECosSin), unsafe.Pointer(&maxRoPE32),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&meta), unsafe.Pointer(&cap32),
				unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&preEps)); err != nil {
				return err
			}
			if err := e.launchOn(activeStream, e.ops.kGQADecodeMultislot, uint32(e.nQ), uint32(B), 32,
				unsafe.Pointer(&e.dBOutQ), unsafe.Pointer(&e.dBOutGate),
				unsafe.Pointer(&kc), unsafe.Pointer(&vc), unsafe.Pointer(&e.dBAttn),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&meta), unsafe.Pointer(&cap32), unsafe.Pointer(&window32),
				unsafe.Pointer(&attnScale)); err != nil {
				return err
			}
			runtime.KeepAlive(cap32)
		}

		if err := project(activeStream, dl.o, e.dBAttn, e.dBOutH, h32, q32, b32); err != nil {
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
		runtime.KeepAlive(mgs)
		runtime.KeepAlive(mus)
		runtime.KeepAlive(mds)
		runtime.KeepAlive(ropeT)
	}

	if !runLMHead {
		return nil
	}

	if err := e.launchOn(activeStream, e.ops.kRMSNormBatch, 1, uint32(B), 256,
		unsafe.Pointer(&e.dBX), unsafe.Pointer(&e.dFinalNorm), unsafe.Pointer(&e.dBNorm),
		unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&one32), unsafe.Pointer(&zero32)); err != nil {
		return err
	}
	if err := project(activeStream, e.lmDev, e.dBNorm, e.dBLMOut, v32, h32, b32); err != nil {
		return err
	}
	argGrid32 := int32(glimmerVerifyArgGrid)
	if err := e.launchOn(activeStream, e.ops.kArgmaxBatchS1, uint32(glimmerVerifyArgGrid), uint32(B), 256,
		unsafe.Pointer(&e.dBLMOut), unsafe.Pointer(&v32), unsafe.Pointer(&e.dArgmaxBS1Vals), unsafe.Pointer(&e.dArgmaxBS1Idx)); err != nil {
		return err
	}
	if err := e.launchOn(activeStream, e.ops.kArgmaxBatchS2, 1, uint32(B), 64,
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
	runtime.KeepAlive(preEps)
	runtime.KeepAlive(postEps)
	runtime.KeepAlive(qkScale)
	runtime.KeepAlive(attnScale)
	runtime.KeepAlive(nullPtr)
	return nil
}
