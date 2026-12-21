//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"fmt"
	"math"
	"runtime"
	"unsafe"
)

var (
	_ MixedBatchEngine = (*SM120Engine)(nil)
	_ SlotPrefixCopier = (*SM120Engine)(nil)
)

// MaxMixedBatchTokens returns the maximum number of (slot, pos, tokenID) rows
// that StepMixedBatchSlots can evaluate in a single CUDA forward pass.
func (e *SM120Engine) MaxMixedBatchTokens() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return 0
	}
	if e.prefillAllocB > glimmerMaxBatch {
		return e.prefillAllocB
	}
	return max(glimmerMaxBatch, e.prefillMaxB)
}

func validateMixedBatchArgs(slots, positions, tokenIDs, logitRows []int, maxSlots, slotCapFull, slotCapSlide, slidingWindow, vocab int) error {
	B := len(slots)
	if B < 1 || len(positions) != B || len(tokenIDs) != B {
		return fmt.Errorf("mixed batch length mismatch: slots=%d positions=%d tokens=%d", B, len(positions), len(tokenIDs))
	}
	if len(logitRows) > glimmerMaxStagedVerify {
		return fmt.Errorf("mixed batch logitRows %d exceeds %d", len(logitRows), glimmerMaxStagedVerify)
	}
	for _, r := range logitRows {
		if r < 0 || r >= B {
			return fmt.Errorf("mixed batch logitRow %d out of range [0,%d)", r, B)
		}
	}
	type slotPos struct{ slot, pos int }
	seen := make(map[slotPos]bool, B)
	minPos := make(map[int]int, maxSlots)
	maxPos := make(map[int]int, maxSlots)
	for i := 0; i < B; i++ {
		s, p, tok := slots[i], positions[i], tokenIDs[i]
		if s < 0 || s >= maxSlots {
			return fmt.Errorf("mixed batch slot %d out of range [0,%d)", s, maxSlots)
		}
		if p < 0 || (slotCapFull > 0 && p >= slotCapFull) {
			return fmt.Errorf("mixed batch position %d out of range [0,%d) for slot %d", p, slotCapFull, s)
		}
		if tok < 0 || (vocab > 0 && tok >= vocab) {
			return fmt.Errorf("mixed batch token %d out of range [0,%d)", tok, vocab)
		}
		sp := slotPos{slot: s, pos: p}
		if seen[sp] {
			return fmt.Errorf("mixed batch duplicate (slot=%d, pos=%d)", s, p)
		}
		seen[sp] = true
		if cur, ok := minPos[s]; !ok || p < cur {
			minPos[s] = p
		}
		if cur, ok := maxPos[s]; !ok || p > cur {
			maxPos[s] = p
		}
	}
	if slotCapSlide > 0 {
		for s, mx := range maxPos {
			mn := minPos[s]
			span := mx - mn + 1
			if span > slotCapSlide {
				return fmt.Errorf("mixed batch slot %d span %d exceeds sliding cap %d", s, span, slotCapSlide)
			}
			if slidingWindow > 0 && mx >= slidingWindow {
				safeSpan := max(1, slotCapSlide-slidingWindow+1)
				if span > safeSpan {
					return fmt.Errorf("mixed batch slot %d wrapped span %d exceeds safe sliding span %d (cap=%d win=%d)", s, span, safeSpan, slotCapSlide, slidingWindow)
				}
			}
		}
	}
	return nil
}

func prefixCopySegments(isSliding bool, slotCap, prefixLen, srcSeqLen int) (starts [2]int, lens [2]int, n int) {
	if prefixLen <= 0 || slotCap <= 0 {
		return starts, lens, 0
	}
	if !isSliding {
		starts[0] = 0
		lens[0] = prefixLen
		return starts, lens, 1
	}
	maxPos := srcSeqLen
	if prefixLen > maxPos {
		maxPos = prefixLen
	}
	keepStart := maxPos - slotCap
	if keepStart < 0 {
		keepStart = 0
	}
	count := prefixLen - keepStart
	if count <= 0 {
		return starts, lens, 0
	}
	startRing := keepStart % slotCap
	first := slotCap - startRing
	if first > count {
		first = count
	}
	second := count - first
	starts[0] = startRing
	lens[0] = first
	n = 1
	if second > 0 {
		starts[1] = 0
		lens[1] = second
		n = 2
	}
	return starts, lens, n
}

// StepMixedBatchSlots evaluates 1..MaxMixedBatchTokens() arbitrary (slot, pos, tokenID)
// rows in one GPU forward pass and computes greedy argmax only for row indices in
// logitRows (len(logitRows) <= 16). It does NOT mutate slotSeqLens; callers commit
// each slot's length via SetSlotSeqLen.
func (e *SM120Engine) StepMixedBatchSlots(slots, positions, tokenIDs, logitRows []int) ([]int, error) {
	if err := validateMixedBatchArgs(slots, positions, tokenIDs, logitRows, e.maxBatchSlots, 0, 0, 0, e.vocab); err != nil {
		return nil, err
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
	if err := validateMixedBatchArgs(slots, positions, tokenIDs, logitRows, e.maxBatchSlots, e.slotCapFull, e.slotCapSlide, e.slidingWindow, e.vocab); err != nil {
		return nil, err
	}

	B := len(slots)
	usePrefillBufs := false
	if B > glimmerMaxBatch {
		allocB := e.ensurePrefillBuffers()
		if allocB >= B {
			usePrefillBufs = true
		} else if B > glimmerMaxStagedVerify {
			return nil, fmt.Errorf("mixed batch %d exceeds allocated prefill buffer cap %d", B, allocB)
		}
	}
	if err := e.ensureSlotMetaCap(B); err != nil {
		return nil, err
	}
	if e.dflashGPU != nil {
		if err := e.dflashGPU.SyncPrestage(); err != nil {
			return nil, err
		}
	}
	e.lastSeqTokens = nil
	e.lastKVLen = 0

	var (
		hostX                                                   []float32
		dX, dNorm, dOutH, dOutQ, dOutK, dOutV, dOutGate, dAttn uint64
		dAct, dCoeff                                            uint64
		dXC, dXS, dXG, dActC, dActS, dActG                     uint64
	)
	if usePrefillBufs {
		hostX = e.pxBuf
		dX, dNorm, dOutH = e.dPX, e.dPNorm, e.dPOutH
		dOutQ, dOutK, dOutV, dOutGate, dAttn = e.dPOutQ, e.dPOutK, e.dPOutV, e.dPOutGate, e.dPAttn
		dAct, dCoeff = e.dPAct, e.dPCoeff
		dXC, dXS, dXG = e.dPXC, e.dPXS, e.dPXG
		dActC, dActS, dActG = e.dPActC, e.dPActS, e.dPActG
	} else {
		hostX = e.bxBuf
		dX, dNorm, dOutH = e.dBX, e.dBNorm, e.dBOutH
		dOutQ, dOutK, dOutV, dOutGate, dAttn = e.dBOutQ, e.dBOutK, e.dBOutV, e.dBOutGate, e.dBAttn
		dAct, dCoeff = e.dBAct, e.dBCoeff
		dXC, dXS, dXG = e.dBXC, e.dBXS, e.dBXG
		dActC, dActS, dActG = e.dBActC, e.dBActS, e.dBActG
	}

	for b := 0; b < B; b++ {
		if err := e.dequantEmbedRow(hostX[b*e.hidden:(b+1)*e.hidden], tokenIDs[b]); err != nil {
			return nil, err
		}
	}

	slideMeta, fullMeta := e.slotMetaH[:2*B], e.slotMetaH[2*B:4*B]
	for b, s := range slots {
		pos := int32(positions[b])
		slideMeta[2*b], slideMeta[2*b+1] = int32(s*e.slotCapSlide), pos
		fullMeta[2*b], fullMeta[2*b+1] = int32(s*e.slotCapFull), pos
	}

	activeStream := e.spillPipe.computeStreamHandle()
	if activeStream != 0 {
		if err := e.spillPipe.beginPass(&e.d, e.layers); err != nil {
			return nil, err
		}
		defer func() { _ = e.spillPipe.syncPass(&e.d) }()
	}
	if err := e.htoDStream(activeStream, dX, unsafe.Pointer(&hostX[0]), uintptr(B*e.hidden*4)); err != nil {
		return nil, err
	}
	if err := e.htoDStream(activeStream, e.dSlotMeta, unsafe.Pointer(&e.slotMetaH[0]), uintptr(4*B*4)); err != nil {
		return nil, err
	}

	project := e.projectAttention
	if !usePrefillBufs && e.slotPrefill {
		project = e.projectGEMV
	}

	h32, q32, kv32, i32 := int32(e.hidden), int32(e.qDim), int32(e.kvDim), int32(e.inter)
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
		unsafe.Pointer(&dX), unsafe.Pointer(&nullPtr), unsafe.Pointer(&dX),
		unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&zero32), unsafe.Pointer(&zero32)); err != nil {
		return nil, err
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
				return nil, serr
			}
		}
		meta := e.dSlotMeta
		if !dl.isSliding {
			meta += uint64(B * 8)
		}
		ropeT := dl.ropeTheta
		mgs, mus, mds := dl.mlpGate.scale2, dl.mlpUp.scale2, dl.mlpDown.scale2

		if err := e.launchOn(activeStream, e.ops.kRMSNormBatch, 1, uint32(B), 256,
			unsafe.Pointer(&dX), unsafe.Pointer(&dl.inputNorm), unsafe.Pointer(&dNorm),
			unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&one32), unsafe.Pointer(&one32)); err != nil {
			return nil, err
		}
		if err := projectQKVGate(project, activeStream, dl, dNorm, dOutQ, dOutK, dOutV, dOutGate, q32, kv32, h32, b32); err != nil {
			return nil, err
		}

		if dl.isQ4KV {
			cap32 := int32(e.slotCapFull)
			if err := e.launchOn(activeStream, e.ops.kQKNormRoPEQ4Multislot, uint32(e.nQ+e.nKV), uint32(B), 32,
				unsafe.Pointer(&dOutQ), unsafe.Pointer(&dOutK), unsafe.Pointer(&dOutV),
				unsafe.Pointer(&dl.kCodes), unsafe.Pointer(&dl.kScales), unsafe.Pointer(&dl.vCodes), unsafe.Pointer(&dl.vScales),
				unsafe.Pointer(&e.dRoPECosSin), unsafe.Pointer(&maxRoPE32),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&meta), unsafe.Pointer(&cap32),
				unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&preEps)); err != nil {
				return nil, err
			}
			if err := e.launchOn(activeStream, e.ops.kGQADecodeQ4Multislot, uint32(e.nQ), uint32(B), 32,
				unsafe.Pointer(&dOutQ), unsafe.Pointer(&dOutGate),
				unsafe.Pointer(&dl.kCodes), unsafe.Pointer(&dl.kScales), unsafe.Pointer(&dl.vCodes), unsafe.Pointer(&dl.vScales),
				unsafe.Pointer(&dAttn),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&meta), unsafe.Pointer(&cap32),
				unsafe.Pointer(&attnScale)); err != nil {
				return nil, err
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
				unsafe.Pointer(&dOutQ), unsafe.Pointer(&dOutK), unsafe.Pointer(&dOutV),
				unsafe.Pointer(&kc), unsafe.Pointer(&vc),
				unsafe.Pointer(&e.dRoPECosSin), unsafe.Pointer(&maxRoPE32),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&meta), unsafe.Pointer(&cap32),
				unsafe.Pointer(&ropeT), unsafe.Pointer(&qkScale), unsafe.Pointer(&preEps)); err != nil {
				return nil, err
			}
			if err := e.launchOn(activeStream, e.ops.kGQADecodeMultislot, uint32(e.nQ), uint32(B), 32,
				unsafe.Pointer(&dOutQ), unsafe.Pointer(&dOutGate),
				unsafe.Pointer(&kc), unsafe.Pointer(&vc), unsafe.Pointer(&dAttn),
				unsafe.Pointer(&nQ32), unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32),
				unsafe.Pointer(&meta), unsafe.Pointer(&cap32), unsafe.Pointer(&window32),
				unsafe.Pointer(&attnScale)); err != nil {
				return nil, err
			}
			runtime.KeepAlive(cap32)
			runtime.KeepAlive(window32)
		}

		if err := project(activeStream, dl.o, dAttn, dOutH, h32, q32, b32); err != nil {
			return nil, err
		}
		if err := e.launchOn(activeStream, e.ops.kPostAddBatch, 1, uint32(B), 256,
			unsafe.Pointer(&dOutH), unsafe.Pointer(&dl.postAttnNorm), unsafe.Pointer(&dX),
			unsafe.Pointer(&h32), unsafe.Pointer(&postEps)); err != nil {
			return nil, err
		}
		if err := e.launchOn(activeStream, e.ops.kRMSNormBatch, 1, uint32(B), 256,
			unsafe.Pointer(&dX), unsafe.Pointer(&dl.preFFNNorm), unsafe.Pointer(&dNorm),
			unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&one32), unsafe.Pointer(&one32)); err != nil {
			return nil, err
		}
		if dl.mlpTQ3 {
			if err := e.launchTQ3MLP(activeStream, dl, dNorm, dAct, dOutH, B); err != nil {
				return nil, err
			}
		} else {
			if err := e.launchOn(activeStream, e.kQuant, 1, uint32(B), 256,
				unsafe.Pointer(&dNorm), unsafe.Pointer(&dXC), unsafe.Pointer(&dXS), unsafe.Pointer(&dXG), unsafe.Pointer(&h32)); err != nil {
				return nil, err
			}
			if useTile64 {
				if err := e.launchOn(activeStream, kGateUpPrefill, iBlocks32, gy64, 256,
					unsafe.Pointer(&dl.mlpGate.codes), unsafe.Pointer(&dl.mlpGate.scales), unsafe.Pointer(&mgs),
					unsafe.Pointer(&dl.mlpUp.codes), unsafe.Pointer(&dl.mlpUp.scales), unsafe.Pointer(&mus),
					unsafe.Pointer(&dXC), unsafe.Pointer(&dXS), unsafe.Pointer(&dXG),
					unsafe.Pointer(&dAct), unsafe.Pointer(&i32), unsafe.Pointer(&h32), unsafe.Pointer(&b32)); err != nil {
					return nil, err
				}
				if err := e.launchOn(activeStream, e.kQuant, 1, uint32(B), 256,
					unsafe.Pointer(&dAct), unsafe.Pointer(&dActC), unsafe.Pointer(&dActS), unsafe.Pointer(&dActG), unsafe.Pointer(&i32)); err != nil {
					return nil, err
				}
				if err := e.launchOn(activeStream, kDownPrefill, hBlocks64, gy64, 256,
					unsafe.Pointer(&dl.mlpDown.codes), unsafe.Pointer(&dl.mlpDown.scales), unsafe.Pointer(&mds),
					unsafe.Pointer(&dActC), unsafe.Pointer(&dActS), unsafe.Pointer(&dActG),
					unsafe.Pointer(&dCoeff), unsafe.Pointer(&dOutH),
					unsafe.Pointer(&h32), unsafe.Pointer(&i32), unsafe.Pointer(&b32), unsafe.Pointer(&one32)); err != nil {
					return nil, err
				}
			} else {
				if err := e.launchOn(activeStream, e.kGateUp, iBlocks, gy, 128,
					unsafe.Pointer(&dl.mlpGate.codes), unsafe.Pointer(&dl.mlpGate.scales), unsafe.Pointer(&mgs),
					unsafe.Pointer(&dl.mlpUp.codes), unsafe.Pointer(&dl.mlpUp.scales), unsafe.Pointer(&mus),
					unsafe.Pointer(&dXC), unsafe.Pointer(&dXS), unsafe.Pointer(&dXG),
					unsafe.Pointer(&dAct), unsafe.Pointer(&i32), unsafe.Pointer(&h32), unsafe.Pointer(&b32)); err != nil {
					return nil, err
				}
				if err := e.launchOn(activeStream, e.kQuant, 1, uint32(B), 256,
					unsafe.Pointer(&dAct), unsafe.Pointer(&dActC), unsafe.Pointer(&dActS), unsafe.Pointer(&dActG), unsafe.Pointer(&i32)); err != nil {
					return nil, err
				}
				if err := e.launchOn(activeStream, e.kDown, hBlocks, gy, 128,
					unsafe.Pointer(&dl.mlpDown.codes), unsafe.Pointer(&dl.mlpDown.scales), unsafe.Pointer(&mds),
					unsafe.Pointer(&dActC), unsafe.Pointer(&dActS), unsafe.Pointer(&dActG),
					unsafe.Pointer(&dCoeff), unsafe.Pointer(&dOutH),
					unsafe.Pointer(&h32), unsafe.Pointer(&i32), unsafe.Pointer(&b32), unsafe.Pointer(&one32)); err != nil {
					return nil, err
				}
			}
		}
		if err := e.launchOn(activeStream, e.ops.kPostAddBatch, 1, uint32(B), 256,
			unsafe.Pointer(&dOutH), unsafe.Pointer(&dl.postFFNNorm), unsafe.Pointer(&dX),
			unsafe.Pointer(&h32), unsafe.Pointer(&postEps)); err != nil {
			return nil, err
		}
		if spillSlot >= 0 {
			if err := e.spillPipe.release(&e.d, spillSlot); err != nil {
				return nil, err
			}
		}
		runtime.KeepAlive(mgs)
		runtime.KeepAlive(mus)
		runtime.KeepAlive(mds)
		runtime.KeepAlive(ropeT)
	}

	if activeStream != 0 {
		if err := e.spillPipe.syncPass(&e.d); err != nil {
			return nil, err
		}
	}

	runtime.KeepAlive(slideMeta)
	runtime.KeepAlive(fullMeta)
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
	runtime.KeepAlive(maxRoPE32)
	runtime.KeepAlive(preEps)
	runtime.KeepAlive(postEps)
	runtime.KeepAlive(qkScale)
	runtime.KeepAlive(attnScale)
	runtime.KeepAlive(nullPtr)

	if len(logitRows) == 0 {
		return nil, nil
	}
	out := make([]int, len(logitRows))
	for i, row := range logitRows {
		tok, err := e.runLMHeadFromRow(dX+uint64(row*e.hidden*4), true, false)
		if err != nil {
			return nil, err
		}
		out[i] = tok
	}
	return out, nil
}

// CopySlotPrefix GPU-copies KV state for [0..prefixLen) from srcSlot to dstSlot
// across all layers (full FP16, full Q4 codes+scales, and sliding-window ring wrap)
// on e.stream and sets slotSeqLens[dstSlot] = prefixLen.
func (e *SM120Engine) CopySlotPrefix(dstSlot, srcSlot, prefixLen int) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return fmt.Errorf("SM120Engine is closed")
	}
	if !e.d.hasDtoD {
		return fmt.Errorf("CopySlotPrefix requires device-to-device copies")
	}
	if dstSlot < 0 || dstSlot >= e.maxBatchSlots || srcSlot < 0 || srcSlot >= e.maxBatchSlots {
		return fmt.Errorf("CopySlotPrefix slot out of range [0,%d): dst=%d src=%d", e.maxBatchSlots, dstSlot, srcSlot)
	}
	if dstSlot == srcSlot {
		return fmt.Errorf("CopySlotPrefix dstSlot == srcSlot (%d)", dstSlot)
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := cudaErr("cuCtxPushCurrent", e.d.push(e.ctx)); err != nil {
		return err
	}
	defer func() { var p uintptr; _ = e.d.pop(&p) }()

	if err := e.ensureMultiSlotState(); err != nil {
		return err
	}
	srcLen := e.slotSeqLens[srcSlot]
	if okReuse, ok := ComputeLongPrefixReuse(srcLen, e.slotCapSlide, e.slidingWindow, e.slotCapFull, prefixLen, 0, 0, false); !ok || okReuse != prefixLen {
		return fmt.Errorf("CopySlotPrefix invalid prefixLen=%d for srcSlot=%d (srcLen=%d slideCap=%d win=%d fullCap=%d)",
			prefixLen, srcSlot, srcLen, e.slotCapSlide, e.slidingWindow, e.slotCapFull)
	}

	copyBytes := func(dst, src uint64, n uintptr) error {
		if n == 0 {
			return nil
		}
		if e.d.dtoDAsync != nil {
			return cudaErr("CopySlotPrefix dtoDAsync", e.d.dtoDAsync(dst, src, n, e.stream))
		}
		return cudaErr("CopySlotPrefix dtoD", e.d.dtoD(dst, src, n))
	}

	fp16RowBytes := uintptr(e.kvDim * 2)
	q4CodeRowBytes := uintptr(e.nKV * 64)
	q4ScaleRowBytes := uintptr(e.nKV * 8 * 2)
	for li := range e.layers {
		srcDL := e.slotLayer(li, srcSlot)
		dstDL := e.slotLayer(li, dstSlot)
		slotCap := e.slotCapFull
		if srcDL.isSliding {
			slotCap = e.slotCapSlide
		}
		starts, lens, nSeg := prefixCopySegments(srcDL.isSliding, slotCap, prefixLen, srcLen)
		for si := 0; si < nSeg; si++ {
			row := uintptr(starts[si])
			rows := uintptr(lens[si])
			if srcDL.isQ4KV {
				cOff := uint64(row * q4CodeRowBytes)
				cBytes := rows * q4CodeRowBytes
				sOff := uint64(row * q4ScaleRowBytes)
				sBytes := rows * q4ScaleRowBytes
				if err := copyBytes(dstDL.kCodes+cOff, srcDL.kCodes+cOff, cBytes); err != nil {
					return err
				}
				if err := copyBytes(dstDL.vCodes+cOff, srcDL.vCodes+cOff, cBytes); err != nil {
					return err
				}
				if err := copyBytes(dstDL.kScales+sOff, srcDL.kScales+sOff, sBytes); err != nil {
					return err
				}
				if err := copyBytes(dstDL.vScales+sOff, srcDL.vScales+sOff, sBytes); err != nil {
					return err
				}
			} else {
				off := uint64(row * fp16RowBytes)
				bytes := rows * fp16RowBytes
				if err := copyBytes(dstDL.kCache+off, srcDL.kCache+off, bytes); err != nil {
					return err
				}
				if err := copyBytes(dstDL.vCache+off, srcDL.vCache+off, bytes); err != nil {
					return err
				}
			}
		}
	}
	if e.d.dtoDAsync != nil {
		if err := cudaErr("CopySlotPrefix streamSync", e.d.streamSync(e.stream)); err != nil {
			return err
		}
	}
	e.slotSeqLens[dstSlot] = prefixLen
	e.lastSeqTokens = nil
	e.lastKVLen = 0
	return nil
}
