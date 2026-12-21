//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"fmt"
	"math"
	"runtime"
	"unsafe"
)

// PromptLookupDraft returns up to maxDraft continuation tokens from the latest
// 2/3/4-gram match inside history (preferring longer matches and newer ties).
func PromptLookupDraft(history []int, maxDraft int) []int {
	return lookupDraft(history, maxDraft)
}

func validateSpecBatchArgs(slots, positions, tokenIDs []int, maxSlots, slotCapFull int) error {
	B := len(slots)
	if B < 1 || B > glimmerMaxStagedVerify {
		return fmt.Errorf("spec batch size %d out of range [1,%d]", B, glimmerMaxStagedVerify)
	}
	if len(positions) != B || len(tokenIDs) != B {
		return fmt.Errorf("spec batch length mismatch: slots=%d positions=%d tokens=%d", B, len(positions), len(tokenIDs))
	}
	lastPos := make(map[int]int, B)
	for b := 0; b < B; b++ {
		s, p := slots[b], positions[b]
		if s < 0 || s >= maxSlots {
			return fmt.Errorf("spec batch slot %d out of range [0,%d)", s, maxSlots)
		}
		if p < 0 || (slotCapFull > 0 && p >= slotCapFull) {
			return fmt.Errorf("spec batch position %d out of range [0,%d) for slot %d", p, slotCapFull, s)
		}
		if prev, ok := lastPos[s]; ok && p != prev+1 {
			return fmt.Errorf("spec batch slot %d positions must increase by 1 (got %d after %d)", s, p, prev)
		}
		lastPos[s] = p
	}
	return nil
}

func validateSpecBatchSlideSpan(slots, positions []int, slotCapSlide int) error {
	if slotCapSlide <= 0 {
		return nil
	}
	firstPos := make(map[int]int, len(slots))
	for b := 0; b < len(slots); b++ {
		s, p := slots[b], positions[b]
		if fp, ok := firstPos[s]; ok {
			if p-fp >= slotCapSlide {
				return fmt.Errorf("spec batch slot %d span %d exceeds sliding cap %d", s, p-fp+1, slotCapSlide)
			}
		} else {
			firstPos[s] = p
		}
	}
	return nil
}

// ensureSlotMetaCap guarantees e.dSlotMeta and e.slotMetaH hold at least 4*B int32 entries.
func (e *SM120Engine) ensureSlotMetaCap(B int) error {
	need := 4 * B
	if e.dSlotMeta != 0 && len(e.slotMetaH) >= need {
		return nil
	}
	newLen := len(e.slotMetaH)
	if newLen < need {
		newLen = max(need, 4*glimmerMaxStagedVerify)
	}
	var newMeta uint64
	if err := cudaErr("alloc dSlotMeta", e.d.alloc(&newMeta, uintptr(newLen*4))); err != nil {
		return err
	}
	oldMeta := e.dSlotMeta
	oldBytes := int64(len(e.slotMetaH) * 4)
	e.dSlotMeta = newMeta
	e.slotMetaH = make([]int32, newLen)
	e.gpuUsedB += int64(newLen * 4)
	if oldMeta != 0 {
		e.gpuUsedB -= oldBytes
		if err := cudaErr("free dSlotMeta", e.d.free(oldMeta)); err != nil {
			return err
		}
	}
	return nil
}

// SetSlotSeqLen sets the exact committed KV sequence length for a serving slot.
func (e *SM120Engine) SetSlotSeqLen(slot, seqLen int) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if slot >= 0 && slot < len(e.slotSeqLens) && seqLen >= 0 {
		if e.slotCapFull > 0 && seqLen > e.slotCapFull {
			seqLen = e.slotCapFull
		}
		e.slotSeqLens[slot] = seqLen
	}
}

// StepSpecBatchSlots evaluates up to glimmerMaxStagedVerify (16) tokens across one
// or more serving slots in a single forward pass with explicit per-row KV positions.
// It does NOT advance e.slotSeqLens; callers commit each slot's accepted KV length
// via SetSlotSeqLen after verifying predictions.
func (e *SM120Engine) StepSpecBatchSlots(slots, positions, tokenIDs []int) ([]int, error) {
	if err := validateSpecBatchArgs(slots, positions, tokenIDs, e.maxBatchSlots, 0); err != nil {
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
	if err := validateSpecBatchArgs(slots, positions, tokenIDs, e.maxBatchSlots, e.slotCapFull); err != nil {
		return nil, err
	}
	if err := validateSpecBatchSlideSpan(slots, positions, e.slotCapSlide); err != nil {
		return nil, err
	}

	B := len(slots)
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

	for b := 0; b < B; b++ {
		if err := e.dequantEmbedRow(e.bxBuf[b*e.hidden:(b+1)*e.hidden], tokenIDs[b]); err != nil {
			return nil, err
		}
	}

	slideMeta, fullMeta := e.slotMetaH[:2*B], e.slotMetaH[2*B:4*B]
	for b, s := range slots {
		pos := int32(positions[b])
		slideMeta[2*b], slideMeta[2*b+1] = int32(s*e.slotCapSlide), pos
		fullMeta[2*b], fullMeta[2*b+1] = int32(s*e.slotCapFull), pos
	}

	usedGraph := false
	if e.canUseSlotGraph(B, true) {
		if g := e.ensureSlotGraph(B, true, func() error {
			return e.specBatchSlotsBodyOnStream(e.stream, B)
		}); g != 0 {
			if err := e.htoDStream(e.stream, e.dBX, unsafe.Pointer(&e.bxBuf[0]), uintptr(B*e.hidden*4)); err != nil {
				return nil, err
			}
			if err := e.htoDStream(e.stream, e.dSlotMeta, unsafe.Pointer(&e.slotMetaH[0]), uintptr(4*B*4)); err != nil {
				return nil, err
			}
			if err := cudaErr("cuGraphLaunch(specSlots)", e.d.graphLaunch(g, e.stream)); err != nil {
				return nil, err
			}
			if err := cudaErr("cuStreamSynchronize(specSlots)", e.d.streamSync(e.stream)); err != nil {
				return nil, err
			}
			usedGraph = true
		}
	}

	if !usedGraph {
		activeStream := e.spillPipe.computeStreamHandle()
		if activeStream != 0 {
			if err := e.spillPipe.beginPass(&e.d, e.layers); err != nil {
				return nil, err
			}
			defer func() { _ = e.spillPipe.syncPass(&e.d) }()
		}
		if err := e.htoDStream(activeStream, e.dBX, unsafe.Pointer(&e.bxBuf[0]), uintptr(B*e.hidden*4)); err != nil {
			return nil, err
		}
		if err := e.htoDStream(activeStream, e.dSlotMeta, unsafe.Pointer(&e.slotMetaH[0]), uintptr(4*B*4)); err != nil {
			return nil, err
		}
		if err := e.specBatchSlotsBodyOnStream(activeStream, B); err != nil {
			return nil, err
		}
		if activeStream != 0 {
			if err := e.spillPipe.syncPass(&e.d); err != nil {
				return nil, err
			}
		}
	}

	out := make([]int, B)
	for b := 0; b < B; b++ {
		tok, err := e.runLMHeadFromRow(e.dBX+uint64(b*e.hidden*4), true, false)
		if err != nil {
			return nil, err
		}
		out[b] = tok
	}

	runtime.KeepAlive(slideMeta)
	runtime.KeepAlive(fullMeta)
	return out, nil
}

func (e *SM120Engine) specBatchSlotsBodyOnStream(activeStream uintptr, B int) error {
	project := e.projectAttention
	if e.slotPrefill {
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
		unsafe.Pointer(&e.dBX), unsafe.Pointer(&nullPtr), unsafe.Pointer(&e.dBX),
		unsafe.Pointer(&h32), unsafe.Pointer(&preEps), unsafe.Pointer(&zero32), unsafe.Pointer(&zero32)); err != nil {
		return err
	}

	hBlocks := uint32((e.hidden + 15) / 16)
	iBlocks := uint32((e.inter + 15) / 16)
	gy8 := uint32((B + 7) / 8)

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

		if dl.isQ4KV {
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
			if err := e.launchOn(activeStream, e.kGateUp, iBlocks, gy8, 128,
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
			if err := e.launchOn(activeStream, e.kDown, hBlocks, gy8, 128,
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
	return nil
}
