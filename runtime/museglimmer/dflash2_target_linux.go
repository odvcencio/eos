//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"fmt"
	"runtime"
	"unsafe"
)

// AttachDFlash2GPU compiles CUDA DFlash-2 kernels and uploads the 5-layer assistant
// in resident ("gpu", ~1.59 GiB VRAM) or pinned-staged ("staged", ~44 MiB VRAM when
// borrowing target spill buffers, ~304 MiB standalone) mode. Must be called BEFORE
// QuantizeINT8 clears raw NVFP4/BF16 weights.
func (e *SM120Engine) AttachDFlash2GPU(d *RealDFlash2Drafter, mode string) error {
	if mode == "cpu" {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return fmt.Errorf("dflash2 cuda: target engine closed")
	}
	if !e.lmOnGPU {
		return fmt.Errorf("dflash2 cuda: target lm_head must be resident on GPU")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := cudaErr("cuCtxPushCurrent", e.d.push(e.ctx)); err != nil {
		return err
	}
	defer func() { var p uintptr; _ = e.d.pop(&p) }()

	eng, err := newDFlash2CUDAEngineWithStage(e.d, e.info, d, e.lmDev, mode, 0, dflash2CUDAStageOpts{
		extBases:     [2]uint64{e.spillBase, e.spillBaseAlt},
		extCap:       e.spillCapacity,
		preferStaged: e.cpuLayers > 0,
	})
	if err != nil {
		return err
	}
	maskTok := d.Config.DFlashConfig.MaskTokenID
	if maskTok < 0 || maskTok >= e.vocab {
		eng.Close()
		return fmt.Errorf("dflash2 cuda: invalid mask token ID %d", maskTok)
	}
	mask := make([]float32, e.hidden)
	if err := e.dequantEmbedRow(mask, maskTok); err != nil {
		eng.Close()
		return fmt.Errorf("dflash2 cuda: decode mask embedding: %w", err)
	}
	if e.dflashGPU != nil {
		e.dflashGPU.Close()
		e.gpuUsedB -= int64(e.dflashGPU.GPUBytes())
	}
	e.dflashGPU = eng
	e.dflashMask = mask
	e.gpuUsedB += int64(eng.GPUBytes())
	e.statsMu.Lock()
	e.stats.DFlashMode = "cuda-" + eng.Mode()
	e.stats.GPUUsedMiB = float64(e.gpuUsedB) / (1024 * 1024)
	e.statsMu.Unlock()
	return nil
}

func (e *SM120Engine) resetDFlashContext(d TokenDrafter) {
	if e.dflashGPU != nil {
		e.dflashGPU.ResetContext()
	}
	if real, ok := d.(*RealDFlash2Drafter); ok && real != nil {
		real.ResetContext()
	}
}

func (e *SM120Engine) canReuseDFlashContext(lcp int) bool {
	return e.dflashGPU != nil && lcp > 0 && lcp <= e.dflashGPU.ContextLen() && lcp <= e.dflashGPU.ContextWindow()
}

func (e *SM120Engine) truncateDFlashContext(lcp int) {
	if e.dflashGPU != nil {
		e.dflashGPU.TruncateContext(lcp)
	}
}

func (e *SM120Engine) ingestDFlashContext(d TokenDrafter, tapsByRow [][][]float32) error {
	if len(tapsByRow) == 0 {
		return nil
	}
	if e.dflashGPU != nil {
		return e.dflashGPU.IngestContext(tapsByRow)
	}
	if real, ok := d.(*RealDFlash2Drafter); ok && real != nil {
		return real.IngestContext(tapsByRow)
	}
	return nil
}

func (e *SM120Engine) ingestDFlashContextDevice(startRow, nRows int) error {
	if nRows <= 0 || e.dflashGPU == nil {
		return nil
	}
	capRows := e.tapCapRows
	if capRows <= 0 {
		capRows = glimmerMaxBatch
	}
	return e.dflashGPU.IngestContextDevice(e.dTaps, capRows, startRow, nRows)
}

func (e *SM120Engine) proposeDFlashDevice(d TokenDrafter, startRow, nNewRows int, history []int, maxDraft int) ([]int, error) {
	mult := float32(1.0)
	softcap := float32(0)
	if real, ok := d.(*RealDFlash2Drafter); ok && real != nil {
		mult = real.Config.DFlashConfig.EffectiveOutputMultiplier()
		softcap = real.Config.DFlashConfig.EffectiveFinalLogitSoftcapping()
	}
	capRows := e.tapCapRows
	if capRows <= 0 {
		capRows = glimmerMaxBatch
	}
	return e.dflashGPU.DraftBatchWithDeviceTaps(e.xBuf, e.dflashMask, e.dTaps, capRows, startRow, nNewRows, history[len(history)-1], maxDraft, mult, softcap)
}

// During greedy generation the target LM head is resident and its scratch
// buffers are idle between verification rounds. Route through GPU-native
// DFlash-2 when attached (single batched LM-head pass + persistent context KV);
// otherwise fall back to CPU proposeWithTarget.
func (e *SM120Engine) proposeDFlash(d TokenDrafter, newTaps [][][]float32, history []int, maxDraft int) ([]int, error) {
	mult := float32(1.0)
	softcap := float32(0)
	if real, ok := d.(*RealDFlash2Drafter); ok && real != nil {
		mult = real.Config.DFlashConfig.EffectiveOutputMultiplier()
		softcap = real.Config.DFlashConfig.EffectiveFinalLogitSoftcapping()
	}
	if e.dflashGPU != nil && len(history) > 0 && len(e.dflashMask) == e.hidden {
		return e.dflashGPU.DraftBatchWithContext(e.xBuf, e.dflashMask, newTaps, history[len(history)-1], maxDraft, mult, softcap)
	}
	var lastTap [][]float32
	if len(newTaps) > 0 {
		lastTap = newTaps[len(newTaps)-1]
	}
	embed := func(id int) ([]float32, error) {
		x := make([]float32, e.hidden)
		return x, e.dequantEmbedRow(x, id)
	}
	logits := func(h []float32) ([]float32, error) {
		if err := cudaErr("upload assistant hidden", e.d.htoD(e.dNorm, unsafe.Pointer(&h[0]), uintptr(e.hidden*4))); err != nil {
			return nil, err
		}
		if err := e.launchLMHeadFromNorm(0, false); err != nil {
			return nil, err
		}
		if err := cudaErr("read assistant logits", e.d.dtoH(unsafe.Pointer(&e.logitsBuf[0]), e.dLMOut, uintptr(e.vocab*4))); err != nil {
			return nil, err
		}
		return e.logitsBuf, nil
	}
	return proposeWithTarget(d, e.xBuf, lastTap, history, maxDraft, e.vocab, embed, logits, mult)
}
