//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"fmt"
	"runtime"
	"unsafe"
)

// AttachDFlash2GPU compiles CUDA DFlash-2 kernels and uploads the 5-layer assistant
// in resident ("gpu", ~1.59 GiB VRAM) or pinned-staged ("staged", ~304 MiB VRAM)
// mode. Must be called BEFORE QuantizeINT8 clears raw NVFP4/BF16 weights.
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

	eng, err := newDFlash2CUDAEngine(e.d, e.info, d, e.lmDev, mode, 0)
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

// During greedy generation the target LM head is resident and its scratch
// buffers are idle between verification rounds. Route through GPU-native
// DFlash-2 when attached (single batched LM-head pass); otherwise fall back
// to CPU proposeWithTarget.
func (e *SM120Engine) proposeDFlash(d TokenDrafter, taps [][]float32, history []int, maxDraft int) ([]int, error) {
	if e.dflashGPU != nil && len(history) > 0 && len(e.dflashMask) == e.hidden {
		draft, err := e.dflashGPU.DraftBatch(e.xBuf, e.dflashMask, taps, history[len(history)-1], maxDraft, float32(e.cfg.TextConfig.OutputMultiplier))
		if err != nil {
			return nil, err
		}
		return draft, nil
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
	return proposeWithTarget(d, e.xBuf, taps, history, maxDraft, e.vocab, embed, logits, float32(e.cfg.TextConfig.OutputMultiplier))
}
