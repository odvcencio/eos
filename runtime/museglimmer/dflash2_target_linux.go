//go:build linux && (amd64 || arm64)

package museglimmer

import "unsafe"

// During greedy generation the target LM head is resident and its scratch
// buffers are idle between verification rounds. Reuse them without advancing KV.
func (e *SM120Engine) proposeDFlash(d TokenDrafter, taps [][]float32, history []int, maxDraft int) ([]int, error) {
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
