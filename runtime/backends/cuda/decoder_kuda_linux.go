//go:build linux && cgo

package cuda

import (
	"fmt"
	"math"
	"os"
)

// The dense decoder stores packed words and scales in separate allocations.
// Resolve both Kuda entries once per decoder before recording any graphs.
func (d *FastDecoderCUDA) loadKudaQ4() error {
	if os.Getenv("EOS_KUDA") != "all" {
		return nil
	}
	needed := d.lmHead.kudaQ4Weight()
	for i := range d.layers {
		l := &d.layers[i]
		if l.wq.kudaQ4Weight() || l.wk.kudaQ4Weight() || l.wv.kudaQ4Weight() || l.wo.kudaQ4Weight() ||
			l.wGate.kudaQ4Weight() || l.wUp.kudaQ4Weight() || l.wDown.kudaQ4Weight() {
			needed = true
			break
		}
	}
	if !needed {
		return nil
	}
	ptx, err := decompressPTX(kudaLoopedPTX)
	if err != nil {
		return err
	}
	d.kudaQ4, err = newFastCustomModule(d.rt, ptx, []string{"eos_q4_matvec", "eos_q4_gate"}, true)
	if err != nil {
		return fmt.Errorf("load Kuda Q4 decoder kernels: %w", err)
	}
	return nil
}

func (w fastDecoderWeightGPU) kudaQ4Weight() bool {
	return w.format == "q4" && w.groupSize == 64 && w.rows > 0 && w.rows <= math.MaxInt32 &&
		w.cols > 0 && w.cols <= math.MaxInt32 && w.cols%64 == 0 &&
		w.dataPtr != 0 && w.scalesPtr != 0 && (w.dataPtr|w.scalesPtr)&3 == 0
}

func (d *FastDecoderCUDA) canKudaQ4(w fastDecoderWeightGPU, x, bias, out uint64) bool {
	return d.kudaQ4 != nil && bias == 0 && x != 0 && x&15 == 0 && out != 0 && out&3 == 0 && w.kudaQ4Weight()
}

// Kuda takes the width in words of eight packed Q4 codes, one scale
// per eight words and one warp per row. Both kernels read FP32 inputs.
func (d *FastDecoderCUDA) kudaMatvec(stream uintptr, w fastDecoderWeightGPU, x, out uint64) error {
	return d.kudaQ4.LaunchTyped1D(stream, 0, uint32((w.rows+3)/4), 128, []fastTypedArg{
		fastPtrArg(w.dataPtr), fastPtrArg(w.scalesPtr), fastPtrArg(x), fastPtrArg(out),
		fastIntArg(w.rows), fastIntArg(w.cols / 8),
	})
}

func (d *FastDecoderCUDA) kudaSwiGLU(stream uintptr, gate, up fastDecoderWeightGPU) error {
	return d.kudaQ4.LaunchTyped1D(stream, 1, uint32((gate.rows+3)/4), 128, []fastTypedArg{
		fastPtrArg(gate.dataPtr), fastPtrArg(gate.scalesPtr),
		fastPtrArg(up.dataPtr), fastPtrArg(up.scalesPtr),
		fastPtrArg(d.dXNorm), fastPtrArg(d.dGate), fastIntArg(gate.rows), fastIntArg(gate.cols / 8),
	})
}
