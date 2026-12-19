//go:build !darwin || !cgo

package museglimmer

import "unsafe"

type dflash2MetalEngine struct{}

func newDFlash2MetalEngine(device, queue, lmCodes, lmScales unsafe.Pointer, lmScale2 float32, drafter *RealDFlash2Drafter) (*dflash2MetalEngine, error) {
	return nil, ErrMetalUnavailable
}

func (m *dflash2MetalEngine) DraftBatch(anchor, mask []float32, taps [][]float32, prevTok, maxDraft int, outputMultiplier float32) ([]int, error) {
	return nil, ErrMetalUnavailable
}
func (m *dflash2MetalEngine) MetalBytes() uint64 { return 0 }
func (m *dflash2MetalEngine) Close()             {}
