//go:build !darwin || !cgo

package nemotronh

import "fmt"

// ResidentMetalOptions configures the Apple Silicon Metal 4 NemotronH/Cascade-3 engine.
type ResidentMetalOptions struct {
	MaxCtx int
	KVBits int // 4 (Q4 symmetric, group=16) or 16 (FP16)
}

// MetalHybridSnapshot holds a reusable Mamba-2 + attention KV prefix snapshot.
type MetalHybridSnapshot struct {
	SeqLen int
	KVBits int
}

// ByteSize returns the snapshot footprint in bytes.
func (s *MetalHybridSnapshot) ByteSize() int64 { return 0 }

// ResidentMetalModel is a stub on non-darwin / non-cgo builds.
type ResidentMetalModel struct{}

// OpenResidentMLX4Metal returns an unsupported error off Apple Silicon.
func OpenResidentMLX4Metal(_ string, _ int) (*ResidentMetalModel, error) {
	return nil, fmt.Errorf("nemotronh: ResidentMetalModel requires darwin && cgo")
}

// OpenResidentMLX4MetalWithOptions returns an unsupported error off Apple Silicon.
func OpenResidentMLX4MetalWithOptions(_ string, _ ResidentMetalOptions) (*ResidentMetalModel, error) {
	return nil, fmt.Errorf("nemotronh: ResidentMetalModel requires darwin && cgo")
}
func (m *ResidentMetalModel) Close() error                                         { return nil }
func (m *ResidentMetalModel) Reset()                                               {}
func (m *ResidentMetalModel) Config() NemotronHConfig                              { return NemotronHConfig{} }
func (m *ResidentMetalModel) KVBits() int                                          { return 16 }
func (m *ResidentMetalModel) StepToken(_ int, _ bool) (int, []float32, error)      { return 0, nil, fmt.Errorf("unsupported") }
func (m *ResidentMetalModel) PrefillTokens(_ []int, _ bool) (int, []float32, error) { return 0, nil, fmt.Errorf("unsupported") }
func (m *ResidentMetalModel) SnapshotState() (*MetalHybridSnapshot, error)         { return nil, fmt.Errorf("unsupported") }
func (m *ResidentMetalModel) RestoreState(_ *MetalHybridSnapshot) error            { return fmt.Errorf("unsupported") }
func (m *ResidentMetalModel) VerifyBlock(_ []int) ([]int, error)                   { return nil, fmt.Errorf("unsupported") }
func (m *ResidentMetalModel) CommitVerified(_ int) error                           { return fmt.Errorf("unsupported") }
func (m *ResidentMetalModel) SeqLen() int                                          { return 0 }
func (m *ResidentMetalModel) UsedBytes() uint64                                    { return 0 }
