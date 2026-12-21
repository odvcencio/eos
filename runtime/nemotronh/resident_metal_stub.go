//go:build !darwin || !cgo

package nemotronh

import "fmt"

// ResidentMetalModel is a stub on non-darwin / non-cgo builds.
type ResidentMetalModel struct{}

// OpenResidentMLX4Metal returns an unsupported error off Apple Silicon.
func OpenResidentMLX4Metal(_ string, _ int) (*ResidentMetalModel, error) {
	return nil, fmt.Errorf("nemotronh: ResidentMetalModel requires darwin && cgo")
}
func (m *ResidentMetalModel) Close() error                                         { return nil }
func (m *ResidentMetalModel) Reset()                                               {}
func (m *ResidentMetalModel) Config() NemotronHConfig                              { return NemotronHConfig{} }
func (m *ResidentMetalModel) StepToken(_ int, _ bool) (int, []float32, error)      { return 0, nil, fmt.Errorf("unsupported") }
func (m *ResidentMetalModel) PrefillTokens(_ []int, _ bool) (int, []float32, error) { return 0, nil, fmt.Errorf("unsupported") }
func (m *ResidentMetalModel) SeqLen() int                                          { return 0 }
func (m *ResidentMetalModel) UsedBytes() uint64                                    { return 0 }
