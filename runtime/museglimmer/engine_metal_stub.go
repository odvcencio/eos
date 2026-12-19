//go:build !(darwin && cgo)

package museglimmer

import "errors"

var ErrMetalUnavailable = errors.New("museglimmer: Apple Silicon Metal unavailable")

type MetalHardwareInfo struct {
	Available          bool   `json:"available"`
	DeviceName         string `json:"device_name"`
	UnifiedMemoryBytes uint64 `json:"unified_memory_bytes"`
	MaxBufferBytes     uint64 `json:"max_buffer_bytes"`
	HasUnifiedMemory   bool   `json:"has_unified_memory"`
}

func QueryMetalHardware() (MetalHardwareInfo, error) { return MetalHardwareInfo{}, ErrMetalUnavailable }

type MetalEngine struct{}

func OpenMetalEngine(modelDir string, vramCapGiB float64, fullKVBits int) (*MetalEngine, error) {
	return nil, ErrMetalUnavailable
}
func OpenMetalEngineWithOptions(modelDir string, opts SM120Options) (*MetalEngine, error) {
	return nil, ErrMetalUnavailable
}
func (e *MetalEngine) Config() Config                      { return Config{} }
func (e *MetalEngine) Stats() GenerateStats                { return GenerateStats{} }
func (e *MetalEngine) Reset()                              {}
func (e *MetalEngine) ForwardToken(int) ([]float32, error) { return nil, ErrMetalUnavailable }
func (e *MetalEngine) ForwardTokenGreedy(int) (int, error) { return 0, ErrMetalUnavailable }
func (e *MetalEngine) Generate([]int, GenerateOptions) ([]int, GenerateStats, error) {
	return nil, GenerateStats{}, ErrMetalUnavailable
}
func (e *MetalEngine) Close() error              { return nil }
func (e *MetalEngine) SetDrafter(d TokenDrafter) {}
func (e *MetalEngine) AttachDFlash2GPU(*RealDFlash2Drafter, string) error {
	return ErrMetalUnavailable
}
