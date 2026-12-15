//go:build !((linux && (amd64 || arm64)) || (windows && amd64))

package cuda

import "fmt"

type NeuCodecCUDA struct{}

func NewNeuCodecCUDA(int, NeuCodecWeights) (*NeuCodecCUDA, error) {
	return nil, fmt.Errorf("CUDA NeuCodec is only supported on Linux amd64/arm64")
}

func (*NeuCodecCUDA) DecodeSpectrum([]uint16, []float32) error {
	return fmt.Errorf("CUDA NeuCodec is unavailable on this platform")
}

func (*NeuCodecCUDA) DecodeWaveform([]uint16, []float32) error {
	return fmt.Errorf("CUDA NeuCodec is unavailable on this platform")
}

func (*NeuCodecCUDA) DeviceName() string  { return "" }
func (*NeuCodecCUDA) VRAMBytes() uint64   { return 0 }
func (*NeuCodecCUDA) Close() error        { return nil }
