//go:build !darwin || !cgo

package metal

import "fmt"

// Qwen3TTSDecoderMetal stub for non-darwin/non-cgo builds.
type Qwen3TTSDecoderMetal struct{}

func NewQwen3TTSDecoderMetal(cfg Qwen3TTSDecoderConfig, w Qwen3TTSDecoderWeights) (*Qwen3TTSDecoderMetal, error) {
	return nil, fmt.Errorf("Qwen3TTSDecoderMetal requires darwin && cgo with Metal")
}

func (d *Qwen3TTSDecoderMetal) ForwardEmbeddings(embeds []float32, computeLogits bool) (logits, lastHidden []float32, err error) {
	return nil, nil, fmt.Errorf("Qwen3TTSDecoderMetal requires darwin && cgo with Metal")
}

func (d *Qwen3TTSDecoderMetal) Reset()                                 {}
func (d *Qwen3TTSDecoderMetal) SeqLen() int                            { return 0 }
func (d *Qwen3TTSDecoderMetal) Snapshot() (*Qwen3TTSKVSnapshot, error) { return nil, fmt.Errorf("Qwen3TTSDecoderMetal requires darwin && cgo with Metal") }
func (d *Qwen3TTSDecoderMetal) Restore(snap *Qwen3TTSKVSnapshot) error { return fmt.Errorf("Qwen3TTSDecoderMetal requires darwin && cgo with Metal") }
func (d *Qwen3TTSDecoderMetal) Close() error                           { return nil }

// Qwen3TTSCodec12HzMetal stub for non-darwin/non-cgo builds.
type Qwen3TTSCodec12HzMetal struct{}

func NewQwen3TTSCodec12HzMetal(w Qwen3TTSCodec12HzWeights) (*Qwen3TTSCodec12HzMetal, error) {
	return nil, fmt.Errorf("Qwen3TTSCodec12HzMetal requires darwin && cgo with Metal")
}

func (c *Qwen3TTSCodec12HzMetal) Decode(codes []int32, frames int) ([]float32, error) {
	return nil, fmt.Errorf("Qwen3TTSCodec12HzMetal requires darwin && cgo with Metal")
}

func (c *Qwen3TTSCodec12HzMetal) Close() error { return nil }

// Qwen3TTSCodePredictorMetal stub for non-darwin/non-cgo builds.
type Qwen3TTSCodePredictorMetal struct{}

func NewQwen3TTSCodePredictorMetal(cfg Qwen3TTSCodePredictorConfig, w Qwen3TTSCodePredictorWeights) (*Qwen3TTSCodePredictorMetal, error) {
	return nil, fmt.Errorf("Qwen3TTSCodePredictorMetal requires darwin && cgo with Metal")
}

func (cp *Qwen3TTSCodePredictorMetal) PredictFrame(pastHidden []float32, code0 int32, outSub []int32, sumEmbed []float32, doSample bool, temperature float64, topK int, topP float64, seed uint64) error {
	return fmt.Errorf("Qwen3TTSCodePredictorMetal requires darwin && cgo with Metal")
}

func (cp *Qwen3TTSCodePredictorMetal) Close() error { return nil }
