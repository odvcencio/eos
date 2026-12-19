package eosruntime

// RecurrentMoETheseusConfig configures Theseus 2.0 lossless self-speculative
// decoding for Eos's looped/recurrent MoE decoders (zero extra VRAM).
type RecurrentMoETheseusConfig struct {
	DraftLen    int       // tokens drafted per 1-loop pass (default 4)
	KLThreshold float64   // max KL drift for Quiet-K skipping (default 0.035)
	MaxSkip     int       // max non-boundary sliding layers skipped (default 9)
	Boundaries  []int     // AttnRes / loop boundary layer indices never skipped
	LayerKLs    []float64 // measured per-layer KL drift
}

// DefaultRecurrentMoETheseusConfig returns the Quiet-9 default configuration.
func DefaultRecurrentMoETheseusConfig() RecurrentMoETheseusConfig {
	return RecurrentMoETheseusConfig{
		DraftLen:    4,
		KLThreshold: 0.035,
		MaxSkip:     9,
	}
}

// NewRecurrentMoETheseusDecoder builds a lossless TheseusSelfSpecDecoder bound
// to a looped/recurrent MoE draft/verify pair, selecting Quiet-K skip layers
// while preserving boundary layers and optionally applying a DUME ridge bridge.
func NewRecurrentMoETheseusDecoder(
	cfg RecurrentMoETheseusConfig,
	bridge *DUMERidgeBridge,
	draftStep func(history []int, skipLayers []int) int,
	verifyBatch func(basePos int, batch []int) []int,
) *TheseusSelfSpecDecoder {
	if cfg.DraftLen <= 0 {
		cfg.DraftLen = 4
	}
	if cfg.KLThreshold <= 0 {
		cfg.KLThreshold = 0.035
	}
	skip := SelectQuietLayers(cfg.LayerKLs, cfg.Boundaries, cfg.MaxSkip, cfg.KLThreshold)
	return &TheseusSelfSpecDecoder{
		DraftLen:   cfg.DraftLen,
		SkipLayers: skip,
		Bridge:     bridge,
		DraftStep: func(history []int) int {
			return draftStep(history, skip)
		},
		VerifyBatch: verifyBatch,
	}
}
