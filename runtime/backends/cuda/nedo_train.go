package cuda

// NeDOTrainConfig sizes a NeDOTrainEngine.
type NeDOTrainConfig struct {
	LatentDim      int // H
	InputDim       int // F (21 for K_his = 3, 27 for K_his = 4)
	LayerNormEps   float32
	NumAggLayers   int // 0 = 1 aggregation layer (nedo_v2 default is 2, set by the caller)
	LaplacianAgg   bool
	LocalScale     bool
	GlobalContext  bool    // v3: append the per-segment mean latent to the aggregation input
	EdgeWeightAgg  bool    // v4: weight 1-ring neighbours by sqrt(diagH[neighbour])
	ResidualSkip   bool    // v4: residual-skip direction output (DirOutDim = 5 with LocalScale)
	LocalScaleMax  float32 // per-vertex local scale exponent bound; 0 = effectiveLocalScaleMax default
}

// EffectiveAggLayers returns the configured aggregation layer count, minimum one.
func (cfg NeDOTrainConfig) EffectiveAggLayers() int {
	if cfg.NumAggLayers <= 0 {
		return 1
	}
	return cfg.NumAggLayers
}

// effectiveLocalScaleMax returns the per-vertex local scale exponent bound,
// mirroring nedo.Config.EffectiveLocalScaleMax: the explicitly configured
// LocalScaleMax when > 0, else 4.0 for a GlobalContext (v3), EdgeWeightAgg
// or ResidualSkip (v4) configuration and 2.0 otherwise. Callers such as
// cmd/eos-nedo/train.go pass cfg.EffectiveLocalScaleMax() explicitly, so
// the fallback only applies to
// direct NeDOTrainConfig users that leave LocalScaleMax unset. The trunk
// kernels emit the raw local-scale exponent; the clamp itself lives with
// the caller (see nedo_train_linux.go), which reads this bound.
func (c NeDOTrainConfig) effectiveLocalScaleMax() float32 {
	if c.LocalScaleMax > 0 {
		return c.LocalScaleMax
	}
	if c.GlobalContext || c.EdgeWeightAgg || c.ResidualSkip {
		return 4.0
	}
	return 2.0
}

// EffectiveLocalScaleMax returns effectiveLocalScaleMax (see its comment).
func (c NeDOTrainConfig) EffectiveLocalScaleMax() float32 {
	return c.effectiveLocalScaleMax()
}

// AggInputDim returns the aggregation input width. Layout: [0:H] is the
// 1-ring neighbour mean; with LaplacianAgg, [H:2H] is (v - mean); with
// GlobalContext, the next H-wide block (starting at H, or 2H when the
// Laplacian block is present) is the per-segment mean latent (gMean).
// Hence 3H when both are set, 2H when either is set, else H.
func (cfg NeDOTrainConfig) AggInputDim() int {
	if cfg.LaplacianAgg && cfg.GlobalContext {
		return 3 * cfg.LatentDim
	}
	if cfg.LaplacianAgg || cfg.GlobalContext {
		return 2 * cfg.LatentDim
	}
	return cfg.LatentDim
}

// aggInputDim is the unexported alias used internally (and by
// NeDOTrunkTensorSizes for the agg W1 width).
func (c NeDOTrainConfig) aggInputDim() int {
	return c.AggInputDim()
}

// DirOutDim returns the direction head output width (5 with a local scale
// and the v4 residual skip, 4 with a local scale, else 3).
func (cfg NeDOTrainConfig) DirOutDim() int {
	if cfg.LocalScale && cfg.ResidualSkip {
		return 5
	}
	if cfg.LocalScale {
		return 4
	}
	return 3
}

// NeDOTrunkTensorSizes returns the element counts of the trunk tensors in
// canonical TensorSpecs order: enc.{w1,b1,w2,b2}, then for each aggregation
// layer agg.{ln.weight,ln.bias,w1,b1,w2,b2} (agg.<l>.* for l > 0), then
// dir.{ln.weight,ln.bias,w1,b1,w2,b2}. The scale head is not part of the
// trunk: it works on one vector per mesh and stays on the CPU.
func NeDOTrunkTensorSizes(cfg NeDOTrainConfig) []int {
	h, f := cfg.LatentDim, cfg.InputDim
	aggIn := cfg.aggInputDim()
	dirOut := cfg.DirOutDim()
	sizes := []int{h * f, h, h * h, h}
	for l := 0; l < cfg.EffectiveAggLayers(); l++ {
		sizes = append(sizes, aggIn, aggIn, 4*h*aggIn, 4*h, h*4*h, h)
	}
	return append(sizes, h, h, h*h, h, dirOut*h, dirOut)
}
