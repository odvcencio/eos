package cuda

// NeDOTrainConfig sizes a NeDOTrainEngine.
type NeDOTrainConfig struct {
	LatentDim    int // H
	InputDim     int // F (21 for K_his = 3)
	LayerNormEps float32
}

// NeDOTrunkTensorSizes returns the element counts of the 16 trunk tensors in
// canonical order: enc.{w1,b1,w2,b2}, agg.{ln.weight,ln.bias,w1,b1,w2,b2},
// dir.{ln.weight,ln.bias,w1,b1,w2,b2}. The scale head is not part of the
// trunk: it works on one vector per mesh and stays on the CPU.
func NeDOTrunkTensorSizes(cfg NeDOTrainConfig) []int {
	h, f := cfg.LatentDim, cfg.InputDim
	return []int{
		h * f, h, h * h, h,
		h, h, 4 * h * h, 4 * h, 4 * h * h, h,
		h, h, h * h, h, 3 * h, 3,
	}
}
