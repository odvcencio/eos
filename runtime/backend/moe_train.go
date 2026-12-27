package backend

// Holds per-step LoRA gradient inputs.
type LoopedLoRAGradStep struct {
	Layer   int
	Target  MoENeedleTarget
	X       []float32
	DY      []float32
	A       []float32
	B       []float32
	InDim   int
	OutDim  int
	Rank    int
	Scale   float32
}

// Runs batched LoRA training primitives.
type LoopedMoETrainAccelerator interface {
	// Returns accelerator backend identifier.
	TrainBackendName() string
	// Accumulates scaled low-rank forward output.
	LoRAForwardBatch(x, a, b, dst []float32, batch, inDim, outDim, rank int, scale float32) error
	// Accumulates low-rank parameter and input gradients.
	LoRABackwardBatch(x, dy, a, b, dA, dB, dx []float32, batch, inDim, outDim, rank int, scale float32) error
	// Applies one AdamW optimizer step.
	AdamWUpdate(param, grad, m, v []float32, lr, beta1, beta2, eps, weightDecay float32, step int) error
	// Computes CE, KL gradients and losses.
	CrossEntropyKLBackward(logits, baseLogits []float32, targets []int32, mask []uint8, lambdaKL float32, dLogits []float32) (ceLoss, klLoss float64, validTokens int, err error)
}

// PackedAdamWAccelerator optionally combines small tensors with the same
// optimizer settings. A zero limit requests ordinary AdamWUpdate calls.
type PackedAdamWAccelerator interface {
	// AdamWPackLimit returns the maximum number of parameters per update.
	AdamWPackLimit() int
	// AdamWUpdatePacked takes four consecutive, equally sized spans:
	// parameters, first moments, second moments, gradients. It updates
	// the first three in place and never retains a reference to state.
	AdamWUpdatePacked(state []float32, lr, beta1, beta2, eps, weightDecay float32, step int) error
}

// Computes transpose vocab head projection.
type VocabHeadTransposeExecutor interface {
	BackwardVocabHead(dx, dLogits []float32) error
}

// Computes exact routed expert backward.
type ResidentExpertBackwardExecutor interface {
	BackwardResident(layer int, dx, dWeights, input, dOut []float32, routes []ExpertRoute) error
}
