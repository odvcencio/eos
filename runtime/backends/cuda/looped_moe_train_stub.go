//go:build !((linux && (amd64 || arm64)) || (windows && amd64))

package cuda

import (
	"fmt"

	"m31labs.dev/eos/runtime/backend"
)

var _ backend.LoopedMoETrainAccelerator = (*ResidentExperts)(nil)

const loopedTrainStubUnavailable = "looped CUDA training requires Linux amd64/arm64 or Windows amd64"

func (*ResidentExperts) TrainBackendName() string { return "" }

func (*ResidentExperts) LoRAForwardBatch(x, a, b, dst []float32, batch, inDim, outDim, rank int, scale float32) error {
	return fmt.Errorf(loopedTrainStubUnavailable)
}

func (*ResidentExperts) LoRABackwardBatch(x, dy, a, b, dA, dB, dx []float32, batch, inDim, outDim, rank int, scale float32) error {
	return fmt.Errorf(loopedTrainStubUnavailable)
}

func (*ResidentExperts) AdamWUpdate(param, grad, m, v []float32, lr, beta1, beta2, eps, weightDecay float32, step int) error {
	return fmt.Errorf(loopedTrainStubUnavailable)
}

func (*ResidentExperts) CrossEntropyKLBackward(logits, baseLogits []float32, targets []int32, mask []uint8, lambdaKL float32, dLogits []float32) (float64, float64, int, error) {
	return 0, 0, 0, fmt.Errorf(loopedTrainStubUnavailable)
}
