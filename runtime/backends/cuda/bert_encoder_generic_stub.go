//go:build !linux || !cgo

package cuda

import (
	"fmt"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
)

func runGenericBERTCUDA(_ *deviceRuntime, _ *eosartifact.Module, _ eosartifact.Step, _ []*backend.Tensor) (*backend.Tensor, error) {
	return nil, fmt.Errorf("cuda generic BERT executor is unavailable without linux cgo")
}

func runGenericBERTCUDAWithMeta(_ *deviceRuntime, _ *eosartifact.Module, _ eosartifact.Step, _ []*backend.Tensor, _ *backend.BERTMemoryStats) (*backend.Tensor, string, error) {
	return nil, "", fmt.Errorf("cuda generic BERT executor is unavailable without linux cgo")
}
