//go:build !darwin || !cgo

package metal

import (
	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
)

func (e *executor) runFastBERTMetal(_ eosartifact.Step, _ eosartifact.ValueType, _ []*backend.Tensor) (backend.StepDispatchResult, bool, error) {
	return backend.StepDispatchResult{}, false, nil
}
