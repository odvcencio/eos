package directml

import (
	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backends/internal/fallback"
)

// New returns the DirectML backend. Execution currently uses host fallback;
// call NewStrict to reject host execution when a device implementation is required.
func New() *fallback.Backend {
	return fallback.New(eosartifact.BackendDirectML, "DirectML")
}

func NewStrict() *fallback.Backend {
	b := New()
	b.SetRequireDeviceExecution(true)
	return b
}
