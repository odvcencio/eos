//go:build !linux || !cgo

package cuda

func cleanupFastBERTInferenceState(_ *deviceRuntime) {}
