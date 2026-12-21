//go:build !(linux && (amd64 || arm64))

package main

import (
	"fmt"

	"m31labs.dev/eos/runtime/nemotronh"
)

func runGPUBench(res map[string]any, x, B, C, dt, dtB, aLog, D, upOut, wDownT, eW []float32,
	cfg nemotronh.NemotronHConfig, seqLen, iters int) error {
	return fmt.Errorf("CUDA bench only supported on linux")
}
