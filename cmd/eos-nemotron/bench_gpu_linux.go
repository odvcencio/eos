//go:build linux && (amd64 || arm64)

package main

import (
	"math"

	"m31labs.dev/eos/runtime/nemotronh"
)

func runGPUBench(res map[string]any, x, B, C, dt, dtB, aLog, D, upOut, wDownT, eW []float32,
	cfg nemotronh.NemotronHConfig, seqLen, iters int) error {
	eng, err := nemotronh.NewCUDAEngine(0)
	if err != nil {
		return err
	}
	defer eng.Close()
	_, _, _, _, ssdMS, scanMS, err := eng.BenchMamba2SSDvsScan(
		x, B, C, dt, dtB, aLog, D,
		seqLen, cfg.MambaNumHeads, cfg.MambaHeadDim, cfg.SSMStateSize, cfg.NGroups, cfg.ChunkSize,
		0, float32(math.Inf(1)), iters)
	if err != nil {
		return err
	}
	_, _, spMS, dnMS, err := eng.BenchMoESparseReLU2(upOut, wDownT, eW,
		cfg.HiddenSize, cfg.MoeIntermediateSize, cfg.NumExpertsPerTok, iters)
	if err != nil {
		return err
	}
	res["backend"] = "cuda"
	res["device"] = eng.DeviceName
	res["mamba2_ssd_ms"] = ssdMS
	res["mamba2_scan_ms"] = scanMS
	res["mamba2_ssd_speedup"] = scanMS / ssdMS
	res["moe_sparse_ms"] = spMS
	res["moe_dense_ms"] = dnMS
	res["moe_sparse_speedup"] = dnMS / spMS
	return nil
}
