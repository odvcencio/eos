package eosserve

import (
	"context"
	"io"

	"m31labs.dev/eos/internal/glimmerserve"
	eosruntime "m31labs.dev/eos/runtime"
)

// ServeGlimmer maps a unified consumer ServingPlan onto glimmerserve.Serve.
func ServeGlimmer(ctx context.Context, info eosruntime.CheckpointInfo, plan ServingPlan, opts ServeOptions, stderr io.Writer) error {
	modelID := opts.ModelID
	if modelID == "" {
		modelID = "muse-glimmer-1.5-30b-nvfp4"
	}
	dflashDir := plan.DFlashDir
	if plan.Speculative == "off" || plan.Speculative == "prompt" {
		dflashDir = ""
	}
	return glimmerserve.Serve(ctx, glimmerserve.Config{
		ModelDir:     info.Path,
		ModelID:      modelID,
		Addr:         opts.ListenAddr,
		VRAMCapGiB:   plan.VRAMCapGiB,
		PinSpillMiB:  plan.PinSpillMiB,
		KVBits:       plan.KVBits,
		MaxCtx:       plan.MaxCtx,
		PrefillBatch: plan.PrefillBatch,
		SlotPrefill:  plan.SlotPrefill,
		MaxBatch:     plan.MaxBatch,
		DFlashDir:    dflashDir,
		DFlashMode:   plan.DFlashMode,
		TQ3Fit:       plan.TQ3Fit,
		PrefillNode:  opts.PrefillNode,
		Stderr:       stderr,
	})
}
