package main

import (
	"context"
	"fmt"
	"io"

	eosruntime "m31labs.dev/eos/runtime"
)

type serveRoute int

const (
	serveRouteUnknown serveRoute = iota
	serveRouteGlimmer
	serveRouteRecurrentMoE
	serveRouteLoopedMoE
	serveRouteMLLLM
	serveRouteMLLEmbed
)

func resolveUnifiedServeTarget(ctx context.Context, target, modelsDir string, includeVision bool, logW io.Writer) (serveRoute, eosruntime.CheckpointInfo, error) {
	resolved := target
	if eosruntime.IsHFRef(target) {
		res, err := eosruntime.PullHFRepo(ctx, target, eosruntime.HFPullOptions{
			ModelsDir:     modelsDir,
			IncludeVision: includeVision,
			LogWriter:     logW,
		})
		if err != nil {
			return serveRouteUnknown, eosruntime.CheckpointInfo{}, err
		}
		resolved = res.Dir
	}
	info, err := eosruntime.DetectCheckpoint(resolved)
	if err != nil {
		return serveRouteUnknown, info, fmt.Errorf("inspect %q: %w", target, err)
	}
	switch info.Kind {
	case eosruntime.CheckpointMuseGlimmer:
		return serveRouteGlimmer, info, nil
	case eosruntime.CheckpointRecurrentMoE:
		return serveRouteRecurrentMoE, info, nil
	case eosruntime.CheckpointLoopedMoE:
		return serveRouteLoopedMoE, info, nil
	case eosruntime.CheckpointMLL:
		if info.IsLM {
			return serveRouteMLLLM, info, nil
		}
		return serveRouteMLLEmbed, info, nil
	case eosruntime.CheckpointGGUF:
		if info.GGUF != nil {
			return serveRouteUnknown, info, fmt.Errorf(
				"detected GGUF v%d file (%d tensors, %d kv entries) at %s; Eos serves safetensors/Hugging Face checkpoints and .mll packages natively (convert or pass an HF/safetensors directory)",
				info.GGUF.Version, info.GGUF.TensorCount, info.GGUF.KVCount, info.Path,
			)
		}
		return serveRouteUnknown, info, fmt.Errorf("detected GGUF file at %s; Eos serves safetensors/Hugging Face checkpoints and .mll packages natively", info.Path)
	case eosruntime.CheckpointMistral:
		return serveRouteUnknown, info, fmt.Errorf("detected Mistral checkpoint (%s / %s) at %s; use `eos-mistral` until unified Mistral serving lands", info.ModelType, info.Arch, info.Path)
	default:
		return serveRouteUnknown, info, fmt.Errorf("unrecognized checkpoint at %s (model_type=%q arch=%q)", info.Path, info.ModelType, info.Arch)
	}
}
