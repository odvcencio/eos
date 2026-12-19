package museglimmer

import (
	"math"
	"os"
	"strings"
)

// GEMMAlignment documents the BF16/FP16 Tensor Core fast-path alignment.
// Second-operand dimensions not divisible by 8 fall off a 4-9x cliff on SM120.
const GEMMAlignment = 8

// AlignGEMMDim rounds n up to the next multiple of GEMMAlignment.
func AlignGEMMDim(n int) int {
	if n <= 0 {
		return GEMMAlignment
	}
	rem := n % GEMMAlignment
	if rem == 0 {
		return n
	}
	return n + (GEMMAlignment - rem)
}

// IsGEMMAligned reports whether n is a positive multiple of GEMMAlignment.
func IsGEMMAligned(n int) bool {
	return n > 0 && n%GEMMAlignment == 0
}

// FusionFlags controls promoted fused kernels with a single global kill switch
// (EOS_FUSED_ALL_PROMOTED=0) plus per-kernel overrides for instant A/B bisection.
type FusionFlags struct {
	AllPromoted      bool `json:"all_promoted"`
	QKVGate          bool `json:"qkv_gate"`
	GateUpSwiGLU     bool `json:"gate_up_swiglu"`
	PostNormPreNorm  bool `json:"postnorm_prenorm"`
	SplitKVAttention bool `json:"split_kv_attention"`
	LMHeadArgmax     bool `json:"lm_head_argmax"`
	RecurrentMoE     bool `json:"recurrent_moe"`
}

func envBoolDefault(key string, def bool) bool {
	v := strings.TrimSpace(strings.ToLower(os.Getenv(key)))
	if v == "" {
		return def
	}
	switch v {
	case "0", "false", "no", "off":
		return false
	case "1", "true", "yes", "on":
		return true
	default:
		return def
	}
}

// FusionFlagsFromEnv reads EOS_FUSED_ALL_PROMOTED and per-kernel overrides.
// Setting EOS_FUSED_ALL_PROMOTED=0 disables every promoted fused kernel at once.
func FusionFlagsFromEnv() FusionFlags {
	all := envBoolDefault("EOS_FUSED_ALL_PROMOTED", true)
	if !all {
		return FusionFlags{}
	}
	return FusionFlags{
		AllPromoted:      true,
		QKVGate:          envBoolDefault("EOS_FUSED_QKV_GATE", true),
		GateUpSwiGLU:     envBoolDefault("EOS_FUSED_GATE_UP", true),
		PostNormPreNorm:  envBoolDefault("EOS_FUSED_POSTNORM_PRENORM", true),
		SplitKVAttention: envBoolDefault("EOS_FUSED_SPLIT_KV", true),
		LMHeadArgmax:     envBoolDefault("EOS_FUSED_LMHEAD_ARGMAX", true),
		RecurrentMoE:     envBoolDefault("EOS_FUSED_RECURRENT_MOE", true),
	}
}

// EffGeoMean computes the full-N effective geometric mean speedup, scoring any
// missing or failed benchmark entries (where len(speedups) < totalN or v <= 0)
// as 1.0x so crashing kernels cannot win survivorship-biased averages.
func EffGeoMean(speedups []float64, totalN int) float64 {
	if totalN <= 0 {
		return 1.0
	}
	logSum := 0.0
	for i := 0; i < totalN; i++ {
		v := 1.0
		if i < len(speedups) && !math.IsNaN(speedups[i]) && !math.IsInf(speedups[i], 0) && speedups[i] > 0 {
			v = speedups[i]
		}
		logSum += math.Log(v)
	}
	return math.Exp(logSum / float64(totalN))
}
