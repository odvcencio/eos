package eosruntime

import (
	"fmt"
	"strconv"
	"strings"
)

// Qwen4TTCProfile defines a server-side reasoning preset (either bound to a
// virtual model alias like "<alias>-auto", "<alias>-think", "<alias>-max", or
// applied as --qwen4-default-ttc on the base model alias) so standard OpenAI
// clients automatically gain parallel/adaptive test-time compute without custom
// request JSON fields.
type Qwen4TTCProfile struct {
	Name                     string
	Suffix                   string
	Mode                     Qwen4TTCMode
	Samples                  int
	Survivors                int
	StepTokens               int
	Verifier                 Qwen4TTCVerifier
	StepVerifier             Qwen4TTCVerifier
	AdaptiveEntropyThreshold float64
	IncludeGreedyAnchor      bool
}

type qwen4ProfileBinding struct {
	slot      *qwen4LMSlot
	baseAlias string
	profile   Qwen4TTCProfile
}

// DefaultQwen4VirtualProfiles returns the built-in intelligence profiles exposed
// alongside a resident batched Qwen4 model (zero extra VRAM; shares the exact
// same resident GPU weights).
func DefaultQwen4VirtualProfiles(maxBatch int, adaptiveThreshold float64) []Qwen4TTCProfile {
	if maxBatch < 2 {
		return nil
	}
	if adaptiveThreshold <= 0 {
		adaptiveThreshold = DefaultQwen4AdaptiveEntropyThreshold
	}
	thinkSamples := min(4, maxBatch)
	maxSamples := min(8, maxBatch)
	return []Qwen4TTCProfile{
		{
			Name:                     "auto",
			Suffix:                   "-auto",
			Mode:                     Qwen4TTCAdaptive,
			Samples:                  thinkSamples,
			Verifier:                 Qwen4TTCVerifyMajoritySelf,
			AdaptiveEntropyThreshold: adaptiveThreshold,
			IncludeGreedyAnchor:      true,
		},
		{
			Name:                "think",
			Suffix:              "-think",
			Mode:                Qwen4TTCBestOfN,
			Samples:             thinkSamples,
			Verifier:            Qwen4TTCVerifyMajoritySelf,
			IncludeGreedyAnchor: true,
		},
		{
			Name:                "max",
			Suffix:              "-max",
			Mode:                Qwen4TTCTreeSearch,
			Samples:             maxSamples,
			Survivors:           max(1, maxSamples/2),
			StepTokens:          64,
			Verifier:            Qwen4TTCVerifyMajoritySelf,
			IncludeGreedyAnchor: true,
		},
	}
}

// ParseQwen4DefaultTTC parses a --qwen4-default-ttc preset specification:
// "", "off", "none", "fast" -> nil (fast B=1 default)
// "auto", "adaptive" -> adaptive entropy-gated B=4 majority_verify
// "think" -> best_of_n B=4 majority_verify
// "max" -> tree_search B=8 survivors=4 step=64 majority_verify
// "best_of_n:N[:verifier]" / "tree_search:N[:verifier]" / "adaptive:N[:threshold]"
func ParseQwen4DefaultTTC(spec string, adaptiveThreshold float64) (*Qwen4TTCProfile, error) {
	s := strings.ToLower(strings.TrimSpace(spec))
	if adaptiveThreshold <= 0 {
		adaptiveThreshold = DefaultQwen4AdaptiveEntropyThreshold
	}
	switch s {
	case "", "off", "none", "fast":
		return nil, nil
	case "auto", "adaptive":
		return &Qwen4TTCProfile{
			Name:                     "auto",
			Mode:                     Qwen4TTCAdaptive,
			Samples:                  4,
			Verifier:                 Qwen4TTCVerifyMajoritySelf,
			AdaptiveEntropyThreshold: adaptiveThreshold,
			IncludeGreedyAnchor:      true,
		}, nil
	case "think":
		return &Qwen4TTCProfile{
			Name:                "think",
			Mode:                Qwen4TTCBestOfN,
			Samples:             4,
			Verifier:            Qwen4TTCVerifyMajoritySelf,
			IncludeGreedyAnchor: true,
		}, nil
	case "max":
		return &Qwen4TTCProfile{
			Name:                "max",
			Mode:                Qwen4TTCTreeSearch,
			Samples:             8,
			Survivors:           4,
			StepTokens:          64,
			Verifier:            Qwen4TTCVerifyMajoritySelf,
			IncludeGreedyAnchor: true,
		}, nil
	}

	parts := strings.Split(s, ":")
	if len(parts) < 2 || len(parts) > 3 {
		return nil, fmt.Errorf("invalid --qwen4-default-ttc %q: use off, auto, think, max, best_of_n:N[:verifier], tree_search:N[:verifier], or adaptive:N[:threshold]", spec)
	}
	mode := Qwen4TTCMode(parts[0])
	if mode != Qwen4TTCBestOfN && mode != Qwen4TTCTreeSearch && mode != Qwen4TTCAdaptive {
		return nil, fmt.Errorf("invalid --qwen4-default-ttc mode %q", parts[0])
	}
	n, err := strconv.Atoi(parts[1])
	if err != nil || n < 2 || n > 16 {
		return nil, fmt.Errorf("invalid --qwen4-default-ttc sample count %q (want 2..16)", parts[1])
	}
	prof := &Qwen4TTCProfile{
		Name:                s,
		Mode:                mode,
		Samples:             n,
		Verifier:            Qwen4TTCVerifyMajoritySelf,
		IncludeGreedyAnchor: true,
	}
	if mode == Qwen4TTCTreeSearch {
		prof.Survivors = max(1, n/2)
		prof.StepTokens = 64
	}
	if mode == Qwen4TTCAdaptive {
		prof.AdaptiveEntropyThreshold = adaptiveThreshold
		if len(parts) == 3 {
			thr, terr := strconv.ParseFloat(parts[2], 64)
			if terr != nil || thr <= 0 {
				return nil, fmt.Errorf("invalid adaptive entropy threshold %q", parts[2])
			}
			prof.AdaptiveEntropyThreshold = thr
		}
		return prof, nil
	}
	if len(parts) == 3 {
		v := Qwen4TTCVerifier(parts[2])
		switch v {
		case Qwen4TTCVerifyMajority, Qwen4TTCVerifySelf, Qwen4TTCVerifyMajoritySelf, Qwen4TTCVerifyLogProb:
			prof.Verifier = v
		default:
			return nil, fmt.Errorf("invalid --qwen4-default-ttc verifier %q", parts[2])
		}
	}
	return prof, nil
}
