package eosruntime

import (
	"fmt"
	"strconv"
	"strings"
)

// RecurrentMoETTCProfile defines a server-side reasoning preset (either bound to a
// virtual model alias like "<alias>-auto", "<alias>-think", "<alias>-max", or
// applied as --recurrent-moe-default-ttc on the base model alias) so standard OpenAI
// clients automatically gain parallel/adaptive test-time compute without custom
// request JSON fields.
type RecurrentMoETTCProfile struct {
	Name                     string
	Suffix                   string
	Mode                     RecurrentMoETTCMode
	Samples                  int
	Survivors                int
	StepTokens               int
	Verifier                 RecurrentMoETTCVerifier
	StepVerifier             RecurrentMoETTCVerifier
	AdaptiveEntropyThreshold float64
	IncludeGreedyAnchor      bool
}

type recurrentMoEProfileBinding struct {
	slot      *recurrentMoELMSlot
	baseAlias string
	profile   RecurrentMoETTCProfile
}

// DefaultRecurrentMoEVirtualProfiles returns the built-in intelligence profiles exposed
// alongside a resident batched RecurrentMoE model (zero extra VRAM; shares the exact
// same resident GPU weights).
func DefaultRecurrentMoEVirtualProfiles(maxBatch int, adaptiveThreshold float64) []RecurrentMoETTCProfile {
	if maxBatch < 2 {
		return nil
	}
	if adaptiveThreshold <= 0 {
		adaptiveThreshold = DefaultRecurrentMoEAdaptiveEntropyThreshold
	}
	thinkSamples := min(4, maxBatch)
	maxSamples := min(8, maxBatch)
	return []RecurrentMoETTCProfile{
		{
			Name:                     "auto",
			Suffix:                   "-auto",
			Mode:                     RecurrentMoETTCAdaptive,
			Samples:                  thinkSamples,
			Verifier:                 RecurrentMoETTCVerifyMajoritySelf,
			AdaptiveEntropyThreshold: adaptiveThreshold,
			IncludeGreedyAnchor:      true,
		},
		{
			Name:                "think",
			Suffix:              "-think",
			Mode:                RecurrentMoETTCBestOfN,
			Samples:             thinkSamples,
			Verifier:            RecurrentMoETTCVerifyMajoritySelf,
			IncludeGreedyAnchor: true,
		},
		{
			Name:                "max",
			Suffix:              "-max",
			Mode:                RecurrentMoETTCTreeSearch,
			Samples:             maxSamples,
			Survivors:           max(1, maxSamples/2),
			StepTokens:          64,
			Verifier:            RecurrentMoETTCVerifyMajoritySelf,
			IncludeGreedyAnchor: true,
		},
	}
}

// ParseRecurrentMoEDefaultTTC parses a --recurrent-moe-default-ttc preset specification:
// "", "off", "none", "fast" -> nil (fast B=1 default)
// "auto", "adaptive" -> adaptive entropy-gated B=4 majority_verify
// "think" -> best_of_n B=4 majority_verify
// "max" -> tree_search B=8 survivors=4 step=64 majority_verify
// "best_of_n:N[:verifier]" / "tree_search:N[:verifier]" / "adaptive:N[:threshold]"
func ParseRecurrentMoEDefaultTTC(spec string, adaptiveThreshold float64) (*RecurrentMoETTCProfile, error) {
	s := strings.ToLower(strings.TrimSpace(spec))
	if adaptiveThreshold <= 0 {
		adaptiveThreshold = DefaultRecurrentMoEAdaptiveEntropyThreshold
	}
	switch s {
	case "", "off", "none", "fast":
		return nil, nil
	case "auto", "adaptive":
		return &RecurrentMoETTCProfile{
			Name:                     "auto",
			Mode:                     RecurrentMoETTCAdaptive,
			Samples:                  4,
			Verifier:                 RecurrentMoETTCVerifyMajoritySelf,
			AdaptiveEntropyThreshold: adaptiveThreshold,
			IncludeGreedyAnchor:      true,
		}, nil
	case "think":
		return &RecurrentMoETTCProfile{
			Name:                "think",
			Mode:                RecurrentMoETTCBestOfN,
			Samples:             4,
			Verifier:            RecurrentMoETTCVerifyMajoritySelf,
			IncludeGreedyAnchor: true,
		}, nil
	case "max":
		return &RecurrentMoETTCProfile{
			Name:                "max",
			Mode:                RecurrentMoETTCTreeSearch,
			Samples:             8,
			Survivors:           4,
			StepTokens:          64,
			Verifier:            RecurrentMoETTCVerifyMajoritySelf,
			IncludeGreedyAnchor: true,
		}, nil
	}

	parts := strings.Split(s, ":")
	if len(parts) < 2 || len(parts) > 3 {
		return nil, fmt.Errorf("invalid --recurrent-moe-default-ttc %q: use off, auto, think, max, best_of_n:N[:verifier], tree_search:N[:verifier], or adaptive:N[:threshold]", spec)
	}
	mode := RecurrentMoETTCMode(parts[0])
	if mode != RecurrentMoETTCBestOfN && mode != RecurrentMoETTCTreeSearch && mode != RecurrentMoETTCAdaptive {
		return nil, fmt.Errorf("invalid --recurrent-moe-default-ttc mode %q", parts[0])
	}
	n, err := strconv.Atoi(parts[1])
	if err != nil || n < 2 || n > 16 {
		return nil, fmt.Errorf("invalid --recurrent-moe-default-ttc sample count %q (want 2..16)", parts[1])
	}
	prof := &RecurrentMoETTCProfile{
		Name:                s,
		Mode:                mode,
		Samples:             n,
		Verifier:            RecurrentMoETTCVerifyMajoritySelf,
		IncludeGreedyAnchor: true,
	}
	if mode == RecurrentMoETTCTreeSearch {
		prof.Survivors = max(1, n/2)
		prof.StepTokens = 64
	}
	if mode == RecurrentMoETTCAdaptive {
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
		v := RecurrentMoETTCVerifier(parts[2])
		switch v {
		case RecurrentMoETTCVerifyMajority, RecurrentMoETTCVerifySelf, RecurrentMoETTCVerifyMajoritySelf, RecurrentMoETTCVerifyLogProb:
			prof.Verifier = v
		default:
			return nil, fmt.Errorf("invalid --recurrent-moe-default-ttc verifier %q", parts[2])
		}
	}
	return prof, nil
}
