package neutts

import (
	"fmt"
	"slices"
)

// A performance belongs to a single seed in one offline render. Only the
// immediately preceding cue is retained, even in a long chain of pickups.
type performance struct {
	tokens   []int32
	complete bool
}

func (l Line) minimum() int {
	if l.short {
		return 10 // Allow a stop after 200 ms for brief interjections.
	}
	return speechMinTokens
}

// The text prompt already includes the preceding line's phonemes. Supply
// the matching speech to both Air and NeuCodec without replaying it.
func (a *Air) withPickup(line Line, take *performance) (Line, []uint16, error) {
	if take == nil || !take.complete || len(take.tokens) == 0 {
		return Line{}, nil, fmt.Errorf("pickup requires a completed preceding take in the same WAV render")
	}
	line.Prompt = append(slices.Clone(line.pickupPrompt), take.tokens...)
	if a.generationLimit(line) <= line.minimum() {
		return Line{}, nil, fmt.Errorf("pickup leaves too little room for speech and a stop token")
	}
	ref := make([]uint16, 0, len(take.tokens))
	for _, id := range take.tokens {
		ref = append(ref, a.speech[id])
	}
	return line, ref, nil
}

// A long pause after the reference can prompt Air to emit only silence.
// Keep the original WAV intact and trim only the conditioning tokens.
func activeFrames(samples []float32) (int, int, bool) {
	first, last, count := -1, 0, 0
	for i := 0; i < len(samples)/FrameSamples; i++ {
		var energy float64
		for _, x := range samples[i*FrameSamples : (i+1)*FrameSamples] {
			energy += float64(x) * float64(x)
		}
		if energy < FrameSamples*1e-5 {
			continue
		}
		if first < 0 {
			first = i
		}
		last = i + 1
		count++
	}
	return max(first-2, 0), last, count >= 4
}

func (p *performance) trim(samples []float32) bool {
	first, end, active := activeFrames(samples)
	if !active || len(samples) != len(p.tokens)*FrameSamples {
		*p = performance{}
		return false
	}
	p.tokens = p.tokens[first:end]
	return true
}

// Each retry turns off one option on the render-local line. Never alter
// the compiled script or carry a failed take over to the next seed.
func (l *Line) retryReason(active, ended bool) (string, error) {
	switch {
	case l.pickup && (!active || !ended):
		l.pickup = false
		if !active {
			return "silent_pickup", nil
		}
		return "truncated_pickup", nil
	case !active && l.short:
		l.short = false
		return "silent_short", nil
	case !active:
		return "", fmt.Errorf("no active speech in WAV take")
	default:
		return "", nil
	}
}
