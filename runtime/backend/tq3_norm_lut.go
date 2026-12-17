package backend

import (
	"math"
	"os"
	"strconv"
	"strings"
	"sync"
)

// TQ3LogNormLUT describes a 1-byte logarithmic encoding of TQ3 row-group
// norms. Code 0 represents an exactly zero norm; codes 1..255 represent
// 2^(LogMin + (code-1)*LogStep). Keeping the encoding to one byte preserves
// the compact TQ3 bank layout while allowing the representable range to be
// narrowed to the norms a bank actually contains.
type TQ3LogNormLUT struct {
	LogMin  float64
	LogStep float64
}

// LegacyTQ3LogNormLUT returns the original TQ3 norm LUT. Its table matches
// float32(math.Exp2(float64(i-129)/8)) bit-for-bit for codes 1..255 (and 0
// for code 0): code 1 is 2^-16 and code 129 is 2^0.
func LegacyTQ3LogNormLUT() TQ3LogNormLUT {
	return TQ3LogNormLUT{LogMin: -16.0, LogStep: 0.125}
}

// NewTQ3LogNormLUT returns a LUT spanning log2 norms in [logMin, logMax]
// with 255 positive codes. When logMax <= logMin, LogStep is left at zero.
func NewTQ3LogNormLUT(logMin, logMax float64) TQ3LogNormLUT {
	lut := TQ3LogNormLUT{LogMin: logMin}
	if logMax > logMin {
		lut.LogStep = (logMax - logMin) / 254.0
	}
	return lut
}

// CalibrateTQ3LogNormLUT builds a LUT from observed norms. It scans the
// positive finite norms, finds the min/max of math.Log2(norm), and pads the
// range by one final step on each side so observed endpoints do not clamp.
// With no usable norms it returns the legacy LUT.
func CalibrateTQ3LogNormLUT(norms []float32) TQ3LogNormLUT {
	minL, maxL := math.Inf(1), math.Inf(-1)
	found := false
	for _, norm := range norms {
		if !(norm > 0) || math.IsInf(float64(norm), 0) {
			continue
		}
		l := math.Log2(float64(norm))
		if l < minL {
			minL = l
		}
		if l > maxL {
			maxL = l
		}
		found = true
	}
	if !found {
		return LegacyTQ3LogNormLUT()
	}
	if maxL == minL {
		// A single distinct norm: span one octave around it.
		return NewTQ3LogNormLUT(minL-0.5, maxL+0.5)
	}
	// Padding by one step on each side makes the final span
	// (maxL-minL)+2*step = 254*step, hence step = range/252.
	step := (maxL - minL) / 252.0
	return NewTQ3LogNormLUT(minL-step, maxL+step)
}

// Decode returns the norm represented by code. Code 0 decodes to zero.
func (l TQ3LogNormLUT) Decode(code byte) float32 {
	if code == 0 {
		return 0
	}
	return float32(math.Exp2(l.LogMin + float64(code-1)*l.LogStep))
}

// Encode returns the 1-byte code for norm, clamped to [1, 255] for positive
// norms. Non-positive and NaN norms encode as 0.
func (l TQ3LogNormLUT) Encode(norm float32) byte {
	if !(norm > 0) {
		return 0
	}
	if !(l.LogStep > 0) || math.IsInf(l.LogStep, 0) {
		// Degenerate LUT (zero/negative/NaN/Inf step): clamp to the
		// smallest positive code rather than dividing by the step.
		return 1
	}
	code := 1 + math.Round((math.Log2(float64(norm))-l.LogMin)/l.LogStep)
	if code < 1 {
		return 1
	}
	if code > 255 {
		return 255
	}
	return byte(code)
}

// Table returns all 256 decoded norms, indexed by code.
var tq3NormTableCache sync.Map

func (l TQ3LogNormLUT) Table() [256]float32 {
	if cached, ok := tq3NormTableCache.Load(l); ok {
		return cached.([256]float32)
	}
	var table [256]float32
	for i := 1; i < 256; i++ {
		table[i] = l.Decode(byte(i))
	}
	actual, _ := tq3NormTableCache.LoadOrStore(l, table)
	return actual.([256]float32)
}

// TQ3LogNormLUTFromEnv returns the calibrated LUT when
// EOS_TQ3_CALIBRATED_NORM=1, and the legacy LUT otherwise. The calibrated
// default spans log2 norms [-7, 5] (12 octaves, roughly 2.65x finer than
// legacy); EOS_TQ3_NORM_LOG_MIN and EOS_TQ3_NORM_LOG_MAX override the ends
// when they parse as floats. The boolean reports whether calibration was
// requested, so callers can preserve legacy behavior exactly when false.
func TQ3LogNormLUTFromEnv() (TQ3LogNormLUT, bool) {
	if strings.TrimSpace(os.Getenv("EOS_TQ3_CALIBRATED_NORM")) != "1" {
		return LegacyTQ3LogNormLUT(), false
	}
	logMin, logMax := -7.0, 5.0
	parse := func(name string, dst *float64) {
		raw := strings.TrimSpace(os.Getenv(name))
		if raw == "" {
			return
		}
		if v, err := strconv.ParseFloat(raw, 64); err == nil {
			*dst = v
		}
	}
	parse("EOS_TQ3_NORM_LOG_MIN", &logMin)
	parse("EOS_TQ3_NORM_LOG_MAX", &logMax)
	return NewTQ3LogNormLUT(logMin, logMax), true
}
