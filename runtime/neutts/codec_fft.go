package neutts

import (
	"math"
	"math/bits"
	"runtime"
	"sync"
)

const (
	codecBins   = codecFFTSize/2 + 1
	codecRadix2 = 128
	codecGroups = codecFFTSize / codecRadix2
)

type inverseCodecFFT struct {
	roots  [codecFFTSize]complex64
	window [codecFFTSize]float32
}

func newInverseCodecFFT() inverseCodecFFT {
	var fft inverseCodecFFT
	for i := range fft.roots {
		sine, cosine := math.Sincos(2 * math.Pi * float64(i) / codecFFTSize)
		fft.roots[i] = complex(float32(cosine), float32(sine))
		fft.window[i] = float32(0.5 - 0.5*cosine)
	}
	return fft
}

// Reuse the convolution columns once the spectrum has been computed.
// The returned samples outlive the scratch lease.
func (fft *inverseCodecFFT) waveform(spectrum []float32, frames int, scratch []float32) []float32 {
	const pad = (codecFFTSize - FrameSamples) / 2
	size := frames * FrameSamples
	output, envelope := make([]float32, size), scratch[:size]
	clear(envelope)
	allSamples := scratch[size:][:frames*codecFFTSize]
	workers := min(frames, runtime.GOMAXPROCS(0))
	run := func(first, last int) {
		var bins [codecBins]complex64
		var groups [codecGroups][codecRadix2]complex64
		for frame := first; frame < last; frame++ {
			logMag := spectrum[2*codecBins*frame:][:codecBins]
			phase := spectrum[2*codecBins*frame+codecBins:][:codecBins]
			for i := range bins {
				sine, cosine := math.Sincos(float64(phase[i]))
				mag := min(float32(math.Exp(float64(logMag[i]))), 100)
				bins[i] = complex(mag*float32(cosine), mag*float32(sine))
			}
			fft.frame((*[codecFFTSize]float32)(allSamples[frame*codecFFTSize:]), &bins, &groups)
		}
	}
	if workers <= 1 {
		run(0, frames)
	} else {
		chunk := (frames + workers - 1) / workers
		var wg sync.WaitGroup
		for first := chunk; first < frames; first += chunk {
			wg.Add(1)
			go func(f int) {
				defer wg.Done()
				run(f, min(f+chunk, frames))
			}(first)
		}
		run(0, chunk)
		wg.Wait()
	}
	for frame := range frames {
		start := frame*FrameSamples - pad
		samples := allSamples[frame*codecFFTSize:][:codecFFTSize]
		for i := max(0, -start); i < min(codecFFTSize, size-start); i++ {
			w := fft.window[i]
			output[start+i] += samples[i] * w
			envelope[start+i] += w * w
		}
	}
	for i := range output {
		output[i] /= envelope[i]
	}
	return output
}

func (fft *inverseCodecFFT) frame(dst *[codecFFTSize]float32, bins *[codecBins]complex64, scratch ...*[codecGroups][codecRadix2]complex64) {
	var local [codecGroups][codecRadix2]complex64
	groups := &local
	if len(scratch) != 0 {
		groups = scratch[0]
	}
	// Factor the 1920-point transform into 15 radix-2 transforms of
	// length 128, followed by the 15-term recombination.
	for residue := range groups {
		group := &groups[residue]
		for i := range group {
			k := codecGroups*i + residue
			var value complex64
			switch {
			case k == 0 || k == codecFFTSize/2:
				value = complex(real(bins[k]), 0)
			case k < codecBins:
				value = bins[k]
			default:
				g := bins[codecFFTSize-k]
				value = complex(real(g), -imag(g))
			}
			group[bitReverse128[i]] = value
		}
		fft.radixTwoStages(group)
	}
	// Stream each group across the output in the same summation order.
	// The phase advances by at most 14, so it wraps at most once per sample.
	clear(dst[:])
	for residue := range groups {
		group := &groups[residue]
		phase := 0
		for i := range dst {
			dst[i] += real(group[i%codecRadix2] * fft.roots[phase])
			phase += residue
			if phase >= codecFFTSize {
				phase -= codecFFTSize
			}
		}
	}
	for i := range dst {
		dst[i] /= codecFFTSize
	}
}

var bitReverse128 = func() [codecRadix2]uint8 {
	var reversed [codecRadix2]uint8
	for i := range reversed {
		reversed[i] = bits.Reverse8(uint8(i)) >> 1
	}
	return reversed
}()

func (fft *inverseCodecFFT) radixTwoStages(group *[codecRadix2]complex64) {
	for width := 2; width <= len(group); width *= 2 {
		half, stride := width/2, codecFFTSize/width
		for start := 0; start < len(group); start += width {
			for i := range half {
				even := group[start+i]
				odd := group[start+i+half] * fft.roots[i*stride]
				group[start+i], group[start+i+half] = even+odd, even-odd
			}
		}
	}
}
