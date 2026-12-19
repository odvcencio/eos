package neutts

import (
	"math/rand"
	"testing"
)

func (fft *inverseCodecFFT) radixTwo(group *[codecRadix2]complex64) {
	for i, j := 1, 0; i < len(group); i++ {
		bit := len(group) / 2
		for j&bit != 0 {
			j ^= bit
			bit >>= 1
		}
		j ^= bit
		if i < j {
			group[i], group[j] = group[j], group[i]
		}
	}
	fft.radixTwoStages(group)
}

func legacyFrame(fft *inverseCodecFFT, dst *[codecFFTSize]float32, bins *[codecBins]complex64) {
	var groups [codecGroups][codecRadix2]complex64
	for residue := range groups {
		group := &groups[residue]
		for i := range group {
			k := codecGroups*i + residue
			switch {
			case k == 0 || k == codecFFTSize/2:
				group[i] = complex(real(bins[k]), 0)
			case k < codecBins:
				group[i] = bins[k]
			default:
				g := bins[codecFFTSize-k]
				group[i] = complex(real(g), -imag(g))
			}
		}
		fft.radixTwo(group)
	}
	for i := range dst {
		var sum float32
		for residue := range groups {
			sum += real(groups[residue][i%codecRadix2] * fft.roots[(residue*i)%codecFFTSize])
		}
		dst[i] = sum / codecFFTSize
	}
}

func TestInverseCodecFFTFrameMatchesLegacy(t *testing.T) {
	fft := newInverseCodecFFT()
	rng := rand.New(rand.NewSource(0x5eed))
	for trial := range 20 {
		var bins [codecBins]complex64
		for i := range bins {
			bins[i] = complex(rng.Float32()*2-1, rng.Float32()*2-1)
		}
		// Exercise the real-only endpoints explicitly.
		bins[0] = complex(rng.Float32()*2-1, 1)
		bins[codecBins-1] = complex(rng.Float32()*2-1, 1)
		var got, want [codecFFTSize]float32
		fft.frame(&got, &bins)
		legacyFrame(&fft, &want, &bins)
		for i := range got {
			if got[i] != want[i] {
				t.Fatalf("trial %d sample %d: got %g, legacy %g", trial, i, got[i], want[i])
			}
		}
	}
}

func BenchmarkInverseCodecFFTFrame(b *testing.B) {
	fft := newInverseCodecFFT()
	var bins [codecBins]complex64
	for i := range bins {
		bins[i] = complex(float32(i%17)/17, float32(i%13)/13)
	}
	var dst [codecFFTSize]float32
	b.ResetTimer()
	for range b.N {
		fft.frame(&dst, &bins)
	}
}
