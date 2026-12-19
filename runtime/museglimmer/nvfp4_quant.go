package museglimmer

import (
	"fmt"
	"math"
)

// EncodeUE4M3 encodes a nonnegative value to finite UE4M3 with round-to-nearest.
func EncodeUE4M3(v float32) byte {
	if !(v > 0) {
		return 0
	}
	if v >= 448 {
		return 0x7e
	}
	best, dist := byte(0), float32(math.Inf(1))
	for i := 0; i < 0x7f; i++ {
		d := float32(math.Abs(float64(DecodeUE4M3(byte(i)) - v)))
		if d < dist {
			best, dist = byte(i), d
		}
	}
	return best
}

// EncodeFP4E2M1 returns the nearest signed E2M1 code.
func EncodeFP4E2M1(x float32) byte {
	vals := [...]float32{0, .5, 1, 1.5, 2, 3, 4, 6}
	a := float32(math.Abs(float64(x)))
	best := 0
	dist := float32(math.Inf(1))
	for i, v := range vals {
		d := float32(math.Abs(float64(a - v)))
		if d < dist {
			best, dist = i, d
		}
	}
	if x < 0 {
		best |= 8
	}
	return byte(best)
}

// QuantizeNVFP4CPU quantizes row-major values using 16-value scale groups.
func QuantizeNVFP4CPU(x []float32, rows, cols int) (codes, scales []byte, globalScale float32, err error) {
	if rows < 0 || cols < 0 || cols%16 != 0 || len(x) != rows*cols {
		return nil, nil, 0, fmt.Errorf("invalid NVFP4 dimensions or input length")
	}
	mx := float32(0)
	for _, v := range x {
		if a := float32(math.Abs(float64(v))); a > mx {
			mx = a
		}
	}
	globalScale = 1
	if mx > 0 {
		globalScale = mx / 2688
	}
	codes = make([]byte, (len(x)+1)/2)
	scales = make([]byte, rows*cols/16)
	for g := range scales {
		start := g * 16
		m := float32(0)
		for _, v := range x[start : start+16] {
			if a := float32(math.Abs(float64(v))); a > m {
				m = a
			}
		}
		s := EncodeUE4M3(m / (6 * globalScale))
		scales[g] = s
		dec := DecodeUE4M3(s)
		inv := float32(0)
		if dec > 0 {
			inv = 1 / (globalScale * dec)
		}
		for j := 0; j < 16; j++ {
			c := EncodeFP4E2M1(x[start+j] * inv)
			i := start + j
			if i%2 == 0 {
				codes[i/2] = c
			} else {
				codes[i/2] |= c << 4
			}
		}
	}
	return
}
