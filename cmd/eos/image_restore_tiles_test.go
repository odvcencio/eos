package main

import (
	"errors"
	"slices"
	"testing"
)

// Use neighboring pixels and a grid-dependent gain to catch seams, shifted
// sampling origins and stale scratch at partial tiles on CPU-only builders.
type tileProbe struct {
	w, h, reach, calls int
	fail               error
}

func (*tileProbe) Close()             {}
func (*tileProbe) DeviceBytes() int64 { return 0 }
func (p *tileProbe) RunRGB(src []byte, dst []float32) error {
	p.calls++
	if p.fail != nil {
		return p.fail
	}
	for y := range p.h {
		for x := range p.w {
			a := 3 * (y*p.w + x)
			b := 3 * (min(p.h-1, y+p.reach)*p.w + max(0, x-p.reach))
			c := 3 * (max(0, y-p.reach)*p.w + min(p.w-1, x+p.reach))
			for ch := range 3 {
				dst[a+ch] = float32(src[a+ch]) + float32(src[b+ch])*2 + float32(src[c+ch])*3 + float32(x%16+16*(y%16))
			}
		}
	}
	return nil
}

func TestDenoiseTiles(t *testing.T) {
	for _, size := range [][2]int{{1, 1}, {201, 1}, {2, 305}, {512, 256}, {291, 349}, {127, 130}} {
		w, h := size[0], size[1]
		for _, ctrl := range []bool{true, false} {
			r, err := planDenoiseTiles(w, h, 64, ctrl)
			if err != nil {
				t.Fatal(err)
			}
			reach := 14
			if ctrl {
				reach += 32
			}
			probe := &tileProbe{w: r.width, h: r.height, reach: reach}
			r.device = probe
			input := make([]byte, w*h*3)
			want, got := make([]float32, len(input)), make([]float32, len(input))
			for run := range 2 {
				for i := range input {
					input[i] = byte(i*19 + i/23 + run)
				}
				full := &tileProbe{w: w, h: h, reach: reach}
				if err := full.RunRGB(input, want); err != nil {
					t.Fatal(err)
				}
				if err := r.RunRGB(input, got); err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(got, want) || probe.calls != (run+1)*r.tiles {
					t.Fatalf("tile mismatch %dx%d controller=%v", w, h, ctrl)
				}
			}
			probe.fail = errors.New("stop")
			if err := r.RunRGB(input, got); !errors.Is(err, probe.fail) {
				t.Fatal(err)
			}
		}
	}
	for _, bad := range []int{-1, 17, 8208} {
		if _, err := planDenoiseTiles(1024, 512, bad, false); err == nil {
			t.Errorf("accepted invalid tile size %d", bad)
		}
	}
}
