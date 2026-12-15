package main

import (
	"fmt"

	"m31labs.dev/eos/runtime/imagerestore"
)

type denoiseDevice interface {
	RunRGB([]byte, []float32) error
	Close()
	DeviceBytes() int64
}

// One fixed-size device workspace is reused across all tiles and frames.
type denoiseRunner struct {
	device                        denoiseDevice
	frameW, frameH, width, height int
	stepX, stepY, halo, tiles     int
	input                         []byte
	output                        []float32
}

func planDenoiseTiles(w, h, tile int, controller bool) (*denoiseRunner, error) {
	if _, err := imagerestore.RGBBytes(w, h); err != nil {
		return nil, err
	}
	const align = imagerestore.StrengthTileSize
	if tile < 0 || tile > 8192 || tile%align != 0 {
		return nil, fmt.Errorf("--tile-size must be zero or a multiple of %d up to 8192", align)
	}
	r := &denoiseRunner{frameW: w, frameH: h, width: w, height: h, tiles: 1}
	if tile == 0 {
		return r, nil
	}
	// The two strided convolutions and both upsampling paths reach at most
	// 14 pixels from the output. A spatial controller also interpolates
	// neighboring tiles, each using a 3x3 neighborhood on the 16-pixel grid.
	r.halo = align
	if controller {
		r.halo += 2 * align
	}
	axis := func(n int) (size, step int) {
		// Preserve the global stride phase even at the right/bottom edge.
		// Shift the last tile inward instead of padding the image.
		size = min(n, tile+2*r.halo+n%align)
		if size == n {
			return size, n
		}
		return size, tile
	}
	r.width, r.stepX = axis(w)
	r.height, r.stepY = axis(h)
	r.tiles = ((w + r.stepX - 1) / r.stepX) * ((h + r.stepY - 1) / r.stepY)
	if r.tiles > 1 {
		r.input = make([]byte, 3*r.width*r.height)
		r.output = make([]float32, len(r.input))
	}
	return r, nil
}

func (r *denoiseRunner) Close()             { r.device.Close() }
func (r *denoiseRunner) DeviceBytes() int64 { return r.device.DeviceBytes() }

func (r *denoiseRunner) RunRGB(input []byte, output []float32) error {
	if len(input) != 3*r.frameW*r.frameH || len(output) != len(input) {
		return fmt.Errorf("invalid RGB buffers for %dx%d frame", r.frameW, r.frameH)
	}
	if r.tiles == 1 {
		return r.device.RunRGB(input, output)
	}
	for y := 0; y < r.frameH; y += r.stepY {
		top := min(max(0, y-r.halo), r.frameH-r.height)
		for x := 0; x < r.frameW; x += r.stepX {
			left := min(max(0, x-r.halo), r.frameW-r.width)
			for row := range r.height {
				start := 3 * ((top+row)*r.frameW + left)
				copy(r.input[row*r.width*3:], input[start:start+3*r.width])
			}
			if err := r.device.RunRGB(r.input, r.output); err != nil {
				return fmt.Errorf("denoise tile at (%d,%d): %w", x, y, err)
			}
			cols := 3 * min(r.stepX, r.frameW-x)
			for row := y; row < min(y+r.stepY, r.frameH); row++ {
				src := 3 * ((row-top)*r.width + x - left)
				copy(output[3*(row*r.frameW+x):], r.output[src:src+cols])
			}
		}
	}
	return nil
}
