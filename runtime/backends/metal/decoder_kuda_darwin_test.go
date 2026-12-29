//go:build darwin && cgo

package metal

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"testing"

	"m31labs.dev/eos/runtime/backends/internal/portable"
)

// Force partial SIMD blocks and split row grids, including the ragged
// shapes that must stay on the generic decoder pipeline.
func TestKudaMetalRows(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_METAL") != "1" {
		t.Skip("set EOS_TEST_KUDA_METAL=1 on an Apple GPU")
	}
	d, err := newDecoderDevice(true)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	if d.native.rows == nil {
		t.Fatal("Kuda SIMD pipeline unavailable")
	}
	const rows = 7
	for _, bits := range []int{4, 8} {
		for _, width := range []int{64, 129, 320, 1024} {
			for _, biased := range []bool{false, true} {
				t.Run(fmt.Sprintf("q%d/%d/bias=%t", bits, width, biased), func(t *testing.T) {
					groups := (width + 63) / 64
					stride := (width*bits + 7) / 8
					scales := 1 + (rows*stride+3)/4
					bias := scales + rows*groups
					weights := make([]byte, 4*(bias+rows))
					scratch := make([]byte, 4*(width+rows+1))
					put := func(b []byte, i int, f float32) { binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(f)) }
					expected := make([]float32, rows+1)
					expected[rows] = 17
					put(scratch, width+rows, 17)
					format := uint32(1)
					if bits == 4 {
						format = 2
					}
					for r := range rows {
						for col := range width {
							x := float32(col%17-8) / 8
							put(scratch, col, x)
							v := (r*73+col*29)%(1<<bits) - (1 << (bits - 1))
							i := 4 + r*stride + col*bits/8
							if bits == 4 {
								weights[i] |= byte(v+8) << uint((col%2)*4)
							} else {
								weights[i] = byte(int8(v))
							}
							factor := float32(1+(r+col/64)%5) / 16
							put(weights, scales+r*groups+col/64, factor)
							expected[r] += float32(v) * x * factor
						}
						if biased {
							put(weights, bias+r, float32(r-3))
							expected[r] += float32(r - 3)
						}
					}
					upload := func(data []byte) portable.Buffer {
						b, err := d.Upload(data)
						if err != nil {
							t.Fatal(err)
						}
						t.Cleanup(b.Close)
						return b
					}
					group := portable.Group{Weights: upload(weights), Scratch: upload(scratch), KV: upload(make([]byte, 4))}
					params := portable.Params{Op: 1, Dst: uint32(width), Width: uint32(width), Weights: 1, Scales: uint32(scales), GroupSize: 64, Format: format, A: rows, B: 5}
					if biased {
						params.Bias = uint32(bias)
					}
					out := make([]float32, rows+1)
					if err := d.Execute([]portable.Group{group}, []portable.Dispatch{{X: 5, Y: 2, Params: params}}, uint32(width), out); err != nil {
						t.Fatal(err)
					}
					if got, want := d.native.last_pipeline == d.native.rows, width%64 == 0; got != want {
						t.Fatalf("dispatched Kuda rows = %t, want %t", got, want)
					}
					for i, v := range out {
						if v != expected[i] {
							t.Fatalf("row %d got %g want %g", i, v, expected[i])
						}
					}
				})
			}
		}
	}
}
