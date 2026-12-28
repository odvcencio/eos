//go:build linux && (amd64 || arm64)

package cuda

import (
	"math"
	"math/rand"
	"os"
	"slices"
	"testing"
	"unsafe"
)

func TestKudaExpertSumDispatch(t *testing.T) {
	for _, tc := range []struct {
		width              int
		bias, partial, out uint64
		want               uintptr
	}{
		{2304, 0, 16, 32, 2}, {2048, 48, 16, 32, 2},
		{257, 0, 16, 32, 1}, {2048, 52, 16, 32, 1}, {2048, 0, 20, 32, 1}, {2048, 0, 16, 36, 1},
	} {
		r := &RoutedQ4{hidden: tc.width, partial: tc.partial, coef: 64, out: tc.out, launchStream: 11, reduce: 1, kudaSum: 2}
		var called uintptr
		r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args, extra unsafe.Pointer) int32 {
			called = fn
			if stream != 11 || gx != uint32((tc.width+127)/128) || (fn == 2 && bx != 32) || (fn == 1 && bx != 128) {
				t.Fatal("wrong stream or grid")
			}
			p := unsafe.Slice((*unsafe.Pointer)(args), 6)
			if *(*uint64)(p[3]) != tc.bias || *(*int32)(p[4]) != int32(tc.width) || *(*int32)(p[5]) != 8 {
				t.Fatal("wrong expert sum arguments")
			}
			return 0
		}
		if err := r.reduceExpertsWithBias(8, tc.bias); err != nil {
			t.Fatal(err)
		}
		if called != tc.want || r.stats.KudaExpertSum != (tc.want == 2) {
			t.Fatalf("%+v selected kernel %d", tc, called)
		}
	}
}

func TestKudaExpertSumCUDA(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on a CUDA device")
	}
	t.Setenv("EOS_KUDA", "all")
	const count = 8
	for _, hidden := range []int{2048, 2304} {
		r, err := newRoutedWorkspace(0, hidden, 512, count, false)
		if err != nil {
			t.Fatal(err)
		}
		defer r.Close()
		if r.kudaSum == 0 {
			t.Fatal("missing Kuda expert sum")
		}
		err = r.withContext(func() error {
			rng := rand.New(rand.NewSource(43))
			for _, buf := range []struct {
				ptr uint64
				n   int
			}{{r.partial, count * hidden}, {r.x, hidden + 1}, {r.coef, count}} {
				ptr, n := buf.ptr, buf.n
				v := make([]float32, n)
				for i := range v {
					v[i] = rng.Float32() - .5
				}
				if err := routedCUDAError("upload", r.d.upload(ptr, unsafe.Pointer(&v[0]), uintptr(4*n))); err != nil {
					return err
				}
			}
			sum := r.kudaSum
			for _, bias := range []uint64{0, r.x, r.x + 4} {
				for _, n := range []int{1, 3, count} {
					var ref []float32
					for _, fn := range []uintptr{0, sum} {
						r.stats.KudaExpertSum = false
						r.kudaSum = fn
						// Poison all rows before the fallback, including the tail.
						if fn != 0 && bias == r.x+4 {
							if err := routedCUDAError("overwrite output", r.d.copyAsync(r.out, r.x, uintptr(hidden*4), 0)); err != nil {
								return err
							}
						}
						if err := r.reduceExpertsWithBias(n, bias); err != nil {
							return err
						}
						if r.stats.KudaExpertSum != (fn != 0 && bias&15 == 0) {
							t.Fatal("wrong reduction path")
						}
						dst := make([]float32, hidden)
						if err := r.readExpertOutput(dst, n); err != nil {
							return err
						}
						if fn == 0 {
							ref = dst
						} else if !slices.Equal(dst, ref) {
							t.Fatalf("expert sum changed, width %d count %d bias %t", hidden, n, bias != 0)
						}
					}
				}
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
}

func TestKudaNeuCodecFSQ(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on a CUDA device")
	}
	w := makeSmallNeuCodecWeights(rand.New(rand.NewSource(91)), 128, 4, 256, 16)
	codes := []uint16{0, 0xffff, 0x5555, 0xaaaa, 0x6431, 0xa457, 0x11ef}
	run := func(mode string) []float32 {
		t.Setenv("EOS_KUDA", mode)
		c, err := NewNeuCodecCUDA(0, w)
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
		if (c.kudaFSQ != 0) != (mode == "all") {
			t.Fatal("unexpected FSQ kernel")
		}
		out := make([]float32, len(codes)*(w.FFTSize+2))
		for range 2 {
			if err := c.DecodeSpectrum(codes, out); err != nil {
				t.Fatal(err)
			}
		}
		return out
	}
	for _, bias := range [][]float32{w.FSQ.Bias, nil} {
		w.FSQ.Bias = bias
		ref, got := run("0"), run("all")
		for i, v := range got {
			if !(math.Abs(float64(v-ref[i])) < 1e-5) {
				t.Fatalf("FSQ bias %t spectrum %d got %g want %g", bias != nil, i, v, ref[i])
			}
		}
	}
}
