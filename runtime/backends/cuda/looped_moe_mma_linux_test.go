//go:build linux && (amd64 || arm64)

package cuda

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

func packLoopedQ4(rng *rand.Rand, rows, cols int) (raw []byte, ref []float64) {
	nGroups := cols / backend.RoutedQ4GroupSize
	codes := make([]byte, rows*(cols/2))
	scales := make([]float32, rows*nGroups)
	ref = make([]float64, rows*cols)
	for r := 0; r < rows; r++ {
		for g := 0; g < nGroups; g++ {
			sc := float32(0.05 + rng.Float64()*0.15)
			scales[r*nGroups+g] = sc
			for j := 0; j < backend.RoutedQ4GroupSize; j++ {
				c := g*backend.RoutedQ4GroupSize + j
				nib := byte(rng.Intn(16))
				idx := r*(cols/2) + c/2
				if c&1 == 0 {
					codes[idx] = (codes[idx] & 0xf0) | nib
				} else {
					codes[idx] = (codes[idx] & 0x0f) | (nib << 4)
				}
				ref[r*cols+c] = float64(int(nib)-8) * float64(sc)
			}
		}
	}
	raw = make([]byte, len(codes)+len(scales)*4)
	copy(raw, codes)
	for i, s := range scales {
		binary.LittleEndian.PutUint32(raw[len(codes)+i*4:], math.Float32bits(s))
	}
	return raw, ref
}

func TestLoopedMoEQ4TensorCoreParityAndBench(t *testing.T) {
	r, err := openCUDAWorkspace(0)
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer r.Close()

	rng := rand.New(rand.NewSource(31415))
	var kBase uintptr
	var kTC loopedTCKernels
	err = r.withContext(func() error {
		var mod uintptr
		if code := loadPTXGZ(r.d.load, &mod, loopedSM80PTX); code != 0 {
			if e2 := routedCUDAError("load looped PTX", loadPTXGZ(r.d.load, &mod, loopedPTX)); e2 != nil {
				return e2
			}
		}
		r.module = mod
		if e := routedCUDAError("eos_looped_q4_mmatvec_add", r.d.function(&kBase, mod, "eos_looped_q4_mmatvec_add")); e != nil {
			return e
		}
		var ok bool
		kTC, ok = loadLoopedTCKernelsLocked(r)
		if !ok {
			t.Fatalf("LoopedMoE Q4 TC kernels failed to compile on sm_%d%d", r.smMajor, r.smMinor)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}

	// Parity across odd aligned shapes, B=8,16,64, bias on/off, accum 0/1.
	for _, shape := range []struct{ rows, cols int }{{16, 64}, {48, 128}, {128, 256}} {
		wRaw, wRef := packLoopedQ4(rng, shape.rows, shape.cols)
		bias := make([]float32, shape.rows)
		for i := range bias {
			bias[i] = float32(rng.NormFloat64() * 0.1)
		}
		for _, batch := range []int{8, 16, 64} {
			x := make([]float32, batch*shape.cols)
			for i := range x {
				x[i] = float32(rng.NormFloat64() * 0.4)
			}
			initDst := make([]float32, batch*shape.rows)
			for i := range initDst {
				initDst[i] = float32(rng.NormFloat64() * 0.2)
			}
			for _, accum := range []int{0, 1} {
				got := make([]float32, batch*shape.rows)
				err = r.withContext(func() error {
					var dW, dX, dB, dY uint64
					if e := r.allocate(&dW, len(wRaw), true); e != nil {
						return e
					}
					if e := r.allocate(&dX, len(x)*4, true); e != nil {
						return e
					}
					if e := r.allocate(&dB, len(bias)*4, true); e != nil {
						return e
					}
					if e := r.allocate(&dY, len(got)*4, true); e != nil {
						return e
					}
					xh, e := ensureLoopedTCScratchLocked(r, batch*shape.cols*2)
					if e != nil {
						return e
					}
					_ = r.d.upload(dW, unsafe.Pointer(&wRaw[0]), uintptr(len(wRaw)))
					_ = r.d.upload(dX, unsafe.Pointer(&x[0]), uintptr(len(x)*4))
					_ = r.d.upload(dB, unsafe.Pointer(&bias[0]), uintptr(len(bias)*4))
					_ = r.d.upload(dY, unsafe.Pointer(&initDst[0]), uintptr(len(initDst)*4))
					if e := launchLoopedQ4TCLocked(r, kTC, dW, dX, xh, dY, dB, shape.rows, shape.cols, batch, accum); e != nil {
						return e
					}
					return routedCUDAError("download looped TC out", r.d.download(unsafe.Pointer(&got[0]), dY, uintptr(len(got)*4)))
				})
				if err != nil {
					t.Fatal(err)
				}
				var maxAbs, maxRel float64
				for b := 0; b < batch; b++ {
					for row := 0; row < shape.rows; row++ {
						var acc float64
						for c := 0; c < shape.cols; c++ {
							acc += wRef[row*shape.cols+c] * float64(x[b*shape.cols+c])
						}
						want := acc + float64(bias[row])
						if accum == 1 {
							want += float64(initDst[b*shape.rows+row])
						}
						d := math.Abs(float64(got[b*shape.rows+row]) - want)
						if d > maxAbs {
							maxAbs = d
						}
						if math.Abs(want) > 1e-2 {
							if rel := d / math.Abs(want); rel > maxRel {
								maxRel = rel
							}
						}
						if d > 2e-2+1e-2*math.Abs(want) {
							t.Fatalf("Looped Q4 TC parity shape=%dx%d B=%d accum=%d b=%d r=%d got=%g want=%g diff=%g",
								shape.rows, shape.cols, batch, accum, b, row, got[b*shape.rows+row], want, d)
						}
					}
				}
				t.Logf("Looped Q4 TC parity %dx%d B=%2d accum=%d maxAbs=%.5f maxRel=%.5f", shape.rows, shape.cols, batch, accum, maxAbs, maxRel)
			}
		}
	}

	// Benchmark Aether Mini shapes at B=8, 16, 64.
	for _, tc := range []struct {
		name       string
		rows, cols int
	}{
		{"Proj_2048x2048", 2048, 2048},
		{"VocabHead_32768x1024", 32768, 1024},
	} {
		wRaw, _ := packLoopedQ4(rng, tc.rows, tc.cols)
		for _, batch := range []int{8, 16, 64} {
			x := make([]float32, batch*tc.cols)
			for i := range x {
				x[i] = float32(rng.NormFloat64() * 0.25)
			}
			_ = r.withContext(func() error {
				var dW, dX, dY uint64
				_ = r.allocate(&dW, len(wRaw), true)
				_ = r.allocate(&dX, len(x)*4, true)
				_ = r.allocate(&dY, batch*tc.rows*4, true)
				xh, _ := ensureLoopedTCScratchLocked(r, batch*tc.cols*2)
				_ = r.d.upload(dW, unsafe.Pointer(&wRaw[0]), uintptr(len(wRaw)))
				_ = r.d.upload(dX, unsafe.Pointer(&x[0]), uintptr(len(x)*4))
				var syncWord float32
				timeFn := func(iters int, fn func() error) float64 {
					for i := 0; i < 15; i++ {
						if e := fn(); e != nil {
							t.Fatal(e)
						}
					}
					_ = r.d.download(unsafe.Pointer(&syncWord), dY, 4)
					t0 := time.Now()
					for i := 0; i < iters; i++ {
						if e := fn(); e != nil {
							t.Fatal(e)
						}
					}
					_ = r.d.download(unsafe.Pointer(&syncWord), dY, 4)
					return float64(time.Since(t0).Nanoseconds()) / float64(iters) / 1e6
				}
				var nullBias uint64
				rr, cc, aa := int32(tc.rows), int32(tc.cols), int32(0)
				baseMS := timeFn(60, func() error {
					return r.gpuLaunch(kBase, (tc.rows+3)/4, batch, 128,
						unsafe.Pointer(&dW), unsafe.Pointer(&dX), unsafe.Pointer(&dY),
						unsafe.Pointer(&nullBias), unsafe.Pointer(&rr), unsafe.Pointer(&cc), unsafe.Pointer(&aa))
				})
				tcMS := timeFn(60, func() error {
					return launchLoopedQ4TCLocked(r, kTC, dW, dX, xh, dY, nullBias, tc.rows, tc.cols, batch, 0)
				})
				flops := 2.0 * float64(batch) * float64(tc.rows) * float64(tc.cols)
				t.Logf("%s B=%2d: base=%.4f ms (%.2f TF/s) | TC=%.4f ms (%.2f TF/s) | speedup=%.2fx",
					tc.name, batch, baseMS, flops/(baseMS*1e9), tcMS, flops/(tcMS*1e9), baseMS/tcMS)
				return nil
			})
		}
	}
}
