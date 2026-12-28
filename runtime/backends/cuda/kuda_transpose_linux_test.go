//go:build linux && (amd64 || arm64)

package cuda

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

func checkQ4Transpose(t *testing.T, p backend.Q4Projection, dx, dy []float32) {
	t.Helper()
	for start := 0; start < len(dx); start += p.Cols {
		var norm, err2 float64
		for i, y := range dx[start : start+p.Cols] {
			want := 0.0
			for j, x := range dy[:p.Rows] {
				idx := j*p.Cols + i
				q := int(p.Codes[idx/2]>>uint(4*(idx%2))&15) - 8
				want += float64(q) * float64(p.Scales[idx/64]) * float64(x)
			}
			err := float64(y) - want
			err2 += err * err
			norm += want * want
		}
		if math.IsNaN(err2) || err2 > 1e-10*norm {
			t.Fatalf("%d by %d row %d: relative L2 error %g", p.Rows, p.Cols, start/p.Cols, math.Sqrt(err2/norm))
		}
		dy = dy[p.Rows:]
	}
}

func TestKudaCUDAQ4Transpose(t *testing.T) {
	const n, k = 64, 4099
	for _, mode := range []string{"0", "1", "all"} {
		t.Run(mode, func(t *testing.T) {
			t.Setenv("EOS_KUDA", mode)
			m := newLoopedTestVocab(t, "q4", 8, 1, k)
			r := m.r
			if r.transpose.module != 0 || r.stats.KudaQ4Transpose {
				t.Fatal("training module loaded during inference setup")
			}
			// The small attention projection needs no partial buffer.
			for _, batch := range []int{1, 3} {
				dy := make([]float32, batch*n)
				for i := range dy {
					dy[i] = float32(math.Sin(float64(i) * .83))
				}
				dx := make([]float32, batch*n)
				ok, err := m.BackwardLoopedProjBatchGPU(0, "wq", dy, dx, batch)
				if err != nil || !ok {
					t.Fatalf("projection backward: %v, %v", ok, err)
				}
				checkQ4Transpose(t, loopedTestQ4(n, n, 0), dx, dy)
				if r.transpose.partials != 0 || r.Stats().KudaQ4Transpose != (mode != "0") {
					t.Fatal("wrong projection dispatch")
				}
			}
			// A wide vocabulary uses a second launch and reuses the same
			// partial buffer across calls, including a short batch.
			var partials uint64
			for _, batch := range []int{1, 3, 1} {
				dy := make([]float32, batch*k)
				for i := range dy {
					dy[i] = float32(math.Cos(float64(i) * .321))
				}
				dx := make([]float32, batch*n)
				if err := m.BackwardVocabHeadBatch(dx, dy, batch); err != nil {
					t.Fatal(err)
				}
				checkQ4Transpose(t, loopedTestQ4(k, n, 3), dx, dy)
				if (r.transpose.partials != 0) != (mode != "0") || partials != 0 && r.transpose.partials != partials {
					t.Fatal("unexpected partial buffer")
				}
				partials = r.transpose.partials
				if mode != "0" {
					if m.loopedTrainDevice().tried {
						t.Fatal("loaded unrelated native training kernels")
					}
					again := make([]float32, len(dx))
					if err := m.BackwardVocabHeadBatch(again, dy, batch); err != nil || !slices.Equal(dx, again) {
						t.Fatalf("repeat changed: %v", err)
					}
				}
			}
		})
	}
}

// Allow the same batch to exercise the Tensor Core path, when available,
// then force the scalar fallback. The latter must use Kuda for all rows.
func TestKudaCUDAQ4TransposeBatch(t *testing.T) {
	const n, k, batch = 64, 768, 8
	t.Setenv("EOS_KUDA", "1")
	t.Setenv("EOS_LOOPED_TRAIN_NO_TC", "0")
	m := newLoopedTestVocab(t, "q4", 8, 1, k)
	r := m.r
	eligible := false
	r.mu.Lock()
	err := r.withContext(func() error {
		if loopedTrainTCEligible(r, batch) {
			_, eligible = loadLoopedTrainTCKernelsLocked(r)
		}
		return nil
	})
	r.mu.Unlock()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("Tensor Core comparison enabled: %t", eligible)
	dy := make([]float32, batch*k)
	for i := range dy {
		dy[i] = float32((i*13+3)%17-8) / 32
	}
	var tc []float32
	if eligible {
		tc = make([]float32, batch*n)
		if err := m.BackwardVocabHeadBatch(tc, dy, batch); err != nil {
			t.Fatal(err)
		}
		if r.transpose.module != 0 || r.Stats().KudaQ4Transpose {
			t.Fatal("large batch bypassed Tensor Cores")
		}
	}
	t.Setenv("EOS_LOOPED_TRAIN_NO_TC", "1")
	dx := make([]float32, batch*n)
	if err := m.BackwardVocabHeadBatch(dx, dy, batch); err != nil {
		t.Fatal(err)
	}
	checkQ4Transpose(t, loopedTestQ4(k, n, 3), dx, dy)
	if !r.Stats().KudaQ4Transpose || r.transpose.partials != 0 {
		t.Fatal("expected direct Kuda warp reduction")
	}
	if eligible {
		var err2, norm float64
		for i, v := range tc {
			d := float64(v - dx[i])
			err2 += d * d
			norm += float64(dx[i]) * float64(dx[i])
		}
		if math.IsNaN(err2) || err2 > 1e-5*norm {
			t.Fatalf("Tensor Core relative L2 error %g", math.Sqrt(err2/norm))
		}
	}
}

// Keep transfers out of the timed loop. The largest fixture allocates
// about 247 MiB of weights and scales directly in device memory.
func BenchmarkKudaCUDAQ4Transpose(b *testing.B) {
	for _, size := range [][2]int{{128, 128}, {1024, 1024}, {3584, 448}, {3584, 3584}, {3584, 128256}} {
		n, k := size[0], size[1]
		for _, mode := range []string{"0", "1"} {
			b.Run(fmt.Sprintf("outputs=%d/inputs=%d/kuda=%s", n, k, mode), func(b *testing.B) {
				b.Setenv("EOS_KUDA", mode)
				m := newLoopedTestVocab(b, "q4", 8, 1, 8)
				r := m.r
				r.mu.Lock()
				defer r.mu.Unlock()
				err := r.withContext(func() error {
					td, err := m.transposeTrainLocked()
					if err != nil {
						return err
					}
					if mode == "0" && !td.bwdReady {
						return fmt.Errorf("native transpose unavailable")
					}
					var w, x, y uint64
					codes := n * k / 2
					for _, buf := range []struct {
						ptr   *uint64
						bytes int
					}{{&w, codes + n*k/16}, {&x, 4 * k}, {&y, 4 * n}} {
						if err := r.allocate(buf.ptr, buf.bytes, true); err != nil {
							return err
						}
					}
					for _, fill := range []struct {
						ptr   uint64
						bits  uint32
						count int
					}{
						{w, 0xa34761f1, codes / 4},
						{w + uint64(codes), math.Float32bits(1.0 / 32), n * k / 64},
						{x, math.Float32bits(.125), k},
					} {
						if err := routedCUDAError("initialize transpose benchmark", r.d.memset32(fill.ptr, fill.bits, uintptr(fill.count))); err != nil {
							return err
						}
					}
					check := func() error {
						var first [1]float32
						if err := downloadLoopedTrainF32(r, first[:], y); err != nil {
							return err
						}
						if first[0] != -7*float32(k)/256 || r.stats.KudaQ4Transpose != (mode == "1") {
							return fmt.Errorf("wrong result or dispatch: %g", first[0])
						}
						return nil
					}
					if err := r.launchLoopedTranspose(td, w, x, y, k, n); err != nil {
						return err
					}
					if err := check(); err != nil {
						return err
					}
					b.ResetTimer()
					for range b.N {
						if err := r.launchLoopedTranspose(td, w, x, y, k, n); err != nil {
							return err
						}
					}
					err = check()
					b.StopTimer()
					return err
				})
				if err != nil {
					b.Fatal(err)
				}
			})
		}
	}
}
