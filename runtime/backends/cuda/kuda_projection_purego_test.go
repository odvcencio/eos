//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
	"unsafe"
)

func TestKudaProjectionDispatch(t *testing.T) {
	r := &RoutedQ4{launchStream: 99, kuda: kudaLooped{q4Group: 1, q4: 2, f32: 3, standalone: true}}
	ld := &residentLoopedDevice{model: &ResidentExperts{r: r}, kQ4Matvec: 4, kF32Matvec: 5, qBuf: 128, kProj: 256, vProj: 384, gateBuf: 512, relBuf: 640}
	layer := &loopedLayerDev{
		wq:       loopedProjDev{ptr: 1024, rows: 3, cols: 64, isQ4: true, valid: true},
		wk:       loopedProjDev{ptr: 2048, rows: 6, cols: 128, isQ4: true, valid: true},
		wv:       loopedProjDev{ptr: 3072, rows: 4, cols: 32, isQ4: true, valid: true},
		gateAttn: loopedProjDev{ptr: 4096, rows: 4, cols: 64, isQ4: true, valid: false},
		wr:       loopedProjDev{ptr: 5120, rows: 5, cols: 64, isQ4: false, valid: true},
		dRel:     4,
	}
	in := loopedAttentionInputs{q: 16, k: 32, v: 48}
	var calls []uintptr
	var rc int32
	r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args, extra unsafe.Pointer) int32 {
		calls = append(calls, fn)
		if fn == 1 {
			jobs := *(*[5]kudaQ4Projection)(*(*unsafe.Pointer)(args))
			want := [5]kudaQ4Projection{{1024, 1120, 16, 128, 3, 8}, {2048, 2432, 32, 256, 6, 16}}
			if gx != 2 || gy != 2 || gz != 1 || bx != 128 || by != 1 || bz != 1 || shared != 0 || stream != 99 || unsafe.Sizeof(jobs) != 200 || jobs != want {
				t.Fatalf("grouped launch grid=(%d,%d,%d), jobs=%+v", gx, gy, gz, jobs)
			}
		}
		return rc
	}
	got, err := ld.kudaProjectAttention(layer, in)
	if err != nil || got != (kudaAttentionResults{q: true, k: true}) || !r.stats.KudaGroupedQ4 {
		t.Fatalf("mixed projections %+v, %v", got, err)
	}
	r.stats = RoutedQ4Stats{}
	rc = 1
	if _, err = ld.kudaProjectAttention(layer, in); err == nil || r.stats.KudaGroupedQ4 {
		t.Fatal("failed grouped launch reported success")
	}
	rc = 0
	layer.wk.valid = false
	if done, err := ld.kudaProjectAttention(layer, in); err != nil || done != (kudaAttentionResults{}) {
		t.Fatal("single projection must use regular dispatch")
	}
	for _, tc := range []struct {
		q4          bool
		weight, x   uint64
		cols, accum int
	}{
		{true, 1024, 16, 64, 0}, {true, 1024, 16, 32, 0}, {true, 1024, 16, 64, 1}, {true, 1024, 20, 64, 0},
		{false, 1024, 16, 12, 0}, {false, 1028, 16, 12, 0}, {false, 1024, 16, 13, 0}, {false, 1024, 16, 12, 1},
	} {
		launch := ld.launchF32Matvec
		if tc.q4 {
			launch = ld.launchQ4Matvec
		}
		if err := launch(tc.weight, tc.x, 128, 3, tc.cols, tc.accum); err != nil {
			t.Fatal(err)
		}
	}
	if want := []uintptr{1, 1, 2, 4, 4, 4, 3, 5, 5, 5}; !slices.Equal(calls, want) {
		t.Fatalf("launches %v, want %v", calls, want)
	}
	if arg, ok := kudaQ4Args(4096, 16, 128, 131073, 65536); !ok || arg.scales != 4096+131073*32768 {
		t.Fatal("rejected a matrix with more than 4 GiB of codes")
	}
	if _, ok := kudaQ4Args(math.MaxUint64-3, 16, 128, 1, 64); ok {
		t.Fatal("scale address overflow")
	}
}

func TestKudaCUDAMatvec(t *testing.T) {
	t.Setenv("EOS_KUDA", "all")
	m := newLoopedTestGPU(t, "fp32", 8, 1)
	r, ld := m.r, m.loopedDevice()
	if !r.kuda.standalone || r.kuda.q4 == 0 || r.kuda.f32 == 0 {
		t.Fatal("missing stand-alone kernels")
	}
	err := r.withContext(func() error {
		rng := rand.New(rand.NewPCG(42, 3))
		for _, q4 := range []bool{true, false} {
			for _, shape := range [][2]int{{1, 64}, {3, 192}, {5, 256}, {31, 320}, {33, 1024}, {9, 3584}, {3, 8192}, {13, 12}, {3, 4}} {
				rows, cols := shape[0], shape[1]
				if q4 && cols%64 != 0 {
					continue
				}
				x, err := ld.uploadF32Slice(kudaValues(cols, 8))
				if err != nil {
					return err
				}
				initial := kudaValues(rows+1, 7)
				out, err := ld.uploadF32Slice(initial)
				if err != nil {
					return err
				}
				var w uint64
				launch := ld.launchF32Matvec
				if q4 {
					launch = ld.launchQ4Matvec
					codes := make([]byte, rows*cols/2)
					for i := range codes {
						codes[i] = byte(rng.Uint32())
					}
					w, err = ld.allocBytes(len(codes) + rows*cols/64*4)
					if err != nil {
						return err
					}
					if err := ld.uploadBytes(w, codes); err != nil {
						return err
					}
					if err := ld.uploadF32(w+uint64(len(codes)), kudaValues(rows*cols/64, 6)); err != nil {
						return err
					}
				} else {
					a := make([]float32, rows*cols)
					for i := range a {
						a[i] = rng.Float32() - 0.5
					}
					w, err = ld.uploadF32Slice(a)
					if err != nil {
						return err
					}
				}
				r.kuda.standalone = false
				if err := launch(w, x, out, rows, cols, 0); err != nil {
					return err
				}
				want, err := ld.downloadF32(rows+1, out)
				if err != nil {
					return err
				}
				if err := ld.uploadF32(out, initial); err != nil {
					return err
				}
				r.kuda.standalone = true
				r.stats.KudaQ4Matvec, r.stats.KudaF32Matvec = false, false
				if err := launch(w, x, out, rows, cols, 0); err != nil {
					return err
				}
				if r.stats.KudaQ4Matvec != q4 || r.stats.KudaF32Matvec == q4 {
					t.Fatal("unexpected matvec fallback")
				}
				got, err := ld.downloadF32(rows+1, out)
				if err != nil {
					return err
				}
				if got[rows] != initial[rows] {
					t.Fatal("wrote past output")
				}
				for i, v := range got {
					if math.Float32bits(v) != math.Float32bits(want[i]) {
						t.Fatalf("q4=%t %dx%d row %d = %g, want %g", q4, rows, cols, i, v, want[i])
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

// Use independent inputs and nonuniform row counts, including a partially
// occupied final block. Every destination has a guard after the last row.
func kudaAttentionFixture(m *ResidentExperts, cols int, rows [5]int) (*residentLoopedDevice, *loopedLayerDev, loopedAttentionInputs, error) {
	ld := &residentLoopedDevice{model: m, kQ4Matvec: m.loopedDevice().kQ4Matvec}
	layer := &loopedLayerDev{dRel: 1}
	var in loopedAttentionInputs
	var err error
	for i, ptr := range []*uint64{&in.q, &in.k, &in.v} {
		if *ptr, err = ld.uploadF32Slice(kudaValues(cols, 4+i)); err != nil {
			return nil, nil, in, err
		}
	}
	outputs := [5]*uint64{&ld.qBuf, &ld.kProj, &ld.vProj, &ld.gateBuf, &ld.relBuf}
	for i, p := range []*loopedProjDev{&layer.wq, &layer.wk, &layer.wv, &layer.gateAttn, &layer.wr} {
		weights := loopedTestQ4(rows[i], cols, i)
		weights.Scales = kudaValues(len(weights.Scales), i+6)
		if *p, err = ld.loadProj(weights, nil, rows[i], cols, "fixture"); err != nil {
			return nil, nil, in, err
		}
		if *outputs[i], err = ld.uploadF32Slice(kudaValues(rows[i]+1, i)); err != nil {
			return nil, nil, in, err
		}
	}
	return ld, layer, in, nil
}

func runKudaAttentionFixture(ld *residentLoopedDevice, l *loopedLayerDev, in loopedAttentionInputs, grouped bool) error {
	if grouped {
		done, err := ld.kudaProjectAttention(l, in)
		if err != nil {
			return err
		}
		if done != (kudaAttentionResults{true, true, true, true, true}) {
			return fmt.Errorf("incomplete projection group %+v", done)
		}
		return nil
	}
	for _, p := range []struct {
		w      loopedProjDev
		x, dst uint64
	}{
		{l.wq, in.q, ld.qBuf}, {l.wk, in.k, ld.kProj}, {l.wv, in.v, ld.vProj}, {l.gateAttn, in.q, ld.gateBuf}, {l.wr, in.q, ld.relBuf},
	} {
		if err := ld.projMatVec(p.w, p.x, p.dst); err != nil {
			return err
		}
	}
	return nil
}

func TestKudaCUDAGroupedAttention(t *testing.T) {
	t.Setenv("EOS_KUDA", "1")
	m := newLoopedTestGPU(t, "fp32", 8, 1)
	err := m.r.withContext(func() error {
		sizes := [5]int{17, 3, 5, 7, 9}
		ld, l, in, err := kudaAttentionFixture(m, 320, sizes)
		if err != nil {
			return err
		}
		if err := runKudaAttentionFixture(ld, l, in, false); err != nil {
			return err
		}
		out := []uint64{ld.qBuf, ld.kProj, ld.vProj, ld.gateBuf, ld.relBuf}
		var want [5][]float32
		for i, dst := range out {
			want[i], err = ld.downloadF32(sizes[i]+1, dst)
			if err != nil {
				return err
			}
			if err := ld.uploadF32(dst, kudaValues(sizes[i]+1, i)); err != nil {
				return err
			}
		}
		if err := runKudaAttentionFixture(ld, l, in, true); err != nil {
			return err
		}
		for i, dst := range out {
			got, err := ld.downloadF32(sizes[i]+1, dst)
			if err != nil {
				return err
			}
			if !slices.Equal(got, want[i]) {
				t.Fatalf("projection %d: got %v, want %v", i, got, want[i])
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

// The measured loop includes one synchronous readback at the end. Both
// variants use the same shapes. Allocation and graph capture are untimed.
func BenchmarkKudaCUDAGroupedAttention(b *testing.B) {
	const cols = 3584
	for _, graph := range []bool{false, true} {
		for _, grouped := range []bool{false, true} {
			b.Run(fmt.Sprintf("graph=%t/grouped=%t", graph, grouped), func(b *testing.B) {
				b.Setenv("EOS_KUDA", "1")
				m := newLoopedTestVocab(b, "fp32", 8, 1, 8)
				r := m.r
				if graph && r.decodeGraphs == nil {
					b.Skip("CUDA graphs unavailable")
				}
				err := r.withContext(func() error {
					ld, l, in, err := kudaAttentionFixture(m, cols, [5]int{cols, cols / 4, cols / 4, cols, cols / 8})
					if err != nil {
						return err
					}
					launch := func() error { return runKudaAttentionFixture(ld, l, in, grouped) }
					return timeKudaLaunch(b, ld, graph, ld.qBuf, launch)
				})
				if err != nil {
					b.Fatal(err)
				}
			})
		}
	}
}

func timeKudaLaunch(b *testing.B, ld *residentLoopedDevice, graph bool, readback uint64, launch func() error) error {
	r := ld.model.r
	if graph {
		g := r.decodeGraphs
		exec, err := g.capture(r, launch)
		if err != nil {
			return err
		}
		defer g.release(exec)
		launch = func() error { return routedCUDAError("replay Kuda benchmark", g.launch(exec, g.stream)) }
	}
	run := func(n int) error {
		for range n {
			if err := launch(); err != nil {
				return err
			}
		}
		_, err := ld.downloadF32(1, readback)
		return err
	}
	if err := run(8); err != nil {
		return err
	}
	b.ResetTimer()
	err := run(b.N)
	b.StopTimer()
	return err
}
