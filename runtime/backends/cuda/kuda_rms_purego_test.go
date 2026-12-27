//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"math"
	"slices"
	"testing"
	"unsafe"
)

func TestKudaRMSDispatch(t *testing.T) {
	r := &RoutedQ4{launchStream: 23, kuda: kudaLooped{rms4Group: 1, rms4: 2}}
	ld := &residentLoopedDevice{model: &ResidentExperts{r: r}, hidden: 128, eps: 1e-5, kRMS: 3}
	raw, norms, dst := [3]uint64{1024, 1024, 1024}, [3]uint64{2048, 3072, 4096}, [3]uint64{5120, 6144, 7168}
	var calls []uintptr
	var rc int32
	r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args, extra unsafe.Pointer) int32 {
		calls = append(calls, fn)
		if gx != 1 || gz != 1 || bx != 256 || by != 1 || bz != 1 || shared != 0 || stream != 23 {
			t.Fatal("incorrect launch geometry or stream")
		}
		if fn == 1 {
			jobs := *(*[5]kudaRMSJob)(*(*unsafe.Pointer)(args))
			var want [5]kudaRMSJob
			for i := range raw {
				want[i] = kudaRMSJob{x: raw[i], weight: norms[i], output: dst[i], channels: 128, eps: ld.eps, records: 32}
			}
			if gy != 3 || unsafe.Sizeof(jobs) != 200 || jobs != want {
				t.Fatalf("bad descriptor table %+v", jobs)
			}
		} else if gy != 1 {
			t.Fatalf("single input launched with %d jobs", gy)
		}
		return rc
	}
	if err := ld.rmsAttentionInputs(raw, norms, dst); err != nil || !r.stats.KudaGroupedRMS || !slices.Equal(calls, []uintptr{1}) {
		t.Fatalf("calls=%v err=%v", calls, err)
	}
	r.stats = RoutedQ4Stats{}
	rc = 1
	if err := ld.rmsAttentionInputs(raw, norms, dst); err == nil || r.stats.KudaGroupedRMS {
		t.Fatal("failed normalization reported success")
	}
	rc = 0
	norms[1] = 0
	for _, tc := range []struct {
		all  bool
		want []uintptr
	}{{false, []uintptr{3, 3, 3}}, {true, []uintptr{2, 3, 2}}} {
		calls = nil
		r.kuda.standalone = tc.all
		if err := ld.rmsAttentionInputs(raw, norms, dst); err != nil || !slices.Equal(calls, tc.want) || r.stats.KudaRMS != tc.all || r.stats.KudaGroupedRMS {
			t.Fatalf("calls=%v err=%v", calls, err)
		}
	}
	for _, n := range []int{-4, 0, 1, 127, math.MaxInt32 + 1} {
		if _, ok := kudaRMSArgs(16, 32, 48, n, 0); ok {
			t.Fatalf("accepted %d", n)
		}
	}
	for _, ptrs := range [][3]uint64{{0, 32, 48}, {16, 0, 48}, {16, 32, 0}, {20, 32, 48}, {16, 36, 48}, {16, 32, 52}, {16, 32, 16}, {16, 32, 32}} {
		if _, ok := kudaRMSArgs(ptrs[0], ptrs[1], ptrs[2], 4, 0); ok {
			t.Fatalf("accepted %v", ptrs)
		}
	}
}

type rmsFixture struct{ x, w, y [3]uint64 }

func newRMSFixture(ld *residentLoopedDevice, n int, zero bool) (rmsFixture, error) {
	var f rmsFixture
	var err error
	for i := range 3 {
		x := kudaValues(n, 3+i)
		if zero {
			clear(x)
		}
		if f.x[i], err = ld.uploadF32Slice(x); err != nil {
			return f, err
		}
		if f.w[i], err = ld.uploadF32Slice(kudaValues(n, 5+i)); err != nil {
			return f, err
		}
		if f.y[i], err = ld.uploadF32Slice(kudaValues(n+1, 7+i)); err != nil {
			return f, err
		}
	}
	return f, nil
}

func TestKudaCUDARMS(t *testing.T) {
	t.Setenv("EOS_KUDA", "all")
	m := newLoopedTestVocab(t, "fp32", 8, 1, 8)
	r := m.r
	err := r.withContext(func() error {
		for _, n := range []int{4, 12, 128, 512, 1020, 1024, 1028, 3072, 3584, 4096, 8192} {
			ld := &residentLoopedDevice{model: m, hidden: n, kRMS: m.loopedDevice().kRMS, eps: 1e-5}
			zero := n == 12
			if zero {
				ld.eps = 0
			}
			f, err := newRMSFixture(ld, n, zero)
			if err != nil {
				return err
			}
			var ref [3][]float32
			for i := range 3 {
				if err := ld.launchRMS(f.x[i], f.w[i], f.y[i], n); err != nil {
					return err
				}
				if ref[i], err = ld.downloadF32(n+1, f.y[i]); err != nil {
					return err
				}
			}
			for _, grouped := range []bool{false, true} {
				r.stats.KudaRMS, r.stats.KudaGroupedRMS = false, false
				for i := range 3 {
					if err := ld.uploadF32(f.y[i], kudaValues(n+1, 7+i)); err != nil {
						return err
					}
					if !grouped {
						r.stats.KudaRMS = false
						if err := ld.rmsWeighted(f.x[i], f.w[i], f.y[i], n); err != nil {
							return err
						}
						if !r.stats.KudaRMS {
							return fmt.Errorf("n=%d job=%d fell back to native RMS", n, i)
						}
					}
				}
				if grouped {
					if err := ld.rmsAttentionInputs(f.x, f.w, f.y); err != nil {
						return err
					}
				}
				if r.stats.KudaGroupedRMS != grouped || r.stats.KudaRMS == grouped {
					return fmt.Errorf("n=%d grouped=%t selected single=%t group=%t", n, grouped, r.stats.KudaRMS, r.stats.KudaGroupedRMS)
				}
				for i := range 3 {
					got, err := ld.downloadF32(n+1, f.y[i])
					if err != nil {
						return err
					}
					for pos, v := range got {
						if math.Float32bits(v) != math.Float32bits(ref[i][pos]) {
							return fmt.Errorf("n=%d group=%t job=%d element=%d got %g want %g", n, grouped, i, pos, v, ref[i][pos])
						}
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

func BenchmarkKudaCUDAGroupedRMS(b *testing.B) {
	const n = 3584
	for _, graph := range []bool{false, true} {
		for _, grouped := range []bool{false, true} {
			b.Run(fmt.Sprintf("graph=%t/grouped=%t", graph, grouped), func(b *testing.B) {
				b.Setenv("EOS_KUDA", map[bool]string{true: "1", false: "0"}[grouped])
				m := newLoopedTestVocab(b, "fp32", 8, 1, 8)
				if graph && m.r.decodeGraphs == nil {
					b.Skip("CUDA graphs unavailable")
				}
				m.r.stats.KudaGroupedRMS, m.r.stats.KudaRMS = false, false
				err := m.r.withContext(func() error {
					ld := &residentLoopedDevice{model: m, hidden: n, eps: 1e-5, kRMS: m.loopedDevice().kRMS}
					f, err := newRMSFixture(ld, n, false)
					if err != nil {
						return err
					}
					return timeKudaLaunch(b, ld, graph, f.y[0], func() error { return ld.rmsAttentionInputs(f.x, f.w, f.y) })
				})
				if err != nil {
					b.Fatal(err)
				}
				if s := m.r.Stats(); s.KudaGroupedRMS != grouped || s.KudaRMS {
					b.Fatalf("unexpected RMS dispatch single=%t group=%t", s.KudaRMS, s.KudaGroupedRMS)
				}
			})
		}
	}
}

// Exercise the compiler ABI independently of Mini's shared hidden width.
// A zero-length job in the middle of the descriptor array must leave its
// guard untouched and cannot prevent later jobs from reaching their barriers.
func TestKudaCUDAMixedRMSJobs(t *testing.T) {
	t.Setenv("EOS_KUDA", "1")
	m := newLoopedTestGPU(t, "fp32", 8, 1)
	r, ld := m.r, m.loopedDevice()
	err := r.withContext(func() error {
		var jobs [5]kudaRMSJob
		var ref [5][]float32
		sizes := [5]int{4, 1020, 0, 1028, 3584}
		for i, n := range sizes {
			y := kudaValues(n+1, i+3)
			ptr, err := ld.uploadF32Slice(y)
			if err != nil {
				return err
			}
			if n == 0 {
				jobs[i].output = ptr
				ref[i] = y
				continue
			}
			x, err := ld.uploadF32Slice(kudaValues(n, i+1))
			if err != nil {
				return err
			}
			w, err := ld.uploadF32Slice(kudaValues(n, i+2))
			if err != nil {
				return err
			}
			job, ok := kudaRMSArgs(x, w, ptr, n, ld.eps)
			if !ok {
				return fmt.Errorf("invalid job %d", i)
			}
			jobs[i] = job
			if err := ld.launchRMS(x, w, ptr, n); err != nil {
				return err
			}
			if ref[i], err = ld.downloadF32(n+1, ptr); err != nil {
				return err
			}
			if err := ld.uploadF32(ptr, y); err != nil {
				return err
			}
		}
		if err := r.gpuLaunch(r.kuda.rms4Group, 1, len(jobs), 256, unsafe.Pointer(&jobs)); err != nil {
			return err
		}
		for i, j := range jobs {
			got, err := ld.downloadF32(len(ref[i]), j.output)
			if err != nil {
				return err
			}
			if !slices.Equal(got, ref[i]) {
				return fmt.Errorf("mixed job %d mismatched reference or guard", i)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}
