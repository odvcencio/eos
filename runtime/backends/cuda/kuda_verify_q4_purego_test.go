//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

func TestKudaVerifyQ4Dispatch(t *testing.T) {
	const weight, x, dst = 1024, 32, 64
	for _, tc := range []struct {
		name                      string
		rows, cols, batch         int
		bias                      uint64
		accum                     int
		all, disabled, fail, want bool
	}{
		{name: "minimum", rows: 16384, cols: 64, batch: 2, want: true},
		{name: "tail", rows: 16387, cols: 320, batch: 7, want: true},
		{name: "small", rows: 16383, cols: 64, batch: 4},
		{name: "all", rows: 1024, cols: 128, batch: 4, all: true, want: true},
		{name: "disabled", rows: 32768, cols: 64, batch: 5, disabled: true},
		{name: "bias", rows: 32768, cols: 64, batch: 2, bias: 128},
		{name: "add", rows: 32768, cols: 64, batch: 2, accum: 1},
		{name: "unaligned cols", rows: 32768, cols: 96, batch: 3},
		{name: "single", rows: 32768, cols: 64, batch: 1},
		{name: "failure", rows: 32768, cols: 64, batch: 3, fail: true, want: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := &RoutedQ4{launchStream: 17}
			if !tc.disabled {
				r.kuda = kudaLooped{enabled: true, q4Batch: 23, standalone: tc.all}
			}
			ld := &residentLoopedDevice{model: &ResidentExperts{r: r}, kQ4MMatvec: 7}
			var launches int
			r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args, extra unsafe.Pointer) int32 {
				launches++
				if gx != uint32((tc.rows+3)/4) || gz != 1 || bx != 128 || by != 1 || bz != 1 || shared != 0 || stream != 17 {
					t.Fatal("wrong geometry or stream")
				}
				if !tc.want {
					if fn != 7 || gy != uint32(tc.batch) {
						t.Fatal("wrong native dispatch")
					}
					return 0
				}
				a := unsafe.Slice((*unsafe.Pointer)(args), 7)
				if fn != 23 || gy != uint32((tc.batch+3)/4) ||
					*(*uint64)(a[0]) != weight || *(*uint64)(a[1]) != uint64(weight+tc.rows*tc.cols/2) ||
					*(*uint64)(a[2]) != x || *(*uint64)(a[3]) != dst ||
					*(*uint32)(a[4]) != uint32(tc.rows) || *(*uint32)(a[5]) != uint32(tc.cols/8) || *(*uint32)(a[6]) != uint32(tc.batch) {
					t.Fatal("wrong Kuda launch")
				}
				if tc.fail {
					return 1
				}
				return 0
			}
			err := ld.launchQ4BatchLocked(weight, x, dst, tc.bias, tc.rows, tc.cols, tc.batch, tc.accum)
			if launches != 1 || (err != nil) != tc.fail || r.stats.KudaVerifyQ4 != (tc.want && !tc.fail) {
				t.Fatalf("launches=%d, dispatched=%v, error=%v", launches, r.stats.KudaVerifyQ4, err)
			}
		})
	}
}

// Use a partial final output warp group, a partial column tile and a
// different scale per group. Compare all logits before adapter or softcap.
func TestKudaCUDAVerifyQ4(t *testing.T) {
	t.Setenv("EOS_KUDA", "1")
	t.Setenv("EOS_LOOPED_NO_TC", "1")
	m := newLoopedTestVocab(t, "q4", 8, 1, 8)
	r, ld := m.r, m.loopedDevice()
	r.mu.Lock()
	defer r.mu.Unlock()
	err := r.withContext(func() error {
		const rows, cols = 16387, 320
		p := loopedTestQ4(rows, cols, 3)
		rng := rand.New(rand.NewPCG(37, 87))
		for i := range p.Codes {
			p.Codes[i] = byte(rng.Uint32())
		}
		for i := range p.Scales {
			p.Scales[i] = (rng.Float32() + .01) * .08
		}
		w, err := ld.loadProj(p, nil, rows, cols, "batched vocabulary")
		if err != nil {
			return err
		}
		x, err := ld.uploadF32Slice(kudaValues(cols*backend.MaxLoopedVerifyTokens, 17))
		if err != nil {
			return err
		}
		y, err := ld.allocFloats(rows*backend.MaxLoopedVerifyTokens + 32)
		if err != nil {
			return err
		}
		fn := r.kuda.q4Batch
		defer func() { r.kuda.q4Batch = fn }()
		for count := 2; count <= backend.MaxLoopedVerifyTokens; count++ {
			run := func(handle uintptr) ([]float32, error) {
				r.kuda.q4Batch = handle
				r.stats.KudaVerifyQ4 = false
				if err := routedCUDAError("poison logits", r.d.memset32(y, 0x7fc00000, uintptr(count*rows+32))); err != nil {
					return nil, err
				}
				if err := ld.launchQ4BatchLocked(w.ptr, x, y, 0, rows, cols, count, 0); err != nil {
					return nil, err
				}
				return ld.downloadF32(count*rows+32, y)
			}
			want, err := run(0)
			if err != nil {
				return err
			}
			got, err := run(fn)
			if err != nil {
				return err
			}
			if !r.stats.KudaVerifyQ4 {
				return fmt.Errorf("batch %d missed Kuda", count)
			}
			for i, v := range got {
				if i >= count*rows {
					if math.Float32bits(v) != 0x7fc00000 {
						return fmt.Errorf("batch %d overran output", count)
					}
				} else if math.IsNaN(float64(v)) || math.Float32bits(v) != math.Float32bits(want[i]) {
					return fmt.Errorf("batch %d logit %d: got %g want %g", count, i, v, want[i])
				}
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

// Keep the graph and selection path fixed. Time verification and rewind,
// including the host token download, with only the projection switched.
func BenchmarkKudaCUDAVerifyQ4(b *testing.B) {
	b.Setenv("EOS_KUDA", "1")
	b.Setenv("EOS_LOOPED_NO_GRAPH", "0")
	for _, vocab := range []int{32768, 128256} {
		for _, count := range []int{4, 7} {
			b.Run(fmt.Sprintf("vocab=%d/drafts=%d", vocab, count), func(b *testing.B) {
				m := newLoopedTestVocab(b, "q4", 19, 1, vocab)
				rows := make([][]float32, count)
				for i := range rows {
					rows[i] = kudaValues(64, 21+i)
				}
				step := func(ids []int32) {
					rewind, err := m.VerifyLoopedDraftGPU(rows, ids)
					if err != nil || rewind == nil {
						b.Fatalf("verification unavailable: %v", err)
					}
					if err := rewind(); err != nil {
						b.Fatal(err)
					}
				}
				ids, want := make([]int32, count), make([]int32, count)
				step(want)
				fn := m.r.kuda.q4Batch
				for _, enabled := range []bool{false, true} {
					b.Run(fmt.Sprintf("shared=%t", enabled), func(b *testing.B) {
						if !enabled {
							m.r.kuda.q4Batch = 0
							defer func() { m.r.kuda.q4Batch = fn }()
						}
						m.r.stats.KudaVerifyQ4 = false
						step(ids)
						if !slices.Equal(want, ids) || m.Stats().KudaVerifyQ4 != enabled {
							b.Fatalf("unexpected dispatch or tokens: %v, want %v", ids, want)
						}
						for b.Loop() {
							step(ids)
						}
					})
				}
			})
		}
	}
}
