//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"os"
	"strings"
	"testing"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

func TestKudaTQ3Dispatch(t *testing.T) {
	r := &RoutedQ4{topK: 8, launchStream: 16}
	r.kuda.standalone = true
	m := &ResidentExperts{r: r, matvec: 1, kudaTQ3: 2, kudaTQ3Staged: 3, ids: 64, centroids: 128, tq3: 2, numExperts: 256}
	const rows, cols = 1024, 2048
	pitch := tq3CompactBytes(rows, cols)
	var called uintptr
	r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args, extra unsafe.Pointer) int32 {
		called = fn
		if fn == 2 || fn == 3 {
			a := unsafe.Slice((*unsafe.Pointer)(args), 11)
			if gx != 128 || gy != 8 || bx != 128 || stream != 16 || *(*uint32)(a[10]) != 256 || *(*uint32)(a[8]) != uint32(pitch) {
				t.Fatal("TQ3 launch geometry")
			}
		}
		return 0
	}
	for _, tc := range []struct {
		name                            string
		bank                            uint64
		rows, cols, stride, step, count int
		want                            uintptr
	}{
		{"broadcast", 256, rows, cols, pitch, 0, 8, 2},
		{"mapped", 256, rows, cols, pitch, cols, 8, 3},
		{"mapped unaligned", 260, rows, cols, pitch, cols, 8, 1},
		{"mapped short", 256, rows, 256, tq3CompactBytes(rows, 256), 256, 8, 1},
		{"strided", 256, rows, cols, pitch, cols, 8, 2},
		{"misaligned", 257, rows, cols, pitch, 0, 8, 1},
		{"tail", 256, rows, 384, tq3CompactBytes(rows, 384), 0, 8, 1},
		{"incomplete rows", 256, 7, cols, tq3CompactBytes(7, cols), 0, 8, 1},
		{"too many norms", 256, rows, 2560, tq3CompactBytes(rows, 2560), 0, 8, 1},
		{"pitch", 256, rows, cols, pitch + 4, 0, 8, 1},
		{"overflow", math.MaxUint64 - 3, rows, cols, pitch, 0, 8, 1},
		{"input pitch", 256, rows, cols, pitch, cols - 1, 8, 1},
		{"disabled", 256, rows, cols, pitch, 0, 8, 1},
	} {
		r.kuda.standalone = tc.name != "disabled"
		r.stats.KudaTQ3Gate, r.stats.KudaTQ3Down, r.stats.KudaTQ3Staged = false, false, false
		called = 0
		if err := m.multiply(tc.bank, 32, 96, tc.rows, tc.cols, tc.stride, tc.step, tc.count, strings.HasPrefix(tc.name, "mapped")); err != nil {
			t.Fatal(err)
		}
		if called != tc.want || r.stats.KudaTQ3Gate != (tc.want == 2 && tc.step == 0) || r.stats.KudaTQ3Down != (tc.want != 1 && tc.step != 0) || r.stats.KudaTQ3Staged != (tc.want == 3) {
			t.Fatalf("%s: got %d, want %d", tc.name, called, tc.want)
		}
	}
}

func kudaTQ3Fixture(t testing.TB, normBytes, uva int) *ResidentExperts {
	t.Helper()
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	const hidden, width, experts = 2048, 512, 8
	t.Setenv("EOS_KUDA", "all")
	spec := turboquant.NewHadamardRoundsWithSeed(128, 3, 3, 42).Spec()
	rng := rand.New(rand.NewSource(568))
	m, err := NewResidentExpertsWithUVABanks(t.Context(), 0, hidden, width, experts, 1, experts, backend.ExpertTQ3, spec, func(_ int, down bool) ([]byte, error) {
		rows, cols := 2*width, hidden
		if down {
			rows, cols = hidden, width
		}
		pitch := backend.ExpertTQ3.MatrixBytes(rows, cols)
		data := make([]byte, pitch*experts)
		for e := range experts {
			page := data[e*pitch : (e+1)*pitch]
			codes := rows * cols * 3 / 8
			_, _ = rng.Read(page[:codes])
			for i := codes; i < pitch; i += 4 {
				binary.LittleEndian.PutUint32(page[i:], math.Float32bits(.02+rng.Float32()*.18))
			}
		}
		return data, nil
	}, normBytes, 0, uva)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := m.Close(); err != nil {
			t.Error(err)
		}
	})
	return m
}

func TestKudaTQ3CUDA(t *testing.T) {
	for _, tc := range []struct{ norm, uva int }{{1, 0}, {4, 0}, {1, 1}, {4, 2}} {
		t.Run(fmt.Sprintf("norm%d/spill%d", tc.norm, tc.uva), func(t *testing.T) {
			m := kudaTQ3Fixture(t, tc.norm, tc.uva)
			r := m.r
			input := kudaValues(r.hidden, 39)
			var routes [8]backend.ExpertRoute
			for i, e := range []int{7, 3, 0, 1, 4, 2, 7, 6} {
				routes[i] = backend.ExpertRoute{Expert: e, Weight: float32(i+1) / 37}
			}
			for _, count := range []int{1, 3, 8} {
				capture := func(kuda bool) []float32 {
					r.kuda.standalone = kuda
					r.stats.KudaTQ3Staged = false
					r.stats.KudaTQ3Gate, r.stats.KudaTQ3Down = false, false
					result := make([]float32, r.hidden)
					if err := m.ForwardResident(0, result, input, routes[:count]); err != nil {
						t.Fatal(err)
					}
					if r.stats.KudaTQ3Gate != kuda || r.stats.KudaTQ3Down != kuda || r.stats.KudaTQ3Staged != (kuda && tc.uva > 0) {
						t.Fatal("unexpected TQ3 dispatch")
					}
					for _, part := range []struct {
						addr uint64
						n    int
					}{{r.gateOut, 2 * r.width * count}, {r.partial, r.hidden * count}} {
						data := make([]float32, part.n)
						if err := r.withContext(func() error {
							return routedCUDAError("download expert projection", r.d.download(unsafe.Pointer(&data[0]), part.addr, uintptr(4*len(data))))
						}); err != nil {
							t.Fatal(err)
						}
						result = append(result, data...)
					}
					return result
				}
				want, got := capture(false), capture(true)
				nonzero := false
				for i, v := range got {
					if math.Float32bits(v) != math.Float32bits(want[i]) || math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
						t.Fatalf("routes=%d element=%d got %.9g want %.9g", count, i, v, want[i])
					}
					nonzero = nonzero || v != 0
				}
				if !nonzero {
					t.Fatal("empty projection")
				}
			}
		})
	}
}

func BenchmarkKudaTQ3CUDA(b *testing.B) {
	for _, mapped := range []int{0, 1} {
		b.Run(fmt.Sprintf("pinned=%d", mapped), func(b *testing.B) { benchmarkKudaTQ3(b, mapped) })
	}
}
func benchmarkKudaTQ3(b *testing.B, mapped int) {
	m := kudaTQ3Fixture(b, 1, mapped)
	r := m.r
	if err := m.EnableRoutedDecodeGraph(); err != nil {
		b.Fatal(err)
	}
	for _, kuda := range []bool{false, true} {
		b.Run(fmt.Sprintf("kuda=%t", kuda), func(b *testing.B) {
			r.mu.Lock()
			defer r.mu.Unlock()
			if err := r.withContext(func() error {
				ids := [8]uint32{7, 1, 0, 3, 4, 2, 5, 6}
				if err := routedCUDAError("expert ids", r.d.upload(m.ids, unsafe.Pointer(&ids[0]), 32)); err != nil {
					return err
				}
				x := kudaValues(r.hidden, 33)
				if err := routedCUDAError("expert inputs", r.d.upload(r.x, unsafe.Pointer(&x[0]), uintptr(4*len(x)))); err != nil {
					return err
				}
				r.kuda.standalone = kuda
				return timeKudaLaunch(b, &residentLoopedDevice{model: m}, true, r.partial, func() error { return m.enqueueRouted(0, r.x, 8) })
			}); err != nil {
				b.Fatal(err)
			}
		})
	}
}
