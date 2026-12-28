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

func TestKudaTQ3PrefillDispatch(t *testing.T) {
	r := &RoutedQ4{hidden: 2048, width: 512, topK: 8}
	r.kuda.standalone = true
	r.tq3Kernels = kudaTQ3Kernels{pack: 1, swigluPack: 2, tensor: 3, staged: 4, batchReduce: 5, prefillReduce: 6}
	b := &residentPrefill{tokens: 256, routesPerTile: 16, groups: 32, tokenIDs: 64, inputRot: 96, act: 96,
		gate: 128, partial: 128, out: 160, scatter: 192, weights: 224}
	m := &ResidentExperts{r: r, prefill: b, tq3: 2, perm: 256, sign1: 288, sign2: 320, rotationRounds: 3,
		numExperts: 256, ids: 352, centroids: 384, gateBytes: tq3CompactBytes(1024, 2048), downBytes: tq3CompactBytes(2048, 512)}
	check := func(name string, n int, gate, down bool) {
		t.Helper()
		if m.canKudaTensor(n, 32, 416, false, 448, 480) != gate || m.canKudaTensor(n, 32, 416, true, 512, 480) != down {
			t.Fatal(name)
		}
	}
	check("short", 16, false, false)
	check("complete", 17, true, true)
	check("capacity", 257, false, false)
	if m.kudaReduce(0, 16) != 5 || m.kudaReduce(32, 17) != 6 || m.kudaReduce(36, 17) != 0 {
		t.Fatal("reduction dispatch")
	}
	b.routesPerTile = 40
	check("specialized", 17, false, false)
	b.routesPerTile = 16
	m.rotationRounds = 0
	check("zero rounds", 17, false, false)
	m.rotationRounds = 3
	r.gateSoftcap = 1
	check("softcap", 17, true, false)
	r.gateSoftcap = 0
	m.downBytes--
	check("pitch", 17, true, false)
	m.downBytes++
	b.tokenIDs++
	check("unaligned IDs", 17, false, true)
	b.tokenIDs--
	b.act++
	check("unaligned packing", 17, true, false)
	b.act--
	if m.canKudaGrouped(512, 96, 128, 0, 1, 2048, 512, m.downBytes, 32, 8) ||
		m.canKudaGrouped(512, 96, 128, 0, 0, 2048, 512, m.downBytes, 65, 8) {
		t.Fatal("invalid routing")
	}
	r.kuda.standalone = false
	check("disabled", 17, false, false)
	if m.kudaReduce(0, 8) != 0 {
		t.Fatal("disabled reduction")
	}
}

func kudaTQ3Fixture(t testing.TB, normBytes, uva, experts int) *ResidentExperts {
	t.Helper()
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	const hidden, width = 2048, 512
	t.Setenv("EOS_KUDA", "all")
	spec := turboquant.NewHadamardRoundsWithSeed(128, 3, 3, 42).Spec()
	rng := rand.New(rand.NewSource(568))
	m, err := NewResidentExpertsWithUVABanks(t.Context(), 0, hidden, width, 8, 1, experts, backend.ExpertTQ3, spec, func(_ int, down bool) ([]byte, error) {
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
			m := kudaTQ3Fixture(t, tc.norm, tc.uva, 8)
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
					r.stats.KudaTQ3Rotate, r.stats.KudaTQ3SwiGLU = false, false
					r.stats.KudaTQ3Gate, r.stats.KudaTQ3Down = false, false
					result := make([]float32, r.hidden)
					if err := m.ForwardResident(0, result, input, routes[:count]); err != nil {
						t.Fatal(err)
					}
					if r.stats.KudaTQ3Rotate != kuda || r.stats.KudaTQ3SwiGLU != kuda ||
						r.stats.KudaTQ3Gate != kuda || r.stats.KudaTQ3Down != kuda || r.stats.KudaTQ3Staged != (kuda && tc.uva > 0) {
						t.Fatal("unexpected TQ3 dispatch")
					}
					for _, part := range []struct {
						addr uint64
						n    int
					}{{m.inputRot, r.hidden}, {r.gateOut, 2 * r.width * count}, {m.actRot, r.width * count}, {r.partial, r.hidden * count}} {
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
	m := kudaTQ3Fixture(b, 1, mapped, 8)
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

// Exercise the switch from FP32 batch reduction to Tensor Core prefill,
// including singletons, shared experts across tokens and a partial second
// eight-route tile. Like the top-k router, return distinct IDs per token.
func kudaTQ3Routes(tokens, experts int) []backend.ExpertRoute {
	routes := make([]backend.ExpertRoute, tokens*8)
	for i := range routes {
		e := 1 + (i+i/8)%(experts-1)
		if i%8 == 0 {
			e = 0
		}
		routes[i] = backend.ExpertRoute{Expert: e, Weight: float32(1+i%11) / 51}
	}
	return routes
}

func TestKudaTQ3PrefillCUDA(t *testing.T) {
	for _, tc := range []struct{ norm, spill, tile int }{{1, 0, 16}, {1, 1, 16}, {4, 2, 8}, {4, 0, 16}} {
		t.Run(fmt.Sprintf("norm%d/spill%d/tile%d", tc.norm, tc.spill, tc.tile), func(t *testing.T) {
			m := kudaTQ3Fixture(t, tc.norm, tc.spill, 11)
			r := m.r
			if err := m.EnableTQ3PrefillWithTile(35, tc.tile); err != nil {
				t.Fatal(err)
			}
			for _, n := range []int{2, 5, 8, 16, 17, 35} {
				x := kudaValues(r.hidden*n, 52+n)
				routes := kudaTQ3Routes(n, m.numExperts)
				want, got := make([]float32, len(x)), make([]float32, len(x))
				for _, enabled := range []bool{false, true} {
					r.kuda.standalone = enabled
					dst := want
					if enabled {
						dst = got
					}
					r.stats.KudaTQ3TensorStaged = false
					r.stats.KudaTQ3Grouped, r.stats.KudaTQ3Rotate, r.stats.KudaTQ3SwiGLU = false, false, false
					r.stats.KudaTQ3TensorGate, r.stats.KudaTQ3TensorDown, r.stats.KudaTQ3Reduce = false, false, false
					if err := m.ForwardResidentBlock(0, dst, x, routes); err != nil {
						t.Fatal(err)
					}
					tensor := enabled && n > residentBatchMaxTokens && r.smMajor >= 8
					if r.stats.KudaTQ3TensorStaged != (tensor && tc.norm == 1 && tc.spill > 0) || r.stats.KudaTQ3Grouped != (enabled && n <= residentBatchMaxTokens) ||
						r.stats.KudaTQ3TensorGate != tensor || r.stats.KudaTQ3TensorDown != tensor ||
						r.stats.KudaTQ3Reduce != enabled || r.stats.KudaTQ3Rotate != (enabled && !tensor) ||
						r.stats.KudaTQ3SwiGLU != (enabled && !tensor && (n > residentBatchMaxTokens || tc.tile > 8)) {
						t.Fatalf("tokens=%d enabled=%v unexpected dispatch %+v", n, enabled, r.stats)
					}
				}
				for i, v := range got {
					if math.Float32bits(v) != math.Float32bits(want[i]) || math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
						t.Fatalf("tokens=%d element=%d got %.9g want %.9g", n, i, v, want[i])
					}
				}
			}
		})
	}
}

func TestKudaTQ3PrefillRetryCUDA(t *testing.T) {
	m := kudaTQ3Fixture(t, 1, 0, 8)
	r := m.r
	if r.smMajor < 8 {
		t.Skip("tensor prefill requires SM80")
	}
	count, size := len(r.allocations), r.stats.TotalDeviceBufferBytes
	function := r.d.function
	r.d.function = func(fn *uintptr, module uintptr, name string) int32 {
		if name == "kd_tq3_tensor" {
			return 500
		}
		return function(fn, module, name)
	}
	err := m.EnableTQ3PrefillWithTile(17, 16)
	r.d.function = function
	if err == nil || !strings.Contains(err.Error(), "kd_tq3_tensor") {
		t.Fatalf("missing tensor symbol error: %v", err)
	}
	if m.prefill != nil || r.tq3Kernels.tensorModule != 0 || len(r.allocations) != count || r.stats.TotalDeviceBufferBytes != size {
		t.Fatal("failed prefill retained workspace or module")
	}
	if err := m.EnableTQ3PrefillWithTile(17, 16); err != nil {
		t.Fatal(err)
	}
}

// Capture once per block size. Repack fewer groups, then more, without
// clearing stale metadata in the inactive tail. Only the device count changes
// the number of live groups inside the same graph.
func TestKudaTQ3PrefillReplayCUDA(t *testing.T) {
	m := kudaTQ3Fixture(t, 1, 1, 23)
	r := m.r
	if err := m.EnableTQ3PrefillWithTile(17, 16); err != nil {
		t.Fatal(err)
	}
	if err := m.EnableRoutedDecodeGraph(); err != nil {
		t.Fatal(err)
	}
	p, g := m.prefill, r.decodeGraphs
	for _, n := range []int{8, 17} {
		x := kudaValues(n*r.hidden, 45+n)
		r.kuda.standalone = false
		want := map[int][]float32{}
		for _, experts := range []int{23, 8} {
			want[experts] = make([]float32, len(x))
			if err := m.ForwardResidentBlock(0, want[experts], x, kudaTQ3Routes(n, experts)); err != nil {
				t.Fatal(err)
			}
		}
		// ForwardResidentBlock left x resident. Replay against the host-count
		// CUDA reference, alternating between wide and concentrated routing.
		r.kuda.standalone = true
		if err := r.withContext(func() error {
			exec, err := g.capture(r, func() error {
				return m.enqueuePrefillExperts(0, n, p.input, n*r.topK, m.ids, false)
			})
			if err != nil {
				return err
			}
			defer g.release(exec)
			for _, experts := range []int{23, 8, 23} {
				groups, err := p.packRoutes(kudaTQ3Routes(n, experts), m.numExperts, r.topK)
				if err != nil {
					return err
				}
				active := uint32(groups)
				if err := routedCUDAError("replay routing", r.d.upload(p.groups, unsafe.Pointer(&p.metadata[0]), uintptr(4*len(p.metadata)))); err != nil {
					return err
				}
				if err := routedCUDAError("replay active groups", r.d.upload(m.ids, unsafe.Pointer(&active), 4)); err != nil {
					return err
				}
				if err := routedCUDAError("replay TQ3 prefill", g.launch(exec, g.stream)); err != nil {
					return err
				}
				got, err := (&residentLoopedDevice{model: m}).downloadF32(len(x), p.out)
				if err != nil {
					return err
				}
				for i, v := range got {
					if math.Float32bits(v) != math.Float32bits(want[experts][i]) {
						return fmt.Errorf("tokens=%d groups=%d element=%d got %.9g want %.9g", n, groups, i, v, want[experts][i])
					}
				}
			}
			return nil
		}); err != nil {
			t.Fatal(err)
		}
	}
}

// Keep routing and all weights on device during timing. Launch inactive
// CTAs too so the benchmark exercises the live server's active count.
func BenchmarkKudaTQ3PrefillCUDA(b *testing.B) {
	for _, mapped := range []int{0, 1} {
		b.Run(fmt.Sprintf("pinned=%d", mapped), func(b *testing.B) {
			m := kudaTQ3Fixture(b, 1, mapped, 128)
			r := m.r
			if err := m.EnableTQ3PrefillWithTile(64, 16); err != nil {
				b.Fatal(err)
			}
			if err := m.EnableRoutedDecodeGraph(); err != nil {
				b.Fatal(err)
			}
			for _, n := range []int{8, 16, 17, 64} {
				for _, enabled := range []bool{false, true} {
					b.Run(fmt.Sprintf("tokens=%d/kuda=%v", n, enabled), func(b *testing.B) {
						r.mu.Lock()
						defer r.mu.Unlock()
						r.kuda.standalone = enabled
						if err := r.withContext(func() error {
							p := m.prefill
							groups, err := p.packRoutes(kudaTQ3Routes(n, m.numExperts), m.numExperts, r.topK)
							if err != nil {
								return err
							}
							x := kudaValues(n*r.hidden, 41)
							if err := routedCUDAError("inputs", r.d.upload(p.input, unsafe.Pointer(&x[0]), uintptr(4*len(x)))); err != nil {
								return err
							}
							if err := routedCUDAError("routes", r.d.upload(p.groups, unsafe.Pointer(&p.metadata[0]), uintptr(4*len(p.metadata)))); err != nil {
								return err
							}
							active := uint32(groups)
							if err := routedCUDAError("live groups", r.d.upload(m.ids, unsafe.Pointer(&active), 4)); err != nil {
								return err
							}
							return timeKudaLaunch(b, &residentLoopedDevice{model: m}, true, p.out, func() error {
								return m.enqueuePrefillExperts(0, n, p.input, groups+1, m.ids, false)
							})
						}); err != nil {
							b.Fatal(err)
						}
					})
				}
			}
		})
	}
}
