//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"testing"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

func TestKudaExpertDispatch(t *testing.T) {
	const width, hidden, count = 192, 320, 3
	const input, base, down = 0x200, 0x1000, 0x300000
	for _, tc := range []struct {
		name string
		all  bool
		fail uintptr
		want []uintptr
	}{
		{"gate", false, 0, []uintptr{11, 3}},
		{"both", true, 0, []uintptr{11, 12}},
		{"native", true, 0, []uintptr{3, 4, 3}},
		{"rotated", true, 0, []uintptr{6, 3, 7, 3}},
		{"gate cap", true, 0, []uintptr{3, 5, 3}},
		{"up cap", true, 0, []uintptr{3, 5, 3}},
		{"unaligned input", true, 0, []uintptr{3, 4, 3}},
		{"unaligned down", true, 0, []uintptr{11, 3}},
		{"broadcast overflow", true, 0, []uintptr{3, 4, 3}},
		{"hot", true, 0, nil},
		{"backward", true, 0, []uintptr{3, 4, 3}},
		{"failed gate", true, 11, []uintptr{11}},
		{"failed down", true, 12, []uintptr{11, 12}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := &RoutedQ4{hidden: hidden, width: width, launchStream: 17, swiglu: 4, softcapSwiglu: 5, activated: 1024, partial: 2048}
			r.kuda = kudaLooped{enabled: true, q4Gate: 11, q4Indexed: 12, standalone: tc.all}
			m := &ResidentExperts{r: r, matvec: 3, numExperts: 7, ids: 64, banks: [][2]uint64{{base, down}},
				gateBytes: backend.Q4PageMatrixBytes(2*width, hidden), downBytes: backend.Q4PageMatrixBytes(hidden, width)}
			x := uint64(input)
			hotErr := errors.New("hot fill failed")
			switch tc.name {
			case "native":
				r.kuda = kudaLooped{}
			case "rotated":
				m.tq3 = 1
				m.rotate = 6
				m.swigluRotateFn = 7
			case "gate cap":
				r.gateSoftcap = 1
			case "up cap":
				r.upSoftcap = 1
			case "unaligned input":
				x += 4
			case "unaligned down":
				m.banks[0][1]++
			case "broadcast overflow":
				m.gateBytes = 1 << 32
			case "hot":
				r.hot = &hotExperts{layers: []hotExpertLayer{{bytes: 1}}, failed: hotErr}
			}
			var got []uintptr
			r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args, extra unsafe.Pointer) int32 {
				got = append(got, fn)
				if stream != 17 || fn != 6 && gy != count || gz != 1 || fn != 6 && fn != 7 && bx != 128 || by != 1 || bz != 1 || shared != 0 {
					t.Fatal("bad geometry or stream")
				}
				var ptrs []uint64
				var dims []uint32
				switch fn {
				case 11:
					ptrs = []uint64{base, base + width*hidden, base + width*hidden/2, base + width*hidden + width*hidden/16, input, r.activated}
					pitch := uint32(m.gateBytes)
					dims = []uint32{width, hidden / 8, count, 7, pitch, pitch, pitch, pitch, 0}
				case 12:
					ptrs = []uint64{down, down + width*hidden/2, r.activated, r.partial}
					pitch := uint32(m.downBytes)
					dims = []uint32{hidden, width / 8, count, 7, pitch, pitch, width * 4}
				default:
					return 0
				}
				if gx != (dims[0]+3)/4 {
					t.Fatalf("grid x=%d", gx)
				}
				a := unsafe.Slice((*unsafe.Pointer)(args), len(ptrs)+len(dims)+1)
				for i, v := range ptrs {
					if *(*uint64)(a[i]) != v {
						t.Fatalf("kernel %d pointer %d", fn, i)
					}
				}
				a = a[len(ptrs):]
				if *(*uint64)(a[2]) != m.ids {
					t.Fatal("missing route IDs")
				}
				for i, v := range dims {
					at := i
					if i >= 2 {
						at++
					}
					if *(*uint32)(a[at]) != v {
						t.Fatalf("kernel %d scalar %d", fn, i)
					}
				}
				if fn == tc.fail {
					return 1
				}
				return 0
			}
			var err error
			if tc.name == "backward" {
				err = m.enqueueRoutedMode(0, x, count, true)
			} else {
				err = m.enqueueLoopedExperts(0, x, count)
			}
			if !slices.Equal(got, tc.want) || (err != nil) != (tc.fail != 0 || tc.name == "hot") || (tc.name == "hot" && !errors.Is(err, hotErr)) {
				t.Fatalf("calls %v want %v error %v", got, tc.want, err)
			}
			if r.stats.KudaExpertGate != (slices.Contains(tc.want, 11) && tc.fail != 11) || r.stats.KudaExpertDown != (slices.Contains(tc.want, 12) && tc.fail != 12) {
				t.Fatal("incorrect submission flags")
			}
		})
	}
}

// Make independent nonzero gate, up and down matrices for each expert.
// The packed bank is [expert][codes followed by scales].
func kudaExpertFixture(t testing.TB, hidden, width, topK, experts int, mode string) *ResidentExperts {
	t.Helper()
	if os.Getenv("EOS_TEST_LOOPED_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_LOOPED_MOE_CUDA=1 on a CUDA device")
	}
	t.Setenv("EOS_KUDA", mode)
	m, err := NewResidentExperts(t.Context(), 0, hidden, width, topK, 1, experts, backend.ExpertQ4, turboquant.QuantizerSpec{},
		func(_ int, down bool) ([]byte, error) {
			rows, cols, seed := 2*width, hidden, uint32(5)
			if down {
				rows, cols, seed = hidden, width, 9
			}
			stride := backend.Q4PageMatrixBytes(rows, cols)
			bank := make([]byte, experts*stride)
			for e := range experts {
				for i := 0; i < stride; i += 4 {
					seed = 1664525*seed + 1013904223
					v := seed
					if i >= rows*cols/2 {
						v = math.Float32bits(float32(1+seed%13) / 1024)
					}
					binary.LittleEndian.PutUint32(bank[e*stride+i:], v)
				}
			}
			return bank, nil
		}, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := m.Close(); err != nil {
			t.Error(err)
		}
	})
	if err := m.EnableRoutedDecodeGraph(); err != nil {
		t.Fatal(err)
	}
	r := m.r
	if err := r.withContext(func() error {
		if err := r.loadKudaLooped(); err != nil {
			return err
		}
		x := kudaValues(hidden, 19)
		return routedCUDAError("expert input", r.d.upload(r.x, unsafe.Pointer(&x[0]), uintptr(4*len(x))))
	}); err != nil {
		t.Fatal(err)
	}
	return m
}

func TestKudaCUDAResidentVocab(t *testing.T) {
	if os.Getenv("EOS_TEST_LOOPED_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_LOOPED_MOE_CUDA=1 on a CUDA device")
	}
	const hidden, width, rows = 2048, 128, 1031
	codes := make([]byte, rows*hidden/2)
	scales := make([]float32, rows*hidden/backend.RoutedQ4GroupSize)
	seed := uint32(9)
	for i := range codes {
		seed = 1664525*seed + 1013904223
		codes[i] = byte(seed >> 24)
	}
	for i := range scales {
		scales[i] = float32(1+i%31) / 1024
	}
	input := kudaValues(hidden, 19)
	run := func(t *testing.T, mode string) ([]float32, int32) {
		t.Helper()
		t.Setenv("EOS_KUDA", mode)
		m, err := NewResidentExperts(t.Context(), 0, hidden, width, 1, 1, 2, backend.ExpertQ4, turboquant.QuantizerSpec{}, func(_ int, down bool) ([]byte, error) {
			if down {
				return make([]byte, 2*backend.Q4PageMatrixBytes(hidden, width)), nil
			}
			return make([]byte, 2*backend.Q4PageMatrixBytes(2*width, hidden)), nil
		}, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		if err := m.LoadQ4VocabHead(rows, hidden, codes, scales); err != nil {
			t.Fatal(err)
		}
		got := make([]float32, rows)
		if err := m.ForwardVocabHead(got, input); err != nil {
			t.Fatal(err)
		}
		id, err := m.ForwardGreedyVocabHead(input)
		if err != nil {
			t.Fatal(err)
		}
		if used := m.Stats().KudaQ4Matvec; used != (mode == "all" && m.r.smMajor*10+m.r.smMinor >= 75) {
			t.Fatalf("Kuda dispatch=%t", used)
		}
		return got, id
	}
	want, token := run(t, "0")
	for _, mode := range []string{"1", "all"} {
		t.Run(mode, func(t *testing.T) {
			got, id := run(t, mode)
			if id != token {
				t.Fatalf("token %d, want %d", id, token)
			}
			for i, x := range got {
				if x != want[i] {
					t.Fatalf("logit %d=%g, want %g", i, x, want[i])
				}
			}
		})
	}
}

// BackwardResident must request both raw projections even when forward
// decode would fuse the activation. Compare input and route gradients.
func TestKudaQ4BackwardResidentCUDA(t *testing.T) {
	const hidden, width = 320, 192
	routes := []backend.ExpertRoute{{Expert: 3, Weight: 0.5}, {Expert: 1, Weight: 0.3}, {Expert: 4, Weight: 0.2}}
	x, dout := kudaValues(hidden, 19), kudaValues(hidden, 37)
	var want []float32
	for _, mode := range []string{"0", "all"} {
		m := kudaExpertFixture(t, hidden, width, len(routes), 5, mode)
		on := mode == "all"
		if on && m.kudaQ4 == 0 {
			t.Skip("requires SM75")
		}
		// Leave a nonfinite sentinel in any gradient the caller fails to fill.
		got := make([]float32, hidden+len(routes))
		for i := range got {
			got[i] = float32(math.NaN())
		}
		if err := m.BackwardResident(0, got[:hidden], got[hidden:], x, dout, routes); err != nil {
			t.Fatal(err)
		}
		if m.r.stats.KudaExpertGate || m.r.stats.KudaExpertDown != on {
			t.Fatalf("wrong backward dispatch for EOS_KUDA=%s", mode)
		}
		if !on {
			want = got
			continue
		}
		for i, v := range got {
			if !isFiniteKudaExpert(v) || math.Float32bits(v) != math.Float32bits(want[i]) {
				t.Fatalf("gradient %d: got %g want %g", i, v, want[i])
			}
		}
	}
}

// Backward consumes the unmodified gate/up matrix. Softcaps also require
// the original pair. Poison it on each run to catch an accidental fusion.
func TestKudaQ4GateStateCUDA(t *testing.T) {
	const hidden, width, top = 320, 192, 3
	m := kudaExpertFixture(t, hidden, width, top, 5, "all")
	r := m.r
	if m.kudaQ4 == 0 {
		t.Skip("requires SM75")
	}
	if err := r.withContext(func() error {
		ids := [top]uint32{3, 1, 3}
		if err := routedCUDAError("expert IDs", r.d.upload(m.ids, unsafe.Pointer(&ids[0]), top*4)); err != nil {
			return err
		}
		for _, keep := range []bool{true, false} {
			if !keep {
				r.gateSoftcap, r.upSoftcap = 0.6, 0.8
			}
			var want []float32
			for _, on := range []bool{false, true} {
				r.kuda.standalone = on
				r.stats.KudaExpertGate, r.stats.KudaExpertDown = false, false
				if err := routedCUDAError("poison gate/up", r.d.memset32(r.gateOut, 0x7fc00000, top*2*width)); err != nil {
					return err
				}
				if err := m.enqueueRoutedMode(0, r.x, top, keep); err != nil {
					return err
				}
				if r.stats.KudaExpertGate || r.stats.KudaExpertDown != on {
					return fmt.Errorf("wrong dispatch for keep=%t", keep)
				}
				got := make([]float32, top*(2*width+hidden))
				if err := downloadLoopedTrainF32(r, got[:top*2*width], r.gateOut); err != nil {
					return err
				}
				if err := downloadLoopedTrainF32(r, got[top*2*width:], r.partial); err != nil {
					return err
				}
				if !on {
					want = got
					continue
				}
				for i, v := range got {
					if !isFiniteKudaExpert(v) || math.Float32bits(v) != math.Float32bits(want[i]) {
						return fmt.Errorf("keep=%t at %d: got %g want %g", keep, i, v, want[i])
					}
				}
			}
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

func TestKudaCUDAExpertProjections(t *testing.T) {
	// Unequal dimensions expose swapped input and output strides.
	const hidden, width, topK = 1024, 768, 3
	m := kudaExpertFixture(t, hidden, width, topK, 5, "all")
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := r.withContext(func() error {
		graph := r.decodeGraphs
		for _, all := range []bool{false, true} {
			r.kuda.standalone = all
			r.stats.KudaExpertGate, r.stats.KudaExpertDown = false, false
			run := func() error { return m.enqueueLoopedExperts(0, r.x, topK) }
			exec, err := graph.capture(r, run)
			if err != nil {
				return err
			}
			defer graph.release(exec)
			if !r.stats.KudaExpertGate || r.stats.KudaExpertDown != all {
				return fmt.Errorf("wrong graph path for all=%t", all)
			}
			for _, ids := range [][topK]uint32{{3, 0, 4}, {1, 4, 1}, {0, 2, 3}} {
				if err := routedCUDAError("expert IDs", r.d.upload(m.ids, unsafe.Pointer(&ids[0]), topK*4)); err != nil {
					return err
				}
				// Keep the CUDA reference independent of the paired Q4 kernel.
				r.kuda.standalone = false
				err := m.enqueueRouted(0, r.x, topK)
				r.kuda.standalone = all
				if err != nil {
					return err
				}
				want := make([]float32, topK*hidden)
				if err := downloadLoopedTrainF32(r, want, r.partial); err != nil {
					return err
				}
				if slices.Equal(want[:hidden], want[hidden:2*hidden]) {
					return fmt.Errorf("fixture produced identical experts")
				}
				for _, replay := range []bool{false, true} {
					if err := routedCUDAError("poison partial", r.d.memset32(r.partial, 0x7fc00000, topK*hidden)); err != nil {
						return err
					}
					if err := routedCUDAError("poison activation", r.d.memset32(r.activated, 0x7fc00000, topK*width)); err != nil {
						return err
					}
					if replay {
						if err := routedCUDAError("replay experts", graph.launch(exec, graph.stream)); err != nil {
							return err
						}
					} else if err := run(); err != nil {
						return err
					}
					got := make([]float32, len(want))
					if err := downloadLoopedTrainF32(r, got, r.partial); err != nil {
						return err
					}
					for i, v := range want {
						if !isFiniteKudaExpert(v) || math.Float32bits(v) != math.Float32bits(got[i]) {
							return fmt.Errorf("all=%t replay=%t IDs=%v output %d: got %g want %g", all, replay, ids, i, got[i], v)
						}
					}
				}
			}
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}
func isFiniteKudaExpert(v float32) bool { return !math.IsNaN(float64(v)) && !math.IsInf(float64(v), 0) }

func BenchmarkKudaCUDAExpertProjections(b *testing.B) {
	const hidden, width, topK = 3584, 1024, 4
	m := kudaExpertFixture(b, hidden, width, topK, topK, "all")
	r := m.r
	ld := &residentLoopedDevice{model: m}
	for _, graph := range []bool{false, true} {
		for _, mode := range []string{"native", "gate", "both"} {
			b.Run(fmt.Sprintf("graph=%t/%s", graph, mode), func(b *testing.B) {
				r.mu.Lock()
				defer r.mu.Unlock()
				if err := r.withContext(func() error {
					ids := [topK]uint32{2, 0, 3, 1}
					if err := routedCUDAError("expert IDs", r.d.upload(m.ids, unsafe.Pointer(&ids[0]), topK*4)); err != nil {
						return err
					}
					r.kuda.standalone = mode == "both"
					launch := func() error {
						if mode == "native" {
							return m.enqueueRouted(0, r.x, topK)
						}
						return m.enqueueLoopedExperts(0, r.x, topK)
					}
					return timeKudaLaunch(b, ld, graph, r.partial, launch)
				}); err != nil {
					b.Fatal(err)
				}
			})
		}
	}
}
