//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"math"
	"slices"
	"testing"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

func TestKudaLoRASelection(t *testing.T) {
	r := &RoutedQ4{kuda: kudaLooped{loraInput: 1, loraOutput: 2}}
	h := &loopedLoRAHandleImpl{byKey: map[loopedLoRAKey]*loopedLoRAProjDev{}}
	ld := &residentLoopedDevice{
		model: &ResidentExperts{r: r}, hidden: 64, active: h, loraTmp: 4096, loraSlots: 4,
		qBuf: 100, kProj: 200, vProj: 300, gateBuf: 400,
	}
	layer := &loopedLayerDev{heads: 2, kvHeads: 1, headDim: 32}
	in := loopedAttentionInputs{q: 12, k: 16, v: 20}
	ready := kudaAttentionResults{true, true, true, true, true}
	q := &loopedLoRAProjDev{inDim: 64, outDim: 64, rank: 7, aPtr: 28, bPtr: 32, scale: 0.25}
	k := &loopedLoRAProjDev{inDim: 64, outDim: 32, rank: 4, aPtr: 36, bPtr: 40, scale: -1}
	h.byKey[loopedLoRAKey{layer: 1, target: backend.MoETargetAttnQ}] = q
	h.byKey[loopedLoRAKey{layer: 1, target: backend.MoETargetAttnK}] = k
	var calls []uintptr
	var fail uintptr
	r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args, extra unsafe.Pointer) int32 {
		calls = append(calls, fn)
		ptr := *(*unsafe.Pointer)(args)
		if gy != 2 || gz != 1 || by != 1 || bz != 1 || shared != 0 {
			t.Fatalf("launch size %d %d", gy, gz)
		}
		switch fn {
		case 1:
			got := *(*[5]kudaLoRAInput)(ptr)
			want := [5]kudaLoRAInput{{28, 12, 4096, 7, 64}, {36, 16, 5120, 4, 64}}
			if gx != 7 || bx != 256 || got != want {
				t.Fatalf("A grid %d x %d jobs=%v", gx, bx, got)
			}
		case 2:
			got := *(*[5]kudaLoRAOutput)(ptr)
			want := [5]kudaLoRAOutput{{32, 4096, 100, 0.25, 64, 7, 0}, {40, 5120, 200, -1, 32, 4, 0}}
			if gx != 1 || bx != 128 || got != want {
				t.Fatalf("B grid %d x %d jobs=%v", gx, bx, got)
			}
		default:
			t.Fatalf("unexpected kernel %d", fn)
		}
		if fn == fail {
			return 1
		}
		return 0
	}
	for _, why := range []string{"not ready", "biased", "large", "mixed", "mismatch", "scratch", "unaligned", "released"} {
		test := *q
		flags := ready
		switch why {
		case "not ready":
			flags.q = false
		case "biased":
			q.hasBias = true
		case "large":
			q.rank = 257
		case "mixed":
			q.isBF16 = true
		case "mismatch":
			q.inDim++
		case "scratch":
			ld.loraSlots = 1
		case "unaligned":
			q.aPtr++
		case "released":
			h.released = true
		}
		done, err := ld.kudaAdaptAttention(1, layer, in, flags)
		if err != nil || done != (kudaAttentionResults{}) || len(calls) != 0 || r.stats.KudaGroupedLoRA {
			t.Fatalf("fallback %s: %+v %v calls=%v", why, done, err, calls)
		}
		*q = test
		h.released = false
		ld.loraSlots = 4
	}
	for _, bad := range []uintptr{1, 2, 0} {
		calls = nil
		fail = bad
		done, err := ld.kudaAdaptAttention(1, layer, in, ready)
		want := []uintptr{1, 2}
		if bad == 1 {
			want = want[:1]
		}
		if !slices.Equal(calls, want) || (err != nil) != (bad != 0) || r.stats.KudaGroupedLoRA != (bad == 0) {
			t.Fatalf("fail=%d err=%v calls=%v", bad, err, calls)
		}
		if bad == 0 && done != (kudaAttentionResults{q: true, k: true}) {
			t.Fatalf("wrong updates %+v", done)
		}
	}
}

type kudaLoRAFixture struct {
	ld      *residentLoopedDevice
	layer   loopedLayerDev
	in      loopedAttentionInputs
	ready   kudaAttentionResults
	dst     [4]uint64
	initial [4][]float32
	n       int
}

var kudaTestTargets = [4]backend.MoENeedleTarget{backend.MoETargetAttnQ, backend.MoETargetAttnK, backend.MoETargetAttnV, backend.MoETargetAttnGate}

// Use the workspace's actual scratch and kernel handles. Each destination
// starts with a nonzero base projection and one guard after the final row.
func newKudaLoRAFixture(m *ResidentExperts, cols int, ranks []int) (*kudaLoRAFixture, error) {
	real := m.loopedDevice()
	if err := real.ensureScratchLocked(); err != nil {
		return nil, err
	}
	h := &loopedLoRAHandleImpl{byKey: map[loopedLoRAKey]*loopedLoRAProjDev{}}
	ld := &residentLoopedDevice{model: m, hidden: cols, active: h, kLoRA: real.kLoRA, kLoRAA: real.kLoRAA, kLoRAB: real.kLoRAB, loraTmp: real.loraTmp, loraSlots: real.loraSlots}
	f := &kudaLoRAFixture{ld: ld, layer: loopedLayerDev{heads: cols, kvHeads: max(1, cols/4), headDim: 1}, n: len(ranks)}
	var err error
	for i, p := range []*uint64{&f.in.q, &f.in.k, &f.in.v} {
		if *p, err = ld.uploadF32Slice(kudaValues(cols, i+2)); err != nil {
			return nil, err
		}
	}
	for i, rank := range ranks {
		rows := cols
		if i == 1 || i == 2 {
			rows = f.layer.kvHeads
		}
		p := &loopedLoRAProjDev{inDim: cols, outDim: rows, rank: rank, scale: float32(3-i*2) / 7}
		if p.aPtr, err = ld.uploadF32Slice(kudaValues(cols*rank, 3+13*i)); err != nil {
			return nil, err
		}
		if p.bPtr, err = ld.uploadF32Slice(kudaValues(rows*rank, 2+17*i)); err != nil {
			return nil, err
		}
		h.byKey[loopedLoRAKey{layer: 0, target: kudaTestTargets[i]}] = p
		f.initial[i] = kudaValues(rows+1, i+4)
		if f.dst[i], err = ld.uploadF32Slice(f.initial[i]); err != nil {
			return nil, err
		}
	}
	ld.qBuf, ld.kProj, ld.vProj, ld.gateBuf = f.dst[0], f.dst[1], f.dst[2], f.dst[3]
	f.ready = kudaAttentionResults{q: true, k: true, v: f.n >= 3, gate: f.n == 4}
	return f, nil
}

func (f *kudaLoRAFixture) run(grouped bool) error {
	if grouped {
		done, err := f.ld.kudaAdaptAttention(0, &f.layer, f.in, f.ready)
		if err != nil {
			return err
		}
		if done != f.ready {
			return fmt.Errorf("incomplete LoRA group %+v, want %+v", done, f.ready)
		}
		return nil
	}
	inputs := [4]uint64{f.in.q, f.in.k, f.in.v, f.in.q}
	for i := range f.n {
		if err := f.ld.applyLoRA(0, kudaTestTargets[i], inputs[i], f.dst[i], f.ld.hidden, len(f.initial[i])-1); err != nil {
			return err
		}
	}
	return nil
}

func TestKudaCUDALoRA(t *testing.T) {
	t.Setenv("EOS_KUDA", "1")
	m := newLoopedTestVocab(t, "q4", 8, 1, 8)
	r := m.r
	for _, tc := range []struct {
		cols  int
		ranks []int
	}{
		{3, []int{1, 2}},
		{128, []int{8, 8, 8}},
		{257, []int{7, 1, 32, 17}},
		{3584, []int{8, 8, 8, 8}},
		{129, []int{256, 129, 255, 64}},
	} {
		err := r.withContext(func() error {
			f, err := newKudaLoRAFixture(m, tc.cols, tc.ranks)
			if err != nil {
				return err
			}
			r.kuda.standalone = false
			if err := f.run(false); err != nil {
				return err
			}
			var want [4][]float32
			for i := range f.n {
				if want[i], err = f.ld.downloadF32(len(f.initial[i]), f.dst[i]); err != nil {
					return err
				}
				if want[i][len(want[i])-1] != f.initial[i][len(want[i])-1] {
					return fmt.Errorf("baseline overwrote guard")
				}
			}
			for _, mode := range []string{"direct", "graph", "single"} {
				for i := range f.n {
					if err := f.ld.uploadF32(f.dst[i], f.initial[i]); err != nil {
						return err
					}
				}
				r.kuda.standalone = mode == "single"
				if mode == "graph" {
					g := r.decodeGraphs
					if g == nil {
						continue
					}
					exec, err := g.capture(r, func() error { return f.run(true) })
					if err != nil {
						return err
					}
					defer g.release(exec)
					if err := routedCUDAError("replay grouped LoRA", g.launch(exec, g.stream)); err != nil {
						return err
					}
				} else if err := f.run(mode == "direct"); err != nil {
					return err
				}
				for i := range f.n {
					got, err := f.ld.downloadF32(len(want[i]), f.dst[i])
					if err != nil {
						return err
					}
					for j, v := range got {
						if math.Float32bits(v) != math.Float32bits(want[i][j]) {
							return fmt.Errorf("mode=%s job=%d row %d got %08x want %08x", mode, i, j, math.Float32bits(v), math.Float32bits(want[i][j]))
						}
					}
				}
			}
			return nil
		})
		if err != nil {
			t.Fatalf("%+v: %v", tc, err)
		}
	}
	if s := r.Stats(); !s.KudaGroupedLoRA || !s.KudaLoRA {
		t.Fatal("missing LoRA execution flags")
	}
}

func BenchmarkKudaCUDAGroupedLoRA(b *testing.B) {
	for _, graph := range []bool{false, true} {
		for _, grouped := range []bool{false, true} {
			b.Run(fmt.Sprintf("graph=%t/grouped=%t", graph, grouped), func(b *testing.B) {
				b.Setenv("EOS_KUDA", "1")
				m := newLoopedTestVocab(b, "q4", 8, 1, 8)
				if graph && m.r.decodeGraphs == nil {
					b.Skip("CUDA graphs unavailable")
				}
				if err := m.r.withContext(func() error {
					f, err := newKudaLoRAFixture(m, 3584, []int{8, 8, 8})
					if err != nil {
						return err
					}
					return timeKudaLaunch(b, f.ld, graph, f.dst[0], func() error { return f.run(grouped) })
				}); err != nil {
					b.Fatal(err)
				}
			})
		}
	}
}
