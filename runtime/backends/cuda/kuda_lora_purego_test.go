//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"math"
	"os"
	"slices"
	"testing"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

func TestKudaLoRASelection(t *testing.T) {
	r := &RoutedQ4{kuda: kudaLooped{loraF32: kudaLoRAKernels{1, 2}, loraBF16: kudaLoRAKernels{3, 4}}}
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

func TestKudaLoRAFormats(t *testing.T) {
	r := &RoutedQ4{kuda: kudaLooped{loraF32: kudaLoRAKernels{1, 2}, loraBF16: kudaLoRAKernels{3, 4}}}
	h := &loopedLoRAHandleImpl{byKey: map[loopedLoRAKey]*loopedLoRAProjDev{}}
	ld := &residentLoopedDevice{model: &ResidentExperts{r: r}, active: h, loraTmp: 4096, loraSlots: 4, hidden: 64, qBuf: 100, kProj: 200, vProj: 300, gateBuf: 400}
	layer := &loopedLayerDev{heads: 2, kvHeads: 1, headDim: 32}
	inputs := loopedAttentionInputs{q: 12, k: 16, v: 20}
	for i, target := range kudaTestTargets {
		rows := 64
		if i == 1 || i == 2 {
			rows = 32
		}
		a := uint64(1024 + 10*i)
		h.byKey[loopedLoRAKey{layer: 0, target: target}] = &loopedLoRAProjDev{inDim: 64, outDim: rows, rank: 2, aPtr: a, bPtr: a + 4, isBF16: i%2 == 1}
	}
	var calls []uintptr
	r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args, extra unsafe.Pointer) int32 {
		calls = append(calls, fn)
		if gy != 2 {
			t.Fatalf("got %d jobs", gy)
		}
		if fn == 1 || fn == 3 {
			in := *(*[5]kudaLoRAInput)(*(*unsafe.Pointer)(args))
			a := uint64(1024)
			if fn == 3 {
				a += 10
			}
			if in[0].a != a || in[1].a != a+20 || in[0].tmp != 4096 || in[1].tmp != 5120 {
				t.Fatalf("fn %d inputs %v", fn, in)
			}
		}
		return 0
	}
	all := kudaAttentionResults{q: true, k: true, v: true, gate: true}
	onlyF := kudaAttentionResults{q: true, v: true}
	onlyB := kudaAttentionResults{k: true, gate: true}
	check := func(ready, want kudaAttentionResults, wantLaunches ...uintptr) {
		t.Helper()
		calls = nil
		got, err := ld.kudaAdaptAttention(0, layer, inputs, ready)
		if err != nil || got != want || !slices.Equal(calls, wantLaunches) {
			t.Fatalf("updates %+v, calls %v, err %v, want %+v %v", got, calls, err, want, wantLaunches)
		}
	}
	check(all, all, 1, 2, 3, 4)
	check(kudaAttentionResults{q: true, k: true, v: true}, onlyF, 1, 2)
	key := h.byKey[loopedLoRAKey{target: backend.MoETargetAttnK}]
	key.bPtr++ // unaligned BF16 weight
	check(all, onlyF, 1, 2)
	key.bPtr--
	inputs.k += 2 // activations still need four-byte alignment
	check(all, onlyF, 1, 2)
	inputs.k -= 2
	h.byKey[loopedLoRAKey{target: backend.MoETargetAttnQ}].hasBias = true
	check(all, onlyB, 3, 4)
	r.kuda.loraBF16.output = 0
	check(all, kudaAttentionResults{})
}

func kudaTestBFloat(x []float32) []uint16 {
	out := make([]uint16, len(x))
	for i, v := range x {
		out[i] = uint16(math.Float32bits(v) >> 16)
	}
	return out
}

func uploadKudaLoRAWeight(ld *residentLoopedDevice, x []float32, bf16 bool) (uint64, error) {
	if !bf16 {
		return ld.uploadF32Slice(x)
	}
	// Place the matrix at a two-byte offset with no padding after it.
	bits := append([]uint16{0xff80}, kudaTestBFloat(x)...)
	if len(bits) > 12 {
		bits[10], bits[11], bits[12] = 1, 0x8000, 0x8001
	}
	ptr, err := ld.allocBytes(2 * len(bits))
	if err != nil {
		return 0, err
	}
	if err := ld.uploadBytes(ptr, unsafe.Slice((*byte)(unsafe.Pointer(&bits[0])), 2*len(bits))); err != nil {
		return 0, err
	}
	return ptr + 2, nil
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
func newKudaLoRAFixture(m *ResidentExperts, cols int, ranks []int, bf16Mask uint8) (*kudaLoRAFixture, error) {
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
		p := &loopedLoRAProjDev{isBF16: bf16Mask&(1<<i) != 0, inDim: cols, outDim: rows, rank: rank, scale: float32(3-i*2) / 7}
		if p.aPtr, err = uploadKudaLoRAWeight(ld, kudaValues(cols*rank, 3+13*i), p.isBF16); err != nil {
			return nil, err
		}
		if p.bPtr, err = uploadKudaLoRAWeight(ld, kudaValues(rows*rank, 2+17*i), p.isBF16); err != nil {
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
		cols     int
		ranks    []int
		bf16Mask uint8
	}{
		{3, []int{1, 2}, 0},
		{128, []int{8, 8, 8}, 0},
		{257, []int{7, 1, 32, 17}, 0},
		{3584, []int{8, 8, 8, 8}, 0},
		{129, []int{256, 129, 255, 64}, 0},
		{3, []int{1, 2}, 0xf},
		{128, []int{8, 8, 8}, 0xf},
		{257, []int{7, 1, 32, 17}, 0xf},
		{3584, []int{8, 8, 8, 8}, 0xf},
		{129, []int{256, 129, 255, 64}, 0xf},
		{257, []int{7, 1, 32, 17}, 0b1010},
	} {
		err := r.withContext(func() error {
			f, err := newKudaLoRAFixture(m, tc.cols, tc.ranks, tc.bf16Mask)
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

// Exercise real handles across graph capture, switching and release. The
// middle adapter has two FP32 updates and one BF16 singleton per layer.
func TestKudaCUDALoRASwitch(t *testing.T) {
	t.Setenv("EOS_KUDA", "1")
	kd := newLoopedTestBlock(t, "q4", 17, 2, 8, 2)
	t.Setenv("EOS_KUDA", "0")
	ref := newLoopedTestBlock(t, "q4", 17, 2, 8, 2)
	models := []*ResidentExperts{ref, kd}
	var handles [2][4]backend.MoELoRAHandle
	for slot, kind := range []string{"bf16", "mixed", "f32"} {
		var w backend.MoELoRAWeights
		w.AdapterID, w.Digest = kind, kind
		for layer := range 2 {
			for i, target := range kudaTestTargets[:3] {
				n := 32
				if i == 0 {
					n = 64
				}
				p := backend.MoELoRAProjection{Layer: layer, Target: target, InDim: 64, OutDim: n, Rank: 3, Scale: 0.015625, DType: "f32"}
				a, b := kudaValues(64*3, layer+i+slot), kudaValues(n*3, layer*5+i+slot+17)
				if kind == "bf16" || kind == "mixed" && i == 1 {
					p.DType = "bf16"
					p.ABF16, p.BBF16 = kudaTestBFloat(a), kudaTestBFloat(b)
				} else {
					p.AF32, p.BF32 = a, b
				}
				w.Projections = append(w.Projections, p)
			}
		}
		for i, m := range models {
			h, err := m.LoadLoopedLoRA(w)
			if err != nil {
				t.Fatal(err)
			}
			handles[i][slot+1] = h
		}
	}

	ld := kd.loopedDevice()
	var captured [4]uintptr
	for step, slot := range []int{1, 2, 3, 0, 2, 1, 0, 3, 2} {
		row := kudaValues(64, step+29)
		var logits [2][8]float32
		var tokens [2]int
		for i, m := range models {
			if err := m.SetActiveLoopedLoRA(handles[i][slot]); err != nil {
				t.Fatal(err)
			}
			tok, err := m.DecodeGreedyLoopedTokenGPU(row, 2)
			if err != nil {
				t.Fatal(err)
			}
			tokens[i] = int(tok)
			if _, err := m.ForwardLoopedTokenGPU(row, true, logits[i][:], 2); err != nil {
				t.Fatal(err)
			}
		}
		if tokens[0] != tokens[1] || logits[0] != logits[1] {
			t.Fatalf("step %d adapter %d: tokens %v logits %v", step, slot, tokens, logits)
		}
		if step == 0 && !kd.r.Stats().KudaGroupedLoRA {
			t.Fatal("BF16 projections did not use grouped LoRA")
		}
		if os.Getenv("EOS_LOOPED_NO_GRAPH") != "1" && ld.devCountersActive() && kd.r.decodeGraphs != nil {
			exec := ld.graphs[loopedGraphKey{mode: 1, maxPass: 2, activeLoRA: ld.active}]
			if exec == 0 || ld.captureFailed || captured[slot] != 0 && captured[slot] != exec {
				t.Fatalf("slot %d previous graph %d current %d", slot, captured[slot], exec)
			}
			captured[slot] = exec
		}
		if step == 5 {
			old := ld.active
			for i := range models {
				if err := handles[i][slot].Release(); err != nil {
					t.Fatal(err)
				}
			}
			if ld.active != nil {
				t.Fatal("released adapter stayed active")
			}
			for key := range ld.graphs {
				if key.activeLoRA == old {
					t.Fatal("graph still references released BF16 weights")
				}
			}
		}
	}
}

func BenchmarkKudaCUDAGroupedLoRA(b *testing.B) {
	for _, mode := range []struct {
		name string
		mask uint8
	}{{"f32", 0}, {"bf16", 7}} {
		b.Run(mode.name, func(b *testing.B) {
			for _, graph := range []bool{false, true} {
				for _, grouped := range []bool{false, true} {
					b.Run(fmt.Sprintf("graph=%t/grouped=%t", graph, grouped), func(b *testing.B) {
						b.Setenv("EOS_KUDA", "1")
						m := newLoopedTestVocab(b, "q4", 8, 1, 8)
						if graph && m.r.decodeGraphs == nil {
							b.Skip("CUDA graphs unavailable")
						}
						if err := m.r.withContext(func() error {
							f, err := newKudaLoRAFixture(m, 3584, []int{8, 8, 8}, mode.mask)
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
		})
	}
}
