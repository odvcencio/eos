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

func TestKudaExpertMixSelection(t *testing.T) {
	for _, tc := range []struct {
		name string
		taps int
		want []uintptr
	}{
		{"two", 2, []uintptr{2}},
		{"capture", 2, []uintptr{5, 7}},
		{"capture_all", 4, []uintptr{4}},
		{"four", 4, []uintptr{4}},
		{"adapter", 2, []uintptr{5, 6, 7}},
		{"shared", 4, []uintptr{5, 6, 8}},
		{"other_layer", 4, []uintptr{4}},
		{"disabled", 2, []uintptr{5, 9, 10}},
		{"unsupported", 3, []uintptr{5, 9, 10}},
		{"no_weights", 4, []uintptr{5, 9, 10}},
		{"no_history", 4, nil},
		{"launch_error", 2, []uintptr{2}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := &RoutedQ4{hidden: 257, topK: 3, reduce: 5, partial: 16, coef: 32, out: 48, launchStream: 11,
				kuda: kudaLooped{mix2: 2, mix4: 4, sconv2: 7, sconv4: 8}}
			ld := &residentLoopedDevice{model: &ResidentExperts{r: r}, hidden: r.hidden, topK: r.topK, kVecScaleAdd: 6, kStaticSconv: 9, kVecAdd: 10, hNext: 64, postMLP: 80}
			layer := &loopedLayerDev{mlpSconv: 96, convKernel: tc.taps}
			slot := &loopedSlotDev{postMLPConv: 112}
			switch tc.name {
			case "capture", "capture_all":
				ld.capturing = true
				r.kuda.standalone = tc.name == "capture_all"
			case "adapter", "shared", "other_layer":
				li := map[string]int{"adapter": 1, "shared": -1, "other_layer": 0}[tc.name]
				p := loopedLoRAProjDev{layer: li, target: backend.MoETargetMLPParallel, hasBias: true, biasHost: make([]float32, 257), biasPtr: 144}
				ld.active = &loopedLoRAHandleImpl{projs: []loopedLoRAProjDev{p}, byKey: map[loopedLoRAKey]*loopedLoRAProjDev{{layer: li, target: p.target}: &p}}
			case "disabled":
				r.kuda = kudaLooped{}
			case "no_weights":
				layer.mlpSconv = 0
			case "no_history":
				slot.postMLPConv = 0
			}
			var calls []uintptr
			r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args, extra unsafe.Pointer) int32 {
				calls = append(calls, fn)
				if fn == 2 || fn == 4 {
					if gx != 3 || bx != 128 || gy != 1 || gz != 1 || by != 1 || bz != 1 || stream != 11 || shared != 0 {
						t.Fatal("wrong launch geometry or stream")
					}
					params := unsafe.Slice((*unsafe.Pointer)(args), 9)
					for i, want := range []uint64{16, 32, 96, 112, 128, 64} {
						if *(*uint64)(params[i]) != want {
							t.Fatalf("argument %d", i)
						}
					}
					if *(*float32)(params[6]) != 1/float32(math.Sqrt(float64(tc.taps+1))) || *(*uint32)(params[7]) != 257 || *(*uint32)(params[8]) != 3 {
						t.Fatal("wrong scale or dimensions")
					}
				}
				if tc.name == "launch_error" {
					return 1
				}
				return 0
			}
			err := ld.finishLoopedExperts(1, layer, slot, 128)
			wantErr := tc.name == "no_history" || tc.name == "launch_error"
			if (err != nil) != wantErr || !slices.Equal(calls, tc.want) || r.stats.KudaExpertMix != (len(tc.want) == 1 && !wantErr) {
				t.Fatalf("calls %v status %t error %v", calls, r.stats.KudaExpertMix, err)
			}
		})
	}
}

type expertMixFixture struct {
	ld                                                *residentLoopedDevice
	layer                                             loopedLayerDev
	slot                                              loopedSlotDev
	n, count, taps                                    int
	partial, coef, w, history, residual, out, reduced uint64
	historySrc, outSrc                                []float32
}

func newExpertMixFixture(ld *residentLoopedDevice, n, count, taps int) (*expertMixFixture, error) {
	h := &expertMixFixture{ld: ld, n: n, count: count, taps: taps, historySrc: kudaValues(n*(taps-1)+1, 1), outSrc: kudaValues(n+1, 18)}
	data, weights := kudaValues(n*count, 7), kudaValues(count, 9)
	if count >= 2 {
		// (-1) + (1+2^-23)*(1-2^-23) differs from a rounded product.
		data[0], weights[0] = -1, 1
		data[n], weights[1] = 1+0x1p-23, 1-0x1p-23
		for j := 2; j < count; j++ {
			data[n*j] = 0
		}
	}
	for _, b := range []struct {
		ptr *uint64
		x   []float32
	}{
		{&h.partial, data}, {&h.coef, weights}, {&h.w, kudaValues(n*taps, 4)}, {&h.history, h.historySrc}, {&h.residual, kudaValues(n, 12)}, {&h.out, h.outSrc}, {&h.reduced, make([]float32, n)},
	} {
		ptr, err := ld.uploadF32Slice(b.x)
		if err != nil {
			return nil, err
		}
		*b.ptr = ptr
	}
	h.layer = loopedLayerDev{mlpSconv: h.w, convKernel: taps}
	h.slot = loopedSlotDev{postMLPConv: h.history}
	h.ld = &residentLoopedDevice{model: ld.model, hidden: n, topK: count, hNext: h.out}
	return h, nil
}
func (h *expertMixFixture) reset() error {
	if err := h.ld.uploadF32(h.history, h.historySrc); err != nil {
		return err
	}
	return h.ld.uploadF32(h.out, h.outSrc)
}
func (h *expertMixFixture) run(fuse bool) error {
	r := h.ld.model.r
	if fuse {
		return h.ld.finishLoopedExperts(0, &h.layer, &h.slot, h.residual)
	}
	if err := r.reduceExperts(h.count); err != nil {
		return err
	}
	return h.ld.launchSConvAdd(r.out, h.w, h.history, h.residual, 0, h.out, h.n, h.taps, false)
}
func (h *expertMixFixture) read() ([]float32, error) {
	y, err := h.ld.downloadF32(len(h.outSrc), h.out)
	if err != nil {
		return nil, err
	}
	hist, err := h.ld.downloadF32(len(h.historySrc), h.history)
	if err != nil {
		return nil, err
	}
	if y[h.n] != h.outSrc[h.n] || hist[len(hist)-1] != h.historySrc[len(hist)-1] {
		return nil, fmt.Errorf("overwrote guard")
	}
	if h.count >= 2 && hist[h.taps-2] != -0x1p-46 {
		return nil, fmt.Errorf("rounded product at channel 0: %g", hist[h.taps-2])
	}
	return append(y, hist...), nil
}
func (h *expertMixFixture) check(graph bool) error {
	r := h.ld.model.r
	var want []float32
	for _, fused := range []bool{false, true} {
		if err := h.reset(); err != nil {
			return err
		}
		run := func() error { return h.run(fused) }
		if graph {
			g := r.decodeGraphs
			if g == nil {
				return fmt.Errorf("no graphs")
			}
			exec, err := g.capture(r, run)
			if err != nil {
				return err
			}
			defer g.release(exec)
			run = func() error { return routedCUDAError("mix graph", g.launch(exec, g.stream)) }
		}
		for i := 0; i < h.taps; i++ {
			if err := run(); err != nil {
				return err
			}
			got, err := h.read()
			if err != nil {
				return err
			}
			if !fused {
				want = append(want, got...)
				continue
			}
			for j, v := range got {
				if math.Float32bits(v) != math.Float32bits(want[j]) {
					return fmt.Errorf("n=%d k=%d taps=%d graph=%t iter=%d at %d got=%x want=%x", h.n, h.count, h.taps, graph, i, j, math.Float32bits(v), math.Float32bits(want[j]))
				}
			}
			want = want[len(got):]
		}
	}
	return nil
}

// Supply independent, nonzero partial expert outputs. The small looped
// model fixture normally uses zero expert weights.
func withExpertMix(m *ResidentExperts, n, k, taps int, run func(*expertMixFixture) error) error {
	r := m.r
	return r.withContext(func() error {
		h, err := newExpertMixFixture(m.loopedDevice(), n, k, taps)
		if err != nil {
			return err
		}
		oldn, oldp, oldc, oldo := r.hidden, r.partial, r.coef, r.out
		defer func() { r.hidden, r.partial, r.coef, r.out = oldn, oldp, oldc, oldo }()
		r.hidden, r.partial, r.coef, r.out = n, h.partial, h.coef, h.reduced
		return run(h)
	})
}

func TestKudaCUDAExpertMix(t *testing.T) {
	t.Setenv("EOS_KUDA", "1")
	m := newLoopedTestVocab(t, "q4", 8, 1, 8)
	for _, taps := range []int{2, 4} {
		for _, shape := range [][2]int{{1, 1}, {3, 2}, {64, 3}, {127, 8}, {128, 16}, {129, 3}, {257, 32}, {3584, 8}} {
			err := withExpertMix(m, shape[0], shape[1], taps, func(h *expertMixFixture) error {
				if err := h.check(false); err != nil {
					return err
				}
				if m.r.decodeGraphs != nil {
					return h.check(true)
				}
				return nil
			})
			if err != nil {
				t.Fatalf("shape=%v taps=%d: %v", shape, taps, err)
			}
		}
	}
	if !m.r.Stats().KudaExpertMix {
		t.Fatal("expert mix did not run")
	}
}

func BenchmarkKudaCUDAExpertMix(b *testing.B) {
	for _, graph := range []bool{false, true} {
		for _, fused := range []bool{false, true} {
			b.Run(fmt.Sprintf("graph=%t/fused=%t", graph, fused), func(b *testing.B) {
				b.Setenv("EOS_KUDA", "1")
				m := newLoopedTestVocab(b, "q4", 8, 1, 8)
				if graph && m.r.decodeGraphs == nil {
					b.Skip("CUDA graphs unavailable")
				}
				err := withExpertMix(m, 3584, 8, 4, func(h *expertMixFixture) error {
					return timeKudaLaunch(b, h.ld, graph, h.out, func() error { return h.run(fused) })
				})
				if err != nil {
					b.Fatal(err)
				}
			})
		}
	}
}
