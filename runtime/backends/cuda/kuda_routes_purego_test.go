//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

func TestKudaRouterModule(t *testing.T) {
	r := &RoutedQ4{}
	if err := r.loadKudaRoutes(128, 8); err != nil {
		t.Fatal(err)
	}
	r.kuda.enabled = true
	for _, shape := range [][2]int{{31, 2}, {257, 8}, {128, 33}, {64, 0}} {
		if err := r.loadKudaRoutes(shape[0], shape[1]); err != nil {
			t.Fatal(err)
		}
	}
	r.kuda.standalone = true
	if err := r.loadKudaRoutes(4, 5); err != nil {
		t.Fatal(err)
	}
	loads, unloads := 0, 0
	var code string
	r.d.load = func(module *uintptr, src string) int32 { loads++; *module = 83; code = src; return 0 }
	r.d.function = func(dst *uintptr, mod uintptr, name string) int32 {
		if mod != 83 || !strings.Contains(code, ".visible .entry "+name+"(") {
			t.Fatalf("missing entry %s", name)
		}
		if loads == 1 && name == "eos_route_softmax" {
			return 500
		}
		*dst = map[string]uintptr{"eos_route_sigmoid": 11, "eos_route_softmax": 12}[name]
		return 0
	}
	r.d.unload = func(mod uintptr) int32 {
		if mod != 83 {
			t.Fatal("wrong module")
		}
		unloads++
		return 0
	}
	if err := r.loadKudaRoutes(4, 2); err == nil || r.routes != (kudaRoutes{}) || unloads != 1 {
		t.Fatalf("partial module leaked %+v, %v", r.routes, err)
	}
	r.kuda.standalone = false
	for range 2 {
		if err := r.loadKudaRoutes(32, 2); err != nil {
			t.Fatal(err)
		}
	}
	if loads != 2 || r.routes != (kudaRoutes{83, 11, 12}) {
		t.Fatalf("got %+v after %d loads", r.routes, loads)
	}
}

func TestKudaRouterDispatch(t *testing.T) {
	for _, tc := range []struct {
		n, k       int
		mode       string
		soft, fail bool
		fn         uintptr
	}{
		{128, 8, "0", false, false, 7}, {31, 2, "1", false, false, 7},
		{32, 1, "1", true, false, 12}, {128, 8, "1", false, false, 11},
		{256, 32, "1", true, false, 12}, {257, 32, "all", false, false, 7},
		{3, 2, "all", false, false, 11}, {128, 8, "1", true, true, 12},
	} {
		r := &RoutedQ4{launchStream: 19, coef: 64, routes: kudaRoutes{83, 11, 12}}
		r.kuda.enabled = tc.mode != "0"
		r.kuda.standalone = tc.mode == "all"
		ld := &residentLoopedDevice{model: &ResidentExperts{r: r, ids: 128}, kBiasedTopK: 7, numExperts: tc.n, topK: tc.k, routeScale: 1.125, isSoftmax: tc.soft}
		var calls int
		r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args, extra unsafe.Pointer) int32 {
			calls++
			if fn != tc.fn || gx != 1 || gy != 1 || gz != 1 || by != 1 || bz != 1 || stream != 19 {
				t.Fatalf("bad launch for %+v, fn %d", tc, fn)
			}
			if fn == 7 {
				if bx != 128 || shared != uint32(2*tc.n+32)*4 {
					t.Fatal("native launch changed")
				}
				return 0
			}
			if bx != 32 || shared != 0 {
				t.Fatalf("bad warp for %+v", tc)
			}
			a := unsafe.Slice((*unsafe.Pointer)(args), 7)
			for i, v := range []uint64{1024, 2048, 128, 64} {
				if *(*uint64)(a[i]) != v {
					t.Fatalf("arg %d for %+v", i, tc)
				}
			}
			if *(*float32)(a[4]) != ld.routeScale || int(*(*uint32)(a[5])) != tc.n || int(*(*uint32)(a[6])) != tc.k {
				t.Fatalf("bad scale or counts for %+v", tc)
			}
			if tc.fail {
				return 1
			}
			return 0
		}
		if err := ld.launchBiasedTopK(1024, 2048); calls != 1 || (err != nil) != tc.fail || r.stats.KudaRouter != (tc.fn != 7 && !tc.fail) {
			t.Fatalf("%+v calls %d submitted=%t err %v", tc, calls, r.stats.KudaRouter, err)
		}
	}
}

func kudaRouterFixture(t testing.TB, n, k int) *residentLoopedDevice {
	t.Helper()
	const hidden = 64
	m := kudaExpertFixture(t, hidden, 64, k, n, "1")
	norm := make([]float32, hidden)
	for i := range norm {
		norm[i] = 1
	}
	if err := m.InitLoopedDevice(backend.LoopedModelDeviceConfig{
		Hidden: hidden, NumLayers: 1, NumExperts: n, TopK: k, MaxContextLen: 8, VocabRows: 32,
		RMSNormEps: 1e-6, RouteScale: 1.337, ScoringFunc: "sigmoid", KVFormat: "q4",
		EmbedNorm: norm, FinalNorm: norm, OutputQuery: norm,
	}); err != nil {
		t.Fatal(err)
	}
	if m.r.routes.module == 0 || m.r.decodeGraphs == nil {
		t.Fatal("missing router or graph support")
	}
	ld := m.loopedDevice()
	m.r.mu.Lock()
	err := m.r.withContext(ld.ensureScratchLocked)
	m.r.mu.Unlock()
	if err != nil {
		t.Fatal(err)
	}
	return ld
}

// Capture once per launch layout. Vary the device inputs after capture
// and compare both paths to a fresh serial CUDA scan for each vector.
func TestKudaCUDARouter(t *testing.T) {
	for _, shape := range [][2]int{{32, 1}, {65, 8}, {128, 8}, {255, 32}, {256, 32}} {
		n, k := shape[0], shape[1]
		t.Run(fmt.Sprintf("n%d-k%d", n, k), func(t *testing.T) {
			ld := kudaRouterFixture(t, n, k)
			r := ld.model.r
			r.mu.Lock()
			defer r.mu.Unlock()
			if err := r.withContext(func() error {
				bias, err := ld.allocFloats(n)
				if err != nil {
					return err
				}
				for _, soft := range []bool{false, true} {
					ld.isSoftmax = soft
					for _, ptr := range []uint64{0, bias} {
						if err := checkKudaRouter(ld, ptr); err != nil {
							return fmt.Errorf("softmax=%t bias=%t: %w", soft, ptr != 0, err)
						}
					}
				}
				return nil
			}); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func checkKudaRouter(ld *residentLoopedDevice, bias uint64) error {
	r := ld.model.r
	graph := r.decodeGraphs
	launch := func() error { return ld.launchBiasedTopK(ld.routerBuf, bias) }
	r.stats.KudaRouter = false
	ex, err := graph.capture(r, launch)
	if err != nil {
		return err
	}
	defer graph.release(ex)
	if !r.stats.KudaRouter {
		return fmt.Errorf("captured the native path")
	}
	x, offset := make([]float32, ld.numExperts), make([]float32, ld.numExperts)
	for trial := range 10 {
		for i := range x {
			x[i] = float32((i*7+trial*11)%31-15) / 3
			offset[i] = float32((i*13+trial*3)%23-11) / 8
			switch trial {
			case 0:
				x[i], offset[i] = 0, 0
			case 1:
				x[i] = float32(i / 32)
				offset[i] = 0
			case 2:
				if i%7 == 0 {
					x[i] = float32(math.NaN())
				}
			case 3:
				if i%5 == 2 {
					offset[i] = float32(math.NaN())
				}
			case 4:
				x[i] = float32(math.Inf(-1))
			case 5:
				x[i] = float32(i - 111)
				offset[i] = 0
			case 6:
				x[i] = float32(i%13) * 1e-7
				offset[i] = -0.5
			case 7:
				if i == len(x)-1 {
					x[i] = float32(math.Inf(1))
				}
			case 8:
				if i < 32 {
					offset[i] = float32(math.Inf(-1))
				}
			}
		}
		if err := ld.uploadF32(ld.routerBuf, x); err != nil {
			return err
		}
		if bias != 0 {
			if err := ld.uploadF32(bias, offset); err != nil {
				return err
			}
		}
		var wantIDs []uint32
		var wantWeights []float32
		for mode := range 3 {
			for _, dst := range []uint64{ld.model.ids, r.coef} {
				if err := routedCUDAError("poison router output", r.d.memset32(dst, 0xdeadbeef, uintptr(ld.topK))); err != nil {
					return err
				}
			}
			if mode == 2 {
				if err := routedCUDAError("replay router", graph.launch(ex, graph.stream)); err != nil {
					return err
				}
				if err := routedCUDAError("wait for router", r.d.streamSync(graph.stream)); err != nil {
					return err
				}
			} else {
				r.stats.KudaRouter = false
				r.kuda.enabled = mode == 1
				err := launch()
				r.kuda.enabled = true
				if err != nil {
					return err
				}
				if r.stats.KudaRouter != (mode == 1) {
					return fmt.Errorf("unexpected dispatch for mode %d", mode)
				}
			}
			ids := make([]uint32, ld.topK)
			if err := routedCUDAError("read router IDs", r.d.download(unsafe.Pointer(&ids[0]), ld.model.ids, uintptr(ld.topK*4))); err != nil {
				return err
			}
			w, err := ld.downloadF32(ld.topK, r.coef)
			if err != nil {
				return err
			}
			if mode == 0 {
				wantIDs, wantWeights = ids, w
				continue
			}
			if !slices.Equal(ids, wantIDs) {
				return fmt.Errorf("trial %d mode %d: IDs %v want %v", trial, mode, ids, wantIDs)
			}
			for i, v := range w {
				want := wantWeights[i]
				if math.Float32bits(v) != math.Float32bits(want) && !(math.IsNaN(float64(v)) && math.IsNaN(float64(want))) {
					return fmt.Errorf("trial %d mode %d: weight[%d] %g want %g", trial, mode, i, v, want)
				}
			}
		}
	}
	return nil
}

func BenchmarkKudaCUDARouter(b *testing.B) {
	ld := kudaRouterFixture(b, 128, 8)
	r := ld.model.r
	var bias uint64
	r.mu.Lock()
	err := r.withContext(func() error {
		var err error
		bias, err = ld.uploadF32Slice(kudaValues(ld.numExperts, 7))
		return err
	})
	r.mu.Unlock()
	if err != nil {
		b.Fatal(err)
	}
	for _, soft := range []bool{false, true} {
		for _, graph := range []bool{false, true} {
			for _, enabled := range []bool{false, true} {
				b.Run(fmt.Sprintf("softmax=%t/graph=%t/kuda=%t", soft, graph, enabled), func(b *testing.B) {
					r.mu.Lock()
					defer r.mu.Unlock()
					ld.isSoftmax = soft
					r.kuda.enabled = enabled
					if err := r.withContext(func() error {
						if err := ld.uploadF32(ld.routerBuf, kudaValues(ld.numExperts, 13)); err != nil {
							return err
						}

						r.stats.KudaRouter = false
						launch := func() error { return ld.launchBiasedTopK(ld.routerBuf, bias) }
						if err := timeKudaLaunch(b, ld, graph, r.coef, launch); err != nil {
							return err
						}
						if r.stats.KudaRouter != enabled {
							return fmt.Errorf("unexpected router dispatch")
						}
						return nil
					}); err != nil {
						b.Fatal(err)
					}
				})
			}
		}
	}
}
