//go:build linux && (amd64 || arm64)

package cuda

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"os"
	"slices"
	"strconv"
	"testing"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

func TestHotExpertSlots(t *testing.T) {
	for _, s := range []string{"-1", "1", "5", "3.5", "bad"} {
		if _, err := hotExpertSlots(s, 2, 4); err == nil {
			t.Errorf("accepted %q slots", s)
		}
	}
	for s, want := range map[string]int{"": 0, "0": 0, "2": 2, "4": 4} {
		if got, err := hotExpertSlots(s, 2, 4); err != nil || got != want {
			t.Errorf("%q: got %d, %v", s, got, err)
		}
	}
}

func TestHotExpertBudget(t *testing.T) {
	// Resident gate/up on layer 0, fully resident layer 1, both banks
	// spilled on layer 2. 2*8 bytes of tag overhead per uniform slot.
	m := &ResidentExperts{r: &RoutedQ4{topK: 2}, numExperts: 8,
		uvaBanks: [][2]bool{{false, true}, {}, {true, true}}, gateBytes: 128 << 10, downBytes: 64 << 10}
	const perSlot = (256 << 10) + 16
	const two = 40 + 2*perSlot
	for _, tc := range []struct {
		slots, mib string
		available  uint64
		want       int
	}{
		{"", "", two, 0}, {"0", "0", two, 0}, {"", "1", math.MaxUint64, 3}, {"0", "1", two, 2},
		{"", "10", math.MaxUint64, 8}, {"2", "0", two, 2}, {"3", "", two, -1},
		{"2", "1", two, -1}, {"", "-1", two, -1}, {"", "1.5", two, -1}, {"", "1", two - 1, -1},
		{"", "17592186044416", two, -1}, {"", "18446744073709551616", two, -1},
	} {
		h, err := m.hotExpertLayout(tc.available, tc.slots, tc.mib)
		got := 0
		if err != nil {
			got = -1
		} else if h != nil {
			got = int(h.slots)
			if h.layers[0].bytes != 64<<10 || h.layers[1].bytes != 0 || h.layers[2].bytes != 192<<10 {
				t.Fatal("wrong partial spill accounting")
			}
		}
		if got != tc.want {
			t.Errorf("%+v got %d, %v", tc, got, err)
		}
	}
	m.numExperts = 2048
	if h, err := m.hotExpertLayout(math.MaxUint64, "", "1000"); err != nil || h.slots != 1024 {
		t.Errorf("slot limit: %v, %v", h, err)
	}
	m.downBytes = 1 << 20
	if _, err := m.hotExpertLayout(math.MaxUint64, "", "1"); err == nil {
		t.Fatal("accepted budget below top-k")
	}
	m.downBytes = math.MaxInt32 - 15
	if _, err := m.hotExpertLayout(math.MaxUint64, "2", ""); err == nil {
		t.Fatal("accepted layer size overflow")
	}
}

func hotTestReader(packing backend.ExpertPacking, hidden, width, experts int) backend.ExpertBankReader {
	return func(layer int, down bool) ([]byte, error) {
		rows, cols := 2*width, hidden
		if down {
			rows, cols = hidden, width
		}
		stride := packing.MatrixBytes(rows, cols)
		codes := rows * cols / 2
		if packing == backend.ExpertTQ3 {
			codes = rows * cols * 3 / 8
		}
		data := make([]byte, experts*stride)
		rng := rand.New(rand.NewSource(int64(103*layer + rows)))
		for expert := range experts {
			page := data[expert*stride : (expert+1)*stride]
			_, _ = rng.Read(page[:codes])
			for i := codes; i < stride; i += 4 {
				binary.LittleEndian.PutUint32(page[i:], math.Float32bits(0.01+0.02*rng.Float32()))
			}
		}
		return data, nil
	}
}

func openHotTest(tb testing.TB, packing backend.ExpertPacking, hidden, width, top, experts, banks, slots int) *ResidentExperts {
	tb.Helper()
	return openHotTestSettings(tb, packing, hidden, width, top, experts, banks, strconv.Itoa(slots), "")
}

func openHotTestSettings(tb testing.TB, packing backend.ExpertPacking, hidden, width, top, experts, banks int, slots, mib string) *ResidentExperts {
	tb.Helper()
	tb.Setenv("EOS_CUDA_HOT_EXPERT_SLOTS", slots)
	tb.Setenv("EOS_CUDA_HOT_EXPERT_MIB", mib)
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	m, err := NewResidentExpertsWithUVABanks(context.Background(), 0, hidden, width, top, 1, experts, packing, spec, hotTestReader(packing, hidden, width, experts), 1, 0, banks)
	if err != nil {
		tb.Fatal(err)
	}
	tb.Cleanup(func() {
		if err := m.Close(); err != nil {
			tb.Error(err)
		}
	})
	return m
}

func TestCUDAHotExpertGraph(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("requires CUDA")
	}
	const top, experts = 2, 5
	for _, packing := range []backend.ExpertPacking{backend.ExpertQ4, backend.ExpertTQ3} {
		for _, banks := range []int{1, 2} {
			t.Run(string(packing)+"/banks"+strconv.Itoa(banks), func(t *testing.T) {
				hidden, width := 256, 128
				slots, mib := strconv.Itoa(top), ""
				if packing == backend.ExpertQ4 && banks == 1 {
					// 1 MiB fits exactly two 442368-byte down projections plus metadata.
					hidden, width = 1024, 768
					slots, mib = "", "1"
				}
				control := openHotTest(t, packing, hidden, width, top, experts, 0, 0)
				m := openHotTestSettings(t, packing, hidden, width, top, experts, banks, slots, mib)
				if err := m.EnableRoutedDecodeGraph(); err != nil {
					t.Fatal(err)
				}
				r := m.r
				var exec uintptr
				if err := r.withContext(func() error {
					var err error
					exec, err = r.decodeGraphs.capture(r, func() error {
						if err := m.enqueueRouted(0, r.x, top); err != nil {
							return err
						}
						return r.reduceExperts(top)
					})
					return err
				}); err != nil {
					t.Fatal(err)
				}
				got, want, x := make([]float32, hidden), make([]float32, hidden), make([]float32, hidden)
				page := uint64(m.downBytes)
				if banks == 2 {
					page += uint64(m.gateBytes)
				}
				// The first route on step 2 misses, but the later hit must survive.
				for i, step := range []struct {
					a, b         int
					hits, misses uint64
				}{
					{0, 1, 0, 2}, {1, 0, 2, 2}, {2, 0, 3, 3}, {3, 3, 4, 4}, {3, 0, 5, 5}, {4, 1, 5, 7},
				} {
					for k := range x {
						x[k] = float32((k+i)%17-8) / 17
						m.inputWords[k] = math.Float32bits(x[k])
					}
					routes := []backend.ExpertRoute{{Expert: step.a, Weight: .7}, {Expert: step.b, Weight: .3}}
					for k, v := range routes {
						m.inputWords[hidden+k] = math.Float32bits(v.Weight)
						m.inputWords[hidden+top+k] = uint32(v.Expert)
					}
					if err := control.ForwardResident(0, want, x, routes); err != nil {
						t.Fatal(err)
					}
					if err := r.withContext(func() error {
						if err := routedCUDAError("upload hot routes", r.d.upload(r.x, unsafe.Pointer(&m.inputWords[0]), uintptr(len(m.inputWords)*4))); err != nil {
							return err
						}
						if err := routedCUDAError("launch hot graph", r.decodeGraphs.launch(exec, r.decodeGraphs.stream)); err != nil {
							return err
						}
						return r.readExpertOutput(got, top)
					}); err != nil {
						t.Fatal(err)
					}
					if !slices.Equal(got, want) {
						t.Fatalf("step %d: hot graph output differs from resident", i)
					}
					s := m.Stats()
					if s.CacheHits != step.hits || s.CacheMisses != step.misses || s.CacheEvictions != step.misses-top || s.ExpertBytesUploaded != page*step.misses || s.CacheBytes != page*top {
						t.Fatalf("step %d: hits=%d misses=%d evictions=%d bytes=%d", i, s.CacheHits, s.CacheMisses, s.CacheEvictions, s.ExpertBytesUploaded)
					}
				}
			})
		}
	}
}

// Check the graph's stream dependencies even on hosts without a device.
func TestKudaHotExpertDispatch(t *testing.T) {
	const rows, cols, count = 2048, 512, 8
	const (
		cudaPlan uintptr = iota + 1
		cudaFill
		cudaProject
		kudaPlan
		kudaFill
		kudaProject
		waitForBank
	)
	for _, tc := range []struct {
		name    string
		slots   int32
		enabled bool
		step    int
		order   []uintptr
	}{
		{"one warp", 32, true, cols, []uintptr{kudaPlan, kudaFill, waitForBank, kudaProject}},
		{"large cache", 33, true, cols, []uintptr{cudaPlan, kudaFill, waitForBank, kudaProject}},
		{"unsupported stride", 32, true, cols + 1, []uintptr{kudaPlan, kudaFill, cudaProject, waitForBank, cudaProject}},
		{"disabled", 32, false, cols, []uintptr{cudaPlan, cudaFill, cudaProject, waitForBank, cudaProject}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := &RoutedQ4{topK: count, launchStream: 16}
			r.kuda.standalone = tc.enabled
			m := &ResidentExperts{r: r, ids: 64, centroids: 128, tq3: 2, numExperts: 256,
				downBytes: tq3CompactBytes(rows, cols), banks: [][2]uint64{{0, 256}}}
			h := &hotExperts{plan: cudaPlan, fill: cudaFill, matvec: cudaProject,
				kudaPlan: kudaPlan, kudaFill: kudaFill, kudaCached: kudaProject, slots: tc.slots,
				stream: 17, start: 18, done: [2]uintptr{0, 19}, routes: 512, layers: []hotExpertLayer{{banks: [2]uint64{0, 1024}}}}
			var got []uintptr
			h.driver = &routedDecodeGraphs{
				recordEvent: func(event, stream uintptr) int32 { return 0 },
				waitEvent: func(stream, event uintptr, flags uint32) int32 {
					if stream == 16 && event == 19 {
						got = append(got, waitForBank)
					} else if stream != 17 || event != 18 {
						t.Fatalf("unexpected wait %d on %d", stream, event)
					}
					return 0
				},
			}
			r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args, extra unsafe.Pointer) int32 {
				got = append(got, fn)
				if (fn == cudaFill || fn == kudaFill) != (stream == 17) || (fn == kudaPlan && bx != 32) {
					t.Fatalf("kernel %d stream %d threads %d", fn, stream, bx)
				}
				if fn == kudaProject {
					a := unsafe.Slice((*unsafe.Pointer)(args), 11)
					if *(*uint64)(a[3]) != h.routes || *(*uint32)(a[10]) != uint32(tc.slots) {
						t.Fatal("expected slot IDs and cache capacity")
					}
				}
				return 0
			}
			if err := h.planAndFill(m, 0, count); err != nil {
				t.Fatal(err)
			}
			if err := h.multiply(m, 0, 1, 32, 96, rows, cols, m.downBytes, tc.step, count); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got, tc.order) || r.launchStream != 16 {
				t.Fatalf("got %v on stream %d, want %v on 16", got, r.launchStream, tc.order)
			}
			if r.stats.KudaHotPlan != slices.Contains(got, kudaPlan) || r.stats.KudaHotFill != slices.Contains(got, kudaFill) || r.stats.KudaTQ3Cached != slices.Contains(got, kudaProject) {
				t.Fatal("cache counters disagree with launches")
			}
		})
	}
}

// Only projected rows read directly from host memory benefit from the
// wide tile. A cached bank must still wait for its fill before use.
func TestKudaQ4MappedCUDA(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("requires CUDA")
	}
	const top, experts = 2, 3
	for _, tc := range []struct {
		name                        string
		hidden, width, banks, slots int
		mapped                      bool
	}{
		{"gate", 2048, 512, 2, 0, true},
		{"down", 256, 4096, 1, 0, true},
		{"narrow", 2048, 512, 1, 0, false},
		{"partial tile", 2304, 512, 2, 0, false},
		{"cached", 2048, 512, 2, 2, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("EOS_KUDA", "0")
			control := openHotTest(t, backend.ExpertQ4, tc.hidden, tc.width, top, experts, tc.banks, tc.slots)
			t.Setenv("EOS_KUDA", "all")
			m := openHotTest(t, backend.ExpertQ4, tc.hidden, tc.width, top, experts, tc.banks, tc.slots)
			if m.r.smMajor*10+m.r.smMinor < 75 {
				t.Skip("requires SM75")
			}
			want, got := make([]float32, tc.hidden), make([]float32, tc.hidden)
			for i := range 3 {
				routes := []backend.ExpertRoute{{Expert: i, Weight: 0.7}, {Expert: (i + 2) % experts, Weight: 0.3}}
				x := kudaValues(tc.hidden, 19+i)
				if err := control.ForwardResident(0, want, x, routes); err != nil {
					t.Fatal(err)
				}
				if err := m.ForwardResident(0, got, x, routes); err != nil {
					t.Fatal(err)
				}
				for j, v := range got {
					if !isFiniteKudaExpert(v) || math.Float32bits(v) != math.Float32bits(want[j]) {
						t.Fatalf("step %d output %d: got %g want %g", i, j, v, want[j])
					}
				}
			}
			stats := m.r.stats
			if !stats.KudaExpertGate || !stats.KudaExpertDown || stats.KudaQ4Mapped != tc.mapped || stats.KudaQ4Cached != (tc.slots > 0) {
				t.Fatalf("unexpected Q4 dispatch: %+v", stats)
			}
		})
	}
}

// Check both the bank wait and the actual kernel ABI without a GPU.
func TestKudaQ4RoutedDispatch(t *testing.T) {
	const width, hidden, count = 192, 320, 3
	const gate, down, ids, slots = uint64(4096), uint64(8192), uint64(96), uint64(160)
	for _, tc := range []struct {
		name                            string
		cached, keepGate, softcap, fail bool
		want                            []string
	}{
		{"direct", false, false, false, false, []string{"fused", "down"}},
		{"down cache", true, false, false, false, []string{"fused", "wait", "cached"}},
		{"backward", true, true, false, false, []string{"raw", "activate", "wait", "cached"}},
		{"softcap", true, false, true, false, []string{"raw", "cap", "wait", "cached"}},
		{"wait failure", true, false, false, true, []string{"fused", "wait"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := &RoutedQ4{hidden: hidden, width: width, topK: count, gateOut: 256, activated: 512, partial: 768, launchStream: 7, swiglu: 1, softcapSwiglu: 2}
			r.kuda.standalone = true
			if tc.softcap {
				r.upSoftcap = 1
			}
			m := &ResidentExperts{r: r, kudaQ4: 3, ids: ids, numExperts: 17, gateBytes: backend.Q4PageMatrixBytes(2*width, hidden), downBytes: backend.Q4PageMatrixBytes(hidden, width)}
			var calls []string
			var h *hotExperts
			if tc.cached {
				h = &hotExperts{slots: 8, routes: slots, layers: []hotExpertLayer{{banks: [2]uint64{0, 16384}}}, done: [2]uintptr{10, 11}, driver: &routedDecodeGraphs{}}
				h.driver.waitEvent = func(stream, event uintptr, flags uint32) int32 {
					if stream != 7 || event != 11 || flags != 0 {
						t.Fatal("wrong stream dependency")
					}
					calls = append(calls, "wait")
					if tc.fail {
						return 1
					}
					return 0
				}
			}
			r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args, extra unsafe.Pointer) int32 {
				if fn == 1 || fn == 2 {
					calls = append(calls, []string{"", "activate", "cap"}[fn])
					return 0
				}
				a := unsafe.Slice((*unsafe.Pointer)(args), 10)
				code := *(*uint32)(a[9])
				var label string
				ptrs := [4]uint64{gate, 32, r.activated, ids}
				dims := [6]uint32{2 * width, hidden, uint32(m.gateBytes), 0, 17, 2}
				if len(calls) == 0 {
					label = "fused"
					if tc.keepGate || tc.softcap {
						label = "raw"
						ptrs[2] = r.gateOut
						dims[5] = 0
					}
				} else {
					label = "down"
					ptrs = [4]uint64{down, r.activated, r.partial, ids}
					dims = [6]uint32{hidden, width, uint32(m.downBytes), width, 17, 0}
					if tc.cached {
						label = "cached"
						ptrs[0], ptrs[3] = 16384, slots
						dims[4], dims[5] = 8, 1
					}
				}
				if fn != 3 || stream != 7 || gx != (dims[0]+7)/8 || gy != count || bx != 128 || code != dims[5] {
					t.Fatalf("wrong launch for %s", label)
				}
				for i, v := range ptrs {
					if *(*uint64)(a[i]) != v {
						t.Fatalf("%s pointer %d", label, i)
					}
				}
				for i, v := range dims {
					if *(*uint32)(a[4+i]) != v {
						t.Fatalf("%s dimension %d", label, i)
					}
				}
				calls = append(calls, label)
				return 0
			}
			submit := func(x uint64) (bool, error) {
				return m.enqueueKudaQ4([2]uint64{gate, down}, x, count, h, 0, tc.keepGate)
			}
			if ok, err := submit(36); ok || err != nil || len(calls) != 0 {
				t.Fatal("unaligned input launched")
			}
			m.downBytes++
			if ok, err := submit(32); ok || err != nil || len(calls) != 0 {
				t.Fatal("bad down pitch launched gate")
			}
			m.downBytes--
			if ok, err := submit(32); !ok || (err != nil) != tc.fail || !slices.Equal(calls, tc.want) {
				t.Fatalf("got %v, err %v", calls, err)
			}
			if r.stats.KudaQ4Cached != (tc.cached && !tc.fail) || r.stats.KudaExpertGate != (!tc.keepGate && !tc.softcap) || r.stats.KudaExpertDown == tc.fail {
				t.Fatal("unexpected flags")
			}
		})
	}
}

// A cache hit later in the route list must survive an earlier miss. Replay
// one graph across repeated requests, duplicates, evictions and cold pages.
// Compare tag and age order as well as final values with the CUDA planner.
func TestKudaHotExpertCacheCUDA(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("requires CUDA")
	}
	const hidden, width, top, experts = 512, 256, 8, 43
	for _, tc := range []struct {
		packing      backend.ExpertPacking
		slots, banks int
	}{
		{backend.ExpertTQ3, 8, 1}, {backend.ExpertTQ3, 15, 2}, {backend.ExpertTQ3, 32, 1}, {backend.ExpertTQ3, 33, 2},
		{backend.ExpertQ4, 8, 1}, {backend.ExpertQ4, 15, 2}, {backend.ExpertQ4, 32, 1}, {backend.ExpertQ4, 33, 2},
	} {
		t.Run(fmt.Sprintf("%s/slots%d/banks%d", tc.packing, tc.slots, tc.banks), func(t *testing.T) {
			t.Setenv("EOS_KUDA", "0")
			control := openHotTest(t, tc.packing, hidden, width, top, experts, tc.banks, tc.slots)
			t.Setenv("EOS_KUDA", "all")
			m := openHotTest(t, tc.packing, hidden, width, top, experts, tc.banks, tc.slots)
			r := m.r
			if r.smMajor*10+r.smMinor < 75 {
				t.Skip("requires SM75")
			}
			if err := m.EnableRoutedDecodeGraph(); err != nil {
				t.Fatal(err)
			}
			var exec uintptr
			if err := r.withContext(func() error {
				var err error
				exec, err = r.decodeGraphs.capture(r, func() error {
					if err := m.enqueueRouted(0, r.x, top); err != nil {
						return err
					}
					return r.reduceExperts(top)
				})
				return err
			}); err != nil {
				t.Fatal(err)
			}
			snapshot := func(model *ResidentExperts) []uint32 {
				data := make([]uint32, top+2*tc.slots)
				driver := model.r
				if err := driver.withContext(func() error {
					return routedCUDAError("download routes, tags and ages", driver.d.download(unsafe.Pointer(&data[0]), driver.hot.routes, uintptr(len(data)*4)))
				}); err != nil {
					t.Fatal(err)
				}
				return data
			}
			var routes [top]backend.ExpertRoute
			got, want := make([]float32, hidden), make([]float32, hidden)
			rng := rand.New(rand.NewSource(17))
			for step := range 24 {
				x := kudaValues(hidden, 17+step)
				for i, v := range x {
					m.inputWords[i] = math.Float32bits(v)
				}
				for i := range routes {
					id := rng.Intn(experts)
					switch step {
					case 0, 1:
						id = i
					case 2:
						id = []int{11, 11, 4, 5, 1, 27, 3, 7}[i]
					}
					routes[i] = backend.ExpertRoute{Expert: id, Weight: float32(i+1) / 36}
					m.inputWords[hidden+i] = math.Float32bits(routes[i].Weight)
					m.inputWords[hidden+top+i] = uint32(id)
				}
				if err := control.ForwardResident(0, want, x, routes[:]); err != nil {
					t.Fatal(err)
				}
				if err := r.withContext(func() error {
					if err := routedCUDAError("upload test inputs", r.d.upload(r.x, unsafe.Pointer(&m.inputWords[0]), uintptr(4*len(m.inputWords)))); err != nil {
						return err
					}
					if err := routedCUDAError("replay cached decode", r.decodeGraphs.launch(exec, r.decodeGraphs.stream)); err != nil {
						return err
					}
					return r.readExpertOutput(got, top)
				}); err != nil {
					t.Fatal(err)
				}
				for i, v := range got {
					if math.Float32bits(v) != math.Float32bits(want[i]) || math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
						t.Fatalf("step %d output %d: got %g want %g", step, i, v, want[i])
					}
				}
				if !slices.Equal(snapshot(m), snapshot(control)) {
					t.Fatalf("step %d cache state differs", step)
				}
				a, b := m.Stats(), control.Stats()
				if a.CacheHits != b.CacheHits || a.CacheMisses != b.CacheMisses || a.CacheEvictions != b.CacheEvictions || a.ExpertBytesUploaded != b.ExpertBytesUploaded {
					t.Fatalf("step %d cache counters differ", step)
				}
				if a.KudaHotPlan != (tc.slots <= 32) || !a.KudaHotFill ||
					a.KudaQ4Cached != (tc.packing == backend.ExpertQ4) || a.KudaTQ3Cached != (tc.packing == backend.ExpertTQ3) ||
					b.KudaHotPlan || b.KudaHotFill || b.KudaTQ3Cached || b.KudaQ4Cached {
					t.Fatal("unexpected cache dispatch")
				}
			}
		})
	}
}

// Compare fixed-route reuse and a changing working set, including synchronization
// and host transfer of the input/answer. This measures one routed layer.
func BenchmarkCUDAHotExperts(b *testing.B) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		b.Skip("requires CUDA")
	}
	const hidden, width, top, experts = 2048, 768, 8, 32
	for _, moving := range []int{0, 2, 8} {
		for _, slots := range []int{0, 16, 16, 0} {
			b.Run("rotate"+strconv.Itoa(moving)+"/slots"+strconv.Itoa(slots), func(b *testing.B) {
				m := openHotTest(b, backend.ExpertTQ3, hidden, width, top, experts, 2, slots)
				x, y := make([]float32, hidden), make([]float32, hidden)
				for i := range x {
					x[i] = float32(i%31-15) / 31
				}
				routes := make([]backend.ExpertRoute, top)
				for i := range routes {
					routes[i] = backend.ExpertRoute{Expert: i, Weight: 1.0 / top}
				}
				if err := m.ForwardResident(0, y, x, routes); err != nil {
					b.Fatal(err)
				}
				b.ResetTimer()
				for i := range b.N {
					for j := range routes {
						routes[j].Expert = (j + (i+1)*moving) % experts
					}
					if err := m.ForwardResident(0, y, x, routes); err != nil {
						b.Fatal(err)
					}
				}
				b.StopTimer()
				if slots != 0 {
					s := m.Stats()
					b.ReportMetric(float64(s.CacheHits)/float64(top*b.N), "hit/route")
					b.ReportMetric(float64(s.ExpertBytesUploaded-uint64(top*(m.gateBytes+m.downBytes)))/float64(b.N), "fill-B/op")
				}
			})
		}
	}
}
