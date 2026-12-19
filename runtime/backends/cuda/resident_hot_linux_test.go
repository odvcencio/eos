//go:build linux && (amd64 || arm64)

package cuda

import (
	"context"
	"encoding/binary"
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
