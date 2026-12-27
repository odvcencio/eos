//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"os"
	"slices"
	"testing"
	"unsafe"
)

func TestKudaAdvanceDispatch(t *testing.T) {
	r := &RoutedQ4{launchStream: 27, kuda: kudaLooped{advance: 7}}
	ld := &residentLoopedDevice{model: &ResidentExperts{r: r}, hasDevCounters: true, posDev: 32, embedBuf: 96, kIncSlotVisit: 8, slots: []loopedSlotDev{{visitDev: 64}}}
	var writes []uint64
	var fail bool
	r.d.upload = func(dst uint64, p unsafe.Pointer, n uintptr) int32 {
		writes = append(writes, dst)
		return 0
	}
	var launched []uintptr
	r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args, extra unsafe.Pointer) int32 {
		if gx != 1 || gy != 1 || gz != 1 || bx != 1 || by != 1 || bz != 1 || shared != 0 || stream != 27 {
			t.Fatal("unexpected counter launch")
		}
		if got := *(*uint64)(*(*unsafe.Pointer)(args)); got != 32 {
			t.Fatalf("counter address %d", got)
		}
		if fn == 7 && *(*uint32)(unsafe.Slice((*unsafe.Pointer)(args), 2)[1]) != 1 {
			t.Fatal("unexpected count")
		}
		launched = append(launched, fn)
		if fail {
			return 719
		}
		return 0
	}
	sync := func(want ...uint64) {
		t.Helper()
		writes = nil
		if err := ld.syncLoopedDevCountersLocked([]float32{0, 1}); err != nil || !slices.Equal(writes, want) {
			t.Fatalf("writes %v want %v, err %v", writes, want, err)
		}
	}
	sync(96)
	fail = true
	if err := ld.incrementLoopedCounter(32); err == nil || r.stats.KudaAdvance || !ld.countersDirty {
		t.Fatal("failed counter update marked complete")
	}
	fail = false
	sync(32, 64, 96)
	if err := ld.incrementLoopedCounter(32); err != nil || !r.stats.KudaAdvance {
		t.Fatalf("advance: %v", err)
	}
	ld.advanceHostCountersLocked(1, 0)
	if ld.countersDirty || ld.pos != 1 {
		t.Fatal("host mirror out of sync")
	}
	sync(96)
	ld.advanceHostCountersLocked(1, 0)
	r.kuda.advance = 0
	sync(32, 96)
	if err := ld.incrementLoopedCounter(32); err != nil || !slices.Equal(launched, []uintptr{7, 7, 8}) {
		t.Fatalf("legacy launches %v, err %v", launched, err)
	}
}

func TestKudaCUDAAdvance(t *testing.T) {
	t.Setenv("EOS_KUDA", "1")
	for _, format := range []string{"fp32", "q4"} {
		t.Run(format, func(t *testing.T) {
			m := newLoopedTestVocab(t, format, 19, 2, 128)
			ld, r := m.loopedDevice(), m.r
			if !ld.kudaAdvancesPosition() {
				t.Fatal("missing device counters")
			}
			// Count the four-byte transfers instead of inferring them from timing.
			uploads := 0
			upload := r.d.upload
			r.d.upload = func(dst uint64, p unsafe.Pointer, n uintptr) int32 {
				if dst == ld.posDev {
					uploads++
				}
				return upload(dst, p, n)
			}
			defer func() { r.d.upload = upload }()
			check := func(want int, err error) {
				t.Helper()
				if err != nil {
					t.Fatal(err)
				}
				if ld.countersDirty || ld.pos != want {
					t.Fatalf("dirty=%t host position=%d, want %d", ld.countersDirty, ld.pos, want)
				}
				if err := r.withContext(func() error {
					var pos int32
					if err := routedCUDAError("download position", r.d.download(unsafe.Pointer(&pos), ld.posDev, 4)); err != nil {
						return err
					}
					if int(pos) != want {
						return fmt.Errorf("device position %d, want %d", pos, want)
					}
					return nil
				}); err != nil {
					t.Fatal(err)
				}
				checkLoopedDevicePositions(t, m)
			}
			rows := make([][]float32, 21)
			for i := range rows {
				rows[i] = kudaValues(64, 11+i)
			}
			// Single-token and batched prefill use the same body graph.
			check(1, m.PrefillLoopedTokenGPU(rows[0], 2))
			key := loopedGraphKey{mode: 0, maxPass: 2}
			first := ld.graphs[key]
			check(20, m.PrefillLoopedTokensGPU(rows[1:20], 2))
			batch := ld.graphs[key]
			check(21, m.PrefillLoopedTokenGPU(rows[20], 2))
			if r.decodeGraphs != nil && os.Getenv("EOS_LOOPED_NO_GRAPH") != "1" {
				if first == 0 || first != batch || ld.graphs[key] != first || ld.captureFailed || ld.prefillCap < 19 {
					t.Fatalf("prefill graphs %d/%d/%d, captured=%t, staging rows=%d", first, batch, ld.graphs[key], !ld.captureFailed, ld.prefillCap)
				}
			} else if first != 0 || batch != 0 || ld.graphs[key] != 0 || ld.prefillCap != 0 {
				t.Fatal("unexpected prefill graph or staging buffer with replay unavailable")
			}
			restore, err := m.CheckpointLoopedStateGPU(3)
			if err != nil {
				t.Fatal(err)
			}
			_, err = m.DecodeGreedyLoopedTokenGPU(rows[0], 2)
			check(22, err)
			_, err = m.DecodeTopKLoopedTokenGPU(rows[1], 1)
			check(23, err)
			_, err = m.ForwardLoopedTokenGPU(rows[2], true, make([]float32, 128), 2)
			check(24, err)
			check(21, restore())
			if _, err = m.ForwardLoopedTokenTraceGPU(rows[3], true, make([]float32, 128), 2, 0, true); err != nil {
				t.Fatal(err)
			}
			if !ld.countersDirty {
				t.Fatal("trace did not invalidate counters")
			}
			_, err = m.DecodeGreedyLoopedTokenGPU(rows[4], 2)
			check(23, err)
			_, err = m.DecodeGreedyLoopedTokenSkipGPU(rows[5], 1, []int{0})
			check(24, err)
			check(0, m.ResetLoopedStateGPU())
			check(3, m.PrefillLoopedTokensGPU(rows[:3], 2))
			check(4, m.PrefillLoopedTokenGPU(rows[3], 2))
			if !r.Stats().KudaAdvance || !r.Stats().KudaCounters || uploads != 0 {
				t.Fatalf("Kuda advance=%t counter restore=%t host position uploads=%d", r.Stats().KudaAdvance, r.Stats().KudaCounters, uploads)
			}
		})
	}
}
