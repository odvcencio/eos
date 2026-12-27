//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"bytes"
	"fmt"
	"math"
	"slices"
	"testing"
	"unsafe"
)

// Snapshots serialize the host ring. Read the device directly so a stale
// position after a rewind or reset cannot hide behind the host mirror.
func checkLoopedDevicePositions(t *testing.T, m *ResidentExperts) {
	t.Helper()
	if err := m.r.withContext(func() error {
		ld := m.loopedDevice()
		for i, s := range ld.slots {
			if len(s.ringPos) == 0 {
				continue
			}
			if ld.devCountersActive() && s.visitDev != 0 {
				var visit int32
				if err := routedCUDAError("download slot visit", m.r.d.download(unsafe.Pointer(&visit), s.visitDev, 4)); err != nil {
					return err
				}
				if visit != int32(s.visit) {
					return fmt.Errorf("slot %d device visit %d, host %d", i, visit, s.visit)
				}
			}
			values := make([]int32, len(s.ringPos))
			if err := routedCUDAError("download slot positions", m.r.d.download(unsafe.Pointer(&values[0]), s.posCache, uintptr(4*len(values)))); err != nil {
				return err
			}
			if !slices.Equal(values, s.ringPos) {
				return fmt.Errorf("slot %d device positions %v, want %v", i, values, s.ringPos)
			}
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

func TestKudaResetDispatch(t *testing.T) {
	r := &RoutedQ4{kuda: kudaLooped{fillGroup: 4}, launchStream: 17}
	ld := &residentLoopedDevice{model: &ResidentExperts{r: r}, posDev: 32, hasDevCounters: true, hidden: 257,
		slots: []loopedSlotDev{
			{visitDev: 64, kConv: 1024, vConv: 2048, postAttnConv: 4096, postMLPConv: 8192, kvDim: 33, histS: 1, histC: 2, maxLen: 19, posCache: 12288},
			{visitDev: 96, kConv: 16384, vConv: 20480, kvDim: 9, histS: 1, maxLen: 300, posCache: 24576},
			{visitDev: 128}, {},
		}}
	want := [][]kudaFillJob{
		{{1024, 0, 33}, {2048, 0, 33}, {4096, 0, 514}, {8192, 0, 514}, {16384, 0, 9}},
		{{32, 0, 1}, {64, 0, 1}, {96, 0, 1}, {128, 0, 1}},
		{{20480, 0, 9}},
		{{12288, math.MaxUint32, 19}, {24576, math.MaxUint32, 300}},
	}
	var calls int
	var fail bool
	r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args, extra unsafe.Pointer) int32 {
		if calls >= len(want) {
			t.Fatal("extra reset launch")
		}
		jobs := *(*[5]kudaFillJob)(*(*unsafe.Pointer)(args))
		grid := []uint32{3, 1, 1, 2}[calls]
		block := []uint32{256, 32, 32, 256}[calls]
		if fn != 4 || gx != grid || gy != uint32(len(want[calls])) || gz != 1 || bx != block || by != 1 || bz != 1 || shared != 0 || stream != 17 || !slices.Equal(jobs[:gy], want[calls]) {
			t.Fatalf("reset %d grid %dx%d block %d, jobs %+v", calls, gx, gy, bx, jobs)
		}
		for _, j := range jobs[gy:] {
			if j != (kudaFillJob{}) {
				t.Fatal("stale descriptor")
			}
		}
		calls++
		if fail && calls == len(want) {
			return 719
		}
		return 0
	}
	fail = true
	if err := ld.resetLoopedBuffers(); err == nil || r.stats.KudaReset {
		t.Fatal("failed reset reported success")
	}
	calls, fail = 0, false
	if err := ld.resetLoopedBuffers(); err != nil || !r.stats.KudaReset || calls != len(want) {
		t.Fatalf("reset launches %d, err %v", calls, err)
	}
	b := loopedFillBatch{ld: ld}
	if b.add(2, 0, 1) == nil || b.add(32, 0, math.MaxUint32+1) == nil {
		t.Fatal("accepted unaligned or oversized fill")
	}
	// Unset EOS_KUDA retains the same write set via ordinary memset.
	r.kuda.fillGroup = 0
	r.stats.KudaReset = false
	expected := make(map[kudaFillJob]bool)
	for _, jobs := range want {
		for _, job := range jobs {
			expected[job] = true
		}
	}
	r.d.memset32 = func(dst uint64, bits uint32, words uintptr) int32 {
		job := kudaFillJob{dst, bits, uint32(words)}
		if !expected[job] {
			t.Fatalf("unexpected serial fill %+v", job)
		}
		delete(expected, job)
		return 0
	}
	if err := ld.resetLoopedBuffers(); err != nil || len(expected) != 0 || r.stats.KudaReset {
		t.Fatalf("serial reset left %v, err %v", expected, err)
	}
}

func TestKudaCUDAReset(t *testing.T) {
	for _, format := range []string{"q4", "fp32"} {
		for _, device := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s/device=%t", format, device), func(t *testing.T) {
				t.Setenv("EOS_KUDA", "1")
				m := newLoopedTestGPU(t, format, 19, 2)
				ld := m.loopedDevice()
				if device && !ld.devCountersActive() {
					t.Fatal("device counters unavailable")
				}
				ld.hasDevCounters = device
				state := func() []byte {
					t.Helper()
					snapshot, err := m.SnapshotLoopedStateGPU()
					if err != nil {
						t.Fatal(err)
					}
					return snapshot.Data
				}
				advance := func() []int32 {
					t.Helper()
					var tokens []int32
					for i := range 21 {
						tok, err := m.DecodeGreedyLoopedTokenGPU(kudaValues(64, 10+i), 2)
						if err != nil {
							t.Fatal(err)
						}
						tokens = append(tokens, tok)
					}
					return tokens
				}
				initial := state()
				want := advance()
				final := state()
				before := m.Stats().TotalDeviceBufferBytes
				if err := m.ResetLoopedStateGPU(); err != nil {
					t.Fatal(err)
				}
				if !m.Stats().KudaReset || m.Stats().TotalDeviceBufferBytes != before || ld.countersDirty || !bytes.Equal(initial, state()) {
					t.Fatal("reset changed the initial state, allocated storage or missed grouped fills")
				}
				checkLoopedDevicePositions(t, m)
				if got := advance(); !slices.Equal(got, want) || !bytes.Equal(final, state()) {
					t.Fatalf("replay tokens %v, want %v or recurrent state mismatch", got, want)
				}
				checkLoopedDevicePositions(t, m)
			})
		}
	}
}

func BenchmarkKudaCUDAReset(b *testing.B) {
	for _, mode := range []string{"0", "1"} {
		b.Run("kuda="+mode, func(b *testing.B) {
			b.Setenv("EOS_KUDA", mode)
			m := newLoopedTestVocab(b, "q4", 19, 2, 8)
			ld := m.loopedDevice()
			if err := m.r.withContext(func() error {
				run := func(n int) error {
					for range n {
						if err := m.ResetLoopedStateGPU(); err != nil {
							return err
						}
					}
					_, err := ld.downloadF32(1, ld.posDev)
					return err
				}
				if err := run(8); err != nil {
					return err
				}
				b.ResetTimer()
				err := run(b.N)
				b.StopTimer()
				return err
			}); err != nil {
				b.Fatal(err)
			}
			if m.Stats().KudaReset != (mode == "1") {
				b.Fatal("unexpected reset path")
			}
		})
	}
}
