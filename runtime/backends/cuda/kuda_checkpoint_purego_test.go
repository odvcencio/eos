//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"math"
	"slices"
	"testing"
	"unsafe"
)

func TestKudaCheckpointDispatch(t *testing.T) {
	r := &RoutedQ4{launchStream: 9, kuda: kudaLooped{copyGroup: 7}}
	ld := &residentLoopedDevice{model: &ResidentExperts{r: r}}
	bufs := []loopedBranchBuffer{{128, 4}, {4096, 1028}, {8192, 8}, {8448, 4}, {8704, 4}, {8960, 32}}
	const bytes = 1080
	if !ld.canPackCheckpoint(bufs, bytes) {
		t.Fatal("declined valid buffers")
	}
	for _, b := range []loopedBranchBuffer{{0, 4}, {98, 4}, {128, 0}, {128, 3}, {128, -4}} {
		if ld.canPackCheckpoint([]loopedBranchBuffer{bufs[0], b}, bytes) {
			t.Fatalf("accepted %+v", b)
		}
	}
	if ld.canPackCheckpoint(bufs, maxKudaCheckpointBytes+4) || ld.canPackCheckpoint(bufs[:1], 4) {
		t.Fatal("accepted unsupported write set")
	}
	r.kuda.copyGroup = 0
	if ld.canPackCheckpoint(bufs, bytes) {
		t.Fatal("accepted missing kernel")
	}
	r.kuda.copyGroup = 7

	var allocCode int32
	r.d.alloc = func(dst *uint64, n uintptr) int32 {
		if n != 64<<10 {
			t.Fatalf("allocation %d", n)
		}
		*dst = 16384
		return allocCode
	}
	for _, code := range []int32{2, 719, 0} {
		allocCode = code
		ok, err := ld.reserveKudaCheckpoint(bytes)
		if ok != (code == 0) || (err != nil) != (code == 719) {
			t.Fatalf("code %d: ok=%v err=%v", code, ok, err)
		}
	}
	if ok, err := ld.reserveKudaCheckpoint(65540); ok || err != nil || r.stats.TotalDeviceBufferBytes != 65536 || len(r.allocations) != 1 {
		t.Fatal("unexpected workspace growth")
	}
	var calls int
	var fail bool
	r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args, extra unsafe.Pointer) int32 {
		if fn != 7 || gz != 1 || bx != 256 || by != 1 || bz != 1 || shared != 0 || stream != 9 {
			t.Fatal("invalid kernel launch")
		}
		jobs := *(*[5]kudaCopyJob)(*(*unsafe.Pointer)(args))
		first := calls%2 == 0
		restore := calls >= 2
		calls++
		if fail {
			return 1
		}
		var want [5]kudaCopyJob
		off := uint64(16384)
		for i, b := range bufs {
			if (i < 5) == first {
				src, dst := b.address, off
				if restore {
					src, dst = dst, src
				}
				want[i%5] = kudaCopyJob{src: src, dst: dst, words: uint32(b.size / 4)}
			}
			off += uint64(b.size)
		}
		if want != jobs || (first && (gx != 2 || gy != 5)) || (!first && (gx != 1 || gy != 1)) {
			t.Fatalf("bad launch %dx%d: %+v", gx, gy, jobs)
		}
		return 0
	}
	for _, restore := range []bool{false, true} {
		if err := ld.copyKudaCheckpoint(bufs, ld.checkpoint.ptr, restore); err != nil {
			t.Fatal(err)
		}
	}
	if calls != 4 || !r.stats.KudaCheckpoint {
		t.Fatalf("calls %d", calls)
	}
	fail = true
	r.stats.KudaCheckpoint = false
	if _, err := ld.saveKudaCheckpoint(bufs, make([]byte, bytes)); err == nil || r.stats.KudaCheckpoint || ld.checkpoint.epoch == 0 {
		t.Fatal("partial copy left a valid checkpoint")
	}
}

func TestKudaCounterDispatch(t *testing.T) {
	r := &RoutedQ4{kuda: kudaLooped{fillGroup: 4}, launchStream: 23}
	ld := &residentLoopedDevice{model: &ResidentExperts{r: r}, pos: 71, posDev: 32, slots: []loopedSlotDev{
		{visit: 17, visitDev: 64}, {visit: 0, visitDev: 96}, {visit: 9}, {visit: 4, visitDev: 128}, {visit: 31, visitDev: 160}, {visit: 56, visitDev: 192},
	}}
	var got []kudaFillJob
	var fail bool
	r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args, extra unsafe.Pointer) int32 {
		if fn != 4 || gx != 1 || gy < 1 || gy > 5 || gz != 1 || bx != 32 || by != 1 || bz != 1 || shared != 0 || stream != 23 {
			t.Fatal("invalid counter launch")
		}
		jobs := *(*[5]kudaFillJob)(*(*unsafe.Pointer)(args))
		got = append(got, jobs[:gy]...)
		for _, job := range jobs[gy:] {
			if job != (kudaFillJob{}) {
				t.Fatal("stale descriptor")
			}
		}
		if fail && gy == 1 {
			return 719
		}
		return 0
	}
	want := []kudaFillJob{{32, 71, 1}, {64, 17, 1}, {96, 0, 1}, {128, 4, 1}, {160, 31, 1}, {192, 56, 1}}
	ld.countersDirty = true
	fail = true
	if err := ld.uploadLoopedCountersLocked(); err == nil || !ld.countersDirty || r.stats.KudaCounters {
		t.Fatal("failed counter upload marked complete")
	}
	fail = false
	got = nil
	if err := ld.uploadLoopedCountersLocked(); err != nil || ld.countersDirty || !r.stats.KudaCounters || !slices.Equal(got, want) {
		t.Fatalf("got %v, err %v", got, err)
	}
	// A clean visit count only requires a device position upload.
	got = nil
	var updated bool
	r.d.upload = func(addr uint64, p unsafe.Pointer, n uintptr) int32 {
		updated = addr == 32 && n == 4 && *(*int32)(p) == 71
		return 0
	}
	if err := ld.uploadLoopedCountersLocked(); err != nil || len(got) != 0 || !updated {
		t.Fatal("clean visits were rewritten")
	}
}

func TestKudaCUDACheckpointOwnership(t *testing.T) {
	t.Setenv("EOS_KUDA", "1")
	m := newLoopedTestGPU(t, "q4", 19, 2)
	r, ld := m.r, m.loopedDevice()
	ptr := ld.slots[0].kConv
	values := []float32{math.Float32frombits(0x80000000), math.Float32frombits(0xff812345), math.Float32frombits(1)}
	var restore []func() error
	for _, x := range values {
		if err := r.withContext(func() error { return ld.uploadF32(ptr, []float32{x}) }); err != nil {
			t.Fatal(err)
		}
		f, err := m.CheckpointLoopedStateGPU(4)
		if err != nil {
			t.Fatal(err)
		}
		restore = append(restore, f)
	}
	if !m.Stats().KudaCheckpoint || ld.checkpoint.ptr == 0 {
		t.Fatal("no grouped device backup")
	}
	allocation := m.Stats().TotalDeviceBufferBytes
	for _, i := range []int{2, 0, 0, 1, 2, 1} {
		if err := restore[i](); err != nil {
			t.Fatal(err)
		}
		if err := r.withContext(func() error {
			got, err := ld.downloadF32(1, ptr)
			if err != nil {
				return err
			}
			if math.Float32bits(got[0]) != math.Float32bits(values[i]) {
				return fmt.Errorf("branch %d got %#x want %#x", i, math.Float32bits(got[0]), math.Float32bits(values[i]))
			}
			return nil
		}); err != nil {
			t.Fatal(err)
		}
	}
	if ld.devCountersActive() && !m.Stats().KudaCounters {
		t.Fatal("no grouped counter restore")
	}
	if m.Stats().TotalDeviceBufferBytes != allocation {
		t.Fatal("restore allocated a new buffer")
	}
}

func BenchmarkKudaCUDACheckpoint(b *testing.B) {
	for _, mode := range []string{"0", "1"} {
		b.Run("kuda="+mode, func(b *testing.B) {
			b.Setenv("EOS_KUDA", mode)
			m := newLoopedTestVocab(b, "q4", 19, 2, 8)
			f, err := m.CheckpointLoopedStateGPU(4)
			if err != nil {
				b.Fatal(err)
			}
			if m.Stats().KudaCheckpoint != (mode == "1") {
				b.Fatal("unexpected path")
			}
			for _, save := range []bool{false, true} {
				b.Run(fmt.Sprintf("save=%t", save), func(b *testing.B) {
					if err := m.r.withContext(func() error {
						for b.Loop() {
							if save {
								f, err = m.CheckpointLoopedStateGPU(4)
								if err != nil {
									return err
								}
							}
							if err := f(); err != nil {
								return err
							}
							if err := routedCUDAError("wait for checkpoint", m.r.d.streamSync(0)); err != nil {
								return err
							}
						}
						return nil
					}); err != nil {
						b.Fatal(err)
					}
					if m.loopedDevice().devCountersActive() && m.Stats().KudaCounters != (mode == "1") {
						b.Fatal("unexpected counter path")
					}
				})
			}
		})
	}
}
