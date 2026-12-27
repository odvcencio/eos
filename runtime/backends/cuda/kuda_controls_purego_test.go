//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"math"
	"testing"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

func TestKudaControlDispatch(t *testing.T) {
	r := &RoutedQ4{launchStream: 99, kuda: kudaLooped{f32Group: 2}}
	ld := &residentLoopedDevice{model: &ResidentExperts{r: r}, maxDyn: 5, maxHeads: 9, dynBuf: 128, dynV: 148, sinksBuf: 256}
	layer := loopedLayerDev{
		kWeightProj: loopedProjDev{ptr: 1024, rows: 5, cols: 64, valid: true},
		vWeightProj: loopedProjDev{ptr: 4096, rows: 5, cols: 64, valid: true},
		sink:        loopedProjDev{ptr: 8192, rows: 9, cols: 64},
	}
	in := loopedAttentionInputs{q: 16, k: 32, v: 48}
	var calls int
	var rc int32
	r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args, extra unsafe.Pointer) int32 {
		calls++
		jobs := *(*[5]kudaF32Projection)(*(*unsafe.Pointer)(args))
		want := [5]kudaF32Projection{{1024, 32, 128, 5, 16}, {4096, 48, 148, 5, 16}}
		grid := uint32(2)
		if layer.sink.valid {
			want[2] = kudaF32Projection{8192, 16, 256, 9, 16}
			grid = 3
		}
		if fn != 2 || gx != grid || gy != grid || gz != 1 || bx != 128 || by != 1 || bz != 1 || shared != 0 || stream != 99 || unsafe.Sizeof(jobs) != 160 || jobs != want {
			t.Fatalf("grouped launch grid=(%d,%d,%d), jobs=%+v", gx, gy, gz, jobs)
		}
		return rc
	}
	for i := range 2 {
		layer.sink.valid = i == 1
		r.stats = RoutedQ4Stats{}
		if ok, err := ld.kudaProjectControls(&layer, in); !ok || err != nil || !r.stats.KudaGroupedF32 || calls != i+1 {
			t.Fatalf("sink=%t: launched=%t, calls=%d, err=%v", layer.sink.valid, ok, calls, err)
		}
	}
	r.stats = RoutedQ4Stats{}
	rc = 1
	if ok, err := ld.kudaProjectControls(&layer, in); ok || err == nil || r.stats.KudaGroupedF32 || calls != 3 {
		t.Fatal("failed launch must propagate the error and leave the flag clear")
	}
	for i, change := range []func(*loopedLayerDev, *residentLoopedDevice){
		func(l *loopedLayerDev, d *residentLoopedDevice) { l.sliding = true },
		func(l *loopedLayerDev, d *residentLoopedDevice) { l.kWeightProj.valid = false },
		func(l *loopedLayerDev, d *residentLoopedDevice) { l.vWeightProj.isQ4 = true },
		func(l *loopedLayerDev, d *residentLoopedDevice) { l.vWeightProj.cols = 63 },
		func(l *loopedLayerDev, d *residentLoopedDevice) { l.sink.ptr += 4 },
		func(l *loopedLayerDev, d *residentLoopedDevice) { d.maxDyn = 4 },
		func(l *loopedLayerDev, d *residentLoopedDevice) { d.maxHeads = 8 },
		func(l *loopedLayerDev, d *residentLoopedDevice) { d.dynV = d.dynBuf },
		func(l *loopedLayerDev, d *residentLoopedDevice) { d.dynV = 0 },
		func(l *loopedLayerDev, d *residentLoopedDevice) { d.sinksBuf = d.dynV },
		func(l *loopedLayerDev, d *residentLoopedDevice) { r.kuda.f32Group = 0 },
	} {
		l, d := layer, *ld
		change(&l, &d)
		if ok, err := d.kudaProjectControls(&l, in); ok || err != nil || calls != 3 || r.stats.KudaGroupedF32 {
			t.Fatalf("case %d did not decline cleanly", i)
		}
	}
}

func loadKudaControls(ld *residentLoopedDevice, layer *loopedLayerDev, cols int, rows [3]int) error {
	for i, p := range []*loopedProjDev{&layer.kWeightProj, &layer.vWeightProj, &layer.sink} {
		if rows[i] == 0 {
			continue
		}
		var err error
		*p, err = ld.loadProj(backend.Q4Projection{}, kudaValues(rows[i]*cols, i+3), rows[i], cols, "controls")
		if err != nil {
			return err
		}
	}
	return nil
}

type kudaControlFixture struct {
	ld    *residentLoopedDevice
	layer loopedLayerDev
	in    loopedAttentionInputs
}

func newKudaControlFixture(m *ResidentExperts, cols int, rows [3]int) (*kudaControlFixture, error) {
	ld := &residentLoopedDevice{model: m, kF32Matvec: m.loopedDevice().kF32Matvec, maxDyn: max(rows[0], rows[1]), maxHeads: rows[2]}
	f := &kudaControlFixture{ld: ld}
	if err := loadKudaControls(ld, &f.layer, cols, rows); err != nil {
		return nil, err
	}
	var err error
	for i, dst := range []*uint64{&f.in.k, &f.in.v, &f.in.q} {
		if *dst, err = ld.uploadF32Slice(kudaValues(cols, i+11)); err != nil {
			return nil, err
		}
	}
	for i, dst := range []*uint64{&ld.dynBuf, &ld.dynV, &ld.sinksBuf} {
		if *dst, err = ld.uploadF32Slice(kudaValues(rows[i]+1, i)); err != nil {
			return nil, err
		}
	}
	return f, nil
}

func (f *kudaControlFixture) launch(grouped bool) error {
	ld := f.ld
	if grouped {
		ok, err := ld.kudaProjectControls(&f.layer, f.in)
		if err == nil && !ok {
			return fmt.Errorf("grouped controls unavailable")
		}
		return err
	}
	for _, j := range [...]struct {
		p      loopedProjDev
		x, dst uint64
	}{
		{f.layer.kWeightProj, f.in.k, ld.dynBuf}, {f.layer.vWeightProj, f.in.v, ld.dynV}, {f.layer.sink, f.in.q, ld.sinksBuf},
	} {
		if j.p.valid {
			if err := ld.launchF32Matvec(j.p.ptr, j.x, j.dst, j.p.rows, j.p.cols, 0); err != nil {
				return err
			}
		}
	}
	return nil
}

func TestKudaCUDAGroupedControls(t *testing.T) {
	t.Setenv("EOS_KUDA", "1")
	m := newLoopedTestGPU(t, "fp32", 8, 1)
	if err := m.r.withContext(func() error {
		for _, rows := range [][3]int{{1, 1, 0}, {5, 5, 9}, {16, 16, 28}} {
			f, err := newKudaControlFixture(m, 320, rows)
			if err != nil {
				return err
			}
			ld := f.ld
			dst := [3]uint64{ld.dynBuf, ld.dynV, ld.sinksBuf}
			if err = f.launch(false); err != nil {
				return err
			}
			var want [3][]float32
			for i, d := range dst {
				want[i], err = ld.downloadF32(rows[i]+1, d)
				if err != nil {
					return err
				}
				if err = ld.uploadF32(d, kudaValues(rows[i]+1, i)); err != nil {
					return err
				}
			}
			if err = f.launch(true); err != nil {
				return err
			}
			for i, d := range dst {
				got, err := ld.downloadF32(rows[i]+1, d)
				if err != nil {
					return err
				}
				for j, v := range got {
					if math.Float32bits(v) != math.Float32bits(want[i][j]) {
						return fmt.Errorf("rows=%v output %d [%d]: got %v want %v", rows, i, j, v, want[i][j])
					}
				}
			}
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

func BenchmarkKudaCUDAGroupedControls(b *testing.B) {
	for _, graph := range []bool{false, true} {
		for _, grouped := range []bool{false, true} {
			b.Run(fmt.Sprintf("graph=%t/grouped=%t", graph, grouped), func(b *testing.B) {
				b.Setenv("EOS_KUDA", "1")
				m := newLoopedTestVocab(b, "fp32", 8, 1, 8)
				if graph && m.r.decodeGraphs == nil {
					b.Skip("CUDA graphs unavailable")
				}
				if err := m.r.withContext(func() error {
					f, err := newKudaControlFixture(m, 3584, [3]int{16, 16, 28})
					if err != nil {
						return err
					}
					return timeKudaLaunch(b, f.ld, graph, f.ld.sinksBuf, func() error { return f.launch(grouped) })
				}); err != nil {
					b.Fatal(err)
				}
				if m.r.Stats().KudaGroupedF32 != grouped {
					b.Fatal("unexpected FP32 dispatch")
				}
			})
		}
	}
}
