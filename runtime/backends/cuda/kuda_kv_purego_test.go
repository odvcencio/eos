//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"math"
	"testing"
	"unsafe"
)

func TestKudaKVDispatch(t *testing.T) {
	r := &RoutedQ4{launchStream: 99, kuda: kudaLooped{kv: kudaKVKernels{1, 2, 3, 4, 5}}}
	ld := residentLoopedDevice{model: &ResidentExperts{r: r}, maxDyn: 12, kProj: 128, vProj: 512, kBuf: 1024, vBuf: 1536, dynBuf: 2048, dynV: 2112, eps: 1e-6}
	layer := loopedLayerDev{sconvKernel: 4, kvHeads: 3, headDim: 32, kStaticW: 4096, vStaticW: 8192, ksconv: 12288, vsconv: 16384, qkClip: 2}
	layer.kWeightProj.rows, layer.vWeightProj.rows = 12, 12
	slot := loopedSlotDev{kvHeads: 3, headDim: 32, kvDim: 96, histS: 3, kConv: 20480, vConv: 24576}
	var calls int
	var rc int32
	r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args, extra unsafe.Pointer) int32 {
		calls++
		if gx != 3 || gy != 2 || gz != 1 || bx != 256 || by != 1 || bz != 1 || shared != 0 || stream != 99 {
			t.Fatalf("grid=(%d,%d,%d) block=(%d,%d,%d) shared=%d stream=%d", gx, gy, gz, bx, by, bz, shared, stream)
		}
		key := kudaKVParams{scale: 1.0 / 3, width: 32, eps: ld.eps, clip: 2, heads: 3, dim: 32}
		value := key
		value.mode = 1
		if layer.sliding {
			key.scale = 1 / float32(math.Sqrt(5))
			value.scale = key.scale
			got := *(*[5]kudaKVStatic)(*(*unsafe.Pointer)(args))
			want := [5]kudaKVStatic{{128, 12288, 20480, 1024, key}, {512, 16384, 24576, 1536, value}}
			if fn != 5 || unsafe.Sizeof(got) != 320 || got != want {
				t.Fatalf("static fn=%d jobs=%+v", fn, got)
			}
		} else {
			got := *(*[5]kudaKVDynamic4)(*(*unsafe.Pointer)(args))
			want := [5]kudaKVDynamic4{
				{128, 4096, 4480, 4864, 5248, 2048, 20480, 1024, key},
				{512, 8192, 8576, 8960, 9344, 2112, 24576, 1536, value},
			}
			if fn != 3 || unsafe.Sizeof(got) != 480 || got != want {
				t.Fatalf("dynamic fn=%d jobs=%+v", fn, got)
			}
		}
		return rc
	}
	for i, sliding := range []bool{true, false} {
		layer.sliding = sliding
		r.stats.KudaKV = false
		if ok, err := ld.kudaKV(&layer, &slot, !sliding); !ok || err != nil || calls != i+1 || !r.stats.KudaKV {
			t.Fatalf("sliding=%t ok=%t err=%v calls=%d", sliding, ok, err, calls)
		}
	}
	r.stats.KudaKV = false
	if ok, err := ld.kudaKV(&layer, &slot, false); ok || err != nil || calls != 2 {
		t.Fatalf("missing controls: ok=%t err=%v calls=%d", ok, err, calls)
	}
	rc = 1
	if ok, err := ld.kudaKV(&layer, &slot, true); ok || err == nil || r.stats.KudaKV || calls != 3 {
		t.Fatalf("launch error: ok=%t err=%v calls=%d", ok, err, calls)
	}
	for i, change := range []func(*residentLoopedDevice, *loopedLayerDev, *loopedSlotDev){
		func(d *residentLoopedDevice, l *loopedLayerDev, s *loopedSlotDev) { d.dynV = d.dynBuf },
		func(d *residentLoopedDevice, l *loopedLayerDev, s *loopedSlotDev) { d.maxDyn-- },
		func(d *residentLoopedDevice, l *loopedLayerDev, s *loopedSlotDev) { d.vProj++ },
		func(d *residentLoopedDevice, l *loopedLayerDev, s *loopedSlotDev) { l.vWeightProj.rows-- },
		func(d *residentLoopedDevice, l *loopedLayerDev, s *loopedSlotDev) { l.sconvKernel = 3; s.histS = 2 },
		func(d *residentLoopedDevice, l *loopedLayerDev, s *loopedSlotDev) { l.sliding = true; l.ksconv = 0 },
		func(d *residentLoopedDevice, l *loopedLayerDev, s *loopedSlotDev) { l.kvHeads = 0 },
		func(d *residentLoopedDevice, l *loopedLayerDev, s *loopedSlotDev) { s.kvDim-- },
		func(d *residentLoopedDevice, l *loopedLayerDev, s *loopedSlotDev) { s.vConv = 0 },
		func(d *residentLoopedDevice, l *loopedLayerDev, s *loopedSlotDev) { s.histS-- },
		func(d *residentLoopedDevice, l *loopedLayerDev, s *loopedSlotDev) { s.headDim-- },
		func(d *residentLoopedDevice, l *loopedLayerDev, s *loopedSlotDev) { r.kuda.kv.dynamic4 = 0 },
	} {
		d, l, s := ld, layer, slot
		change(&d, &l, &s)
		if ok, err := d.kudaKV(&l, &s, true); ok || err != nil || calls != 3 || r.stats.KudaKV {
			t.Fatalf("fallback %d: ok=%t err=%v calls=%d", i, ok, err, calls)
		}
	}
}

type kudaKVFixture struct {
	ld    *residentLoopedDevice
	layer *loopedLayerDev
	slot  *loopedSlotDev
}

func makeKudaKVFixture(m *ResidentExperts, sliding bool, taps, heads, dim int) (*kudaKVFixture, error) {
	origin := m.loopedDevice()
	ld := &residentLoopedDevice{model: m, maxDyn: heads * taps, eps: 1e-6, kL2Clip: origin.kL2Clip, kVRMSNorm: origin.kVRMSNorm, kStaticSconv: origin.kStaticSconv, kDynSconv: origin.kDynSconv}
	layer := &loopedLayerDev{sliding: sliding, sconvKernel: taps, kvHeads: heads, headDim: dim, qkClip: 2.125}
	layer.kWeightProj.rows = heads * taps
	layer.vWeightProj.rows = heads * taps
	n := heads * dim
	s := &loopedSlotDev{kvHeads: heads, headDim: dim, kvDim: n, histS: taps - 1}
	for seed, buf := range []struct {
		dst  *uint64
		size int
	}{
		{&ld.kProj, n}, {&ld.vProj, n}, {&ld.kBuf, n + 1}, {&ld.vBuf, n + 1},
		{&layer.ksconv, n * taps}, {&layer.vsconv, n * taps},
		{&layer.kStaticW, n * taps}, {&layer.vStaticW, n * taps},
		{&ld.dynBuf, heads * taps}, {&ld.dynV, heads * taps},
		{&s.kConv, n*(taps-1) + 1}, {&s.vConv, n*(taps-1) + 1},
	} {
		p, err := ld.uploadF32Slice(kudaValues(buf.size, seed+3))
		if err != nil {
			return nil, err
		}
		*buf.dst = p
	}
	return &kudaKVFixture{ld, layer, s}, nil
}

func (f *kudaKVFixture) launch(grouped bool) error {
	ld, layer, s := f.ld, f.layer, f.slot
	if grouped {
		ok, err := ld.kudaKV(layer, s, !layer.sliding)
		if !ok && err == nil {
			return fmt.Errorf("declined K/V job")
		}
		return err
	}
	if layer.sliding {
		if err := ld.launchStaticSConv(ld.kProj, layer.ksconv, s.kConv, ld.kBuf, s.kvDim, layer.sconvKernel); err != nil {
			return err
		}
	} else if err := ld.launchDynSConv(ld.kProj, layer.kStaticW, ld.dynBuf, s.kConv, ld.kBuf, s.kvDim, layer.kvHeads, layer.sconvKernel); err != nil {
		return err
	}
	if err := ld.launchL2Clip(ld.kBuf, layer.kvHeads, layer.headDim, layer.qkClip, 0, 1); err != nil {
		return err
	}
	if layer.sliding {
		if err := ld.launchStaticSConv(ld.vProj, layer.vsconv, s.vConv, ld.vBuf, s.kvDim, layer.sconvKernel); err != nil {
			return err
		}
	} else if err := ld.launchDynSConv(ld.vProj, layer.vStaticW, ld.dynV, s.vConv, ld.vBuf, s.kvDim, layer.kvHeads, layer.sconvKernel); err != nil {
		return err
	}
	return ld.launchVRMS(ld.vBuf, layer.kvHeads, layer.headDim)
}

func checkKudaKV(m *ResidentExperts) error {
	for _, taps := range []int{1, 2, 4} {
		for _, sliding := range []bool{false, true} {
			if sliding && taps == 1 {
				continue
			}
			for _, dim := range []int{1, 31, 32, 64, 127, 128, 255, 256, 257, 513} {
				const heads = 7
				a, err := makeKudaKVFixture(m, sliding, taps, heads, dim)
				if err != nil {
					return err
				}
				b, err := makeKudaKVFixture(m, sliding, taps, heads, dim)
				if err != nil {
					return err
				}
				for step := range 3 {
					if step == 2 {
						a.layer.qkClip, b.layer.qkClip = 0, 0
					}
					for _, f := range []*kudaKVFixture{a, b} {
						if err := f.ld.uploadF32(f.ld.kProj, kudaValues(dim*heads, step+15)); err != nil {
							return err
						}
						if err := f.ld.uploadF32(f.ld.vProj, kudaValues(dim*heads, step+21)); err != nil {
							return err
						}
						if err := f.launch(f == b); err != nil {
							return err
						}
					}
					for part, p := range [][2]uint64{{a.ld.kBuf, b.ld.kBuf}, {a.ld.vBuf, b.ld.vBuf}, {a.slot.kConv, b.slot.kConv}, {a.slot.vConv, b.slot.vConv}} {
						n := heads * dim
						if part >= 2 {
							n *= taps - 1
						}
						want, err := a.ld.downloadF32(n+1, p[0])
						if err != nil {
							return err
						}
						got, err := b.ld.downloadF32(n+1, p[1])
						if err != nil {
							return err
						}
						for i, v := range got {
							if math.Float32bits(v) != math.Float32bits(want[i]) {
								return fmt.Errorf("taps=%d sliding=%t dim=%d step=%d buf=%d idx=%d got %g (%08x), want %g (%08x)", taps, sliding, dim, step, part, i, v, math.Float32bits(v), want[i], math.Float32bits(want[i]))
							}
						}
					}
				}
			}
		}
	}
	return nil
}

func TestKudaCUDAKV(t *testing.T) {
	t.Setenv("EOS_KUDA", "1")
	m := newLoopedTestVocab(t, "q4", 8, 1, 8)
	if err := m.r.withContext(func() error { return checkKudaKV(m) }); err != nil {
		t.Fatal(err)
	}
	if !m.r.Stats().KudaKV {
		t.Fatal("expected Kuda KV dispatch")
	}
}

func BenchmarkKudaCUDAGroupedKV(b *testing.B) {
	for _, shape := range []struct {
		heads, dim int
		sliding    bool
	}{{2, 128, false}, {8, 128, true}, {16, 256, false}} {
		for _, graph := range []bool{false, true} {
			for _, grouped := range []bool{false, true} {
				name := fmt.Sprintf("heads=%d/dim=%d/sliding=%t/graph=%t/grouped=%t", shape.heads, shape.dim, shape.sliding, graph, grouped)
				b.Run(name, func(b *testing.B) {
					b.Setenv("EOS_KUDA", "1")
					m := newLoopedTestVocab(b, "q4", 8, 1, 8)
					if graph && m.r.decodeGraphs == nil {
						b.Skip("CUDA graphs unavailable")
					}
					if err := m.r.withContext(func() error {
						f, err := makeKudaKVFixture(m, shape.sliding, 4, shape.heads, shape.dim)
						if err != nil {
							return err
						}
						return timeKudaLaunch(b, f.ld, graph, f.ld.vBuf, func() error { return f.launch(grouped) })
					}); err != nil {
						b.Fatal(err)
					}
					if m.r.Stats().KudaKV != grouped {
						b.Fatal("unexpected KV dispatch")
					}
				})
			}
		}
	}
}
