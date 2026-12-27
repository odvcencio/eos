//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"math"
	"testing"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

func TestKudaRouterBiasFallback(t *testing.T) {
	m, mem := newLoRAMemory(t, true)
	r, ld := m.r, m.loopedDevice()
	ld.numExperts = 2
	ptr := uint64(7)
	mem.live[ptr] = make([]byte, 8)
	defer delete(mem.live, ptr)
	ld.layers = []loopedLayerDev{{routerBiasHost: []float32{3, 1 << 24}, routerBiasEff: ptr}}
	r.kuda.biasGroup = 4
	p := func(layer int, values ...float32) loopedLoRAProjDev {
		return loopedLoRAProjDev{target: backend.MoETargetRouterBias, layer: layer, hasBias: true, biasHost: values, biasPtr: 128}
	}
	ld.active = &loopedLoRAHandleImpl{projs: []loopedLoRAProjDev{
		p(-1, 2, -1<<24), p(0, 3, 1), p(1, 90, 90), p(-2, 90),
	}}
	check := func(x, y float32) {
		t.Helper()
		if err := ld.refreshRouterBiasLocked(); err != nil {
			t.Fatal(err)
		}
		got := unsafe.Slice((*float32)(unsafe.Pointer(&mem.live[ptr][0])), 2)
		if got[0] != x || got[1] != y || r.stats.KudaRouterBias {
			t.Fatalf("got %v want [%v %v]", got, x, y)
		}
	}
	mem.oom = 1
	check(8, 1)
	if ld.routerBases != 0 || len(r.allocations) != 0 || ld.layers[0].routerBiasCached {
		t.Fatal("retained failed allocation")
	}
	ld.active.projs = append(ld.active.projs, p(-3, 5, 6))
	check(13, 7)
	if ld.routerBases == 0 || len(r.allocations) != 1 || r.stats.TotalDeviceBufferBytes != 8 {
		t.Fatal("missing base allocation")
	}
	r.d.free(ld.routerBases)
}

// Six layers span a full group plus one. Use an odd expert count to
// exercise both the partial block and the second grid column.
func TestKudaCUDARouterBias(t *testing.T) {
	const layers, width = 6, 257
	t.Setenv("EOS_KUDA", "1")
	m := newRouterBiasTest(t, layers, width)
	r, ld := m.r, m.loopedDevice()
	shared := kudaValues(width, 5)
	shared[0] = -1 << 24
	specific := kudaValues(width, 8)
	specific[0] = 1
	projection := func(layer int, values []float32) backend.MoELoRAProjection {
		return backend.MoELoRAProjection{Target: backend.MoETargetRouterBias, Layer: layer, DType: "bias", OutDim: len(values), BiasDelta: values}
	}
	projs := []backend.MoELoRAProjection{projection(-1, shared), projection(5, specific), projection(1, []float32{50})}
	h, err := m.LoadLoopedLoRA(backend.MoELoRAWeights{Projections: projs})
	if err != nil {
		t.Fatal(err)
	}
	defer h.Release()
	upload := r.d.upload
	defer func() { r.d.upload = upload }()
	writes := 0
	r.d.upload = func(p uint64, v unsafe.Pointer, n uintptr) int32 {
		writes++
		return upload(p, v, n)
	}
	check := func(active bool) {
		t.Helper()
		if err := r.withContext(func() error {
			for li, l := range ld.layers {
				got, err := ld.downloadF32(width+1, l.routerBiasEff)
				if err != nil {
					return err
				}
				if got[width] != 99 {
					return fmt.Errorf("layer %d wrote past row", li)
				}
				for j, base := range l.routerBiasHost {
					want := base
					if active {
						want += shared[j]
						if li == 5 {
							want += specific[j]
						}
					}
					if math.Float32bits(got[j]) != math.Float32bits(want) {
						return fmt.Errorf("active=%t layer=%d col=%d got %08x want %08x", active, li, j, math.Float32bits(got[j]), math.Float32bits(want))
					}
				}
			}
			return nil
		}); err != nil {
			t.Fatal(err)
		}
	}
	for _, active := range []backend.MoELoRAHandle{h, nil, h, h} {
		if err := m.SetActiveLoopedLoRA(active); err != nil {
			t.Fatal(err)
		}
		check(active != nil)
	}
	if err := h.Release(); err != nil {
		t.Fatal(err)
	}
	check(false)
	if !r.Stats().KudaRouterBias || writes != layers {
		t.Fatalf("bias launches=%t host writes=%d", r.Stats().KudaRouterBias, writes)
	}
}

func newRouterBiasTest(t testing.TB, layers, width int) *ResidentExperts {
	m := newLoopedTestVocab(t, "q4", 8, 1, 8)
	r, ld := m.r, m.loopedDevice()
	ld.numExperts = width
	ld.layers = make([]loopedLayerDev, layers)
	if err := r.withContext(func() error {
		for i := range ld.layers {
			l := &ld.layers[i]
			l.routerBiasHost = kudaValues(width, i)
			l.routerBiasHost[0] = 1 << 24
			l.routerBiasHost[1] = math.Float32frombits(1 << 31)
			ptr, err := ld.uploadF32Slice(append(append([]float32{}, l.routerBiasHost...), 99))
			if err != nil {
				return err
			}
			l.routerBiasEff = ptr
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	return m
}

// Alternate two resident adapters. Wait for the last kernel on every
// switch so both modes include the complete device update.
func BenchmarkKudaCUDARouterSwitch(b *testing.B) {
	const layers, width = 32, 64
	for _, mode := range []string{"0", "1"} {
		b.Run("kuda"+mode, func(b *testing.B) {
			b.Setenv("EOS_KUDA", mode)
			m := newRouterBiasTest(b, layers, width)
			var handles [2]backend.MoELoRAHandle
			for i := range handles {
				var w backend.MoELoRAWeights
				for li := range layers {
					w.Projections = append(w.Projections, backend.MoELoRAProjection{Target: backend.MoETargetRouterBias, Layer: li, OutDim: width, DType: "bias", BiasDelta: kudaValues(width, 2*li+i)})
				}
				h, err := m.LoadLoopedLoRA(w)
				if err != nil {
					b.Fatal(err)
				}
				defer h.Release()
				handles[i] = h
			}
			r := m.r
			wait := func() error { return routedCUDAError("wait for router bias", r.d.streamSync(0)) }
			activate := func(i int) {
				if err := m.SetActiveLoopedLoRA(handles[i]); err != nil {
					b.Fatal(err)
				}
				if err := r.withContext(wait); err != nil {
					b.Fatal(err)
				}
			}
			activate(0)
			if r.Stats().KudaRouterBias != (mode == "1") {
				b.Fatal("unexpected router bias path")
			}
			i := 0
			for b.Loop() {
				i ^= 1
				activate(i)
			}
		})
	}
}
