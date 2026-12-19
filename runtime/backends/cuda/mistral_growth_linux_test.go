//go:build linux && (amd64 || arm64)

package cuda

import (
	"math"
	"os"
	"testing"
	"unsafe"
)

func TestMistralAttentionGrowth(t *testing.T) {
	const rowBytes = (256 + 64) * 4
	var id uint64
	live := map[uint64]int{}
	var fail string
	var copies int
	r := &RoutedQ4{d: routedQ4Driver{
		push:     func(uintptr) int32 { return 0 },
		pop:      func(*uintptr) int32 { return 0 },
		upload:   func(uint64, unsafe.Pointer, uintptr) int32 { return 0 },
		download: func(unsafe.Pointer, uint64, uintptr) int32 { return 0 },
		launch: func(uintptr, uint32, uint32, uint32, uint32, uint32, uint32, uint32, uintptr, unsafe.Pointer, unsafe.Pointer) int32 {
			return 0
		},
		alloc: func(p *uint64, bytes uintptr) int32 {
			if fail == "alloc" {
				return 2
			}
			id++
			*p = id
			live[id] = int(bytes)
			return 0
		},
		copy: func(dst, src uint64, bytes uintptr) int32 {
			if live[src] == 0 || live[src] != int(bytes) || live[dst] <= int(bytes) {
				t.Fatalf("copy %d bytes from %d to %d with allocations %v", bytes, src, dst, live)
			}
			if fail == "copy" {
				return 1
			}
			copies++
			return 0
		},
		free: func(ptr uint64) int32 {
			if fail == "free" && ptr != id {
				return 1
			}
			if live[ptr] == 0 {
				t.Fatalf("unexpected free of %d", ptr)
			}
			delete(live, ptr)
			return 0
		},
	}}
	p := &MistralProjector{r: r, state: mistralState{attention: 1, delta: 2, layers: make(map[int]*mistralLayer)}}
	q := make([]float32, 320)
	step := func(pos int) error {
		_, err := p.Attention(0, pos, 201, 1, 256, 64, 1, q, q, nil, nil)
		return err
	}
	advance := func(start, end int) {
		for pos := start; pos < end; pos++ {
			if err := step(pos); err != nil {
				t.Fatalf("position %d: %v", pos, err)
			}
		}
	}
	check := func(rows, next int) {
		t.Helper()
		s := p.state.layers[0]
		if s.rows != rows || s.next != next || len(live) != 1 || live[s.ptr] != rows*rowBytes ||
			len(r.allocations) != 1 || r.allocations[0] != s.ptr || r.stats.TotalDeviceBufferBytes != uint64(rows*rowBytes) {
			t.Fatalf("want %d rows, cursor %d; got %+v, live %v, tracked %v, %d bytes", rows, next, s, live, r.allocations, r.stats.TotalDeviceBufferBytes)
		}
	}
	advance(0, 128)
	check(128, 128)
	for _, failure := range []string{"alloc", "copy", "free"} {
		fail = failure
		if step(128) == nil {
			t.Fatalf("ignored %s failure", fail)
		}
		check(128, 128)
	}
	fail = ""
	advance(128, 192)
	check(192, 192)
	advance(192, 201)
	check(201, 201)
	if step(201) == nil {
		t.Fatal("exceeded logical capacity")
	}
	advance(5, 7)
	check(201, 7)
	advance(0, 1)
	check(201, 1)
	if step(2) == nil {
		t.Fatal("stale suffix visible after reset")
	}
	if copies != 3 {
		t.Fatalf("got %d completed copies, want two resizes and a rolled-back free", copies)
	}

	x := []float32{1}
	for pos := range 2 {
		if _, err := p.Delta(1, pos, 1, 1, 1, 1, x, x, x, x, x); err != nil {
			t.Fatal(err)
		}
	}
	if len(live) != 2 || live[p.state.layers[1].ptr] != 4 || copies != 3 {
		t.Fatalf("delta matrix should stay fixed, live %v, copies %d", live, copies)
	}
}

func TestMistralAttentionGrowthGPU(t *testing.T) {
	if os.Getenv("EOS_MISTRAL_GPU_TEST") != "1" {
		t.Skip("set EOS_MISTRAL_GPU_TEST=1")
	}
	p, err := NewMistralProjector(0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := p.Close(); err != nil {
			t.Error(err)
		}
	}()
	for layer, extra := range []int{64, 0} {
		q, k, v := make([]float32, 256+extra), make([]float32, 256+extra), make([]float32, 256)
		if extra != 0 {
			v = k[:256]
		}
		// All logits are zero, so the weighted sum is the arithmetic mean.
		check := func(pos int, value, want float32, selected []int) {
			t.Helper()
			v[0] = value
			out, err := p.Attention(layer, pos, 1<<20, 1, 256, extra, 1, q, k, v, selected)
			if err != nil {
				t.Fatal(err)
			}
			if math.Abs(float64(out[0]-want)) > 1e-4 {
				t.Fatalf("layer %d pos %d: got %g, want %g", layer, pos, out[0], want)
			}
		}
		for pos := range 193 {
			check(pos, float32(pos), float32(pos)/2, nil)
		}
		check(193, 193, 97, []int{1, 193})
		check(3, 30, 8.25, nil)
		check(0, 42, 42, nil)
		check(1, 44, 43, nil)
	}
}
