//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"math"
	"slices"
	"strings"
	"testing"
	"unsafe"
)

func TestKudaTransposeModule(t *testing.T) {
	r := &RoutedQ4{}
	r.kuda.enabled = true
	var ptx string
	loads, unloads := 0, 0
	r.d.load = func(p *uintptr, s string) int32 {
		loads++
		*p, ptx = 91, s
		return 0
	}
	r.d.unload = func(mod uintptr) int32 {
		if mod != 91 {
			t.Fatalf("wrong module %d", mod)
		}
		unloads++
		return 0
	}
	r.d.function = func(p *uintptr, mod uintptr, name string) int32 {
		if mod != 91 || !strings.Contains(ptx, ".visible .entry "+name+"(") {
			t.Fatalf("missing %s", name)
		}
		if loads == 1 && name == "eos_q4_transpose_finish" {
			return 500
		}
		*p = map[string]uintptr{"eos_q4_transpose": 1, "eos_q4_transpose_tile4": 5, "eos_q4_transpose_parts8": 2, "eos_q4_transpose_finish": 3}[name]
		return 0
	}
	if err := r.loadKudaTranspose(); err == nil || unloads != 1 || r.transpose != (kudaTranspose{}) {
		t.Fatalf("partial module leaked: %+v, %v", r.transpose, err)
	}
	for range 2 {
		if err := r.loadKudaTranspose(); err != nil {
			t.Fatal(err)
		}
	}
	if loads != 2 || r.transpose != (kudaTranspose{module: 91, warp: 1, short: 5, packed: 2, finish: 3}) {
		t.Fatalf("unexpected module %+v, loads=%d", r.transpose, loads)
	}
}

func TestKudaTransposeLaunch(t *testing.T) {
	for _, tc := range []struct {
		inputs, outputs, parts int
		fail                   uintptr
		want                   []uintptr
	}{
		{128, 128, 1, 0, []uintptr{5}},
		{256, 3584, 1, 0, []uintptr{5}},
		{257, 1024, 1, 0, []uintptr{1}},
		{1024, 1024, 1, 0, []uintptr{1}},
		{448, 3584, 1, 0, []uintptr{2}},
		{896, 3584, 8, 0, []uintptr{2, 3}},
		{3584, 3584, 32, 0, []uintptr{2, 3}},
		{128256, 3584, 128, 0, []uintptr{2, 3}},
		{128256, 8192, 64, 0, []uintptr{2, 3}},
		{128256, 64, 128, 2, []uintptr{2}},
		{128256, 64, 128, 3, []uintptr{2, 3}},
		{128256, 64, 128, 4, nil},
	} {
		r := &RoutedQ4{launchStream: 77, transpose: kudaTranspose{module: 91, warp: 1, short: 5, packed: 2, finish: 3}}
		r.kuda.enabled = true
		var calls []uintptr
		allocs := 0
		r.d.alloc = func(p *uint64, bytes uintptr) int32 {
			if bytes != 2<<20 || bytes < uintptr(4*tc.parts*tc.outputs) {
				t.Fatalf("invalid allocation %d", bytes)
			}
			allocs++
			*p = 4096
			if tc.fail == 4 {
				return 2
			}
			return 0
		}
		r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args, extra unsafe.Pointer) int32 {
			calls = append(calls, fn)
			if gz != 1 || by != 1 || bz != 1 || shared != 0 || stream != 77 {
				t.Fatalf("invalid launch for %+v", tc)
			}
			dst := uint64(64)
			if tc.parts > 1 {
				dst = 4096
			}
			ptrs := []uint64{16, 16 + uint64(tc.inputs)*uint64(tc.outputs)/2, 32, dst}
			dims := []uint32{uint32(tc.outputs), uint32(tc.inputs)}
			var geometry [3]uint32
			switch fn {
			case 5:
				geometry = [3]uint32{uint32(tc.outputs / 32), 1, 128}
			case 1:
				geometry = [3]uint32{uint32(tc.outputs / 4), 1, 128}
			case 2:
				geometry = [3]uint32{uint32((tc.outputs + 255) / 256), uint32(tc.parts), 256}
			case 3:
				geometry = [3]uint32{uint32((tc.outputs + 127) / 128), 1, 128}
				ptrs = []uint64{4096, 64}
				dims[1] = uint32(tc.parts)
			default:
				t.Fatalf("unexpected entry %d", fn)
			}
			if [3]uint32{gx, gy, bx} != geometry {
				t.Fatalf("kernel %d launch %d,%d,%d, want %v", fn, gx, gy, bx, geometry)
			}
			params := unsafe.Slice((*unsafe.Pointer)(args), len(ptrs)+len(dims))
			for i, ptr := range ptrs {
				if *(*uint64)(params[i]) != ptr {
					t.Fatalf("kernel %d pointer %d", fn, i)
				}
			}
			for i, dim := range dims {
				if *(*uint32)(params[len(ptrs)+i]) != dim {
					t.Fatalf("kernel %d dimension %d", fn, i)
				}
			}
			if fn == tc.fail {
				return 1
			}
			return 0
		}
		for range 2 {
			calls = nil
			err := r.launchLoopedTranspose(nil, 16, 32, 64, tc.inputs, tc.outputs)
			if (err != nil) != (tc.fail != 0) || r.stats.KudaQ4Transpose != (err == nil) || !slices.Equal(calls, tc.want) {
				t.Fatalf("%+v: calls %v, err %v", tc, calls, err)
			}
			if err != nil {
				break
			}
		}
		if allocs > 1 || (allocs != 0) != (tc.parts > 1) || tc.fail == 4 && r.transpose.partials != 0 {
			t.Fatalf("wrong workspace lifetime for %+v", tc)
		}
	}
}

func TestKudaTransposeInvalidShape(t *testing.T) {
	r := &RoutedQ4{}
	r.kuda.enabled = true
	for _, shape := range [][2]int{{0, 64}, {-1, 64}, {2, 0}, {2, 65}, {math.MaxInt32 + 1, 128}, {1, math.MaxInt32 + 1}} {
		if err := r.launchLoopedTranspose(nil, 16, 32, 64, shape[0], shape[1]); err == nil {
			t.Fatalf("accepted %v", shape)
		}
	}
}
