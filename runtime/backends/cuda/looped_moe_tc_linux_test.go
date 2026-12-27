//go:build linux && (amd64 || arm64)

package cuda

import (
	"math"
	"slices"
	"testing"
)

func TestLoopedTCProgramOwnership(t *testing.T) {
	// Even identical device, context and module handles can describe
	// two different workspace lifetimes. Only the PTX text can persist.
	p := loopedTCProgram{name: "test", ptx: map[[2]int]string{{8, 0}: "sm80", {8, 6}: "sm86"}}
	for i, minor := range []int{0, 0, 6} {
		r := &RoutedQ4{smMajor: 8, smMinor: minor, module: 11, ctx: 12}
		r.d.load = func(mod *uintptr, text string) int32 {
			if text != p.ptx[[2]int{8, minor}] {
				t.Fatalf("loaded %q for minor %d", text, minor)
			}
			*mod = uintptr(100 + i)
			return 0
		}
		mod, err := p.load(r)
		if err != nil || mod != uintptr(100+i) {
			t.Fatalf("load %d: handle %d, %v", i, mod, err)
		}
		r.tc = loopedTCState{decode: loopedTCKernels{mod: mod, convert: 77}, train: loopedTrainTCKernels{mod: mod + 10, failed: true}, xh: 123, xhCap: 1024}
		var unloaded []uintptr
		r.d.unload = func(h uintptr) int32 {
			unloaded = append(unloaded, h)
			if h == mod && i == 0 {
				return 400
			}
			return 0
		}
		if err := r.releaseLoopedTCLocked(); (err != nil) != (i == 0) {
			t.Fatalf("unload error: %v", err)
		}
		if err := r.releaseLoopedTCLocked(); err != nil || r.tc != (loopedTCState{}) || !slices.Equal(unloaded, []uintptr{mod, mod + 10}) {
			t.Fatalf("released %v, state=%+v, %v", unloaded, r.tc, err)
		}
	}
}

func TestLoopedTCScratchReuse(t *testing.T) {
	var sizes []uintptr
	r := &RoutedQ4{}
	r.d.alloc = func(dst *uint64, size uintptr) int32 {
		sizes = append(sizes, size)
		*dst = uint64(len(sizes))
		return 0
	}
	for _, n := range []int{-1, 0, 64<<20 + 1} {
		if _, err := ensureLoopedTCScratchLocked(r, n); err == nil {
			t.Fatalf("accepted %d", n)
		}
	}
	for i, n := range []int{1024, 8 * 4096 * 2, 8 * 8192 * 2, 4096} {
		got, err := ensureLoopedTCScratchLocked(r, n)
		if err != nil || got != uint64(1+i/2) {
			t.Fatalf("request %d: ptr=%d err=%v", n, got, err)
		}
	}
	if !slices.Equal(sizes, []uintptr{64 << 10, 128 << 10}) || !slices.Equal(r.allocations, []uint64{1, 2}) {
		t.Fatalf("allocations %v, sizes %v", r.allocations, sizes)
	}
}

// Exercise the Tensor Core path through both public operations. First
// keep two workspaces alive in the same primary context. Then let the
// last one close before reopening the device, which may reuse handles.
func TestLoopedCUDATensorCoreReopen(t *testing.T) {
	t.Setenv("EOS_KUDA", "1")
	t.Setenv("EOS_LOOPED_NO_GRAPH", "0")
	t.Setenv("EOS_LOOPED_NO_TC", "0")
	t.Setenv("EOS_LOOPED_TRAIN_NO_TC", "0")
	const vocab, batch = 16384, 8
	rows := make([][]float32, batch)
	for i := range rows {
		rows[i] = kudaValues(64, 21+i)
	}
	dy := kudaValues(vocab*batch, 23)
	var wantIDs []int32
	var wantDX []float32
	open := func() *ResidentExperts { return newLoopedTestVocab(t, "q4", 19, 1, vocab) }
	step := func(m *ResidentExperts) {
		t.Helper()
		ids := make([]int32, batch)
		rewind, err := m.VerifyLoopedDraftGPU(rows, ids)
		if err != nil || rewind == nil {
			t.Fatalf("verify: %v", err)
		}
		if err = rewind(); err != nil {
			t.Fatal(err)
		}
		dx := make([]float32, 64*batch)
		if err = m.BackwardVocabHeadBatch(dx, dy, batch); err != nil {
			t.Fatal(err)
		}
		tc := m.r.tc
		if tc.decode.failed || tc.train.failed || m.r.smMajor < 8 {
			if wantIDs == nil {
				t.Skip("Tensor Core kernels unavailable")
			}
			t.Fatal("lost Tensor Core support after reopening")
		}
		if tc.decode.mod == 0 || tc.train.mod == 0 || tc.xh == 0 || tc.xhCap < batch*64*2 || m.r.stats.KudaQ4Transpose {
			t.Fatal("missed Tensor Core path")
		}
		if wantIDs == nil {
			for _, v := range dx {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					t.Fatal("non-finite gradient")
				}
			}
			wantIDs, wantDX = ids, dx
		} else if !slices.Equal(ids, wantIDs) || !slices.Equal(dx, wantDX) {
			t.Fatal("predictions or gradients changed after reopening")
		}
	}
	closeModel := func(m *ResidentExperts) {
		t.Helper()
		if err := m.Close(); err != nil {
			t.Fatal(err)
		}
		if m.r.tc != (loopedTCState{}) {
			t.Fatal("closed model retained Tensor Core handles")
		}
	}
	a, b := open(), open()
	step(a)
	step(b)
	closeModel(a)
	step(b)
	closeModel(b)
	c := open()
	step(c)
	closeModel(c)
}
