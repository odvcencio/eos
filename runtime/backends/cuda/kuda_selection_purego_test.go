//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"bytes"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

func TestKudaSelectionModule(t *testing.T) {
	r := &RoutedQ4{}
	if err := r.loadKudaSelection(); err != nil {
		t.Fatal(err)
	}
	r.kuda.enabled = true
	loads, unloads := 0, 0
	var ptx string
	r.d.load = func(p *uintptr, code string) int32 {
		loads++
		*p = 79
		ptx = code
		return 0
	}
	r.d.function = func(p *uintptr, mod uintptr, name string) int32 {
		if mod != 79 || !strings.Contains(ptx, ".visible .entry "+name+"(") {
			t.Fatalf("missing %s", name)
		}
		if loads == 1 && name == "eos_argmax_rows_finish" {
			return 500
		}
		*p = map[string]uintptr{"eos_argmax_rows": 11, "eos_argmax_rows_parts": 12, "eos_argmax_rows_finish": 13}[name]
		return 0
	}
	r.d.unload = func(mod uintptr) int32 {
		if mod != 79 {
			t.Fatal("invalid module")
		}
		unloads++
		return 0
	}
	if err := r.loadKudaSelection(); err == nil || r.selection != (kudaSelection{}) || unloads != 1 {
		t.Fatalf("partial load leaked: %+v, err %v", r.selection, err)
	}
	for range 2 {
		if err := r.loadKudaSelection(); err != nil {
			t.Fatal(err)
		}
	}
	if loads != 2 || r.selection != (kudaSelection{79, 11, 12, 13}) {
		t.Fatalf("loads %d, got %+v", loads, r.selection)
	}
}

func TestKudaSelectionWorkspace(t *testing.T) {
	for _, tc := range []struct {
		cols      int
		enabled   bool
		wantBytes int
	}{
		{128256, false, 0}, {16384, true, 0}, {16385, true, 4096},
	} {
		const limit = backend.MaxLoopedVerifyTokens
		r := &RoutedQ4{}
		if tc.enabled {
			r.kuda.enabled = true
			r.selection = kudaSelection{79, 11, 12, 13}
		}
		ld := &residentLoopedDevice{model: &ResidentExperts{r: r, vocabRows: tc.cols}, hidden: 64}
		calls := 0
		r.d.alloc = func(dst *uint64, n uintptr) int32 {
			calls++
			*dst = 1024
			if int(n) != 4*limit*(ld.hidden+tc.cols+1)+tc.wantBytes {
				t.Fatalf("%+v: alloc %d", tc, n)
			}
			return 0
		}
		for range 2 {
			if err := ld.reserveVerifierLocked(); err != nil {
				t.Fatal(err)
			}
		}
		v := ld.verify
		if v.ids != 1024+uint64(4*limit*(ld.hidden+tc.cols)) || v.backup != v.ids+4*limit+uint64(tc.wantBytes) || calls != 1 {
			t.Fatalf("%+v: %d allocs, workspace %+v", tc, calls, v)
		}
		if tc.wantBytes != 0 {
			if v.partValues != v.ids+4*limit || v.partIDs != v.partValues+uint64(tc.wantBytes/2) {
				t.Fatalf("split scratch layout: %+v", v)
			}
		} else if v.partValues != 0 || v.partIDs != 0 {
			t.Fatal("unneeded scratch")
		}
	}
}

func TestKudaSelectionLaunch(t *testing.T) {
	for _, tc := range []struct {
		rows, cols int
		fail       uintptr
		want       []uintptr
	}{
		{8, 16384, 0, []uintptr{11}}, {2, 16385, 0, []uintptr{12, 13}},
		{1, 1024, 0, []uintptr{11}}, {1, 1025, 0, []uintptr{12, 13}},
		{8, 128256, 12, []uintptr{12}}, {2, 16385, 13, []uintptr{12, 13}}, {8, 2, 11, []uintptr{11}},
	} {
		r := &RoutedQ4{selection: kudaSelection{79, 11, 12, 13}, launchStream: 77}
		var calls []uintptr
		r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args, extra unsafe.Pointer) int32 {
			calls = append(calls, fn)
			if gx != uint32(tc.rows) || gz != 1 || bx != 256 || by != 1 || bz != 1 || shared != 0 || stream != 77 {
				t.Fatalf("wrong launch geometry or stream for %+v", tc)
			}
			dims := []uint32{uint32(tc.rows), uint32(tc.cols)}
			ptrs := []uint64{16, 32}
			gridY := uint32(1)
			switch fn {
			case 11:
			case 12:
				gridY = kudaArgmaxParts
				ptrs = []uint64{16, 48, 64}
				dims = append(dims, kudaArgmaxParts)
			case 13:
				ptrs = []uint64{48, 64, 32}
				dims[1] = kudaArgmaxParts
			default:
				t.Fatalf("unexpected kernel %d", fn)
			}
			if gy != gridY {
				t.Fatalf("grid.y=%d, want %d", gy, gridY)
			}
			params := unsafe.Slice((*unsafe.Pointer)(args), len(ptrs)+len(dims))
			for i, want := range ptrs {
				if *(*uint64)(params[i]) != want {
					t.Fatalf("kernel %d pointer %d", fn, i)
				}
			}
			for i, want := range dims {
				if *(*uint32)(params[i+len(ptrs)]) != want {
					t.Fatalf("kernel %d dim %d", fn, i)
				}
			}
			if fn == tc.fail {
				return 719
			}
			return 0
		}
		err := r.launchKudaArgmax(16, 32, 48, 64, tc.rows, tc.cols)
		if (err != nil) != (tc.fail != 0) || !slices.Equal(calls, tc.want) ||
			r.stats.KudaArgmax != (tc.rows == 1 && err == nil) || r.stats.KudaVerifyArgmax != (tc.rows > 1 && err == nil) {
			t.Fatalf("%+v: launches %v stats %+v error %v", tc, calls, r.stats, err)
		}
	}
	r := &RoutedQ4{selection: kudaSelection{79, 11, 12, 13}}
	for _, shape := range [][2]int{{0, 8}, {1, 0}, {9, 1}, {8, 16385}, {1, math.MaxInt32 + 1}} {
		if err := r.launchKudaArgmax(16, 32, 0, 0, shape[0], shape[1]); err == nil {
			t.Fatalf("accepted shape %v without scratch", shape)
		}
	}
}

func TestKudaCUDAArgmax(t *testing.T) {
	t.Setenv("EOS_KUDA", "all")
	m := newLoopedTestVocab(t, "q4", 8, 1, 8)
	ld := m.loopedDevice()
	r := m.r
	if err := r.withContext(func() error {
		if err := ld.ensureScratchLocked(); err != nil {
			return err
		}
		const rows, maxWidth = 8, 128256
		x, err := ld.allocFloats(rows * maxWidth)
		if err != nil {
			return err
		}
		out, err := ld.allocFloats(rows + 1)
		if err != nil {
			return err
		}
		values, err := ld.allocFloats(rows * kudaArgmaxParts)
		if err != nil {
			return err
		}
		ids, err := ld.allocFloats(rows * kudaArgmaxParts)
		if err != nil {
			return err
		}
		for _, cols := range []int{1, 2, 31, 255, 256, 257, 1024, 1025, 16384, 16385, 32769, maxWidth} {
			logits := make([]float32, rows*cols)
			var want [rows + 1]int32
			want[rows] = -17
			for i := range rows {
				row := logits[i*cols : (i+1)*cols]
				for j := range row {
					row[j] = -3
				}
				mid := cols / 2
				switch i {
				case 0:
					row[cols-1] = -1
				case 1:
					row[cols-1], row[mid] = -1, -1
				case 2:
					for j := range row {
						row[j] = float32(math.Inf(-1))
					}
				case 3:
					row[cols-1], row[mid] = 0, math.Float32frombits(0x80000000)
				case 4:
					row[cols-1], row[mid] = float32(math.Inf(1)), float32(math.Inf(1))
				case 5:
					row[cols-1] = math.Float32frombits(2)
					row[mid] = math.Float32frombits(1)
				case 6:
					row[cols-1] = float32(math.Inf(1))
					row[0] = float32(math.NaN())
				case 7:
					row[mid] = float32(math.NaN())
					row[cols-1] = -2
				}
				want[i] = loopedHostArgmax(row)
			}
			if err := ld.uploadF32(x, logits); err != nil {
				return err
			}
			var got [rows + 1]int32
			got[rows] = -17
			if err := routedCUDAError("set guard", r.d.upload(out, unsafe.Pointer(&got[0]), unsafe.Sizeof(got))); err != nil {
				return err
			}
			if err := r.launchKudaArgmax(x, out, values, ids, rows, cols); err != nil {
				return err
			}
			if err := routedCUDAError("read winners", r.d.download(unsafe.Pointer(&got[0]), out, unsafe.Sizeof(got))); err != nil {
				return err
			}
			if got != want {
				return fmt.Errorf("%d columns: got %v, want %v", cols, got, want)
			}
			if err := ld.launchArgmax(x, cols); err != nil {
				return err
			}
			var best int32
			if err := routedCUDAError("read greedy", r.d.download(unsafe.Pointer(&best), ld.argmaxOut, 4)); err != nil {
				return err
			}
			if best != want[0] {
				return fmt.Errorf("%d columns: greedy got %d, want %d", cols, best, want[0])
			}
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if s := m.Stats(); !s.KudaArgmax || !s.KudaVerifyArgmax {
		t.Fatal("missing Kuda selection launches")
	}
}

func TestKudaCUDAVerifyWideHead(t *testing.T) {
	t.Setenv("EOS_LOOPED_NO_GRAPH", "0")
	const cols = 32769
	for _, mode := range []string{"0", "1", "all"} {
		t.Run(mode, func(t *testing.T) {
			t.Setenv("EOS_KUDA", mode)
			m := newLoopedTestVocab(t, "q4", 19, 1, cols)
			ld := m.loopedDevice()
			ld.finalSoftcap = 1
			// The last two scores saturate to a tie after softcapping.
			// Omitting the adapter or reducing before the cap changes the winner.
			delta := make([]float32, cols)
			delta[cols-2], delta[cols-1] = 40, 80
			h, err := m.LoadLoopedLoRA(backend.MoELoRAWeights{Projections: []backend.MoELoRAProjection{{
				Layer: -1, Target: backend.MoETargetVocabHead, InDim: 64, OutDim: cols, Rank: 2, Scale: 0.125, DType: "f32",
				AF32: kudaValues(128, 2), BF32: kudaValues(2*cols, 4), BiasDelta: delta,
			}}})
			if err != nil {
				t.Fatal(err)
			}
			if err = m.SetActiveLoopedLoRA(h); err != nil {
				t.Fatal(err)
			}
			rows := make([][]float32, 8)
			for i := range rows {
				rows[i] = kudaValues(64, 5+i)
			}
			if got, err := m.DecodeGreedyLoopedTokenGPU(rows[0], 1); err != nil || got != cols-2 {
				t.Fatalf("greedy %d: %v", got, err)
			}
			if (m.r.selection.module != 0) != (mode == "all") || m.Stats().KudaArgmax != (mode == "all") {
				t.Fatal("wrong greedy selection path")
			}
			before, err := m.SnapshotLoopedStateGPU()
			if err != nil {
				t.Fatal(err)
			}
			for _, count := range []int{2, 8, 5} {
				ids := make([]int32, count)
				rewind, err := m.VerifyLoopedDraftGPU(rows[:count], ids)
				if err != nil || rewind == nil {
					t.Fatalf("verify %d: %v", count, err)
				}
				if s := m.Stats(); s.KudaVerifyArgmax != (mode != "0") || s.KudaVerifyQ4 != (mode != "0") {
					t.Fatal("wrong verifier projection or selection path")
				}
				for _, id := range ids {
					if id != cols-2 {
						t.Fatalf("lost softcap tie: %v", ids)
					}
				}
				if err := rewind(); err != nil {
					t.Fatal(err)
				}
				after, err := m.SnapshotLoopedStateGPU()
				if err != nil || !bytes.Equal(before.Data, after.Data) {
					t.Fatalf("rewind %d: %v", count, err)
				}
			}
			if err := m.SetActiveLoopedLoRA(nil); err != nil {
				t.Fatal(err)
			}
			if err := h.Release(); err != nil {
				t.Fatal(err)
			}
		})
	}
}

// Measure the entire verify-and-rewind cycle. Warm the same graph and
// keep the other Kuda kernels enabled in both cases.
func BenchmarkKudaCUDAVerifyArgmax(b *testing.B) {
	b.Setenv("EOS_KUDA", "1")
	b.Setenv("EOS_LOOPED_NO_GRAPH", "0")
	for _, cols := range []int{8192, 128256} {
		b.Run(fmt.Sprintf("cols=%d", cols), func(b *testing.B) {
			m := newLoopedTestVocab(b, "q4", 19, 1, cols)
			const count = backend.MaxLoopedVerifyTokens
			rows := make([][]float32, count)
			for i := range rows {
				rows[i] = kudaValues(64, 21+i)
			}
			step := func(ids []int32) error {
				rewind, err := m.VerifyLoopedDraftGPU(rows, ids)
				if err != nil {
					return err
				}
				if rewind == nil {
					return fmt.Errorf("verification unavailable")
				}
				return rewind()
			}
			want, ids := make([]int32, count), make([]int32, count)
			if err := step(want); err != nil {
				b.Fatal(err)
			}
			k := m.r.selection
			if k.module == 0 {
				b.Fatal("missing selection module")
			}
			for _, batch := range []bool{false, true} {
				b.Run(fmt.Sprintf("batch=%t", batch), func(b *testing.B) {
					if !batch {
						m.r.selection = kudaSelection{}
						defer func() { m.r.selection = k }()
					}
					m.r.stats.KudaVerifyArgmax = false
					if err := step(ids); err != nil {
						b.Fatal(err)
					}
					if !slices.Equal(ids, want) || m.Stats().KudaVerifyArgmax != batch {
						b.Fatalf("batch=%t: got %v want %v", batch, ids, want)
					}
					for b.Loop() {
						if err := step(ids); err != nil {
							b.Fatal(err)
						}
					}
				})
			}
		})
	}
}
