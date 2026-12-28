//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"math"
	"os"
	"reflect"
	"slices"
	"strings"
	"testing"
	"unsafe"
)

func TestKudaLoopedModule(t *testing.T) {
	r := &RoutedQ4{}
	if err := r.loadKudaLooped(); err != nil {
		t.Fatal(err)
	}
	r.kuda.enabled = true
	r.kuda.standalone = true
	var loads, unloads int
	r.d.load = func(mod *uintptr, code string) int32 {
		if code == "" || !strings.Contains(code, ".visible .entry eos_adamw(") {
			t.Fatal("missing embedded PTX")
		}
		if !strings.Contains(code, ".visible .entry eos_q4_matvec_batch(\n") || !strings.Contains(code, ".param .u32 kd_batch\n)") {
			t.Fatal("missing batched vocabulary projection")
		}
		for _, name := range []string{"eos_q4_gate_indexed", "eos_q4_matvec_indexed"} {
			if !strings.Contains(code, ".visible .entry "+name+"(\n") {
				t.Fatalf("missing indexed entry %s", name)
			}
		}
		// The driver copies the descriptor array by value. Check its full
		// size even if a launch only uses two of the five slots.
		for name, size := range map[string]uintptr{
			"eos_lora_input_q4_block_grouped":   unsafe.Sizeof([5]kudaLoRAQ4Input{}),
			"eos_lora_output_q4_grouped":        unsafe.Sizeof([5]kudaLoRAQ4Output{}),
			"eos_lora_input_bf16_block_grouped": unsafe.Sizeof([5]kudaLoRAInput{}),
			"eos_lora_output_bf16_grouped":      unsafe.Sizeof([5]kudaLoRAOutput{}),
			"eos_lora_input_block_grouped":      unsafe.Sizeof([5]kudaLoRAInput{}),
			"eos_lora_output_grouped":           unsafe.Sizeof([5]kudaLoRAOutput{}),
			"eos_router_bias_grouped":           unsafe.Sizeof([5]kudaBiasJob{}),
			"eos_kv_dynamic1_rows_grouped":      unsafe.Sizeof([5]kudaKVDynamic1{}),
			"eos_kv_dynamic2_rows_grouped":      unsafe.Sizeof([5]kudaKVDynamic2{}),
			"eos_kv_dynamic4_rows_grouped":      unsafe.Sizeof([5]kudaKVDynamic4{}),
			"eos_kv_static2_rows_grouped":       unsafe.Sizeof([5]kudaKVStatic{}),
			"eos_kv_static4_rows_grouped":       unsafe.Sizeof([5]kudaKVStatic{}),
			"eos_q4_matvec_grouped":             unsafe.Sizeof([5]kudaQ4Projection{}),
			"eos_f32_matvec_grouped":            unsafe.Sizeof([5]kudaF32Projection{}),
			"eos_rms4_grouped":                  unsafe.Sizeof([5]kudaRMSJob{}),
			"eos_copy_words_grouped":            unsafe.Sizeof([5]kudaCopyJob{}),
			"eos_fill_words_grouped":            unsafe.Sizeof([5]kudaFillJob{}),
		} {
			want := fmt.Sprintf(".visible .entry %s(\n    .param .align 8 .b8 kd_jobs[%d]", name, size)
			if !strings.Contains(code, want) {
				t.Fatalf("expected grouped argument %q", want)
			}
		}
		loads++
		*mod = 42
		return 0
	}
	r.d.unload = func(mod uintptr) int32 {
		if mod != 42 {
			t.Fatalf("unload %d", mod)
		}
		unloads++
		return 0
	}
	r.d.function = func(fn *uintptr, mod uintptr, name string) int32 {
		if mod != 42 {
			t.Fatalf("module %d", mod)
		}
		if name == "eos_rms4" && loads == 1 {
			return 500
		}
		*fn = map[string]uintptr{
			"eos_sconv2_add": 2, "eos_sconv4_add": 4, "eos_adamw": 5,
			"eos_q4_matvec_grouped": 6, "eos_q4_matvec": 7,
			"eos_f32_matvec": 8, "eos_rms4_grouped": 9, "eos_rms4": 10,
			"eos_copy_words_grouped": 11, "eos_fill_words_grouped": 12,
			"eos_f32_matvec_grouped":       13,
			"eos_kv_dynamic1_rows_grouped": 14, "eos_kv_dynamic2_rows_grouped": 15,
			"eos_kv_dynamic4_rows_grouped": 16, "eos_kv_static2_rows_grouped": 17,
			"eos_kv_static4_rows_grouped": 18, "eos_advance": 19,
			"eos_q4_matvec_batch": 20,
			"eos_q4_gate_indexed": 21, "eos_q4_matvec_indexed": 22,
			"eos_router_bias_grouped":      23,
			"eos_lora_input_block_grouped": 24, "eos_lora_output_grouped": 25,
			"eos_lora_input_bf16_block_grouped": 26, "eos_lora_output_bf16_grouped": 27,
			"eos_moe_sconv2_add": 28, "eos_moe_sconv4_add": 29,
			"eos_lora_input_q4_block_grouped": 30, "eos_lora_output_q4_grouped": 31,
		}[name]
		return 0
	}
	if err := r.loadKudaLooped(); err == nil || r.kuda.module != 0 || r.kuda.sconv2 != 0 || unloads != 1 {
		t.Fatalf("partial load: %+v, %v, unloads %d", r.kuda, err, unloads)
	}
	for range 2 {
		if err := r.loadKudaLooped(); err != nil {
			t.Fatal(err)
		}
	}
	want := kudaLooped{
		enabled: true, standalone: true, module: 42,
		sconv2: 2, sconv4: 4, adamW: 5, mix2: 28, mix4: 29, q4Group: 6, q4: 7, f32: 8,
		rms4Group: 9, rms4: 10, copyGroup: 11, fillGroup: 12, f32Group: 13, kv: kudaKVKernels{14, 15, 16, 17, 18}, advance: 19, q4Batch: 20, q4Gate: 21, q4Indexed: 22, biasGroup: 23,
		loraF32: kudaLoRAKernels{24, 25}, loraBF16: kudaLoRAKernels{26, 27}, loraQ4: kudaLoRAKernels{30, 31},
	}
	if loads != 2 || r.kuda != want {
		t.Fatalf("loads %d, %+v", loads, r.kuda)
	}
}

func TestKudaLoopedLaunch(t *testing.T) {
	r := &RoutedQ4{launchStream: 17}
	ld := &residentLoopedDevice{model: &ResidentExperts{r: r}, kStaticSconv: 11, kVecAdd: 12}
	for _, tc := range []struct {
		kernel         int
		enabled, trace bool
		weights, state uint64
		want           []uintptr
	}{
		{2, false, false, 2, 3, []uintptr{11, 12}},
		{2, true, false, 2, 3, []uintptr{2}},
		{4, true, false, 2, 3, []uintptr{4}},
		{3, true, false, 2, 3, []uintptr{11, 12}},
		{4, true, true, 2, 3, []uintptr{11, 12}},
		{4, true, false, 0, 3, []uintptr{11, 12}},
	} {
		r.kuda = kudaLooped{}
		r.stats = RoutedQ4Stats{}
		if tc.enabled {
			r.kuda = kudaLooped{enabled: true, sconv2: 2, sconv4: 4}
		}
		var calls []uintptr
		r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args, extra unsafe.Pointer) int32 {
			calls = append(calls, fn)
			if gx != 2 || gy != 1 || gz != 1 || bx != 256 || by != 1 || bz != 1 || shared != 0 || stream != 17 {
				t.Fatal("launch geometry or stream changed")
			}
			if fn == 2 || fn == 4 {
				p := unsafe.Slice((*unsafe.Pointer)(args), 7)
				for i, want := range []uint64{1, 2, 3, 4, 6} {
					if got := *(*uint64)(p[i]); got != want {
						t.Fatalf("arg %d = %d, want %d", i, got, want)
					}
				}
				if *(*float32)(p[5]) != 1/float32(math.Sqrt(float64(tc.kernel+1))) || *(*uint32)(p[6]) != 257 {
					t.Fatal("scale or length")
				}
			}
			return 0
		}
		if err := ld.launchSConvAdd(1, tc.weights, tc.state, 4, 5, 6, 257, tc.kernel, tc.trace); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(calls, tc.want) || r.stats.KudaSConv != (len(calls) == 1) {
			t.Fatalf("%+v: got %v", tc, calls)
		}
	}
	r.kuda = kudaLooped{enabled: true, sconv4: 4}
	if err := ld.launchSConvAdd(1, 2, 0, 4, 5, 6, 257, 4, false); err == nil {
		t.Fatal("accepted missing history")
	}
}

func kudaWorkspace(t testing.TB) (*RoutedQ4, *residentLoopedDevice) {
	t.Helper()
	if os.Getenv("EOS_TEST_LOOPED_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_LOOPED_MOE_CUDA=1 on a CUDA device")
	}
	t.Setenv("EOS_KUDA", "1")
	r, err := openCUDAWorkspace(0)
	if err != nil {
		t.Fatal(err)
	}
	m := &ResidentExperts{r: r}
	t.Cleanup(func() {
		clearLoopedTrainDevice(m)
		if err := r.Close(); err != nil {
			t.Error(err)
		}
	})
	if !r.kuda.enabled {
		t.Fatal("Kuda opt-in ignored")
	}
	return r, &residentLoopedDevice{model: m}
}

func kudaValues(n, seed int) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = float32((i*19+seed*13)%41-20) / 23
	}
	return x
}

func TestKudaCUDASConvAdd(t *testing.T) {
	r, ld := kudaWorkspace(t)
	err := r.withContext(func() error {
		if err := r.loadKudaLooped(); err != nil {
			return err
		}
		for _, width := range []int{2, 4} {
			for _, n := range []int{1, 255, 256, 257, 3584} {
				w := kudaValues(width*n, 1)
				state := kudaValues((width-1)*n, 2)
				residual := kudaValues(n, 3)
				guard := float32(-12345)
				alloc := func(x []float32) uint64 {
					ptr, err := ld.uploadF32Slice(append(slices.Clone(x), guard))
					if err != nil {
						t.Fatal(err)
					}
					return ptr
				}
				dW, dState, dResidual := alloc(w), alloc(state), alloc(residual)
				out := alloc(make([]float32, n))
				for step := range 4 {
					x := kudaValues(n, step+4)
					if err := ld.launchSConvAdd(alloc(x), dW, dState, dResidual, 0, out, n, width, false); err != nil {
						return err
					}
					got, err := ld.downloadF32(n+1, out)
					if err != nil {
						return err
					}
					gotState, err := ld.downloadF32(len(state)+1, dState)
					if err != nil {
						return err
					}
					if got[n] != guard || gotState[len(state)] != guard {
						t.Fatalf("wrote past tail: width=%d n=%d", width, n)
					}
					for i, v := range x {
						st := state[i*(width-1) : (i+1)*(width-1)]
						conv := float32(0)
						for j, h := range st {
							conv += w[i*width+j] * h
						}
						conv += w[(i+1)*width-1] * v
						want := residual[i] + (conv+v)*(1/float32(math.Sqrt(float64(width+1))))
						if !(math.Abs(float64(got[i]-want)) <= 1e-6) {
							t.Fatalf("width=%d n=%d step=%d i=%d: got %g want %g", width, n, step, i, got[i], want)
						}
						copy(st, st[1:])
						st[len(st)-1] = v
					}
					if !slices.Equal(gotState[:len(state)], state) {
						t.Fatalf("history: width=%d n=%d step=%d", width, n, step)
					}
				}
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

func TestKudaCUDAAdamW(t *testing.T) {
	r, ld := kudaWorkspace(t)
	for _, n := range []int{1, 127, 128, 129, 257, 4097, 7} {
		p, g, m, v := kudaValues(n, 4), kudaValues(n, 5), make([]float32, n), make([]float32, n)
		g[0] = 0
		wantP, wantM, wantV := slices.Clone(p), slices.Clone(m), slices.Clone(v)
		for step := 1; step <= 4; step++ {
			eps := float32(1e-8)
			if step == 1 {
				eps = 0
			}
			bc1, bc2 := loopedAdamWBiasCorrections(0.9, 0.999, step)
			loopedAdamWStep(wantP, g, wantM, wantV, 0.01, 0.9, 0.999, eps, 0.03, bc1, bc2)
			if err := ld.model.AdamWUpdate(p, g, m, v, 0.01, 0.9, 0.999, eps, 0.03, step); err != nil {
				t.Fatal(err)
			}
			if !r.Stats().KudaAdamW || r.kuda.adamW == 0 || ld.model.loopedTrainDevice().tried {
				t.Fatal("expected Kuda optimizer without the LoRA module")
			}
			for j, pair := range [][2][]float32{{p, wantP}, {m, wantM}, {v, wantV}} {
				for i, x := range pair[0] {
					if !(math.Abs(float64(x-pair[1][i])) <= 1e-6) {
						t.Fatalf("n=%d step=%d buffer=%d i=%d: got %g want %g", n, step, j, i, x, pair[1][i])
					}
				}
			}
		}
	}
}

func TestKudaCUDALoopedParity(t *testing.T) {
	t.Setenv("EOS_KUDA", "1")
	kd := newLoopedTestBlock(t, "q4", 17, 2, 8, 2)
	if kd.r.kuda.module == 0 {
		t.Fatal("Kuda module missing")
	}
	t.Setenv("EOS_KUDA", "0")
	ref := newLoopedTestBlock(t, "q4", 17, 2, 8, 2)
	if ref.r.kuda.module != 0 {
		t.Fatal("Kuda enabled by default")
	}
	for _, model := range []*ResidentExperts{ref, kd} {
		ld := model.loopedDevice()
		if err := model.r.withContext(func() error {
			if err := loadKudaControls(ld, &ld.layers[0], 64, [3]int{2, 2, 2}); err != nil {
				return err
			}
			for i, layer := range ld.layers {
				ld.layers[i].qkClip = 0.8
				for j, ptr := range []uint64{layer.kStaticW, layer.vStaticW, layer.ksconv, layer.vsconv} {
					if ptr != 0 {
						if err := ld.uploadF32(ptr, kudaValues(64, 9+i+j)); err != nil {
							return err
						}
					}
				}
				if err := ld.uploadF32(layer.attnSconv, kudaValues(128, i+2)); err != nil {
					return err
				}
				if err := ld.uploadF32(layer.mlpSconv, kudaValues(128, i+3)); err != nil {
					return err
				}
			}
			return nil
		}); err != nil {
			t.Fatal(err)
		}
	}
	// Returning full logits takes a direct path. Use greedy decoding to
	// check capture and reuse before comparing traces inside a block.
	var exec uintptr
	for step := range 2 {
		row := kudaValues(64, step+22)
		want, err := ref.DecodeGreedyLoopedTokenGPU(row, 2)
		if err != nil {
			t.Fatal(err)
		}
		got, err := kd.DecodeGreedyLoopedTokenGPU(row, 2)
		if err != nil || got != want || !kd.r.Stats().KudaSConv || !kd.r.Stats().KudaGroupedQ4 || !kd.r.Stats().KudaGroupedRMS || !kd.r.Stats().KudaGroupedF32 || !kd.r.Stats().KudaKV {
			t.Fatalf("greedy step %d: got %d, want %d, SConv=%t, grouped=%t, rms=%t, controls=%t, kv=%t, mix=%t, err=%v", step, got, want, kd.r.Stats().KudaSConv, kd.r.Stats().KudaGroupedQ4, kd.r.Stats().KudaGroupedRMS, kd.r.Stats().KudaGroupedF32, kd.r.Stats().KudaKV, kd.r.Stats().KudaExpertMix, err)
		}
		ld := kd.loopedDevice()
		if os.Getenv("EOS_LOOPED_NO_GRAPH") == "1" {
			if len(ld.graphs) != 0 {
				t.Fatal("graph cached with replay disabled")
			}
		} else if ld.devCountersActive() && kd.r.decodeGraphs != nil {
			cached := ld.graphs[loopedGraphKey{mode: 1, maxPass: 2, activeLoRA: ld.active}]
			if ld.captureFailed || cached == 0 || step > 0 && cached != exec {
				t.Fatalf("greedy step %d: captureFailed=%t, graph %d, previous %d", step, ld.captureFailed, cached, exec)
			}
			exec = cached
		}
		if got, want := kd.r.Stats().KudaExpertMix, exec == 0; got != want {
			t.Fatalf("greedy step %d: graph=%d, mix=%t, want %t", step, exec, got, want)
		}
	}
	if exec != 0 {
		t.Log("reused Kuda greedy decode graph")
	}
	for step := range 22 {
		row := kudaValues(64, step)
		var logits [2][8]float32
		var traces [2]any
		for i, model := range []*ResidentExperts{ref, kd} {
			var err error
			if step == 4 || step == 18 {
				traces[i], err = model.ForwardLoopedTokenTraceGPU(row, true, logits[i][:], 2, 0, true)
			} else {
				_, err = model.ForwardLoopedTokenGPU(row, true, logits[i][:], 2)
			}
			if err != nil {
				t.Fatal(err)
			}
		}
		if logits[0] != logits[1] || !reflect.DeepEqual(traces[0], traces[1]) {
			t.Fatalf("token %d changed logits or trace", step)
		}
	}
	if !kd.r.Stats().KudaExpertMix {
		t.Fatal("direct forward did not use Kuda expert mix")
	}
	got, err := kd.SnapshotLoopedStateGPU()
	if err != nil {
		t.Fatal(err)
	}
	want, err := ref.SnapshotLoopedStateGPU()
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatal("Kuda changed the recurrent state")
	}
}

// A batch includes one final synchronous download. Both variants use the
// same allocations, shapes and stream. Initialization and JIT are untimed.
func BenchmarkKudaCUDASConvAdd(b *testing.B) {
	const n = 3584
	for _, width := range []int{2, 4} {
		for _, useKuda := range []bool{false, true} {
			b.Run(fmt.Sprintf("taps=%d/kuda=%t", width, useKuda), func(b *testing.B) {
				b.Setenv("EOS_KUDA", map[bool]string{false: "0", true: "1"}[useKuda])
				m := newLoopedTestVocab(b, "q4", 17, 2, 8)
				r, ld := m.r, m.loopedDevice()
				if (r.kuda.module != 0) != useKuda {
					b.Fatal("unexpected kernel selection")
				}
				err := r.withContext(func() error {
					alloc := func(size, seed int) uint64 {
						ptr, err := ld.uploadF32Slice(kudaValues(size, seed))
						if err != nil {
							b.Fatal(err)
						}
						return ptr
					}
					x, w, state := alloc(n, 1), alloc(n*width, 2), alloc(n*(width-1), 3)
					residual, tmp, out := alloc(n, 4), alloc(n, 5), alloc(n, 6)
					run := func(count int) error {
						for range count {
							if err := ld.launchSConvAdd(x, w, state, residual, tmp, out, n, width, false); err != nil {
								return err
							}
						}
						_, err := ld.downloadF32(1, out)
						return err
					}
					if err := run(10); err != nil {
						return err
					}
					b.ResetTimer()
					err := run(b.N)
					b.StopTimer()
					return err
				})
				if err != nil {
					b.Fatal(err)
				}
			})
		}
	}
}

// Measure a complete greedy token on the small recurrent Q4 fixture.
func BenchmarkKudaCUDALoopedToken(b *testing.B) {
	for _, useKuda := range []bool{false, true} {
		b.Run(fmt.Sprintf("kuda=%t", useKuda), func(b *testing.B) {
			b.Setenv("EOS_KUDA", map[bool]string{false: "0", true: "1"}[useKuda])
			m := newLoopedTestVocab(b, "q4", 17, 2, 257)
			if (m.r.kuda.module != 0) != useKuda {
				b.Fatal("unexpected kernel selection")
			}
			row := kudaValues(64, 1)
			for range 20 {
				if _, err := m.DecodeGreedyLoopedTokenGPU(row, 2); err != nil {
					b.Fatal(err)
				}
			}
			b.ResetTimer()
			for range b.N {
				if _, err := m.DecodeGreedyLoopedTokenGPU(row, 2); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
