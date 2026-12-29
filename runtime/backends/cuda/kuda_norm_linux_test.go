//go:build linux && cgo

package cuda

import (
	"context"
	"fmt"
	"math"
	"os"
	"runtime"
	"strings"
	"testing"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/compiler"
	"m31labs.dev/eos/runtime/backend"
)

func kudaNormKernels(t testing.TB, mode string) *FastKernels {
	t.Helper()
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on SM 75 or later")
	}
	t.Setenv("EOS_KUDA", mode)
	k, err := NewFastKernels(nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(k.Close)
	if (k.maps != nil) != (mode == "all") {
		t.Fatal("unexpected Kuda dispatch")
	}
	for _, lanes := range kudaRMSTiles {
		if (k.rmsTiles[lanes] != nil) != (mode == "all") {
			t.Fatalf("unexpected tile dispatch at %d columns", lanes*256)
		}
	}
	if k.maps != nil {
		for i, e := range kudaNormEntries {
			if k.maps.funcs[i] == nil || k.funcs[e.kind] != k.maps.funcs[i] {
				t.Fatalf("missing %s", e.name)
			}
		}
	}
	return k
}

// A zero-value receiver has no runtime. Invalid shapes must return before
// either path looks up a kernel or turns a negative width into an unsigned one.
func TestKudaForwardLaunchBounds(t *testing.T) {
	k := new(FastKernels)
	for _, tc := range []struct {
		rows, d int
		reject  bool
	}{
		{0, 8, false}, {-1, 8, false}, {1, 0, false}, {1, -1, false},
		{1, math.MaxInt32, true}, {65536, 65536, true},
	} {
		for _, err := range []error{
			k.RMSNormFwd(0, 0, 0, 0, 0, tc.rows, tc.d, 0, false),
			k.RMSNormBwd(0, 0, 0, 0, 1, 0, 0, tc.rows, tc.d, false),
			k.LayerNormFwd(0, 0, 0, 0, 0, 0, 0, tc.rows, tc.d, 0, true),
			k.LayerNormBwd(0, 0, 0, 0, 1, 1, 0, 0, 0, tc.rows, tc.d, true),
			k.ResidualRMSNormFwd(0, 0, 0, 0, 0, 0, 0, tc.rows, tc.d, 0, true),
		} {
			if (err != nil) != tc.reject {
				t.Fatalf("shape [%d,%d] error %v", tc.rows, tc.d, err)
			}
		}
	}
	if k.LayerNormBwd(0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, false) == nil ||
		k.LayerNormBwd(0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, false) == nil ||
		k.RMSNormBwd(0, 0, 0, 0, 0, 0, 0, 1, 1, true) == nil {
		t.Fatal("accepted missing saved normalization statistics")
	}
	if math.MaxInt > math.MaxInt32 {
		n := math.MaxInt32
		n++
		for _, err := range []error{
			k.RMSNormFwd(0, 0, 0, 0, 0, n, 1, 0, true),
			k.ResidualRMSNormFwd(0, 0, 0, 0, 0, 0, 0, 1, n, 0, false),
			k.F32ToBF16(0, 0, 0, n), k.BF16ToF32(0, 0, 0, n),
			k.Add(0, 0, 0, 0, n, true), k.AddInplace(0, 0, 0, n, false),
		} {
			if err == nil {
				t.Fatal("accepted a count larger than int32")
			}
		}
	}
}

func TestKudaBF16Conversions(t *testing.T) {
	k := kudaNormKernels(t, "all")
	// Exercise every BF16 encoding at a midpoint and on either side,
	// including subnormals and NaNs whose payload is in the discarded half.
	data := make([]float32, 0, 65536*4+1)
	for i := range 65536 {
		for _, low := range []uint32{0, 0x7fff, 0x8000, 0x8001} {
			data = append(data, math.Float32frombits(uint32(i)<<16|low))
		}
	}
	data = append(data, math.Float32frombits(0xff800001))
	x, err := k.UploadF32(data)
	if err != nil {
		t.Fatal(err)
	}
	defer k.Free(x)
	n := len(data)
	// An odd lane count leaves the upper half of the last word untouched.
	raw := make([]float32, (n+1)/2)
	raw[len(raw)-1] = math.Float32frombits(0x41000000)
	packed, err := k.UploadF32(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer k.Free(packed)
	if err := k.F32ToBF16(k.Stream(), x, packed, n); err != nil {
		t.Fatal(err)
	}
	if err := k.Sync(); err != nil {
		t.Fatal(err)
	}
	if err := k.DownloadF32(raw, packed); err != nil {
		t.Fatal(err)
	}
	if math.Float32bits(raw[len(raw)-1])>>16 != 0x4100 {
		t.Fatal("overwrote guard word")
	}
	for i, f := range data {
		u := math.Float32bits(f)
		hi := u >> 16
		lo := uint16(u)
		if u&0x7fffffff > 0x7f800000 {
			hi |= 64
		} else if lo > 0x8000 || (lo == 0x8000 && hi&1 != 0) {
			hi++
		}
		if got := uint16(math.Float32bits(raw[i/2]) >> (16 * (i % 2))); got != uint16(hi) {
			t.Fatalf("pack %08x got %04x want %04x", u, got, hi)
		}
	}
	// Supply all possible words directly, including signaling NaNs.
	for i := range 32768 {
		raw[i] = math.Float32frombits(uint32(i*2) | uint32(i*2+1)<<16)
	}
	if err := k.CopyF32(packed, raw); err != nil {
		t.Fatal(err)
	}
	if err := k.BF16ToF32(k.Stream(), packed, x, 65536); err != nil {
		t.Fatal(err)
	}
	if err := k.Sync(); err != nil {
		t.Fatal(err)
	}
	if err := k.DownloadF32(data[:65536], x); err != nil {
		t.Fatal(err)
	}
	for i, v := range data[:65536] {
		if math.Float32bits(v) != uint32(i)<<16 {
			t.Fatalf("expand %04x got %08x", i, math.Float32bits(v))
		}
	}
}

func normUpload(t testing.TB, k *FastKernels, data []float32, bf bool) uint64 {
	t.Helper()
	var ptr uint64
	if bf {
		ptr = uploadAsBF16(t, k, data)
	} else {
		var err error
		ptr, err = k.UploadF32(data)
		if err != nil {
			t.Fatal(err)
		}
	}
	t.Cleanup(func() { k.Free(ptr) })
	return ptr
}

func normFixture(t testing.TB, k *FastKernels, rows, cols int, bf bool) (x, delta, w, res, out, inv uint64) {
	n := rows * cols
	a, b := make([]float32, n+1), make([]float32, n+1)
	for i := range n {
		a[i] = float32(i%43-22) / 31
		b[i] = float32(i%23-12) / 53
	}
	a[n], b[n] = 17, -3
	x = normUpload(t, k, a, bf)
	delta = normUpload(t, k, b, bf)
	w = normUpload(t, k, a[:cols], bf)
	res = normUpload(t, k, a, bf)
	out = normUpload(t, k, a, bf)
	inv = normUpload(t, k, make([]float32, rows), false)
	return
}

func TestKudaResidualNormCUDAParity(t *testing.T) {
	cuda, kuda := kudaNormKernels(t, "0"), kudaNormKernels(t, "all")
	for _, cols := range []int{1, 63, 64, 65, 128, 192, 256, 513, 1024, 1025, 1536, 4097} {
		for _, bf := range []bool{false, true} {
			t.Run(fmt.Sprintf("cols%d/bf16=%t", cols, bf), func(t *testing.T) {
				const rows = 5
				run := func(k *FastKernels) []float32 {
					x, delta, w, res, out, inv := normFixture(t, k, rows, cols, bf)
					n := rows * cols
					var values []float32
					read := func(ptr uint64) {
						t.Helper()
						if err := k.Sync(); err != nil {
							t.Fatal(err)
						}
						buf := make([]float32, n+1)
						if bf {
							buf = downloadFromBF16(t, k, ptr, n+1)
						} else if err := k.DownloadF32(buf, ptr); err != nil {
							t.Fatal(err)
						}
						if buf[n] != 17 {
							t.Fatalf("guard changed to %g", buf[n])
						}
						values = append(values, buf...)
					}
					stream := k.Stream()
					if err := k.Add(stream, x, delta, res, n, bf); err != nil {
						t.Fatal(err)
					}
					read(res)
					if err := k.AddInplace(stream, res, delta, n, bf); err != nil {
						t.Fatal(err)
					}
					read(res)
					if err := k.ResidualRMSNormFwd(stream, x, delta, w, res, out, inv, rows, cols, 1e-6, bf); err != nil {
						t.Fatal(err)
					}
					read(res)
					read(out)
					saved := make([]float32, rows)
					if err := k.DownloadF32(saved, inv); err != nil {
						t.Fatal(err)
					}
					values = append(values, saved...)
					if err := k.RMSNormFwd(stream, res, w, res, 0, rows, cols, 1e-6, bf); err != nil {
						t.Fatal(err)
					}
					read(res)
					if err := k.ResidualRMSNormFwd(stream, x, delta, 0, x, out, 0, rows, cols, 1e-6, bf); err != nil {
						t.Fatal(err)
					}
					read(x)
					read(out)
					if err := k.RMSNormFwd(stream, x, 0, out, inv, rows, cols, 1e-6, bf); err != nil {
						t.Fatal(err)
					}
					read(out)
					if err := k.DownloadF32(saved, inv); err != nil {
						t.Fatal(err)
					}
					return append(values, saved...)
				}
				want, got := run(cuda), run(kuda)
				for i, v := range want {
					if math.Float32bits(v) != math.Float32bits(got[i]) {
						t.Fatalf("index %d: CUDA %g Kuda %g", i, v, got[i])
					}
				}
			})
		}
	}
}

func TestKudaMLLNorm(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on SM 75 or later")
	}
	t.Setenv("EOS_KUDA", "0")
	const src = `
pipeline l2(x: f32[T,D]) -> f32[T,D] {return normalize(x)}
pipeline half(x: f16[T,D]) -> f16[T,D] {return normalize(x)}
pipeline rms(x: f32[B,T,D]) -> f32[B,T,D] {return rmsnorm(x)}
pipeline layer(x: f32[B,T,D]) -> f32[B,T,D] {return layernorm(x)}
pipeline layerhalf(x: f16[T,D]) -> f16[T,D] {return layernorm(x)}
`
	b, err := compiler.Build([]byte(src), compiler.Options{KudaPTX: true})
	if err != nil {
		t.Fatal(err)
	}
	bytes, err := eosartifact.EncodeMLL(b.Artifact)
	if err != nil {
		t.Fatal(err)
	}
	mod, err := eosartifact.DecodeMLL(bytes)
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	exec, err := New().Load(ctx, mod, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer exec.(*executor).Close()
	for _, entry := range []string{"l2", "half", "rms", "layer", "layerhalf"} {
		for _, cols := range []int{1, 31, 32, 128, 513, 4096} {
			shape := []int{6, cols}
			if entry == "rms" || entry == "layer" {
				shape = []int{2, 3, cols}
			}
			x := make([]float32, 6*cols)
			for i := cols; i < len(x); i++ {
				x[i] = float32(i%17-8) / 7
			}
			result, err := exec.Run(ctx, backend.Request{Entry: entry, Inputs: map[string]any{"x": backend.NewTensorF32(shape, x)}})
			if err != nil {
				t.Fatal(err)
			}
			if len(result.Outputs) != 1 {
				t.Fatalf("outputs %d", len(result.Outputs))
			}
			for _, o := range result.Outputs {
				got := o.Data.(*backend.Tensor)
				dtype := "f32"
				if entry == "half" || entry == "layerhalf" {
					dtype = "f16"
				}
				if o.Metadata["launch_compiler"] != "offline_ptx" || o.Metadata["device_execution"] != true || got.DType != dtype || len(got.F32) != len(x) {
					t.Fatalf("%s dtype=%s metadata=%v", entry, got.DType, o.Metadata)
				}
				for r := range 6 {
					var sq, mean float64
					center := entry == "layer" || entry == "layerhalf"
					row := x[r*cols : (r+1)*cols]
					if center {
						for _, v := range row {
							mean += float64(v)
						}
						mean /= float64(cols)
					}
					for _, v := range row {
						d := float64(v) - mean
						sq += d * d
					}
					if center {
						sq = sq/float64(cols) + 1e-5
					}
					norm := math.Sqrt(sq)
					if norm == 0 {
						norm = 1
					}
					for c := range cols {
						i := r*cols + c
						want := (float64(x[i]) - mean) / norm
						if diff := math.Abs(float64(got.F32[i]) - want); !(diff <= 2e-6) {
							t.Fatalf("%s width %d [%d] got %g want %g", entry, cols, i, got.F32[i], want)
						}
					}
				}
			}
		}
	}
}

func BenchmarkKudaResidualNorm(b *testing.B) {
	for _, mode := range []string{"0", "all"} {
		b.Run(mode, func(b *testing.B) {
			k := kudaNormKernels(b, mode)
			for _, bf := range []bool{false, true} {
				b.Run(fmt.Sprintf("bf16=%t", bf), func(b *testing.B) {
					const rows, cols = 256, 1024
					x, delta, w, res, out, inv := normFixture(b, k, rows, cols, bf)
					run := func() {
						if err := k.ResidualRMSNormFwd(k.Stream(), x, delta, w, res, out, inv, rows, cols, 1e-6, bf); err != nil {
							b.Fatal(err)
						}
					}
					run()
					if err := k.Sync(); err != nil {
						b.Fatal(err)
					}
					b.ResetTimer()
					for range b.N {
						run()
					}
					if err := k.Sync(); err != nil {
						b.Fatal(err)
					}
				})
			}
		})
	}
}

func TestRowWiseStorageGuards(t *testing.T) {
	rt := new(deviceRuntime)
	for _, in := range []*backend.Tensor{
		backend.NewTensorI32([]int{1, 2}, []int32{1, 2}),
		{DType: "f32", Shape: []int{-1, -1}, F32: []float32{0}},
		{DType: "f32", Shape: []int{1, 2}, F32: []float32{0}},
		{DType: "f32", Shape: []int{math.MaxInt32, math.MaxInt32, 3}},
		{DType: "f32", Shape: []int{1, 1 << 31}},
	} {
		if _, err := rt.runRowWiseKernel(nil, eosartifact.Kernel{}, nil, []*backend.Tensor{in}); err == nil {
			t.Fatalf("accepted invalid row storage: %v", in.Shape)
		}
	}
	empty := backend.NewTensorF32([]int{2, 0, 7}, nil)
	result, err := rt.runRowWiseKernel(nil, eosartifact.Kernel{}, nil, []*backend.Tensor{empty})
	if err != nil || len(result) != 1 || !empty.EqualShape(result[0]) {
		t.Fatalf("empty row result: %v %v", result, err)
	}
	// Warp-per-row CUDA kernel must reject shapes whose row*32 exceeds 32-bit launch math.
	warpProg := &backend.NativeKernelProgram{Compiled: backend.CompiledKernel{Source: "/* eos:warp_per_row */"}}
	oversizedRows := &backend.Tensor{DType: "f32", Shape: []int{134217729, 1}, F32: []float32{}}
	if _, err := rt.runRowWiseKernel(nil, eosartifact.Kernel{}, warpProg, []*backend.Tensor{oversizedRows}); err == nil {
		t.Fatal("accepted oversized warp-per-row shape")
	}
	oversizedRows.Shape = []int{math.MaxInt32/32 + 1, 1}
	if _, err := rt.runRowWiseKernel(nil, eosartifact.Kernel{}, warpProg, []*backend.Tensor{oversizedRows}); err == nil {
		t.Fatal("accepted warp-per-row row count > MaxInt32/32")
	}
}

func TestKudaNormalizeExtremeValuesCUDA(t *testing.T) {
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on a CUDA device")
	}
	h := float32(math.Ldexp(1, 64) - math.Ldexp(1, 40))
	s := float32(5 * math.Ldexp(1, 49))
	const cols = 8
	rows := [][]float32{
		{h, s, s, s, 0, 0, s, 0},
		{math.MaxFloat32, math.MaxFloat32, math.MaxFloat32, math.MaxFloat32, 0, 0, 0, 0},
		{1e-25, 0, 0, 0, 0, 0, 0, 0},
		{0, 0, 0, 0, 0, 0, 0, 0},
		{float32(math.Inf(1)), 1, 0, 0, 0, 0, 0, 0},
		{float32(math.NaN()), 1, 2, 3, 0, 0, 0, 0},
	}
	src := fmt.Sprintf("pipeline n(x: f32[R, C]) -> f32[R, C] { return normalize(x) }\n")
	b, err := compiler.Build([]byte(src), compiler.Options{ModuleName: "kuda_norm_extreme", KudaPTX: true})
	if err != nil {
		t.Fatal(err)
	}
	flat := make([]float32, len(rows)*cols)
	for r, row := range rows {
		copy(flat[r*cols:], row)
	}
	exec, err := New().Load(context.Background(), b.Artifact, nil)
	if err != nil {
		t.Fatal(err)
	}
	res, err := exec.Run(context.Background(), backend.Request{
		Entry:  "n",
		Inputs: map[string]any{"x": backend.NewTensorF32([]int{len(rows), cols}, flat)},
	})
	if err != nil {
		t.Fatal(err)
	}
	var got *backend.Tensor
	for _, v := range res.Outputs {
		got = v.Data.(*backend.Tensor)
	}
	if got == nil {
		t.Fatal("missing normalize output")
	}
	// Row 0: [H, s, s, s, 0, 0, s, 0] -> out[0] ~= 1.
	if diff := math.Abs(float64(got.F32[0]) - 1.0); !(diff <= 1e-5) {
		t.Fatalf("overflow row out[0] = %g, want ~1", got.F32[0])
	}
	// Row 1: [FLT_MAX x4, 0 x4] -> out[0..3] = 0.5.
	for c := range 4 {
		if diff := math.Abs(float64(got.F32[cols+c]) - 0.5); !(diff <= 1e-6) {
			t.Fatalf("maxfloat row out[%d] = %g, want 0.5", c, got.F32[cols+c])
		}
	}
	// Row 2: subnormal [1e-25, 0...] -> out[0] = 1.
	if diff := math.Abs(float64(got.F32[2*cols]) - 1.0); !(diff <= 1e-6) {
		t.Fatalf("subnormal row out[0] = %g, want 1", got.F32[2*cols])
	}
	// Row 3: all zeros -> all zeros.
	for c := range cols {
		if got.F32[3*cols+c] != 0 {
			t.Fatalf("zero row out[%d] = %g, want 0", c, got.F32[3*cols+c])
		}
	}
	// Row 4: [+Inf, 1, 0...] -> [NaN, 0, 0...].
	if !math.IsNaN(float64(got.F32[4*cols])) || got.F32[4*cols+1] != 0 {
		t.Fatalf("inf row = %v, want [NaN, 0...]", got.F32[4*cols:5*cols])
	}
	// Row 5: [NaN, 1, 2, 3...] -> all NaN.
	for c := range cols {
		if !math.IsNaN(float64(got.F32[5*cols+c])) {
			t.Fatalf("nan row out[%d] = %g, want NaN", c, got.F32[5*cols+c])
		}
	}
}

func TestKudaRMSTile(t *testing.T) {
	for cols, want := range map[int]int{767: 0, 768: 3, 1025: 0, 4095: 0, 4096: 16, 4097: 16, 5119: 16, 5120: 20, 6143: 20, 6144: 24, 8191: 24, 8192: 32, 12288: 32, 16384: 32, 16385: 48, 32768: 48} {
		if got := kudaRMSTile(cols); got != want {
			t.Errorf("width %d chose tile %d, want %d", cols, got, want)
		}
	}
}

// A single row has no gradient accumulation ordering differences. With
// several rows only the atomic parameter sums can vary across launches.
func TestKudaNormGradCUDAParity(t *testing.T) {
	cuda, kuda := kudaNormKernels(t, "0"), kudaNormKernels(t, "all")
	for _, cols := range []int{1, 31, 64, 65, 127, 128, 129, 256, 513, 767, 768, 769, 1023, 1024, 1025, 1536, 2048, 3072, 4096, 4097, 5119, 5120, 5121, 6143, 6144, 7168, 8191, 8192, 8193, 11008, 12289, 16384, 16385, 17407, 17408, 24576, 32768, 32769} {
		for _, bf := range []bool{false, true} {
			for _, rows := range []int{1, 5} {
				t.Run(fmt.Sprintf("rows%d/cols%d/bf16=%t", rows, cols, bf), func(t *testing.T) {
					type result struct{ output, mean, inv, dx, dw, db []float32 }
					run := func(k *FastKernels, centered, weighted, biased bool) result {
						n := rows * cols
						stream := k.Stream()
						x, dy, w, out, dx, inv := normFixture(t, k, rows, cols, bf)
						var b, dw, db uint64
						mean := normUpload(t, k, make([]float32, rows), false)
						seed := make([]float32, cols+1)
						for i := range seed {
							seed[i] = 0.125
						}
						if !weighted {
							w = 0
						} else {
							dw = normUpload(t, k, seed, false)
						}
						if biased {
							b = dy
							db = normUpload(t, k, seed, false)
						}
						check := func(err error) {
							t.Helper()
							if err != nil {
								t.Fatal(err)
							}
						}
						read := func(ptr uint64, count int, packed bool) []float32 {
							if ptr == 0 {
								return nil
							}
							if packed {
								return downloadFromBF16(t, k, ptr, count)
							}
							buf := make([]float32, count)
							check(k.DownloadF32(buf, ptr))
							return buf
						}
						if centered {
							check(k.LayerNormFwd(stream, x, w, b, out, mean, inv, rows, cols, 1e-5, bf))
							check(k.LayerNormBwd(stream, dy, x, w, mean, inv, dx, dw, db, rows, cols, bf))
						} else {
							check(k.RMSNormFwd(stream, x, w, out, inv, rows, cols, 1e-5, bf))
							check(k.RMSNormBwd(stream, dy, x, w, inv, dx, dw, rows, cols, bf))
						}
						check(k.Sync())
						r := result{read(out, n+1, bf), read(mean, rows, false), read(inv, rows, false), read(dx, n+1, bf), read(dw, cols+1, false), read(db, cols+1, false)}
						if r.output[n] != 17 || r.dx[n] != 17 || dw != 0 && r.dw[cols] != 0.125 || db != 0 && r.db[cols] != 0.125 {
							t.Fatal("normalization overwrote a guard element")
						}
						if centered {
							// Inference may omit both statistics and reuse its input.
							check(k.LayerNormFwd(stream, x, w, b, x, 0, 0, rows, cols, 1e-5, bf))
							check(k.Sync())
							for i, v := range read(x, n+1, bf) {
								if v != r.output[i] {
									t.Fatalf("in-place layernorm differs at %d", i)
								}
							}
						}
						return r
					}
					for _, flags := range [][3]bool{{true, true, true}, {true, false, false}, {true, false, true}, {true, true, false}, {false, true, false}, {false, false, false}} {
						center, scale, bias := flags[0], flags[1], flags[2]
						a, b := run(cuda, center, scale, bias), run(kuda, center, scale, bias)
						compare := func(name string, x, y []float32, atomic bool) {
							t.Helper()
							if len(x) != len(y) {
								t.Fatalf("%s lengths differ", name)
							}
							for i, v := range x {
								tol := 0.0
								if !bf {
									// Kuda uses FP64 mean accumulation and matched mul.rn/sub.rn
									// rounding in LayerNorm backward (avoiding constant-row drift
									// and width-1 dx residual vs CUDA's FP32 reduction/FMA).
									tol = 2e-6 * (1 + math.Abs(float64(v)))
								}
								if atomic && rows > 1 {
									tol = 2e-6 * (1 + math.Abs(float64(v)))
								}
								if name == "dx" && center && cols == 1 && i < rows*cols && y[i] != 0 {
									t.Fatalf("width-1 LayerNorm dx[%d] = %g, want 0", i, y[i])
								}
								if diff := math.Abs(float64(y[i]) - float64(v)); !(diff <= tol) {
									t.Fatalf("%s[%d] centered=%v scale=%v bias=%v CUDA %g Kuda %g diff %g", name, i, center, scale, bias, v, y[i], diff)
								}
							}
						}
						compare("output", a.output, b.output, false)
						compare("mean", a.mean, b.mean, false)
						compare("inverse", a.inv, b.inv, false)
						compare("dx", a.dx, b.dx, false)
						compare("dw", a.dw, b.dw, true)
						compare("db", a.db, b.db, true)
					}
				})
			}
		}
	}
}

func BenchmarkKudaNormTraining(b *testing.B) {
	for _, mode := range []string{"0", "all"} {
		b.Run(mode, func(b *testing.B) {
			k := kudaNormKernels(b, mode)
			for _, bf := range []bool{false, true} {
				b.Run(fmt.Sprintf("bf16=%t", bf), func(b *testing.B) {
					const rows, cols = 128, 1024
					x, g, w, y, dx, inv := normFixture(b, k, rows, cols, bf)
					mean := normUpload(b, k, make([]float32, rows), false)
					dw := normUpload(b, k, make([]float32, cols), false)
					db := normUpload(b, k, make([]float32, cols), false)
					stream := k.Stream()
					check := func(e error) {
						if e != nil {
							b.Fatal(e)
						}
					}
					measure := func(label string, run func() error) {
						b.Run(label, func(b *testing.B) {
							check(run())
							check(k.Sync())
							b.ResetTimer()
							for range b.N {
								check(run())
							}
							check(k.Sync())
						})
					}
					forward := func() error { return k.LayerNormFwd(stream, x, w, g, y, mean, inv, rows, cols, 1e-5, bf) }
					// A -bench filter may select only LayerNormBwd. Populate
					// its saved statistics outside either timed sub-benchmark.
					check(forward())
					measure("LayerNormFwd", forward)
					measure("LayerNormBwd", func() error { return k.LayerNormBwd(stream, g, x, w, mean, inv, dx, dw, db, rows, cols, bf) })
					check(k.RMSNormFwd(stream, x, w, y, inv, rows, cols, 1e-5, bf))
					measure("RMSNormBwd", func() error { return k.RMSNormBwd(stream, g, x, w, inv, dx, dw, rows, cols, bf) })
				})
			}
		})
	}
}

func TestKudaLayerNormPrecisionAndGuards(t *testing.T) {
	// Reject nondivisible Q/KV head layouts during decoder construction.
	if _, err := NewFastDecoderCUDA(FastDecoderConfig{
		VocabSize: 16, HiddenSize: 128 * 9, IntermediateSize: 128, NumHiddenLayers: 1,
		NumAttentionHeads: 9, NumKeyValueHeads: 8, HeadDim: 128,
	}, FastDecoderLinearWeight{}, nil, nil, FastDecoderLinearWeight{}); err == nil || !strings.Contains(err.Error(), "divisible") {
		t.Fatalf("expected nondivisible head error, got %v", err)
	}
	if os.Getenv("EOS_TEST_KUDA_CUDA") != "1" {
		t.Skip("set EOS_TEST_KUDA_CUDA=1 on a CUDA device")
	}
	k := kudaNormKernels(t, "all")
	stream := k.Stream()
	// Constant row [1, 4096] of 1024.00390625 must center to exact zero.
	const cols = 4096
	constVal := float32(1024.00390625)
	row := make([]float32, cols)
	for i := range row {
		row[i] = constVal
	}
	x := normUpload(t, k, row, false)
	out := normUpload(t, k, make([]float32, cols), false)
	mean := normUpload(t, k, make([]float32, 1), false)
	inv := normUpload(t, k, make([]float32, 1), false)
	if err := k.LayerNormFwd(stream, x, 0, 0, out, mean, inv, 1, cols, 1e-5, false); err != nil {
		t.Fatal(err)
	}
	if err := k.Sync(); err != nil {
		t.Fatal(err)
	}
	gotOut := make([]float32, cols)
	gotMean := make([]float32, 1)
	if err := k.DownloadF32(gotOut, out); err != nil {
		t.Fatal(err)
	}
	if err := k.DownloadF32(gotMean, mean); err != nil {
		t.Fatal(err)
	}
	if gotMean[0] != constVal {
		t.Fatalf("constant row mean = %g, want %g", gotMean[0], constVal)
	}
	for i, v := range gotOut {
		if v != 0 {
			t.Fatalf("constant row out[%d] = %g, want 0", i, v)
		}
	}
	// Width-1 LayerNorm backward with dy=3, w=1.1f, eps=1e-5 must yield dx=0.
	x1 := normUpload(t, k, []float32{2.0}, false)
	w1 := normUpload(t, k, []float32{1.1}, false)
	dy1 := normUpload(t, k, []float32{3.0}, false)
	y1 := normUpload(t, k, make([]float32, 1), false)
	dx1 := normUpload(t, k, make([]float32, 1), false)
	m1 := normUpload(t, k, make([]float32, 1), false)
	iv1 := normUpload(t, k, make([]float32, 1), false)
	if err := k.LayerNormFwd(stream, x1, w1, 0, y1, m1, iv1, 1, 1, 1e-5, false); err != nil {
		t.Fatal(err)
	}
	if err := k.LayerNormBwd(stream, dy1, x1, w1, m1, iv1, dx1, 0, 0, 1, 1, false); err != nil {
		t.Fatal(err)
	}
	if err := k.Sync(); err != nil {
		t.Fatal(err)
	}
	gotDX := make([]float32, 1)
	if err := k.DownloadF32(gotDX, dx1); err != nil {
		t.Fatal(err)
	}
	if gotDX[0] != 0 {
		t.Fatalf("width-1 LayerNorm dx = %g, want 0", gotDX[0])
	}
	// Dense KV cache from another decoder must be rejected.
	dA := &FastDecoderCUDA{}
	dB := &FastDecoderCUDA{}
	c := &FastDecoderKVCache{parent: dA, kCache: 1, vCache: 1, logicalLayers: 1, numKVHeads: 1, headDim: 2, seqLens: []int{0}}
	if _, _, err := dB.forwardCore(nil, []float32{0}, c, false, false, nil); err == nil || !strings.Contains(err.Error(), "another decoder") {
		t.Fatalf("expected cross-decoder KV cache error, got %v", err)
	}
}

// Capture a chain so that host submission latency is amortized across
// kernels. Report elapsed time per backward pass as well as per replay.
func BenchmarkKudaBF16RMSNormGraph(b *testing.B) {
	const rows, chain = 128, 64
	for _, mode := range []string{"0", "all"} {
		b.Run(mode, func(b *testing.B) {
			k := kudaNormKernels(b, mode)
			check := func(err error) {
				if err != nil {
					b.Fatal(err)
				}
			}
			for _, cols := range []int{768, 1024, 1536, 2048, 3072, 4096, 4097, 5120, 6144, 7168, 8192, 11008, 12288, 16384, 16385, 24576, 32768} {
				b.Run(fmt.Sprintf("cols%d", cols), func(b *testing.B) {
					x, dy, w, dx, tmp, inv := normFixture(b, k, rows, cols, true)
					dw := normUpload(b, k, make([]float32, cols), false)
					stream := k.Stream()
					check(k.RMSNormFwd(stream, x, w, tmp, inv, rows, cols, 1e-5, true))
					check(k.Sync())
					// CUDA requires thread-local capture to end on the initiating thread.
					runtime.LockOSThread()
					defer runtime.UnlockOSThread()
					check(k.rt.beginCapture())
					var launchErr error
					for range chain {
						launchErr = k.RMSNormBwd(stream, dy, x, w, inv, dx, dw, rows, cols, true)
						if launchErr != nil {
							break
						}
					}
					graph, err := k.rt.endCapture()
					if graph != nil {
						defer graph.destroy()
					}
					check(launchErr)
					check(err)
					check(k.rt.launchGraph(graph))
					b.ResetTimer()
					for range b.N {
						check(k.rt.launchGraphNoSync(graph))
					}
					check(k.Sync())
					b.StopTimer()
					b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N)/chain, "ns/pass")
				})
			}
		})
	}
}
