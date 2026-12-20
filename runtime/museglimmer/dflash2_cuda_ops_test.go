//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"encoding/binary"
	"math"
	"math/rand"
	"runtime"
	"sort"
	"testing"
	"unsafe"

	"github.com/ebitengine/purego"
)

func dfTestLaunch(d nvfp4Driver, k uintptr, gx, gy, gz, threads uint32, params ...unsafe.Pointer) error {
	err := cudaErr("cuLaunchKernel", d.launch(k, gx, gy, gz, threads, 1, 1, 0, 0, &params[0], 0))
	runtime.KeepAlive(params)
	return err
}

func dfMaxAbs(a, b []float32) float64 {
	if len(a) != len(b) {
		return math.Inf(1)
	}
	mx := 0.0
	for i := range a {
		diff := math.Abs(float64(a[i] - b[i]))
		if diff > mx || math.IsNaN(diff) {
			mx = diff
		}
	}
	return mx
}

func dfF32ToBF16Bytes(x []float32) []byte {
	out := make([]byte, len(x)*2)
	for i, v := range x {
		u := uint16(math.Float32bits(v) >> 16)
		binary.LittleEndian.PutUint16(out[i*2:], u)
	}
	return out
}

func dfBF16Ref(wBytes []byte, x []float32, rows, cols, batch int) []float32 {
	out := make([]float32, batch*rows)
	for b := 0; b < batch; b++ {
		for r := 0; r < rows; r++ {
			var acc float64
			for c := 0; c < cols; c++ {
				u := binary.LittleEndian.Uint16(wBytes[(r*cols+c)*2:])
				wv := math.Float32frombits(uint32(u) << 16)
				acc += float64(wv) * float64(x[b*cols+c])
			}
			out[b*rows+r] = float32(acc)
		}
	}
	return out
}

func dfPackNVFP4Random(rng *rand.Rand, rows, cols int, includeSubnormal bool) (codes, scales []byte, scale2 float32) {
	rowBytes := (cols + 1) / 2
	nGroups := (cols + 15) / 16
	codes = make([]byte, rows*rowBytes)
	scales = make([]byte, rows*nGroups)
	for i := range codes {
		codes[i] = byte(rng.Intn(256))
	}
	for i := range scales {
		if includeSubnormal && i < 16 {
			// Exercise exact UE4M3 subnormal bytes 0x00..0x0f.
			scales[i] = byte(i)
		} else {
			// Normal UE4M3 bytes (0x20..0x58 keep values comfortably finite).
			scales[i] = byte(0x20 + rng.Intn(0x30))
		}
	}
	scale2 = 0.25
	return codes, scales, scale2
}

func dfNVFP4Ref(codes, scales []byte, scale2 float32, x []float32, rows, cols, batch int) []float32 {
	rowBytes := (cols + 1) / 2
	nGroups := (cols + 15) / 16
	out := make([]float32, batch*rows)
	for b := 0; b < batch; b++ {
		for r := 0; r < rows; r++ {
			var acc float64
			for c := 0; c < cols; c++ {
				bv := codes[r*rowBytes+c/2]
				nib := bv & 0xf
				if c&1 == 1 {
					nib = bv >> 4
				}
				wv := DecodeFP4E2M1(nib) * DecodeFP8E4M3(scales[r*nGroups+c/16])
				acc += float64(wv) * float64(x[b*cols+c])
			}
			out[b*rows+r] = float32(acc * float64(scale2))
		}
	}
	return out
}

func TestDFlash2CUDAOpsParity(t *testing.T) {
	lib, d, dev, info, err := openDriver(0)
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer purego.Dlclose(lib)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var ctx uintptr
	if err := cudaErr("retain", d.retain(&ctx, dev)); err != nil {
		t.Skipf("CUDA retain failed: %v", err)
	}
	defer d.release(dev)
	if err := cudaErr("push", d.push(ctx)); err != nil {
		t.Fatalf("push ctx: %v", err)
	}
	defer func() { var p uintptr; _ = d.pop(&p) }()

	ops, err := compileDFlash2CUDAOps(d, info)
	if err != nil {
		t.Fatalf("compileDFlash2CUDAOps: %v", err)
	}
	defer ops.close(d)

	allocUpload := func(raw []byte) uint64 {
		t.Helper()
		var p uint64
		if err := cudaErr("alloc", d.alloc(&p, uintptr(len(raw)))); err != nil {
			t.Fatal(err)
		}
		if err := cudaErr("htoD", d.htoD(p, unsafe.Pointer(&raw[0]), uintptr(len(raw)))); err != nil {
			_ = d.free(p)
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = d.free(p) })
		return p
	}
	allocF32 := func(x []float32) uint64 {
		return allocUpload(unsafe.Slice((*byte)(unsafe.Pointer(&x[0])), len(x)*4))
	}
	allocOut := func(nBytes int) uint64 {
		t.Helper()
		var p uint64
		if err := cudaErr("alloc", d.alloc(&p, uintptr(nBytes))); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = d.free(p) })
		return p
	}
	downloadF32 := func(p uint64, n int) []float32 {
		t.Helper()
		out := make([]float32, n)
		if err := cudaErr("sync", d.sync()); err != nil {
			t.Fatal(err)
		}
		if err := cudaErr("dtoH", d.dtoH(unsafe.Pointer(&out[0]), p, uintptr(n*4))); err != nil {
			t.Fatal(err)
		}
		return out
	}
	downloadI32 := func(p uint64, n int) []int32 {
		t.Helper()
		out := make([]int32, n)
		if err := cudaErr("sync", d.sync()); err != nil {
			t.Fatal(err)
		}
		if err := cudaErr("dtoH", d.dtoH(unsafe.Pointer(&out[0]), p, uintptr(n*4))); err != nil {
			t.Fatal(err)
		}
		return out
	}

	rng := rand.New(rand.NewSource(42))
	randF32 := func(n int) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = float32(rng.NormFloat64() * 0.5)
		}
		return s
	}

	// 1. BF16 GEMM (aligned & odd shape)
	for _, tc := range []struct{ rows, cols, batch int }{{64, 128, 8}, {19, 91, 5}} {
		wf := randF32(tc.rows * tc.cols)
		wb := dfF32ToBF16Bytes(wf)
		x := randF32(tc.batch * tc.cols)
		dW, dX, dO := allocUpload(wb), allocF32(x), allocOut(tc.batch*tc.rows*4)
		r32, c32, b32 := int32(tc.rows), int32(tc.cols), int32(tc.batch)
		if err := dfTestLaunch(d, ops.bf16, uint32((tc.rows+3)/4), 1, 1, 128,
			unsafe.Pointer(&dW), unsafe.Pointer(&dX), unsafe.Pointer(&dO),
			unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&b32)); err != nil {
			t.Fatal(err)
		}
		got := downloadF32(dO, tc.batch*tc.rows)
		want := dfBF16Ref(wb, x, tc.rows, tc.cols, tc.batch)
		if mx := dfMaxAbs(got, want); mx > 1e-4 {
			t.Fatalf("bf16_gemm %v max_abs=%g", tc, mx)
		}
	}

	// 2. NVFP4 GEMM (incl. exact UE4M3 subnormal scale bytes 0x00..0x0f!)
	for _, tc := range []struct{ rows, cols, batch int }{{64, 128, 8}, {19, 91, 5}} {
		codes, scales, s2 := dfPackNVFP4Random(rng, tc.rows, tc.cols, true)
		x := randF32(tc.batch * tc.cols)
		dC, dS, dX, dO := allocUpload(codes), allocUpload(scales), allocF32(x), allocOut(tc.batch*tc.rows*4)
		r32, c32, b32 := int32(tc.rows), int32(tc.cols), int32(tc.batch)
		if err := dfTestLaunch(d, ops.nvfp4, uint32((tc.rows+3)/4), 1, 1, 128,
			unsafe.Pointer(&dC), unsafe.Pointer(&dS), unsafe.Pointer(&s2),
			unsafe.Pointer(&dX), unsafe.Pointer(&dO),
			unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&b32)); err != nil {
			t.Fatal(err)
		}
		got := downloadF32(dO, tc.batch*tc.rows)
		want := dfNVFP4Ref(codes, scales, s2, x, tc.rows, tc.cols, tc.batch)
		if mx := dfMaxAbs(got, want); mx > 1e-4 {
			t.Fatalf("nvfp4_gemm %v max_abs=%g", tc, mx)
		}
	}

	// 3. RMSNorm
	{
		hidden, batch, eps := 137, 6, float32(1e-5)
		x := randF32(batch * hidden)
		w := randF32(hidden)
		dX, dW, dO := allocF32(x), allocF32(w), allocOut(batch*hidden*4)
		h32, b32 := int32(hidden), int32(batch)
		if err := dfTestLaunch(d, ops.rmsnorm, uint32(batch), 1, 1, 256,
			unsafe.Pointer(&dX), unsafe.Pointer(&dW), unsafe.Pointer(&dO),
			unsafe.Pointer(&h32), unsafe.Pointer(&eps), unsafe.Pointer(&b32)); err != nil {
			t.Fatal(err)
		}
		got := downloadF32(dO, batch*hidden)
		want := make([]float32, batch*hidden)
		for b := 0; b < batch; b++ {
			copy(want[b*hidden:], norm(x[b*hidden:(b+1)*hidden], w, float64(eps)))
		}
		if mx := dfMaxAbs(got, want); mx > 1e-5 {
			t.Fatalf("rmsnorm max_abs=%g", mx)
		}
	}

	// 4. Dynamic grouped convolution (side=0 & side=1)
	for _, side := range []int{0, 1} {
		cfg := AssistantConfig{HiddenSize: 64, DFlashConfig: DFlash2Config{ConvGroupSize: 16, ConvKernelSize: 2}}
		batch := 5
		base := randF32(2 * 2 * 64)
		conv := draftConv{base: base}
		xRows := make([][]float32, batch)
		dRows := make([][]float32, batch)
		xFlat := make([]float32, 0, batch*64)
		dStride := 2 * 2 * (64 / 16)
		dFlat := make([]float32, 0, batch*dStride)
		for b := 0; b < batch; b++ {
			xRows[b] = randF32(64)
			dRows[b] = randF32(dStride)
			xFlat = append(xFlat, xRows[b]...)
			dFlat = append(dFlat, dRows[b]...)
		}
		dX, dB, dD, dO := allocF32(xFlat), allocF32(base), allocF32(dFlat), allocOut(batch*64*4)
		h32, g32, k32, s32, b32 := int32(64), int32(16), int32(2), int32(side), int32(batch)
		if err := dfTestLaunch(d, ops.conv, uint32((batch*64+127)/128), 1, 1, 128,
			unsafe.Pointer(&dX), unsafe.Pointer(&dB), unsafe.Pointer(&dD), unsafe.Pointer(&dO),
			unsafe.Pointer(&h32), unsafe.Pointer(&g32), unsafe.Pointer(&k32), unsafe.Pointer(&s32), unsafe.Pointer(&b32)); err != nil {
			t.Fatal(err)
		}
		got := downloadF32(dO, batch*64)
		wantRows := conv.filter(xRows, dRows, side, cfg)
		want := make([]float32, 0, batch*64)
		for _, r := range wantRows {
			want = append(want, r...)
		}
		if mx := dfMaxAbs(got, want); mx > 1e-5 {
			t.Fatalf("dynamic_conv side=%d max_abs=%g", side, mx)
		}
	}

	// 5. SwiGLU
	{
		n := 257
		g, u := randF32(n), randF32(n)
		want := make([]float32, n)
		for i := range want {
			want[i] = g[i] / (1 + float32(math.Exp(-float64(g[i])))) * u[i]
		}
		dG, dU := allocF32(g), allocF32(u)
		n32 := int32(n)
		if err := dfTestLaunch(d, ops.swiglu, uint32((n+127)/128), 1, 1, 128,
			unsafe.Pointer(&dG), unsafe.Pointer(&dU), unsafe.Pointer(&n32)); err != nil {
			t.Fatal(err)
		}
		got := downloadF32(dG, n)
		if mx := dfMaxAbs(got, want); mx > 1e-5 {
			t.Fatalf("swiglu max_abs=%g", mx)
		}
	}

	// 5b. SM80+ Tensor Core dflash_nvfp4_gemm_a16 & dflash_lmhead_topk_s1_a16
	if info.SMMajor >= 8 {
		for _, batch := range []int{1, 2, 7, 8, 15} {
			rows, cols := 128, 128
			c, sc, s2 := dfPackNVFP4Random(rng, rows, cols, true)
			x := randF32(batch * cols)
			dC, dS, dX, dO := allocUpload(c), allocUpload(sc), allocF32(x), allocOut(batch*rows*4)
			r32, c32, b32 := int32(rows), int32(cols), int32(batch)
			if err := dfTestLaunch(d, ops.nvfp4A16, uint32((rows+63)/64), uint32((batch+15)/16), 1, 128,
				unsafe.Pointer(&dC), unsafe.Pointer(&dS), unsafe.Pointer(&s2),
				unsafe.Pointer(&dX), unsafe.Pointer(&dO),
				unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&b32)); err != nil {
				t.Fatal(err)
			}
			got := downloadF32(dO, batch*rows)
			want := dfNVFP4Ref(c, sc, s2, x, rows, cols, batch)
			mx := dfMaxAbs(got, want)
			t.Logf("nvfp4_a16 B=%d max_abs=%g", batch, mx)
			if cos := cosine(got, want); cos < 0.9999 || math.IsNaN(cos) {
				t.Fatalf("nvfp4_a16 B=%d cos=%g max_abs=%g", batch, cos, mx)
			}
		}
		for _, batch := range []int{2, 7, 15} {
			vocab, cols, k, grid := 257, 128, 8, 4
			c, sc, s2 := dfPackNVFP4Random(rng, vocab, cols, true)
			x := randF32(batch * cols)
			dC, dS, dX := allocUpload(c), allocUpload(sc), allocF32(x)
			dS1V, dS1I := allocOut(batch*grid*k*4), allocOut(batch*grid*k*4)
			dOV, dOI := allocOut(batch*k*4), allocOut(batch*k*4)
			v32, c32, b32, k32, g32 := int32(vocab), int32(cols), int32(batch), int32(k), int32(grid)
			if err := dfTestLaunch(d, ops.topk1A16, uint32(grid), 1, 1, 128,
				unsafe.Pointer(&dC), unsafe.Pointer(&dS), unsafe.Pointer(&s2),
				unsafe.Pointer(&dX), unsafe.Pointer(&dS1V), unsafe.Pointer(&dS1I),
				unsafe.Pointer(&v32), unsafe.Pointer(&c32), unsafe.Pointer(&b32), unsafe.Pointer(&k32)); err != nil {
				t.Fatal(err)
			}
			if err := dfTestLaunch(d, ops.topk2, uint32(batch), 1, 1, 128,
				unsafe.Pointer(&dS1V), unsafe.Pointer(&dS1I),
				unsafe.Pointer(&dOV), unsafe.Pointer(&dOI),
				unsafe.Pointer(&g32), unsafe.Pointer(&b32), unsafe.Pointer(&k32)); err != nil {
				t.Fatal(err)
			}
			gotV := downloadF32(dOV, batch*k)
			gotI := downloadI32(dOI, batch*k)
			want := dfNVFP4Ref(c, sc, s2, x, vocab, cols, batch)
			for b := 0; b < batch; b++ {
				maxErr := float32(0)
				for j := 0; j < k; j++ {
					id := int(gotI[b*k+j])
					if id < 0 || id >= vocab {
						t.Fatalf("topk_a16 bad id %d", id)
					}
					if diff := float32(math.Abs(float64(gotV[b*k+j] - want[b*vocab+id]))); diff > maxErr {
						maxErr = diff
					}
				}
				if maxErr > 0.25 {
					t.Fatalf("topk_a16 B=%d b=%d maxErr=%g", batch, b, maxErr)
				}
			}
			t.Logf("topk_a16 B=%d OK (top0 b=0 id=%d v=%g)", batch, gotI[0], gotV[0])
		}
	}

	// 6. Non-causal GQA (batch=1, 4, 8) against draftLayer.attentionRows exact Go ref.
	for _, batch := range []int{1, 4, 8} {
		nQ, nKV, hd := 4, 2, 32
		eps, theta := float32(1e-5), float32(500000)
		q := randF32(batch * nQ * hd)
		k := randF32((batch + 1) * nKV * hd)
		v := randF32((batch + 1) * nKV * hd)
		qn := randF32(hd)
		kn := randF32(hd)

		// Compute Go reference matching draftLayer.attentionRows.
		group := nQ / nKV
		scale := 1.0 / math.Sqrt(float64(hd))
		kCopy := make([][]float32, batch+1)
		for pos := 0; pos <= batch; pos++ {
			row := append([]float32(nil), k[pos*nKV*hd:(pos+1)*nKV*hd]...)
			for i := 0; i < len(row); i += hd {
				sub := row[i : i+hd]
				copy(sub, norm(sub, kn, float64(eps)))
				draftRoPEAt(sub, float64(theta), pos)
			}
			kCopy[pos] = row
		}
		want := make([]float32, batch*nQ*hd)
		scores := make([]float64, batch+1)
		for pos := 0; pos < batch; pos++ {
			for head := 0; head < nQ; head++ {
				off := (head / group) * hd
				qr := append([]float32(nil), q[(pos*nQ+head)*hd:(pos*nQ+head+1)*hd]...)
				qr = norm(qr, qn, float64(eps))
				draftRoPEAt(qr, float64(theta), pos+1)
				mx := math.Inf(-1)
				for kr := 0; kr <= batch; kr++ {
					var s float64
					for j := 0; j < hd; j++ {
						s += float64(qr[j]) * float64(kCopy[kr][off+j])
					}
					scores[kr] = s * scale
					mx = math.Max(mx, scores[kr])
				}
				var tot float64
				for kr := range scores {
					scores[kr] = math.Exp(scores[kr] - mx)
					tot += scores[kr]
				}
				dst := want[(pos*nQ+head)*hd : (pos*nQ+head+1)*hd]
				for kr := range scores {
					p := float32(scores[kr] / tot)
					for j := 0; j < hd; j++ {
						dst[j] += p * v[kr*nKV*hd+off+j]
					}
				}
			}
		}

		dQ, dK, dV := allocF32(q), allocF32(k), allocF32(v)
		dQN, dKN := allocF32(qn), allocF32(kn)
		dO := allocOut(batch * nQ * hd * 4)
		nq32, nkv32, hd32, b32 := int32(nQ), int32(nKV), int32(hd), int32(batch)
		if err := dfTestLaunch(d, ops.attention, uint32(nQ), uint32(batch), 1, 128,
			unsafe.Pointer(&dQ), unsafe.Pointer(&dK), unsafe.Pointer(&dV),
			unsafe.Pointer(&dQN), unsafe.Pointer(&dKN), unsafe.Pointer(&dO),
			unsafe.Pointer(&nq32), unsafe.Pointer(&nkv32), unsafe.Pointer(&hd32),
			unsafe.Pointer(&eps), unsafe.Pointer(&theta), unsafe.Pointer(&b32)); err != nil {
			t.Fatal(err)
		}
		got := downloadF32(dO, batch*nQ*hd)
		if mx := dfMaxAbs(got, want); mx > 1e-4 {
			t.Fatalf("noncausal_gqa batch=%d max_abs=%g", batch, mx)
		}
	}

	// 7. Batched NVFP4 LM-head top-16 (vocab=1003, hidden=128, batch=5).
	{
		vocab, hidden, batch, k := 1003, 128, 5, 16
		numBlocks := 17
		codes, scales, s2 := dfPackNVFP4Random(rng, vocab, hidden, true)
		h := randF32(batch * hidden)
		dC, dS, dH := allocUpload(codes), allocUpload(scales), allocF32(h)
		dS1V, dS1I := allocOut(batch*numBlocks*k*4), allocOut(batch*numBlocks*k*4)
		dOV, dOI := allocOut(batch*k*4), allocOut(batch*k*4)
		v32, h32, b32, k32, nb32 := int32(vocab), int32(hidden), int32(batch), int32(k), int32(numBlocks)
		if err := dfTestLaunch(d, ops.topk1, uint32(numBlocks), 1, 1, 128,
			unsafe.Pointer(&dC), unsafe.Pointer(&dS), unsafe.Pointer(&s2),
			unsafe.Pointer(&dH), unsafe.Pointer(&dS1V), unsafe.Pointer(&dS1I),
			unsafe.Pointer(&v32), unsafe.Pointer(&h32), unsafe.Pointer(&b32), unsafe.Pointer(&k32)); err != nil {
			t.Fatal(err)
		}
		if err := dfTestLaunch(d, ops.topk2, uint32(batch), 1, 1, 128,
			unsafe.Pointer(&dS1V), unsafe.Pointer(&dS1I),
			unsafe.Pointer(&dOV), unsafe.Pointer(&dOI),
			unsafe.Pointer(&nb32), unsafe.Pointer(&b32), unsafe.Pointer(&k32)); err != nil {
			t.Fatal(err)
		}
		gotV := downloadF32(dOV, batch*k)
		gotI := downloadI32(dOI, batch*k)
		wantAll := dfNVFP4Ref(codes, scales, s2, h, vocab, hidden, batch)
		type cand struct {
			id  int32
			val float32
		}
		for b := 0; b < batch; b++ {
			cands := make([]cand, vocab)
			for r := 0; r < vocab; r++ {
				cands[r] = cand{int32(r), wantAll[b*vocab+r]}
			}
			sort.Slice(cands, func(i, j int) bool {
				if cands[i].val != cands[j].val {
					return cands[i].val > cands[j].val
				}
				return cands[i].id < cands[j].id
			})
			for j := 0; j < k; j++ {
				dv := math.Abs(float64(gotV[b*k+j] - cands[j].val))
				if dv > 1e-4 {
					t.Fatalf("topk b=%d j=%d val got=%g want=%g (id got=%d want=%d)", b, j, gotV[b*k+j], cands[j].val, gotI[b*k+j], cands[j].id)
				}
				if gotI[b*k+j] != cands[j].id {
					// Tolerate near-exact FP ties.
					if math.Abs(float64(wantAll[b*vocab+int(gotI[b*k+j])]-cands[j].val)) > 1e-5 {
						t.Fatalf("topk b=%d j=%d id got=%d want=%d", b, j, gotI[b*k+j], cands[j].id)
					}
				}
			}
		}
	}
}
