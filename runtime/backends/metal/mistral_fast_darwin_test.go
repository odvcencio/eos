//go:build darwin && cgo

package metal

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/moecache"
)

func mfMetalE2M1(n byte) float64 {
	lut := [16]float64{0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6}
	return lut[n&15]
}

func mfMetalScale(s byte, format int) float64 {
	if format == 3 {
		e, m := s>>3, s&7
		if e == 0 {
			return float64(m) * 0.001953125
		}
		return (1.0 + float64(m)*0.125) * math.Ldexp(1.0, int(e)-7)
	}
	if s == 0 {
		return math.Ldexp(1.0, -126)
	}
	return math.Ldexp(1.0, int(s)-127)
}

func mfMetalPack(rng *rand.Rand, format, rows, cols int) ([]byte, []float64) {
	ref := make([]float64, rows*cols)
	if format == 0 {
		p := make([]byte, rows*cols*4)
		for i := range ref {
			v := float32(rng.NormFloat64() * 0.5)
			ref[i] = float64(v)
			binary.LittleEndian.PutUint32(p[i*4:], math.Float32bits(v))
		}
		return p, ref
	}
	stride := (cols + 1) / 2
	shift := 4
	if format == 4 {
		shift = 5
	}
	sStride := 1 + ((cols - 1) >> shift)
	p := make([]byte, rows*stride+rows*sStride)
	for r := 0; r < rows; r++ {
		for c := 0; c < stride; c++ {
			p[r*stride+c] = byte(rng.Intn(256))
		}
		for g := 0; g < sStride; g++ {
			if format == 3 {
				if g < 8 {
					p[rows*stride+r*sStride+g] = byte(g)
				} else {
					p[rows*stride+r*sStride+g] = byte(0x28 + rng.Intn(0x28))
				}
			} else {
				p[rows*stride+r*sStride+g] = byte(0x78 + rng.Intn(10))
			}
		}
		for c := 0; c < cols; c++ {
			bv := p[r*stride+c/2]
			nib := bv & 15
			if c&1 == 1 {
				nib = bv >> 4
			}
			ref[r*cols+c] = mfMetalE2M1(nib) * mfMetalScale(p[rows*stride+r*sStride+(c>>shift)], format)
		}
	}
	return p, ref
}

func TestMistralMetalFastParityAndBench(t *testing.T) {
	p, err := NewMistralProjector(0)
	if err != nil {
		t.Skipf("Metal unavailable: %v", err)
	}
	defer p.Close()
	rng := rand.New(rand.NewSource(42))
	for _, format := range []int{3, 4} {
		rows, cols, batch := 128, 256, 8
		mul := float32(1.0)
		if format == 3 {
			mul = 0.75
		}
		w1, w1r := mfMetalPack(rng, format, rows, cols)
		w3, w3r := mfMetalPack(rng, format, rows, cols)
		h1, err := p.Upload(w1)
		if err != nil {
			t.Fatal(err)
		}
		h3, err := p.Upload(w3)
		if err != nil {
			t.Fatal(err)
		}
		x := make([]float32, batch*cols)
		for i := range x {
			x[i] = float32(rng.NormFloat64() * 0.4)
		}
		gu, err := p.GateUpSwiGLU(h1, h3, format, rows, cols, mul, mul, x[:cols])
		if err != nil {
			t.Fatalf("GateUpSwiGLU fmt=%d: %v", format, err)
		}
		for r := 0; r < rows; r++ {
			var a1, a3 float64
			for c := 0; c < cols; c++ {
				a1 += w1r[r*cols+c] * float64(x[c])
				a3 += w3r[r*cols+c] * float64(x[c])
			}
			g, u := a1*float64(mul), a3*float64(mul)
			want := float32((g / (1 + math.Exp(-g))) * u)
			if d := math.Abs(float64(gu[r] - want)); d > 1e-4+1e-5*math.Abs(float64(want)) {
				t.Fatalf("GateUpSwiGLU fmt=%d r=%d got=%g want=%g", format, r, gu[r], want)
			}
		}
		mm, err := p.MatMul(h1, format, rows, cols, batch, mul, x)
		if err != nil {
			t.Fatalf("MatMul fmt=%d: %v", format, err)
		}
		for b := 0; b < batch; b++ {
			for r := 0; r < rows; r++ {
				var acc float64
				for c := 0; c < cols; c++ {
					acc += w1r[r*cols+c] * float64(x[b*cols+c])
				}
				want := float32(acc * float64(mul))
				if d := math.Abs(float64(mm[b*rows+r] - want)); d > 1e-4+1e-5*math.Abs(float64(want)) {
					t.Fatalf("MatMul fmt=%d b=%d r=%d got=%g want=%g", format, b, r, mm[b*rows+r], want)
				}
			}
		}
		for _, mmaB := range []int{8, 16} {
			xm := make([]float32, mmaB*cols)
			for i := range xm {
				xm[i] = float32(rng.NormFloat64() * 0.4)
			}
			mma, merr := p.MatMulMMA(h1, format, rows, cols, mmaB, mul, xm)
			if merr != nil {
				t.Fatalf("MatMulMMA fmt=%d B=%d: %v", format, mmaB, merr)
			}
			var maxRel float64
			for b := 0; b < mmaB; b++ {
				for r := 0; r < rows; r++ {
					var acc float64
					for c := 0; c < cols; c++ {
						acc += w1r[r*cols+c] * float64(xm[b*cols+c])
					}
					want := float32(acc * float64(mul))
					tol := 5e-2 + 1.5e-2*math.Abs(float64(want))
					if d := math.Abs(float64(mma[b*rows+r] - want)); d > tol {
						t.Fatalf("MatMulMMA fmt=%d B=%d b=%d r=%d got=%g want=%g (diff=%g > %g)",
							format, mmaB, b, r, mma[b*rows+r], want, d, tol)
					} else if math.Abs(float64(want)) > 1e-2 {
						if rel := d / math.Abs(float64(want)); rel > maxRel {
							maxRel = rel
						}
					}
				}
			}
			t.Logf("MatMulMMA parity fmt=%d B=%d OK (maxRel=%.4f)", format, mmaB, maxRel)
		}
		_ = p.Free(h1)
		_ = p.Free(h3)
	}

	for _, tc := range []struct {
		name               string
		format, rows, cols int
	}{
		{"NVFP4_Small4_2048x4096", 3, 2048, 4096},
		{"MXFP4_Nano_4096x768", 4, 4096, 768},
	} {
		w1, _ := mfMetalPack(rng, tc.format, tc.rows, tc.cols)
		w3, _ := mfMetalPack(rng, tc.format, tc.rows, tc.cols)
		h1, _ := p.Upload(w1)
		h3, _ := p.Upload(w3)
		x := make([]float32, 32*tc.cols)
		// Warmup
		_, _ = p.MatVec(h1, tc.format, tc.rows, tc.cols, 1, 1, x[:tc.cols])
		_, _ = p.GateUpSwiGLU(h1, h3, tc.format, tc.rows, tc.cols, 1, 1, x[:tc.cols])
		_, _ = p.MatMul(h1, tc.format, tc.rows, tc.cols, 8, 1, x[:8*tc.cols])
		_, _ = p.MatMulMMA(h1, tc.format, tc.rows, tc.cols, 32, 1, x)

		t0 := time.Now()
		for i := 0; i < 20; i++ {
			_, _ = p.MatVec(h1, tc.format, tc.rows, tc.cols, 1, 1, x[:tc.cols])
		}
		mvMS := float64(time.Since(t0).Nanoseconds()) / 20.0 / 1e6
		t1 := time.Now()
		for i := 0; i < 20; i++ {
			_, _ = p.GateUpSwiGLU(h1, h3, tc.format, tc.rows, tc.cols, 1, 1, x[:tc.cols])
		}
		guMS := float64(time.Since(t1).Nanoseconds()) / 20.0 / 1e6
		t2 := time.Now()
		for i := 0; i < 20; i++ {
			_, _ = p.MatMul(h1, tc.format, tc.rows, tc.cols, 8, 1, x[:8*tc.cols])
		}
		mmMS := float64(time.Since(t2).Nanoseconds()) / 20.0 / 1e6

		// True GPU execution bandwidth (batched in 1 MTLCommandBuffer, free of per-call host sync overhead).
		mvGPU, _ := p.benchGPUKindMS(0, h1, h3, tc.format, tc.rows, tc.cols, 1, 1, 40)
		guGPU, _ := p.benchGPUKindMS(1, h1, h3, tc.format, tc.rows, tc.cols, 1, 1, 40)
		mmGPU, _ := p.benchGPUKindMS(2, h1, h3, tc.format, tc.rows, tc.cols, 8, 1, 40)
		mma8GPU, _ := p.benchGPUKindMS(3, h1, h3, tc.format, tc.rows, tc.cols, 8, 1, 40)
		mma32GPU, _ := p.benchGPUKindMS(3, h1, h3, tc.format, tc.rows, tc.cols, 32, 1, 40)

		b1 := float64(len(w1))
		t.Logf("%s [sync]: MatVec=%.3f ms (%.1f GB/s) | GateUpSwiGLU=%.3f ms (%.1f GB/s) | MatMul(B=8)=%.3f ms (%.1f tok-eq GB/s)",
			tc.name, mvMS, b1/(mvMS*1e6), guMS, 2*b1/(guMS*1e6), mmMS, 8*b1/(mmMS*1e6))
		t.Logf("%s [gpu ]: MatVec=%.3f ms (%.1f GB/s) | GateUpSwiGLU=%.3f ms (%.1f GB/s) | MatMul(B=8)=%.3f ms (%.1f tok-eq GB/s) | MMA(B=8)=%.3f ms (%.1f tok-eq GB/s) | MMA(B=32)=%.3f ms (%.1f tok-eq GB/s)",
			tc.name, mvGPU, b1/(mvGPU*1e6), guGPU, 2*b1/(guGPU*1e6), mmGPU, 8*b1/(mmGPU*1e6), mma8GPU, 8*b1/(mma8GPU*1e6), mma32GPU, 32*b1/(mma32GPU*1e6))
		_ = p.Free(h1)
		_ = p.Free(h3)
	}
}

func TestMistralMetalSplitJoinParityAndBench(t *testing.T) {
	p, err := NewMistralProjector(0)
	if err != nil {
		t.Skipf("Metal unavailable: %v", err)
	}
	defer p.Close()

	rng := rand.New(rand.NewSource(99))
	for _, tc := range []struct {
		name               string
		format, dim, hid   int
		topK               int
		clamp              float32
	}{
		{"NVFP4_128x256_k4", 3, 128, 256, 4, 0},
		{"MXFP4_128x256_k4", 4, 128, 256, 4, 7.0},
	} {
		sj, err := p.NewSplitJoinExecutor(tc.format, tc.dim, tc.hid, tc.topK, 2, 2*tc.topK, tc.clamp)
		if err != nil {
			t.Fatalf("%s NewSplitJoinExecutor: %v", tc.name, err)
		}
		x := make([]float32, tc.dim)
		for i := range x {
			x[i] = float32(rng.NormFloat64() * 0.4)
		}
		type expData struct {
			gu, dn []byte
			w1r, w3r, w2r []float64
			gain   [3]float32
		}
		exps := make([]expData, tc.topK)
		for i := 0; i < tc.topK; i++ {
			w1, w1r := mfMetalPack(rng, tc.format, tc.hid, tc.dim)
			w2, w2r := mfMetalPack(rng, tc.format, tc.dim, tc.hid)
			var gu []byte
			var w3r []float64
			g := [3]float32{1, 1, 1}
			if tc.format == 3 {
				w3, r3 := mfMetalPack(rng, tc.format, tc.hid, tc.dim)
				gu = append(append([]byte(nil), w1...), w3...)
				w3r = r3
				g = [3]float32{0.8, 0.9, 0.7}
			} else {
				gu = w1
			}
			exps[i] = expData{gu: gu, dn: w2, w1r: w1r, w3r: w3r, w2r: w2r, gain: g}
		}
		// Preload experts 0 and 1 as resident hits; experts 2 and 3 as pinned zero-copy misses.
		if err := sj.SetResidentSlot(0, exps[0].gu, exps[0].dn, exps[0].gain); err != nil {
			t.Fatal(err)
		}
		if err := sj.SetResidentSlot(1, exps[1].gu, exps[1].dn, exps[1].gain); err != nil {
			t.Fatal(err)
		}
		routes := []backend.ExpertRoute{
			{Expert: 0, Weight: 0.4},
			{Expert: 1, Weight: 0.3},
			{Expert: 2, Weight: 0.2},
			{Expert: 3, Weight: 0.1},
		}
		scale := float32(1.25)
		plan := moecache.Plan{
			Routes: routes,
			Hits: []moecache.Assignment{
				{Key: moecache.Key{Layer: 0, Expert: 0}, Slot: moecache.SlotID(0), Rows: []int{0}},
				{Key: moecache.Key{Layer: 0, Expert: 1}, Slot: moecache.SlotID(1), Rows: []int{1}},
			},
			Misses: []moecache.Assignment{
				{Key: moecache.Key{Layer: 0, Expert: 2}, Slot: moecache.SlotID(-1), Rows: []int{2}},
				{Key: moecache.Key{Layer: 0, Expert: 3}, Slot: moecache.SlotID(-1), Rows: []int{3}},
			},
		}
		guPtrs := make([]unsafe.Pointer, 2)
		dnPtrs := make([]unsafe.Pointer, 2)
		guBytes := make([][]byte, 2)
		dnBytes := make([][]byte, 2)
		gains := make([][3]float32, 2)
		for i := 0; i < 2; i++ {
			ex := exps[2+i]
			ptr, buf, perr := sj.PinHost(len(ex.gu) + len(ex.dn))
			if perr != nil {
				t.Fatal(perr)
			}
			defer sj.FreeHost(ptr)
			copy(buf, ex.gu)
			copy(buf[len(ex.gu):], ex.dn)
			guPtrs[i] = ptr
			dnPtrs[i] = unsafe.Add(ptr, len(ex.gu))
			guBytes[i] = buf[:len(ex.gu)]
			dnBytes[i] = buf[len(ex.gu):]
			gains[i] = ex.gain
		}

		got, err := sj.ExecutePlanRaw(plan, x, scale, guPtrs, dnPtrs, guBytes, dnBytes, gains)
		if err != nil {
			t.Fatalf("%s ExecutePlanRaw: %v", tc.name, err)
		}

		// Compute FP64 reference.
		want := make([]float64, tc.dim)
		for j, rt := range routes {
			ex := exps[j]
			mid := make([]float64, tc.hid)
			for r := 0; r < tc.hid; r++ {
				var a1, a3 float64
				for c := 0; c < tc.dim; c++ {
					a1 += ex.w1r[r*tc.dim+c] * float64(x[c])
					if tc.format == 3 {
						a3 += ex.w3r[r*tc.dim+c] * float64(x[c])
					}
				}
				if tc.format == 3 {
					g := a1 * float64(ex.gain[0])
					u := a3 * float64(ex.gain[1])
					mid[r] = (g / (1.0 + math.Exp(-g))) * u
				} else {
					v := math.Max(0, a1)
					if tc.clamp > 0 {
						v = float64(tc.clamp) * math.Tanh(v/float64(tc.clamp))
					}
					mid[r] = v * v
				}
			}
			w := float64(rt.Weight * scale)
			for r := 0; r < tc.dim; r++ {
				var acc float64
				for c := 0; c < tc.hid; c++ {
					acc += ex.w2r[r*tc.hid+c] * mid[c]
				}
				if tc.format == 3 {
					acc *= float64(ex.gain[2])
				}
				want[r] += acc * w
			}
		}
		var maxDiff float64
		for d := 0; d < tc.dim; d++ {
			diff := math.Abs(float64(got[d]) - want[d])
			if diff > maxDiff {
				maxDiff = diff
			}
			if diff > 1e-3+1e-4*math.Abs(want[d]) {
				t.Fatalf("%s parity d=%d got=%g want=%g diff=%g", tc.name, d, got[d], want[d], diff)
			}
		}
		t.Logf("%s split-join parity OK (maxDiff=%.3e)", tc.name, maxDiff)
		sj.Close()
	}

	// Benchmark realistic Mistral Small/Nano MoE routed pass: single-CB split-join vs sequential per-expert calls.
	for _, tc := range []struct {
		name             string
		format, dim, hid int
		topK             int
		clamp            float32
	}{
		{"NVFP4_4096x2048_k4", 3, 4096, 2048, 4, 0},
		{"MXFP4_768x4096_k4", 4, 768, 4096, 4, 7.0},
	} {
		sj, err := p.NewSplitJoinExecutor(tc.format, tc.dim, tc.hid, tc.topK, tc.topK, tc.topK, tc.clamp)
		if err != nil {
			t.Fatal(err)
		}
		w1, _ := mfMetalPack(rng, tc.format, tc.hid, tc.dim)
		w2, _ := mfMetalPack(rng, tc.format, tc.dim, tc.hid)
		var gu []byte
		var h1, h3, h2 uint64
		h1, _ = p.Upload(w1)
		h2, _ = p.Upload(w2)
		if tc.format == 3 {
			w3, _ := mfMetalPack(rng, tc.format, tc.hid, tc.dim)
			h3, _ = p.Upload(w3)
			gu = append(append([]byte(nil), w1...), w3...)
		} else {
			gu = w1
		}
		routes := make([]backend.ExpertRoute, tc.topK)
		hits := make([]moecache.Assignment, tc.topK)
		for i := 0; i < tc.topK; i++ {
			_ = sj.SetResidentSlot(i, gu, w2, [3]float32{1, 1, 1})
			routes[i] = backend.ExpertRoute{Expert: i, Weight: 0.25}
			hits[i] = moecache.Assignment{Key: moecache.Key{Layer: 0, Expert: i}, Slot: moecache.SlotID(i), Rows: []int{i}}
		}
		plan := moecache.Plan{Routes: routes, Hits: hits}
		x := make([]float32, tc.dim)
		for i := range x {
			x[i] = float32(rng.NormFloat64() * 0.2)
		}
		// Warmup
		_, _ = sj.ExecutePlanRaw(plan, x, 1.0, nil, nil, nil, nil, nil)
		for i := 0; i < tc.topK; i++ {
			var mid []float32
			if tc.format == 3 {
				mid, _ = p.GateUpSwiGLU(h1, h3, tc.format, tc.hid, tc.dim, 1, 1, x)
			} else {
				mid, _ = p.MatVec(h1, tc.format, tc.hid, tc.dim, 1, 1, x)
			}
			_, _ = p.MatVec(h2, tc.format, tc.dim, tc.hid, 1, 1, mid)
		}

		const iters = 20
		t0 := time.Now()
		for it := 0; it < iters; it++ {
			for i := 0; i < tc.topK; i++ {
				var mid []float32
				if tc.format == 3 {
					mid, _ = p.GateUpSwiGLU(h1, h3, tc.format, tc.hid, tc.dim, 1, 1, x)
				} else {
					mid, _ = p.MatVec(h1, tc.format, tc.hid, tc.dim, 1, 1, x)
				}
				_, _ = p.MatVec(h2, tc.format, tc.dim, tc.hid, 1, 1, mid)
			}
		}
		seqMS := float64(time.Since(t0).Nanoseconds()) / float64(iters) / 1e6

		t1 := time.Now()
		for it := 0; it < iters; it++ {
			if _, err := sj.ExecutePlanRaw(plan, x, 1.0, nil, nil, nil, nil, nil); err != nil {
				t.Fatal(err)
			}
		}
		sjMS := float64(time.Since(t1).Nanoseconds()) / float64(iters) / 1e6

		totalBytes := float64(tc.topK * (len(gu) + len(w2)))
		t.Logf("%s: seq=%.3f ms (%.1f GB/s) | split-join-1CB=%.3f ms (%.1f GB/s) | speedup=%.2fx",
			tc.name, seqMS, totalBytes/(seqMS*1e6), sjMS, totalBytes/(sjMS*1e6), seqMS/sjMS)
		_ = p.Free(h1)
		_ = p.Free(h2)
		if h3 != 0 {
			_ = p.Free(h3)
		}
		sj.Close()
	}
}

func TestLoopedMetalQ4MMAParityAndBench(t *testing.T) {
	p, err := NewMistralProjector(0)
	if err != nil {
		t.Skipf("Metal unavailable: %v", err)
	}
	defer p.Close()

	mma, err := getLoopedMetalMMA()
	if err != nil {
		t.Fatalf("getLoopedMetalMMA: %v", err)
	}
	rng := rand.New(rand.NewSource(27182))
	packQ4 := func(rows, cols int) ([]byte, []float64) {
		nGroups := cols / backend.RoutedQ4GroupSize
		codes := make([]byte, rows*(cols/2))
		scales := make([]float32, rows*nGroups)
		ref := make([]float64, rows*cols)
		for r := 0; r < rows; r++ {
			for g := 0; g < nGroups; g++ {
				sc := float32(0.05 + rng.Float64()*0.15)
				scales[r*nGroups+g] = sc
				for j := 0; j < backend.RoutedQ4GroupSize; j++ {
					c := g*backend.RoutedQ4GroupSize + j
					nib := byte(rng.Intn(16))
					idx := r*(cols/2) + c/2
					if c&1 == 0 {
						codes[idx] = (codes[idx] & 0xf0) | nib
					} else {
						codes[idx] = (codes[idx] & 0x0f) | (nib << 4)
					}
					ref[r*cols+c] = float64(int(nib)-8) * float64(sc)
				}
			}
		}
		raw := make([]byte, len(codes)+len(scales)*4)
		copy(raw, codes)
		for i, s := range scales {
			binary.LittleEndian.PutUint32(raw[len(codes)+i*4:], math.Float32bits(s))
		}
		return raw, ref
	}

	// Parity check on odd aligned shapes + B=8, 16.
	for _, shape := range []struct{ rows, cols int }{{16, 64}, {48, 128}, {128, 256}} {
		wRaw, wRef := packQ4(shape.rows, shape.cols)
		bias := make([]float32, shape.rows)
		for i := range bias {
			bias[i] = float32(rng.NormFloat64() * 0.1)
		}
		hw, err := p.Upload(wRaw)
		if err != nil {
			t.Fatal(err)
		}
		biasBytes := make([]byte, len(bias)*4)
		for i, v := range bias {
			binary.LittleEndian.PutUint32(biasBytes[i*4:], math.Float32bits(v))
		}
		hb, err := p.Upload(biasBytes)
		if err != nil {
			t.Fatal(err)
		}
		wBuf := p.slots[hw].ptr
		bBuf := p.slots[hb].ptr

		for _, batch := range []int{8, 16} {
			x := make([]float32, batch*shape.cols)
			for i := range x {
				x[i] = float32(rng.NormFloat64() * 0.4)
			}
			xb := make([]byte, len(x)*4)
			for i, v := range x {
				binary.LittleEndian.PutUint32(xb[i*4:], math.Float32bits(v))
			}
			hx, _ := p.Upload(xb)
			yb := make([]byte, batch*shape.rows*4)
			hy, _ := p.Upload(yb)
			if _, err := mma.run(wBuf, p.slots[hx].ptr, p.slots[hy].ptr, bBuf, shape.rows, shape.cols, batch, 0); err != nil {
				t.Fatalf("MMA %dx%d B=%d: %v", shape.rows, shape.cols, batch, err)
			}
			ySlice := unsafe.Slice((*float32)(mtlLoopBufContents(p.slots[hy].ptr)), batch*shape.rows)
			var maxAbs float64
			for b := 0; b < batch; b++ {
				for r := 0; r < shape.rows; r++ {
					var acc float64
					for c := 0; c < shape.cols; c++ {
						acc += wRef[r*shape.cols+c] * float64(x[b*shape.cols+c])
					}
					want := acc + float64(bias[r])
					d := math.Abs(float64(ySlice[b*shape.rows+r]) - want)
					if d > maxAbs {
						maxAbs = d
					}
					if d > 2e-2+1e-2*math.Abs(want) {
						t.Fatalf("Looped Metal Q4 MMA parity %dx%d B=%d b=%d r=%d got=%g want=%g diff=%g",
							shape.rows, shape.cols, batch, b, r, ySlice[b*shape.rows+r], want, d)
					}
				}
			}
			t.Logf("Looped Metal Q4 MMA parity %dx%d B=%d OK (maxAbs=%.5f)", shape.rows, shape.cols, batch, maxAbs)
			_ = p.Free(hx)
			_ = p.Free(hy)
		}
		_ = p.Free(hw)
		_ = p.Free(hb)
	}

	// Benchmark realistic LoopedMoE / Aether Mini projections on M4 Pro.
	for _, tc := range []struct {
		name       string
		rows, cols int
	}{
		{"Proj_2048x2048", 2048, 2048},
		{"VocabHead_32768x1024", 32768, 1024},
	} {
		wRaw, _ := packQ4(tc.rows, tc.cols)
		hw, _ := p.Upload(wRaw)
		wBuf := p.slots[hw].ptr
		for _, batch := range []int{8, 16, 64} {
			xb := make([]byte, batch*tc.cols*4)
			yb := make([]byte, batch*tc.rows*4)
			hx, _ := p.Upload(xb)
			hy, _ := p.Upload(yb)
			// Warmup
			_, _ = mma.run(wBuf, p.slots[hx].ptr, p.slots[hy].ptr, nil, tc.rows, tc.cols, batch, 0)
			const iters = 25
			var totalGPU float64
			for i := 0; i < iters; i++ {
				sec, err := mma.run(wBuf, p.slots[hx].ptr, p.slots[hy].ptr, nil, tc.rows, tc.cols, batch, 0)
				if err != nil {
					t.Fatal(err)
				}
				totalGPU += sec
			}
			avgMS := (totalGPU * 1000.0) / float64(iters)
			flops := 2.0 * float64(batch) * float64(tc.rows) * float64(tc.cols)
			t.Logf("Looped Metal Q4 MMA %s B=%2d: %.3f ms (%.2f TF/s)", tc.name, batch, avgMS, flops/(avgMS*1e9))
			_ = p.Free(hx)
			_ = p.Free(hy)
		}
		_ = p.Free(hw)
	}
}
