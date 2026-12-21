//go:build linux && (amd64 || arm64)

package cuda

import (
	"math"
	"math/rand"
	"testing"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/nedo"
)

func makeBenchNeDOWeights(rng *rand.Rand, kHis, h int, v4 bool) *nedo.Weights {
	arch := "nedo_v1"
	if v4 {
		arch = "nedo_v4"
	}
	cfg := nedo.Config{
		Arch:             arch,
		Activation:       "gelu_tanh",
		ScaleInit:        1.0,
		KHis:             kHis,
		LatentDim:        h,
		RMSEps:           1e-6,
		LayerNormEps:     1e-5,
		MaxLogScaleDelta: 1.0,
		CurvaturePrecond: v4,
		EdgeWeightAgg:    v4,
		ResidualSkip:     v4,
		LaplacianAgg:     v4,
		GlobalContext:    v4,
		LocalScale:       v4,
	}
	cfg.InputDim = 3 + 6*kHis
	if v4 {
		cfg.InputDim += 4
	}
	mk := func(n int, scale float64) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = float32(rng.NormFloat64() * scale)
		}
		return s
	}
	ones := func(n int) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = 1.0
		}
		return s
	}
	aggIn := cfg.AggInputDim()
	return &nedo.Weights{
		Config:      cfg,
		EncW1:       mk(h*cfg.InputDim, 0.05),
		EncB1:       mk(h, 0.01),
		EncW2:       mk(h*h, 0.05),
		EncB2:       mk(h, 0.01),
		AggLNWeight: ones(aggIn),
		AggLNBias:   make([]float32, aggIn),
		AggW1:       mk(4*h*aggIn, 0.05),
		AggB1:       mk(4*h, 0.01),
		AggW2:       mk(h*4*h, 0.05),
		AggB2:       mk(h, 0.01),
		DirLNWeight: ones(h),
		DirLNBias:   make([]float32, h),
		DirW1:       mk(h*h, 0.05),
		DirB1:       mk(h, 0.01),
		DirW2:       mk(cfg.DirOutDim()*h, 0.05),
		DirB2:       mk(cfg.DirOutDim(), 0.01),
		ScaleLNWeight: ones(h),
		ScaleLNBias:   make([]float32, h),
		ScaleW1:       mk(h*h, 0.05),
		ScaleB1:       mk(h, 0.01),
		ScaleW2:       mk(h, 0.05),
		ScaleB2:       mk(1, 0.01),
	}
}

func makeRingCSR(n int) ([]uint32, []uint32) {
	rowPtr := make([]uint32, n+1)
	colIdx := make([]uint32, 0, n*2)
	for i := 0; i < n; i++ {
		rowPtr[i] = uint32(len(colIdx))
		colIdx = append(colIdx, uint32((i+n-1)%n), uint32((i+1)%n))
	}
	rowPtr[n] = uint32(len(colIdx))
	return rowPtr, colIdx
}

func TestNeDOTC(t *testing.T) {
	r, err := openCUDAWorkspace(0)
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer r.Close()
	if r.smMajor < 8 {
		t.Skipf("sm_%d%d < sm_80", r.smMajor, r.smMinor)
	}

	syncFn := func() int32 { return 0 }
	if addr, e := lookupCUDASym(r.lib, "cuCtxSynchronize"); e == nil {
		registerCUDAFunc(&syncFn, addr)
	}
	rng := rand.New(rand.NewSource(101))
	// 1. Direct kernel parity: nedo_dense_tc vs nedo_dense
	if err := r.withContext(func() error {
		if err := routedCUDAError("load nedo ptx", loadPTXGZ(r.d.load, &r.module, nedoInferencePTX)); err != nil {
			return err
		}
		var denseFn uintptr
		if err := routedCUDAError("nedo_dense", r.d.function(&denseFn, r.module, "nedo_dense")); err != nil {
			return err
		}
		tcFn := r.nedoDenseTCFn()
		if tcFn == 0 {
			t.Fatal("nedo_dense_tc failed to compile")
		}
		for _, tc := range []struct {
			n, inner, width, act int
			res                  bool
		}{
			{32, 64, 16, 0, false},
			{32, 64, 64, 1, true},
			{129, 128, 256, 0, false},
			{257, 128, 64, 1, true},
		} {
			x := make([]float32, tc.n*tc.inner)
			w := make([]float32, tc.inner*tc.width)
			b := make([]float32, tc.width)
			resBuf := make([]float32, tc.n*tc.width)
			for i := range x {
				x[i] = float32(rng.NormFloat64() * 0.5)
			}
			for i := range w {
				w[i] = float32(rng.NormFloat64() * 0.1)
			}
			for i := range b {
				b[i] = float32(rng.NormFloat64() * 0.05)
			}
			for i := range resBuf {
				resBuf[i] = float32(rng.NormFloat64() * 0.2)
			}
			var dx, dw, db, dres, dyRef, dyTC uint64
			for _, sp := range []struct {
				p *uint64
				n int
			}{{&dx, len(x) * 4}, {&dw, len(w) * 4}, {&db, len(b) * 4}, {&dres, len(resBuf) * 4}, {&dyRef, len(resBuf) * 4}, {&dyTC, len(resBuf) * 4}} {
				if err := r.allocate(sp.p, sp.n, false); err != nil {
					return err
				}
			}
			_ = r.d.upload(dx, unsafe.Pointer(&x[0]), uintptr(len(x)*4))
			_ = r.d.upload(dw, unsafe.Pointer(&w[0]), uintptr(len(w)*4))
			_ = r.d.upload(db, unsafe.Pointer(&b[0]), uintptr(len(b)*4))
			_ = r.d.upload(dres, unsafe.Pointer(&resBuf[0]), uintptr(len(resBuf)*4))
			resPtr := uint64(0)
			if tc.res {
				resPtr = dres
			}
			n32, i32, w32, a32 := int32(tc.n), int32(tc.inner), int32(tc.width), int32(tc.act)
			if err := r.gpuLaunch(denseFn, (tc.n+3)/4, (tc.width+31)/32, 128,
				unsafe.Pointer(&dx), unsafe.Pointer(&dw), unsafe.Pointer(&db), unsafe.Pointer(&dyRef), unsafe.Pointer(&resPtr),
				unsafe.Pointer(&n32), unsafe.Pointer(&i32), unsafe.Pointer(&w32), unsafe.Pointer(&a32)); err != nil {
				return err
			}
			if err := r.gpuLaunch(tcFn, (tc.n+31)/32, (tc.width+31)/32, 128,
				unsafe.Pointer(&dx), unsafe.Pointer(&dw), unsafe.Pointer(&db), unsafe.Pointer(&dyTC), unsafe.Pointer(&resPtr),
				unsafe.Pointer(&n32), unsafe.Pointer(&i32), unsafe.Pointer(&w32), unsafe.Pointer(&a32)); err != nil {
				return err
			}
			_ = syncFn()
			ref := make([]float32, len(resBuf))
			got := make([]float32, len(resBuf))
			_ = r.d.download(unsafe.Pointer(&ref[0]), dyRef, uintptr(len(ref)*4))
			_ = r.d.download(unsafe.Pointer(&got[0]), dyTC, uintptr(len(got)*4))
			for _, p := range []uint64{dx, dw, db, dres, dyRef, dyTC} {
				_ = r.d.free(p)
			}
			maxDiff := 0.0
			for i := range ref {
				if d := math.Abs(float64(ref[i] - got[i])); d > maxDiff {
					maxDiff = d
				}
			}
			if maxDiff > 1e-3 {
				t.Fatalf("nedo_dense_tc %+v maxDiff=%g > 1e-3", tc, maxDiff)
			}
			t.Logf("PASS nedo_dense_tc n=%d inner=%d width=%d act=%d res=%v: maxDiff=%.3e",
				tc.n, tc.inner, tc.width, tc.act, tc.res, maxDiff)
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}

	// 2. End-to-end NeDOPredictor v1 & v4 parity + RTX 5070 Ti benchmark.
	for _, v4 := range []bool{false, true} {
		const n, kHis, h = 2048, 3, 128
		w := makeBenchNeDOWeights(rng, kHis, h, v4)
		rowPtr, colIdx := makeRingCSR(n)
		grad := make([]float32, 3*n)
		gHist := make([]float32, kHis*3*n)
		dxHist := make([]float32, kHis*3*n)
		diagH := make([]float32, n)
		for i := range grad {
			grad[i] = float32(rng.NormFloat64() * 0.5)
		}
		for i := range gHist {
			gHist[i] = float32(rng.NormFloat64() * 0.5)
			dxHist[i] = float32(rng.NormFloat64() * 0.05)
		}
		for i := range diagH {
			diagH[i] = 0.5 + rng.Float32()*2.0
		}
		state := &nedo.HistoryState{NumVerts: n, KHis: kHis, GradHist: gHist, DXHist: dxHist, Scale: 1.0, DiagH: diagH}
		if !v4 {
			state.DiagH = nil
		}

		t.Setenv("EOS_NEDO_NO_TC", "1")
		pRef, err := NewNeDOPredictor(w, rowPtr, colIdx)
		if err != nil {
			t.Fatalf("NeDO PTX (v4=%v): %v", v4, err)
		}
		outRef := make([]float32, 3*n)
		resRef, err := pRef.Forward(outRef, grad, state)
		if err != nil {
			pRef.Close()
			t.Fatalf("NeDO PTX fwd (v4=%v): %v", v4, err)
		}

		t.Setenv("EOS_NEDO_NO_TC", "0")
		pTC, err := NewNeDOPredictor(w, rowPtr, colIdx)
		if err != nil {
			pRef.Close()
			t.Fatalf("NeDO TC (v4=%v): %v", v4, err)
		}
		outTC := make([]float32, 3*n)
		resTC, err := pTC.Forward(outTC, grad, state)
		if err != nil {
			pRef.Close()
			pTC.Close()
			t.Fatalf("NeDO TC fwd (v4=%v): %v", v4, err)
		}

		maxDiff := 0.0
		for i := range outRef {
			if d := math.Abs(float64(outRef[i] - outTC[i])); d > maxDiff {
				maxDiff = d
			}
		}
		// End-to-end multi-layer TF32 accumulates slightly across 4 layers.
		if maxDiff > 5e-3 {
			pRef.Close()
			pTC.Close()
			t.Fatalf("NeDO e2e (v4=%v) maxDiff=%g > 5e-3 (scaleRef=%g scaleTC=%g)", v4, maxDiff, resRef.ScaleNew, resTC.ScaleNew)
		}

		benchPred := func(p *NeDOPredictor, dst []float32) time.Duration {
			for i := 0; i < 10; i++ {
				_, _ = p.Forward(dst, grad, state)
			}
			const iters = 50
			t0 := time.Now()
			for i := 0; i < iters; i++ {
				_, _ = p.Forward(dst, grad, state)
			}
			return time.Since(t0) / iters
		}
		dRef := benchPred(pRef, outRef)
		dTC := benchPred(pTC, outTC)
		pRef.Close()
		pTC.Close()
		t.Logf("BENCH NeDO (v4=%v, n=%d, h=%d) | maxDiff=%.3e | PTX+Graph=%v TC+Graph=%v speedup=%.2fx",
			v4, n, h, maxDiff, dRef, dTC, float64(dRef)/float64(dTC))
	}
}

func makeSmallNeuCodecWeights(rng *rand.Rand, width, heads, fftSize, maxCodes int) NeuCodecWeights {
	mk := func(n int, sc float64) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = float32(rng.NormFloat64() * sc)
		}
		return s
	}
	ones := func(n int) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = 1.0
		}
		return s
	}
	mkProj := func(in, out, taps int) NeuCodecProjectionWeights {
		sc := 0.05 / math.Sqrt(float64(in*taps))
		return NeuCodecProjectionWeights{In: in, Out: out, Taps: taps, Weight: mk(out*in*taps, sc), Bias: mk(out, 0.01)}
	}
	mkNorm := func(n int) NeuCodecNormWeights {
		return NeuCodecNormWeights{Weight: ones(n), Bias: make([]float32, n)}
	}
	mkRes := func() NeuCodecResidualWeights {
		return NeuCodecResidualWeights{
			Norm1: mkNorm(width), Norm2: mkNorm(width),
			Conv1: mkProj(width, width, 3), Conv2: mkProj(width, width, 3),
		}
	}
	w := NeuCodecWeights{
		Width: width, Heads: heads, FFTSize: fftSize, MaxCodes: maxCodes,
		FSQ:       mkProj(8, width, 1),
		Expand:    mkProj(width, width, 1),
		Embed:     mkProj(width, width, 1),
		Spectrum:  mkProj(width, fftSize+2, 1),
		FinalNorm: mkNorm(width),
	}
	for i := range w.Prior {
		w.Prior[i] = mkRes()
		w.Post[i] = mkRes()
	}
	for i := range w.Blocks {
		w.Blocks[i] = NeuCodecBlockWeights{
			AttNorm: mkNorm(width), FFNNorm: mkNorm(width),
			QKV: mkProj(width, 3*width, 1), Out: mkProj(width, width, 1),
			Up: mkProj(width, 4*width, 1), Down: mkProj(4*width, width, 1),
		}
	}
	return w
}

func TestNeuCodecTC(t *testing.T) {
	rng := rand.New(rand.NewSource(303))
	// 1. Direct kernel parity: eos_neucodec_gemm_tc & _32x64 vs eos_neucodec_gemm_f32
	r, err := openCUDAWorkspace(0)
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer r.Close()
	if r.smMajor < 8 {
		t.Skipf("sm_%d%d < sm_80", r.smMajor, r.smMinor)
	}
	syncFn := func() int32 { return 0 }
	if addr, e := lookupCUDASym(r.lib, "cuCtxSynchronize"); e == nil {
		registerCUDAFunc(&syncFn, addr)
	}
	if err := r.withContext(func() error {
		if err := routedCUDAError("load neucodec ptx", loadPTXGZ(r.d.load, &r.module, neuCodecPTX)); err != nil {
			return err
		}
		var f32Fn uintptr
		if err := routedCUDAError("gemm_f32", r.d.function(&f32Fn, r.module, "eos_neucodec_gemm_f32")); err != nil {
			return err
		}
		tmp := &NeuCodecCUDA{d: r.d}
		e, err := compileNeuCodecTCModule(tmp, r.smMajor, r.smMinor)
		if err != nil {
			t.Fatalf("compileNeuCodecTCModule: %v", err)
		}
		defer func() { _ = r.d.unload(e.mod) }()

		for _, tc := range []struct {
			M, N, K, silu, addDst int
		}{
			{64, 16, 64, 0, 0},
			{128, 23, 128, 1, 1},
			{1024, 32, 1024, 0, 0},
			{1024, 64, 1024, 1, 1},
		} {
			wt := make([]float32, tc.M*tc.K)
			inp := make([]float32, tc.N*tc.K)
			bias := make([]float32, tc.M)
			initDst := make([]float32, tc.N*tc.M)
			wScale := 0.5 / math.Sqrt(float64(tc.K))
			for i := range wt {
				wt[i] = float32(rng.NormFloat64() * wScale)
			}
			for i := range inp {
				inp[i] = float32(rng.NormFloat64() * 0.5)
			}
			for i := range bias {
				bias[i] = float32(rng.NormFloat64() * 0.02)
			}
			for i := range initDst {
				initDst[i] = float32(rng.NormFloat64() * 0.1)
			}
			var dw, di, db, dRef, dTC16, dTC32 uint64
			for _, sp := range []struct {
				p *uint64
				n int
			}{{&dw, len(wt) * 4}, {&di, len(inp) * 4}, {&db, len(bias) * 4}, {&dRef, len(initDst) * 4}, {&dTC16, len(initDst) * 4}, {&dTC32, len(initDst) * 4}} {
				if err := r.allocate(sp.p, sp.n, false); err != nil {
					return err
				}
			}
			_ = r.d.upload(dw, unsafe.Pointer(&wt[0]), uintptr(len(wt)*4))
			_ = r.d.upload(di, unsafe.Pointer(&inp[0]), uintptr(len(inp)*4))
			_ = r.d.upload(db, unsafe.Pointer(&bias[0]), uintptr(len(bias)*4))
			_ = r.d.upload(dRef, unsafe.Pointer(&initDst[0]), uintptr(len(initDst)*4))
			_ = r.d.upload(dTC16, unsafe.Pointer(&initDst[0]), uintptr(len(initDst)*4))
			_ = r.d.upload(dTC32, unsafe.Pointer(&initDst[0]), uintptr(len(initDst)*4))

			m32, n32, k32, s32, a32 := int32(tc.M), int32(tc.N), int32(tc.K), int32(tc.silu), int32(tc.addDst)
			_ = r.gpuLaunch(f32Fn, (tc.M+63)/64, (tc.N+31)/32, 128,
				unsafe.Pointer(&dw), unsafe.Pointer(&di), unsafe.Pointer(&db), unsafe.Pointer(&dRef),
				unsafe.Pointer(&m32), unsafe.Pointer(&n32), unsafe.Pointer(&k32), unsafe.Pointer(&s32), unsafe.Pointer(&a32))
			_ = r.gpuLaunch(e.gemm16x64, (tc.M+63)/64, (tc.N+15)/16, 128,
				unsafe.Pointer(&dw), unsafe.Pointer(&di), unsafe.Pointer(&db), unsafe.Pointer(&dTC16),
				unsafe.Pointer(&m32), unsafe.Pointer(&n32), unsafe.Pointer(&k32), unsafe.Pointer(&s32), unsafe.Pointer(&a32))
			_ = r.gpuLaunch(e.gemm32x64, (tc.M+63)/64, (tc.N+31)/32, 128,
				unsafe.Pointer(&dw), unsafe.Pointer(&di), unsafe.Pointer(&db), unsafe.Pointer(&dTC32),
				unsafe.Pointer(&m32), unsafe.Pointer(&n32), unsafe.Pointer(&k32), unsafe.Pointer(&s32), unsafe.Pointer(&a32))
			_ = syncFn()
			ref := make([]float32, len(initDst))
			g16 := make([]float32, len(initDst))
			g32 := make([]float32, len(initDst))
			_ = r.d.download(unsafe.Pointer(&ref[0]), dRef, uintptr(len(ref)*4))
			_ = r.d.download(unsafe.Pointer(&g16[0]), dTC16, uintptr(len(g16)*4))
			_ = r.d.download(unsafe.Pointer(&g32[0]), dTC32, uintptr(len(g32)*4))
			for _, p := range []uint64{dw, di, db, dRef, dTC16, dTC32} {
				_ = r.d.free(p)
			}
			d16, d32 := 0.0, 0.0
			for i := range ref {
				if d := math.Abs(float64(ref[i] - g16[i])); d > d16 {
					d16 = d
				}
				if d := math.Abs(float64(ref[i] - g32[i])); d > d32 {
					d32 = d
				}
			}
			if d16 > 1e-3 || d32 > 1e-3 {
				t.Fatalf("neucodec gemm tc %+v fail: d16=%g d32=%g", tc, d16, d32)
			}
			t.Logf("PASS eos_neucodec_gemm_tc M=%d N=%d K=%d silu=%d add=%d: max16x64=%.3e max32x64=%.3e",
				tc.M, tc.N, tc.K, tc.silu, tc.addDst, d16, d32)
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}

	// 2. End-to-end NeuCodecCUDA (width=512, heads=8, fftSize=1920, maxCodes=64): PTX vs TC vs TC+Graph.
	const frames = 48
	w := makeSmallNeuCodecWeights(rng, 512, 8, 1920, 64)
	codes := make([]uint16, frames)
	for i := range codes {
		codes[i] = uint16(rng.Intn(65536))
	}

	runMode := func(noTC, noGraph string, wav bool) ([]float32, time.Duration) {
		t.Setenv("EOS_NEUCODEC_NO_TC", noTC)
		t.Setenv("EOS_NEUCODEC_NO_GRAPH", noGraph)
		nc, err := NewNeuCodecCUDA(0, w)
		if err != nil {
			t.Fatalf("NewNeuCodecCUDA(noTC=%s,noGraph=%s): %v", noTC, noGraph, err)
		}
		defer nc.Close()
		outLen := frames * (w.FFTSize + 2)
		if wav {
			outLen = frames * (w.FFTSize / 4)
		}
		dst := make([]float32, outLen)
		call := func() error {
			if wav {
				return nc.DecodeWaveform(codes, dst)
			}
			return nc.DecodeSpectrum(codes, dst)
		}
		for i := 0; i < 5; i++ {
			if err := call(); err != nil {
				t.Fatalf("warmup: %v", err)
			}
		}
		const iters = 30
		t0 := time.Now()
		for i := 0; i < iters; i++ {
			if err := call(); err != nil {
				t.Fatalf("bench: %v", err)
			}
		}
		return dst, time.Since(t0) / iters
	}

	specRef, dSpecPTX := runMode("1", "1", false)
	specTC, dSpecTC := runMode("0", "1", false)
	specG, dSpecG := runMode("0", "0", false)
	maxSpecTC, maxSpecG := 0.0, 0.0
	for i := range specRef {
		if d := math.Abs(float64(specRef[i] - specTC[i])); d > maxSpecTC {
			maxSpecTC = d
		}
		if d := math.Abs(float64(specTC[i] - specG[i])); d > maxSpecG {
			maxSpecG = d
		}
	}
	t.Logf("BENCH NeuCodec Spectrum (frames=%d, W=512, 12L) | PTX=%v TC=%v (%.2fx) TC+Graph=%v (%.2fx) | maxTC=%.3e maxGraphVsTC=%.3e",
		frames, dSpecPTX, dSpecTC, float64(dSpecPTX)/float64(dSpecTC), dSpecG, float64(dSpecPTX)/float64(dSpecG), maxSpecTC, maxSpecG)

	wavRef, dWavPTX := runMode("1", "1", true)
	wavG, dWavG := runMode("0", "0", true)
	maxWav := 0.0
	for i := range wavRef {
		if d := math.Abs(float64(wavRef[i] - wavG[i])); d > maxWav {
			maxWav = d
		}
	}
	t.Logf("BENCH NeuCodec Waveform (frames=%d, W=512, 12L) | PTX=%v TC+Graph=%v (%.2fx) | maxWav=%.3e",
		frames, dWavPTX, dWavG, float64(dWavPTX)/float64(dWavG), maxWav)
}
