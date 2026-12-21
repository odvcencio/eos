package qwen3tts

import (
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"
)

func mimiRandF32(rng *rand.Rand, n int, scale float32) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = (rng.Float32()*2 - 1) * scale
	}
	return out
}

func mimiMaxDiff(a, b []float32) float64 {
	if len(a) != len(b) {
		return math.Inf(1)
	}
	m := 0.0
	for i := range a {
		if d := math.Abs(float64(a[i] - b[i])); d > m {
			m = d
		}
	}
	return m
}

func makeSyntheticMimiEncoder(rng *rand.Rand) *Codec12HzEncoderWeights {
	mkConv := func(outCh, inCh, k, stride int, padMode string) mimiConv1d {
		scale := float32(1.0 / math.Sqrt(float64(inCh*k)))
		return mimiConv1d{
			OutCh: outCh, InCh: inCh, Kernel: k, Stride: stride, PadMode: padMode,
			Weight: mimiRandF32(rng, outCh*inCh*k, scale),
			Bias:   mimiRandF32(rng, outCh, 0.05),
		}
	}
	mkCB := func(size, dim int) mimiCodebook {
		return mimiCodebook{Size: size, Dim: dim, Embed: mimiRandF32(rng, size*dim, 0.5)}
	}
	H, inter, nH, nKV, hd := 64, 128, 4, 2, 16
	qDim, kvDim := nH*hd, nKV*hd
	ones := make([]float32, H)
	zeros := make([]float32, H)
	for i := range ones {
		ones[i] = 1
	}
	layers := make([]mimiTransformerLayer, 2)
	for l := range layers {
		layers[l] = mimiTransformerLayer{
			InNormW: ones, InNormB: zeros,
			QProj: mimiRandF32(rng, qDim*H, float32(1/math.Sqrt(float64(H)))),
			KProj: mimiRandF32(rng, kvDim*H, float32(1/math.Sqrt(float64(H)))),
			VProj: mimiRandF32(rng, kvDim*H, float32(1/math.Sqrt(float64(H)))),
			OProj: mimiRandF32(rng, H*qDim, float32(1/math.Sqrt(float64(qDim)))),
			AttnScale: mimiRandF32(rng, H, 0.1),
			PostNormW: ones, PostNormB: zeros,
			FC1:      mimiRandF32(rng, inter*H, float32(1/math.Sqrt(float64(H)))),
			FC2:      mimiRandF32(rng, H*inter, float32(1/math.Sqrt(float64(inter)))),
			MLPScale: mimiRandF32(rng, H, 0.1),
		}
	}
	return &Codec12HzEncoderWeights{
		Cfg: SpeechTokenizerEncoderConfig{
			HiddenSize: H, IntermediateSize: inter, NumHiddenLayers: len(layers),
			NumAttentionHeads: nH, NumKeyValueHeads: nKV, HeadDim: hd,
			SlidingWindow: 16, NormEps: 1e-5, RopeTheta: 10000.0,
		},
		DownsampleRate:  1920,
		ValidQuantizers: 4,
		Initial:         mkConv(32, 1, 7, 1, "constant"),
		Stages: []mimiEncoderStage{
			{Res: mimiResBlock{Conv1: mkConv(32, 32, 3, 1, "constant"), Conv2: mkConv(32, 32, 1, 1, "constant")}, Down: mkConv(64, 32, 8, 4, "constant")},
			{Res: mimiResBlock{Conv1: mkConv(64, 64, 3, 1, "constant"), Conv2: mkConv(64, 64, 1, 1, "constant")}, Down: mkConv(64, 64, 16, 8, "constant")},
			{Res: mimiResBlock{Conv1: mkConv(64, 64, 3, 1, "constant"), Conv2: mkConv(64, 64, 1, 1, "constant")}, Down: mkConv(64, 64, 60, 30, "constant")},
		},
		FinalConv:    mkConv(H, 64, 3, 1, "constant"),
		Layers:       layers,
		Downsample:   mkConv(H, H, 4, 2, "replicate"),
		SemInputProj: mkConv(32, H, 1, 1, "constant"),
		SemCodebooks: []mimiCodebook{mkCB(256, 32)},
		AcInputProj:  mkConv(32, H, 1, 1, "constant"),
		AcCodebooks:  []mimiCodebook{mkCB(256, 32), mkCB(256, 32), mkCB(256, 32)},
	}
}

type mockMimiAccel struct {
	calls int
	codes []int32
	frame int
}

func (m *mockMimiAccel) EncodeMimi24k(audio24k []float32, enc *Codec12HzEncoderWeights) ([]int32, int, error) {
	m.calls++
	return append([]int32(nil), m.codes...), m.frame, nil
}

func TestQwen3TTSMimiEncoderParityCacheAndHook(t *testing.T) {
	rng := rand.New(rand.NewSource(1337))
	ResetMimiCodeCache()

	// 1. Parity: mimiCausalConv1d (constant stride=1, stride>1, replicate), linearBatchF32, nearestCentroid.
	for _, tc := range []struct {
		name    string
		outCh   int
		inCh    int
		k       int
		stride  int
		padMode string
		inT     int
	}{
		{"s1_const", 64, 64, 7, 1, "constant", 257},
		{"s4_const", 64, 32, 8, 4, "constant", 513},
		{"s2_repl", 64, 64, 4, 2, "replicate", 193},
		{"k1_const", 128, 64, 1, 1, "constant", 129},
	} {
		c := mimiConv1d{
			OutCh: tc.outCh, InCh: tc.inCh, Kernel: tc.k, Stride: tc.stride, PadMode: tc.padMode,
			Weight: mimiRandF32(rng, tc.outCh*tc.inCh*tc.k, 0.1),
			Bias:   mimiRandF32(rng, tc.outCh, 0.05),
		}
		x := mimiRandF32(rng, tc.inCh*tc.inT, 0.5)
		ref, refT := mimiCausalConv1dSeq(&c, x, tc.inT)
		got, gotT := mimiCausalConv1d(&c, x, tc.inT)
		if refT != gotT {
			t.Fatalf("%s: outFrames got=%d want=%d", tc.name, gotT, refT)
		}
		if d := mimiMaxDiff(ref, got); d > 1e-6 {
			t.Fatalf("%s: conv maxDiff=%g > 1e-6", tc.name, d)
		}
	}

	// linearBatchF32 parity (including non-multiple-of-4 tail)
	for _, shape := range [][3]int{{17, 64, 130}, {64, 256, 512}, {5, 33, 19}} {
		T, inD, outD := shape[0], shape[1], shape[2]
		x := mimiRandF32(rng, T*inD, 0.3)
		w := mimiRandF32(rng, outD*inD, 0.1)
		ref := make([]float32, T*outD)
		got := make([]float32, T*outD)
		linearBatchF32Seq(ref, x, w, T, inD, outD)
		linearBatchF32(got, x, w, T, inD, outD)
		if d := mimiMaxDiff(ref, got); d > 1e-5 {
			t.Fatalf("linearBatchF32 %v maxDiff=%g > 1e-5", shape, d)
		}
	}

	// nearestCentroid parity
	cb := mimiCodebook{Size: 2048, Dim: 256, Embed: mimiRandF32(rng, 2048*256, 0.5)}
	vec := mimiRandF32(rng, 256, 0.5)
	refIdx := nearestCentroidSeq(vec, &cb)
	gotIdx := nearestCentroid(vec, &cb)
	if refIdx != gotIdx {
		t.Fatalf("nearestCentroid got=%d want=%d", gotIdx, refIdx)
	}

	// 2. Content-addressed memory + disk cache + defensive copy.
	enc := makeSyntheticMimiEncoder(rng)
	audio := mimiRandF32(rng, 1920*16, 0.25)
	tmpDir := t.TempDir()
	enc.CacheDir = tmpDir

	codes1, frames1, err := enc.Encode(audio)
	if err != nil {
		t.Fatalf("cold Encode: %v", err)
	}
	// Mutate returned slice to confirm defensive copy on hit.
	orig0 := codes1[0]
	codes1[0] = -999

	// Memory cache hit must match original and take < 1 ms.
	t0 := time.Now()
	codesMem, framesMem, err := enc.Encode(audio)
	memDur := time.Since(t0)
	if err != nil {
		t.Fatalf("mem hit Encode: %v", err)
	}
	if framesMem != frames1 || codesMem[0] != orig0 {
		t.Fatalf("mem cache mismatch: frames=%d/%d c0=%d/%d", framesMem, frames1, codesMem[0], orig0)
	}

	// Clear memory cache -> must hit disk cache via EOS_Q3T_MIMI_CACHE_DIR!
	ResetMimiCodeCache()
	enc.CacheDir = ""
	t.Setenv("EOS_Q3T_MIMI_CACHE_DIR", tmpDir)
	t1 := time.Now()
	codesDisk, framesDisk, err := enc.Encode(audio)
	diskDur := time.Since(t1)
	if err != nil {
		t.Fatalf("disk hit Encode: %v", err)
	}
	if framesDisk != frames1 || codesDisk[0] != orig0 {
		t.Fatalf("disk cache mismatch: frames=%d/%d c0=%d/%d", framesDisk, frames1, codesDisk[0], orig0)
	}
	entries, _ := os.ReadDir(tmpDir)
	if len(entries) != 1 || filepath.Ext(entries[0].Name()) != ".mimic" {
		t.Fatalf("unexpected disk cache entries: %v", entries)
	}
	t.Logf("Mimi cache verified: memHit=%v, diskHit=%v, files=%d", memDur, diskDur, len(entries))
	if memDur > time.Millisecond {
		t.Fatalf("warm memory cache hit took %v > 1ms", memDur)
	}

	// 3. Changing 1 PCM sample misses cache and recomputes.
	audioMod := append([]float32(nil), audio...)
	audioMod[42] += 1e-4
	mock := &mockMimiAccel{codes: []int32{7, 8, 9, 10}, frame: 1}
	enc.Accelerator = mock
	enc.CacheDir = ""
	t.Setenv("EOS_Q3T_MIMI_CACHE_DIR", "")
	gotA, gotF, err := enc.Encode(audioMod)
	if err != nil || mock.calls != 1 || gotF != 1 || gotA[0] != 7 {
		t.Fatalf("accelerator hook failed: err=%v calls=%d f=%d codes=%v", err, mock.calls, gotF, gotA)
	}
	// Repeat hits memory cache without calling accelerator again.
	if _, _, err := enc.Encode(audioMod); err != nil || mock.calls != 1 {
		t.Fatalf("expected cache hit after accelerator, calls=%d err=%v", mock.calls, err)
	}
}

func TestQwen3TTSMimiEncoderBench(t *testing.T) {
	rng := rand.New(rand.NewSource(999))
	procs := runtime.GOMAXPROCS(0)

	// 1. mimiCausalConv1d benchmark (representative SEANet layer: 256->256, k=7, T=4800)
	conv := mimiConv1d{
		OutCh: 256, InCh: 256, Kernel: 7, Stride: 1, PadMode: "constant",
		Weight: mimiRandF32(rng, 256*256*7, 0.05),
		Bias:   mimiRandF32(rng, 256, 0.02),
	}
	cx := mimiRandF32(rng, 256*2400, 0.2)
	t0 := time.Now()
	mimiCausalConv1dSeq(&conv, cx, 2400)
	dConvSeq := time.Since(t0)
	t0 = time.Now()
	mimiCausalConv1d(&conv, cx, 2400)
	dConvPar := time.Since(t0)
	t.Logf("BENCH mimiCausalConv1d(256x256,k=7,T=2400, GOMAXPROCS=%d): seq=%.3f ms, par=%.3f ms, speedup=%.2fx",
		procs, float64(dConvSeq.Microseconds())/1000.0, float64(dConvPar.Microseconds())/1000.0, float64(dConvSeq)/float64(dConvPar))

	// 2. linearBatchF32 benchmark (512->2048, frames=250)
	T, inD, outD := 250, 512, 2048
	lx := mimiRandF32(rng, T*inD, 0.2)
	lw := mimiRandF32(rng, outD*inD, 0.05)
	ld := make([]float32, T*outD)
	t0 = time.Now()
	linearBatchF32Seq(ld, lx, lw, T, inD, outD)
	dLinSeq := time.Since(t0)
	t0 = time.Now()
	linearBatchF32(ld, lx, lw, T, inD, outD)
	dLinPar := time.Since(t0)
	t.Logf("BENCH linearBatchF32(T=250,512->2048, GOMAXPROCS=%d): seq=%.3f ms, par=%.3f ms, speedup=%.2fx",
		procs, float64(dLinSeq.Microseconds())/1000.0, float64(dLinPar.Microseconds())/1000.0, float64(dLinSeq)/float64(dLinPar))

	// 3. nearestCentroid benchmark (16 calls on 2048x256 codebook)
	cb := mimiCodebook{Size: 2048, Dim: 256, Embed: mimiRandF32(rng, 2048*256, 0.5)}
	qv := mimiRandF32(rng, 256, 0.5)
	t0 = time.Now()
	for i := 0; i < 16; i++ {
		_ = nearestCentroidSeq(qv, &cb)
	}
	dNCSeq := time.Since(t0)
	t0 = time.Now()
	for i := 0; i < 16; i++ {
		_ = nearestCentroid(qv, &cb)
	}
	dNCPar := time.Since(t0)
	t.Logf("BENCH nearestCentroid x16(2048x256, GOMAXPROCS=%d): seq=%.3f ms, par=%.3f ms, speedup=%.2fx",
		procs, float64(dNCSeq.Microseconds())/1000.0, float64(dNCPar.Microseconds())/1000.0, float64(dNCSeq)/float64(dNCPar))

	// 4. End-to-end Mimi Encode cold vs warm memory cache vs warm disk cache.
	ResetMimiCodeCache()
	enc := makeSyntheticMimiEncoder(rng)
	audio := mimiRandF32(rng, 1920*60, 0.25) // ~4.8s at 24kHz
	tmpDir := t.TempDir()
	enc.CacheDir = tmpDir

	t0 = time.Now()
	_, frames, err := enc.Encode(audio)
	coldDur := time.Since(t0)
	if err != nil {
		t.Fatalf("cold Encode: %v", err)
	}
	t0 = time.Now()
	if _, _, err := enc.Encode(audio); err != nil {
		t.Fatalf("warm mem Encode: %v", err)
	}
	memDur := time.Since(t0)

	ResetMimiCodeCache()
	t0 = time.Now()
	if _, _, err := enc.Encode(audio); err != nil {
		t.Fatalf("warm disk Encode: %v", err)
	}
	diskDur := time.Since(t0)
	t.Logf("BENCH Mimi Encode (frames=%d, %.1fs audio): cold=%.3f ms | memHit=%.3f ms | diskHit=%.3f ms",
		frames, float64(frames)/12.5,
		float64(coldDur.Microseconds())/1000.0,
		float64(memDur.Microseconds())/1000.0,
		float64(diskDur.Microseconds())/1000.0)
}
