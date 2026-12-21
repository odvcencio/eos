//go:build linux && (amd64 || arm64)

package cuda

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
	"time"
	"unsafe"
)

func runDeltaNetRecurrenceParity(t *testing.T, r *RoutedQ4, refKernel uintptr, wy *deltaNetWYOps,
	shape deltaNetShape, tokens int, highDecayHeads map[int]bool, fp16State bool, seed int64) (maxOutDiff, maxStateDiff float32) {
	t.Helper()
	rng := rand.New(rand.NewSource(seed))
	qkvRows := shape.qkvRows()
	keyHeads := shape.keyHeads
	valHeads := shape.valueHeads

	convolved := make([]float32, tokens*qkvRows)
	dot := make([]float32, tokens*keyHeads)
	decay := make([]float32, tokens*valHeads)
	beta := make([]float32, tokens*valHeads)
	initState := make([]float32, shape.stateSize())

	// Fill L2-normalized Q (scaled by 1/sqrt(128)) and K, random V, matching eos_delta_query_key.
	invSqrtD := 1.0 / math.Sqrt(128.0)
	for tok := range tokens {
		base := tok * qkvRows
		for kh := range keyHeads {
			qOff := base + kh*128
			kOff := base + (keyHeads+kh)*128
			var qSq, kSq float64
			for d := range 128 {
				qv := float32(rng.NormFloat64())
				kv := float32(rng.NormFloat64())
				convolved[qOff+d] = qv
				convolved[kOff+d] = kv
				qSq += float64(qv) * float64(qv)
				kSq += float64(kv) * float64(kv)
			}
			qScale := float32(invSqrtD / math.Sqrt(qSq+1e-6))
			kScale := float32(1.0 / math.Sqrt(kSq+1e-6))
			var qk float32
			for d := range 128 {
				qi := convolved[qOff+d] * qScale
				ki := convolved[kOff+d] * kScale
				convolved[qOff+d] = qi
				convolved[kOff+d] = ki
				qk += qi * ki
			}
			dot[tok*keyHeads+kh] = qk
		}
		for vh := range valHeads {
			vOff := base + (2*keyHeads+vh)*128
			for d := range 128 {
				convolved[vOff+d] = float32(rng.NormFloat64()) * 0.5
			}
			g := float32(0.85 + 0.145*rng.Float64())
			if highDecayHeads[vh] {
				g = float32(0.10 + 0.20*rng.Float64())
			}
			decay[tok*valHeads+vh] = g
			beta[tok*valHeads+vh] = float32(0.05 + 0.90*rng.Float64())
		}
	}
	for i := range initState {
		initState[i] = float32(rng.NormFloat64()) * 0.1
	}

	elemBytes := 4
	if fp16State {
		elemBytes = 2
	}
	stateBytes := elemBytes * len(initState)
	outWords := tokens * shape.valueColumns()

	var convDev, dotDev, decayDev, betaDev, stateRefDev, stateWYDev, outRefDev, outWYDev uint64
	if err := r.allocate(&convDev, 4*len(convolved), true); err != nil {
		t.Fatal(err)
	}
	if err := r.allocate(&dotDev, 4*len(dot), true); err != nil {
		t.Fatal(err)
	}
	if err := r.allocate(&decayDev, 4*len(decay), true); err != nil {
		t.Fatal(err)
	}
	if err := r.allocate(&betaDev, 4*len(beta), true); err != nil {
		t.Fatal(err)
	}
	if err := r.allocate(&stateRefDev, stateBytes, true); err != nil {
		t.Fatal(err)
	}
	if err := r.allocate(&stateWYDev, stateBytes, true); err != nil {
		t.Fatal(err)
	}
	if err := r.allocate(&outRefDev, 4*outWords, true); err != nil {
		t.Fatal(err)
	}
	if err := r.allocate(&outWYDev, 4*outWords, true); err != nil {
		t.Fatal(err)
	}

	if err := routedCUDAError("upload conv", r.d.upload(convDev, unsafe.Pointer(&convolved[0]), uintptr(4*len(convolved)))); err != nil {
		t.Fatal(err)
	}
	if err := routedCUDAError("upload dot", r.d.upload(dotDev, unsafe.Pointer(&dot[0]), uintptr(4*len(dot)))); err != nil {
		t.Fatal(err)
	}
	if err := routedCUDAError("upload decay", r.d.upload(decayDev, unsafe.Pointer(&decay[0]), uintptr(4*len(decay)))); err != nil {
		t.Fatal(err)
	}
	if err := routedCUDAError("upload beta", r.d.upload(betaDev, unsafe.Pointer(&beta[0]), uintptr(4*len(beta)))); err != nil {
		t.Fatal(err)
	}
	if fp16State {
		half := float32SliceToFP16(initState)
		if err := routedCUDAError("upload state ref", r.d.upload(stateRefDev, unsafe.Pointer(&half[0]), uintptr(stateBytes))); err != nil {
			t.Fatal(err)
		}
		if err := routedCUDAError("upload state wy", r.d.upload(stateWYDev, unsafe.Pointer(&half[0]), uintptr(stateBytes))); err != nil {
			t.Fatal(err)
		}
	} else {
		if err := routedCUDAError("upload state ref", r.d.upload(stateRefDev, unsafe.Pointer(&initState[0]), uintptr(stateBytes))); err != nil {
			t.Fatal(err)
		}
		if err := routedCUDAError("upload state wy", r.d.upload(stateWYDev, unsafe.Pointer(&initState[0]), uintptr(stateBytes))); err != nil {
			t.Fatal(err)
		}
	}

	keys32, heads32, rows32, toks32 := int32(keyHeads), int32(valHeads), int32(qkvRows), int32(tokens)
	if err := r.gpuLaunch(refKernel, valHeads*4, 1, 64,
		unsafe.Pointer(&convDev), unsafe.Pointer(&dotDev), unsafe.Pointer(&decayDev), unsafe.Pointer(&betaDev),
		unsafe.Pointer(&stateRefDev), unsafe.Pointer(&outRefDev),
		unsafe.Pointer(&keys32), unsafe.Pointer(&heads32), unsafe.Pointer(&rows32), unsafe.Pointer(&toks32)); err != nil {
		t.Fatalf("ref launch: %v", err)
	}
	if err := wy.forward(r, shape, tokens, convDev, dotDev, decayDev, betaDev, stateWYDev, outWYDev, fp16State); err != nil {
		t.Fatalf("wy launch: %v", err)
	}

	outRef := make([]float32, outWords)
	outWY := make([]float32, outWords)
	if err := routedCUDAError("download out ref", r.d.download(unsafe.Pointer(&outRef[0]), outRefDev, uintptr(4*outWords))); err != nil {
		t.Fatal(err)
	}
	if err := routedCUDAError("download out wy", r.d.download(unsafe.Pointer(&outWY[0]), outWYDev, uintptr(4*outWords))); err != nil {
		t.Fatal(err)
	}
	for i := range outRef {
		d := float32(math.Abs(float64(outRef[i] - outWY[i])))
		if math.IsNaN(float64(d)) || math.IsInf(float64(d), 0) {
			t.Fatalf("non-finite output at %d: ref=%g wy=%g", i, outRef[i], outWY[i])
		}
		if d > maxOutDiff {
			maxOutDiff = d
		}
	}

	if fp16State {
		sRef := make([]uint16, len(initState))
		sWY := make([]uint16, len(initState))
		if err := routedCUDAError("download state ref", r.d.download(unsafe.Pointer(&sRef[0]), stateRefDev, uintptr(stateBytes))); err != nil {
			t.Fatal(err)
		}
		if err := routedCUDAError("download state wy", r.d.download(unsafe.Pointer(&sWY[0]), stateWYDev, uintptr(stateBytes))); err != nil {
			t.Fatal(err)
		}
		for i := range sRef {
			d := float32(math.Abs(float64(float16ToFloat32(sRef[i]) - float16ToFloat32(sWY[i]))))
			if d > maxStateDiff {
				maxStateDiff = d
			}
		}
	} else {
		sRef := make([]float32, len(initState))
		sWY := make([]float32, len(initState))
		if err := routedCUDAError("download state ref", r.d.download(unsafe.Pointer(&sRef[0]), stateRefDev, uintptr(stateBytes))); err != nil {
			t.Fatal(err)
		}
		if err := routedCUDAError("download state wy", r.d.download(unsafe.Pointer(&sWY[0]), stateWYDev, uintptr(stateBytes))); err != nil {
			t.Fatal(err)
		}
		for i := range sRef {
			d := float32(math.Abs(float64(sRef[i] - sWY[i])))
			if d > maxStateDiff {
				maxStateDiff = d
			}
		}
	}
	return maxOutDiff, maxStateDiff
}

func TestDeltaNetWYPrefill(t *testing.T) {
	r, err := openCUDAWorkspace(0)
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer func() { _ = r.Close() }()

	shape := deltaNetShape{hidden: 2048, keyHeads: 16, valueHeads: 32}
	var refFP32, refFP16 uintptr
	if err := r.withContext(func() error {
		if err := r.loadPrefillKernels(
			prefillKernel{"eos_delta_recurrence", &refFP32},
			prefillKernel{"eos_delta_recurrence_fp16", &refFP16},
		); err != nil {
			return err
		}
		wyIface, err := newDeltaNetWYOps(r, shape, 512)
		if err != nil {
			return err
		}
		if wyIface == nil {
			return fmt.Errorf("newDeltaNetWYOps returned nil")
		}
		wy := wyIface.(*deltaNetWYOps)
		t.Logf("GPU: %s (sm_%d%d), WY maxChunks=%d", r.stats.Device, r.smMajor, r.smMinor, wy.maxChunks)

		highDecay := map[int]bool{0: true, 7: true, 15: true, 31: true}
		for _, tc := range []struct {
			name      string
			tokens    int
			highDecay map[int]bool
			fp16      bool
		}{
			{"fp32_t32_normal", 32, nil, false},
			{"fp32_t64_normal", 64, nil, false},
			{"fp32_t128_normal", 128, nil, false},
			{"fp32_t32_high_decay", 32, highDecay, false},
			{"fp32_t64_high_decay", 64, highDecay, false},
			{"fp32_t128_high_decay", 128, highDecay, false},
			{"fp16_t32_normal", 32, nil, true},
			{"fp16_t64_normal", 64, nil, true},
			{"fp16_t128_normal", 128, nil, true},
			{"fp16_t128_high_decay", 128, highDecay, true},
			{"fp32_t99_partial_tail", 99, highDecay, false},
		} {
			t.Run(tc.name, func(t *testing.T) {
				ref := refFP32
				if tc.fp16 {
					ref = refFP16
				}
				if err := r.withContext(func() error {
					outDiff, stateDiff := runDeltaNetRecurrenceParity(t, r, ref, wy, shape, tc.tokens, tc.highDecay, tc.fp16, int64(1000+tc.tokens))
					t.Logf("%s: max_abs out=%.3e state=%.3e", tc.name, outDiff, stateDiff)
					if outDiff >= 2e-3 {
						t.Errorf("output max_abs %g >= 2e-3", outDiff)
					}
					if stateDiff >= 2e-3 {
						t.Errorf("state max_abs %g >= 2e-3", stateDiff)
					}
					return nil
				}); err != nil {
					t.Fatal(err)
				}
			})
		}

		// Timing benchmark: reference eos_delta_recurrence vs chunked WY (separate prepare/apply).
		for _, tokens := range []int{32, 64, 128, 256, 512} {
			var convDev, dotDev, decayDev, betaDev, stateDev, outDev uint64
			qkvRows := shape.qkvRows()
			rng := rand.New(rand.NewSource(int64(42 + tokens)))
			convolved := make([]float32, tokens*qkvRows)
			dot := make([]float32, tokens*shape.keyHeads)
			decay := make([]float32, tokens*shape.valueHeads)
			beta := make([]float32, tokens*shape.valueHeads)
			for i := range convolved {
				convolved[i] = float32(rng.NormFloat64()) * 0.05
			}
			for i := range dot {
				dot[i] = 0.01
			}
			for i := range decay {
				decay[i] = 0.98
			}
			for i := range beta {
				beta[i] = 0.3
			}
			_ = r.allocate(&convDev, 4*len(convolved), true)
			_ = r.allocate(&dotDev, 4*len(dot), true)
			_ = r.allocate(&decayDev, 4*len(decay), true)
			_ = r.allocate(&betaDev, 4*len(beta), true)
			_ = r.allocate(&stateDev, 4*shape.stateSize(), true)
			_ = r.allocate(&outDev, 4*tokens*shape.valueColumns(), true)
			_ = r.d.upload(convDev, unsafe.Pointer(&convolved[0]), uintptr(4*len(convolved)))
			_ = r.d.upload(dotDev, unsafe.Pointer(&dot[0]), uintptr(4*len(dot)))
			_ = r.d.upload(decayDev, unsafe.Pointer(&decay[0]), uintptr(4*len(decay)))
			_ = r.d.upload(betaDev, unsafe.Pointer(&beta[0]), uintptr(4*len(beta)))

			keys32, heads32, rows32, toks32 := int32(shape.keyHeads), int32(shape.valueHeads), int32(qkvRows), int32(tokens)
			var stream uintptr
			if err := routedCUDAError("cuStreamCreate", r.d.streamCreate(&stream, 0)); err != nil {
				return err
			}
			prevStream := r.launchStream
			r.launchStream = stream

			const warmup = 5
			const iters = 30
			for range warmup {
				if err := r.gpuLaunch(refFP32, shape.valueHeads*4, 1, 64,
					unsafe.Pointer(&convDev), unsafe.Pointer(&dotDev), unsafe.Pointer(&decayDev), unsafe.Pointer(&betaDev),
					unsafe.Pointer(&stateDev), unsafe.Pointer(&outDev),
					unsafe.Pointer(&keys32), unsafe.Pointer(&heads32), unsafe.Pointer(&rows32), unsafe.Pointer(&toks32)); err != nil {
					return err
				}
			}
			_ = r.d.streamSync(stream)
			t0 := time.Now()
			for range iters {
				_ = r.gpuLaunch(refFP32, shape.valueHeads*4, 1, 64,
					unsafe.Pointer(&convDev), unsafe.Pointer(&dotDev), unsafe.Pointer(&decayDev), unsafe.Pointer(&betaDev),
					unsafe.Pointer(&stateDev), unsafe.Pointer(&outDev),
					unsafe.Pointer(&keys32), unsafe.Pointer(&heads32), unsafe.Pointer(&rows32), unsafe.Pointer(&toks32))
			}
			_ = r.d.streamSync(stream)
			refMs := float64(time.Since(t0).Microseconds()) / (1000.0 * iters)

			for range warmup {
				if err := wy.forward(r, shape, tokens, convDev, dotDev, decayDev, betaDev, stateDev, outDev, false); err != nil {
					return err
				}
			}
			_ = r.d.streamSync(stream)
			t1 := time.Now()
			for range iters {
				_ = wy.forward(r, shape, tokens, convDev, dotDev, decayDev, betaDev, stateDev, outDev, false)
			}
			_ = r.d.streamSync(stream)
			wyMs := float64(time.Since(t1).Microseconds()) / (1000.0 * iters)

			// Measure prepare and apply separately.
			numChunks := (tokens + deltaNetWYChunkSize - 1) / deltaNetWYChunkSize
			if numChunks > wy.maxChunks {
				numChunks = wy.maxChunks
			}
			off32, chunks32 := int32(0), int32(numChunks)
			t2 := time.Now()
			for range iters {
				_ = r.gpuLaunch(wy.prepare, numChunks, shape.valueHeads, 128,
					unsafe.Pointer(&convDev), unsafe.Pointer(&dotDev), unsafe.Pointer(&decayDev), unsafe.Pointer(&betaDev),
					unsafe.Pointer(&wy.wBuf), unsafe.Pointer(&wy.uBuf), unsafe.Pointer(&wy.qkBuf),
					unsafe.Pointer(&wy.gammaBuf), unsafe.Pointer(&wy.tailBuf), unsafe.Pointer(&wy.fbBuf),
					unsafe.Pointer(&keys32), unsafe.Pointer(&heads32), unsafe.Pointer(&rows32),
					unsafe.Pointer(&toks32), unsafe.Pointer(&off32))
			}
			_ = r.d.streamSync(stream)
			prepMs := float64(time.Since(t2).Microseconds()) / (1000.0 * iters)

			t3 := time.Now()
			for range iters {
				_ = r.gpuLaunch(wy.applyFP32, shape.valueHeads*4, 1, 256,
					unsafe.Pointer(&convDev), unsafe.Pointer(&dotDev), unsafe.Pointer(&decayDev), unsafe.Pointer(&betaDev),
					unsafe.Pointer(&wy.wBuf), unsafe.Pointer(&wy.uBuf), unsafe.Pointer(&wy.qkBuf),
					unsafe.Pointer(&wy.gammaBuf), unsafe.Pointer(&wy.tailBuf), unsafe.Pointer(&wy.fbBuf),
					unsafe.Pointer(&stateDev), unsafe.Pointer(&outDev),
					unsafe.Pointer(&keys32), unsafe.Pointer(&heads32), unsafe.Pointer(&rows32),
					unsafe.Pointer(&toks32), unsafe.Pointer(&off32), unsafe.Pointer(&chunks32))
			}
			_ = r.d.streamSync(stream)
			applyMs := float64(time.Since(t3).Microseconds()) / (1000.0 * iters)

			r.launchStream = prevStream
			_ = r.d.streamDestroy(stream)
			t.Logf("BENCH tokens=%d: ref=%.4f ms  wy=%.4f ms (prep=%.4f apply=%.4f)  speedup=%.2fx",
				tokens, refMs, wyMs, prepMs, applyMs, refMs/wyMs)
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}
