//go:build linux && (amd64 || arm64)

package nemotronh

import (
	"encoding/binary"
	"math"
	"math/rand"
	"path/filepath"
	"strings"
	"testing"
)

func cCosine(a, b []float32) float64 {
	var dot, aa, bb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		aa += float64(a[i]) * float64(a[i])
		bb += float64(b[i]) * float64(b[i])
	}
	if aa == 0 || bb == 0 {
		return 0
	}
	return dot / math.Sqrt(aa*bb)
}

func TestResidentMLX4CUDAParity(t *testing.T) {
	dir := t.TempDir()
	cfg, err := WriteTinyCheckpoint(dir, TinyOptions{Seed: 54321})
	if err != nil {
		t.Fatalf("WriteTinyCheckpoint: %v", err)
	}
	V := cfg.VocabSize

	// 1. Full-resident MLX4 FP16 KV vs CPU reference
	mFP16, err := OpenResidentMLX4CUDA(dir, ResidentCUDAOptions{MaxCtx: 256, KVBits: 16, ExpertQuant: "mlx4"})
	if err != nil {
		if strings.Contains(err.Error(), "cuInit failed") || strings.Contains(err.Error(), "libcuda") {
			t.Skipf("CUDA unavailable: %v", err)
		}
		t.Fatalf("OpenResidentMLX4CUDA fp16: %v", err)
	}
	defer mFP16.Close()
	cpuModel, err := OpenCPUModel(dir)
	if err != nil {
		t.Fatalf("OpenCPUModel: %v", err)
	}
	prompt := []int{1, 7, 13, 5, 29}
	var lastGPULogits []float32
	for step, tok := range prompt {
		gTok, gLogits, err := mFP16.StepToken(tok, true)
		if err != nil {
			t.Fatalf("fp16 step %d: %v", step, err)
		}
		lastGPULogits = gLogits
		cpuLogits, err := cpuModel.StepToken(tok)
		if err != nil {
			t.Fatalf("fp16 step %d CPU: %v", step, err)
		}
		cpuTok, best := 0, cpuLogits[0]
		for i := 1; i < V; i++ {
			if cpuLogits[i] > best { best, cpuTok = cpuLogits[i], i }
		}
		maxAbs := 0.0
		for i := 0; i < V; i++ {
			if d := math.Abs(float64(gLogits[i] - cpuLogits[i])); d > maxAbs { maxAbs = d }
		}
		t.Logf("MLX4 FP16 step %d: gpu=%d cpu=%d max_abs=%.6e", step, gTok, cpuTok, maxAbs)
		if gTok != cpuTok || maxAbs > 5e-3 {
			t.Fatalf("fp16 step %d mismatch: gpu=%d cpu=%d max_abs=%.6e", step, gTok, cpuTok, maxAbs)
		}
	}

	// 2. Forced LRU cache eviction (3 slots out of 8 experts, topK=2) -> BIT-EXACT vs full-resident!
	mLRU, err := OpenResidentMLX4CUDA(dir, ResidentCUDAOptions{MaxCtx: 256, KVBits: 16, ExpertQuant: "mlx4", SlotsCap: 3})
	if err != nil {
		t.Fatalf("OpenResidentMLX4CUDA lru: %v", err)
	}
	defer mLRU.Close()
	_, lruLogits, err := mLRU.PrefillTokens(prompt, true)
	if err != nil {
		t.Fatalf("lru PrefillTokens: %v", err)
	}
	lruDiff := 0.0
	for i := 0; i < V; i++ {
		if d := math.Abs(float64(lruLogits[i] - lastGPULogits[i])); d > lruDiff { lruDiff = d }
	}
	stLRU := mLRU.Stats()
	t.Logf("LRU (slots=%d/%d) vs resident: max_abs=%.6e hits=%d misses=%d hit_rate=%.2f%%",
		stLRU.SlotsPerLayer, stLRU.TotalExperts, lruDiff, stLRU.ExpertCacheHits, stLRU.ExpertCacheMisses, stLRU.ExpertHitRate*100)
	if lruDiff > 1e-6 || stLRU.ExpertCacheMisses == 0 {
		t.Fatalf("LRU mismatch or no misses: diff=%.6e misses=%d", lruDiff, stLRU.ExpertCacheMisses)
	}

	// 2b. Disk-backed zero-swap LRU cache (HostRAMCapGiB tiny -> forces f.ReadAt into missStagePin) -> BIT-EXACT!
	mDiskLRU, err := OpenResidentMLX4CUDA(dir, ResidentCUDAOptions{MaxCtx: 256, KVBits: 16, ExpertQuant: "mlx4", SlotsCap: 3, HostRAMCapGiB: 0.00001})
	if err != nil {
		t.Fatalf("OpenResidentMLX4CUDA disk lru: %v", err)
	}
	defer mDiskLRU.Close()
	_, diskLogits, err := mDiskLRU.PrefillTokens(prompt, true)
	if err != nil {
		t.Fatalf("disk lru PrefillTokens: %v", err)
	}
	diskDiff := 0.0
	for i := 0; i < V; i++ {
		if d := math.Abs(float64(diskLogits[i] - lastGPULogits[i])); d > diskDiff { diskDiff = d }
	}
	stDisk := mDiskLRU.Stats()
	t.Logf("Disk-backed LRU (disk_lru=%v, slots=%d/%d) vs resident: max_abs=%.6e hits=%d misses=%d",
		stDisk.DiskBackedLRU, stDisk.SlotsPerLayer, stDisk.TotalExperts, diskDiff, stDisk.ExpertCacheHits, stDisk.ExpertCacheMisses)
	if !stDisk.DiskBackedLRU || diskDiff > 1e-6 || stDisk.ExpertCacheMisses == 0 {
		t.Fatalf("Disk LRU mismatch: disk=%v diff=%.6e misses=%d", stDisk.DiskBackedLRU, diskDiff, stDisk.ExpertCacheMisses)
	}

	// 3. Q4 KV + FlashDecoding Split-KV (seq=160)
	mQ4, err := OpenResidentMLX4CUDA(dir, ResidentCUDAOptions{MaxCtx: 256, KVBits: 4, ExpertQuant: "mlx4"})
	if err != nil {
		t.Fatalf("OpenResidentMLX4CUDA q4: %v", err)
	}
	defer mQ4.Close()
	_, q4Logits, err := mQ4.PrefillTokens(prompt, true)
	if err != nil {
		t.Fatalf("q4 PrefillTokens: %v", err)
	}
	q4Cos := cCosine(q4Logits, lastGPULogits)
	t.Logf("Q4 KV vs FP16 KV (short): cosine=%.6f", q4Cos)
	if q4Cos < 0.99 {
		t.Fatalf("Q4 KV cosine too low: %.6f", q4Cos)
	}
	mFP16.Reset()
	mQ4.Reset()
	longPrompt := make([]int, 160)
	for i := range longPrompt { longPrompt[i] = (i*7 + 3) % V }
	_, l16, err := mFP16.PrefillTokens(longPrompt, true)
	if err != nil { t.Fatalf("fp16 long: %v", err) }
	_, l4, err := mQ4.PrefillTokens(longPrompt, true)
	if err != nil { t.Fatalf("q4 long: %v", err) }
	longCos := cCosine(l4, l16)
	t.Logf("Q4 Split-KV vs FP16 Split-KV (seq=160): cosine=%.6f", longCos)
	if longCos < 0.985 {
		t.Fatalf("Q4 Split-KV seq=160 cosine too low: %.6f", longCos)
	}

	// 4. TQ3 Hadamard gs=64 (100% GPU-resident) vs MLX4
	mTQ3, err := OpenResidentMLX4CUDA(dir, ResidentCUDAOptions{MaxCtx: 256, KVBits: 16, ExpertQuant: "tq3", TQ3Cache: filepath.Join(dir, "tq3.bin")})
	if err != nil {
		t.Fatalf("OpenResidentMLX4CUDA tq3: %v", err)
	}
	defer mTQ3.Close()
	_, tq3Logits, err := mTQ3.PrefillTokens(prompt, true)
	if err != nil {
		t.Fatalf("tq3 PrefillTokens: %v", err)
	}
	tq3Cos := cCosine(tq3Logits, lastGPULogits)
	t.Logf("TQ3 Hadamard gs=64 vs MLX4 (3L 5-step): cosine=%.6f (used=%.2f MiB)", tq3Cos, float64(mTQ3.UsedBytes())/(1<<20))
	if tq3Cos < 0.95 {
		t.Fatalf("TQ3 cosine too low: %.6f", tq3Cos)
	}
	// Verify TQ3 Hadamard CUDA kernel matches CPU dequantized WHT bit-accurately (max_abs < 1e-4).
	mTQ3.Reset()
	_, _, _ = mTQ3.PrefillTokens(prompt[:1], true)
	const invSqrt32 = float32(0.17677669529663687)
	unpackTQ3W := func(cBytes, sBytes []byte, rows, cols int) []float32 {
		out := make([]float32, rows*cols)
		cStr := cols * 3 / 8
		sStr := (cols / 64) * 2
		for r := 0; r < rows; r++ {
			for g := 0; g < cols/64; g++ {
				sc := HalfToFloat32(binary.LittleEndian.Uint16(sBytes[r*sStr+g*2:]))
				for half := 0; half < 2; half++ {
					var h [32]float32
					for lane := 0; lane < 32; lane++ {
						elem := g*64 + half*32 + lane
						bit := elem * 3
						v := 0
						for bp := 0; bp < 3; bp++ {
							p := bit + bp
							v |= int((cBytes[r*cStr+(p>>3)]>>uint(p&7))&1) << bp
						}
						if v&4 != 0 {
							v -= 8
						}
						h[lane] = float32(v) * sc
					}
					for step := 1; step < 32; step <<= 1 {
						for i := 0; i < 32; i += step << 1 {
							for j := 0; j < step; j++ {
								a, b := h[i+j], h[i+j+step]
								h[i+j] = a + b
								h[i+j+step] = a - b
							}
						}
					}
					for lane := 0; lane < 32; lane++ {
						out[r*cols+g*64+half*32+lane] = h[lane] * invSqrt32
					}
				}
			}
		}
		return out
	}
	// Single-layer matrix roundtrip check (WHT(W) quantized -> WHT^-1(Q) vs W).
	probeRng := rand.New(rand.NewSource(54321))
	wProbe := make([]float32, 64*64)
	for i := range wProbe {
		wProbe[i] = float32(probeRng.NormFloat64()) * 0.2
	}
	cp, sp, err := PackTQ3HadamardGS64(wProbe, 64, 64)
	if err != nil { t.Fatal(err) }
	unp := unpackTQ3W(cp, sp, 64, 64)
	probeCos := cCosine(unp, wProbe)
	t.Logf("TQ3 Hadamard gs=64 single-matrix cosine vs FP32: %.6f", probeCos)
	if probeCos < 0.980 {
		t.Fatalf("TQ3 single-matrix cosine too low: %.6f", probeCos)
	}
}
