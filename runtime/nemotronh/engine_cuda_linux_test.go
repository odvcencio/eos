//go:build linux && (amd64 || arm64)

package nemotronh

import (
	"math"
	"math/rand"
	"testing"
)

func TestCUDANemotronHParityAndBench(t *testing.T) {
	eng, err := NewCUDAEngine(0)
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer eng.Close()
	t.Logf("CUDA device: %s (sm_%d%d)", eng.DeviceName, eng.SMMajor, eng.SMMinor)

	rng := rand.New(rand.NewSource(2026))
	cfg := DefaultCascade3Config()
	inter := cfg.MambaIntermediateSize()

	// 1. MambaRMSNormGated parity
	seqN := 8
	gx := randSlice(rng, seqN*inter, 0.8)
	gz := randSlice(rng, seqN*inter, 0.8)
	gw := randSlice(rng, inter, 0.5)
	normCPU := make([]float32, len(gx))
	MambaRMSNormGatedF32(gx, gz, gw, normCPU, seqN, inter, cfg.MambaGroupSize(), cfg.EffectiveRMSNormEps())
	normGPU, err := eng.RunMambaRMSNormGated(gx, gz, gw, seqN, inter, cfg.MambaGroupSize(), cfg.EffectiveRMSNormEps())
	if err != nil {
		t.Fatal(err)
	}
	normDiff := maxAbsDiff(normCPU, normGPU)
	t.Logf("CUDA MambaRMSNormGated (seq=%d, inter=%d, group=%d): max_abs=%.3e", seqN, inter, cfg.MambaGroupSize(), normDiff)
	if normDiff > 1e-5 {
		t.Fatalf("MambaRMSNormGated diff too high: %.3e", normDiff)
	}

	// 2. Mamba-2 selective_state_update decode parity (Cascade-3 dims)
	initS := randSlice(rng, inter*cfg.SSMStateSize, 0.2)
	sx := randSlice(rng, inter, 0.3)
	sB := randSlice(rng, cfg.NGroups*cfg.SSMStateSize, 0.2)
	sC := randSlice(rng, cfg.NGroups*cfg.SSMStateSize, 0.2)
	sDT := randSlice(rng, cfg.MambaNumHeads, 0.3)
	sDTB := randSlice(rng, cfg.MambaNumHeads, 0.2)
	sALog := make([]float32, cfg.MambaNumHeads)
	for h := range sALog {
		sALog[h] = float32(math.Log(float64(h+1) * 0.05))
	}
	sD := randSlice(rng, cfg.MambaNumHeads, 0.5)

	cpuState := append([]float32(nil), initS...)
	cpuY := make([]float32, inter)
	hpg := cfg.MambaNumHeads / cfg.NGroups
	for h := 0; h < cfg.MambaNumHeads; h++ {
		g := h / hpg
		aVal := float32(-math.Exp(float64(sALog[h])))
		dt := clampF32(Softplus(sDT[h]+sDTB[h]), 0, float32(math.Inf(1)))
		dA := float32(math.Exp(float64(dt * aVal)))
		for d := 0; d < cfg.MambaHeadDim; d++ {
			hd := h*cfg.MambaHeadDim + d
			var acc float32
			for n := 0; n < cfg.SSMStateSize; n++ {
				idx := hd*cfg.SSMStateSize + n
				nv := cpuState[idx]*dA + dt*sB[g*cfg.SSMStateSize+n]*sx[hd]
				cpuState[idx] = nv
				acc += nv * sC[g*cfg.SSMStateSize+n]
			}
			cpuY[hd] = acc + sD[h]*sx[hd]
		}
	}
	gpuY, gpuState, err := eng.RunMamba2Step(initS, sx, sB, sC, sDT, sDTB, sALog, sD,
		cfg.MambaNumHeads, cfg.MambaHeadDim, cfg.SSMStateSize, cfg.NGroups, 0, float32(math.Inf(1)))
	if err != nil {
		t.Fatal(err)
	}
	stepYDiff := maxAbsDiff(cpuY, gpuY)
	stepSDiff := maxAbsDiff(cpuState, gpuState)
	t.Logf("CUDA Mamba-2 selective_state_update (64H, d=64, N=128, G=8): y_max_abs=%.3e state_max_abs=%.3e", stepYDiff, stepSDiff)
	if stepYDiff > 1e-5 || stepSDiff > 1e-6 {
		t.Fatalf("selective_state_update diff too high: y=%.3e state=%.3e", stepYDiff, stepSDiff)
	}

	// 3. Mamba-2 SSD chunk-128 prefill vs sequential scan @ Cascade-3 dims, seq=512
	seqLen := 512
	px := randSlice(rng, seqLen*inter, 0.25)
	pB := randSlice(rng, seqLen*cfg.NGroups*cfg.SSMStateSize, 0.15)
	pC := randSlice(rng, seqLen*cfg.NGroups*cfg.SSMStateSize, 0.15)
	pDT := randSlice(rng, seqLen*cfg.MambaNumHeads, 0.3)

	ssdY, ssdSt, scanY, scanSt, ssdMS, scanMS, err := eng.BenchMamba2SSDvsScan(
		px, pB, pC, pDT, sDTB, sALog, sD,
		seqLen, cfg.MambaNumHeads, cfg.MambaHeadDim, cfg.SSMStateSize, cfg.NGroups, 128,
		0, float32(math.Inf(1)), 20)
	if err != nil {
		t.Fatal(err)
	}
	ssdVsScanY := maxAbsDiff(ssdY, scanY)
	ssdVsScanS := maxAbsDiff(ssdSt, scanSt)

	// Also verify against Go CPU SSD on seq=135 (non-multiple of chunk 128).
	mCPU := NewMamba2Mixer(cfg, 0)
	mCPU.DTBias = sDTB
	mCPU.ALog = sALog
	mCPU.D = sD
	cpuStCheck := make([]float32, inter*cfg.SSMStateSize)
	cpuYCheck := mCPU.ForwardSSDScan(px[:135*inter], pB[:135*cfg.NGroups*cfg.SSMStateSize], pC[:135*cfg.NGroups*cfg.SSMStateSize], pDT[:135*cfg.MambaNumHeads], 135, cpuStCheck)
	gpuY135, gpuSt135, _, _, _, _, err := eng.BenchMamba2SSDvsScan(
		px[:135*inter], pB[:135*cfg.NGroups*cfg.SSMStateSize], pC[:135*cfg.NGroups*cfg.SSMStateSize], pDT[:135*cfg.MambaNumHeads],
		sDTB, sALog, sD, 135, cfg.MambaNumHeads, cfg.MambaHeadDim, cfg.SSMStateSize, cfg.NGroups, 128,
		0, float32(math.Inf(1)), 2)
	if err != nil {
		t.Fatal(err)
	}
	cpuParityY := maxAbsDiff(cpuYCheck, gpuY135)
	cpuParityS := maxAbsDiff(cpuStCheck, gpuSt135)
	t.Logf("CUDA Mamba-2 SSD vs Scan (64H, d=64, N=128, G=8, seq=%d): ssd=%.3fms scan=%.3fms speedup=%.2fx | y_diff=%.3e s_diff=%.3e | vs_CPU(seq=135) y=%.3e s=%.3e",
		seqLen, ssdMS, scanMS, scanMS/ssdMS, ssdVsScanY, ssdVsScanS, cpuParityY, cpuParityS)
	if ssdVsScanY > 1e-4 || ssdVsScanS > 1e-4 || cpuParityY > 1e-4 || cpuParityS > 1e-4 {
		t.Fatalf("SSD parity failed: gpuY=%.3e gpuS=%.3e cpuY=%.3e cpuS=%.3e", ssdVsScanY, ssdVsScanS, cpuParityY, cpuParityS)
	}

	// 4. Fused ReLU^2 sparse down_proj MoE @ real Cascade-3 dims (hidden=2688, inter=1856, topk=6)
	hidden := cfg.HiddenSize
	moeInter := cfg.MoeIntermediateSize
	topk := cfg.NumExpertsPerTok
	wDownT := randSlice(rng, topk*moeInter*hidden, 0.05)
	eWeights := randSlice(rng, topk, 0.5)
	for _, sparsity := range []float64{0.80, 0.90} {
		upOut := make([]float32, topk*moeInter)
		active := 0
		for i := range upOut {
			if rng.Float64() >= sparsity {
				upOut[i] = float32(rng.Float64()*1.5 + 0.05)
				active++
			} else {
				upOut[i] = -float32(rng.Float64() * 1.5)
			}
		}
		spOut, dnOut, spMS, dnMS, err := eng.BenchMoESparseReLU2(upOut, wDownT, eWeights, hidden, moeInter, topk, 40)
		if err != nil {
			t.Fatal(err)
		}
		moeDiff := maxAbsDiff(spOut, dnOut)
		t.Logf("CUDA MoE ReLU2 down_proj (H=%d, I=%d, topk=%d, target_sparsity=%.0f%%, actual=%.1f%%): sparse=%.3fms dense=%.3fms speedup=%.2fx max_abs=%.3e",
			hidden, moeInter, topk, sparsity*100, (1.0-float64(active)/float64(len(upOut)))*100,
			spMS, dnMS, dnMS/spMS, moeDiff)
		if moeDiff > 1e-4 {
			t.Fatalf("MoE sparse vs dense diff too high: %.3e", moeDiff)
		}
	}

	// 5. NoPE GQA Q4 KV decode parity (32Q, 2KV, d=128)
	kvCache := &AttnLayerKVCache{LayerIdx: 0, IsQ4: true, NumKV: cfg.NumKeyValueHeads, HeadDim: cfg.HeadDim}
	kvSeq := 160
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	for tok := 0; tok < kvSeq; tok++ {
		if err := kvCache.AppendToken(randSlice(rng, kvDim, 0.4), randSlice(rng, kvDim, 0.4)); err != nil {
			t.Fatal(err)
		}
	}
	qVec := randSlice(rng, cfg.NumAttentionHeads*cfg.HeadDim, 0.3)
	gpuAttn, err := eng.RunNoPEGQADecodeQ4(qVec, kvCache, cfg.NumAttentionHeads)
	if err != nil {
		t.Fatal(err)
	}
	// CPU reference against exact same Q4 cache
	cpuAttn := make([]float32, len(gpuAttn))
	kBuf := make([]float32, cfg.HeadDim)
	vBuf := make([]float32, cfg.HeadDim)
	rep := cfg.NumAttentionHeads / cfg.NumKeyValueHeads
	sc := float32(1.0 / math.Sqrt(float64(cfg.HeadDim)))
	for h := 0; h < cfg.NumAttentionHeads; h++ {
		kvh := h / rep
		scores := make([]float32, kvSeq)
		maxS := float32(-math.MaxFloat32)
		for s := 0; s < kvSeq; s++ {
			_ = kvCache.ReadKV(s, kvh, kBuf, vBuf)
			var dot float32
			for d := 0; d < cfg.HeadDim; d++ {
				dot += qVec[h*cfg.HeadDim+d] * kBuf[d]
			}
			scores[s] = dot * sc
			if scores[s] > maxS {
				maxS = scores[s]
			}
		}
		var sumE float32
		for s := 0; s < kvSeq; s++ {
			scores[s] = float32(math.Exp(float64(scores[s] - maxS)))
			sumE += scores[s]
		}
		for s := 0; s < kvSeq; s++ {
			_ = kvCache.ReadKV(s, kvh, kBuf, vBuf)
			p := scores[s] / sumE
			for d := 0; d < cfg.HeadDim; d++ {
				cpuAttn[h*cfg.HeadDim+d] += p * vBuf[d]
			}
		}
	}
	attnDiff := maxAbsDiff(cpuAttn, gpuAttn)
	t.Logf("CUDA NoPE GQA Q4 decode (32Q, 2KV, d=128, seq=%d): max_abs=%.3e", kvSeq, attnDiff)
	if attnDiff > 1e-5 {
		t.Fatalf("NoPE GQA Q4 diff too high: %.3e", attnDiff)
	}

	// 6. Q4_0 and TQ3 Hadamard GEMV parity
	wMat := randSlice(rng, 128*256, 0.3)
	xVec := randSlice(rng, 256, 0.4)
	q4m, _ := PackQ4_0(wMat, 128, 256)
	q4CPU := make([]float32, 128)
	_ = Q4_0GEMV(q4m, xVec, q4CPU)
	q4GPU, err := eng.RunQ4GEMV(q4m, xVec)
	if err != nil {
		t.Fatal(err)
	}
	q4Diff := maxAbsDiff(q4CPU, q4GPU)
	tq3m, _ := PackTQ3(wMat, 128, 256, true)
	tq3CPU := make([]float32, 128)
	_ = TQ3GEMV(tq3m, xVec, tq3CPU)
	tq3GPU, err := eng.RunTQ3GEMV(tq3m, xVec)
	if err != nil {
		t.Fatal(err)
	}
	tq3Diff := maxAbsDiff(tq3CPU, tq3GPU)
	t.Logf("CUDA GEMV parity (128x256): Q4_0 max_abs=%.3e | TQ3_Hadamard max_abs=%.3e", q4Diff, tq3Diff)
	if q4Diff > 1e-4 || tq3Diff > 1e-4 {
		t.Fatalf("GEMV parity failed: q4=%.3e tq3=%.3e", q4Diff, tq3Diff)
	}
}
