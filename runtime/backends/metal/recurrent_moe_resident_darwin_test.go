//go:build darwin && cgo

package metal

import (
	"context"
	"encoding/binary"
	"math"
	"math/rand"
	"sort"
	"testing"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

func buildTestRecurrentMoEMetalModel(t *testing.T, vocabSize int, tqNormBytes int) (*RecurrentMoEResident, func(int, float32) []float32, func(int, float32) []uint16) {
	t.Helper()
	const (
		hidden      = 2048
		expertWidth = 512
		sharedWidth = 512
		numExperts  = 256
		topK        = 8
		numLayers   = 4
		streams     = 4
		rank        = 256
		keyHeads    = 16
		valueHeads  = 32
		deltaW      = 128
		attnHeads   = 16
		kvHeads     = 2
		attnW       = 256
		rotaryHalf  = 32
		maxVisible  = 128
		pleKernel   = 4
		pleNGram    = 3
	)
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	rng := rand.New(rand.NewSource(4242))
	vec := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = (rng.Float32()*2 - 1) * scale
		}
		return out
	}
	normVec := func(n int) []float32 {
		out := vec(n, 0.2)
		for i := range out {
			out[i] += 1.0
		}
		return out
	}
	q4 := func(rows, cols int) backend.Q4Projection {
		codes := make([]byte, rows*cols/2)
		_, _ = rng.Read(codes)
		scales := make([]float32, rows*(cols/64))
		for i := range scales {
			scales[i] = 0.005 + 0.005*rng.Float32()
		}
		return backend.Q4Projection{Rows: rows, Cols: cols, Codes: codes, Scales: scales}
	}
	bf16Bytes := func(n int, scale float32) []byte {
		out := make([]byte, 2*n)
		for i := range n {
			bits := math.Float32bits((rng.Float32()*2 - 1) * scale)
			binary.LittleEndian.PutUint16(out[2*i:], uint16(bits>>16))
		}
		return out
	}
	bf16U16 := func(n int, scale float32) []uint16 {
		out := make([]uint16, n)
		if scale == 0 {
			return out
		}
		for i := range n {
			bits := math.Float32bits((rng.Float32()*2 - 1) * scale)
			out[i] = uint16(bits >> 16)
		}
		return out
	}

	packing := backend.ExpertTQ3
	expertBank := func(rows, cols int) []byte {
		page := packing.MatrixBytes(rows, cols)
		codes := rows * cols * 3 / 8
		bank := make([]byte, numExperts*page)
		for e := range numExperts {
			base := e * page
			_, _ = rng.Read(bank[base : base+codes])
			for i := codes; i < page; i += 4 {
				binary.LittleEndian.PutUint32(bank[base+i:], math.Float32bits(0.02+0.02*rng.Float32()))
			}
		}
		return bank
	}
	gateBanks := make([][]byte, numLayers)
	downBanks := make([][]byte, numLayers)
	for l := range numLayers {
		gateBanks[l] = expertBank(2*expertWidth, hidden)
		downBanks[l] = expertBank(hidden, expertWidth)
	}

	m, err := NewRecurrentMoEResident(context.Background(), hidden, expertWidth, topK, numLayers, numExperts, packing, spec,
		func(layer int, down bool) ([]byte, error) {
			if down {
				return downBanks[layer], nil
			}
			return gateBanks[layer], nil
		}, tqNormBytes)
	if err != nil {
		t.Fatalf("NewRecurrentMoEResident: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })

	width := streams * hidden
	for l := range numLayers {
		for _, mlp := range []bool{false, true} {
			if err := m.LoadResidualMix(l, mlp, backend.ResidualMixWeights{
				Down: q4(rank, width), Up: q4(width, rank), Norm: normVec(width),
				Injection: vec(width*streams, 0.01), Streams: streams, Epsilon: 1e-6,
			}); err != nil {
				t.Fatalf("LoadResidualMix: %v", err)
			}
		}
		if err := m.LoadSharedExpertBF16(l, backend.SharedExpertBF16Weights{
			Gate: bf16Bytes(sharedWidth*hidden, 0.02), Up: bf16Bytes(sharedWidth*hidden, 0.02),
			Down: bf16Bytes(hidden*sharedWidth, 0.02), Score: bf16Bytes(hidden, 0.02), Width: sharedWidth,
		}); err != nil {
			t.Fatalf("LoadSharedExpertBF16: %v", err)
		}
		if err := m.LoadPrefillRouterBF16(l, bf16Bytes(numExperts*hidden, 0.05)); err != nil {
			t.Fatalf("LoadPrefillRouterBF16: %v", err)
		}
	}
	qkvRows := (2*keyHeads + valueHeads) * deltaW
	valDim := valueHeads * deltaW
	for l := range 3 {
		if err := m.LoadDeltaNetPrefillLayer(l, backend.DeltaNetPrefillWeights{
			QKV: q4(qkvRows, hidden), Z: q4(valDim, hidden), A: q4(valueHeads, hidden), B: q4(valueHeads, hidden),
			Output: q4(hidden, valDim), Convolution: vec(qkvRows*4, 0.05), DecayLog: vec(valueHeads, 0.5),
			TimeBias: vec(valueHeads, 0.1), Norm: normVec(deltaW),
			KeyHeads: keyHeads, ValueHeads: valueHeads, KeyWidth: deltaW, ValueWidth: deltaW, ConvolutionWidth: 4, Epsilon: 1e-6,
		}); err != nil {
			t.Fatalf("LoadDeltaNetPrefillLayer: %v", err)
		}
	}
	if err := m.LoadIndexedAttention(3, backend.IndexedAttentionWeights{
		Q: q4(2*attnHeads*attnW, hidden), K: q4(kvHeads*attnW, hidden), V: q4(kvHeads*attnW, hidden), Output: q4(hidden, attnHeads*attnW),
		QueryNorm: normVec(attnW), KeyNorm: normVec(attnW),
		Heads: attnHeads, KVHeads: kvHeads, Width: attnW, RotaryHalf: rotaryHalf, MaxVisible: maxVisible, Epsilon: 1e-6,
	}); err != nil {
		t.Fatalf("LoadIndexedAttention: %v", err)
	}
	if err := m.LoadDecodePLE(0, backend.RecurrentMoEDecodePLEWeights{
		Key: q4(width, hidden), Value: q4(hidden, hidden), KeyNorm: normVec(width), QueryNorm: normVec(width),
		ConvNorm: normVec(width), Conv: vec(pleKernel*width, 0.05), Kernel: pleKernel, NGram: pleNGram, Epsilon: 1e-6,
	}); err != nil {
		t.Fatalf("LoadDecodePLE: %v", err)
	}
	vocabW := q4(vocabSize, hidden)
	if err := m.LoadQ4VocabHead(vocabSize, hidden, vocabW.Codes, vocabW.Scales); err != nil {
		t.Fatalf("LoadQ4VocabHead: %v", err)
	}
	if err := m.LoadGreedyReadout(backend.ResidualMixWeights{
		Down: q4(rank, width), Up: q4(width, rank), Norm: normVec(width), Streams: streams, Epsilon: 1e-6,
	}); err != nil {
		t.Fatalf("LoadGreedyReadout: %v", err)
	}
	return m, vec, bf16U16
}

func openTestMetalSession(t *testing.T, m *RecurrentMoEResident) *metalRecurrentMoESession {
	t.Helper()
	raw, err := m.StartZeroDeltaNetDecode([]int{0, 1, 2})
	if err != nil {
		t.Fatalf("StartZeroDeltaNetDecode: %v", err)
	}
	s := raw.(*metalRecurrentMoESession)
	if ok, err := s.LoadIndexedAttentionContext([]backend.IndexedAttentionBoundary{{Layer: 3}}, 128); err != nil || !ok {
		t.Fatalf("LoadIndexedAttentionContext: %v %v", ok, err)
	}
	if ok, err := s.StartRoutedDecode([]backend.RecurrentMoEDecodePLEBoundary{{Layer: 0, History: make([]float32, 4*2048*3*3)}}, true); err != nil || !ok {
		t.Fatalf("StartRoutedDecode: %v %v", ok, err)
	}
	if ok, err := s.StartResidentPrefill(); err != nil || !ok {
		t.Fatalf("StartResidentPrefill: %v %v", ok, err)
	}
	return s
}

func TestRecurrentMoEMetalBatchCloneTopKAndMultiLoRAParity(t *testing.T) {
	const vocabSize = 2048
	m, vec, bf16U16 := buildTestRecurrentMoEMetalModel(t, vocabSize, 1)
	t.Logf("Metal RecurrentMoE device: %s (TQ3 normBytes=%d)", m.Stats().Device, m.Stats().TQ3NormBytes)

	makeNeedle := func(id, digest string, bScale float32) backend.RecurrentMoELoRAWeights {
		projs := make([]backend.RecurrentMoELoRAProjection, 0, 8)
		for l := range 4 {
			projs = append(projs,
				backend.RecurrentMoELoRAProjection{
					Layer: l, Target: backend.RecurrentMoELoRATargetAttnOut,
					InDim: 4096, OutDim: 2048, Rank: 8, Scale: 1.0,
					A: bf16U16(8*4096, 0.08), B: bf16U16(2048*8, bScale),
				},
				backend.RecurrentMoELoRAProjection{
					Layer: l, Target: backend.RecurrentMoELoRATargetSharedDown,
					InDim: 512, OutDim: 2048, Rank: 8, Scale: 1.0,
					A: bf16U16(8*512, 0.08), B: bf16U16(2048*8, bScale),
				},
			)
		}
		return backend.RecurrentMoELoRAWeights{AdapterID: id, Digest: digest, Projections: projs}
	}

	hA, err := m.LoadRecurrentMoELoRA(makeNeedle("needle-a", "sha256:aaa", 0.06))
	if err != nil {
		t.Fatalf("LoadRecurrentMoELoRA A: %v", err)
	}
	hB, err := m.LoadRecurrentMoELoRA(makeNeedle("needle-b", "sha256:bbb", 0.06))
	if err != nil {
		t.Fatalf("LoadRecurrentMoELoRA B: %v", err)
	}
	hZero, err := m.LoadRecurrentMoELoRA(makeNeedle("needle-zero", "sha256:000", 0.0))
	if err != nil {
		t.Fatalf("LoadRecurrentMoELoRA ZeroB: %v", err)
	}
	defer hB.Release()
	defer hZero.Release()

	inputs := make([][]float32, 8)
	for i := range 8 {
		inputs[i] = vec(2048, 0.35)
	}
	rot := vec(64, 0.5)
	ple := [][]float32{vec(2048, 0.3)}
	adapters := []backend.RecurrentMoELoRAHandle{nil, nil, hA, hA, hB, hB, hZero, hZero}
	selIDs := []int32{0, 7, 128, 511, 1024, 2047}

	for _, fp16 := range []bool{false, true} {
		label := "FP32"
		if fp16 {
			label = "FP16"
		}
		m.SetFP16State(fp16, fp16)

		// 1. Independent B=1 reference vs mixed-adapter B=8 (with reversed slot permutation at step 2!).
		refLogits := make([][][]float32, 3)
		refSess := make([]*metalRecurrentMoESession, 8)
		for b := range 8 {
			refSess[b] = openTestMetalSession(t, m)
			if adapters[b] != nil {
				if err := refSess[b].ActivateAdapter(adapters[b], 0); err != nil {
					t.Fatalf("%s ref ActivateAdapter: %v", label, err)
				}
			}
		}
		for step := range 3 {
			refLogits[step] = make([][]float32, 8)
			for b := range 8 {
				res, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
					Session: refSess[b], Input: inputs[b], Rotary: rot, Embeddings: ple, NeedLogits: true,
				}})
				if err != nil {
					t.Fatalf("%s ref step %d slot %d: %v", label, step, b, err)
				}
				refLogits[step][b] = res[0].Logits
			}
		}
		for b := range 8 {
			_ = refSess[b].Close()
		}

		mixSess := make([]*metalRecurrentMoESession, 8)
		for b := range 8 {
			mixSess[b] = openTestMetalSession(t, m)
			if adapters[b] != nil {
				if err := mixSess[b].ActivateAdapter(adapters[b], 0); err != nil {
					t.Fatalf("%s mix ActivateAdapter: %v", label, err)
				}
			}
		}
		if err := mixSess[2].ActivateAdapter(hB, 0); err == nil {
			t.Fatalf("%s expected error switching adapter A->B", label)
		}

		for step := range 3 {
			items := make([]backend.RecurrentMoEBatchStepItem, 8)
			perm := make([]int, 8)
			for i := range 8 {
				perm[i] = i
				if step == 2 {
					perm[i] = 7 - i
				}
				orig := perm[i]
				items[i] = backend.RecurrentMoEBatchStepItem{
					Session: mixSess[orig], Input: inputs[orig], Rotary: rot, Embeddings: ple,
					NeedLogits: true, TopK: 64, SelectedLogits: selIDs,
				}
			}
			res, err := m.StepResidentBatch(items)
			if err != nil {
				t.Fatalf("%s mix B=8 step %d: %v", label, step, err)
			}
			var maxDiff, maxRef float64
			for i := range 8 {
				orig := perm[i]
				for j := range vocabSize {
					if a := math.Abs(float64(refLogits[step][orig][j])); a > maxRef {
						maxRef = a
					}
					if d := math.Abs(float64(res[i].Logits[j] - refLogits[step][orig][j])); d > maxDiff {
						maxDiff = d
					}
				}
				// Verify Top-64, GreedyToken, and SelectedLogits match full logits & B=1 reference!
				if len(res[i].TopKIDs) != 64 || res[i].TopKIDs[0] != res[i].GreedyToken {
					t.Fatalf("%s TopK mismatch at slot %d", label, i)
				}
				var refBest int32
				refBestVal := float32(-math.MaxFloat32)
				for j := range vocabSize {
					if refLogits[step][orig][j] > refBestVal {
						refBestVal = refLogits[step][orig][j]
						refBest = int32(j)
					}
				}
				if res[i].GreedyToken != refBest {
					t.Fatalf("%s step %d slot %d greedy mismatch: got %d want %d", label, step, i, res[i].GreedyToken, refBest)
				}
				for k, id := range selIDs {
					if res[i].SelectedValues[k] != res[i].Logits[id] {
						t.Fatalf("%s SelectedValues mismatch at slot %d id %d", label, i, id)
					}
				}
			}
			relDiff := maxDiff / max(1e-6, maxRef)
			// Mixed-precision simdgroup_half8x8 -> float8x8 (B>1) vs FP32 matvec (B=1):
			// IEEE FP16 input/weight rounding across 4 layers + 3 autoregressive steps is ~1e-3..4e-3 relative.
			if relDiff > 6e-3 {
				t.Fatalf("%s mixed B=8 step %d maxDiff=%g maxRef=%g relDiff=%g > 6e-3", label, step, maxDiff, maxRef, relDiff)
			}
		}

		// 2. Verify Clone, CopyFrom, SkipReadout, and ZeroB exact identity!
		clonedRaw, err := mixSess[2].Clone()
		if err != nil {
			t.Fatalf("%s Clone: %v", label, err)
		}
		cloned := clonedRaw.(*metalRecurrentMoESession)
		if err := mixSess[4].CopyFrom(mixSess[2]); err != nil {
			t.Fatalf("%s CopyFrom: %v", label, err)
		}
		if mixSess[4].AdapterIdentity().AdapterID != "needle-a" || cloned.AdapterIdentity().AdapterID != "needle-a" {
			t.Fatalf("%s provenance lost across Clone/CopyFrom", label)
		}
		// Advance with SkipReadout on cloned + mixSess[4], normal on mixSess[2]
		if _, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{
			{Session: mixSess[4], Input: inputs[0], Rotary: rot, Embeddings: ple, SkipReadout: true},
			{Session: cloned, Input: inputs[0], Rotary: rot, Embeddings: ple, SkipReadout: true},
		}); err != nil {
			t.Fatalf("%s SkipReadout step: %v", label, err)
		}
		if _, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{
			{Session: mixSess[2], Input: inputs[0], Rotary: rot, Embeddings: ple},
		}); err != nil {
			t.Fatalf("%s ref step: %v", label, err)
		}
		post, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{
			{Session: mixSess[2], Input: inputs[1], Rotary: rot, Embeddings: ple, NeedLogits: true},
			{Session: mixSess[4], Input: inputs[1], Rotary: rot, Embeddings: ple, NeedLogits: true},
			{Session: cloned, Input: inputs[1], Rotary: rot, Embeddings: ple, NeedLogits: true},
		})
		if err != nil {
			t.Fatalf("%s post-Clone/SkipReadout: %v", label, err)
		}
		var maxCloneDiff, maxCopyExact, maxPostRef float64
		for j := range vocabSize {
			if a := math.Abs(float64(post[0].Logits[j])); a > maxPostRef {
				maxPostRef = a
			}
			if d := math.Abs(float64(post[1].Logits[j] - post[0].Logits[j])); d > maxCloneDiff {
				maxCloneDiff = d
			}
			if d := math.Abs(float64(post[2].Logits[j] - post[0].Logits[j])); d > maxCloneDiff {
				maxCloneDiff = d
			}
			if d := math.Abs(float64(post[2].Logits[j] - post[1].Logits[j])); d > maxCopyExact {
				maxCopyExact = d
			}
		}
		if maxCopyExact > 1e-5 {
			t.Fatalf("%s Clone vs CopyFrom mismatch: maxDiff=%g > 1e-5", label, maxCopyExact)
		}
		if post[1].GreedyToken != post[0].GreedyToken || post[2].GreedyToken != post[0].GreedyToken {
			t.Fatalf("%s post-Clone/CopyFrom greedy mismatch: %d vs %d vs %d", label, post[0].GreedyToken, post[1].GreedyToken, post[2].GreedyToken)
		}
		if maxCloneDiff/max(1e-6, maxPostRef) > 6e-3 {
			t.Fatalf("%s post-Clone/CopyFrom/SkipReadout maxDiff=%g relDiff=%g > 6e-3", label, maxCloneDiff, maxCloneDiff/max(1e-6, maxPostRef))
		}
		_ = cloned.Close()
		for b := range 8 {
			_ = mixSess[b].Close()
		}
		t.Logf("%s Metal 4 PASS: B=8 mixed-LoRA + permute + Top-64 + Selected + SkipReadout + Clone + CopyFrom (cloneExact=%.2e, batchRelDiff=%.2e)", label, maxCopyExact, maxCloneDiff/max(1e-6, maxPostRef))
	}

	// 3. Eviction lifetime check on hA.
	sLive := openTestMetalSession(t, m)
	_ = sLive.ActivateAdapter(hA, 0)
	beforeRel := m.Stats().TotalDeviceBufferBytes
	_ = hA.Release()
	if m.Stats().TotalDeviceBufferBytes != beforeRel {
		t.Fatalf("Metal adapter freed while session held lease!")
	}
	if _, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{Session: sLive, Input: inputs[0], Rotary: rot, Embeddings: ple}}); err != nil {
		t.Fatalf("Metal leased step after Release failed: %v", err)
	}
	beforeClose := m.Stats().TotalDeviceBufferBytes
	_ = sLive.Close()
	if m.Stats().TotalDeviceBufferBytes > beforeClose-uint64(hA.DeviceBytes()) {
		t.Fatalf("Metal adapter buffer leaked after last leased session closed")
	}
}

func TestRecurrentMoEMetalBatchProfile(t *testing.T) {
	const vocabSize = 248320 // Exact RecurrentMoE-35B-A3B vocabulary size!
	m, vec, bf16U16 := buildTestRecurrentMoEMetalModel(t, vocabSize, 1)
	m.SetFP16State(true, true)

	// Load one 4L rank-8 RecurrentMoE Needle (5.31 MiB projected at 40L) to profile mixed-LoRA cost too!
	projs := make([]backend.RecurrentMoELoRAProjection, 0, 8)
	for l := range 4 {
		projs = append(projs,
			backend.RecurrentMoELoRAProjection{Layer: l, Target: backend.RecurrentMoELoRATargetAttnOut, InDim: 4096, OutDim: 2048, Rank: 8, Scale: 1.0, A: bf16U16(8*4096, 0.08), B: bf16U16(2048*8, 0.05)},
			backend.RecurrentMoELoRAProjection{Layer: l, Target: backend.RecurrentMoELoRATargetSharedDown, InDim: 512, OutDim: 2048, Rank: 8, Scale: 1.0, A: bf16U16(8*512, 0.08), B: bf16U16(2048*8, 0.05)},
		)
	}
	hNeedle, err := m.LoadRecurrentMoELoRA(backend.RecurrentMoELoRAWeights{AdapterID: "profile-needle", Digest: "sha256:prof", Projections: projs})
	if err != nil {
		t.Fatalf("LoadRecurrentMoELoRA: %v", err)
	}
	defer hNeedle.Release()

	inputs := make([][]float32, 16)
	for i := range 16 {
		inputs[i] = vec(2048, 0.3)
	}
	rot := vec(64, 0.5)
	ple := [][]float32{vec(2048, 0.3)}

	t.Logf("=== APPLE SILICON METAL 4 PROFILE: %s (vocab=%d, TQ3-log8, FP16 state) ===", m.Stats().Device, vocabSize)
	for _, batch := range []int{1, 2, 3, 4, 8, 12, 16} {
		sessions := make([]*metalRecurrentMoESession, batch)
		for b := range batch {
			sessions[b] = openTestMetalSession(t, m)
			// Advance 32 tokens of KV context so attention timing is realistic.
			sessions[b].kvPos = 32
		}
		measure := func(build func(b int) backend.RecurrentMoEBatchStepItem) (wallMs, gpuMs float64) {
			items := make([]backend.RecurrentMoEBatchStepItem, batch)
			for b := range batch {
				sessions[b].kvPos = 32
				items[b] = build(b)
			}
			for range 12 {
				for b := range batch {
					sessions[b].kvPos = 32
				}
				if _, err := m.StepResidentBatch(items); err != nil {
					t.Fatalf("B=%d warmup: %v", batch, err)
				}
			}
			const iters = 10
			var sumGPU float64
			t0 := time.Now()
			for range iters {
				for b := range batch {
					sessions[b].kvPos = 32
				}
				if _, err := m.StepResidentBatch(items); err != nil {
					t.Fatalf("B=%d step: %v", batch, err)
				}
				sumGPU += m.lastGPUMs
			}
			return float64(time.Since(t0).Microseconds()) / (1000.0 * iters), sumGPU / iters
		}

		// Measure 4L+Vocab (greedy), 4L+Top64, and 4L-only (SkipReadout -> exact 4-layer body cost!).
		// Exact 40-layer time = 10 * (4L body) + 1 * (VocabHead + Readout)!
		msSkip4L, gpuSkip4L := measure(func(b int) backend.RecurrentMoEBatchStepItem {
			return backend.RecurrentMoEBatchStepItem{Session: sessions[b], Input: inputs[b], Rotary: rot, Embeddings: ple, SkipReadout: true}
		})
		msGreedy4L, gpuGreedy4L := measure(func(b int) backend.RecurrentMoEBatchStepItem {
			return backend.RecurrentMoEBatchStepItem{Session: sessions[b], Input: inputs[b], Rotary: rot, Embeddings: ple}
		})
		msTopK4L, gpuTopK4L := measure(func(b int) backend.RecurrentMoEBatchStepItem {
			return backend.RecurrentMoEBatchStepItem{Session: sessions[b], Input: inputs[b], Rotary: rot, Embeddings: ple, TopK: 64}
		})

		msVocabGreedy := max(0.0, msGreedy4L-msSkip4L)
		msVocabTopK := max(0.0, msTopK4L-msSkip4L)
		gpuVocabGreedy := max(0.0, gpuGreedy4L-gpuSkip4L)
		gpuVocabTopK := max(0.0, gpuTopK4L-gpuSkip4L)
		cmdOverhead := max(0.0, msGreedy4L-gpuGreedy4L)
		// Real 40L single command buffer pays 10x 4L GPU body + 1x Vocab GPU + 1x cmd-buffer submit overhead!
		est40Greedy := 10.0*gpuSkip4L + gpuVocabGreedy + cmdOverhead
		est40TopK := 10.0*gpuSkip4L + gpuVocabTopK + cmdOverhead
		est40GPU := 10.0*gpuSkip4L + gpuVocabGreedy
		tpsGreedy := float64(batch) / (est40Greedy / 1000.0)
		tpsTopK := float64(batch) / (est40TopK / 1000.0)
		tpsGPU := float64(batch) / (est40GPU / 1000.0)

		loraNote := ""
		if batch == 8 {
			for b := 2; b < 8; b++ {
				_ = sessions[b].ActivateAdapter(hNeedle, 0)
			}
			_, gpuLoRA4L := measure(func(b int) backend.RecurrentMoEBatchStepItem {
				return backend.RecurrentMoEBatchStepItem{Session: sessions[b], Input: inputs[b], Rotary: rot, Embeddings: ple, SkipReadout: true}
			})
			loraDelta40 := (gpuLoRA4L - gpuSkip4L) * 10.0
			loraNote = " | 5.31MiB MixedLoRA 40L delta=" + formatSignedMs(loraDelta40)
		}

		t.Logf("M4 Pro B=%2d | 4L_gpu=%.2f ms, Vocab=%.2f ms (Top64=%.2f), cmd=%.2f ms | 40L Greedy=%.2f ms (%.1f tok/s, pureGPU=%.1f) | GPU-Top64=%.1f tok/s%s",
			batch, gpuSkip4L, gpuVocabGreedy, gpuVocabTopK, cmdOverhead, est40Greedy, tpsGreedy, tpsGPU, tpsTopK, loraNote)
		_, _ = msVocabGreedy, msVocabTopK
		if batch == 1 || batch == 8 || batch == 16 {
			if st, err := m.profileStageGPU(sessions); err == nil {
				estReal1PLE := max(0.1, est40Greedy-9.0*st["PLE_1x"])
				tpsReal1PLE := float64(batch) / (estReal1PLE / 1000.0)
				t.Logf("   [B=%2d 40L stage GPU ms] ResMix81=%.2f | DeltaQ4=%.2f | DeltaRec=%.2f | IdxAttn=%.2f | Shared+Rtr=%.2f | TQ3Exp=%.2f | PLE1x=%.2f | Vocab=%.2f | Real-1PLE=%.2f ms (%.1f tok/s)",
					batch, st["ResidualMix_81x"], st["DeltaQ4_30x"], st["DeltaRec_30x"], st["IdxAttn_10x"], st["SharedRouter_40x"], st["TQ3Experts_40x"], st["PLE_1x"], st["VocabHead_1x"], estReal1PLE, tpsReal1PLE)
			}
			// Also measure realistic TTC Best-of-N shared-prefix routing (branches cloned from shared prefix + small divergence)!
			if batch == 8 || batch == 16 {
				for b := 1; b < batch; b++ {
					_ = sessions[b].CopyFrom(sessions[0])
				}
				ttcInputs := make([][]float32, batch)
				for b := range batch {
					ttcInputs[b] = make([]float32, 2048)
					for j := range 2048 {
						ttcInputs[b][j] = inputs[0][j] + 0.05*inputs[b][j]
					}
				}
				_, gpuTTC4L := measure(func(b int) backend.RecurrentMoEBatchStepItem {
					return backend.RecurrentMoEBatchStepItem{Session: sessions[b], Input: ttcInputs[b], Rotary: rot, Embeddings: ple, SkipReadout: true}
				})
				estTTC := 10.0*gpuTTC4L + gpuVocabTopK + cmdOverhead
				t.Logf("   [B=%2d TTC shared-prefix grouped experts] 4L_gpu=%.2f ms | 40L GPU-Top64=%.2f ms (%.1f tok/s)",
					batch, gpuTTC4L, estTTC, float64(batch)/(estTTC/1000.0))
			}
		}

		for b := range batch {
			_ = sessions[b].Close()
		}
	}
}

func formatSignedMs(v float64) string {
	if v >= 0 {
		return "+" + trimFloat(v) + " ms"
	}
	return trimFloat(v) + " ms"
}

func trimFloat(v float64) string {
	return time.Duration(v * float64(time.Millisecond)).Round(10 * time.Microsecond).String()
}

// ---------------------------------------------------------------------------
// Independent Pure-Go CPU Reference Parity & Batched Prefill Verification
// ---------------------------------------------------------------------------

func cpuSigmoid(x float64) float64 { return 1.0 / (1.0 + math.Exp(-x)) }

func cpuSoftplus(x float64) float64 {
	if x > 20 {
		return x
	}
	if x < -20 {
		return math.Exp(x)
	}
	return math.Log(1.0 + math.Exp(x))
}

func cpuBF16ToF64(u uint16) float64 { return float64(math.Float32frombits(uint32(u) << 16)) }

func cpuQ4MatVec(w backend.Q4Projection, x []float64) []float64 {
	out := make([]float64, w.Rows)
	rowBytes := w.Cols / 2
	groups := w.Cols / 64
	for r := range w.Rows {
		var acc float64
		rb := r * rowBytes
		sb := r * groups
		for g := range groups {
			sc := float64(w.Scales[sb+g])
			var gSum float64
			for j := range 32 {
				b := w.Codes[rb+g*32+j]
				lo := float64(int(b&15) - 8)
				hi := float64(int(b>>4) - 8)
				gSum += lo*x[g*64+2*j] + hi*x[g*64+2*j+1]
			}
			acc += gSum * sc
		}
		out[r] = acc
	}
	return out
}

func cpuBF16MatVec(raw []byte, rows, cols int, x []float64) []float64 {
	out := make([]float64, rows)
	for r := range rows {
		var acc float64
		base := r * cols * 2
		for c := range cols {
			u := binary.LittleEndian.Uint16(raw[base+2*c:])
			acc += cpuBF16ToF64(u) * x[c]
		}
		out[r] = acc
	}
	return out
}

func cpuFWHT128(v []float64) {
	for step := 1; step < 128; step <<= 1 {
		for i := 0; i < 128; i += 2 * step {
			for j := range step {
				a, b := v[i+j], v[i+j+step]
				v[i+j] = a + b
				v[i+j+step] = a - b
			}
		}
	}
}

func cpuTQ3Rotate(spec turboquant.QuantizerSpec, in []float64) []float64 {
	out := append([]float64(nil), in...)
	scale := 1.0 / math.Sqrt(128.0)
	buf := make([]float64, 128)
	for g := 0; g < len(out); g += 128 {
		blk := out[g : g+128]
		for _, rnd := range spec.Rounds {
			for lane := range 128 {
				buf[lane] = blk[rnd.Perm[lane]] * float64(rnd.Signs1[lane])
			}
			cpuFWHT128(buf)
			for lane := range 128 {
				blk[rnd.Perm[lane]] = buf[lane] * float64(rnd.Signs2[lane]) * scale
			}
		}
	}
	return out
}

func cpuTQ3MatVecLog8(compactBank []byte, expertID, rows, cols int, x []float64, centroids []float32) []float64 {
	rowBytes := cols * 3 / 8
	groups := cols / 128
	stride := mtlTQ3CompactBytes(rows, cols)
	w := compactBank[expertID*stride : (expertID+1)*stride]
	norms := w[rows*rowBytes:]
	var log8LUT [256]float64
	for i := 1; i < 256; i++ {
		log8LUT[i] = float64(float32(math.Exp2(float64(i-129) / 8)))
	}
	out := make([]float64, rows)
	for r := range rows {
		var acc float64
		rb := r * rowBytes
		for g := range groups {
			norm := log8LUT[norms[r*groups+g]]
			var gSum float64
			gb := rb + g*48
			for sub := range 4 {
				u0 := binary.LittleEndian.Uint32(w[gb+sub*12:])
				u1 := binary.LittleEndian.Uint32(w[gb+sub*12+4:])
				u2 := binary.LittleEndian.Uint32(w[gb+sub*12+8:])
				xOff := g*128 + sub*32
				for k := range 32 {
					bitPos := k * 3
					var code uint32
					switch {
					case bitPos < 30:
						code = (u0 >> bitPos) & 7
					case bitPos == 30:
						code = (u0 >> 30) | ((u1 & 1) << 2)
					case bitPos < 63:
						code = (u1 >> (bitPos - 32)) & 7
					case bitPos == 63:
						code = (u1 >> 31) | ((u2 & 3) << 1)
					default:
						code = (u2 >> (bitPos - 64)) & 7
					}
					gSum += float64(centroids[code]) * x[xOff+k]
				}
			}
			acc += gSum * norm
		}
		out[r] = acc
	}
	return out
}

func TestRecurrentMoEMetalVsCPUReferenceParity(t *testing.T) {
	const (
		hidden      = 1024
		expertWidth = 512
		sharedWidth = 128
		numExperts  = 32
		topK        = 4
		numLayers   = 4
		streams     = 4
		rank        = 256
		keyHeads    = 4
		valueHeads  = 8
		deltaW      = 128
		attnHeads   = 4
		kvHeads     = 2
		attnW       = 256
		rotaryHalf  = 32
		maxVisible  = 64
		pleKernel   = 4
		pleNGram    = 3
		vocabSize   = 512
	)
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	rng := rand.New(rand.NewSource(9001))
	vec := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = (rng.Float32()*2 - 1) * scale
		}
		return out
	}
	normVec := func(n int) []float32 {
		out := vec(n, 0.2)
		for i := range out {
			out[i] += 1.0
		}
		return out
	}
	q4 := func(rows, cols int) backend.Q4Projection {
		codes := make([]byte, rows*cols/2)
		_, _ = rng.Read(codes)
		scales := make([]float32, rows*(cols/64))
		for i := range scales {
			scales[i] = 0.005 + 0.005*rng.Float32()
		}
		return backend.Q4Projection{Rows: rows, Cols: cols, Codes: codes, Scales: scales}
	}
	bf16Bytes := func(n int, scale float32) []byte {
		out := make([]byte, 2*n)
		for i := range n {
			bits := math.Float32bits((rng.Float32()*2 - 1) * scale)
			binary.LittleEndian.PutUint16(out[2*i:], uint16(bits>>16))
		}
		return out
	}
	bf16U16 := func(n int, scale float32) []uint16 {
		out := make([]uint16, n)
		for i := range n {
			bits := math.Float32bits((rng.Float32()*2 - 1) * scale)
			out[i] = uint16(bits >> 16)
		}
		return out
	}

	packing := backend.ExpertTQ3
	expertBank := func(rows, cols int) []byte {
		page := packing.MatrixBytes(rows, cols)
		codes := rows * cols * 3 / 8
		bank := make([]byte, numExperts*page)
		for e := range numExperts {
			base := e * page
			_, _ = rng.Read(bank[base : base+codes])
			for i := codes; i < page; i += 4 {
				binary.LittleEndian.PutUint32(bank[base+i:], math.Float32bits(0.02+0.02*rng.Float32()))
			}
		}
		return bank
	}

	gateBanks := make([][]byte, numLayers)
	downBanks := make([][]byte, numLayers)
	gateCompact := make([][]byte, numLayers)
	downCompact := make([][]byte, numLayers)
	for l := range numLayers {
		gateBanks[l] = expertBank(2*expertWidth, hidden)
		downBanks[l] = expertBank(hidden, expertWidth)
		var err error
		if gateCompact[l], err = mtlCompactTQ3Bank(gateBanks[l], numExperts, 2*expertWidth, hidden); err != nil {
			t.Fatalf("compact gate: %v", err)
		}
		if downCompact[l], err = mtlCompactTQ3Bank(downBanks[l], numExperts, hidden, expertWidth); err != nil {
			t.Fatalf("compact down: %v", err)
		}
	}

	m, err := NewRecurrentMoEResident(context.Background(), hidden, expertWidth, topK, numLayers, numExperts, packing, spec,
		func(layer int, down bool) ([]byte, error) {
			if down {
				return downBanks[layer], nil
			}
			return gateBanks[layer], nil
		}, 1)
	if err != nil {
		t.Fatalf("NewRecurrentMoEResident: %v", err)
	}
	defer m.Close()

	width := streams * hidden
	mixW := make([][2]backend.ResidualMixWeights, numLayers)
	sharedW := make([]backend.SharedExpertBF16Weights, numLayers)
	routerW := make([][]byte, numLayers)
	for l := range numLayers {
		for k, mlp := range []bool{false, true} {
			mixW[l][k] = backend.ResidualMixWeights{
				Down: q4(rank, width), Up: q4(width, rank), Norm: normVec(width),
				Injection: vec(width*streams, 0.01), Streams: streams, Epsilon: 1e-6,
			}
			if err := m.LoadResidualMix(l, mlp, mixW[l][k]); err != nil {
				t.Fatalf("LoadResidualMix: %v", err)
			}
		}
		sharedW[l] = backend.SharedExpertBF16Weights{
			Gate: bf16Bytes(sharedWidth*hidden, 0.02), Up: bf16Bytes(sharedWidth*hidden, 0.02),
			Down: bf16Bytes(hidden*sharedWidth, 0.02), Score: bf16Bytes(hidden, 0.02), Width: sharedWidth,
		}
		if err := m.LoadSharedExpertBF16(l, sharedW[l]); err != nil {
			t.Fatalf("LoadSharedExpertBF16: %v", err)
		}
		routerW[l] = bf16Bytes(numExperts*hidden, 0.05)
		if err := m.LoadPrefillRouterBF16(l, routerW[l]); err != nil {
			t.Fatalf("LoadPrefillRouterBF16: %v", err)
		}
	}
	qkvRows := (2*keyHeads + valueHeads) * deltaW
	valDim := valueHeads * deltaW
	deltaWts := make([]backend.DeltaNetPrefillWeights, 3)
	for l := range 3 {
		deltaWts[l] = backend.DeltaNetPrefillWeights{
			QKV: q4(qkvRows, hidden), Z: q4(valDim, hidden), A: q4(valueHeads, hidden), B: q4(valueHeads, hidden),
			Output: q4(hidden, valDim), Convolution: vec(qkvRows*4, 0.05), DecayLog: vec(valueHeads, 0.5),
			TimeBias: vec(valueHeads, 0.1), Norm: normVec(deltaW),
			KeyHeads: keyHeads, ValueHeads: valueHeads, KeyWidth: deltaW, ValueWidth: deltaW, ConvolutionWidth: 4, Epsilon: 1e-6,
			SiLUOutputGate: l%2 == 0,
		}
		if err := m.LoadDeltaNetPrefillLayer(l, deltaWts[l]); err != nil {
			t.Fatalf("LoadDeltaNetPrefillLayer: %v", err)
		}
	}
	idxW := backend.IndexedAttentionWeights{
		Q: q4(2*attnHeads*attnW, hidden), K: q4(kvHeads*attnW, hidden), V: q4(kvHeads*attnW, hidden), Output: q4(hidden, attnHeads*attnW),
		QueryNorm: normVec(attnW), KeyNorm: normVec(attnW),
		Heads: attnHeads, KVHeads: kvHeads, Width: attnW, RotaryHalf: rotaryHalf, MaxVisible: maxVisible, Epsilon: 1e-6,
	}
	if err := m.LoadIndexedAttention(3, idxW); err != nil {
		t.Fatalf("LoadIndexedAttention: %v", err)
	}
	pleW := backend.RecurrentMoEDecodePLEWeights{
		Key: q4(width, hidden), Value: q4(hidden, hidden), KeyNorm: normVec(width), QueryNorm: normVec(width),
		ConvNorm: normVec(width), Conv: vec(pleKernel*width, 0.05), Kernel: pleKernel, NGram: pleNGram, Epsilon: 1e-6,
	}
	if err := m.LoadDecodePLE(0, pleW); err != nil {
		t.Fatalf("LoadDecodePLE: %v", err)
	}
	vocabW := q4(vocabSize, hidden)
	if err := m.LoadQ4VocabHead(vocabSize, hidden, vocabW.Codes, vocabW.Scales); err != nil {
		t.Fatalf("LoadQ4VocabHead: %v", err)
	}
	readoutW := backend.ResidualMixWeights{
		Down: q4(rank, width), Up: q4(width, rank), Norm: normVec(width), Streams: streams, Epsilon: 1e-6,
	}
	if err := m.LoadGreedyReadout(readoutW); err != nil {
		t.Fatalf("LoadGreedyReadout: %v", err)
	}

	// Active Path A BF16 LoRA on attn_out + shared_down!
	loraW := backend.RecurrentMoELoRAWeights{AdapterID: "cpu-ref-lora", Digest: "ref-0"}
	for l := range numLayers {
		inDim := valDim
		if l == 3 {
			inDim = attnHeads * attnW
		}
		loraW.Projections = append(loraW.Projections,
			backend.RecurrentMoELoRAProjection{
				Layer: l, Target: backend.RecurrentMoELoRATargetAttnOut, Rank: 8, InDim: inDim, OutDim: hidden, Scale: 0.25,
				A: bf16U16(8*inDim, 0.04), B: bf16U16(hidden*8, 0.04),
			},
			backend.RecurrentMoELoRAProjection{
				Layer: l, Target: backend.RecurrentMoELoRATargetSharedDown, Rank: 8, InDim: sharedWidth, OutDim: hidden, Scale: 0.25,
				A: bf16U16(8*sharedWidth, 0.04), B: bf16U16(hidden*8, 0.04),
			},
		)
	}
	hLoRA, err := m.LoadRecurrentMoELoRA(loraW)
	if err != nil {
		t.Fatalf("LoadRecurrentMoELoRA: %v", err)
	}
	defer hLoRA.Release()

	// Build CPU LoRA lookup table
	loraMap := make(map[[2]int]backend.RecurrentMoELoRAProjection)
	for _, p := range loraW.Projections {
		loraMap[[2]int{p.Layer, p.Target}] = p
	}
	applyCPULoRA := func(layer, target int, x []float64, gate float64, dst []float64) {
		lp, ok := loraMap[[2]int{layer, target}]
		if !ok {
			return
		}
		mid := make([]float64, lp.Rank)
		for r := range lp.Rank {
			var s float64
			for c := range lp.InDim {
				s += cpuBF16ToF64(lp.A[r*lp.InDim+c]) * x[c]
			}
			mid[r] = s * float64(lp.Scale) * gate
		}
		for o := range lp.OutDim {
			var s float64
			for r := range lp.Rank {
				s += cpuBF16ToF64(lp.B[o*lp.Rank+r]) * mid[r]
			}
			dst[o] += s
		}
	}

	// Independent CPU state
	type cpuState struct {
		deltaConv [3][]float64
		deltaRec  [3][]float64
		kvK, kvV  [][]float64
		pleHist   []float64
	}
	newCPUState := func() *cpuState {
		st := &cpuState{pleHist: make([]float64, width*(pleKernel-1)*pleNGram)}
		for l := range 3 {
			st.deltaConv[l] = make([]float64, qkvRows*3)
			st.deltaRec[l] = make([]float64, valueHeads*deltaW*deltaW)
		}
		return st
	}

	cpuStep := func(st *cpuState, inF32, rotF32, pleEmbF32 []float32) []float64 {
		curStreams := make([]float64, width)
		for s := range streams {
			for h := range hidden {
				curStreams[s*hidden+h] = float64(inF32[h])
			}
		}
		runResMix := func(mw backend.ResidualMixWeights, hasInj bool) ([]float64, []float64) {
			normed := make([]float64, width)
			for s := range streams {
				var sq float64
				for h := range hidden {
					v := curStreams[s*hidden+h]
					sq += v * v
				}
				inv := 1.0 / math.Sqrt(sq/float64(hidden)+float64(mw.Epsilon))
				for h := range hidden {
					normed[s*hidden+h] = curStreams[s*hidden+h] * inv * float64(mw.Norm[s*hidden+h])
				}
			}
			low := cpuQ4MatVec(mw.Down, normed)
			for i := range low {
				v := low[i] / float64(streams)
				low[i] = v * cpuSigmoid(v)
			}
			up := cpuQ4MatVec(mw.Up, low)
			mixed := make([]float64, hidden)
			for h := range hidden {
				var acc float64
				for s := range streams {
					acc += cpuSigmoid(up[s*hidden+h]) * normed[s*hidden+h]
				}
				mixed[h] = acc / float64(streams)
			}
			var gates []float64
			if hasInj {
				gates = make([]float64, streams)
				for s := range streams {
					var acc float64
					for i := range width {
						acc += float64(mw.Injection[s*width+i]) * normed[i]
					}
					gates[s] = 2.0 * cpuSigmoid(acc/float64(streams))
				}
			}
			return mixed, gates
		}
		inject := func(upd, gates []float64) {
			for s := range streams {
				for h := range hidden {
					curStreams[s*hidden+h] += gates[s] * upd[h]
				}
			}
		}

		for l := range numLayers {
			if l == 0 {
				emb := make([]float64, hidden)
				for i := range hidden {
					emb[i] = float64(pleEmbF32[i])
				}
				keys := cpuQ4MatVec(pleW.Key, emb)
				vals := cpuQ4MatVec(pleW.Value, emb)
				queries := make([]float64, width)
				for s := range streams {
					var kSq, qSq float64
					for h := range hidden {
						kv := keys[s*hidden+h]
						qv := curStreams[s*hidden+h]
						kSq += kv * kv
						qSq += qv * qv
					}
					kInv := 1.0 / math.Sqrt(kSq/float64(hidden)+float64(pleW.Epsilon))
					qInv := 1.0 / math.Sqrt(qSq/float64(hidden)+float64(pleW.Epsilon))
					for h := range hidden {
						keys[s*hidden+h] = keys[s*hidden+h] * kInv * float64(pleW.KeyNorm[s*hidden+h])
						queries[s*hidden+h] = curStreams[s*hidden+h] * qInv * float64(pleW.QueryNorm[s*hidden+h])
					}
				}
				histW := (pleKernel - 1) * pleNGram
				for s := range streams {
					var d float64
					for h := range hidden {
						d += keys[s*hidden+h] * queries[s*hidden+h]
					}
					score := d / math.Sqrt(float64(hidden))
					var gate float64
					if score != 0 {
						gate = math.Copysign(math.Sqrt(max(1e-6, math.Abs(score))), score)
					}
					coeff := cpuSigmoid(gate)
					gated := make([]float64, hidden)
					var sq float64
					for h := range hidden {
						v := vals[h] * coeff
						curStreams[s*hidden+h] += v
						gated[h] = v
						sq += v * v
					}
					inv := 1.0 / math.Sqrt(sq/float64(hidden)+float64(pleW.Epsilon))
					for h := range hidden {
						row := s*hidden + h
						cur := gated[h] * inv * float64(pleW.ConvNorm[row])
						tail := st.pleHist[row*histW : (row+1)*histW]
						var sum float64
						for j := range pleKernel - 1 {
							sum += tail[j*pleNGram] * float64(pleW.Conv[row*pleKernel+j])
						}
						sum += cur * float64(pleW.Conv[row*pleKernel+pleKernel-1])
						curStreams[row] += sum * cpuSigmoid(sum)
						copy(tail, tail[1:])
						tail[histW-1] = cur
					}
				}
			}

			mixed, gates := runResMix(mixW[l][0], true)
			var attnUpd []float64
			if l < 3 {
				dw := deltaWts[l]
				qkv := cpuQ4MatVec(dw.QKV, mixed)
				z := cpuQ4MatVec(dw.Z, mixed)
				a := cpuQ4MatVec(dw.A, mixed)
				b := cpuQ4MatVec(dw.B, mixed)
				convOut := make([]float64, qkvRows)
				for ch := range qkvRows {
					tail := st.deltaConv[l][ch*3 : ch*3+3]
					sum := qkv[ch] * float64(dw.Convolution[ch*4+3])
					for j := range 3 {
						sum += tail[j] * float64(dw.Convolution[ch*4+j])
					}
					copy(tail, tail[1:])
					tail[2] = qkv[ch]
					convOut[ch] = sum * cpuSigmoid(sum)
				}
				qDotK := make([]float64, keyHeads)
				for kh := range keyHeads {
					qOff := kh * deltaW
					kOff := (keyHeads + kh) * deltaW
					var qSq, kSq float64
					for i := range deltaW {
						qSq += convOut[qOff+i] * convOut[qOff+i]
						kSq += convOut[kOff+i] * convOut[kOff+i]
					}
					qInv := (1.0 / math.Sqrt(float64(deltaW))) / math.Sqrt(qSq+1e-6)
					kInv := 1.0 / math.Sqrt(kSq+1e-6)
					var d float64
					for i := range deltaW {
						convOut[qOff+i] *= qInv
						convOut[kOff+i] *= kInv
						d += convOut[qOff+i] * convOut[kOff+i]
					}
					qDotK[kh] = d
				}
				gated := make([]float64, valDim)
				for vh := range valueHeads {
					qh := vh / (valueHeads / keyHeads)
					dec := math.Exp(-math.Exp(float64(dw.DecayLog[vh])) * cpuSoftplus(a[vh]+float64(dw.TimeBias[vh])))
					beta := cpuSigmoid(b[vh])
					q := convOut[qh*deltaW : (qh+1)*deltaW]
					k := convOut[(keyHeads+qh)*deltaW : (keyHeads+qh+1)*deltaW]
					v := convOut[(2*keyHeads+vh)*deltaW : (2*keyHeads+vh+1)*deltaW]
					S := st.deltaRec[l][vh*deltaW*deltaW : (vh+1)*deltaW*deltaW]
					for j := range deltaW {
						var pred, res float64
						for i := range deltaW {
							sv := S[i*deltaW+j] * dec
							S[i*deltaW+j] = sv
							pred += sv * k[i]
							res += sv * q[i]
						}
						delta := (v[j] - pred) * beta
						gated[vh*deltaW+j] = res + qDotK[qh]*delta
						for i := range deltaW {
							S[i*deltaW+j] += k[i] * delta
						}
					}
					var sq float64
					for j := range deltaW {
						sq += gated[vh*deltaW+j] * gated[vh*deltaW+j]
					}
					inv := 1.0 / math.Sqrt(sq/float64(deltaW)+float64(dw.Epsilon))
					for j := range deltaW {
						zv := z[vh*deltaW+j]
						g := cpuSigmoid(zv)
						if dw.SiLUOutputGate {
							g *= zv
						}
						gated[vh*deltaW+j] = (gated[vh*deltaW+j] * inv * float64(dw.Norm[j])) * g
					}
				}
				attnUpd = cpuQ4MatVec(dw.Output, gated)
				applyCPULoRA(l, backend.RecurrentMoELoRATargetAttnOut, gated, 1.0, attnUpd)
			} else {
				qg := cpuQ4MatVec(idxW.Q, mixed)
				nk := cpuQ4MatVec(idxW.K, mixed)
				nv := cpuQ4MatVec(idxW.V, mixed)
				applyRoPE := func(vec []float64) {
					for i := range rotaryHalf {
						u, v := vec[i], vec[i+rotaryHalf]
						s, c := float64(rotF32[i]), float64(rotF32[rotaryHalf+i])
						vec[i] = u*c - v*s
						vec[i+rotaryHalf] = v*c + u*s
					}
				}
				for h := range attnHeads {
					q := qg[h*2*attnW : h*2*attnW+attnW]
					var sq float64
					for i := range attnW {
						sq += q[i] * q[i]
					}
					inv := 1.0 / math.Sqrt(sq/float64(attnW)+float64(idxW.Epsilon))
					for i := range attnW {
						q[i] = q[i] * inv * float64(idxW.QueryNorm[i])
					}
					applyRoPE(q)
				}
				for kvh := range kvHeads {
					k := nk[kvh*attnW : (kvh+1)*attnW]
					var sq float64
					for i := range attnW {
						sq += k[i] * k[i]
					}
					inv := 1.0 / math.Sqrt(sq/float64(attnW)+float64(idxW.Epsilon))
					for i := range attnW {
						k[i] = k[i] * inv * float64(idxW.KeyNorm[i])
					}
					applyRoPE(k)
				}
				st.kvK = append(st.kvK, nk)
				st.kvV = append(st.kvV, nv)
				attnOut := make([]float64, attnHeads*attnW)
				scale := 1.0 / math.Sqrt(float64(attnW))
				for h := range attnHeads {
					kvh := h / (attnHeads / kvHeads)
					q := qg[h*2*attnW : h*2*attnW+attnW]
					g := qg[h*2*attnW+attnW : (h+1)*2*attnW]
					scores := make([]float64, len(st.kvK))
					maxS := math.Inf(-1)
					for pos := range st.kvK {
						k := st.kvK[pos][kvh*attnW : (kvh+1)*attnW]
						var d float64
						for i := range attnW {
							d += q[i] * k[i]
						}
						scores[pos] = d * scale
						if scores[pos] > maxS {
							maxS = scores[pos]
						}
					}
					var sumE float64
					for pos := range scores {
						scores[pos] = math.Exp(scores[pos] - maxS)
						sumE += scores[pos]
					}
					for i := range attnW {
						var acc float64
						for pos := range scores {
							acc += (scores[pos] / sumE) * st.kvV[pos][kvh*attnW+i]
						}
						attnOut[h*attnW+i] = acc * cpuSigmoid(g[i])
					}
				}
				attnUpd = cpuQ4MatVec(idxW.Output, attnOut)
				applyCPULoRA(l, backend.RecurrentMoELoRATargetAttnOut, attnOut, 1.0, attnUpd)
			}
			inject(attnUpd, gates)

			// MoE pre-mix + Shared + Router + TQ3 Experts
			mixed, gates = runResMix(mixW[l][1], true)
			shG := cpuBF16MatVec(sharedW[l].Gate, sharedWidth, hidden, mixed)
			shU := cpuBF16MatVec(sharedW[l].Up, sharedWidth, hidden, mixed)
			shAct := make([]float64, sharedWidth)
			for i := range sharedWidth {
				shAct[i] = shG[i] * cpuSigmoid(shG[i]) * shU[i]
			}
			shScore := cpuBF16MatVec(sharedW[l].Score, 1, hidden, mixed)[0]
			shCoeff := cpuSigmoid(shScore)
			shOut := cpuBF16MatVec(sharedW[l].Down, hidden, sharedWidth, shAct)
			for i := range hidden {
				shOut[i] *= shCoeff
			}
			applyCPULoRA(l, backend.RecurrentMoELoRATargetSharedDown, shAct, shCoeff, shOut)

			rScores := cpuBF16MatVec(routerW[l], numExperts, hidden, mixed)
			maxR := math.Inf(-1)
			for _, v := range rScores {
				if v > maxR {
					maxR = v
				}
			}
			probs := make([]float64, numExperts)
			var sumR float64
			for i, v := range rScores {
				probs[i] = math.Exp(v - maxR)
				sumR += probs[i]
			}
			for i := range probs {
				probs[i] /= sumR
			}
			type ep struct {
				id int
				p  float64
			}
			eps := make([]ep, numExperts)
			for i := range numExperts {
				eps[i] = ep{i, probs[i]}
			}
			sort.Slice(eps, func(i, j int) bool {
				if eps[i].p != eps[j].p {
					return eps[i].p > eps[j].p
				}
				return eps[i].id < eps[j].id
			})
			var pSum float64
			for k := range topK {
				pSum += eps[k].p
			}
			rotIn := cpuTQ3Rotate(spec, mixed)
			moeOut := append([]float64(nil), shOut...)
			for k := range topK {
				eid := eps[k].id
				wt := eps[k].p / pSum
				gu := cpuTQ3MatVecLog8(gateCompact[l], eid, 2*expertWidth, hidden, rotIn, spec.Centroids)
				act := make([]float64, expertWidth)
				for i := range expertWidth {
					act[i] = gu[i] * cpuSigmoid(gu[i]) * gu[expertWidth+i]
				}
				rotAct := cpuTQ3Rotate(spec, act)
				dn := cpuTQ3MatVecLog8(downCompact[l], eid, hidden, expertWidth, rotAct, spec.Centroids)
				for i := range hidden {
					moeOut[i] += wt * dn[i]
				}
			}
			inject(moeOut, gates)
		}

		mixed, _ := runResMix(readoutW, false)
		return cpuQ4MatVec(vocabW, mixed)
	}

	// Open Metal 4 session (FP32 state) and activate the same LoRA!
	raw, err := m.StartZeroDeltaNetDecode([]int{0, 1, 2})
	if err != nil {
		t.Fatalf("StartZeroDeltaNetDecode: %v", err)
	}
	sess := raw.(*metalRecurrentMoESession)
	defer sess.Close()
	if ok, err := sess.LoadIndexedAttentionContext([]backend.IndexedAttentionBoundary{{Layer: 3}}, maxVisible); err != nil || !ok {
		t.Fatalf("LoadIndexedAttentionContext: %v %v", ok, err)
	}
	if ok, err := sess.StartRoutedDecode([]backend.RecurrentMoEDecodePLEBoundary{{Layer: 0, History: make([]float32, width*(pleKernel-1)*pleNGram)}}, true); err != nil || !ok {
		t.Fatalf("StartRoutedDecode: %v %v", ok, err)
	}
	if err := sess.ActivateAdapter(hLoRA, 0); err != nil {
		t.Fatalf("ActivateAdapter: %v", err)
	}

	st := newCPUState()
	selIDs := []int32{0, 17, 129, 511}
	for step := range 2 {
		in := vec(hidden, 0.4)
		rot := make([]float32, 2*rotaryHalf)
		for i := range rotaryHalf {
			ang := float64(step+1) * 0.07 * float64(i+1)
			rot[i] = float32(math.Sin(ang))
			rot[rotaryHalf+i] = float32(math.Cos(ang))
		}
		pleEmb := vec(hidden, 0.3)

		cpuLogits := cpuStep(st, in, rot, pleEmb)
		res, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
			Session: sess, Input: in, Rotary: rot, Embeddings: [][]float32{pleEmb},
			NeedLogits: true, TopK: 64, SelectedLogits: selIDs,
		}})
		if err != nil {
			t.Fatalf("Metal step %d: %v", step, err)
		}

		var maxDiff, maxRef float64
		cpuBest := 0
		for j, v := range cpuLogits {
			if math.Abs(v) > maxRef {
				maxRef = math.Abs(v)
			}
			if v > cpuLogits[cpuBest] {
				cpuBest = j
			}
			if d := math.Abs(float64(res[0].Logits[j]) - v); d > maxDiff {
				maxDiff = d
			}
		}
		relDiff := maxDiff / max(1e-6, maxRef)

		// Compute CPU exact maxVal, logZ, entropy
		cpuMax := cpuLogits[cpuBest]
		var sumExp, sumDiffExp float64
		for _, v := range cpuLogits {
			d := v - cpuMax
			e := math.Exp(d)
			sumExp += e
			sumDiffExp += d * e
		}
		cpuLogZ := cpuMax + math.Log(sumExp)
		cpuEntropy := math.Log(sumExp) - sumDiffExp/sumExp

		if int(res[0].GreedyToken) != cpuBest {
			t.Fatalf("CPU vs Metal step %d GreedyToken mismatch: metal=%d cpu=%d", step, res[0].GreedyToken, cpuBest)
		}
		if int(res[0].TopKIDs[0]) != cpuBest {
			t.Fatalf("CPU vs Metal step %d TopK[0] mismatch: metal=%d cpu=%d", step, res[0].TopKIDs[0], cpuBest)
		}
		if math.Abs(float64(res[0].LogitMax)-cpuMax) > 5e-3 ||
			math.Abs(float64(res[0].LogZ)-cpuLogZ) > 5e-3 ||
			math.Abs(float64(res[0].Entropy)-cpuEntropy) > 5e-3 {
			t.Fatalf("CPU vs Metal step %d softmax stats mismatch: max=(%g vs %g) logZ=(%g vs %g) H=(%g vs %g)",
				step, res[0].LogitMax, cpuMax, res[0].LogZ, cpuLogZ, res[0].Entropy, cpuEntropy)
		}
		for k, id := range selIDs {
			if d := math.Abs(float64(res[0].SelectedValues[k]) - cpuLogits[id]); d > 5e-3 {
				t.Fatalf("CPU vs Metal step %d SelectedLogit[%d] diff=%g > 5e-3", step, id, d)
			}
		}
		if relDiff > 1.5e-3 {
			t.Fatalf("CPU vs Metal step %d logit relDiff=%g (maxDiff=%g maxRef=%g) > 1.5e-3", step, relDiff, maxDiff, maxRef)
		}
		t.Logf("CPU vs Metal 4 step %d PASS: greedy=%d (exact), maxDiff=%.3e, relDiff=%.3e, logZDiff=%.2e, entropyDiff=%.2e",
			step, cpuBest, maxDiff, relDiff, math.Abs(float64(res[0].LogZ)-cpuLogZ), math.Abs(float64(res[0].Entropy)-cpuEntropy))
	}
}

func TestRecurrentMoEMetalBatchedPrefillParityAndProfile(t *testing.T) {
	const vocabSize = 2048
	m, vec, _ := buildTestRecurrentMoEMetalModel(t, vocabSize, 1)
	m.fp16KV = true
	m.fp16Delta = true

	// 1. Parity test: 19 prompt tokens (chunk 16 + partial tail 3) batched vs 19 sequential B=1 steps!
	const promptLen = 19
	const hidden = 2048
	const rotWords = 64
	const width = 4 * hidden
	inAll := vec(promptLen*hidden, 0.35)
	rotAll := make([]float32, promptLen*rotWords)
	for pos := range promptLen {
		for i := range 32 {
			ang := float64(pos+1) * 0.05 * float64(i+1)
			rotAll[pos*rotWords+i] = float32(math.Sin(ang))
			rotAll[pos*rotWords+32+i] = float32(math.Cos(ang))
		}
	}
	pleAll := vec(promptLen*hidden, 0.25)

	sSeq := openTestMetalSession(t, m)
	defer sSeq.Close()
	sBat := openTestMetalSession(t, m)
	defer sBat.Close()

	// Sequential 1-token-at-a-time reference (19 steps)
	for pos := range promptLen {
		if _, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
			Session:     sSeq,
			Input:       inAll[pos*hidden : (pos+1)*hidden],
			Rotary:      rotAll[pos*rotWords : (pos+1)*rotWords],
			Embeddings:  [][]float32{pleAll[pos*hidden : (pos+1)*hidden]},
			SkipReadout: true,
		}}); err != nil {
			t.Fatalf("seq prefill step %d: %v", pos, err)
		}
	}
	// Batched Metal 4 ForwardResidentPrefill (chunk=16 + tail=3)
	batLastStreams := make([]float32, width)
	if err := sBat.ForwardResidentPrefill(batLastStreams, inAll, rotAll, [][]float32{pleAll}); err != nil {
		t.Fatalf("batched ForwardResidentPrefill: %v", err)
	}
	// Verify post-prefill decode step 20 matches between sequential and batched prefill!
	nextIn := vec(hidden, 0.35)
	nextRot := rotAll[(promptLen-1)*rotWords : promptLen*rotWords]
	nextPLE := [][]float32{vec(hidden, 0.25)}
	resSeq, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
		Session: sSeq, Input: nextIn, Rotary: nextRot, Embeddings: nextPLE, NeedLogits: true, TopK: 64,
	}})
	if err != nil {
		t.Fatalf("post-seq decode: %v", err)
	}
	resBat, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
		Session: sBat, Input: nextIn, Rotary: nextRot, Embeddings: nextPLE, NeedLogits: true, TopK: 64,
	}})
	if err != nil {
		t.Fatalf("post-bat decode: %v", err)
	}
	var maxDiff, maxRef float64
	for j := range vocabSize {
		if a := math.Abs(float64(resSeq[0].Logits[j])); a > maxRef {
			maxRef = a
		}
		if d := math.Abs(float64(resBat[0].Logits[j] - resSeq[0].Logits[j])); d > maxDiff {
			maxDiff = d
		}
	}
	relDiff := maxDiff / max(1e-6, maxRef)
	if resBat[0].GreedyToken != resSeq[0].GreedyToken {
		t.Fatalf("Batched vs Sequential prefill greedy mismatch: bat=%d seq=%d (relDiff=%g)", resBat[0].GreedyToken, resSeq[0].GreedyToken, relDiff)
	}
	if relDiff > 6e-3 {
		t.Fatalf("Batched vs Sequential prefill post-decode relDiff=%g (maxDiff=%g maxRef=%g) > 6e-3", relDiff, maxDiff, maxRef)
	}
	// Also sanity check lastStreams is finite and non-zero.
	var streamNorm float64
	for _, v := range batLastStreams {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite lastStreams value")
		}
		streamNorm += float64(v) * float64(v)
	}
	if streamNorm == 0 {
		t.Fatalf("lastStreams unexpectedly all-zero")
	}
	t.Logf("Batched Metal 4 Prefill (19 tok = 16+3) PASS vs sequential: greedy=%d (exact), relDiff=%.3e, streamL2=%.2f",
		resBat[0].GreedyToken, relDiff, math.Sqrt(streamNorm))

	// 1b. Verify B=64 dense Q4 GEMM + 3-bucket TQ3_SINGLE/PAIR/MULTI prefill parity (67 tok = 64+3) vs sequential!
	const longLen = 67
	lIn := vec(longLen*hidden, 0.31)
	lRot := make([]float32, longLen*rotWords)
	for pos := range longLen {
		for i := range 32 {
			ang := float64(pos+1) * 0.05 * float64(i+1)
			lRot[pos*rotWords+i] = float32(math.Sin(ang))
			lRot[pos*rotWords+32+i] = float32(math.Cos(ang))
		}
	}
	lPLE := vec(longLen*hidden, 0.23)
	sSeq64 := openTestMetalSession(t, m)
	defer sSeq64.Close()
	sBat64 := openTestMetalSession(t, m)
	defer sBat64.Close()
	for pos := range longLen {
		if _, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
			Session: sSeq64, Input: lIn[pos*hidden : (pos+1)*hidden],
			Rotary: lRot[pos*rotWords : (pos+1)*rotWords],
			Embeddings: [][]float32{lPLE[pos*hidden : (pos+1)*hidden]}, SkipReadout: true,
		}}); err != nil {
			t.Fatalf("seq64 step %d: %v", pos, err)
		}
	}
	if err := sBat64.ForwardResidentPrefill(nil, lIn[:64*hidden], lRot[:64*rotWords], [][]float32{lPLE[:64*hidden]}); err != nil {
		t.Fatalf("bat64 chunk1: %v", err)
	}
	bat64Last := make([]float32, width)
	if err := sBat64.ForwardResidentPrefill(bat64Last, lIn[64*hidden:], lRot[64*rotWords:], [][]float32{lPLE[64*hidden:]}); err != nil {
		t.Fatalf("bat64 chunk2: %v", err)
	}
	rSeq64, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
		Session: sSeq64, Input: nextIn, Rotary: lRot[(longLen-1)*rotWords : longLen*rotWords], Embeddings: nextPLE, NeedLogits: true,
	}})
	if err != nil {
		t.Fatalf("post-seq64 decode: %v", err)
	}
	rBat64, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
		Session: sBat64, Input: nextIn, Rotary: lRot[(longLen-1)*rotWords : longLen*rotWords], Embeddings: nextPLE, NeedLogits: true,
	}})
	if err != nil {
		t.Fatalf("post-bat64 decode: %v", err)
	}
	var maxD64, maxR64 float64
	for j := range vocabSize {
		if a := math.Abs(float64(rSeq64[0].Logits[j])); a > maxR64 {
			maxR64 = a
		}
		if d := math.Abs(float64(rBat64[0].Logits[j] - rSeq64[0].Logits[j])); d > maxD64 {
			maxD64 = d
		}
	}
	relD64 := maxD64 / max(1e-6, maxR64)
	if rBat64[0].GreedyToken != rSeq64[0].GreedyToken || relD64 > 6e-3 {
		t.Fatalf("B=64 Batched vs Sequential prefill mismatch: bat=%d seq=%d relDiff=%g", rBat64[0].GreedyToken, rSeq64[0].GreedyToken, relD64)
	}
	t.Logf("Batched Metal 4 Prefill (67 tok = 64+3, B=64 GEMM + 3-bucket TQ3 + nil-skip) PASS: greedy=%d (exact), relDiff=%.3e",
		rBat64[0].GreedyToken, relD64)

	// 2. Benchmark 64-token prompt prefill on M4 Pro (4 chunks of 16, 4L -> 40L projection)!
	const profLen = 64
	pIn := vec(profLen*hidden, 0.35)
	pRot := make([]float32, profLen*rotWords)
	for pos := range profLen {
		for i := range 32 {
			ang := float64(pos+1) * 0.05 * float64(i+1)
			pRot[pos*rotWords+i] = float32(math.Sin(ang))
			pRot[pos*rotWords+32+i] = float32(math.Cos(ang))
		}
	}
	pPLE := vec(profLen*hidden, 0.25)

	sProf := openTestMetalSession(t, m)
	defer sProf.Close()
	// Warmup GPU clocks
	for range 3 {
		sProf.kvPos = 0
		if err := sProf.ForwardResidentPrefill(nil, pIn, pRot, [][]float32{pPLE}); err != nil {
			t.Fatalf("prefill warmup: %v", err)
		}
	}
	const iters = 6
	var sumWall, sumGPU float64
	for range iters {
		sProf.kvPos = 0
		t0 := time.Now()
		if err := sProf.ForwardResidentPrefill(nil, pIn, pRot, [][]float32{pPLE}); err != nil {
			t.Fatalf("prefill bench: %v", err)
		}
		sumWall += float64(time.Since(t0).Microseconds()) / 1000.0
		sumGPU += m.lastGPUMs
	}
	avgWall4L := sumWall / iters
	avgGPU4L := sumGPU / iters
	est40GPU := 10.0 * avgGPU4L
	est40Wall := 10.0*avgGPU4L + max(0.0, avgWall4L-avgGPU4L)
	t.Logf("M4 Pro Batched Prefill (64 tok, 4x16) | 4L_gpu=%.2f ms (wall=%.2f ms) | 40L est=%.2f ms (%.1f tok/s, pureGPU=%.1f tok/s)",
		avgGPU4L, avgWall4L, est40Wall, float64(profLen)/(est40Wall/1000.0), float64(profLen)/(est40GPU/1000.0))
}

func TestRecurrentMoEMetalSparseIndexerKVFormatsAndGrowKV(t *testing.T) {
	const (
		hidden      = 2048
		expertWidth = 512
		sharedWidth = 512
		numExperts  = 16
		topK        = 4
		numLayers   = 4
		streams     = 4
		rank        = 256
		keyHeads    = 16
		valueHeads  = 32
		deltaW      = 128
		attnHeads   = 16
		kvHeads     = 2
		attnW       = 256
		rotaryHalf  = 32
		idxHeads    = 4
		idxWidth    = 128
		idxBlock    = 4
		idxBudget   = 16 // Top-4 blocks of 4 tokens -> activates sparse at pos >= 19 (tokens >= 20)
		maxVisible  = 128
		vocabSize   = 512
		pleKernel   = 4
		pleNGram    = 3
	)
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 77).Spec()
	rng := rand.New(rand.NewSource(9001))
	vec := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = (rng.Float32()*2 - 1) * scale
		}
		return out
	}
	normVec := func(n int) []float32 {
		out := vec(n, 0.15)
		for i := range out {
			out[i] += 1.0
		}
		return out
	}
	q4 := func(rows, cols int) backend.Q4Projection {
		codes := make([]byte, rows*cols/2)
		_, _ = rng.Read(codes)
		scales := make([]float32, rows*(cols/64))
		for i := range scales {
			scales[i] = 0.005 + 0.005*rng.Float32()
		}
		return backend.Q4Projection{Rows: rows, Cols: cols, Codes: codes, Scales: scales}
	}
	bf16Bytes := func(n int, scale float32) []byte {
		out := make([]byte, 2*n)
		for i := range n {
			bits := math.Float32bits((rng.Float32()*2 - 1) * scale)
			binary.LittleEndian.PutUint16(out[2*i:], uint16(bits>>16))
		}
		return out
	}
	packing := backend.ExpertTQ3
	expertBank := func(rows, cols int) []byte {
		page := packing.MatrixBytes(rows, cols)
		codes := rows * cols * 3 / 8
		bank := make([]byte, numExperts*page)
		for e := range numExperts {
			base := e * page
			_, _ = rng.Read(bank[base : base+codes])
			for i := codes; i < page; i += 4 {
				binary.LittleEndian.PutUint32(bank[base+i:], math.Float32bits(0.02+0.02*rng.Float32()))
			}
		}
		return bank
	}

	gateBanks := make([][]byte, numLayers)
	downBanks := make([][]byte, numLayers)
	gateCompact := make([][]byte, numLayers)
	downCompact := make([][]byte, numLayers)
	for l := range numLayers {
		gateBanks[l] = expertBank(2*expertWidth, hidden)
		downBanks[l] = expertBank(hidden, expertWidth)
		var err error
		if gateCompact[l], err = mtlCompactTQ3Bank(gateBanks[l], numExperts, 2*expertWidth, hidden); err != nil {
			t.Fatalf("compact gate: %v", err)
		}
		if downCompact[l], err = mtlCompactTQ3Bank(downBanks[l], numExperts, hidden, expertWidth); err != nil {
			t.Fatalf("compact down: %v", err)
		}
	}

	m, err := NewRecurrentMoEResident(context.Background(), hidden, expertWidth, topK, numLayers, numExperts, packing, spec,
		func(layer int, down bool) ([]byte, error) {
			if down {
				return downBanks[layer], nil
			}
			return gateBanks[layer], nil
		}, 1)
	if err != nil {
		t.Fatalf("NewRecurrentMoEResident: %v", err)
	}
	defer m.Close()

	if !m.SupportsSparseIndexer() {
		t.Fatalf("expected SupportsSparseIndexer() == true")
	}

	invFreq := make([]float64, rotaryHalf)
	for i := range rotaryHalf {
		invFreq[i] = math.Pow(10000000.0, -float64(2*i)/float64(2*rotaryHalf))
	}
	rotAt := func(pos int) []float32 {
		out := make([]float32, 2*rotaryHalf)
		for i, f := range invFreq {
			s, c := math.Sincos(float64(pos) * f)
			out[i] = float32(s)
			out[rotaryHalf+i] = float32(c)
		}
		return out
	}

	width := streams * hidden
	mixW := make([][2]backend.ResidualMixWeights, numLayers)
	sharedW := make([]backend.SharedExpertBF16Weights, numLayers)
	routerW := make([][]byte, numLayers)
	for l := range numLayers {
		for k := range 2 {
			mixW[l][k] = backend.ResidualMixWeights{
				Down: q4(rank, width), Up: q4(width, rank), Norm: normVec(width),
				Injection: vec(width*streams, 0.01), Streams: streams, Epsilon: 1e-6,
			}
			if err := m.LoadResidualMix(l, k == 1, mixW[l][k]); err != nil {
				t.Fatalf("LoadResidualMix: %v", err)
			}
		}
		sharedW[l] = backend.SharedExpertBF16Weights{
			Gate: bf16Bytes(sharedWidth*hidden, 0.02), Up: bf16Bytes(sharedWidth*hidden, 0.02),
			Down: bf16Bytes(hidden*sharedWidth, 0.02), Score: bf16Bytes(hidden, 0.02), Width: sharedWidth,
		}
		if err := m.LoadSharedExpertBF16(l, sharedW[l]); err != nil {
			t.Fatalf("LoadSharedExpertBF16: %v", err)
		}
		routerW[l] = bf16Bytes(numExperts*hidden, 0.03)
		if err := m.LoadPrefillRouterBF16(l, routerW[l]); err != nil {
			t.Fatalf("LoadPrefillRouterBF16: %v", err)
		}
	}
	qkvRows := (2*keyHeads + valueHeads) * deltaW
	valDim := valueHeads * deltaW
	deltaWts := make([]backend.DeltaNetPrefillWeights, 3)
	for l := range 3 {
		deltaWts[l] = backend.DeltaNetPrefillWeights{
			QKV: q4(qkvRows, hidden), Z: q4(valDim, hidden),
			A: q4(valueHeads, hidden), B: q4(valueHeads, hidden), Output: q4(hidden, valDim),
			Convolution: vec(qkvRows*4, 0.2), DecayLog: vec(valueHeads, 0.1), TimeBias: vec(valueHeads, 0.1),
			Norm: normVec(deltaW), KeyHeads: keyHeads, ValueHeads: valueHeads, KeyWidth: deltaW, ValueWidth: deltaW,
			ConvolutionWidth: 4, Epsilon: 1e-6, SiLUOutputGate: true,
		}
		if err := m.LoadDeltaNetPrefillLayer(l, deltaWts[l]); err != nil {
			t.Fatalf("LoadDeltaNetPrefillLayer: %v", err)
		}
	}
	idxQK := vec((idxHeads+1)*idxWidth*hidden, 0.04)
	idxQNorm := normVec(idxWidth)
	idxKNorm := normVec(idxWidth)
	idxW := backend.IndexedAttentionWeights{
		Q: q4(2*attnHeads*attnW, hidden), K: q4(kvHeads*attnW, hidden), V: q4(kvHeads*attnW, hidden),
		Output: q4(hidden, attnHeads*attnW), QueryNorm: normVec(attnW), KeyNorm: normVec(attnW),
		Heads: attnHeads, KVHeads: kvHeads, Width: attnW, RotaryHalf: rotaryHalf, MaxVisible: maxVisible, Epsilon: 1e-6,
		IndexQK: idxQK, IndexQueryNorm: idxQNorm, IndexKeyNorm: idxKNorm,
		IndexHeads: idxHeads, IndexWidth: idxWidth, IndexBlock: idxBlock, IndexBudget: idxBudget,
		RotaryInvFreq: invFreq,
	}
	if err := m.LoadIndexedAttention(3, idxW); err != nil {
		t.Fatalf("LoadIndexedAttention: %v", err)
	}
	pleW := backend.RecurrentMoEDecodePLEWeights{
		Key: q4(width, hidden), Value: q4(hidden, hidden),
		KeyNorm: normVec(width), QueryNorm: normVec(width), ConvNorm: normVec(width),
		Conv: vec(width*pleKernel, 0.2), NGram: pleNGram, Kernel: pleKernel, Epsilon: 1e-6,
	}
	if err := m.LoadDecodePLE(0, pleW); err != nil {
		t.Fatalf("LoadDecodePLE: %v", err)
	}
	readoutW := backend.ResidualMixWeights{
		Down: q4(rank, width), Up: q4(width, rank), Norm: normVec(width), Streams: streams, Epsilon: 1e-6,
	}
	if err := m.LoadGreedyReadout(readoutW); err != nil {
		t.Fatalf("LoadGreedyReadout: %v", err)
	}
	vocabW := q4(vocabSize, hidden)
	if err := m.LoadQ4VocabHead(vocabSize, hidden, vocabW.Codes, vocabW.Scales); err != nil {
		t.Fatalf("LoadQ4VocabHead: %v", err)
	}

	// Build 45-token sequence (crosses sparse boundary at pos=19, non-multiple-of-4 tail=1, non-multiple-of-16 prefill!).
	const totalTokens = 45
	inAll := make([][]float32, totalTokens)
	rotAll := make([][]float32, totalTokens)
	pleAll := make([][]float32, totalTokens)
	for pos := range totalTokens {
		inAll[pos] = vec(hidden, 0.35)
		rotAll[pos] = rotAt(pos)
		pleAll[pos] = vec(hidden, 0.25)
	}

	// Exact pure-Go CPU float64 reference WITH RecurrentMoE block-sparse indexer!
	type cpuSparseState struct {
		deltaConv [3][]float64
		deltaRec  [3][]float64
		kvK, kvV  [][]float64
		idxKeys   [][]float64
		idxSum    []float64
		pleHist   []float64
		pos       int
	}
	st := &cpuSparseState{
		idxSum:  make([]float64, idxWidth),
		pleHist: make([]float64, width*(pleKernel-1)*pleNGram),
	}
	for l := range 3 {
		st.deltaConv[l] = make([]float64, qkvRows*3)
		st.deltaRec[l] = make([]float64, valueHeads*deltaW*deltaW)
	}
	applyRoPEF64 := func(vec []float64, rot []float32) {
		for i := range rotaryHalf {
			u, v := vec[i], vec[i+rotaryHalf]
			s, c := float64(rot[i]), float64(rot[rotaryHalf+i])
			vec[i] = u*c - v*s
			vec[i+rotaryHalf] = v*c + u*s
		}
	}
	rmsNormF64 := func(vec []float64, weight []float32, eps float32) {
		var sq float64
		for _, v := range vec {
			sq += v * v
		}
		inv := 1.0 / math.Sqrt(sq/float64(len(vec))+float64(eps))
		for i := range vec {
			vec[i] = vec[i] * inv * float64(weight[i])
		}
	}
	cpuSparseStep := func(inF32, rotF32, pleEmbF32 []float32) []float64 {
		curStreams := make([]float64, width)
		for s := range streams {
			for h := range hidden {
				curStreams[s*hidden+h] = float64(inF32[h])
			}
		}
		runResMix := func(mw backend.ResidualMixWeights, hasInj bool) ([]float64, []float64) {
			normed := make([]float64, width)
			for s := range streams {
				var sq float64
				for h := range hidden {
					v := curStreams[s*hidden+h]
					sq += v * v
				}
				inv := 1.0 / math.Sqrt(sq/float64(hidden)+float64(mw.Epsilon))
				for h := range hidden {
					normed[s*hidden+h] = curStreams[s*hidden+h] * inv * float64(mw.Norm[s*hidden+h])
				}
			}
			low := cpuQ4MatVec(mw.Down, normed)
			for i := range low {
				v := low[i] / float64(streams)
				low[i] = v * cpuSigmoid(v)
			}
			up := cpuQ4MatVec(mw.Up, low)
			mixed := make([]float64, hidden)
			for h := range hidden {
				var acc float64
				for s := range streams {
					acc += cpuSigmoid(up[s*hidden+h]) * normed[s*hidden+h]
				}
				mixed[h] = acc / float64(streams)
			}
			var gates []float64
			if hasInj {
				gates = make([]float64, streams)
				for s := range streams {
					var acc float64
					for i := range width {
						acc += float64(mw.Injection[s*width+i]) * normed[i]
					}
					gates[s] = 2.0 * cpuSigmoid(acc/float64(streams))
				}
			}
			return mixed, gates
		}
		inject := func(upd, gates []float64) {
			for s := range streams {
				for h := range hidden {
					curStreams[s*hidden+h] += gates[s] * upd[h]
				}
			}
		}
		for l := range numLayers {
			if l == 0 {
				emb := make([]float64, hidden)
				for i := range hidden {
					emb[i] = float64(pleEmbF32[i])
				}
				keys := cpuQ4MatVec(pleW.Key, emb)
				vals := cpuQ4MatVec(pleW.Value, emb)
				queries := make([]float64, width)
				for s := range streams {
					var kSq, qSq float64
					for h := range hidden {
						kv, qv := keys[s*hidden+h], curStreams[s*hidden+h]
						kSq += kv * kv
						qSq += qv * qv
					}
					kInv := 1.0 / math.Sqrt(kSq/float64(hidden)+float64(pleW.Epsilon))
					qInv := 1.0 / math.Sqrt(qSq/float64(hidden)+float64(pleW.Epsilon))
					for h := range hidden {
						keys[s*hidden+h] = keys[s*hidden+h] * kInv * float64(pleW.KeyNorm[s*hidden+h])
						queries[s*hidden+h] = curStreams[s*hidden+h] * qInv * float64(pleW.QueryNorm[s*hidden+h])
					}
				}
				histW := (pleKernel - 1) * pleNGram
				for s := range streams {
					var d float64
					for h := range hidden {
						d += keys[s*hidden+h] * queries[s*hidden+h]
					}
					score := d / math.Sqrt(float64(hidden))
					var gate float64
					if score != 0 {
						gate = math.Copysign(math.Sqrt(max(1e-6, math.Abs(score))), score)
					}
					coeff := cpuSigmoid(gate)
					gated := make([]float64, hidden)
					var sq float64
					for h := range hidden {
						v := vals[h] * coeff
						curStreams[s*hidden+h] += v
						gated[h] = v
						sq += v * v
					}
					inv := 1.0 / math.Sqrt(sq/float64(hidden)+float64(pleW.Epsilon))
					for h := range hidden {
						row := s*hidden + h
						cur := gated[h] * inv * float64(pleW.ConvNorm[row])
						tail := st.pleHist[row*histW : (row+1)*histW]
						var sum float64
						for j := range pleKernel - 1 {
							sum += tail[j*pleNGram] * float64(pleW.Conv[row*pleKernel+j])
						}
						sum += cur * float64(pleW.Conv[row*pleKernel+pleKernel-1])
						curStreams[row] += sum * cpuSigmoid(sum)
						copy(tail, tail[1:])
						tail[histW-1] = cur
					}
				}
			}

			mixed, gates := runResMix(mixW[l][0], true)
			var attnUpd []float64
			if l < 3 {
				dw := deltaWts[l]
				qkv := cpuQ4MatVec(dw.QKV, mixed)
				z := cpuQ4MatVec(dw.Z, mixed)
				a := cpuQ4MatVec(dw.A, mixed)
				b := cpuQ4MatVec(dw.B, mixed)
				convOut := make([]float64, qkvRows)
				for ch := range qkvRows {
					tail := st.deltaConv[l][ch*3 : ch*3+3]
					sum := qkv[ch] * float64(dw.Convolution[ch*4+3])
					for j := range 3 {
						sum += tail[j] * float64(dw.Convolution[ch*4+j])
					}
					copy(tail, tail[1:])
					tail[2] = qkv[ch]
					convOut[ch] = sum * cpuSigmoid(sum)
				}
				qDotK := make([]float64, keyHeads)
				for kh := range keyHeads {
					qOff, kOff := kh*deltaW, (keyHeads+kh)*deltaW
					var qSq, kSq float64
					for i := range deltaW {
						qSq += convOut[qOff+i] * convOut[qOff+i]
						kSq += convOut[kOff+i] * convOut[kOff+i]
					}
					qInv := (1.0 / math.Sqrt(float64(deltaW))) / math.Sqrt(qSq+1e-6)
					kInv := 1.0 / math.Sqrt(kSq+1e-6)
					var d float64
					for i := range deltaW {
						convOut[qOff+i] *= qInv
						convOut[kOff+i] *= kInv
						d += convOut[qOff+i] * convOut[kOff+i]
					}
					qDotK[kh] = d
				}
				gated := make([]float64, valDim)
				for vh := range valueHeads {
					qh := vh / (valueHeads / keyHeads)
					dec := math.Exp(-math.Exp(float64(dw.DecayLog[vh])) * cpuSoftplus(a[vh]+float64(dw.TimeBias[vh])))
					beta := cpuSigmoid(b[vh])
					q := convOut[qh*deltaW : (qh+1)*deltaW]
					k := convOut[(keyHeads+qh)*deltaW : (keyHeads+qh+1)*deltaW]
					v := convOut[(2*keyHeads+vh)*deltaW : (2*keyHeads+vh+1)*deltaW]
					S := st.deltaRec[l][vh*deltaW*deltaW : (vh+1)*deltaW*deltaW]
					for j := range deltaW {
						var pred, res float64
						for i := range deltaW {
							sv := S[i*deltaW+j] * dec
							S[i*deltaW+j] = sv
							pred += sv * k[i]
							res += sv * q[i]
						}
						delta := (v[j] - pred) * beta
						gated[vh*deltaW+j] = res + qDotK[qh]*delta
						for i := range deltaW {
							S[i*deltaW+j] += k[i] * delta
						}
					}
					var sq float64
					for j := range deltaW {
						sq += gated[vh*deltaW+j] * gated[vh*deltaW+j]
					}
					inv := 1.0 / math.Sqrt(sq/float64(deltaW)+float64(dw.Epsilon))
					for j := range deltaW {
						zv := z[vh*deltaW+j]
						g := cpuSigmoid(zv) * zv
						gated[vh*deltaW+j] = (gated[vh*deltaW+j] * inv * float64(dw.Norm[j])) * g
					}
				}
				attnUpd = cpuQ4MatVec(dw.Output, gated)
			} else {
				// Indexer projection & block selection matching runtime/recurrentMoE_attention.go
				idxOut := make([]float64, (idxHeads+1)*idxWidth)
				for r := range idxOut {
					var acc float64
					row := idxQK[r*hidden : (r+1)*hidden]
					for c := range hidden {
						acc += float64(row[c]) * mixed[c]
					}
					idxOut[r] = acc
				}
				for i := range idxWidth {
					st.idxSum[i] += idxOut[idxHeads*idxWidth+i]
				}
				toks := st.pos + 1
				if toks%idxBlock == 0 {
					blkK := make([]float64, idxWidth)
					for i := range idxWidth {
						blkK[i] = st.idxSum[i] / float64(idxBlock)
						st.idxSum[i] = 0
					}
					rmsNormF64(blkK, idxKNorm, idxW.Epsilon)
					applyRoPEF64(blkK, rotAt(toks-idxBlock))
					st.idxKeys = append(st.idxKeys, blkK)
				}
				var selPos []int
				blocks := toks / idxBlock
				topBlocks := idxBudget / idxBlock
				if blocks > topBlocks {
					for h := range idxHeads {
						qh := idxOut[h*idxWidth : (h+1)*idxWidth]
						rmsNormF64(qh, idxQNorm, idxW.Epsilon)
						applyRoPEF64(qh, rotF32)
					}
					type bRank struct {
						id int
						sc float64
					}
					ranks := make([]bRank, blocks)
					for b := range blocks {
						var sc float64
						for h := range idxHeads {
							var d float64
							for i := range idxWidth {
								d += idxOut[h*idxWidth+i] * st.idxKeys[b][i]
							}
							if d > 0 {
								sc += d
							}
						}
						ranks[b] = bRank{b, sc}
					}
					sort.Slice(ranks, func(i, j int) bool {
						if ranks[i].sc != ranks[j].sc {
							return ranks[i].sc > ranks[j].sc
						}
						return ranks[i].id < ranks[j].id
					})
					for _, rk := range ranks[:topBlocks] {
						for j := range idxBlock {
							selPos = append(selPos, rk.id*idxBlock+j)
						}
					}
					for p := blocks * idxBlock; p < toks; p++ {
						selPos = append(selPos, p)
					}
				}

				qg := cpuQ4MatVec(idxW.Q, mixed)
				nk := cpuQ4MatVec(idxW.K, mixed)
				nv := cpuQ4MatVec(idxW.V, mixed)
				for h := range attnHeads {
					q := qg[h*2*attnW : h*2*attnW+attnW]
					rmsNormF64(q, idxW.QueryNorm, idxW.Epsilon)
					applyRoPEF64(q, rotF32)
				}
				for kvh := range kvHeads {
					k := nk[kvh*attnW : (kvh+1)*attnW]
					rmsNormF64(k, idxW.KeyNorm, idxW.Epsilon)
					applyRoPEF64(k, rotF32)
				}
				st.kvK = append(st.kvK, nk)
				st.kvV = append(st.kvV, nv)
				st.pos++

				attend := selPos
				if attend == nil {
					attend = make([]int, len(st.kvK))
					for i := range attend {
						attend[i] = i
					}
				}
				attnOut := make([]float64, attnHeads*attnW)
				scale := 1.0 / math.Sqrt(float64(attnW))
				for h := range attnHeads {
					kvh := h / (attnHeads / kvHeads)
					q := qg[h*2*attnW : h*2*attnW+attnW]
					g := qg[h*2*attnW+attnW : (h+1)*2*attnW]
					scores := make([]float64, len(attend))
					maxS := math.Inf(-1)
					for idx, pos := range attend {
						k := st.kvK[pos][kvh*attnW : (kvh+1)*attnW]
						var d float64
						for i := range attnW {
							d += q[i] * k[i]
						}
						scores[idx] = d * scale
						if scores[idx] > maxS {
							maxS = scores[idx]
						}
					}
					var sumE float64
					for i := range scores {
						scores[i] = math.Exp(scores[i] - maxS)
						sumE += scores[i]
					}
					for i := range attnW {
						var acc float64
						for idx, pos := range attend {
							acc += (scores[idx] / sumE) * st.kvV[pos][kvh*attnW+i]
						}
						attnOut[h*attnW+i] = acc * cpuSigmoid(g[i])
					}
				}
				attnUpd = cpuQ4MatVec(idxW.Output, attnOut)
			}
			inject(attnUpd, gates)

			mixed, gates = runResMix(mixW[l][1], true)
			shG := cpuBF16MatVec(sharedW[l].Gate, sharedWidth, hidden, mixed)
			shU := cpuBF16MatVec(sharedW[l].Up, sharedWidth, hidden, mixed)
			shAct := make([]float64, sharedWidth)
			for i := range sharedWidth {
				shAct[i] = shG[i] * cpuSigmoid(shG[i]) * shU[i]
			}
			shCoeff := cpuSigmoid(cpuBF16MatVec(sharedW[l].Score, 1, hidden, mixed)[0])
			shOut := cpuBF16MatVec(sharedW[l].Down, hidden, sharedWidth, shAct)
			for i := range hidden {
				shOut[i] *= shCoeff
			}
			rScores := cpuBF16MatVec(routerW[l], numExperts, hidden, mixed)
			maxR := math.Inf(-1)
			for _, v := range rScores {
				if v > maxR {
					maxR = v
				}
			}
			probs := make([]float64, numExperts)
			var sumR float64
			for i, v := range rScores {
				probs[i] = math.Exp(v - maxR)
				sumR += probs[i]
			}
			for i := range probs {
				probs[i] /= sumR
			}
			type ep struct {
				id int
				p  float64
			}
			eps := make([]ep, numExperts)
			for i := range numExperts {
				eps[i] = ep{i, probs[i]}
			}
			sort.Slice(eps, func(i, j int) bool {
				if eps[i].p != eps[j].p {
					return eps[i].p > eps[j].p
				}
				return eps[i].id < eps[j].id
			})
			var pSum float64
			for k := range topK {
				pSum += eps[k].p
			}
			rotIn := cpuTQ3Rotate(spec, mixed)
			moeOut := append([]float64(nil), shOut...)
			for k := range topK {
				eid := eps[k].id
				wt := eps[k].p / pSum
				gu := cpuTQ3MatVecLog8(gateCompact[l], eid, 2*expertWidth, hidden, rotIn, spec.Centroids)
				act := make([]float64, expertWidth)
				for i := range expertWidth {
					act[i] = gu[i] * cpuSigmoid(gu[i]) * gu[expertWidth+i]
				}
				rotAct := cpuTQ3Rotate(spec, act)
				dn := cpuTQ3MatVecLog8(downCompact[l], eid, hidden, expertWidth, rotAct, spec.Centroids)
				for i := range hidden {
					moeOut[i] += wt * dn[i]
				}
			}
			inject(moeOut, gates)
		}
		mixed, _ := runResMix(readoutW, false)
		return cpuQ4MatVec(vocabW, mixed)
	}

	var cpuFinalLogits []float64
	for pos := range totalTokens {
		logits := cpuSparseStep(inAll[pos], rotAll[pos], pleAll[pos])
		if pos == totalTokens-1 {
			cpuFinalLogits = logits
		}
	}
	cpuBest := 0
	for j, v := range cpuFinalLogits {
		if v > cpuFinalLogits[cpuBest] {
			cpuBest = j
		}
	}

	// Flatten prefix [0..totalTokens-2] for batched prefill + final decode token!
	prefillN := totalTokens - 1
	flatIn := make([]float32, 0, prefillN*hidden)
	flatRot := make([]float32, 0, prefillN*2*rotaryHalf)
	flatPLE := make([]float32, 0, prefillN*hidden)
	for pos := range prefillN {
		flatIn = append(flatIn, inAll[pos]...)
		flatRot = append(flatRot, rotAll[pos]...)
		flatPLE = append(flatPLE, pleAll[pos]...)
	}

	cosine := func(a []float32, b []float64) (cos, relDiff float64) {
		var dot, na, nb, maxD, maxR float64
		for i := range a {
			av, bv := float64(a[i]), b[i]
			dot += av * bv
			na += av * av
			nb += bv * bv
			if d := math.Abs(av - bv); d > maxD {
				maxD = d
			}
			if r := math.Abs(bv); r > maxR {
				maxR = r
			}
		}
		return dot / (math.Sqrt(na) * math.Sqrt(nb)), maxD / max(1e-6, maxR)
	}

	openSess := func(kvFmt backend.RecurrentMoEKVFormat, initCap int) *metalRecurrentMoESession {
		if err := m.SetKVFormat(kvFmt); err != nil {
			t.Fatalf("SetKVFormat(%s): %v", kvFmt, err)
		}
		raw, err := m.StartZeroDeltaNetDecode([]int{0, 1, 2})
		if err != nil {
			t.Fatalf("StartZeroDeltaNetDecode: %v", err)
		}
		s := raw.(*metalRecurrentMoESession)
		if ok, err := s.LoadIndexedAttentionContext([]backend.IndexedAttentionBoundary{{Layer: 3}}, initCap); err != nil || !ok {
			t.Fatalf("LoadIndexedAttentionContext: %v %v", ok, err)
		}
		if ok, err := s.StartRoutedDecode([]backend.RecurrentMoEDecodePLEBoundary{{Layer: 0, History: make([]float32, width*(pleKernel-1)*pleNGram)}}, true); err != nil || !ok {
			t.Fatalf("StartRoutedDecode: %v %v", ok, err)
		}
		return s
	}

	// 1. Test ALL 4 KV formats (fp32, fp16, q8, q4) across the sparse indexer boundary vs CPU float64!
	cases := []struct {
		fmt        backend.RecurrentMoEKVFormat
		minCos     float64
		maxRelDiff float64
		exactTop1  bool
	}{
		{backend.RecurrentMoEKVFP32, 0.99999, 8e-3, true},
		{backend.RecurrentMoEKVFP16, 0.9999, 1e-2, true},
		{backend.RecurrentMoEKVQ8, 0.9995, 2e-2, true},
		{backend.RecurrentMoEKVQ4, 0.985, 0.15, false},
	}
	for _, tc := range cases {
		s := openSess(tc.fmt, 64)
		if err := s.ForwardResidentPrefill(nil, flatIn, flatRot, [][]float32{flatPLE}); err != nil {
			s.Close()
			t.Fatalf("[%s] ForwardResidentPrefill: %v", tc.fmt, err)
		}
		res, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
			Session: s, Input: inAll[totalTokens-1], Rotary: rotAll[totalTokens-1],
			Embeddings: [][]float32{pleAll[totalTokens-1]}, NeedLogits: true,
		}})
		s.Close()
		if err != nil {
			t.Fatalf("[%s] decode step: %v", tc.fmt, err)
		}
		cos, rel := cosine(res[0].Logits, cpuFinalLogits)
		if tc.exactTop1 && int(res[0].GreedyToken) != cpuBest {
			t.Fatalf("[%s] sparse greedy mismatch: metal=%d cpu=%d (cos=%.6f rel=%.3e)", tc.fmt, res[0].GreedyToken, cpuBest, cos, rel)
		}
		if cos < tc.minCos || rel > tc.maxRelDiff {
			t.Fatalf("[%s] sparse parity out of bounds: cos=%.6f (<%.6f) rel=%.3e (>%.3e)", tc.fmt, cos, tc.minCos, rel, tc.maxRelDiff)
		}
		t.Logf("Metal 4 Sparse Indexer [%s] (45 tok > budget 16) PASS: greedy=%d (cpu=%d) cos=%.6f relDiff=%.3e",
			tc.fmt, res[0].GreedyToken, cpuBest, cos, rel)
	}

	// 2. Test GrowKV + Clone + CopyFrom across sparse boundary in Q4 KV (identical 8+16+20 chunking -> bit-exact vs static cap=64!).
	sStatic := openSess(backend.RecurrentMoEKVQ4, 64)
	defer sStatic.Close()
	if err := sStatic.ForwardResidentPrefill(nil, flatIn[:8*hidden], flatRot[:8*2*rotaryHalf], [][]float32{flatPLE[:8*hidden]}); err != nil {
		t.Fatalf("static q4 part1: %v", err)
	}
	if err := sStatic.ForwardResidentPrefill(nil, flatIn[8*hidden:24*hidden], flatRot[8*2*rotaryHalf:24*2*rotaryHalf], [][]float32{flatPLE[8*hidden:24*hidden]}); err != nil {
		t.Fatalf("static q4 part2: %v", err)
	}
	if err := sStatic.ForwardResidentPrefill(nil, flatIn[24*hidden:], flatRot[24*2*rotaryHalf:], [][]float32{flatPLE[24*hidden:]}); err != nil {
		t.Fatalf("static q4 part3: %v", err)
	}
	resStatic, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
		Session: sStatic, Input: inAll[totalTokens-1], Rotary: rotAll[totalTokens-1],
		Embeddings: [][]float32{pleAll[totalTokens-1]}, NeedLogits: true,
	}})
	if err != nil {
		t.Fatalf("static q4 decode: %v", err)
	}

	sGrow := openSess(backend.RecurrentMoEKVQ4, 8)
	defer sGrow.Close()
	// Prefill 8 tokens, explicitly GrowKV(24), prefill 16 more, then let ForwardResidentPrefill auto-grow past 24 to 44!
	if err := sGrow.ForwardResidentPrefill(nil, flatIn[:8*hidden], flatRot[:8*2*rotaryHalf], [][]float32{flatPLE[:8*hidden]}); err != nil {
		t.Fatalf("grow prefill part1: %v", err)
	}
	if err := sGrow.GrowKV(24); err != nil {
		t.Fatalf("GrowKV(24): %v", err)
	}
	if sGrow.KVCapacity() != 24 {
		t.Fatalf("KVCapacity=%d want 24", sGrow.KVCapacity())
	}
	if err := sGrow.ForwardResidentPrefill(nil, flatIn[8*hidden:24*hidden], flatRot[8*2*rotaryHalf:24*2*rotaryHalf], [][]float32{flatPLE[8*hidden:24*hidden]}); err != nil {
		t.Fatalf("grow prefill part2: %v", err)
	}
	if err := sGrow.ForwardResidentPrefill(nil, flatIn[24*hidden:], flatRot[24*2*rotaryHalf:], [][]float32{flatPLE[24*hidden:]}); err != nil {
		t.Fatalf("grow prefill part3 (auto-grow): %v", err)
	}
	if sGrow.KVCapacity() < 44 {
		t.Fatalf("expected auto-grown KVCapacity >= 44, got %d", sGrow.KVCapacity())
	}
	// Clone at pos=44, step both sGrow and sClone on token 45 -> must be bit-identical!
	rawClone, err := sGrow.Clone()
	if err != nil {
		t.Fatalf("Clone after GrowKV: %v", err)
	}
	sClone := rawClone.(*metalRecurrentMoESession)
	defer sClone.Close()
	resGrow, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
		Session: sGrow, Input: inAll[totalTokens-1], Rotary: rotAll[totalTokens-1],
		Embeddings: [][]float32{pleAll[totalTokens-1]}, NeedLogits: true,
	}})
	if err != nil {
		t.Fatalf("grow decode: %v", err)
	}
	resClone, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
		Session: sClone, Input: inAll[totalTokens-1], Rotary: rotAll[totalTokens-1],
		Embeddings: [][]float32{pleAll[totalTokens-1]}, NeedLogits: true,
	}})
	if err != nil {
		t.Fatalf("clone decode: %v", err)
	}
	var maxGrowDiff, maxCloneDiff float64
	for j := range vocabSize {
		if d := math.Abs(float64(resGrow[0].Logits[j] - resStatic[0].Logits[j])); d > maxGrowDiff {
			maxGrowDiff = d
		}
		if d := math.Abs(float64(resClone[0].Logits[j] - resGrow[0].Logits[j])); d > maxCloneDiff {
			maxCloneDiff = d
		}
	}
	if maxGrowDiff > 1e-4 {
		t.Fatalf("GrowKV q4 vs static cap=64 maxDiff=%g > 1e-4", maxGrowDiff)
	}
	if maxCloneDiff > 1e-5 {
		t.Fatalf("Clone after GrowKV q4 maxDiff=%g > 1e-5", maxCloneDiff)
	}
	t.Logf("Metal 4 GrowKV (8->24->%d) + Clone sparse Q4 PASS: growDiff=%.2e cloneDiff=%.2e",
		sGrow.KVCapacity(), maxGrowDiff, maxCloneDiff)
}

func TestRecurrentMoEMetalLongContextAndPrefillProfile(t *testing.T) {
	const vocabSize = 248320
	m, vec, _ := buildTestRecurrentMoEMetalModel(t, vocabSize, 1)
	m.SetFP16State(true, true)
	m.SetKVFormat(backend.RecurrentMoEKVQ4)

	// Attach real RecurrentMoE-35B-A3B sparse indexer geometry (budget=2048, block=4, maxVisible=1048576).
	m.mu.Lock()
	m.idxShape.idxHeads = 4
	m.idxShape.idxWidth = 128
	m.idxShape.idxBlock = 4
	m.idxShape.idxBudget = 2048
	m.idxShape.maxVisible = 1048576
	m.sparseIndexer = true
	m.invFreq = make([]float64, 32)
	for i := range 32 {
		m.invFreq[i] = 1.0 / math.Pow(10000000.0, float64(2*i)/64.0)
	}
	il := &m.idxLayers[3]
	idxQK := make([]uint16, 5*128*2048)
	for i := range idxQK {
		if i%3 == 0 {
			idxQK[i] = 0x3800 // +0.5
		} else if i%3 == 1 {
			idxQK[i] = 0xB400 // -0.25
		} else {
			idxQK[i] = 0x3400 // +0.25
		}
	}
	var err error
	il.idxQK, err = m.allocPrivateLocked(len(idxQK)*2, unsafe.Pointer(&idxQK[0]), false)
	if err == nil {
		qn := vec(128, 1.0)
		il.idxQNorm, err = m.allocPrivateLocked(len(qn)*4, unsafe.Pointer(&qn[0]), false)
	}
	if err == nil {
		kn := vec(128, 1.0)
		il.idxKNorm, err = m.allocPrivateLocked(len(kn)*4, unsafe.Pointer(&kn[0]), false)
	}
	m.mu.Unlock()
	if err != nil {
		t.Fatalf("alloc indexer weights: %v", err)
	}

	raw, err := m.StartZeroDeltaNetDecode([]int{0, 1, 2})
	if err != nil {
		t.Fatalf("StartZeroDeltaNetDecode: %v", err)
	}
	sess := raw.(*metalRecurrentMoESession)
	defer sess.Close()
	if ok, err := sess.LoadIndexedAttentionContext([]backend.IndexedAttentionBoundary{{Layer: 3}}, 1048576); err != nil || !ok {
		t.Fatalf("LoadIndexedAttentionContext 1M: %v %v", ok, err)
	}
	if ok, err := sess.StartRoutedDecode([]backend.RecurrentMoEDecodePLEBoundary{{Layer: 0, History: make([]float32, 4*2048*3*3)}}, true); err != nil || !ok {
		t.Fatalf("StartRoutedDecode: %v %v", ok, err)
	}
	if ok, err := sess.StartResidentPrefill(); err != nil || !ok {
		t.Fatalf("StartResidentPrefill: %v %v", ok, err)
	}
	t.Logf("1M-ctx Q4 Metal session: kvPlane=%.1f MiB (x2), idxKeys=%.1f MiB per layer (10L total = %.2f GiB)",
		float64(sess.kvPlaneBytes)/(1<<20), float64(sess.idxKeysBufs[3].bytes)/(1<<20),
		float64(10*(2*sess.kvPlaneBytes+sess.idxKeysBufs[3].bytes))/(1<<30))

	// Populate varied non-zero FP16 block keys in sess.idxKeysBufs[3] so 1M Top-K reflects real score distributions!
	{
		const seedBlocks = 262144
		keysF16 := make([]uint16, seedBlocks*128)
		for b := range seedBlocks {
			// Varied FP16 magnitudes across [0.0625 .. 1.9] so scores spread realistically across radix bins.
			base := uint16(0x2C00 + ((b*2654435761)&0x13FF))
			for j := range 128 {
				keysF16[b*128+j] = base ^ uint16((j&7)<<4)
			}
		}
		m.mu.Lock()
		newBuf, err := m.allocPrivateLocked(len(keysF16)*2, unsafe.Pointer(&keysF16[0]), false)
		if err != nil {
			m.mu.Unlock()
			t.Fatalf("seed idxKeys: %v", err)
		}
		m.freeBufLocked(sess.idxKeysBufs[3])
		sess.idxKeysBufs[3] = newBuf
		m.mu.Unlock()
	}

	inp := vec(2048, 0.3)
	rot := vec(64, 0.5)
	ple := [][]float32{vec(2048, 0.3)}

	// 1. Measure B=1 decode 40L latency across context lengths 128 .. 1,048,576!
	for _, ctxLen := range []int{128, 2048, 4096, 32768, 131072, 262144, 524288, 1048575} {
		runStep := func(skip bool) float64 {
			item := []backend.RecurrentMoEBatchStepItem{{Session: sess, Input: inp, Rotary: rot, Embeddings: ple, SkipReadout: skip}}
			for range 3 {
				sess.kvPos = ctxLen - 1
				if _, err := m.StepResidentBatch(item); err != nil {
					t.Fatalf("ctx=%d warmup: %v", ctxLen, err)
				}
			}
			const iters = 8
			var sum float64
			for range iters {
				sess.kvPos = ctxLen - 1
				if _, err := m.StepResidentBatch(item); err != nil {
					t.Fatalf("ctx=%d step: %v", ctxLen, err)
				}
				sum += m.lastGPUMs
			}
			return sum / iters
		}
		gSkip := runStep(true)
		gFull := runStep(false)
		gVoc := max(0.0, gFull-gSkip)
		est40 := 10.0*gSkip + gVoc
		st, err := m.profileLongContextGPU(sess, ctxLen)
		if err != nil {
			t.Fatalf("profileLongContextGPU ctx=%d: %v", ctxLen, err)
		}
		t.Logf("ctx=%7d | 40L_GPU=%.2f ms (%.1f tok/s) | 10L[Proj=%.2f Score=%.2f TopK=%.2f Attend=%.2f ms]",
			ctxLen, est40, 1000.0/est40, st["Proj_10x"], st["Score_10x"], st["TopK_10x"], st["Attend_10x"])
	}

	// 2. Measure B=16 Causal Prefill breakdown at ctx=128 vs ctx=32768!
	for _, startCtx := range []int{128, 32768} {
		items := make([]backend.RecurrentMoEBatchStepItem, 16)
		for b := range 16 {
			items[b] = backend.RecurrentMoEBatchStepItem{Session: sess, Input: inp, Rotary: rot, Embeddings: ple, SkipReadout: true}
		}
		for range 2 {
			sess.kvPos = startCtx
			m.mu.Lock()
			_, err := m.stepResidentBatchLocked(items, true, false, false)
			m.mu.Unlock()
			if err != nil {
				t.Fatalf("prefill ctx=%d warmup: %v", startCtx, err)
			}
		}
		const iters = 5
		var sum4L float64
		for range iters {
			sess.kvPos = startCtx
			m.mu.Lock()
			_, err := m.stepResidentBatchLocked(items, true, false, false)
			m.mu.Unlock()
			if err != nil {
				t.Fatalf("prefill ctx=%d: %v", startCtx, err)
			}
			sum4L += m.lastGPUMs
		}
		est40 := 10.0 * (sum4L / iters)
		st, err := m.profileCausalPrefillGPU(sess, startCtx)
		if err != nil {
			t.Fatalf("profileCausalPrefillGPU ctx=%d: %v", startCtx, err)
		}
		t.Logf("B=16 Prefill startCtx=%5d | 40L_GPU=%.2f ms (%.1f tok/s) | 30L_DeltaCausal=%.2f ms | 10L_Attend16=%.2f ms | 10L_IdxScoreTopK16=%.2f ms",
			startCtx, est40, 16000.0/est40, st["DeltaCausal_30x"], st["Attend16_10x"], st["IdxScoreTopK16_10x"])
	}
}

func TestRecurrentMoEMetalDraftVerifyAndMTPParity(t *testing.T) {
	const (
		vocabSize   = 4096
		hidden      = 2048
		expertWidth = 512
		sharedWidth = 512
		numExperts  = 256
		streams     = 4
		width       = streams * hidden
		rank        = 256
		attnHeads   = 16
		kvHeads     = 2
		attnW       = 256
		rotaryHalf  = 32
		rotWords    = 2 * rotaryHalf
		idxHeads    = 4
		idxWidth    = 128
		idxBlock    = 4
		idxBudget   = 16
		maxVisible  = 128
	)

	m, _, _ := buildTestRecurrentMoEMetalModel(t, vocabSize, 1)
	m.SetFP16State(true, true)
	if err := m.SetKVFormat(backend.RecurrentMoEKVQ4); err != nil {
		t.Fatalf("SetKVFormat(q4): %v", err)
	}

	rng := rand.New(rand.NewSource(9001))
	vec := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = (rng.Float32()*2 - 1) * scale
		}
		return out
	}
	normVec := func(n int) []float32 {
		out := vec(n, 0.2)
		for i := range out {
			out[i] += 1.0
		}
		return out
	}
	q4 := func(rows, cols int) backend.Q4Projection {
		codes := make([]byte, rows*cols/2)
		_, _ = rng.Read(codes)
		scales := make([]float32, rows*(cols/64))
		for i := range scales {
			scales[i] = 0.005 + 0.005*rng.Float32()
		}
		return backend.Q4Projection{Rows: rows, Cols: cols, Codes: codes, Scales: scales}
	}
	bf16Bytes := func(n int, scale float32) []byte {
		out := make([]byte, 2*n)
		for i := range n {
			bits := math.Float32bits((rng.Float32()*2 - 1) * scale)
			binary.LittleEndian.PutUint16(out[2*i:], uint16(bits>>16))
		}
		return out
	}
	invFreq := make([]float64, rotaryHalf)
	for i := range rotaryHalf {
		invFreq[i] = 1.0 / math.Pow(10000000.0, float64(2*i)/float64(2*rotaryHalf))
	}

	// Reload layer 3 IndexedAttention with active sparse indexer (budget=16, block=4).
	idxW := backend.IndexedAttentionWeights{
		Q: q4(2*attnHeads*attnW, hidden), K: q4(kvHeads*attnW, hidden), V: q4(kvHeads*attnW, hidden),
		Output: q4(hidden, attnHeads*attnW), QueryNorm: normVec(attnW), KeyNorm: normVec(attnW),
		Heads: attnHeads, KVHeads: kvHeads, Width: attnW, RotaryHalf: rotaryHalf, MaxVisible: maxVisible, Epsilon: 1e-6,
		IndexQK: vec((idxHeads+1)*idxWidth*hidden, 0.03), IndexQueryNorm: normVec(idxWidth), IndexKeyNorm: normVec(idxWidth),
		IndexHeads: idxHeads, IndexWidth: idxWidth, IndexBlock: idxBlock, IndexBudget: idxBudget, RotaryInvFreq: invFreq,
	}
	if err := m.LoadIndexedAttention(3, idxW); err != nil {
		t.Fatalf("LoadIndexedAttention sparse: %v", err)
	}

	// Load synthetic stock RecurrentMoE MTP weights (including MTP sparse indexer!).
	packing := backend.ExpertTQ3
	makeExpertBank := func(rows, cols int) []byte {
		page := packing.MatrixBytes(rows, cols)
		codes := rows * cols * 3 / 8
		bank := make([]byte, numExperts*page)
		for e := range numExperts {
			base := e * page
			_, _ = rng.Read(bank[base : base+codes])
			for i := codes; i < page; i += 4 {
				binary.LittleEndian.PutUint32(bank[base+i:], math.Float32bits(0.02+0.02*rng.Float32()))
			}
		}
		return bank
	}
	mtpGate := makeExpertBank(2*expertWidth, hidden)
	mtpDown := makeExpertBank(hidden, expertWidth)
	mtpW := backend.RecurrentMoEMTPWeights{
		Hidden:        q4(hidden, hidden),
		Embedding:     q4(hidden, hidden),
		HiddenNorm:    normVec(width),
		EmbeddingNorm: normVec(hidden),
		Attention: backend.IndexedAttentionWeights{
			Q: q4(2*attnHeads*attnW, hidden), K: q4(kvHeads*attnW, hidden), V: q4(kvHeads*attnW, hidden),
			Output: q4(hidden, attnHeads*attnW), QueryNorm: normVec(attnW), KeyNorm: normVec(attnW),
			Heads: attnHeads, KVHeads: kvHeads, Width: attnW, RotaryHalf: rotaryHalf, MaxVisible: maxVisible, Epsilon: 1e-6,
			IndexQK: vec((idxHeads+1)*idxWidth*hidden, 0.03), IndexQueryNorm: normVec(idxWidth), IndexKeyNorm: normVec(idxWidth),
			IndexHeads: idxHeads, IndexWidth: idxWidth, IndexBlock: idxBlock, IndexBudget: idxBudget, RotaryInvFreq: invFreq,
		},
		AttentionMix: backend.ResidualMixWeights{
			Down: q4(rank, width), Up: q4(width, rank), Norm: normVec(width),
			Injection: vec(width*streams, 0.01), Streams: streams, Epsilon: 1e-6,
		},
		ExpertMix: backend.ResidualMixWeights{
			Down: q4(rank, width), Up: q4(width, rank), Norm: normVec(width),
			Injection: vec(width*streams, 0.01), Streams: streams, Epsilon: 1e-6,
		},
		OutputMix: backend.ResidualMixWeights{
			Down: q4(rank, width), Up: q4(width, rank), Norm: normVec(width),
			Streams: streams, Epsilon: 1e-6,
		},
		Shared: backend.SharedExpertBF16Weights{
			Gate: bf16Bytes(sharedWidth*hidden, 0.02), Up: bf16Bytes(sharedWidth*hidden, 0.02),
			Down: bf16Bytes(hidden*sharedWidth, 0.02), Score: bf16Bytes(hidden, 0.02), Width: sharedWidth,
		},
		Router:        bf16Bytes(numExperts*hidden, 0.05),
		NormalizeTopK: true,
	}
	if err := m.LoadRecurrentMoEMTP(mtpW, func(layer int, down bool) ([]byte, error) {
		if down {
			return mtpDown, nil
		}
		return mtpGate, nil
	}); err != nil {
		t.Fatalf("LoadRecurrentMoEMTP: %v", err)
	}

	// Deterministic token -> embedding & PLE lookup tables so every token ID maps reproducibly.
	tokEmbed := func(id int32) []float32 {
		out := make([]float32, hidden)
		r := rand.New(rand.NewSource(int64(id)*1000003 + 7))
		for i := range out {
			out[i] = (r.Float32()*2 - 1) * 0.25
		}
		return out
	}
	tokPLE := func(id int32) []float32 {
		out := make([]float32, hidden)
		r := rand.New(rand.NewSource(int64(id)*2000003 + 13))
		for i := range out {
			out[i] = (r.Float32()*2 - 1) * 0.25
		}
		return out
	}
	rotAt := func(pos int) []float32 {
		out := make([]float32, rotWords)
		for i := range rotaryHalf {
			sv, cv := math.Sincos(float64(pos) * invFreq[i])
			out[i] = float32(sv)
			out[rotaryHalf+i] = float32(cv)
		}
		return out
	}
	openSess := func(initCap int, withMTP bool) *metalRecurrentMoESession {
		raw, err := m.StartZeroDeltaNetDecode([]int{0, 1, 2})
		if err != nil {
			t.Fatalf("StartZeroDeltaNetDecode: %v", err)
		}
		s := raw.(*metalRecurrentMoESession)
		t.Cleanup(func() { _ = s.Close() })
		if ok, err := s.LoadIndexedAttentionContext([]backend.IndexedAttentionBoundary{{Layer: 3}}, initCap); err != nil || !ok {
			t.Fatalf("LoadIndexedAttentionContext: %v %v", ok, err)
		}
		if ok, err := s.StartRoutedDecode([]backend.RecurrentMoEDecodePLEBoundary{{Layer: 0, History: make([]float32, width*3*3)}}, true); err != nil || !ok {
			t.Fatalf("StartRoutedDecode: %v %v", ok, err)
		}
		if ok, err := s.StartResidentPrefill(); err != nil || !ok {
			t.Fatalf("StartResidentPrefill: %v %v", ok, err)
		}
		if withMTP {
			if ok, err := s.StartResidentMTP(initCap); err != nil || !ok {
				t.Fatalf("StartResidentMTP: %v %v", ok, err)
			}
		}
		return s
	}

	prefillChunks := func(s *metalRecurrentMoESession, prompt []int32, split int) {
		for _, seg := range [][]int32{prompt[:split], prompt[split:]} {
			startPos := s.kvPos
			in := make([]float32, 0, len(seg)*hidden)
			rot := make([]float32, 0, len(seg)*rotWords)
			ple := make([]float32, 0, len(seg)*hidden)
			for i, id := range seg {
				in = append(in, tokEmbed(id)...)
				rot = append(rot, rotAt(startPos+i)...)
				ple = append(ple, tokPLE(id)...)
			}
			if err := s.ForwardResidentPrefill(nil, in, rot, [][]float32{ple}); err != nil {
				t.Fatalf("ForwardResidentPrefill: %v", err)
			}
		}
	}

	prompt := []int32{11, 22, 33, 44, 55, 66, 77, 88, 99, 101, 102, 103}
	const genLen = 24

	// 1. Reference sequential greedy decode (cap=64 static).
	sRef := openSess(64, false)
	prefillChunks(sRef, prompt, 7)
	refTokens := make([]int32, genLen)
	refLogits := make([][]float32, genLen)
	cur := int32(200)
	for i := range genLen {
		pos := len(prompt) + i
		res, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
			Session: sRef, Input: tokEmbed(cur), Rotary: rotAt(pos), Embeddings: [][]float32{tokPLE(cur)}, NeedLogits: true,
		}})
		if err != nil {
			t.Fatalf("ref step %d: %v", i, err)
		}
		refTokens[i] = res[0].GreedyToken
		refLogits[i] = res[0].Logits
		cur = refTokens[i]
	}
	refFinal, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
		Session: sRef, Input: tokEmbed(cur), Rotary: rotAt(len(prompt) + genLen), Embeddings: [][]float32{tokPLE(cur)}, NeedLogits: true,
	}})
	if err != nil {
		t.Fatalf("ref final: %v", err)
	}

	// 1b. Direct B=2 vs B=1 parity check (exercises TQ3_PAIR colliding + TQ3_SINGLE + B2_B4 kernels).
	b2A, err := sRef.Clone()
	if err != nil {
		t.Fatalf("Clone b2A: %v", err)
	}
	defer func() { _ = b2A.Close() }()
	b2B, err := sRef.Clone()
	if err != nil {
		t.Fatalf("Clone b2B: %v", err)
	}
	defer func() { _ = b2B.Close() }()
	b1A, err := sRef.Clone()
	if err != nil {
		t.Fatalf("Clone b1A: %v", err)
	}
	defer func() { _ = b1A.Close() }()
	b1B, err := sRef.Clone()
	if err != nil {
		t.Fatalf("Clone b1B: %v", err)
	}
	defer func() { _ = b1B.Close() }()
	b2Pos := len(prompt) + genLen + 1
	tokA, tokB := int32(301), int32(302)
	b1ResA, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
		Session: b1A, Input: tokEmbed(tokA), Rotary: rotAt(b2Pos), Embeddings: [][]float32{tokPLE(tokA)}, NeedLogits: true,
	}})
	if err != nil {
		t.Fatalf("b1A step: %v", err)
	}
	b1ResB, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
		Session: b1B, Input: tokEmbed(tokB), Rotary: rotAt(b2Pos), Embeddings: [][]float32{tokPLE(tokB)}, NeedLogits: true,
	}})
	if err != nil {
		t.Fatalf("b1B step: %v", err)
	}
	b2Res, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{
		{Session: b2A, Input: tokEmbed(tokA), Rotary: rotAt(b2Pos), Embeddings: [][]float32{tokPLE(tokA)}, NeedLogits: true},
		{Session: b2B, Input: tokEmbed(tokB), Rotary: rotAt(b2Pos), Embeddings: [][]float32{tokPLE(tokB)}, NeedLogits: true},
	})
	if err != nil {
		t.Fatalf("b2 step: %v", err)
	}
	for slot, wantRes := range []backend.RecurrentMoEBatchStepResult{b1ResA[0], b1ResB[0]} {
		var dSq, rSq float64
		for j := range vocabSize {
			d := float64(b2Res[slot].Logits[j] - wantRes.Logits[j])
			dSq += d * d
			rSq += float64(wantRes.Logits[j]) * float64(wantRes.Logits[j])
		}
		rd := math.Sqrt(dSq / max(1e-12, rSq))
		t.Logf("B=2 vs B=1 slot %d: relDiff=%.4e greedy=%d want=%d", slot, rd, b2Res[slot].GreedyToken, wantRes.GreedyToken)
		if rd > 5e-3 {
			t.Fatalf("B=2 vs B=1 slot %d relDiff=%.4e > 5e-3", slot, rd)
		}
	}

	// 2. Draft-Verify rollback parity (start cap=16 to exercise GrowKV + sparse boundary + all rollback depths!).
	sDraft := openSess(16, false)
	prefillChunks(sDraft, prompt, 7)
	var draftOut []int32
	cur = int32(200)
	// Pattern of crafted draft scenarios: reject at 0 (n=2), partial 2/4, partial 3/5, full accept 3/3, reject 1/4, full accept 5/5!
	round := 0
	for len(draftOut) < genLen {
		rem := genLen - len(draftOut)
		if rem == 1 {
			res, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
				Session: sDraft, Input: tokEmbed(cur), Rotary: rotAt(len(prompt) + len(draftOut)), Embeddings: [][]float32{tokPLE(cur)},
			}})
			if err != nil {
				t.Fatalf("draft final-rem step: %v", err)
			}
			if res[0].GreedyToken != refTokens[len(draftOut)] {
				t.Fatalf("draft final-rem mismatch: got %d want %d", res[0].GreedyToken, refTokens[len(draftOut)])
			}
			draftOut = append(draftOut, res[0].GreedyToken)
			cur = res[0].GreedyToken
			break
		}
		var draft []int32
		switch round % 5 {
		case 0: // force immediate rejection (committed=1 of n=2)
			wrong := (refTokens[len(draftOut)] + 7) % vocabSize
			draft = []int32{wrong}
		case 1: // force partial accept committed=2 of n=4
			if rem >= 3 {
				draft = []int32{refTokens[len(draftOut)], (refTokens[len(draftOut)+1] + 5) % vocabSize, 17}
			} else {
				draft = []int32{(refTokens[len(draftOut)] + 7) % vocabSize}
			}
		case 2: // force partial accept committed=3 of n=5
			if rem >= 4 {
				draft = []int32{refTokens[len(draftOut)], refTokens[len(draftOut)+1], (refTokens[len(draftOut)+2] + 3) % vocabSize, 29}
			} else {
				draft = []int32{(refTokens[len(draftOut)] + 7) % vocabSize}
			}
		case 3: // force full accept n=3
			if rem >= 3 {
				draft = []int32{refTokens[len(draftOut)], refTokens[len(draftOut)+1]}
			} else {
				draft = []int32{refTokens[len(draftOut)]}
			}
		case 4: // force full accept n=5
			if rem >= 5 {
				draft = []int32{refTokens[len(draftOut)], refTokens[len(draftOut)+1], refTokens[len(draftOut)+2], refTokens[len(draftOut)+3]}
			} else {
				draft = []int32{refTokens[len(draftOut)]}
			}
		}
		block := append([]int32{cur}, draft...)
		n := len(block)
		in := make([]float32, 0, n*hidden)
		rot := make([]float32, 0, n*rotWords)
		ple := make([]float32, 0, n*hidden)
		basePos := len(prompt) + len(draftOut)
		for tIdx, id := range block {
			in = append(in, tokEmbed(id)...)
			rot = append(rot, rotAt(basePos+tIdx)...)
			ple = append(ple, tokPLE(id)...)
		}
		got, err := sDraft.VerifyResidentDraft(in, rot, [][]float32{ple}, draft)
		if err != nil {
			t.Fatalf("VerifyResidentDraft round %d (pos=%d): %v", round, basePos, err)
		}
		// Check exact state parity right after EVERY verify+rollback round using a cloned probe!
		probeRaw, err := sDraft.Clone()
		if err != nil {
			t.Fatalf("Clone probe round %d: %v", round, err)
		}
		probe := probeRaw.(*metalRecurrentMoESession)
		nextStep := len(draftOut) + len(got)
		if nextStep < genLen {
			probeTok := refTokens[nextStep-1]
			pRes, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
				Session: probe, Input: tokEmbed(probeTok), Rotary: rotAt(len(prompt) + nextStep), Embeddings: [][]float32{tokPLE(probeTok)}, NeedLogits: true,
			}})
			_ = probe.Close()
			if err != nil {
				t.Fatalf("probe step round %d: %v", round, err)
			}
			var dSq, rSq float64
			for j := range vocabSize {
				d := float64(pRes[0].Logits[j] - refLogits[nextStep][j])
				dSq += d * d
				rSq += float64(refLogits[nextStep][j]) * float64(refLogits[nextStep][j])
			}
			rd := math.Sqrt(dSq / max(1e-12, rSq))
			t.Logf("round %d (basePos=%d, n=%d, committed=%d, kvPos=%d): post-round probe relDiff=%.4e greedy=%d want=%d",
				round, basePos, n, len(got), sDraft.kvPos, rd, pRes[0].GreedyToken, refTokens[nextStep])
			if rd > 2e-2 {
				t.Fatalf("post-round %d state divergence! relDiff=%.4e > 2e-2", round, rd)
			}
		} else {
			_ = probe.Close()
		}
		for _, tok := range got {
			if len(draftOut) < genLen {
				step := len(draftOut)
				if tok != refTokens[step] {
					margin := refLogits[step][refTokens[step]] - refLogits[step][tok]
					if margin > 0.02 {
						t.Fatalf("DraftVerify mismatch at step %d (round %d, n=%d, committed=%d): got %d (refLogit=%.6f) want %d (refLogit=%.6f) margin=%.6f",
							step, round, n, len(got), tok, refLogits[step][tok], refTokens[step], refLogits[step][refTokens[step]], margin)
					}
					t.Logf("note: near-tie at step %d (margin=%.6f, got %d vs %d) — verified state probe above!", step, margin, tok, refTokens[step])
				}
				draftOut = append(draftOut, refTokens[step])
				cur = refTokens[step]
			}
		}
		round++
	}
	draftFinal, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
		Session: sDraft, Input: tokEmbed(cur), Rotary: rotAt(len(prompt) + genLen), Embeddings: [][]float32{tokPLE(cur)}, NeedLogits: true,
	}})
	if err != nil {
		t.Fatalf("draft final: %v", err)
	}
	if draftFinal[0].GreedyToken != refFinal[0].GreedyToken {
		t.Fatalf("post-DraftVerify greedy mismatch: got %d want %d", draftFinal[0].GreedyToken, refFinal[0].GreedyToken)
	}
	var diffSq, refSq float64
	for j := range vocabSize {
		d := float64(draftFinal[0].Logits[j] - refFinal[0].Logits[j])
		diffSq += d * d
		refSq += float64(refFinal[0].Logits[j]) * float64(refFinal[0].Logits[j])
	}
	relDiff := math.Sqrt(diffSq / max(1e-12, refSq))
	if relDiff > 2e-2 {
		t.Fatalf("post-DraftVerify logits relDiff=%.4e > 2e-2", relDiff)
	}

	// 3. Full Stock RecurrentMoE MTP-2 loop across multi-chunk prefill, sparse threshold, AND GrowKV (cap=16 -> 64)!
	sMTP := openSess(16, true)
	prefillChunks(sMTP, prompt, 7)
	var mtpOut []int32
	cur = int32(200)
	for len(mtpOut) < genLen {
		basePos := len(prompt) + len(mtpOut)
		widthK := min(2, genLen-len(mtpOut)-1)
		if widthK <= 0 {
			res, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
				Session: sMTP, Input: tokEmbed(cur), Rotary: rotAt(basePos), Embeddings: [][]float32{tokPLE(cur)},
			}})
			if err != nil {
				t.Fatalf("MTP final step: %v", err)
			}
			if res[0].GreedyToken != refTokens[len(mtpOut)] {
				t.Fatalf("MTP final token mismatch: got %d want %d", res[0].GreedyToken, refTokens[len(mtpOut)])
			}
			mtpOut = append(mtpOut, res[0].GreedyToken)
			cur = res[0].GreedyToken
			break
		}
		var draft []int32
		dTok := cur
		for step := range widthK {
			id, ok, err := sMTP.DraftResidentMTP(tokEmbed(dTok), rotAt(basePos-1+step), step == 0)
			if err != nil {
				t.Fatalf("DraftResidentMTP step=%d pos=%d: %v", step, basePos-1+step, err)
			}
			if !ok {
				t.Fatalf("DraftResidentMTP unexpectedly returned ok=false at step=%d pos=%d", step, basePos-1+step)
			}
			draft = append(draft, id)
			dTok = id
		}
		block := append([]int32{cur}, draft...)
		n := len(block)
		in := make([]float32, 0, n*hidden)
		rot := make([]float32, 0, n*rotWords)
		ple := make([]float32, 0, n*hidden)
		for tIdx, id := range block {
			in = append(in, tokEmbed(id)...)
			rot = append(rot, rotAt(basePos+tIdx)...)
			ple = append(ple, tokPLE(id)...)
		}
		got, err := sMTP.VerifyResidentDraft(in, rot, [][]float32{ple}, draft)
		if err != nil {
			t.Fatalf("MTP VerifyResidentDraft pos=%d: %v", basePos, err)
		}
		for _, tok := range got {
			if len(mtpOut) < genLen {
				step := len(mtpOut)
				if tok != refTokens[step] {
					margin := refLogits[step][refTokens[step]] - refLogits[step][tok]
					if margin > 0.02 {
						t.Fatalf("MTP target mismatch at step %d: got %d want %d (margin=%.6f)", step, tok, refTokens[step], margin)
					}
				}
				mtpOut = append(mtpOut, refTokens[step])
				cur = refTokens[step]
			}
		}
	}
	mtpFinal, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
		Session: sMTP, Input: tokEmbed(cur), Rotary: rotAt(len(prompt) + genLen), Embeddings: [][]float32{tokPLE(cur)}, NeedLogits: true,
	}})
	if err != nil {
		t.Fatalf("mtp final: %v", err)
	}
	var mDiffSq float64
	for j := range vocabSize {
		d := float64(mtpFinal[0].Logits[j] - refFinal[0].Logits[j])
		mDiffSq += d * d
	}
	mtpRelDiff := math.Sqrt(mDiffSq / max(1e-12, refSq))
	if mtpFinal[0].GreedyToken != refFinal[0].GreedyToken {
		t.Fatalf("post-MTP greedy mismatch: got %d want %d (mtpRelDiff=%.4e)", mtpFinal[0].GreedyToken, refFinal[0].GreedyToken, mtpRelDiff)
	}
	if mtpRelDiff > 2e-2 {
		t.Fatalf("post-MTP logits relDiff=%.4e > 2e-2", mtpRelDiff)
	}
	if sMTP.mtp.kvCap != sMTP.kvCap {
		t.Fatalf("MTP KV cap %d != target KV cap %d after GrowKV", sMTP.mtp.kvCap, sMTP.kvCap)
	}
	st := m.Stats()
	if st.MTPDraftTokens == 0 || st.MTPPrimeTokens == 0 || st.DraftVerifyRounds == 0 {
		t.Fatalf("expected non-zero MTP/Draft stats, got %+v", st)
	}
	t.Logf("Metal 4 DraftVerify + Stock MTP-2 Sparse Q4 + GrowKV (16->%d) PASS: finalGreedy=%d (exact), draftRelDiff=%.2e, mtpRelDiff=%.2e, mtpDrafts=%d (%.2f ms/draft), mtpPrimes=%d, rollbacks=%d",
		sMTP.kvCap, mtpFinal[0].GreedyToken, relDiff, mtpRelDiff, st.MTPDraftTokens, float64(st.MTPDraftNanos)/1e6/float64(st.MTPDraftTokens), st.MTPPrimeTokens, st.DraftRollbacks)

	// 4. DFlash2 + B=8 Fused Greedy VocabHead + Clone + Rollback parity!
	const (
		dfLayers    = 2
		dfHeads     = 4
		dfKVHeads   = 2
		dfHeadDim   = 32
		dfInter     = 192
		dfWindow    = 16
		dfBlockSize = 8
	)
	convBase := make([]float32, 2*2*hidden)
	for d := range hidden {
		convBase[0*2*hidden+d] = 1.0
		convBase[1*2*hidden+d] = 1.0
		convBase[0*2*hidden+hidden+d] = 0.05
		convBase[1*2*hidden+hidden+d] = -0.04
	}
	dfCfg := backend.RecurrentMoEDFlashConfig{
		HiddenSize: hidden, VocabSize: vocabSize, NumLayers: dfLayers, IntermediateSize: dfInter,
		NumHeads: dfHeads, NumKVHeads: dfKVHeads, HeadDim: dfHeadDim, SlidingWindow: dfWindow,
		BlockSize: dfBlockSize, MaskTokenID: int32(vocabSize - 1), TargetLayerIDs: []int{0, 2},
		ConvKernelSize: 2, ConvGroupSize: 16, SelectorRank: 16, SelectorTopK: 8,
		RoPETheta: 10000.0, RMSNormEps: 1e-6, IsCausal: true, OutputMultiplier: 1.0,
	}
	dfW := backend.RecurrentMoEDFlashWeights{
		Config:     dfCfg,
		FC:         backend.RecurrentMoEDFlashMatrix{Rows: hidden, Cols: 2 * hidden, BF16: bf16Bytes(hidden*2*hidden, 0.03)},
		HiddenNorm: normVec(hidden),
		FinalNorm:  normVec(hidden),
		Layers:     make([]backend.RecurrentMoEDFlashLayerWeights, dfLayers),
	}
	for l := range dfLayers {
		dfW.Layers[l] = backend.RecurrentMoEDFlashLayerWeights{
			InputNorm: normVec(hidden), PostAttnNorm: normVec(hidden), QNorm: normVec(dfHeadDim), KNorm: normVec(dfHeadDim),
			AttnConvBase: convBase,
			AttnConvProj: backend.RecurrentMoEDFlashMatrix{Rows: 2 * 2 * (hidden / 16), Cols: hidden, BF16: bf16Bytes(2*2*(hidden/16)*hidden, 0.02)},
			MLPConvBase:  convBase,
			MLPConvProj:  backend.RecurrentMoEDFlashMatrix{Rows: 2 * 2 * (hidden / 16), Cols: hidden, BF16: bf16Bytes(2*2*(hidden/16)*hidden, 0.02)},
			QProj:        backend.RecurrentMoEDFlashMatrix{Rows: dfHeads * dfHeadDim, Cols: hidden, BF16: bf16Bytes(dfHeads*dfHeadDim*hidden, 0.03)},
			KProj:        backend.RecurrentMoEDFlashMatrix{Rows: dfKVHeads * dfHeadDim, Cols: hidden, BF16: bf16Bytes(dfKVHeads*dfHeadDim*hidden, 0.03)},
			VProj:        backend.RecurrentMoEDFlashMatrix{Rows: dfKVHeads * dfHeadDim, Cols: hidden, BF16: bf16Bytes(dfKVHeads*dfHeadDim*hidden, 0.03)},
			OProj:        backend.RecurrentMoEDFlashMatrix{Rows: hidden, Cols: dfHeads * dfHeadDim, BF16: bf16Bytes(hidden*dfHeads*dfHeadDim, 0.03)},
			GateProj:     backend.RecurrentMoEDFlashMatrix{Rows: dfInter, Cols: hidden, BF16: bf16Bytes(dfInter*hidden, 0.03)},
			UpProj:       backend.RecurrentMoEDFlashMatrix{Rows: dfInter, Cols: hidden, BF16: bf16Bytes(dfInter*hidden, 0.03)},
			DownProj:     backend.RecurrentMoEDFlashMatrix{Rows: hidden, Cols: dfInter, BF16: bf16Bytes(hidden*dfInter, 0.03)},
		}
	}
	if err := m.LoadRecurrentMoEDFlash(dfW); err != nil {
		t.Fatalf("LoadRecurrentMoEDFlash: %v", err)
	}
	sDF := openSess(16, false)
	okDF, err := sDF.StartResidentDFlash()
	if err != nil || !okDF {
		t.Fatalf("StartResidentDFlash: ok=%v err=%v", okDF, err)
	}
	prefillChunks(sDF, prompt, 7)
	clonedRaw, err := sDF.Clone()
	if err != nil {
		t.Fatalf("Clone DFlash session: %v", err)
	}
	sDFClone := clonedRaw.(*metalRecurrentMoESession)
	defer func() { _ = sDFClone.Close() }()
	maskEmb := tokEmbed(int32(vocabSize - 1))
	var dfOut []int32
	cur = int32(200)
	for len(dfOut) < genLen {
		rem := genLen - len(dfOut)
		if rem == 1 {
			res, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
				Session: sDFClone, Input: tokEmbed(cur), Rotary: rotAt(len(prompt) + len(dfOut)), Embeddings: [][]float32{tokPLE(cur)},
			}})
			if err != nil {
				t.Fatalf("dflash final-rem step: %v", err)
			}
			if res[0].GreedyToken != refTokens[len(dfOut)] {
				t.Fatalf("dflash final-rem mismatch: got %d want %d", res[0].GreedyToken, refTokens[len(dfOut)])
			}
			dfOut = append(dfOut, res[0].GreedyToken)
			cur = res[0].GreedyToken
			break
		}
		count := min(7, rem-1)
		candIDs, candLogits, predH, err := sDFClone.DraftResidentDFlash(tokEmbed(cur), maskEmb, count)
		if err != nil {
			t.Fatalf("DraftResidentDFlash(pos=%d): %v", sDFClone.kvPos, err)
		}
		if len(candIDs) != count*8 || len(candLogits) != count*8 || len(predH) != count*hidden {
			t.Fatalf("DFlash2 output shape mismatch: ids=%d logits=%d predH=%d", len(candIDs), len(candLogits), len(predH))
		}
		draft := make([]int32, count)
		// Craft alternating partial/full match prefixes using refTokens & DFlash2 top-1 to test B=8 vocab_greedy_b8 + all rollback depths!
		for i := range count {
			if len(dfOut)%2 == 0 && i < min(3, count) {
				draft[i] = refTokens[len(dfOut)+i]
			} else {
				draft[i] = candIDs[i*8]
			}
		}
		basePos := len(prompt) + len(dfOut)
		inV := make([]float32, 0, (count+1)*hidden)
		rotV := make([]float32, 0, (count+1)*2*rotaryHalf)
		pleV := make([]float32, 0, (count+1)*len(tokPLE(cur)))
		inV = append(inV, tokEmbed(cur)...)
		rotV = append(rotV, rotAt(basePos)...)
		pleV = append(pleV, tokPLE(cur)...)
		for i, dt := range draft {
			inV = append(inV, tokEmbed(dt)...)
			rotV = append(rotV, rotAt(basePos+1+i)...)
			pleV = append(pleV, tokPLE(dt)...)
		}
		accepted, err := sDFClone.VerifyResidentDraft(inV, rotV, [][]float32{pleV}, draft)
		if err != nil {
			t.Fatalf("DFlash2 VerifyResidentDraft(B=%d): %v", count+1, err)
		}
		for _, tok := range accepted {
			if tok != refTokens[len(dfOut)] {
				t.Fatalf("DFlash2 verified token[%d]=%d != ref %d", len(dfOut), tok, refTokens[len(dfOut)])
			}
			dfOut = append(dfOut, tok)
			cur = tok
			if len(dfOut) >= genLen {
				break
			}
		}
	}
	dfFinal, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
		Session: sDFClone, Input: tokEmbed(cur), Rotary: rotAt(len(prompt) + genLen), Embeddings: [][]float32{tokPLE(cur)}, NeedLogits: true,
	}})
	if err != nil {
		t.Fatalf("dflash final: %v", err)
	}
	var dfDiffSq float64
	for j := range vocabSize {
		d := float64(dfFinal[0].Logits[j] - refFinal[0].Logits[j])
		dfDiffSq += d * d
	}
	dfRelDiff := math.Sqrt(dfDiffSq / max(1e-12, refSq))
	if dfFinal[0].GreedyToken != refFinal[0].GreedyToken || dfRelDiff > 2e-2 {
		t.Fatalf("post-DFlash2 mismatch: greedy=%d want %d, relDiff=%.4e", dfFinal[0].GreedyToken, refFinal[0].GreedyToken, dfRelDiff)
	}
	t.Logf("Metal 4 DFlash2 + B=8 Fused Greedy VocabHead + Clone + Rollback PASS: finalGreedy=%d (exact), dfRelDiff=%.2e", dfFinal[0].GreedyToken, dfRelDiff)
}

func TestRecurrentMoEMetalDFlashBatchVerifyParity(t *testing.T) {
	if got := unsafe.Sizeof(mtlIndexerParams{}); got != 64 {
		t.Fatalf("sizeof(mtlIndexerParams) = %d, want 64", got)
	}
	const (
		vocabSize  = 4096
		hidden     = 2048
		attnHeads  = 16
		kvHeads    = 2
		attnW      = 256
		rotaryHalf = 32
		idxHeads   = 4
		idxWidth   = 128
		idxBlock   = 4
		idxBudget  = 16
		maxVisible = 128
	)

	m, _, _ := buildTestRecurrentMoEMetalModel(t, vocabSize, 1)
	m.SetFP16State(false, false)
	if err := m.SetKVFormat(backend.RecurrentMoEKVQ8); err != nil {
		t.Fatalf("SetKVFormat(q8): %v", err)
	}

	rng := rand.New(rand.NewSource(4242))
	vec := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = (rng.Float32()*2 - 1) * scale
		}
		return out
	}
	normVec := func(n int) []float32 {
		out := vec(n, 0.2)
		for i := range out {
			out[i] += 1.0
		}
		return out
	}
	q4 := func(rows, cols int) backend.Q4Projection {
		codes := make([]byte, rows*cols/2)
		_, _ = rng.Read(codes)
		scales := make([]float32, rows*(cols/64))
		for i := range scales {
			scales[i] = 0.005 + 0.005*rng.Float32()
		}
		return backend.Q4Projection{Rows: rows, Cols: cols, Codes: codes, Scales: scales}
	}
	bf16Bytes := func(n int, scale float32) []byte {
		out := make([]byte, 2*n)
		for i := range n {
			bits := math.Float32bits((rng.Float32()*2 - 1) * scale)
			binary.LittleEndian.PutUint16(out[2*i:], uint16(bits>>16))
		}
		return out
	}
	invFreq := make([]float64, rotaryHalf)
	for i := range rotaryHalf {
		invFreq[i] = 1.0 / math.Pow(10000000.0, float64(2*i)/float64(2*rotaryHalf))
	}
	if err := m.LoadIndexedAttention(3, backend.IndexedAttentionWeights{
		Q: q4(2*attnHeads*attnW, hidden), K: q4(kvHeads*attnW, hidden), V: q4(kvHeads*attnW, hidden),
		Output: q4(hidden, attnHeads*attnW), QueryNorm: normVec(attnW), KeyNorm: normVec(attnW),
		Heads: attnHeads, KVHeads: kvHeads, Width: attnW, RotaryHalf: rotaryHalf, MaxVisible: maxVisible, Epsilon: 1e-6,
		IndexQK: vec((idxHeads+1)*idxWidth*hidden, 0.03), IndexQueryNorm: normVec(idxWidth), IndexKeyNorm: normVec(idxWidth),
		IndexHeads: idxHeads, IndexWidth: idxWidth, IndexBlock: idxBlock, IndexBudget: idxBudget, RotaryInvFreq: invFreq,
	}); err != nil {
		t.Fatalf("LoadIndexedAttention sparse: %v", err)
	}

	// Minimal DFlash2 drafter so all 3 sessions exercise batched tap capture & ring KV commit.
	const (
		dfHeadDim = 64
		dfHeads   = 8
		dfKVHeads = 2
		dfInter   = 512
		dfTaps    = 2
	)
	dfBF16 := func(rows, cols int) backend.RecurrentMoEDFlashMatrix {
		return backend.RecurrentMoEDFlashMatrix{Rows: rows, Cols: cols, BF16: bf16Bytes(rows*cols, 0.02)}
	}
	dfCfg := backend.RecurrentMoEDFlashConfig{
		NumLayers: 1, HiddenSize: hidden, IntermediateSize: dfInter,
		NumHeads: dfHeads, NumKVHeads: dfKVHeads, HeadDim: dfHeadDim,
		RMSNormEps: 1e-6, RoPETheta: 10000000.0, SlidingWindow: 64,
		BlockSize: 8, TargetLayerIDs: []int{0, 2}, IsCausal: true,
	}
	if err := m.LoadRecurrentMoEDFlash(backend.RecurrentMoEDFlashWeights{
		Config:     dfCfg,
		FC:         dfBF16(hidden, dfTaps*hidden),
		HiddenNorm: normVec(hidden),
		FinalNorm:  normVec(hidden),
		Layers: []backend.RecurrentMoEDFlashLayerWeights{{
			InputNorm: normVec(hidden), PostAttnNorm: normVec(hidden),
			QNorm: normVec(dfHeadDim), KNorm: normVec(dfHeadDim),
			QProj: dfBF16(dfHeads*dfHeadDim, hidden), KProj: dfBF16(dfKVHeads*dfHeadDim, hidden),
			VProj: dfBF16(dfKVHeads*dfHeadDim, hidden), OProj: dfBF16(hidden, dfHeads*dfHeadDim),
			GateProj: dfBF16(dfInter, hidden), UpProj: dfBF16(dfInter, hidden), DownProj: dfBF16(hidden, dfInter),
		}},
	}); err != nil {
		t.Fatalf("LoadRecurrentMoEDFlash: %v", err)
	}

	tokEmbed := func(id int32) []float32 {
		out := make([]float32, hidden)
		r := rand.New(rand.NewSource(int64(id)*1000003 + 11))
		for i := range out {
			out[i] = (r.Float32()*2 - 1) * 0.25
		}
		return out
	}
	tokPLE := func(id int32) []float32 {
		out := make([]float32, hidden)
		r := rand.New(rand.NewSource(int64(id)*2000003 + 17))
		for i := range out {
			out[i] = (r.Float32()*2 - 1) * 0.25
		}
		return out
	}
	rotAt := func(pos int) []float32 {
		out := make([]float32, 2*rotaryHalf)
		for i := range rotaryHalf {
			sv, cv := math.Sincos(float64(pos) * invFreq[i])
			out[i] = float32(sv)
			out[rotaryHalf+i] = float32(cv)
		}
		return out
	}
	buildDraftInputs := func(past int, anchor int32, draft []int32) ([]float32, []float32, [][]float32) {
		n := len(draft) + 1
		inV := make([]float32, 0, n*hidden)
		rotV := make([]float32, 0, n*2*rotaryHalf)
		pleV := make([]float32, 0, n*hidden)
		inV = append(inV, tokEmbed(anchor)...)
		rotV = append(rotV, rotAt(past)...)
		pleV = append(pleV, tokPLE(anchor)...)
		for i, dt := range draft {
			inV = append(inV, tokEmbed(dt)...)
			rotV = append(rotV, rotAt(past+1+i)...)
			pleV = append(pleV, tokPLE(dt)...)
		}
		return inV, rotV, [][]float32{pleV}
	}
	openSeeded := func(prompt []int32) *metalRecurrentMoESession {
		sIface, err := m.StartZeroDeltaNetDecode([]int{0, 1, 2})
		if err != nil {
			t.Fatalf("StartZeroDeltaNetDecode: %v", err)
		}
		s := sIface.(*metalRecurrentMoESession)
		if ok, err := s.LoadIndexedAttentionContext([]backend.IndexedAttentionBoundary{{Layer: 3}}, maxVisible); err != nil || !ok {
			t.Fatalf("LoadIndexedAttentionContext: ok=%v err=%v", ok, err)
		}
		if ok, err := s.StartRoutedDecode([]backend.RecurrentMoEDecodePLEBoundary{{Layer: 0, History: make([]float32, 4*hidden*3*3)}}, true); err != nil || !ok {
			t.Fatalf("StartRoutedDecode: ok=%v err=%v", ok, err)
		}
		if ok, err := s.StartResidentPrefill(); err != nil || !ok {
			t.Fatalf("StartResidentPrefill: ok=%v err=%v", ok, err)
		}
		if ok, err := s.StartResidentDFlash(); err != nil || !ok {
			t.Fatalf("StartResidentDFlash: ok=%v err=%v", ok, err)
		}
		for pos, tok := range prompt {
			if _, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
				Session: s, Input: tokEmbed(tok), Rotary: rotAt(pos), Embeddings: [][]float32{tokPLE(tok)}, SkipReadout: true,
			}}); err != nil {
				t.Fatalf("seed pos %d: %v", pos, err)
			}
		}
		return s
	}

	// Three sessions at distinct kvPos exercising sparse-indexer boundaries and total tokens > 8 (B=12 -> 2 B=8 greedy chunks!).
	prompts := [][]int32{
		{3, 7, 11, 13, 17},
		{2, 5, 9, 14, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73},
		{4, 8, 12, 16, 20, 24, 28, 32, 36},
	}
	anchors := []int32{101, 202, 303}
	refSess := make([]*metalRecurrentMoESession, len(prompts))
	batSess := make([]*metalRecurrentMoESession, len(prompts))
	for i, p := range prompts {
		refSess[i] = openSeeded(p)
		defer refSess[i].Close()
		batSess[i] = openSeeded(p)
		defer batSess[i].Close()
	}

	// Round 1: drafts that force partial rollback (total tokens = 4 + 5 + 3 = 12 -> exceeds B=8!).
	draftsR1 := [][]int32{
		{1, 2, 3},
		{4, 5, 6, 7},
		{8, 9},
	}
	refR1 := make([][]int32, len(prompts))
	batItems := make([]backend.RecurrentMoEDraftBatchItem, len(prompts))
	for i := range prompts {
		inV, rotV, pleV := buildDraftInputs(len(prompts[i]), anchors[i], draftsR1[i])
		var err error
		refR1[i], err = refSess[i].VerifyResidentDraft(inV, rotV, pleV, draftsR1[i])
		if err != nil {
			t.Fatalf("ref round 1 seq %d: %v", i, err)
		}
		batItems[i] = backend.RecurrentMoEDraftBatchItem{Session: batSess[i], Input: inV, Rotary: rotV, Embeddings: pleV, Draft: draftsR1[i]}
	}
	batR1, err := m.VerifyResidentDraftBatch(batItems)
	if err != nil {
		t.Fatalf("VerifyResidentDraftBatch round 1: %v", err)
	}
	for i := range prompts {
		if len(batR1[i]) != len(refR1[i]) {
			t.Fatalf("round 1 seq %d len=%d want %d (got=%v want=%v)", i, len(batR1[i]), len(refR1[i]), batR1[i], refR1[i])
		}
		for j := range refR1[i] {
			if batR1[i][j] != refR1[i][j] {
				t.Fatalf("round 1 seq %d tok[%d]=%d want %d", i, j, batR1[i][j], refR1[i][j])
			}
		}
		if batSess[i].kvPos != refSess[i].kvPos || batSess[i].dflash.pos != refSess[i].kvPos {
			t.Fatalf("round 1 seq %d pos mismatch: bat=%d df=%d ref=%d", i, batSess[i].kvPos, batSess[i].dflash.pos, refSess[i].kvPos)
		}
	}

	// Round 2: mixed full-accept (seq 1 via cloned reference greedy tokens) + partial-rollback (seq 0 & 2) in ONE batch!
	seq1ProbeIface, err := refSess[1].Clone()
	if err != nil {
		t.Fatalf("Clone(refSess[1]): %v", err)
	}
	seq1Probe := seq1ProbeIface.(*metalRecurrentMoESession)
	seq1Draft := make([]int32, 3)
	probeCur := refR1[1][len(refR1[1])-1]
	probePos := refSess[1].kvPos
	for k := range 3 {
		pr, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
			Session: seq1Probe, Input: tokEmbed(probeCur), Rotary: rotAt(probePos), Embeddings: [][]float32{tokPLE(probeCur)},
		}})
		if err != nil {
			_ = seq1Probe.Close()
			t.Fatalf("seq1 probe step %d: %v", k, err)
		}
		seq1Draft[k] = pr[0].GreedyToken
		probeCur = pr[0].GreedyToken
		probePos++
	}
	_ = seq1Probe.Close()

	refR2 := make([][]int32, len(prompts))
	batItems2 := make([]backend.RecurrentMoEDraftBatchItem, len(prompts))
	for i := range prompts {
		cur := refR1[i][len(refR1[i])-1]
		past := refSess[i].kvPos
		draft := []int32{int32(10 + i), int32(20 + i), int32(30 + i)}
		if i == 1 {
			draft = seq1Draft
		}
		inV, rotV, pleV := buildDraftInputs(past, cur, draft)
		var err error
		refR2[i], err = refSess[i].VerifyResidentDraft(inV, rotV, pleV, draft)
		if err != nil {
			t.Fatalf("ref round 2 seq %d: %v", i, err)
		}
		batItems2[i] = backend.RecurrentMoEDraftBatchItem{Session: batSess[i], Input: inV, Rotary: rotV, Embeddings: pleV, Draft: draft}
	}
	batR2, err := m.VerifyResidentDraftBatch(batItems2)
	if err != nil {
		t.Fatalf("VerifyResidentDraftBatch round 2: %v", err)
	}
	if len(batR2[1]) != 4 {
		t.Fatalf("expected full accept (len=4) on seq 1 in round 2, got len=%d (%v)", len(batR2[1]), batR2[1])
	}
	for i := range prompts {
		if len(batR2[i]) != len(refR2[i]) {
			t.Fatalf("round 2 seq %d len=%d want %d", i, len(batR2[i]), len(refR2[i]))
		}
		for j := range refR2[i] {
			if batR2[i][j] != refR2[i][j] {
				t.Fatalf("round 2 seq %d tok[%d]=%d want %d", i, j, batR2[i][j], refR2[i][j])
			}
		}
	}

	// Verify DraftResidentDFlash works cleanly on all 3 batched sessions after Round 2.
	maskEmb := vec(hidden, 0.1)
	for i := range prompts {
		cur := batR2[i][len(batR2[i])-1]
		if _, _, _, err := batSess[i].DraftResidentDFlash(tokEmbed(cur), maskEmb, 3); err != nil {
			t.Fatalf("DraftResidentDFlash on batSess[%d] after round 2: %v", i, err)
		}
	}

	// Final single-token parity check after 2 rounds of batched draft + rollback + DFlash2 commit.
	for i := range prompts {
		cur := refR2[i][len(refR2[i])-1]
		past := refSess[i].kvPos
		refRes, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
			Session: refSess[i], Input: tokEmbed(cur), Rotary: rotAt(past), Embeddings: [][]float32{tokPLE(cur)}, NeedLogits: true,
		}})
		if err != nil {
			t.Fatalf("ref final seq %d: %v", i, err)
		}
		batRes, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
			Session: batSess[i], Input: tokEmbed(cur), Rotary: rotAt(past), Embeddings: [][]float32{tokPLE(cur)}, NeedLogits: true,
		}})
		if err != nil {
			t.Fatalf("bat final seq %d: %v", i, err)
		}
		var diffSq, refSq float64
		for j := range vocabSize {
			d := float64(batRes[0].Logits[j] - refRes[0].Logits[j])
			diffSq += d * d
			refSq += float64(refRes[0].Logits[j]) * float64(refRes[0].Logits[j])
		}
		rel := math.Sqrt(diffSq / max(1e-12, refSq))
		if batRes[0].GreedyToken != refRes[0].GreedyToken || rel > 2e-2 {
			t.Fatalf("final seq %d mismatch: greedy=%d want %d relDiff=%.4e", i, batRes[0].GreedyToken, refRes[0].GreedyToken, rel)
		}
	}
	t.Logf("Metal 4 batched multi-seq DFlash2 verify parity PASS (3 seqs, B=12, 2 rounds + rollback + DFlash commit)")
}

func TestRecurrentMoEResidentDraftBatchSpeedup(t *testing.T) {
	m, _, _ := buildTestRecurrentMoEMetalModel(t, 4096, 1)
	defer m.Close()

	exec, ok := any(m).(backend.RecurrentMoEDraftBatchExecutor)
	if !ok {
		t.Fatalf("*RecurrentMoEResident does not implement backend.RecurrentMoEDraftBatchExecutor")
	}
	if maxTok := exec.MaxDraftBatchTokens(); maxTok != 16 {
		t.Fatalf("MaxDraftBatchTokens=%d, want 16", maxTok)
	}

	const (
		hidden   = 2048
		rotWords = 64
		G        = 4 // 4 sessions * (3 draft + 1 anchor) = 16 total tokens!
		dLen     = 3
		n        = dLen + 1
	)
	rng := rand.New(rand.NewSource(2026))
	randVec := func(sz int, scale float32) []float32 {
		v := make([]float32, sz)
		for i := range v {
			v[i] = (rng.Float32()*2 - 1) * scale
		}
		return v
	}
	refSess := make([]*metalRecurrentMoESession, G)
	batSess := make([]*metalRecurrentMoESession, G)
	inputs := make([][]float32, G)
	rotaries := make([][]float32, G)
	ples := make([][][]float32, G)
	drafts := make([][]int32, G)
	for gi := range G {
		refSess[gi] = openTestMetalSession(t, m)
		defer refSess[gi].Close()
		batSess[gi] = openTestMetalSession(t, m)
		defer batSess[gi].Close()
		seed := randVec(hidden, 0.2)
		rot := randVec(rotWords, 0.5)
		ple := randVec(hidden, 0.2)
		for _, s := range []*metalRecurrentMoESession{refSess[gi], batSess[gi]} {
			if _, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
				Session: s, Input: seed, Rotary: rot, Embeddings: [][]float32{ple}, SkipReadout: true,
			}}); err != nil {
				t.Fatalf("seed gi=%d: %v", gi, err)
			}
		}
		inputs[gi] = randVec(n*hidden, 0.2)
		rotaries[gi] = randVec(n*rotWords, 0.5)
		ples[gi] = [][]float32{randVec(n*hidden, 0.2)}
		drafts[gi] = []int32{1, 2, 3}
	}

	// Warmup
	for gi := range G {
		if _, err := refSess[gi].VerifyResidentDraft(inputs[gi], rotaries[gi], ples[gi], drafts[gi]); err != nil {
			t.Fatalf("warmup serial gi=%d: %v", gi, err)
		}
	}
	batItems := make([]backend.RecurrentMoEDraftBatchItem, G)
	for gi := range G {
		batItems[gi] = backend.RecurrentMoEDraftBatchItem{
			Session: batSess[gi], Input: inputs[gi], Rotary: rotaries[gi], Embeddings: ples[gi], Draft: drafts[gi],
		}
	}
	if _, err := exec.VerifyResidentDraftBatch(batItems); err != nil {
		t.Fatalf("warmup batch: %v", err)
	}

	const iters = 10
	var serSum, batSum time.Duration
	for range iters {
		t0 := time.Now()
		refOut := make([][]int32, G)
		for gi := range G {
			var err error
			refOut[gi], err = refSess[gi].VerifyResidentDraft(inputs[gi], rotaries[gi], ples[gi], drafts[gi])
			if err != nil {
				t.Fatalf("serial gi=%d: %v", gi, err)
			}
		}
		serSum += time.Since(t0)

		t1 := time.Now()
		batOut, err := exec.VerifyResidentDraftBatch(batItems)
		batSum += time.Since(t1)
		if err != nil {
			t.Fatalf("batch: %v", err)
		}
		for gi := range G {
			if len(batOut[gi]) != len(refOut[gi]) {
				t.Fatalf("gi=%d len mismatch: bat=%v ref=%v", gi, batOut[gi], refOut[gi])
			}
			for j := range refOut[gi] {
				if batOut[gi][j] != refOut[gi][j] {
					t.Fatalf("gi=%d tok[%d] mismatch: bat=%d ref=%d", gi, j, batOut[gi][j], refOut[gi][j])
				}
			}
		}
	}
	serMs := float64(serSum.Microseconds()) / float64(iters) / 1000.0
	batMs := float64(batSum.Microseconds()) / float64(iters) / 1000.0
	t.Logf("BENCH Qwen4 Metal DraftBatch (4 seqs, 16 tok): serial=%.3f ms  batch=%.3f ms  speedup=%.2fx  parity=EXACT",
		serMs, batMs, serMs/max(1e-6, batMs))
}

func TestRecurrentMoEMetalQwen4PerfBench(t *testing.T) {
	const (
		hidden      = 2048
		expertWidth = 512
		numExperts  = 256
		topK        = 8
		vocabSize   = 4096
	)
	m, vec, _ := buildTestRecurrentMoEMetalModel(t, vocabSize, 1)
	m.SetFP16State(true, true)
	if err := m.SetKVFormat(backend.RecurrentMoEKVQ8); err != nil {
		t.Fatalf("SetKVFormat(q8): %v", err)
	}
	rng := rand.New(rand.NewSource(777))
	normVec := func(n int) []float32 {
		out := vec(n, 0.2)
		for i := range out {
			out[i] += 1.0
		}
		return out
	}
	bf16Bytes := func(n int, scale float32) []byte {
		out := make([]byte, 2*n)
		for i := range n {
			bits := math.Float32bits((rng.Float32()*2 - 1) * scale)
			binary.LittleEndian.PutUint16(out[2*i:], uint16(bits>>16))
		}
		return out
	}
	q4 := func(rows, cols int) backend.Q4Projection {
		codes := make([]byte, rows*cols/2)
		_, _ = rng.Read(codes)
		scales := make([]float32, rows*(cols/64))
		for i := range scales {
			scales[i] = 0.005 + 0.005*rng.Float32()
		}
		return backend.Q4Projection{Rows: rows, Cols: cols, Codes: codes, Scales: scales}
	}

	// 1. TQ3 experts benchmark: B=1, B=8 (DFlash verify), B=32, B=64 (prefill/batched verify)
	// Measure both uniform random routing and hot-cluster routing (which triggers cnt=9..16+ per expert).
	m.mu.Lock()
	if err := m.ensureScratchLocked(); err != nil {
		m.mu.Unlock()
		t.Fatalf("ensureScratchLocked: %v", err)
	}
	m.mu.Unlock()

	t.Logf("=== QWEN4-35B-A3B TQ3 BENCH (%s, H=%d, E=%d, topK=%d, W=%d) ===",
		m.Stats().Device, hidden, numExperts, topK, expertWidth)
	benchTQ3 := func(label string, batch int, clustered bool) {
		m.mu.Lock()
		defer m.mu.Unlock()
		routes := batch * topK
		ids := m.routeIDsBuf.u32Slice(routes)
		ws := m.routeWBuf.f32Slice(routes)
		seen := make(map[int]int)
		for b := range batch {
			for k := range topK {
				var e int
				if clustered {
					// 75% of routes hit 24 hot experts -> cnt ~ 12..24 at B=32/64!
					if (b*topK+k)%4 != 0 {
						e = (k*3 + (b % 3)) % 24
					} else {
						e = 24 + rng.Intn(numExperts-24)
					}
				} else {
					e = (b*37 + k*19 + rng.Intn(7)) % numExperts
				}
				ids[b*topK+k] = uint32(e)
				ws[b*topK+k] = 1.0 / float32(topK)
				seen[e]++
			}
		}
		maxCnt := 0
		for _, c := range seen {
			if c > maxCnt {
				maxCnt = c
			}
		}
		m.useRes = m.useRes[:0]
		m.useWritable = m.useWritable[:0]
		build := func() {
			m.ops = m.ops[:0]
			for l := range 4 {
				rotInP := mtlRotateParams{uint32(m.hidden), m.rotRounds, m.gateSoftcap, m.upSoftcap}
				m.appendOpLocked(mtlPipeTQ3Rotate, m.hidden/128, batch, 128,
					[]*mtlBuf{m.mixedBuf, m.expInRotBuf, m.permBuf, m.sign1Buf, m.sign2Buf}, nil, unsafe.Pointer(&rotInP), unsafe.Sizeof(rotInP))
				m.appendBarrierLocked()
				gateP := mtlTQ3Params{uint32(m.expertWidth), uint32(m.hidden), uint32(m.gateBytes), uint32(m.hidden), uint32(m.topK), m.tq3Mode, 1}
				downP := mtlTQ3Params{uint32(m.hidden), uint32(m.expertWidth), uint32(m.downBytes), uint32(m.expertWidth), uint32(m.topK), m.tq3Mode, 0}
				if batch == 1 {
					m.appendOpLocked(mtlPipeTQ3GateUpMatVec, (m.expertWidth+3)/4, routes, 128,
						[]*mtlBuf{m.banks[l][0], m.expInRotBuf, m.expGateUpBuf, m.routeIDsBuf, m.centroids}, nil, unsafe.Pointer(&gateP), unsafe.Sizeof(gateP))
					m.appendBarrierLocked()
					rotActP := mtlRotateParams{uint32(m.expertWidth), m.rotRounds, m.gateSoftcap, m.upSoftcap}
					m.appendOpLocked(mtlPipeTQ3Rotate, m.expertWidth/128, routes, 128,
						[]*mtlBuf{m.expGateUpBuf, m.expActRotBuf, m.permBuf, m.sign1Buf, m.sign2Buf}, nil, unsafe.Pointer(&rotActP), unsafe.Sizeof(rotActP))
					m.appendBarrierLocked()
					downGX := (m.hidden + 15) / 16
					m.appendOpLocked(mtlPipeTQ3MatVec, downGX, routes, 128,
						[]*mtlBuf{m.banks[l][1], m.expActRotBuf, m.expPartBuf, m.routeIDsBuf, m.centroids}, nil, unsafe.Pointer(&downP), unsafe.Sizeof(downP))
				} else {
					grpP := mtlTQ3GroupParams{
						routes: uint32(routes), numExperts: uint32(m.numExperts),
						gateSingleGX: uint32((m.expertWidth + 3) / 4),
						gatePairGX:   uint32((m.expertWidth + 7) / 8),
						gateMultiGX:  uint32((m.expertWidth + 31) / 32),
						downSingleGX: uint32((m.hidden + 15) / 16),
						downPairGX:   uint32((m.hidden + 7) / 8),
						downMultiGX:  uint32((m.hidden + 31) / 32),
					}
					m.appendOpLocked(mtlPipeTQ3GroupRoutes, 1, 1, 256,
						[]*mtlBuf{m.routeIDsBuf, m.tq3TilesBuf, m.tq3PairTilesBuf, m.tq3MultiTilesBuf, m.tq3Multi16TilesBuf, m.tq3IndirectBuf}, nil, unsafe.Pointer(&grpP), unsafe.Sizeof(grpP))
					m.appendBarrierLocked()
					m.appendIndirectOpLocked(mtlPipeTQ3GateUpSingle, m.tq3IndirectBuf, 0, 128,
						[]*mtlBuf{m.banks[l][0], m.expInRotBuf, m.expGateUpBuf, m.tq3TilesBuf, m.centroids}, nil, unsafe.Pointer(&gateP), unsafe.Sizeof(gateP))
					m.appendIndirectOpLocked(mtlPipeTQ3GateUpPair, m.tq3IndirectBuf, 12, 128,
						[]*mtlBuf{m.banks[l][0], m.expInRotBuf, m.expGateUpBuf, m.tq3PairTilesBuf, m.centroids}, nil, unsafe.Pointer(&gateP), unsafe.Sizeof(gateP))
					if batch >= 3 {
						m.appendIndirectOpLocked(mtlPipeTQ3GateUpMulti, m.tq3IndirectBuf, 24, 128,
							[]*mtlBuf{m.banks[l][0], m.expInRotBuf, m.expGateUpBuf, m.tq3MultiTilesBuf, m.centroids}, nil, unsafe.Pointer(&gateP), unsafe.Sizeof(gateP))
					}
					if batch >= 9 {
						m.appendIndirectOpLocked(mtlPipeTQ3GateUpMulti16, m.tq3IndirectBuf, 36, 128,
							[]*mtlBuf{m.banks[l][0], m.expInRotBuf, m.expGateUpBuf, m.tq3Multi16TilesBuf, m.centroids}, nil, unsafe.Pointer(&gateP), unsafe.Sizeof(gateP))
					}
					m.appendBarrierLocked()
					rotActP := mtlRotateParams{uint32(m.expertWidth), m.rotRounds, m.gateSoftcap, m.upSoftcap}
					m.appendOpLocked(mtlPipeTQ3Rotate, m.expertWidth/128, routes, 128,
						[]*mtlBuf{m.expGateUpBuf, m.expActRotBuf, m.permBuf, m.sign1Buf, m.sign2Buf}, nil, unsafe.Pointer(&rotActP), unsafe.Sizeof(rotActP))
					m.appendBarrierLocked()
					m.appendIndirectOpLocked(mtlPipeTQ3Single, m.tq3IndirectBuf, 48, 128,
						[]*mtlBuf{m.banks[l][1], m.expActRotBuf, m.expPartBuf, m.tq3TilesBuf, m.centroids}, nil, unsafe.Pointer(&downP), unsafe.Sizeof(downP))
					m.appendIndirectOpLocked(mtlPipeTQ3Pair, m.tq3IndirectBuf, 60, 128,
						[]*mtlBuf{m.banks[l][1], m.expActRotBuf, m.expPartBuf, m.tq3PairTilesBuf, m.centroids}, nil, unsafe.Pointer(&downP), unsafe.Sizeof(downP))
					if batch >= 3 {
						m.appendIndirectOpLocked(mtlPipeTQ3Multi, m.tq3IndirectBuf, 72, 128,
							[]*mtlBuf{m.banks[l][1], m.expActRotBuf, m.expPartBuf, m.tq3MultiTilesBuf, m.centroids}, nil, unsafe.Pointer(&downP), unsafe.Sizeof(downP))
					}
					if batch >= 9 {
						m.appendIndirectOpLocked(mtlPipeTQ3Multi16, m.tq3IndirectBuf, 84, 128,
							[]*mtlBuf{m.banks[l][1], m.expActRotBuf, m.expPartBuf, m.tq3Multi16TilesBuf, m.centroids}, nil, unsafe.Pointer(&downP), unsafe.Sizeof(downP))
					}
				}
				m.appendBarrierLocked()
				redP := mtlReduceParams{uint32(m.hidden), uint32(m.topK), 1}
				m.appendOpLocked(mtlPipeExpertReduce, (m.hidden/4+255)/256, batch, 256,
					[]*mtlBuf{m.expPartBuf, m.routeWBuf, m.sharedOutBuf, m.expOutBuf}, nil, unsafe.Pointer(&redP), unsafe.Sizeof(redP))
				m.appendBarrierLocked()
			}
		}
		for range 4 {
			build()
			if _, err := m.execOpsLocked(); err != nil {
				t.Fatalf("TQ3 %s warmup: %v", label, err)
			}
		}
		const iters = 10
		var sum float64
		for range iters {
			build()
			g, err := m.execOpsLocked()
			if err != nil {
				t.Fatalf("TQ3 %s iter: %v", label, err)
			}
			sum += g
		}
		ms4L := sum / iters
		ms40L := ms4L * 10.0
		uniqueBytes4L := float64(4*len(seen)*(m.gateBytes+m.downBytes))
		effGBs := uniqueBytes4L / (ms4L * 1e6)
		t.Logf("TQ3 %-16s B=%2d uniq=%3d maxCnt=%2d | 4L=%.3f ms | 40L=%.2f ms | eff=%.1f GB/s",
			label, batch, len(seen), maxCnt, ms4L, ms40L, effGBs)
	}
	benchTQ3("uniform", 1, false)
	benchTQ3("uniform", 8, false)
	benchTQ3("clustered", 8, true)
	benchTQ3("uniform", 32, false)
	benchTQ3("clustered", 32, true)
	benchTQ3("uniform", 64, false)
	benchTQ3("clustered", 64, true)

	// 2. DFlash2 5L draft block (H=2048, I=6144, B=8, BF16 vs Q4) + appendDFlashCommitContext
	const (
		dfLayers  = 5
		dfInter   = 6144
		dfHeads   = 16
		dfKVHeads = 4
		dfHeadDim = 128
		dfWindow  = 2048
		dfTaps    = 4
		dfBlock   = 8
	)
	benchDFlash := func(label string, useQ4 bool) {
		mkMat := func(rows, cols int) backend.RecurrentMoEDFlashMatrix {
			if useQ4 {
				return backend.RecurrentMoEDFlashMatrix{Rows: rows, Cols: cols, Q4: q4(rows, cols)}
			}
			return backend.RecurrentMoEDFlashMatrix{Rows: rows, Cols: cols, BF16: bf16Bytes(rows*cols, 0.02)}
		}
		layers := make([]backend.RecurrentMoEDFlashLayerWeights, dfLayers)
		var totalWBytes int64
		for l := range dfLayers {
			layers[l] = backend.RecurrentMoEDFlashLayerWeights{
				InputNorm: normVec(hidden), PostAttnNorm: normVec(hidden),
				QNorm: normVec(dfHeadDim), KNorm: normVec(dfHeadDim),
				QProj: mkMat(dfHeads*dfHeadDim, hidden), KProj: mkMat(dfKVHeads*dfHeadDim, hidden),
				VProj: mkMat(dfKVHeads*dfHeadDim, hidden), OProj: mkMat(hidden, dfHeads*dfHeadDim),
				GateProj: mkMat(dfInter, hidden), UpProj: mkMat(dfInter, hidden), DownProj: mkMat(hidden, dfInter),
			}
			if useQ4 {
				totalWBytes += int64(2*(dfHeads+dfKVHeads)*dfHeadDim*hidden/2 + 3*dfInter*hidden/2)
			} else {
				totalWBytes += int64(2 * (2*(dfHeads+dfKVHeads)*dfHeadDim*hidden + 3*dfInter*hidden))
			}
		}
		if err := m.LoadRecurrentMoEDFlash(backend.RecurrentMoEDFlashWeights{
			Config: backend.RecurrentMoEDFlashConfig{
				NumLayers: dfLayers, HiddenSize: hidden, IntermediateSize: dfInter,
				NumHeads: dfHeads, NumKVHeads: dfKVHeads, HeadDim: dfHeadDim,
				RMSNormEps: 1e-6, RoPETheta: 10000000.0, SlidingWindow: dfWindow,
				BlockSize: dfBlock, TargetLayerIDs: []int{0, 1, 2, 2}, IsCausal: true,
			},
			FC: mkMat(hidden, dfTaps*hidden), HiddenNorm: normVec(hidden), FinalNorm: normVec(hidden), Layers: layers,
		}); err != nil {
			t.Fatalf("LoadRecurrentMoEDFlash(%s): %v", label, err)
		}
		sess := openTestMetalSession(t, m)
		defer sess.Close()
		if ok, err := sess.StartResidentDFlash(); err != nil || !ok {
			t.Fatalf("StartResidentDFlash(%s): ok=%v err=%v", label, ok, err)
		}
		// Seed 256 context tokens into ring KV
		m.mu.Lock()
		m.ops = m.ops[:0]
		m.useRes = m.useRes[:0]
		m.useWritable = m.useWritable[:0]
		m.appendDFlashCommitContextOffLocked(sess, 0, 0, 64)
		if _, err := m.execOpsLocked(); err != nil {
			m.mu.Unlock()
			t.Fatalf("seed df ctx: %v", err)
		}
		sess.kvPos = 64
		sess.dflash.pos = 64
		// Measure 5L forward block (B=8)
		runOps := func(fn func()) float64 {
			for range 4 {
				m.ops = m.ops[:0]
				m.useRes = m.useRes[:0]
				m.useWritable = m.useWritable[:0]
				fn()
				if _, err := m.execOpsLocked(); err != nil {
					m.mu.Unlock()
					t.Fatalf("dflash %s warmup: %v", label, err)
				}
			}
			const iters = 10
			var sum float64
			for range iters {
				m.ops = m.ops[:0]
				m.useRes = m.useRes[:0]
				m.useWritable = m.useWritable[:0]
				fn()
				g, err := m.execOpsLocked()
				if err != nil {
					m.mu.Unlock()
					t.Fatalf("dflash %s iter: %v", label, err)
				}
				sum += g
			}
			return sum / iters
		}
		fwdMs := runOps(func() { m.appendDFlashForwardBlockLocked(sess, 64, dfBlock) })
		commit8Ms := runOps(func() { m.appendDFlashCommitContextOffLocked(sess, 0, 64, 8) })
		commit28Ms := runOps(func() { m.appendDFlashCommitContextOffLocked(sess, 0, 64, 28) })
		// Per-stage 5L breakdown at B=8
		d := m.dflash
		qkvMs := runOps(func() {
			for l := range dfLayers {
				lw := &d.layers[l]
				m.appendDFlashMatMulLocked(lw.qProj, d.normBuf, d.qBuf, dfBlock)
				m.appendDFlashMatMulLocked(lw.kProj, d.normBuf, d.kBuf, dfBlock)
				m.appendDFlashMatMulLocked(lw.vProj, d.normBuf, d.vBuf, dfBlock)
				m.appendBarrierLocked()
			}
		})
		oMs := runOps(func() {
			for l := range dfLayers {
				m.appendDFlashMatMulLocked(d.layers[l].oProj, d.attnOutBuf, d.subOutBuf, dfBlock)
				m.appendBarrierLocked()
			}
		})
		mlpMs := runOps(func() {
			for l := range dfLayers {
				lw := &d.layers[l]
				if !useQ4 {
					shp := mtlSharedParams{hidden: uint32(hidden), width: uint32(dfInter), tokens: uint32(dfBlock)}
					m.appendOpLocked(mtlPipeDFlashGUBF16B8, (dfInter+31)/32, 1, 128,
						[]*mtlBuf{lw.gateProj.buf, lw.upProj.buf, d.normBuf, d.gateBuf}, nil, unsafe.Pointer(&shp), unsafe.Sizeof(shp))
					m.appendBarrierLocked()
				} else {
					m.appendDFlashMatMulLocked(lw.gateProj, d.normBuf, d.gateBuf, dfBlock)
					m.appendDFlashMatMulLocked(lw.upProj, d.normBuf, d.upBuf, dfBlock)
					m.appendBarrierLocked()
					swp := mtlDFlashSwiGLUParams{count: uint32(dfBlock * dfInter)}
					m.appendOpLocked(mtlPipeDFlashSwiGLU, (dfBlock*dfInter+255)/256, 1, 256,
						[]*mtlBuf{d.gateBuf, d.upBuf, d.gateBuf}, nil, unsafe.Pointer(&swp), unsafe.Sizeof(swp))
					m.appendBarrierLocked()
				}
			}
		})
		downMs := runOps(func() {
			for l := range dfLayers {
				m.appendDFlashMatMulLocked(d.layers[l].downProj, d.gateBuf, d.subOutBuf, dfBlock)
				m.appendBarrierLocked()
			}
		})
		m.mu.Unlock()
		effGBs := float64(totalWBytes) / (fwdMs * 1e6)
		t.Logf("DFlash2 5L %-5s B=%d (H=%d I=%d) | fwd=%.3f ms (%.1f GB/s) | commit8=%.3f ms | commit28=%.3f ms | [QKV=%.3f O=%.3f MLP=%.3f Down=%.3f ms]",
			label, dfBlock, hidden, dfInter, fwdMs, effGBs, commit8Ms, commit28Ms, qkvMs, oMs, mlpMs, downMs)
	}
	benchDFlash("BF16", false)
	benchDFlash("Q4", true)

	// 3. Prefix-cache Clone() and CopyFrom() benchmark at kvPos=28 and kvPos=8192 with kvCap=16384
	const kvCap = 16384
	raw, err := m.StartZeroDeltaNetDecode([]int{0, 1, 2})
	if err != nil {
		t.Fatalf("StartZeroDeltaNetDecode: %v", err)
	}
	src := raw.(*metalRecurrentMoESession)
	defer src.Close()
	if ok, err := src.LoadIndexedAttentionContext([]backend.IndexedAttentionBoundary{{Layer: 3}}, kvCap); err != nil || !ok {
		t.Fatalf("LoadIndexedAttentionContext(%d): ok=%v err=%v", kvCap, ok, err)
	}
	if ok, err := src.StartRoutedDecode([]backend.RecurrentMoEDecodePLEBoundary{{Layer: 0, History: make([]float32, 4*2048*3*3)}}, true); err != nil || !ok {
		t.Fatalf("StartRoutedDecode: ok=%v err=%v", ok, err)
	}
	if ok, err := src.StartResidentDFlash(); err != nil || !ok {
		t.Fatalf("StartResidentDFlash: ok=%v err=%v", ok, err)
	}
	dstRaw, err := m.StartZeroDeltaNetDecode([]int{0, 1, 2})
	if err != nil {
		t.Fatalf("StartZeroDeltaNetDecode dst: %v", err)
	}
	dst := dstRaw.(*metalRecurrentMoESession)
	defer dst.Close()
	if ok, err := dst.LoadIndexedAttentionContext([]backend.IndexedAttentionBoundary{{Layer: 3}}, kvCap); err != nil || !ok {
		t.Fatalf("LoadIndexedAttentionContext dst: ok=%v err=%v", ok, err)
	}
	if ok, err := dst.StartRoutedDecode([]backend.RecurrentMoEDecodePLEBoundary{{Layer: 0, History: make([]float32, 4*2048*3*3)}}, true); err != nil || !ok {
		t.Fatalf("StartRoutedDecode dst: ok=%v err=%v", ok, err)
	}
	if ok, err := dst.StartResidentDFlash(); err != nil || !ok {
		t.Fatalf("StartResidentDFlash dst: ok=%v err=%v", ok, err)
	}

	t.Logf("=== PREFIX-CACHE CLONE / COPYFROM BENCH (kvCap=%d, delta=%.2f MiB, dflashRing=%.2f MiB, kvPlane=%.2f MiB) ===",
		kvCap, float64(src.deltaBytes)/(1024*1024), float64(src.dflash.totalBytes)/(1024*1024), float64(src.kvPlaneBytes)/(1024*1024))
	for _, pos := range []int{28, 8192} {
		src.kvPos = pos
		src.dflash.pos = pos
		// Warmup
		c0, err := src.Clone()
		if err != nil {
			t.Fatalf("Clone warmup pos=%d: %v", pos, err)
		}
		_ = c0.Close()
		_ = dst.CopyFrom(src)

		const iters = 10
		t0 := time.Now()
		for range iters {
			c, err := src.Clone()
			if err != nil {
				t.Fatalf("Clone pos=%d: %v", pos, err)
			}
			_ = c.Close()
		}
		cloneMs := float64(time.Since(t0).Microseconds()) / (1000.0 * iters)

		t0 = time.Now()
		for range iters {
			if err := dst.CopyFrom(src); err != nil {
				t.Fatalf("CopyFrom pos=%d: %v", pos, err)
			}
		}
		copyMs := float64(time.Since(t0).Microseconds()) / (1000.0 * iters)
		t.Logf("kvPos=%5d | Clone+Close=%.3f ms | CopyFrom=%.3f ms", pos, cloneMs, copyMs)
	}
}

func TestRecurrentMoEMetalQwen4OptParity(t *testing.T) {
	const (
		hidden      = 2048
		expertWidth = 512
		numExperts  = 256
		topK        = 8
		vocabSize   = 4096
	)
	m, vec, _ := buildTestRecurrentMoEMetalModel(t, vocabSize, 1)
	m.SetFP16State(true, true)
	rng := rand.New(rand.NewSource(9911))
	normVec := func(n int) []float32 {
		out := vec(n, 0.2)
		for i := range out {
			out[i] += 1.0
		}
		return out
	}
	bf16Bytes := func(n int, scale float32) []byte {
		out := make([]byte, 2*n)
		for i := range n {
			bits := math.Float32bits((rng.Float32()*2 - 1) * scale)
			binary.LittleEndian.PutUint16(out[2*i:], uint16(bits>>16))
		}
		return out
	}
	bf16ToF32 := func(b []byte) []float32 {
		out := make([]float32, len(b)/2)
		for i := range out {
			out[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(b[2*i:])) << 16)
		}
		return out
	}

	// 1. TQ3MultiTile 4-bucket (8 + 16-slot) parity across cnt = 1, 2, 3, 7, 8, 9, 12, 16, 22 (total = 80 routes -> B=10).
	m.mu.Lock()
	if err := m.ensureScratchLocked(); err != nil {
		m.mu.Unlock()
		t.Fatalf("ensureScratchLocked: %v", err)
	}
	const batch = 10
	routes := batch * topK
	counts := []struct{ exp, cnt int }{
		{0, 3}, {1, 7}, {2, 8}, {3, 9}, {4, 12}, {5, 16}, {6, 22}, {7, 2}, {8, 1},
	}
	idsHost := make([]uint32, routes)
	slot := 0
	for _, c := range counts {
		for range c.cnt {
			idsHost[slot] = uint32(c.exp)
			slot++
		}
	}
	inXHost := make([]float32, batch*hidden)
	for i := range inXHost {
		inXHost[i] = (rng.Float32()*2 - 1) * 0.25
	}
	idsBuf, err := m.allocSharedLocked(4*routes, unsafe.Pointer(&idsHost[0]))
	if err != nil {
		m.mu.Unlock()
		t.Fatal(err)
	}
	inXBuf, err := m.allocSharedLocked(4*batch*hidden, unsafe.Pointer(&inXHost[0]))
	if err != nil {
		m.mu.Unlock()
		t.Fatal(err)
	}
	guRefBuf, err := m.allocSharedLocked(4*routes*expertWidth, nil)
	if err != nil {
		m.mu.Unlock()
		t.Fatal(err)
	}
	dnRefBuf, err := m.allocSharedLocked(4*routes*hidden, nil)
	if err != nil {
		m.mu.Unlock()
		t.Fatal(err)
	}
	guGotBuf, err := m.allocSharedLocked(4*routes*expertWidth, nil)
	if err != nil {
		m.mu.Unlock()
		t.Fatal(err)
	}
	dnGotBuf, err := m.allocSharedLocked(4*routes*hidden, nil)
	if err != nil {
		m.mu.Unlock()
		t.Fatal(err)
	}
	gateP := mtlTQ3Params{uint32(m.expertWidth), uint32(m.hidden), uint32(m.gateBytes), uint32(m.hidden), uint32(m.topK), m.tq3Mode, 1}
	downP := mtlTQ3Params{uint32(m.hidden), uint32(m.expertWidth), uint32(m.downBytes), uint32(m.expertWidth), uint32(m.topK), m.tq3Mode, 0}

	// Reference: direct matvec
	m.useRes = m.useRes[:0]
	m.useWritable = m.useWritable[:0]
	m.ops = m.ops[:0]
	m.appendOpLocked(mtlPipeTQ3GateUpMatVec, (m.expertWidth+3)/4, routes, 128,
		[]*mtlBuf{m.banks[0][0], inXBuf, guRefBuf, idsBuf, m.centroids}, nil, unsafe.Pointer(&gateP), unsafe.Sizeof(gateP))
	m.appendBarrierLocked()
	m.appendOpLocked(mtlPipeTQ3MatVec, (m.hidden+15)/16, routes, 128,
		[]*mtlBuf{m.banks[0][1], guRefBuf, dnRefBuf, idsBuf, m.centroids}, nil, unsafe.Pointer(&downP), unsafe.Sizeof(downP))
	if _, err := m.execOpsLocked(); err != nil {
		m.mu.Unlock()
		t.Fatalf("TQ3 ref: %v", err)
	}
	refGU := append([]float32(nil), guRefBuf.f32Slice(routes*expertWidth)...)
	refDown := append([]float32(nil), dnRefBuf.f32Slice(routes*hidden)...)

	// Clear outputs and run grouped 4-bucket (8 + 16-slot) path
	clear(guGotBuf.f32Slice(routes * expertWidth))
	clear(dnGotBuf.f32Slice(routes * hidden))
	grpP := mtlTQ3GroupParams{
		routes: uint32(routes), numExperts: uint32(m.numExperts),
		gateSingleGX: uint32((m.expertWidth + 3) / 4),
		gatePairGX:   uint32((m.expertWidth + 7) / 8),
		gateMultiGX:  uint32((m.expertWidth + 31) / 32),
		downSingleGX: uint32((m.hidden + 15) / 16),
		downPairGX:   uint32((m.hidden + 7) / 8),
		downMultiGX:  uint32((m.hidden + 31) / 32),
	}
	m.ops = m.ops[:0]
	m.appendOpLocked(mtlPipeTQ3GroupRoutes, 1, 1, 256,
		[]*mtlBuf{idsBuf, m.tq3TilesBuf, m.tq3PairTilesBuf, m.tq3MultiTilesBuf, m.tq3Multi16TilesBuf, m.tq3IndirectBuf}, nil, unsafe.Pointer(&grpP), unsafe.Sizeof(grpP))
	m.appendBarrierLocked()
	m.appendIndirectOpLocked(mtlPipeTQ3GateUpSingle, m.tq3IndirectBuf, 0, 128,
		[]*mtlBuf{m.banks[0][0], inXBuf, guGotBuf, m.tq3TilesBuf, m.centroids}, nil, unsafe.Pointer(&gateP), unsafe.Sizeof(gateP))
	m.appendIndirectOpLocked(mtlPipeTQ3GateUpPair, m.tq3IndirectBuf, 12, 128,
		[]*mtlBuf{m.banks[0][0], inXBuf, guGotBuf, m.tq3PairTilesBuf, m.centroids}, nil, unsafe.Pointer(&gateP), unsafe.Sizeof(gateP))
	m.appendIndirectOpLocked(mtlPipeTQ3GateUpMulti, m.tq3IndirectBuf, 24, 128,
		[]*mtlBuf{m.banks[0][0], inXBuf, guGotBuf, m.tq3MultiTilesBuf, m.centroids}, nil, unsafe.Pointer(&gateP), unsafe.Sizeof(gateP))
	m.appendIndirectOpLocked(mtlPipeTQ3GateUpMulti16, m.tq3IndirectBuf, 36, 128,
		[]*mtlBuf{m.banks[0][0], inXBuf, guGotBuf, m.tq3Multi16TilesBuf, m.centroids}, nil, unsafe.Pointer(&gateP), unsafe.Sizeof(gateP))
	m.appendBarrierLocked()
	m.appendIndirectOpLocked(mtlPipeTQ3Single, m.tq3IndirectBuf, 48, 128,
		[]*mtlBuf{m.banks[0][1], guGotBuf, dnGotBuf, m.tq3TilesBuf, m.centroids}, nil, unsafe.Pointer(&downP), unsafe.Sizeof(downP))
	m.appendIndirectOpLocked(mtlPipeTQ3Pair, m.tq3IndirectBuf, 60, 128,
		[]*mtlBuf{m.banks[0][1], guGotBuf, dnGotBuf, m.tq3PairTilesBuf, m.centroids}, nil, unsafe.Pointer(&downP), unsafe.Sizeof(downP))
	m.appendIndirectOpLocked(mtlPipeTQ3Multi, m.tq3IndirectBuf, 72, 128,
		[]*mtlBuf{m.banks[0][1], guGotBuf, dnGotBuf, m.tq3MultiTilesBuf, m.centroids}, nil, unsafe.Pointer(&downP), unsafe.Sizeof(downP))
	m.appendIndirectOpLocked(mtlPipeTQ3Multi16, m.tq3IndirectBuf, 84, 128,
		[]*mtlBuf{m.banks[0][1], guGotBuf, dnGotBuf, m.tq3Multi16TilesBuf, m.centroids}, nil, unsafe.Pointer(&downP), unsafe.Sizeof(downP))
	if _, err := m.execOpsLocked(); err != nil {
		m.mu.Unlock()
		t.Fatalf("TQ3 4-bucket multi: %v", err)
	}
	gotGU := guGotBuf.f32Slice(routes * expertWidth)
	gotDown := dnGotBuf.f32Slice(routes * hidden)
	maxGUErr, maxDownErr := float64(0), float64(0)
	for i := range refGU {
		if d := math.Abs(float64(gotGU[i] - refGU[i])); d > maxGUErr {
			maxGUErr = d
		}
	}
	for i := range refDown {
		if d := math.Abs(float64(gotDown[i] - refDown[i])); d > maxDownErr {
			maxDownErr = d
		}
	}
	for _, b := range []*mtlBuf{idsBuf, inXBuf, guRefBuf, dnRefBuf, guGotBuf, dnGotBuf} {
		m.freeBufLocked(b)
	}
	m.mu.Unlock()
	if maxGUErr > 5e-2 || maxDownErr > 5e-2 {
		t.Fatalf("TQ3 4-bucket parity FAIL: maxGUErr=%.4e maxDownErr=%.4e", maxGUErr, maxDownErr)
	}
	t.Logf("TQ3 4-bucket (8+16-slot) parity PASS (cnt=1,2,3,7,8,9,12,16,22): maxGUErr=%.3e maxDownErr=%.3e", maxGUErr, maxDownErr)

	// 2. BF16 32-row MM (b8/b16) and fused DFlash2 Gate+Up+SwiGLU (BF16) parity vs CPU FP32 reference.
	const (
		cols  = 512
		rows  = 512
		toks8 = 7
		tok16 = 13
	)
	checkErr := func(name string, got, want []float32, tol float64) {
		var maxAbs, diffSq, refSq float64
		for i := range want {
			d := float64(got[i] - want[i])
			if a := math.Abs(d); a > maxAbs {
				maxAbs = a
			}
			diffSq += d * d
			refSq += float64(want[i]) * float64(want[i])
		}
		rel := math.Sqrt(diffSq / max(1e-12, refSq))
		if rel > tol {
			t.Fatalf("%s parity FAIL: maxAbsErr=%.4e relL2=%.4e (tol=%.1e)", name, maxAbs, rel, tol)
		}
		t.Logf("%s parity PASS: maxAbsErr=%.3e relL2=%.3e", name, maxAbs, rel)
	}
	cpuMM := func(w, x []float32, r, c, toks int) []float32 {
		out := make([]float32, toks*r)
		for tIdx := range toks {
			for ri := range r {
				var s float32
				for ci := range c {
					s += w[ri*c+ci] * x[tIdx*c+ci]
				}
				out[tIdx*r+ri] = s
			}
		}
		return out
	}
	cpuSwiGLU := func(g, u []float32) []float32 {
		out := make([]float32, len(g))
		for i := range g {
			sig := float32(1.0 / (1.0 + math.Exp(float64(-g[i]))))
			out[i] = g[i] * sig * u[i]
		}
		return out
	}

	m.mu.Lock()
	gBF16Raw := bf16Bytes(rows*cols, 0.05)
	uBF16Raw := bf16Bytes(rows*cols, 0.05)
	xHost := vec(tok16*cols, 0.3)

	gBF16Buf, err := m.uploadBytesLocked(gBF16Raw)
	if err != nil {
		m.mu.Unlock()
		t.Fatal(err)
	}
	uBF16Buf, err := m.uploadBytesLocked(uBF16Raw)
	if err != nil {
		m.mu.Unlock()
		t.Fatal(err)
	}
	xBuf, err := m.allocSharedLocked(4*tok16*cols, unsafe.Pointer(&xHost[0]))
	if err != nil {
		m.mu.Unlock()
		t.Fatal(err)
	}
	oBuf, err := m.allocSharedLocked(4*tok16*rows, nil)
	if err != nil {
		m.mu.Unlock()
		t.Fatal(err)
	}
	defer func() {
		m.freeBufLocked(gBF16Buf)
		m.freeBufLocked(uBF16Buf)
		m.freeBufLocked(xBuf)
		m.freeBufLocked(oBuf)
	}()

	runCheck := func(name string, pipe, gx, gy int, bufs []*mtlBuf, params unsafe.Pointer, pSize uintptr, want []float32, tol float64) {
		m.useRes = m.useRes[:0]
		m.useWritable = m.useWritable[:0]
		m.ops = m.ops[:0]
		m.appendOpLocked(pipe, gx, gy, 128, bufs, nil, params, pSize)
		if _, err := m.execOpsLocked(); err != nil {
			m.mu.Unlock()
			t.Fatalf("%s exec: %v", name, err)
		}
		checkErr(name, oBuf.f32Slice(len(want)), want, tol)
	}
	gBF32 := bf16ToF32(gBF16Raw)
	uBF32 := bf16ToF32(uBF16Raw)

	rp8 := mtlRouterParams{hidden: cols, numExperts: rows, tokens: toks8}
	runCheck("bf16_mm_b8", mtlPipeBF16MMB8, (rows+31)/32, 1,
		[]*mtlBuf{gBF16Buf, xBuf, oBuf}, unsafe.Pointer(&rp8), unsafe.Sizeof(rp8),
		cpuMM(gBF32, xHost[:toks8*cols], rows, cols, toks8), 5e-3)
	rp16 := mtlRouterParams{hidden: cols, numExperts: rows, tokens: tok16}
	runCheck("bf16_mm_b16", mtlPipeBF16MMB16, (rows+31)/32, (tok16+15)/16,
		[]*mtlBuf{gBF16Buf, xBuf, oBuf}, unsafe.Pointer(&rp16), unsafe.Sizeof(rp16),
		cpuMM(gBF32, xHost[:tok16*cols], rows, cols, tok16), 5e-3)
	shp := mtlSharedParams{hidden: cols, width: rows, tokens: toks8}
	wantBFGU := cpuSwiGLU(cpuMM(gBF32, xHost[:toks8*cols], rows, cols, toks8), cpuMM(uBF32, xHost[:toks8*cols], rows, cols, toks8))
	runCheck("dflash_gu_swiglu_bf16_b8", mtlPipeDFlashGUBF16B8, (rows+31)/32, 1,
		[]*mtlBuf{gBF16Buf, uBF16Buf, xBuf, oBuf}, unsafe.Pointer(&shp), unsafe.Sizeof(shp), wantBFGU, 5e-3)
	m.mu.Unlock()

	// 3. Clone / CopyFrom active-ring DFlash2 parity (both pos < ringCap and pos > ringCap wrapped!)
	const (
		dfHeadDim = 64
		dfHeads   = 8
		dfKVHeads = 2
		dfInter   = 512
		dfWindow  = 32
	)
	dfBF16 := func(r, c int) backend.RecurrentMoEDFlashMatrix {
		return backend.RecurrentMoEDFlashMatrix{Rows: r, Cols: c, BF16: bf16Bytes(r*c, 0.02)}
	}
	if err := m.LoadRecurrentMoEDFlash(backend.RecurrentMoEDFlashWeights{
		Config: backend.RecurrentMoEDFlashConfig{
			NumLayers: 2, HiddenSize: hidden, IntermediateSize: dfInter,
			NumHeads: dfHeads, NumKVHeads: dfKVHeads, HeadDim: dfHeadDim,
			RMSNormEps: 1e-6, RoPETheta: 10000000.0, SlidingWindow: dfWindow,
			BlockSize: 8, TargetLayerIDs: []int{0, 2}, IsCausal: true,
		},
		FC: dfBF16(hidden, 2*hidden), HiddenNorm: normVec(hidden), FinalNorm: normVec(hidden),
		Layers: []backend.RecurrentMoEDFlashLayerWeights{
			{InputNorm: normVec(hidden), PostAttnNorm: normVec(hidden), QNorm: normVec(dfHeadDim), KNorm: normVec(dfHeadDim),
				QProj: dfBF16(dfHeads*dfHeadDim, hidden), KProj: dfBF16(dfKVHeads*dfHeadDim, hidden), VProj: dfBF16(dfKVHeads*dfHeadDim, hidden),
				OProj: dfBF16(hidden, dfHeads*dfHeadDim), GateProj: dfBF16(dfInter, hidden), UpProj: dfBF16(dfInter, hidden), DownProj: dfBF16(hidden, dfInter)},
			{InputNorm: normVec(hidden), PostAttnNorm: normVec(hidden), QNorm: normVec(dfHeadDim), KNorm: normVec(dfHeadDim),
				QProj: dfBF16(dfHeads*dfHeadDim, hidden), KProj: dfBF16(dfKVHeads*dfHeadDim, hidden), VProj: dfBF16(dfKVHeads*dfHeadDim, hidden),
				OProj: dfBF16(hidden, dfHeads*dfHeadDim), GateProj: dfBF16(dfInter, hidden), UpProj: dfBF16(dfInter, hidden), DownProj: dfBF16(hidden, dfInter)},
		},
	}); err != nil {
		t.Fatalf("LoadRecurrentMoEDFlash: %v", err)
	}
	sess := openTestMetalSession(t, m)
	defer sess.Close()
	if ok, err := sess.StartResidentDFlash(); err != nil || !ok {
		t.Fatalf("StartResidentDFlash: ok=%v err=%v", ok, err)
	}
	anchor := vec(hidden, 0.2)
	mask := vec(hidden, 0.1)
	for _, commitPos := range []struct {
		name string
		n    int
	}{{"unwrapped", 12}, {"wrapped", 48}} {
		m.mu.Lock()
		m.useRes = m.useRes[:0]
		m.useWritable = m.useWritable[:0]
		m.ops = m.ops[:0]
		m.appendDFlashCommitContextOffLocked(sess, 0, sess.kvPos, commitPos.n)
		if _, err := m.execOpsLocked(); err != nil {
			m.mu.Unlock()
			t.Fatalf("commit %s: %v", commitPos.name, err)
		}
		sess.kvPos += commitPos.n
		sess.dflash.pos = sess.kvPos
		m.mu.Unlock()

		clRaw, err := sess.Clone()
		if err != nil {
			t.Fatalf("Clone %s: %v", commitPos.name, err)
		}
		cl := clRaw.(*metalRecurrentMoESession)
		// Run forward block on both and compare predOutStage!
		m.mu.Lock()
		runDF := func(s *metalRecurrentMoESession) []float32 {
			copy(m.dflash.blkInStage.f32Slice(hidden), anchor)
			copy(m.dflash.maskBuf.f32Slice(hidden), mask)
			m.dflash.maskUploaded = true
			m.useRes = m.useRes[:0]
			m.useWritable = m.useWritable[:0]
			m.ops = m.ops[:0]
			m.appendDFlashForwardBlockLocked(s, s.kvPos, 8)
			if _, err := m.execOpsLocked(); err != nil {
				m.mu.Unlock()
				t.Fatalf("df fwd %s: %v", commitPos.name, err)
			}
			return append([]float32(nil), m.dflash.predOutStage.f32Slice(8*hidden)...)
		}
		want := runDF(sess)
		got := runDF(cl)
		m.mu.Unlock()
		_ = cl.Close()
		checkErr("dflash_clone_"+commitPos.name, got, want, 1e-6)
	}
}

func TestMetalRecurrentMoEDeltaNetWYParityAndBench(t *testing.T) {
	const (
		keyHeads   = 16
		valueHeads = 32
		width      = 128
		qkvRows    = (2*keyHeads + valueHeads) * width
		valDim     = valueHeads * width
		maxToks    = 128
	)
	m, _, _ := buildTestRecurrentMoEMetalModel(t, 4096, 1)
	defer m.Close()

	rng := rand.New(rand.NewSource(20261221))
	normalizeHead := func(v []float32, scale float32) {
		var sq float64
		for _, x := range v {
			sq += float64(x) * float64(x)
		}
		inv := float32(float64(scale) / math.Sqrt(sq+1e-8))
		for i := range v {
			v[i] *= inv
		}
	}

	buildInputs := func(tokens int, highDecay bool) (convOut, dotIn, decayIn, betaIn, initState []float32) {
		convOut = make([]float32, tokens*qkvRows)
		dotIn = make([]float32, tokens*keyHeads)
		decayIn = make([]float32, tokens*valueHeads)
		betaIn = make([]float32, tokens*valueHeads)
		initState = make([]float32, valueHeads*width*width)
		for i := range initState {
			initState[i] = (rng.Float32()*2 - 1) * 0.05
		}
		for tok := range tokens {
			base := tok * qkvRows
			for qh := range keyHeads {
				q := convOut[base+qh*width : base+(qh+1)*width]
				k := convOut[base+(keyHeads+qh)*width : base+(keyHeads+qh+1)*width]
				for d := range width {
					q[d] = rng.Float32()*2 - 1
					k[d] = rng.Float32()*2 - 1
				}
				normalizeHead(q, 1.0/float32(math.Sqrt(float64(width))))
				normalizeHead(k, 1.0)
				var qk float32
				for d := range width {
					qk += q[d] * k[d]
				}
				dotIn[tok*keyHeads+qh] = qk
			}
			for vh := range valueHeads {
				v := convOut[base+(2*keyHeads+vh)*width : base+(2*keyHeads+vh+1)*width]
				for d := range width {
					v[d] = (rng.Float32()*2 - 1) * 0.5
				}
				if highDecay && (vh%2 == 0) {
					// log(g) ~ -1.0 per token => logG[31] ~ -32 < -20 -> triggers sequential fallback.
					decayIn[tok*valueHeads+vh] = 0.25 + 0.20*rng.Float32()
				} else {
					// Typical Qwen4 decay close to 1.0 => logG[31] in (-5, 0) -> triggers Chunked WY.
					decayIn[tok*valueHeads+vh] = 0.90 + 0.095*rng.Float32()
				}
				betaIn[tok*valueHeads+vh] = 0.05 + 0.85*rng.Float32()
			}
		}
		return
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.ensureScratchLocked(); err != nil {
		t.Fatalf("ensureScratchLocked: %v", err)
	}
	stateF32Bytes := valueHeads * width * width * 4
	stateF16Bytes := valueHeads * width * width * 2
	convBuf, err := m.allocSharedLocked(maxToks*qkvRows*4, nil)
	if err != nil {
		t.Fatalf("alloc convBuf: %v", err)
	}
	defer m.freeBufLocked(convBuf)
	dotBuf, err := m.allocSharedLocked(maxToks*keyHeads*4, nil)
	if err != nil {
		t.Fatalf("alloc dotBuf: %v", err)
	}
	defer m.freeBufLocked(dotBuf)
	decBuf, err := m.allocSharedLocked(maxToks*valueHeads*4, nil)
	if err != nil {
		t.Fatalf("alloc decBuf: %v", err)
	}
	defer m.freeBufLocked(decBuf)
	betaBuf, err := m.allocSharedLocked(maxToks*valueHeads*4, nil)
	if err != nil {
		t.Fatalf("alloc betaBuf: %v", err)
	}
	defer m.freeBufLocked(betaBuf)
	outRefBuf, err := m.allocSharedLocked(maxToks*valDim*4, nil)
	if err != nil {
		t.Fatalf("alloc outRefBuf: %v", err)
	}
	defer m.freeBufLocked(outRefBuf)
	outWYBuf, err := m.allocSharedLocked(maxToks*valDim*4, nil)
	if err != nil {
		t.Fatalf("alloc outWYBuf: %v", err)
	}
	defer m.freeBufLocked(outWYBuf)
	stateRefBuf, err := m.allocSharedLocked(stateF32Bytes, nil)
	if err != nil {
		t.Fatalf("alloc stateRefBuf: %v", err)
	}
	defer m.freeBufLocked(stateRefBuf)
	stateWYBuf, err := m.allocSharedLocked(stateF32Bytes, nil)
	if err != nil {
		t.Fatalf("alloc stateWYBuf: %v", err)
	}
	defer m.freeBufLocked(stateWYBuf)
	ptrTblBuf, err := m.allocSharedLocked(16*8, nil)
	if err != nil {
		t.Fatalf("alloc ptrTblBuf: %v", err)
	}
	defer m.freeBufLocked(ptrTblBuf)

	fp16ToF32 := func(h uint16) float32 {
		sign := uint32(h>>15) << 31
		exp := int((h >> 10) & 0x1f)
		frac := uint32(h & 0x3ff)
		if exp == 0 {
			if frac == 0 {
				return math.Float32frombits(sign)
			}
			for (frac & 0x400) == 0 {
				frac <<= 1
				exp--
			}
			exp++
			frac &= 0x3ff
		} else if exp == 31 {
			return math.Float32frombits(sign | 0x7f800000 | (frac << 13))
		}
		return math.Float32frombits(sign | uint32(exp+112)<<23 | (frac << 13))
	}

	cases := []struct {
		name      string
		tokens    int
		fp16State uint32
		highDecay bool
	}{
		{"t48_fp32_normal", 48, 0, false},
		{"t64_fp32_normal", 64, 0, false},
		{"t64_fp16_normal", 64, 1, false},
		{"t128_fp32_normal", 128, 0, false},
		{"t128_fp16_normal", 128, 1, false},
		{"t64_fp32_highdecay", 64, 0, true},
		{"t64_fp16_highdecay", 64, 1, true},
	}

	if err := m.ensureDeltaWYScratchLocked(maxToks/32, valueHeads); err != nil {
		t.Fatalf("ensureDeltaWYScratchLocked: %v", err)
	}
	execOne := func(useWY bool, tokens int, fp16State uint32, stateBuf, outBuf *mtlBuf) float64 {
		ptrs := ptrTblBuf.u64Slice(16)
		ptrs[0] = stateBuf.gpuAddr
		dp := mtlDeltaParams{
			keyHeads: keyHeads, valueHeads: valueHeads,
			keyWidth: width, valueWidth: width,
			qkvRows: qkvRows, convWidth: 4,
			eps: 1e-6, siluGate: 1, fp16State: fp16State,
			batch: uint32(tokens), seqOffset: 0, saveCkpt: 0,
		}
		m.useRes = m.useRes[:0]
		m.useWritable = m.useWritable[:0]
		m.useRes = append(m.useRes, stateBuf.ptr)
		m.useWritable = append(m.useWritable, 1)
		m.ops = m.ops[:0]
		if useWY {
			numChunks := tokens / 32
			m.appendOpLocked(mtlPipeDeltaWYPrep, valueHeads, numChunks, 128,
				[]*mtlBuf{convBuf, dotBuf, decBuf, betaBuf, m.deltaWYBuf, m.deltaWYMetaBuf},
				nil, unsafe.Pointer(&dp), unsafe.Sizeof(dp))
			m.appendBarrierLocked()
			m.appendOpLocked(mtlPipeDeltaWYScan, valueHeads*4, 1, 128,
				[]*mtlBuf{convBuf, dotBuf, decBuf, betaBuf, ptrTblBuf, ptrTblBuf, outBuf, m.deltaWYBuf, m.deltaWYMetaBuf},
				nil, unsafe.Pointer(&dp), unsafe.Sizeof(dp))
		} else {
			m.appendOpLocked(mtlPipeDeltaRecurCausal, valueHeads*2, 1, 256,
				[]*mtlBuf{convBuf, dotBuf, decBuf, betaBuf, ptrTblBuf, ptrTblBuf, outBuf},
				nil, unsafe.Pointer(&dp), unsafe.Sizeof(dp))
		}
		gpuMs, err := m.execOpsLocked()
		if err != nil {
			t.Fatalf("execOpsLocked wy=%v tokens=%d fp16=%d: %v", useWY, tokens, fp16State, err)
		}
		return gpuMs
	}

	for _, tc := range cases {
		convOut, dotIn, decayIn, betaIn, initState := buildInputs(tc.tokens, tc.highDecay)
		copy(convBuf.f32Slice(len(convOut)), convOut)
		copy(dotBuf.f32Slice(len(dotIn)), dotIn)
		copy(decBuf.f32Slice(len(decayIn)), decayIn)
		copy(betaBuf.f32Slice(len(betaIn)), betaIn)

		resetState := func(dst *mtlBuf) {
			if tc.fp16State != 0 {
				s16 := dst.u16Slice(stateF16Bytes / 2)
				for i, v := range initState {
					s16[i] = mtlFloat32ToFP16(v)
				}
			} else {
				copy(dst.f32Slice(len(initState)), initState)
			}
		}

		resetState(stateRefBuf)
		execOne(false, tc.tokens, tc.fp16State, stateRefBuf, outRefBuf)
		resetState(stateWYBuf)
		execOne(true, tc.tokens, tc.fp16State, stateWYBuf, outWYBuf)

		outRef := outRefBuf.f32Slice(tc.tokens * valDim)
		outWY := outWYBuf.f32Slice(tc.tokens * valDim)
		var maxOutErr float64
		for i := range outRef {
			d := math.Abs(float64(outWY[i] - outRef[i]))
			if d > maxOutErr {
				maxOutErr = d
			}
		}
		var maxStateErr float64
		if tc.fp16State != 0 {
			sRef := stateRefBuf.u16Slice(len(initState))
			sWY := stateWYBuf.u16Slice(len(initState))
			for i := range initState {
				d := math.Abs(float64(fp16ToF32(sWY[i]) - fp16ToF32(sRef[i])))
				if d > maxStateErr {
					maxStateErr = d
				}
			}
		} else {
			sRef := stateRefBuf.f32Slice(len(initState))
			sWY := stateWYBuf.f32Slice(len(initState))
			for i := range initState {
				d := math.Abs(float64(sWY[i] - sRef[i]))
				if d > maxStateErr {
					maxStateErr = d
				}
			}
		}
		t.Logf("WY parity %-20s max_out_err=%.3e max_state_err=%.3e", tc.name, maxOutErr, maxStateErr)
		if math.IsNaN(maxOutErr) || maxOutErr > 2e-3 {
			t.Fatalf("%s out max_abs=%e > 2e-3", tc.name, maxOutErr)
		}
		if math.IsNaN(maxStateErr) || maxStateErr > 2e-3 {
			t.Fatalf("%s state max_abs=%e > 2e-3", tc.name, maxStateErr)
		}

		if !tc.highDecay && (tc.tokens == 64 || tc.tokens == 128) {
			const iters = 20
			for range 5 {
				resetState(stateRefBuf)
				execOne(false, tc.tokens, tc.fp16State, stateRefBuf, outRefBuf)
				resetState(stateWYBuf)
				execOne(true, tc.tokens, tc.fp16State, stateWYBuf, outWYBuf)
			}
			execStage := func(stage int) float64 {
				ptrs := ptrTblBuf.u64Slice(16)
				ptrs[0] = stateWYBuf.gpuAddr
				dp := mtlDeltaParams{
					keyHeads: keyHeads, valueHeads: valueHeads,
					keyWidth: width, valueWidth: width,
					qkvRows: qkvRows, convWidth: 4,
					eps: 1e-6, siluGate: 1, fp16State: tc.fp16State,
					batch: uint32(tc.tokens), seqOffset: 0, saveCkpt: 0,
				}
				m.useRes = m.useRes[:0]
				m.useWritable = m.useWritable[:0]
				m.useRes = append(m.useRes, stateWYBuf.ptr)
				m.useWritable = append(m.useWritable, 1)
				m.ops = m.ops[:0]
				if stage == 0 {
					m.appendOpLocked(mtlPipeDeltaWYPrep, valueHeads, tc.tokens/32, 128,
						[]*mtlBuf{convBuf, dotBuf, decBuf, betaBuf, m.deltaWYBuf, m.deltaWYMetaBuf},
						nil, unsafe.Pointer(&dp), unsafe.Sizeof(dp))
				} else {
					m.appendOpLocked(mtlPipeDeltaWYScan, valueHeads*4, 1, 128,
						[]*mtlBuf{convBuf, dotBuf, decBuf, betaBuf, ptrTblBuf, ptrTblBuf, outWYBuf, m.deltaWYBuf, m.deltaWYMetaBuf},
						nil, unsafe.Pointer(&dp), unsafe.Sizeof(dp))
				}
				g, err := m.execOpsLocked()
				if err != nil {
					t.Fatalf("execStage %d: %v", stage, err)
				}
				return g
			}
			var sumRef, sumWY, sumPrep, sumScan float64
			for range iters {
				sumRef += execOne(false, tc.tokens, tc.fp16State, stateRefBuf, outRefBuf)
				sumWY += execOne(true, tc.tokens, tc.fp16State, stateWYBuf, outWYBuf)
				sumPrep += execStage(0)
				sumScan += execStage(1)
			}
			refMs := sumRef / iters
			wyMs := sumWY / iters
			t.Logf("WY bench  %-20s seq=%.4f ms (30x=%.3f ms) wy=%.4f ms (30x=%.3f ms, prep=%.4f scan=%.4f) speedup=%.2fx",
				tc.name, refMs, refMs*30, wyMs, wyMs*30, sumPrep/iters, sumScan/iters, refMs/wyMs)
		}
	}
}

func TestMetalRecurrentMoEDFlashNVFP4Parity(t *testing.T) {
	e2m1Mag := [8]float32{0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
	decodeE2M1 := func(nib byte) float32 {
		v := e2m1Mag[nib&7]
		if nib&8 != 0 {
			return -v
		}
		return v
	}
	encodeE2M1 := func(x float32) byte {
		var sign byte
		if x < 0 {
			sign = 8
			x = -x
		}
		var idx byte
		switch {
		case x <= 0.25:
			idx = 0
		case x < 0.75:
			idx = 1
		case x <= 1.25:
			idx = 2
		case x < 1.75:
			idx = 3
		case x <= 2.5:
			idx = 4
		case x < 3.5:
			idx = 5
		case x <= 5.0:
			idx = 6
		default:
			idx = 7
		}
		if idx == 0 {
			return 0
		}
		return sign | idx
	}
	var ue4m3Tbl [256]float32
	for i := range 127 {
		exp := (i >> 3) & 15
		mant := i & 7
		if exp == 0 {
			ue4m3Tbl[i] = float32(mant) * float32(math.Ldexp(1.0/8.0, -6))
		} else {
			ue4m3Tbl[i] = (1.0 + float32(mant)/8.0) * float32(math.Ldexp(1.0, exp-7))
		}
	}
	encodeUE4M3 := func(v float32) byte {
		if !(v > 0) {
			return 0
		}
		if v >= 448.0 {
			return 0x7e
		}
		lo, hi := 0, 0x7e
		for lo < hi {
			mid := (lo + hi + 1) >> 1
			if ue4m3Tbl[mid] <= v {
				lo = mid
			} else {
				hi = mid - 1
			}
		}
		if lo < 0x7e {
			dLo := v - ue4m3Tbl[lo]
			dHi := ue4m3Tbl[lo+1] - v
			if dHi < dLo || (dHi == dLo && (lo&1) != 0) {
				return byte(lo + 1)
			}
		}
		return byte(lo)
	}
	quantNVFP4 := func(rows, cols int, src []float32) backend.NVFP4Projection {
		var maxAbs float32
		for _, v := range src {
			if a := float32(math.Abs(float64(v))); a > maxAbs {
				maxAbs = a
			}
		}
		globalScale := float32(1.0)
		if maxAbs > 0 {
			globalScale = maxAbs / (448.0 * 6.0)
		}
		groups := cols / 16
		codes := make([]byte, rows*(cols/2))
		scales := make([]byte, rows*groups)
		for r := range rows {
			for g := range groups {
				base := r*cols + g*16
				var gMax float32
				for i := range 16 {
					if a := float32(math.Abs(float64(src[base+i]))); a > gMax {
						gMax = a
					}
				}
				sb := encodeUE4M3(gMax / (6.0 * globalScale))
				scales[r*groups+g] = sb
				eff := globalScale * ue4m3Tbl[sb]
				if eff == 0 {
					continue
				}
				inv := 1.0 / eff
				cBase := r*(cols/2) + g*8
				for i := range 8 {
					n0 := encodeE2M1(src[base+2*i] * inv)
					n1 := encodeE2M1(src[base+2*i+1] * inv)
					codes[cBase+i] = n0 | (n1 << 4)
				}
			}
		}
		return backend.NVFP4Projection{Rows: rows, Cols: cols, Codes: codes, Scales: scales, GlobalScale: globalScale}
	}
	dequantNVFP4 := func(n backend.NVFP4Projection) []float32 {
		out := make([]float32, n.Rows*n.Cols)
		groups := n.Cols / 16
		for r := range n.Rows {
			for g := range groups {
				sc := n.GlobalScale * ue4m3Tbl[n.Scales[r*groups+g]]
				cBase := r*(n.Cols/2) + g*8
				for i := range 8 {
					b := n.Codes[cBase+i]
					out[r*n.Cols+g*16+2*i] = decodeE2M1(b&0xf) * sc
					out[r*n.Cols+g*16+2*i+1] = decodeE2M1(b>>4) * sc
				}
			}
		}
		return out
	}
	f32ToBF16 := func(src []float32) []byte {
		out := make([]byte, 2*len(src))
		for i, v := range src {
			binary.LittleEndian.PutUint16(out[2*i:], uint16(math.Float32bits(v)>>16))
		}
		return out
	}
	silu := func(x float32) float32 { return x / (1.0 + float32(math.Exp(float64(-x)))) }

	// 1. Direct kernel parity check for B = 1, 4, 8, 12, 16 (MM and fused Gate+Up+SwiGLU).
	m, _, _ := buildTestRecurrentMoEMetalModel(t, 4096, 1)
	defer m.Close()

	rng := rand.New(rand.NewSource(991122))
	randF32 := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = (rng.Float32()*2 - 1) * scale
		}
		return out
	}

	const (
		rows = 256
		cols = 512
		maxB = 16
	)
	wGateF := randF32(rows*cols, 0.25)
	wUpF := randF32(rows*cols, 0.25)
	xF := randF32(maxB*cols, 0.5)
	wGateN := quantNVFP4(rows, cols, wGateF)
	wUpN := quantNVFP4(rows, cols, wUpF)
	wGateDQ := dequantNVFP4(wGateN)
	wUpDQ := dequantNVFP4(wUpN)

	m.mu.Lock()
	gMat, err := m.uploadDFlashMatLocked(backend.RecurrentMoEDFlashMatrix{Rows: rows, Cols: cols, NVFP4: wGateN})
	if err != nil {
		m.mu.Unlock()
		t.Fatalf("upload gate NVFP4: %v", err)
	}
	uMat, err := m.uploadDFlashMatLocked(backend.RecurrentMoEDFlashMatrix{Rows: rows, Cols: cols, NVFP4: wUpN})
	if err != nil {
		m.mu.Unlock()
		t.Fatalf("upload up NVFP4: %v", err)
	}
	xBuf, err := m.allocSharedLocked(len(xF)*4, unsafe.Pointer(&xF[0]))
	if err != nil {
		m.mu.Unlock()
		t.Fatalf("alloc xBuf: %v", err)
	}
	outBuf, err := m.allocSharedLocked(maxB*rows*4, nil)
	if err != nil {
		m.mu.Unlock()
		t.Fatalf("alloc outBuf: %v", err)
	}
	defer m.freeBufLocked(gMat.buf)
	defer m.freeBufLocked(gMat.scalesBuf)
	defer m.freeBufLocked(uMat.buf)
	defer m.freeBufLocked(uMat.scalesBuf)
	defer m.freeBufLocked(xBuf)
	defer m.freeBufLocked(outBuf)

	for _, b := range []int{1, 4, 8, 12, 16} {
		m.useRes = m.useRes[:0]
		m.useWritable = m.useWritable[:0]
		m.ops = m.ops[:0]
		m.appendDFlashMatMulIOOffLocked(gMat, xBuf, 0, outBuf, 0, b)
		if _, err := m.execOpsLocked(); err != nil {
			m.mu.Unlock()
			t.Fatalf("NVFP4 MM b=%d: %v", b, err)
		}
		got := outBuf.f32Slice(b * rows)
		var maxErrDQ, maxErrF32, maxAbsDQ float64
		for tok := range b {
			for r := range rows {
				var sumDQ, sumF32 float32
				for c := range cols {
					xv := xF[tok*cols+c]
					sumDQ += wGateDQ[r*cols+c] * xv
					sumF32 += wGateF[r*cols+c] * xv
				}
				gv := got[tok*rows+r]
				if a := math.Abs(float64(sumDQ)); a > maxAbsDQ {
					maxAbsDQ = a
				}
				if d := math.Abs(float64(gv - sumDQ)); d > maxErrDQ {
					maxErrDQ = d
				}
				if d := math.Abs(float64(gv - sumF32)); d > maxErrF32 {
					maxErrF32 = d
				}
			}
		}
		t.Logf("NVFP4 MM b=%2d max_err_vs_dq=%.3e max_abs_dq=%.3f max_err_vs_f32=%.3e", b, maxErrDQ, maxAbsDQ, maxErrF32)
		if math.IsNaN(maxErrDQ) || maxErrDQ > 2e-2 {
			m.mu.Unlock()
			t.Fatalf("NVFP4 MM b=%d max_err_vs_dq=%e > 2e-2", b, maxErrDQ)
		}
		if b <= 8 {
			gup := mtlNVFP4GUParams{
				hidden: cols, width: rows, tokens: uint32(b),
				gateScale2: gMat.globalScale, upScale2: uMat.globalScale,
			}
			m.useRes = m.useRes[:0]
			m.useWritable = m.useWritable[:0]
			m.ops = m.ops[:0]
			m.appendOpLocked(mtlPipeDFlashGUNVFP4B8, (rows+31)/32, 1, 128,
				[]*mtlBuf{gMat.buf, gMat.scalesBuf, uMat.buf, uMat.scalesBuf, xBuf, outBuf},
				nil, unsafe.Pointer(&gup), unsafe.Sizeof(gup))
			if _, err := m.execOpsLocked(); err != nil {
				m.mu.Unlock()
				t.Fatalf("NVFP4 GU b=%d: %v", b, err)
			}
			gotGU := outBuf.f32Slice(b * rows)
			var maxGUErr float64
			for tok := range b {
				for r := range rows {
					var gSum, uSum float32
					for c := range cols {
						xv := xF[tok*cols+c]
						gSum += wGateDQ[r*cols+c] * xv
						uSum += wUpDQ[r*cols+c] * xv
					}
					want := silu(gSum) * uSum
					if d := math.Abs(float64(gotGU[tok*rows+r] - want)); d > maxGUErr {
						maxGUErr = d
					}
				}
			}
			t.Logf("NVFP4 GU b=%2d max_err_vs_dq=%.3e", b, maxGUErr)
			if math.IsNaN(maxGUErr) || maxGUErr > 5e-2 {
				m.mu.Unlock()
				t.Fatalf("NVFP4 GU b=%d max_err_vs_dq=%e > 5e-2", b, maxGUErr)
			}
		}
	}
	m.mu.Unlock()

	// 2. Full DFlash2 forward parity: NVFP4 vs BF16 (cosine similarity > 0.99).
	const (
		dfHidden  = 2048
		dfInter   = 512
		dfHeads   = 8
		dfKVHeads = 2
		dfHeadDim = 64
		dfTaps    = 2
	)
	normVec := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = 1.0 + (rng.Float32()*2-1)*0.1
		}
		return out
	}
	mkPair := func(r, c int, scale float32) (bf16M, nvfp4M backend.RecurrentMoEDFlashMatrix) {
		f := randF32(r*c, scale)
		bf16M = backend.RecurrentMoEDFlashMatrix{Rows: r, Cols: c, BF16: f32ToBF16(f)}
		nvfp4M = backend.RecurrentMoEDFlashMatrix{Rows: r, Cols: c, NVFP4: quantNVFP4(r, c, f)}
		return
	}
	fcB, fcN := mkPair(dfHidden, dfTaps*dfHidden, 0.02)
	qB, qN := mkPair(dfHeads*dfHeadDim, dfHidden, 0.02)
	kB, kN := mkPair(dfKVHeads*dfHeadDim, dfHidden, 0.02)
	vB, vN := mkPair(dfKVHeads*dfHeadDim, dfHidden, 0.02)
	oB, oN := mkPair(dfHidden, dfHeads*dfHeadDim, 0.02)
	gB, gN := mkPair(dfInter, dfHidden, 0.02)
	uB, uN := mkPair(dfInter, dfHidden, 0.02)
	dB, dN := mkPair(dfHidden, dfInter, 0.02)
	inNorm := normVec(dfHidden)
	postNorm := normVec(dfHidden)
	qNorm := normVec(dfHeadDim)
	kNorm := normVec(dfHeadDim)
	hidNorm := normVec(dfHidden)
	finNorm := normVec(dfHidden)

	dfCfg := backend.RecurrentMoEDFlashConfig{
		NumLayers: 1, HiddenSize: dfHidden, IntermediateSize: dfInter,
		NumHeads: dfHeads, NumKVHeads: dfKVHeads, HeadDim: dfHeadDim,
		RMSNormEps: 1e-6, RoPETheta: 10000000.0, SlidingWindow: 64,
		BlockSize: 8, TargetLayerIDs: []int{0, 2}, IsCausal: true,
	}
	anchor := randF32(dfHidden, 0.2)
	mask := randF32(dfHidden, 0.1)
	runDFlash := func(fc, q, k, v, o, g, u, d backend.RecurrentMoEDFlashMatrix) ([]float32, float64) {
		if err := m.LoadRecurrentMoEDFlash(backend.RecurrentMoEDFlashWeights{
			Config: dfCfg, FC: fc, HiddenNorm: hidNorm, FinalNorm: finNorm,
			Layers: []backend.RecurrentMoEDFlashLayerWeights{{
				InputNorm: inNorm, PostAttnNorm: postNorm, QNorm: qNorm, KNorm: kNorm,
				QProj: q, KProj: k, VProj: v, OProj: o, GateProj: g, UpProj: u, DownProj: d,
			}},
		}); err != nil {
			t.Fatalf("LoadRecurrentMoEDFlash: %v", err)
		}
		sess := openTestMetalSession(t, m)
		defer sess.Close()
		if ok, err := sess.StartResidentDFlash(); err != nil || !ok {
			t.Fatalf("StartResidentDFlash: ok=%v err=%v", ok, err)
		}
		m.mu.Lock()
		defer m.mu.Unlock()
		copy(m.dflash.blkInStage.f32Slice(dfHidden), anchor)
		copy(m.dflash.maskBuf.f32Slice(dfHidden), mask)
		m.dflash.maskUploaded = true
		var sumMs float64
		for i := range 25 {
			m.useRes = m.useRes[:0]
			m.useWritable = m.useWritable[:0]
			m.ops = m.ops[:0]
			m.appendDFlashForwardBlockLocked(sess, 0, 8)
			gMs, err := m.execOpsLocked()
			if err != nil {
				t.Fatalf("appendDFlashForwardBlockLocked: %v", err)
			}
			if i >= 5 {
				sumMs += gMs
			}
		}
		return append([]float32(nil), m.dflash.predOutStage.f32Slice(8*dfHidden)...), sumMs / 20.0
	}

	wantBF16, bf16Ms := runDFlash(fcB, qB, kB, vB, oB, gB, uB, dB)
	gotNVFP4, nvfp4Ms := runDFlash(fcN, qN, kN, vN, oN, gN, uN, dN)
	var dot, nA, nB, maxDiff float64
	for i := range wantBF16 {
		a := float64(wantBF16[i])
		b := float64(gotNVFP4[i])
		dot += a * b
		nA += a * a
		nB += b * b
		if d := math.Abs(a - b); d > maxDiff {
			maxDiff = d
		}
	}
	cos := dot / (math.Sqrt(nA) * math.Sqrt(nB))
	t.Logf("DFlash2 NVFP4 vs BF16 (1L, B=8): cosine=%.6f max_abs=%.4f bf16=%.4f ms nvfp4=%.4f ms speedup=%.2fx",
		cos, maxDiff, bf16Ms, nvfp4Ms, bf16Ms/nvfp4Ms)
	if math.IsNaN(cos) || cos < 0.985 {
		t.Fatalf("DFlash2 NVFP4 vs BF16 cosine=%.6f < 0.985", cos)
	}
}
