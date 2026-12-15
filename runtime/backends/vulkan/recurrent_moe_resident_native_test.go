//go:build (linux || windows) && cgo

package vulkan

import (
	"context"
	"encoding/binary"
	"math"
	"math/rand"
	"testing"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

func TestRecurrentMoEVulkanBatchCloneTopKAndMultiLoRAParity(t *testing.T) {
	const (
		hidden      = 512 // Sized cleanly to stay well within dzn/integrated Vulkan storage-buffer limits while testing every RecurrentMoE op!
		expertWidth = 256
		sharedWidth = 256
		numExperts  = 32
		topK        = 4
		numLayers   = 4
		streams     = 4
		rank        = 128
		keyHeads    = 4
		valueHeads  = 8
		deltaW      = 128
		attnHeads   = 4
		kvHeads     = 2
		attnW       = 256
		rotaryHalf  = 32
		maxVisible  = 32
		pleKernel   = 4
		pleNGram    = 3
		vocabSize   = 512
	)
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	rng := rand.New(rand.NewSource(7331))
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

	v, err := NewRecurrentMoEResident(context.Background(), hidden, expertWidth, topK, numLayers, numExperts, packing, spec,
		func(layer int, down bool) ([]byte, error) {
			if down {
				return downBanks[layer], nil
			}
			return gateBanks[layer], nil
		}, 1)
	if err != nil {
		t.Skipf("Vulkan 1.1 compute unavailable: %v", err)
	}
	defer v.Close()
	t.Logf("Vulkan RecurrentMoE device: %s (maxStorageRange=%d, TQ3 normBytes=%d)", v.Stats().Device, v.MaxStorageBufferRange(), v.Stats().TQ3NormBytes)

	width := streams * hidden
	for l := range numLayers {
		for _, mlp := range []bool{false, true} {
			if err := v.LoadResidualMix(l, mlp, backend.ResidualMixWeights{
				Down: q4(rank, width), Up: q4(width, rank), Norm: normVec(width),
				Injection: vec(width*streams, 0.01), Streams: streams, Epsilon: 1e-6,
			}); err != nil {
				t.Fatalf("LoadResidualMix: %v", err)
			}
		}
		if err := v.LoadSharedExpertBF16(l, backend.SharedExpertBF16Weights{
			Gate: bf16Bytes(sharedWidth*hidden, 0.02), Up: bf16Bytes(sharedWidth*hidden, 0.02),
			Down: bf16Bytes(hidden*sharedWidth, 0.02), Score: bf16Bytes(hidden, 0.02), Width: sharedWidth,
		}); err != nil {
			t.Fatalf("LoadSharedExpertBF16: %v", err)
		}
		if err := v.LoadPrefillRouterBF16(l, bf16Bytes(numExperts*hidden, 0.05)); err != nil {
			t.Fatalf("LoadPrefillRouterBF16: %v", err)
		}
	}
	qkvRows := (2*keyHeads + valueHeads) * deltaW
	valDim := valueHeads * deltaW
	for l := range 3 {
		if err := v.LoadDeltaNetPrefillLayer(l, backend.DeltaNetPrefillWeights{
			QKV: q4(qkvRows, hidden), Z: q4(valDim, hidden), A: q4(valueHeads, hidden), B: q4(valueHeads, hidden),
			Output: q4(hidden, valDim), Convolution: vec(qkvRows*4, 0.05), DecayLog: vec(valueHeads, 0.5),
			TimeBias: vec(valueHeads, 0.1), Norm: normVec(deltaW),
			KeyHeads: keyHeads, ValueHeads: valueHeads, KeyWidth: deltaW, ValueWidth: deltaW, ConvolutionWidth: 4, Epsilon: 1e-6,
		}); err != nil {
			t.Fatalf("LoadDeltaNetPrefillLayer: %v", err)
		}
	}
	if err := v.LoadIndexedAttention(3, backend.IndexedAttentionWeights{
		Q: q4(2*attnHeads*attnW, hidden), K: q4(kvHeads*attnW, hidden), V: q4(kvHeads*attnW, hidden), Output: q4(hidden, attnHeads*attnW),
		QueryNorm: normVec(attnW), KeyNorm: normVec(attnW),
		Heads: attnHeads, KVHeads: kvHeads, Width: attnW, RotaryHalf: rotaryHalf, MaxVisible: maxVisible, Epsilon: 1e-6,
	}); err != nil {
		t.Fatalf("LoadIndexedAttention: %v", err)
	}
	if err := v.LoadDecodePLE(0, backend.RecurrentMoEDecodePLEWeights{
		Key: q4(width, hidden), Value: q4(hidden, hidden), KeyNorm: normVec(width), QueryNorm: normVec(width),
		ConvNorm: normVec(width), Conv: vec(pleKernel*width, 0.05), Kernel: pleKernel, NGram: pleNGram, Epsilon: 1e-6,
	}); err != nil {
		t.Fatalf("LoadDecodePLE: %v", err)
	}
	vocabW := q4(vocabSize, hidden)
	if err := v.LoadQ4VocabHead(vocabSize, hidden, vocabW.Codes, vocabW.Scales); err != nil {
		t.Fatalf("LoadQ4VocabHead: %v", err)
	}
	if err := v.LoadGreedyReadout(backend.ResidualMixWeights{
		Down: q4(rank, width), Up: q4(width, rank), Norm: normVec(width), Streams: streams, Epsilon: 1e-6,
	}); err != nil {
		t.Fatalf("LoadGreedyReadout: %v", err)
	}

	makeNeedle := func(id string, r int, bScale float32) backend.RecurrentMoELoRAHandle {
		projs := make([]backend.RecurrentMoELoRAProjection, 0, 8)
		for l := range numLayers {
			attnIn := valDim
			if l == 3 {
				attnIn = attnHeads * attnW
			}
			projs = append(projs,
				backend.RecurrentMoELoRAProjection{Layer: l, Target: backend.RecurrentMoELoRATargetAttnOut, InDim: attnIn, OutDim: hidden, Rank: r, Scale: 1.0, A: bf16U16(r*attnIn, 0.08), B: bf16U16(hidden*r, bScale)},
				backend.RecurrentMoELoRAProjection{Layer: l, Target: backend.RecurrentMoELoRATargetSharedDown, InDim: sharedWidth, OutDim: hidden, Rank: r, Scale: 1.0, A: bf16U16(r*sharedWidth, 0.08), B: bf16U16(hidden*r, bScale)},
			)
		}
		h, err := v.LoadRecurrentMoELoRA(backend.RecurrentMoELoRAWeights{AdapterID: id, Digest: "sha256:" + id, Projections: projs})
		if err != nil {
			t.Fatalf("LoadRecurrentMoELoRA(%s): %v", id, err)
		}
		return h
	}
	hA := makeNeedle("vk-needle-a", 8, 0.05)
	hB := makeNeedle("vk-needle-b", 4, 0.06)
	hZero := makeNeedle("vk-zero-b", 8, 0.0)
	defer hB.Release()
	defer hZero.Release()

	inputs := [][]float32{vec(hidden, 0.4), vec(hidden, 0.4), vec(hidden, 0.4)}
	rot := vec(2*rotaryHalf, 0.5)
	ple := [][]float32{vec(hidden, 0.3)}
	selIDs := []int32{0, 7, 42, 127, 255, 511}

	openSess := func() *vkRecurrentMoESession {
		raw, err := v.StartZeroDeltaNetDecode([]int{0, 1, 2})
		if err != nil {
			t.Fatalf("StartZeroDeltaNetDecode: %v", err)
		}
		return raw.(*vkRecurrentMoESession)
	}

	for _, fp16 := range []bool{false, true} {
		label := "FP32"
		if fp16 {
			label = "FP16"
		}
		v.SetFP16State(fp16, fp16)

		// 1. Standalone B=1 reference for base, hA, hB
		runRef := func(h backend.RecurrentMoELoRAHandle) [][]float32 {
			s := openSess()
			defer s.Close()
			if h != nil {
				if err := s.ActivateAdapter(h, 0); err != nil {
					t.Fatalf("%s ActivateAdapter: %v", label, err)
				}
			}
			outs := make([][]float32, len(inputs))
			for step, in := range inputs {
				res, err := v.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{Session: s, Input: in, Rotary: rot, Embeddings: ple, NeedLogits: true}})
				if err != nil {
					t.Fatalf("%s ref step %d: %v", label, step, err)
				}
				outs[step] = res[0].Logits
			}
			return outs
		}
		refBase := runRef(nil)
		refA := runRef(hA)
		refB := runRef(hB)

		// Verify adapters genuinely perturb logits!
		var deltaAB float64
		for j := range vocabSize {
			if d := math.Abs(float64(refA[0][j] - refBase[0][j])); d > deltaAB {
				deltaAB = d
			}
		}
		if deltaAB < 1e-4 {
			t.Fatalf("%s Vulkan Multi-LoRA had negligible effect (maxDiff=%g)", label, deltaAB)
		}

		// 2. Mixed B=8 batch: base, zero-B, hA, hB with Top-64 + SelectedLogits + reversed slot permutation!
		slotHandles := []backend.RecurrentMoELoRAHandle{nil, hZero, hA, hB, nil, hA, hB, hZero}
		wantRefs := [][][]float32{refBase, refBase, refA, refB, refBase, refA, refB, refBase}
		mixSess := make([]*vkRecurrentMoESession, 8)
		for b := range 8 {
			mixSess[b] = openSess()
			if slotHandles[b] != nil {
				if err := mixSess[b].ActivateAdapter(slotHandles[b], 0); err != nil {
					t.Fatalf("%s mix activate %d: %v", label, b, err)
				}
			}
		}
		for step, in := range inputs {
			items := make([]backend.RecurrentMoEBatchStepItem, 8)
			for i := range 8 {
				orig := i
				if step == 2 {
					orig = 7 - i
				}
				items[i] = backend.RecurrentMoEBatchStepItem{
					Session: mixSess[orig], Input: in, Rotary: rot, Embeddings: ple,
					NeedLogits: true, TopK: 64, SelectedLogits: selIDs,
				}
			}
			res, err := v.StepResidentBatch(items)
			if err != nil {
				t.Fatalf("%s mixed B=8 step %d: %v", label, step, err)
			}
			var maxDiff float64
			for i := range 8 {
				orig := i
				if step == 2 {
					orig = 7 - i
				}
				want := wantRefs[orig][step]
				for j := range vocabSize {
					if d := math.Abs(float64(res[i].Logits[j] - want[j])); d > maxDiff {
						maxDiff = d
					}
				}
				if len(res[i].TopKIDs) != 64 || res[i].TopKIDs[0] != res[i].GreedyToken {
					t.Fatalf("%s Top-64 mismatch at slot %d", label, i)
				}
				// Verify exact online-softmax LogZ & Entropy against CPU double precision!
				var m64 float64 = math.Inf(-1)
				for _, lg := range res[i].Logits {
					if float64(lg) > m64 {
						m64 = float64(lg)
					}
				}
				var sumExp, ent64 float64
				for _, lg := range res[i].Logits {
					sumExp += math.Exp(float64(lg) - m64)
				}
				logZ64 := m64 + math.Log(sumExp)
				for _, lg := range res[i].Logits {
					p := math.Exp(float64(lg) - logZ64)
					if p > 0 {
						ent64 -= p * math.Log(p)
					}
				}
				if math.Abs(float64(res[i].LogZ)-logZ64) > 2e-5 || math.Abs(float64(res[i].Entropy)-ent64) > 2e-5 {
					t.Fatalf("%s online-softmax mismatch slot %d: got (logZ=%g, H=%g) want (%g, %g)",
						label, i, res[i].LogZ, res[i].Entropy, logZ64, ent64)
				}
				for k, id := range selIDs {
					if res[i].SelectedValues[k] != res[i].Logits[id] {
						t.Fatalf("%s SelectedValues mismatch slot %d id %d", label, i, id)
					}
				}
			}
			if maxDiff > 1e-5 {
				t.Fatalf("%s mixed B=8 step %d maxDiff=%g > 1e-5", label, step, maxDiff)
			}
		}

		// 3. D2D Clone + CopyFrom + SkipReadout provenance & bit-exact parity!
		clonedRaw, err := mixSess[2].Clone()
		if err != nil {
			t.Fatalf("%s Clone: %v", label, err)
		}
		cloned := clonedRaw.(*vkRecurrentMoESession)
		if err := mixSess[4].CopyFrom(mixSess[2]); err != nil {
			t.Fatalf("%s CopyFrom: %v", label, err)
		}
		if mixSess[4].AdapterIdentity().AdapterID != "vk-needle-a" || cloned.AdapterIdentity().AdapterID != "vk-needle-a" {
			t.Fatalf("%s adapter provenance lost across Clone/CopyFrom", label)
		}
		if _, err := v.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{
			{Session: mixSess[2], Input: inputs[0], Rotary: rot, Embeddings: ple, SkipReadout: true},
			{Session: mixSess[4], Input: inputs[0], Rotary: rot, Embeddings: ple, SkipReadout: true},
			{Session: cloned, Input: inputs[0], Rotary: rot, Embeddings: ple, SkipReadout: true},
		}); err != nil {
			t.Fatalf("%s SkipReadout: %v", label, err)
		}
		post, err := v.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{
			{Session: mixSess[2], Input: inputs[1], Rotary: rot, Embeddings: ple, NeedLogits: true},
			{Session: mixSess[4], Input: inputs[1], Rotary: rot, Embeddings: ple, NeedLogits: true},
			{Session: cloned, Input: inputs[1], Rotary: rot, Embeddings: ple, NeedLogits: true},
		})
		if err != nil {
			t.Fatalf("%s post-Clone: %v", label, err)
		}
		var maxClone float64
		for j := range vocabSize {
			if d := math.Abs(float64(post[1].Logits[j] - post[0].Logits[j])); d > maxClone {
				maxClone = d
			}
			if d := math.Abs(float64(post[2].Logits[j] - post[0].Logits[j])); d > maxClone {
				maxClone = d
			}
		}
		if maxClone > 1e-5 {
			t.Fatalf("%s post-Clone/CopyFrom/SkipReadout maxDiff=%g", label, maxClone)
		}
		_ = cloned.Close()
		for b := range 8 {
			_ = mixSess[b].Close()
		}
		t.Logf("%s Vulkan 1.1 PASS: B=8 mixed-LoRA + permute + Top-64 + online-softmax + Selected + SkipReadout + D2D Clone/CopyFrom (maxDiff=%.2e)", label, maxClone)
	}

	// 4. Lease eviction lifetime test!
	sLive := openSess()
	_ = sLive.ActivateAdapter(hA, 0)
	beforeRel := v.Stats().TotalDeviceBufferBytes
	_ = hA.Release()
	if v.Stats().TotalDeviceBufferBytes != beforeRel {
		t.Fatalf("Vulkan adapter freed while session held lease!")
	}
	beforeClose := v.Stats().TotalDeviceBufferBytes
	_ = sLive.Close()
	if v.Stats().TotalDeviceBufferBytes > beforeClose-uint64(hA.DeviceBytes()) {
		t.Fatalf("Vulkan adapter buffer leaked after last leased session closed")
	}
}
