//go:build linux && (amd64 || arm64)

package cuda

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"os"
	"slices"
	"testing"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

func TestRecurrentMoECUDADFlash2ParityAndLifecycle(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	const (
		hidden      = 2048
		expertWidth = 512
		sharedWidth = 512
		numExperts  = 256
		topK        = 8
		numLayers   = 4 // layers 0,1,2 DeltaNet, layer 3 IndexedAttention
		streams     = 4
		rank        = 256
		keyHeads    = 16
		valueHeads  = 32
		deltaW      = 128
		attnHeads   = 16
		kvHeads     = 2
		attnW       = 256
		rotaryHalf  = 32
		maxVisible  = 256
		vocabSize   = 2048
		prefillToks = 64
		pleKernel   = 4
		pleNGram    = 3
	)
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	rng := rand.New(rand.NewSource(777))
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
			scales[i] = 0.004 + 0.004*rng.Float32()
		}
		return backend.Q4Projection{Rows: rows, Cols: cols, Codes: codes, Scales: scales}
	}
	bf16 := func(n int, scale float32) []byte {
		out := make([]byte, 2*n)
		for i := range n {
			bits := math.Float32bits((rng.Float32()*2 - 1) * scale)
			binary.LittleEndian.PutUint16(out[2*i:], uint16(bits>>16))
		}
		return out
	}
	dfBF16Mat := func(rows, cols int, scale float32) backend.RecurrentMoEDFlashMatrix {
		return backend.RecurrentMoEDFlashMatrix{Rows: rows, Cols: cols, BF16: bf16(rows*cols, scale)}
	}
	dfQ4Mat := func(rows, cols int) backend.RecurrentMoEDFlashMatrix {
		return backend.RecurrentMoEDFlashMatrix{Rows: rows, Cols: cols, Q4: q4(rows, cols)}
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
				binary.LittleEndian.PutUint32(bank[base+i:], math.Float32bits(0.015+0.015*rng.Float32()))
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

	m, err := NewResidentExperts(context.Background(), 0, hidden, expertWidth, topK, numLayers, numExperts,
		packing, spec, func(layer int, down bool) ([]byte, error) {
			if down {
				return downBanks[layer], nil
			}
			return gateBanks[layer], nil
		}, 1)
	if err != nil {
		t.Fatalf("NewResidentExperts: %v", err)
	}
	defer m.Close()

	if err := m.EnableRoutedDecodeGraph(); err != nil {
		t.Fatalf("EnableRoutedDecodeGraph: %v", err)
	}
	if err := m.EnableTQ3Prefill(prefillToks); err != nil {
		t.Fatalf("EnableTQ3Prefill: %v", err)
	}
	vocab := q4(vocabSize, hidden)
	if err := m.LoadQ4VocabHead(vocabSize, hidden, vocab.Codes, vocab.Scales); err != nil {
		t.Fatalf("LoadQ4VocabHead: %v", err)
	}
	width := streams * hidden
	mixWeights := func(withInject bool) backend.ResidualMixWeights {
		w := backend.ResidualMixWeights{
			Streams: streams,
			Epsilon: 1e-6,
			Norm:    normVec(width),
			Down:    q4(rank, width),
			Up:      q4(width, rank),
		}
		if withInject {
			w.Injection = vec(width*streams, 0.05)
		}
		return w
	}
	for l := range numLayers {
		if err := m.LoadResidualMix(l, false, mixWeights(true)); err != nil {
			t.Fatalf("LoadResidualMix(%d, attn): %v", l, err)
		}
		if err := m.LoadResidualMix(l, true, mixWeights(true)); err != nil {
			t.Fatalf("LoadResidualMix(%d, mlp): %v", l, err)
		}
		if err := m.LoadPrefillRouterBF16(l, bf16(numExperts*hidden, 0.05)); err != nil {
			t.Fatalf("LoadPrefillRouterBF16(%d): %v", l, err)
		}
		if err := m.LoadSharedExpertBF16(l, backend.SharedExpertBF16Weights{
			Width: sharedWidth,
			Gate:  bf16(sharedWidth*hidden, 0.05),
			Up:    bf16(sharedWidth*hidden, 0.05),
			Down:  bf16(hidden*sharedWidth, 0.05),
			Score: bf16(hidden, 0.05),
		}); err != nil {
			t.Fatalf("LoadSharedExpertBF16(%d): %v", l, err)
		}
		if l < 3 {
			qkvRows := (2*keyHeads + valueHeads) * deltaW
			if err := m.LoadDeltaNetPrefillLayer(l, backend.DeltaNetPrefillWeights{
				KeyHeads:         keyHeads,
				ValueHeads:       valueHeads,
				KeyWidth:         deltaW,
				ValueWidth:       deltaW,
				ConvolutionWidth: 4,
				Epsilon:          1e-6,
				QKV:              q4(qkvRows, hidden),
				Z:                q4(valueHeads*deltaW, hidden),
				A:                q4(valueHeads, hidden),
				B:                q4(valueHeads, hidden),
				Output:           q4(hidden, valueHeads*deltaW),
				Convolution:      vec(4*qkvRows, 0.1),
				DecayLog:         vec(valueHeads, 0.2),
				TimeBias:         vec(valueHeads, 0.1),
				Norm:             normVec(deltaW),
			}); err != nil {
				t.Fatalf("LoadDeltaNetPrefillLayer(%d): %v", l, err)
			}
		} else {
			if err := m.LoadIndexedAttention(l, backend.IndexedAttentionWeights{
				Heads:      attnHeads,
				KVHeads:    kvHeads,
				Width:      attnW,
				RotaryHalf: rotaryHalf,
				MaxVisible: maxVisible,
				Epsilon:    1e-6,
				Q:          q4(2*attnHeads*attnW, hidden),
				K:          q4(kvHeads*attnW, hidden),
				V:          q4(kvHeads*attnW, hidden),
				Output:     q4(hidden, attnHeads*attnW),
				QueryNorm:  normVec(attnW),
				KeyNorm:    normVec(attnW),
			}); err != nil {
				t.Fatalf("LoadIndexedAttention(%d): %v", l, err)
			}
		}
	}
	if err := m.LoadGreedyReadout(mixWeights(false)); err != nil {
		t.Fatalf("LoadGreedyReadout: %v", err)
	}

	// Build a 2-layer synthetic DFlash2 model tapping target layers [0, 2] (-> tapLayer [1, 3]).
	const (
		dfNumLayers = 2
		dfHeads     = 16
		dfKVHeads   = 8
		dfHeadDim   = 128
		dfInter     = 1024
		dfWindow    = 64
		dfConvK     = 2
		dfConvG     = 64
		dfSelRank   = 256
		dfSelTopK   = 16
	)
	dfCfg := backend.RecurrentMoEDFlashConfig{
		HiddenSize:       hidden,
		NumLayers:        dfNumLayers,
		NumHeads:         dfHeads,
		NumKVHeads:       dfKVHeads,
		HeadDim:          dfHeadDim,
		IntermediateSize: dfInter,
		RMSNormEps:       1e-6,
		RoPETheta:        1000000.0,
		SlidingWindow:    dfWindow,
		BlockSize:        8,
		MaskTokenID:      1,
		TargetLayerIDs:   []int{0, 2},
		IsCausal:         true,
		ConvKernelSize:   dfConvK,
		ConvGroupSize:    dfConvG,
		SelectorRank:     dfSelRank,
		SelectorTopK:     dfSelTopK,
	}
	convDeltaRows := 2 * dfConvK * (hidden / dfConvG)
	dfWeights := backend.RecurrentMoEDFlashWeights{
		Config:             dfCfg,
		FC:                 dfBF16Mat(hidden, len(dfCfg.TargetLayerIDs)*hidden, 0.03),
		HiddenNorm:         normVec(hidden),
		FinalNorm:          normVec(hidden),
		SelectorHiddenProj: dfBF16Mat(dfSelRank, hidden, 0.03),
		Layers:             make([]backend.RecurrentMoEDFlashLayerWeights, dfNumLayers),
	}
	for l := range dfNumLayers {
		// Layer 0 BF16, Layer 1 Q4 to test both weight paths in one test!
		if l == 0 {
			dfWeights.Layers[l] = backend.RecurrentMoEDFlashLayerWeights{
				InputNorm:    normVec(hidden),
				PostAttnNorm: normVec(hidden),
				QNorm:        normVec(dfHeadDim),
				KNorm:        normVec(dfHeadDim),
				AttnConvBase: vec(2*dfConvK*hidden, 0.25),
				AttnConvProj: dfBF16Mat(convDeltaRows, hidden, 0.03),
				MLPConvBase:  vec(2*dfConvK*hidden, 0.25),
				MLPConvProj:  dfBF16Mat(convDeltaRows, hidden, 0.03),
				QProj:        dfBF16Mat(dfHeads*dfHeadDim, hidden, 0.03),
				KProj:        dfBF16Mat(dfKVHeads*dfHeadDim, hidden, 0.03),
				VProj:        dfBF16Mat(dfKVHeads*dfHeadDim, hidden, 0.03),
				OProj:        dfBF16Mat(hidden, dfHeads*dfHeadDim, 0.03),
				GateProj:     dfBF16Mat(dfInter, hidden, 0.03),
				UpProj:       dfBF16Mat(dfInter, hidden, 0.03),
				DownProj:     dfBF16Mat(hidden, dfInter, 0.03),
			}
		} else {
			dfWeights.Layers[l] = backend.RecurrentMoEDFlashLayerWeights{
				InputNorm:    normVec(hidden),
				PostAttnNorm: normVec(hidden),
				QNorm:        normVec(dfHeadDim),
				KNorm:        normVec(dfHeadDim),
				AttnConvBase: vec(2*dfConvK*hidden, 0.25),
				AttnConvProj: dfQ4Mat(convDeltaRows, hidden),
				MLPConvBase:  vec(2*dfConvK*hidden, 0.25),
				MLPConvProj:  dfQ4Mat(convDeltaRows, hidden),
				QProj:        dfQ4Mat(dfHeads*dfHeadDim, hidden),
				KProj:        dfQ4Mat(dfKVHeads*dfHeadDim, hidden),
				VProj:        dfQ4Mat(dfKVHeads*dfHeadDim, hidden),
				OProj:        dfQ4Mat(hidden, dfHeads*dfHeadDim),
				GateProj:     dfQ4Mat(dfInter, hidden),
				UpProj:       dfQ4Mat(dfInter, hidden),
				DownProj:     dfQ4Mat(hidden, dfInter),
			}
		}
	}
	if err := m.LoadRecurrentMoEDFlash(dfWeights); err != nil {
		t.Fatalf("LoadRecurrentMoEDFlash: %v", err)
	}

	rawSess, err := m.StartZeroDeltaNetDecode([]int{0, 1, 2})
	if err != nil {
		t.Fatalf("StartZeroDeltaNetDecode: %v", err)
	}
	defer rawSess.Close()
	sess := rawSess.(*deltaNetDecodeSession)
	if ok, err := sess.LoadIndexedAttentionContext([]backend.IndexedAttentionBoundary{{Layer: 3}}, 64); err != nil || !ok {
		t.Fatalf("LoadIndexedAttentionContext: ok=%v err=%v", ok, err)
	}
	if ok, err := sess.StartRoutedDecode(nil, true); err != nil || !ok {
		t.Fatalf("StartRoutedDecode: ok=%v err=%v", ok, err)
	}
	if ok, err := sess.StartResidentPrefill(); err != nil || !ok {
		t.Fatalf("StartResidentPrefill: ok=%v err=%v", ok, err)
	}
	if ok, err := sess.StartResidentDFlash(); err != nil || !ok {
		t.Fatalf("StartResidentDFlash: ok=%v err=%v", ok, err)
	}

	// 1. Prefill 10 tokens -> should populate DFlash2 ring KV to pos=10.
	const promptLen = 10
	promptIn := vec(promptLen*hidden, 0.2)
	promptRot := vec(promptLen*2*rotaryHalf, 0.5)
	lastStreams := make([]float32, width)
	if err := sess.ForwardResidentPrefill(lastStreams, promptIn, promptRot, nil); err != nil {
		t.Fatalf("ForwardResidentPrefill: %v", err)
	}
	if sess.dflash.pos != promptLen {
		t.Fatalf("after prefill: dflash.pos=%d want %d", sess.dflash.pos, promptLen)
	}

	// 2. Draft 7 tokens -> verify top-K ids, logits, and GPU-projected selector hidden shape [7*256].
	anchor := vec(hidden, 0.2)
	mask := vec(hidden, 0.2)
	candIDs, candLogits, predHidden, err := sess.DraftResidentDFlash(anchor, mask, 7)
	if err != nil {
		t.Fatalf("DraftResidentDFlash(1): %v", err)
	}
	if len(candIDs) != 7*dfSelTopK || len(candLogits) != 7*dfSelTopK || len(predHidden) != 7*dfSelRank {
		t.Fatalf("unexpected DFlash2 draft shapes: ids=%d logits=%d hidden=%d", len(candIDs), len(candLogits), len(predHidden))
	}
	for i, v := range candLogits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite candLogits[%d]=%v", i, v)
		}
	}
	for i, v := range predHidden {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite predHidden[%d]=%v", i, v)
		}
	}

	// 3. Verify 8-token block (partial accept + rollback) -> defers pending commit!
	verifyIn := vec(8*hidden, 0.2)
	verifyRot := vec(8*2*rotaryHalf, 0.5)
	// Force mismatch on draft[2] (using invalid/unlikely token IDs) to exercise rollback.
	draftToks := []int32{0, 1, 2, 3, 4, 5, 6}
	accepted, err := sess.VerifyResidentDraft(verifyIn, verifyRot, nil, draftToks)
	if err != nil {
		t.Fatalf("VerifyResidentDraft(n=8): %v", err)
	}
	if len(accepted) < 1 {
		t.Fatalf("expected >=1 accepted token from VerifyResidentDraft, got %d", len(accepted))
	}
	wantPos := promptLen + len(accepted)
	if sess.indexedPosition() != wantPos {
		t.Fatalf("kvPos=%d want %d", sess.indexedPosition(), wantPos)
	}
	if sess.dflash.pendingCount == 0 {
		if sess.dflash.pos != wantPos || m.pendingDFlash != nil {
			t.Fatalf("expected overlapped eager commit pos=%d, got pos=%d pending=%v", wantPos, sess.dflash.pos, m.pendingDFlash)
		}
	} else if sess.dflash.pendingCount != len(accepted) || m.pendingDFlash != sess {
		t.Fatalf("expected deferred pendingCount=%d, got %d", len(accepted), sess.dflash.pendingCount)
	}

	// 4. Clone session while pendingDFlash is active -> MUST flush pending taps & copy ring KV identically!
	clonedRaw, err := sess.Clone()
	if err != nil {
		t.Fatalf("Clone: %v", err)
	}
	defer clonedRaw.Close()
	cloned := clonedRaw.(*deltaNetDecodeSession)
	if sess.dflash.pos != wantPos || cloned.dflash == nil || cloned.dflash.pos != wantPos {
		t.Fatalf("Clone DFlash2 pos mismatch: src=%d dst=%v", sess.dflash.pos, cloned.dflash)
	}

	// Draft from both original and clone with identical inputs -> MUST produce bit-identical outputs!
	ids1, log1, hid1, err := sess.DraftResidentDFlash(anchor, mask, 7)
	if err != nil {
		t.Fatalf("DraftResidentDFlash(src): %v", err)
	}
	ids2, log2, hid2, err := cloned.DraftResidentDFlash(anchor, mask, 7)
	if err != nil {
		t.Fatalf("DraftResidentDFlash(clone): %v", err)
	}
	for i := range ids1 {
		if ids1[i] != ids2[i] || log1[i] != log2[i] {
			t.Fatalf("Clone DFlash2 draft mismatch at %d: src=(%d,%v) clone=(%d,%v)", i, ids1[i], log1[i], ids2[i], log2[i])
		}
	}
	for i := range hid1 {
		if hid1[i] != hid2[i] {
			t.Fatalf("Clone DFlash2 predHidden mismatch at %d: %v vs %v", i, hid1[i], hid2[i])
		}
	}

	// 5. Exercise single-token routed decode on src -> advances dflash.pos by 1.
	stepStreams := make([]float32, width)
	copy(stepStreams, lastStreams)
	stepRot := vec(2*rotaryHalf, 0.5)
	if _, err := sess.ForwardRoutedDecodeGreedy(stepStreams, stepRot, nil); err != nil {
		t.Fatalf("ForwardRoutedDecodeGreedy: %v", err)
	}
	if sess.dflash.pos != wantPos+1 {
		t.Fatalf("after single-token decode: dflash.pos=%d want %d", sess.dflash.pos, wantPos+1)
	}

	// 6. CopyFrom(src -> clone) -> clone's DFlash2 state must match src again!
	if err := cloned.CopyFrom(sess); err != nil {
		t.Fatalf("CopyFrom: %v", err)
	}
	ids3, log3, hid3, err := sess.DraftResidentDFlash(anchor, mask, 5)
	if err != nil {
		t.Fatalf("DraftResidentDFlash(src after step): %v", err)
	}
	ids4, log4, hid4, err := cloned.DraftResidentDFlash(anchor, mask, 5)
	if err != nil {
		t.Fatalf("DraftResidentDFlash(clone after CopyFrom): %v", err)
	}
	for i := range ids3 {
		if ids3[i] != ids4[i] || log3[i] != log4[i] {
			t.Fatalf("CopyFrom DFlash2 draft mismatch at %d: (%d,%v) vs (%d,%v)", i, ids3[i], log3[i], ids4[i], log4[i])
		}
	}
	for i := range hid3 {
		if hid3[i] != hid4[i] {
			t.Fatalf("CopyFrom DFlash2 hidden mismatch at %d: %v vs %v", i, hid3[i], hid4[i])
		}
	}

	// 7. Verify direct commitDFlashContextLocked + forwardDFlashBlockLocked with window wrap (> dfWindow).
	ctxTaps := vec(70*len(dfCfg.TargetLayerIDs)*hidden, 0.1)
	if err := m.r.withContext(func() error {
		// Commit 64 + 6 tokens in two chunks to test both chunking and sliding-window wrap.
		if err := routedCUDAError("upload test taps", m.r.d.upload(m.dflash.tapBuf, unsafe.Pointer(&ctxTaps[0]), uintptr(4*64*len(dfCfg.TargetLayerIDs)*hidden))); err != nil {
			return err
		}
		if err := m.commitDFlashContextLocked(sess, 0, 64); err != nil {
			return err
		}
		if err := routedCUDAError("upload test taps 2", m.r.d.upload(m.dflash.tapBuf, unsafe.Pointer(&ctxTaps[64*len(dfCfg.TargetLayerIDs)*hidden]), uintptr(4*6*len(dfCfg.TargetLayerIDs)*hidden))); err != nil {
			return err
		}
		if err := m.commitDFlashContextLocked(sess, 64, 6); err != nil {
			return err
		}
		if err := m.forwardDFlashBlockLocked(sess, 70, 8); err != nil {
			return err
		}
		return routedCUDAError("download wrap predOut", m.r.d.download(unsafe.Pointer(&m.dflash.hostPredOut[0]), m.dflash.predOut, uintptr(4*8*hidden)))
	}); err != nil {
		t.Fatalf("window wrap DFlash2 check: %v", err)
	}
	for i, v := range m.dflash.hostPredOut[:8*hidden] {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite wrap predOut[%d]=%v", i, v)
		}
	}

	// 8. Verify bit-for-bit parity of fused TC8 VocabHead Greedy & Top-16 kernels across tokens={2,5,7,8}.
	for _, toks := range []int{2, 5, 7, 8} {
		inVec := vec(toks*hidden, 0.35)
		if err := m.r.withContext(func() error {
			inAddr := m.dflash.predOut
			if err := routedCUDAError("upload vocab test input", m.r.d.upload(inAddr, unsafe.Pointer(&inVec[0]), uintptr(4*len(inVec)))); err != nil {
				return err
			}
			quantized, qErr := m.delta.quantizeInput(m.r, inAddr, hidden, toks)
			if qErr != nil || !quantized {
				t.Fatalf("quantizeInput(%d): ok=%v err=%v", toks, quantized, qErr)
			}
			if err := m.delta.project(m.r, m.vocabWeights, inAddr, m.dflash.logits, vocabSize, hidden, toks, true); err != nil {
				return err
			}
			if err := m.enqueueVocabChoices(m.dflash.logits, m.dflash.topkPartial, m.dflash.choices, toks); err != nil {
				return err
			}
			var wantChoices [16]int32
			if err := routedCUDAError("download ref choices", m.r.d.download(unsafe.Pointer(&wantChoices[0]), m.dflash.choices, uintptr(8*toks))); err != nil {
				return err
			}
			if err := m.enqueueVocabGreedyTC8(m.delta.quantized, m.delta.inputScales, m.dflash.topkPartial, m.dflash.choices, toks); err != nil {
				return err
			}
			var gotChoices [16]int32
			if err := routedCUDAError("download tc8 choices", m.r.d.download(unsafe.Pointer(&gotChoices[0]), m.dflash.choices, uintptr(8*toks))); err != nil {
				return err
			}
			for tok := range toks {
				if gotChoices[2*tok] != wantChoices[2*tok] || gotChoices[2*tok+1] != wantChoices[2*tok+1] {
					t.Fatalf("GreedyTC8(toks=%d, tok=%d) mismatch: got=(%d,%d) want=(%d,%d)",
						toks, tok, gotChoices[2*tok], gotChoices[2*tok+1], wantChoices[2*tok], wantChoices[2*tok+1])
				}
			}

			// Now verify Top-16 fused TC8 vs Top-64 reference on first 16 entries.
			if err := m.enqueueVocabTopK(m.dflash.logits, m.dflash.topkPartial, m.dflash.topkOut, m.dflash.choices, toks); err != nil {
				return err
			}
			wantTop64 := make([]uint32, toks*residentVocabTopKWords)
			if err := routedCUDAError("download ref top64", m.r.d.download(unsafe.Pointer(&wantTop64[0]), m.dflash.topkOut, uintptr(4*len(wantTop64)))); err != nil {
				return err
			}
			if err := m.enqueueVocabTopK16TC8(m.delta.quantized, m.delta.inputScales, m.dflash.topk16Partial, m.dflash.topk16Out, toks); err != nil {
				return err
			}
			gotTop16 := make([]uint32, toks*residentVocabTopK16OutWords)
			if err := routedCUDAError("download tc8 top16", m.r.d.download(unsafe.Pointer(&gotTop16[0]), m.dflash.topk16Out, uintptr(4*len(gotTop16)))); err != nil {
				return err
			}
			for tok := range toks {
				wBase := tok * residentVocabTopKWords
				gBase := tok * residentVocabTopK16OutWords
				for j := range 16 {
					if gotTop16[gBase+j] != wantTop64[wBase+j] || gotTop16[gBase+16+j] != wantTop64[wBase+64+j] {
						t.Fatalf("TopK16TC8(toks=%d, tok=%d, j=%d) mismatch: got=(%d,%v) want=(%d,%v)",
							toks, tok, j, int32(gotTop16[gBase+j]), math.Float32frombits(gotTop16[gBase+16+j]),
							int32(wantTop64[wBase+j]), math.Float32frombits(wantTop64[wBase+64+j]))
					}
				}
			}
			return nil
		}); err != nil {
			t.Fatalf("vocab fused TC8 check(toks=%d): %v", toks, err)
		}
	}
	t.Logf("CUDA DFlash2 full lifecycle + BF16/Q4 + verify(n=8) + rollback + Clone + CopyFrom + window-wrap + GreedyTC8 + TopK16TC8 PASS (accepted=%d)", len(accepted))
}

func TestRecurrentMoECUDAShadowPingPongVerifyN8(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	runShadowPingPongParityTest(t, 512)
}

func TestRecurrentMoECUDAPingPongOverflowAllocationParity(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	runShadowPingPongParityTest(t, 10)
}

func runShadowPingPongParityTest(t *testing.T, prefillToks int) {
	t.Helper()
	runSequence := func(pingPong bool) ([]int32, []int32, []int32, error) {
		if pingPong {
			_ = os.Unsetenv("EOS_RECURRENT_MOE_PING_PONG")
		} else {
			t.Setenv("EOS_RECURRENT_MOE_PING_PONG", "0")
		}
		const (
			hidden      = 512
			expertWidth = 128
			sharedWidth = 128
			numExperts  = 32
			topK        = 4
			numLayers   = 4
			streams     = 4
			rank        = 128
			keyHeads    = 2
			valueHeads  = 4
			deltaW      = 128
			attnHeads   = 4
			kvHeads     = 2
			attnW       = 128
			rotaryHalf  = 32
			maxVisible  = 128
			vocabSize   = 512
		)
		spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 91).Spec()
		rng := rand.New(rand.NewSource(9191))
		vec := func(n int, scale float32) []float32 {
			out := make([]float32, n)
			for i := range out {
				out[i] = (rng.Float32()*2 - 1) * scale
			}
			return out
		}
		normVec := func(n int) []float32 {
			out := vec(n, 0.1)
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
				scales[i] = 0.01 + 0.01*rng.Float32()
			}
			return backend.Q4Projection{Rows: rows, Cols: cols, Codes: codes, Scales: scales}
		}
		bf16 := func(n int, scale float32) []byte {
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
		for l := range numLayers {
			gateBanks[l] = expertBank(2*expertWidth, hidden)
			downBanks[l] = expertBank(hidden, expertWidth)
		}
		m, err := NewResidentExperts(context.Background(), 0, hidden, expertWidth, topK, numLayers, numExperts, packing, spec,
			func(layer int, down bool) ([]byte, error) {
				if down {
					return downBanks[layer], nil
				}
				return gateBanks[layer], nil
			}, 1)
		if err != nil {
			return nil, nil, nil, err
		}
		defer m.Close()
		if err := m.EnableRoutedDecodeGraph(); err != nil {
			return nil, nil, nil, err
		}
		if err := m.EnableTQ3Prefill(prefillToks); err != nil {
			return nil, nil, nil, err
		}
		vocab := q4(vocabSize, hidden)
		if err := m.LoadQ4VocabHead(vocabSize, hidden, vocab.Codes, vocab.Scales); err != nil {
			return nil, nil, nil, err
		}
		mixWeights := func(withInject bool) backend.ResidualMixWeights {
			w := backend.ResidualMixWeights{
				Streams: streams, Epsilon: 1e-6, Norm: normVec(streams * hidden),
				Down: q4(rank, streams*hidden), Up: q4(streams*hidden, rank),
			}
			if withInject {
				w.Injection = vec(streams*streams*hidden, 0.05)
			}
			return w
		}
		for l := range numLayers {
			if err := m.LoadResidualMix(l, false, mixWeights(true)); err != nil {
				return nil, nil, nil, err
			}
			if err := m.LoadResidualMix(l, true, mixWeights(true)); err != nil {
				return nil, nil, nil, err
			}
			if err := m.LoadPrefillRouterBF16(l, bf16(numExperts*hidden, 0.05)); err != nil {
				return nil, nil, nil, err
			}
			if err := m.LoadSharedExpertBF16(l, backend.SharedExpertBF16Weights{
				Width: sharedWidth, Gate: bf16(sharedWidth*hidden, 0.05), Up: bf16(sharedWidth*hidden, 0.05),
				Down: bf16(hidden*sharedWidth, 0.05), Score: bf16(hidden, 0.05),
			}); err != nil {
				return nil, nil, nil, err
			}
			if l < 3 {
				qkvRows := (2*keyHeads + valueHeads) * deltaW
				if err := m.LoadDeltaNetPrefillLayer(l, backend.DeltaNetPrefillWeights{
					KeyHeads: keyHeads, ValueHeads: valueHeads, KeyWidth: deltaW, ValueWidth: deltaW,
					ConvolutionWidth: 4, Epsilon: 1e-6,
					QKV: q4(qkvRows, hidden), Z: q4(valueHeads*deltaW, hidden),
					A: q4(valueHeads, hidden), B: q4(valueHeads, hidden), Output: q4(hidden, valueHeads*deltaW),
					Convolution: vec(4*qkvRows, 0.1), DecayLog: vec(valueHeads, 0.2), TimeBias: vec(valueHeads, 0.1), Norm: normVec(deltaW),
				}); err != nil {
					return nil, nil, nil, err
				}
			} else {
				if err := m.LoadIndexedAttention(l, backend.IndexedAttentionWeights{
					Heads: attnHeads, KVHeads: kvHeads, Width: attnW, RotaryHalf: rotaryHalf, MaxVisible: maxVisible, Epsilon: 1e-6,
					Q: q4(2*attnHeads*attnW, hidden), K: q4(kvHeads*attnW, hidden), V: q4(kvHeads*attnW, hidden),
					Output: q4(hidden, attnHeads*attnW), QueryNorm: normVec(attnW), KeyNorm: normVec(attnW),
				}); err != nil {
					return nil, nil, nil, err
				}
			}
		}
		if err := m.LoadGreedyReadout(mixWeights(false)); err != nil {
			return nil, nil, nil, err
		}
		raw, err := m.StartZeroDeltaNetDecode([]int{0, 1, 2})
		if err != nil {
			return nil, nil, nil, err
		}
		defer raw.Close()
		sess := raw.(*deltaNetDecodeSession)
		if ok, err := sess.LoadIndexedAttentionContext([]backend.IndexedAttentionBoundary{{Layer: 3}}, 32); err != nil || !ok {
			return nil, nil, nil, fmt.Errorf("LoadIndexedAttentionContext: ok=%v err=%v", ok, err)
		}
		if ok, err := sess.StartRoutedDecode(nil, true); err != nil || !ok {
			return nil, nil, nil, fmt.Errorf("StartRoutedDecode: ok=%v err=%v", ok, err)
		}
		if ok, err := sess.StartResidentPrefill(); err != nil || !ok {
			return nil, nil, nil, fmt.Errorf("StartResidentPrefill: ok=%v err=%v", ok, err)
		}

		// Step 1: exercise n=6 partial accept (runs shadowGraph[6] + shadowRollback[6])
		in6 := vec(6*hidden, 0.25)
		rot6 := vec(6*2*rotaryHalf, 0.4)
		acc1, err := sess.VerifyResidentDraft(in6, rot6, nil, []int32{0, 1, 2, 3, 4})
		if err != nil {
			return nil, nil, nil, err
		}
		// Force an exact full-accept round using the model's own predicted sequence when n=6 rejected early:
		// First check single-token / multi-round transitions including partial rollback on bank=1 and Clone().
		in4 := vec(4*hidden, 0.2)
		rot4 := vec(4*2*rotaryHalf, 0.4)
		// Run once to learn exact greedy tokens for full-accept test
		var probeDraft [5]int32
		if sess2, err2 := sess.Clone(); err2 == nil {
			ds2 := sess2.(*deltaNetDecodeSession)
			// Find exact sequential tokens from sess state using 1-token steps!
			for k := range 5 {
				st := make([]float32, streams*hidden)
				for sIdx := range streams {
					copy(st[sIdx*hidden:], in6[k*hidden:(k+1)*hidden])
				}
				tok, errT := ds2.ForwardRoutedDecodeGreedy(st, rot6[k*2*rotaryHalf:(k+1)*2*rotaryHalf], nil)
				if errT != nil {
					_ = sess2.Close()
					return nil, nil, nil, errT
				}
				probeDraft[k] = tok
			}
			_ = sess2.Close()
		}
		// Verify another n=6 with exact matching draft so committed == 6 triggers pingPongBank ^= 1!
		accFull, err := sess.VerifyResidentDraft(in6, rot6, nil, probeDraft[:])
		if err != nil {
			return nil, nil, nil, err
		}
		if pingPong && sess.draft != nil {
			if !sess.draft.pingPongEnabled {
				t.Fatalf("expected pingPongEnabled=true in shadow test (prefillToks=%d)", prefillToks)
			}
			if sess.draft.logits != 0 {
				t.Fatalf("expected unused draft logits buffer skipped under vocabGreedyTC8, got logits=%d", sess.draft.logits)
			}
			if len(accFull) != 6 || sess.draft.pingPongBank != 1 {
				t.Fatalf("expected len(accFull)=6 and pingPongBank=1, got len=%d bank=%d", len(accFull), sess.draft.pingPongBank)
			}
		}
		// Verify n=8 with mismatch at idx=3 while pingPongBank == 1 -> partial shadow rollback!
		in8 := vec(8*hidden, 0.2)
		rot8 := vec(8*2*rotaryHalf, 0.4)
		draft8 := []int32{probeDraft[0], probeDraft[1], 999999, 0, 1, 2, 3}
		acc2, err := sess.VerifyResidentDraft(in8, rot8, nil, draft8)
		if err != nil {
			return nil, nil, nil, err
		}
		// Follow with single-token decode (triggers syncPingPongToPrimary!)
		st1 := make([]float32, streams*hidden)
		for sIdx := range streams {
			copy(st1[sIdx*hidden:], in4[:hidden])
		}
		tokAfter, err := sess.ForwardRoutedDecodeGreedy(st1, rot4[:2*rotaryHalf], nil)
		if err != nil {
			return nil, nil, nil, err
		}
		return acc1, append(accFull, acc2...), []int32{tokAfter}, nil
	}

	got1, got2, got3, err := runSequence(true)
	if err != nil {
		t.Fatalf("pingPong run: %v", err)
	}
	want1, want2, want3, err := runSequence(false)
	if err != nil {
		t.Fatalf("legacy run: %v", err)
	}
	for i := range want1 {
		if got1[i] != want1[i] {
			t.Fatalf("acc1[%d]: got=%d want=%d", i, got1[i], want1[i])
		}
	}
	if len(got2) != len(want2) {
		t.Fatalf("acc2 len: got=%d want=%d", len(got2), len(want2))
	}
	for i := range want2 {
		if got2[i] != want2[i] {
			t.Fatalf("acc2[%d]: got=%d want=%d", i, got2[i], want2[i])
		}
	}
	if got3[0] != want3[0] {
		t.Fatalf("tokAfter: got=%d want=%d", got3[0], want3[0])
	}
	t.Logf("Shadow-Bank DeltaNet Verify (n=6 full accept + n=8 partial rollback + sync) 100%% bit-exact PASS (got3=%d)", got3[0])
}

func TestRecurrentMoECUDADFlash2GPUSelectorAndShortVocab(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	const (
		hidden      = 512
		expertWidth = 256
		topKExperts = 4
		numLayers   = 2
		numExperts  = 8
		vocabSize   = 1024
		blockSize   = 8
		dfRank      = 64
		dfTopK      = 16
	)
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	rng := rand.New(rand.NewSource(8080))
	vec := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = (rng.Float32()*2 - 1) * scale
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
	bf16 := func(n int, scale float32) []byte {
		out := make([]byte, 2*n)
		for i := range n {
			bits := math.Float32bits((rng.Float32()*2 - 1) * scale)
			binary.LittleEndian.PutUint16(out[2*i:], uint16(bits>>16))
		}
		return out
	}
	dfBF16Mat := func(rows, cols int, scale float32) backend.RecurrentMoEDFlashMatrix {
		return backend.RecurrentMoEDFlashMatrix{Rows: rows, Cols: cols, BF16: bf16(rows*cols, scale)}
	}

	packing := backend.ExpertTQ3
	gatePage := packing.MatrixBytes(2*expertWidth, hidden)
	downPage := packing.MatrixBytes(hidden, expertWidth)
	m, err := NewResidentExperts(context.Background(), 0, hidden, expertWidth, topKExperts, numLayers, numExperts,
		packing, spec, func(_ int, down bool) ([]byte, error) {
			if down {
				return make([]byte, numExperts*downPage), nil
			}
			return make([]byte, numExperts*gatePage), nil
		}, 1)
	if err != nil {
		t.Fatalf("NewResidentExperts: %v", err)
	}
	defer m.Close()
	if err := m.EnableTQ3Prefill(32); err != nil {
		t.Fatalf("EnableTQ3Prefill: %v", err)
	}
	if err := m.EnableRoutedDecodeGraph(); err != nil {
		t.Fatalf("EnableRoutedDecodeGraph: %v", err)
	}
	qkvRows := (2*4 + 8) * 128
	if err := m.LoadDeltaNetPrefillLayer(0, backend.DeltaNetPrefillWeights{
		KeyHeads: 4, ValueHeads: 8, KeyWidth: 128, ValueWidth: 128, ConvolutionWidth: 4, Epsilon: 1e-6,
		QKV: q4(qkvRows, hidden), Z: q4(8*128, hidden), A: q4(8, hidden), B: q4(8, hidden),
		Output: q4(hidden, 8*128), Convolution: make([]float32, 4*qkvRows), DecayLog: vec(8, 0.1), TimeBias: vec(8, 0.1), Norm: vec(128, 0.1),
	}); err != nil {
		t.Fatalf("LoadDeltaNetPrefillLayer: %v", err)
	}
	vocab := q4(vocabSize, hidden)
	if err := m.LoadQ4VocabHead(vocabSize, hidden, vocab.Codes, vocab.Scales); err != nil {
		t.Fatalf("LoadQ4VocabHead: %v", err)
	}

	dfCfg := backend.RecurrentMoEDFlashConfig{
		HiddenSize: hidden, IntermediateSize: 256, NumLayers: 1, NumHeads: 4, NumKVHeads: 2, HeadDim: 64,
		RMSNormEps: 1e-6, RoPETheta: 10000, BlockSize: blockSize, SlidingWindow: 64,
		ConvKernelSize: 0, ConvGroupSize: 16, TargetLayerIDs: []int{0},
		SelectorRank: dfRank, SelectorTopK: dfTopK, OutputMultiplier: 1.0, MaskTokenID: 1,
	}
	w := backend.RecurrentMoEDFlashWeights{
		Config:             dfCfg,
		FC:                 dfBF16Mat(hidden, hidden, 0.05),
		HiddenNorm:         vec(hidden, 0.5),
		FinalNorm:          vec(hidden, 0.5),
		SelectorHiddenProj: dfBF16Mat(dfRank, hidden, 0.1),
		Layers: []backend.RecurrentMoEDFlashLayerWeights{{
			InputNorm: vec(hidden, 0.5), PostAttnNorm: vec(hidden, 0.5),
			QNorm: vec(64, 0.5), KNorm: vec(64, 0.5),
			QProj: dfBF16Mat(256, hidden, 0.05), KProj: dfBF16Mat(128, hidden, 0.05),
			VProj: dfBF16Mat(128, hidden, 0.05), OProj: dfBF16Mat(hidden, 256, 0.05),
			GateProj: dfBF16Mat(256, hidden, 0.05), UpProj: dfBF16Mat(256, hidden, 0.05), DownProj: dfBF16Mat(hidden, 256, 0.05),
		}},
	}
	if err := m.LoadRecurrentMoEDFlash(w); err != nil {
		t.Fatalf("LoadRecurrentMoEDFlash: %v", err)
	}

	predCB := bf16(vocabSize*dfRank, 0.2)
	succCB := bf16(vocabSize*dfRank, 0.2)
	if err := m.LoadRecurrentMoEDFlashSelectorCodebooks(vocabSize, dfRank, dfTopK, 1.0, predCB, succCB); err != nil {
		t.Fatalf("LoadRecurrentMoEDFlashSelectorCodebooks: %v", err)
	}

	raw, err := m.StartZeroDeltaNetDecode([]int{0})
	if err != nil {
		t.Fatalf("StartZeroDeltaNetDecode: %v", err)
	}
	defer raw.Close()
	sess := raw.(*deltaNetDecodeSession)
	if ok, err := sess.StartResidentDFlash(); err != nil || !ok {
		t.Fatalf("StartResidentDFlash: ok=%v err=%v", ok, err)
	}

	cpuSelect := func(anchor int32, candIDs []int32, candLogits, hProj []float32, count int, minProb float32) []int32 {
		bf32 := func(b []byte) float32 {
			return math.Float32frombits(uint32(binary.LittleEndian.Uint16(b)) << 16)
		}
		var out []int32
		prev := anchor
		cumProb := float32(1.0)
		ctx := make([]float32, dfRank)
		scores := make([]float32, dfTopK)
		for slot := range count {
			pRow := predCB[int(prev)*dfRank*2:]
			hp := hProj[slot*dfRank:]
			for r := range dfRank {
				ctx[r] = bf32(pRow[2*r:]) * hp[r]
			}
			bestIdx, bestScore := 0, float32(math.Inf(-1))
			for ci := range dfTopK {
				cid := candIDs[slot*dfTopK+ci]
				sRow := succCB[int(cid)*dfRank*2:]
				var tr float32
				for r := range dfRank {
					tr += ctx[r] * bf32(sRow[2*r:])
				}
				sc := candLogits[slot*dfTopK+ci] + tr
				scores[ci] = sc
				if sc > bestScore {
					bestScore = sc
					bestIdx = ci
				}
			}
			chosen := candIDs[slot*dfTopK+bestIdx]
			out = append(out, chosen)
			prev = chosen
			if minProb > 0 {
				var sumExp float32
				for _, sc := range scores {
					sumExp += float32(math.Exp(float64(sc - bestScore)))
				}
				cumProb *= 1.0 / sumExp
				if slot >= 2 && cumProb < minProb {
					break
				}
			}
		}
		return out
	}

	anchorEmb := vec(hidden, 0.25)
	maskEmb := vec(hidden, 0.25)
	// 1. Full vocab GPU selector vs host DraftResidentDFlash + CPU selector (minProb=0 and 0.4).
	for _, minP := range []float32{0, 0.4} {
		ids, logits, hProj, err := sess.DraftResidentDFlash(anchorEmb, maskEmb, 7)
		if err != nil {
			t.Fatalf("DraftResidentDFlash: %v", err)
		}
		want := cpuSelect(42, ids, logits, hProj, 7, minP)
		got, err := sess.DraftResidentDFlashGreedy(42, anchorEmb, maskEmb, 7, minP)
		if err != nil {
			t.Fatalf("DraftResidentDFlashGreedy(minP=%g): %v", minP, err)
		}
		if len(got) != len(want) {
			t.Fatalf("minP=%g len=%d want %d (got=%v want=%v)", minP, len(got), len(want), got, want)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("minP=%g token[%d]: got=%d want=%d", minP, i, got[i], want[i])
			}
		}
	}

	// 2. Short-Vocab subset packing + remapping parity + lossless target full-vocab check.
	probeVec := vec(hidden, 0.25)
	fullTargetTok, err := m.ForwardGreedyVocabHead(probeVec)
	if err != nil {
		t.Fatalf("ForwardGreedyVocabHead before short vocab: %v", err)
	}
	subMap := make([]int32, 256)
	for i := range subMap {
		subMap[i] = int32((i*73 + 17) % vocabSize)
	}
	if err := m.EnableDFlashShortVocab(subMap); err != nil {
		t.Fatalf("EnableDFlashShortVocab: %v", err)
	}
	// Target VocabHead must remain untouched over all vocabSize rows.
	afterTargetTok, err := m.ForwardGreedyVocabHead(probeVec)
	if err != nil || afterTargetTok != fullTargetTok {
		t.Fatalf("Target VocabHead changed after EnableDFlashShortVocab: got=%d want=%d err=%v", afterTargetTok, fullTargetTok, err)
	}
	idsSub, logitsSub, hProjSub, err := sess.DraftResidentDFlash(anchorEmb, maskEmb, 7)
	if err != nil {
		t.Fatalf("DraftResidentDFlash(shortVocab): %v", err)
	}
	allowed := make(map[int32]bool, len(subMap))
	for _, id := range subMap {
		allowed[id] = true
	}
	for i, id := range idsSub {
		if !allowed[id] {
			t.Fatalf("shortVocab candidate[%d]=%d not in subMap! logit=%g", i, id, logitsSub[i])
		}
	}
	wantSub := cpuSelect(42, idsSub, logitsSub, hProjSub, 7, 0)
	gotSub, err := sess.DraftResidentDFlashGreedy(42, anchorEmb, maskEmb, 7, 0)
	if err != nil {
		t.Fatalf("DraftResidentDFlashGreedy(shortVocab): %v", err)
	}
	if len(gotSub) != len(wantSub) {
		t.Fatalf("shortVocab greedy len=%d want %d", len(gotSub), len(wantSub))
	}
	for i := range wantSub {
		if gotSub[i] != wantSub[i] {
			t.Fatalf("shortVocab greedy[%d]: got=%d want=%d", i, gotSub[i], wantSub[i])
		}
	}
	t.Logf("CUDA DFlash2 Pinned-UVA GPU Selector & Short-Vocab (256->%d) 100%% exact PASS (greedy=%v)", vocabSize, gotSub)
}

func TestRecurrentMoECUDADFlash2OverlapCommitParity(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	runWithOverlap := func(enableOverlap bool, draft []int32, discover bool) ([]int32, []float32, []float32, error) {
		if !enableOverlap {
			t.Setenv("EOS_RECURRENT_MOE_DFLASH_NO_OVERLAP", "1")
		} else {
			t.Setenv("EOS_RECURRENT_MOE_DFLASH_NO_OVERLAP", "0")
		}
		const (
			hidden      = 512
			expertWidth = 256
			topK        = 4
			numLayers   = 4
			numExperts  = 8
			vocabSize   = 512
			rotaryHalf  = 32
			prefillToks = 32
			blockSize   = 8
		)
		spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
		rng := rand.New(rand.NewSource(6060))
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
		bf16 := func(n int, scale float32) []byte {
			out := make([]byte, 2*n)
			for i := range n {
				bits := math.Float32bits((rng.Float32()*2 - 1) * scale)
				binary.LittleEndian.PutUint16(out[2*i:], uint16(bits>>16))
			}
			return out
		}
		packing := backend.ExpertTQ3
		gatePage := packing.MatrixBytes(2*expertWidth, hidden)
		downPage := packing.MatrixBytes(hidden, expertWidth)
		gateBank := make([]byte, numExperts*gatePage)
		downBank := make([]byte, numExperts*downPage)
		_, _ = rng.Read(gateBank[:2*expertWidth*hidden*3/8])
		for i := 2 * expertWidth * hidden * 3 / 8; i < gatePage; i += 4 {
			binary.LittleEndian.PutUint32(gateBank[i:], math.Float32bits(0.02))
		}
		for e := 1; e < numExperts; e++ {
			copy(gateBank[e*gatePage:], gateBank[:gatePage])
			copy(downBank[e*downPage:], downBank[:downPage])
		}
		m, err := NewResidentExperts(context.Background(), 0, hidden, expertWidth, topK, numLayers, numExperts,
			packing, spec, func(_ int, down bool) ([]byte, error) {
				if down {
					return downBank, nil
				}
				return gateBank, nil
			}, 1)
		if err != nil {
			return nil, nil, nil, err
		}
		defer m.Close()
		if err := m.EnableRoutedDecodeGraph(); err != nil {
			return nil, nil, nil, err
		}
		if err := m.EnableTQ3Prefill(prefillToks); err != nil {
			return nil, nil, nil, err
		}
		vocab := q4(vocabSize, hidden)
		if err := m.LoadQ4VocabHead(vocabSize, hidden, vocab.Codes, vocab.Scales); err != nil {
			return nil, nil, nil, err
		}
		mixW := func(inj bool) backend.ResidualMixWeights {
			w := backend.ResidualMixWeights{
				Down: q4(64, 4*hidden), Up: q4(4*hidden, 64), Norm: normVec(4 * hidden),
				Epsilon: 1e-6, Streams: 4,
			}
			if inj {
				w.Injection = vec(16*hidden, 0.1)
			}
			return w
		}
		qkvRows := (2*4 + 8) * 128
		for l := range numLayers {
			if err := m.LoadResidualMix(l, false, mixW(true)); err != nil {
				return nil, nil, nil, err
			}
			if err := m.LoadResidualMix(l, true, mixW(true)); err != nil {
				return nil, nil, nil, err
			}
			if err := m.LoadPrefillRouterBF16(l, bf16(numExperts*hidden, 0.05)); err != nil {
				return nil, nil, nil, err
			}
			if err := m.LoadSharedExpertBF16(l, backend.SharedExpertBF16Weights{
				Gate: bf16(256*hidden, 0.02), Up: bf16(256*hidden, 0.02),
				Down: bf16(hidden*256, 0.02), Score: bf16(hidden, 0.02), Width: 256,
			}); err != nil {
				return nil, nil, nil, err
			}
			if err := m.LoadDeltaNetPrefillLayer(l, backend.DeltaNetPrefillWeights{
				KeyHeads: 4, ValueHeads: 8, KeyWidth: 128, ValueWidth: 128, ConvolutionWidth: 4, Epsilon: 1e-6,
				QKV: q4(qkvRows, hidden), Z: q4(8*128, hidden), A: q4(8, hidden), B: q4(8, hidden),
				Output: q4(hidden, 8*128), Convolution: vec(4*qkvRows, 0.1), DecayLog: vec(8, 0.1), TimeBias: vec(8, 0.1), Norm: vec(128, 0.1),
			}); err != nil {
				return nil, nil, nil, err
			}
		}
		if err := m.LoadGreedyReadout(mixW(false)); err != nil {
			return nil, nil, nil, err
		}
		dfCfg := backend.RecurrentMoEDFlashConfig{
			HiddenSize: hidden, IntermediateSize: 256, NumLayers: 1, NumHeads: 4, NumKVHeads: 2, HeadDim: 64,
			RMSNormEps: 1e-6, RoPETheta: 10000, BlockSize: blockSize, SlidingWindow: 8,
			TargetLayerIDs: []int{1, 2}, SelectorRank: 64, SelectorTopK: 16, OutputMultiplier: 1.0, MaskTokenID: 1,
		}
		if err := m.LoadRecurrentMoEDFlash(backend.RecurrentMoEDFlashWeights{
			Config: dfCfg, FC: backend.RecurrentMoEDFlashMatrix{Rows: hidden, Cols: 2 * hidden, BF16: bf16(hidden*2*hidden, 0.05)},
			HiddenNorm: normVec(hidden), FinalNorm: normVec(hidden),
			SelectorHiddenProj: backend.RecurrentMoEDFlashMatrix{Rows: 64, Cols: hidden, BF16: bf16(64*hidden, 0.05)},
			Layers: []backend.RecurrentMoEDFlashLayerWeights{{
				InputNorm: normVec(hidden), PostAttnNorm: normVec(hidden), QNorm: normVec(64), KNorm: normVec(64),
				QProj: backend.RecurrentMoEDFlashMatrix{Rows: 256, Cols: hidden, BF16: bf16(256*hidden, 0.05)},
				KProj: backend.RecurrentMoEDFlashMatrix{Rows: 128, Cols: hidden, BF16: bf16(128*hidden, 0.05)},
				VProj: backend.RecurrentMoEDFlashMatrix{Rows: 128, Cols: hidden, BF16: bf16(128*hidden, 0.05)},
				OProj: backend.RecurrentMoEDFlashMatrix{Rows: hidden, Cols: 256, BF16: bf16(hidden*256, 0.05)},
				GateProj: backend.RecurrentMoEDFlashMatrix{Rows: 256, Cols: hidden, BF16: bf16(256*hidden, 0.05)},
				UpProj: backend.RecurrentMoEDFlashMatrix{Rows: 256, Cols: hidden, BF16: bf16(256*hidden, 0.05)},
				DownProj: backend.RecurrentMoEDFlashMatrix{Rows: hidden, Cols: 256, BF16: bf16(hidden*256, 0.05)},
			}},
		}); err != nil {
			return nil, nil, nil, err
		}
		raw, err := m.StartZeroDeltaNetDecode([]int{0, 1, 2, 3})
		if err != nil {
			return nil, nil, nil, err
		}
		defer raw.Close()
		sess := raw.(*deltaNetDecodeSession)
		if ok, err := sess.StartRoutedDecode(nil, false); err != nil || !ok {
			return nil, nil, nil, fmt.Errorf("StartRoutedDecode: ok=%v err=%v", ok, err)
		}
		if _, err := sess.StartResidentPrefill(); err != nil {
			return nil, nil, nil, err
		}
		if _, err := sess.StartResidentDFlash(); err != nil {
			return nil, nil, nil, err
		}
		pIn := vec(4*hidden, 0.2)
		lastSt := make([]float32, 4*hidden)
		if err := sess.ForwardResidentPrefill(lastSt, pIn, nil, nil); err != nil {
			return nil, nil, nil, err
		}
		vIn := vec(6*hidden, 0.2)
		if discover {
			discovered := make([]int32, 0, 5)
			for step := range 5 {
				accStep, err := sess.VerifyResidentDraft(vIn[step*hidden:(step+2)*hidden], nil, nil, []int32{999})
				if err != nil {
					return nil, nil, nil, err
				}
				discovered = append(discovered, accStep[0])
			}
			return discovered, nil, nil, nil
		}
		acc, err := sess.VerifyResidentDraft(vIn, nil, nil, draft)
		if err != nil {
			return nil, nil, nil, err
		}
		if enableOverlap && sess.dflash.pendingCount != 0 {
			return nil, nil, nil, fmt.Errorf("overlap commit should clear pendingCount, got %d", sess.dflash.pendingCount)
		}
		if !enableOverlap && sess.dflash.pendingCount != len(acc) {
			return nil, nil, nil, fmt.Errorf("non-overlap should defer pendingCount=%d, got %d", len(acc), sess.dflash.pendingCount)
		}
		ids, logs, hid, err := sess.DraftResidentDFlash(vec(hidden, 0.2), vec(hidden, 0.2), 7)
		if err != nil {
			return nil, nil, nil, err
		}
		return append(acc, ids...), logs, hid, nil
	}

	// 1. Partial accept across sliding-window wrap (SlidingWindow=8, past+n=10>8):
	// overlap commits chunk=6 via bf16TC8 while non-overlap commits chunk=1 via bf16B1 (FMA vs WMMA rounding).
	gotPart, gotPartLog, gotPartHid, err := runWithOverlap(true, []int32{999, 998, 997, 996, 995}, false)
	if err != nil {
		t.Fatalf("partial overlap run: %v", err)
	}
	wantPart, wantPartLog, wantPartHid, err := runWithOverlap(false, []int32{999, 998, 997, 996, 995}, false)
	if err != nil {
		t.Fatalf("partial non-overlap run: %v", err)
	}
	if gotPart[0] != wantPart[0] {
		t.Fatalf("partial acc[0] got=%d want=%d", gotPart[0], wantPart[0])
	}
	var maxHidDiff, maxLogDiff float32
	for i := range wantPartHid {
		if d := float32(math.Abs(float64(gotPartHid[i] - wantPartHid[i]))); d > maxHidDiff {
			maxHidDiff = d
		}
	}
	for i := range wantPartLog {
		if d := float32(math.Abs(float64(gotPartLog[i] - wantPartLog[i]))); d > maxLogDiff {
			maxLogDiff = d
		}
	}
	if maxHidDiff > 2e-3 || maxLogDiff > 2e-3 {
		t.Fatalf("partial overlap vs non-overlap drifted: maxHidDiff=%g maxLogDiff=%g", maxHidDiff, maxLogDiff)
	}

	// 2. Full accept (committed=6): both overlap and non-overlap project tokens=6 via bf16TC8 -> 100%% bit-exact!
	oracleDraft, _, _, err := runWithOverlap(false, nil, true)
	if err != nil {
		t.Fatalf("discover oracle draft: %v", err)
	}
	gotFull, gotFullLog, gotFullHid, err := runWithOverlap(true, oracleDraft, false)
	if err != nil {
		t.Fatalf("full overlap run: %v", err)
	}
	wantFull, wantFullLog, wantFullHid, err := runWithOverlap(false, oracleDraft, false)
	if err != nil {
		t.Fatalf("full non-overlap run: %v", err)
	}
	if len(gotFull) != len(wantFull) {
		t.Fatalf("full toks len got=%d want=%d", len(gotFull), len(wantFull))
	}
	for i := range wantFull {
		if gotFull[i] != wantFull[i] {
			t.Fatalf("full tok[%d] got=%d want=%d", i, gotFull[i], wantFull[i])
		}
	}
	for i := range wantFullLog {
		if gotFullLog[i] != wantFullLog[i] {
			t.Fatalf("full logit[%d] got=%g want=%g (want bit-exact 0)", i, gotFullLog[i], wantFullLog[i])
		}
	}
	for i := range wantFullHid {
		if gotFullHid[i] != wantFullHid[i] {
			t.Fatalf("full hid[%d] got=%g want=%g (want bit-exact 0)", i, gotFullHid[i], wantFullHid[i])
		}
	}
	t.Logf("CUDA DFlash2 Overlapped Layer-35 Tap-Commit vs Sequential PASS (partial window-wrap maxHid=%g maxLog=%g; full-accept 100%% bit-exact across %d logits + %d proj)", maxHidDiff, maxLogDiff, len(wantFullLog), len(wantFullHid))
}

func TestRecurrentMoECUDATreeVerify1ForkParity(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	const (
		hidden      = 512
		expertWidth = 256
		topK        = 4
		numLayers   = 4 // layers 0,1,2 DeltaNet + layer 3 IndexedAttention
		numExperts  = 8
		vocabSize   = 512
		attnHeads   = 4
		attnKVHeads = 2
		attnWidth   = 256
		rotaryHalf  = 32
		prefillToks = 128
		blockSize   = 8
	)
	newTreeModel := func(t *testing.T, kvFmt backend.RecurrentMoEKVFormat) (*ResidentExperts, *deltaNetDecodeSession, func([]float32, int) []float32) {
		t.Helper()
		spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 77).Spec()
		rng := rand.New(rand.NewSource(7070))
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
		bf16 := func(n int, scale float32) []byte {
			out := make([]byte, 2*n)
			for i := range n {
				bits := math.Float32bits((rng.Float32()*2 - 1) * scale)
				binary.LittleEndian.PutUint16(out[2*i:], uint16(bits>>16))
			}
			return out
		}
		packing := backend.ExpertTQ3
		gatePage := packing.MatrixBytes(2*expertWidth, hidden)
		downPage := packing.MatrixBytes(hidden, expertWidth)
		gateBank := make([]byte, numExperts*gatePage)
		downBank := make([]byte, numExperts*downPage)
		_, _ = rng.Read(gateBank[:2*expertWidth*hidden*3/8])
		for i := 2 * expertWidth * hidden * 3 / 8; i < gatePage; i += 4 {
			binary.LittleEndian.PutUint32(gateBank[i:], math.Float32bits(0.02))
		}
		for e := 1; e < numExperts; e++ {
			copy(gateBank[e*gatePage:], gateBank[:gatePage])
			copy(downBank[e*downPage:], downBank[:downPage])
		}
		m, err := NewResidentExperts(context.Background(), 0, hidden, expertWidth, topK, numLayers, numExperts,
			packing, spec, func(_ int, down bool) ([]byte, error) {
				if down {
					return downBank, nil
				}
				return gateBank, nil
			}, 1)
		if err != nil {
			t.Fatalf("NewResidentExperts: %v", err)
		}
		t.Cleanup(func() { _ = m.Close() })
		if err := m.EnableRoutedDecodeGraph(); err != nil {
			t.Fatalf("EnableRoutedDecodeGraph: %v", err)
		}
		if err := m.EnableTQ3Prefill(prefillToks); err != nil {
			t.Fatalf("EnableTQ3Prefill: %v", err)
		}
		vocab := q4(vocabSize, hidden)
		if err := m.LoadQ4VocabHead(vocabSize, hidden, vocab.Codes, vocab.Scales); err != nil {
			t.Fatalf("LoadQ4VocabHead: %v", err)
		}
		mixW := func(inj bool) backend.ResidualMixWeights {
			w := backend.ResidualMixWeights{
				Down: q4(64, 4*hidden), Up: q4(4*hidden, 64), Norm: normVec(4 * hidden),
				Epsilon: 1e-6, Streams: 4,
			}
			if inj {
				w.Injection = vec(16*hidden, 0.1)
			}
			return w
		}
		qkvRows := (2*4 + 8) * 128
		for l := range numLayers {
			if err := m.LoadResidualMix(l, false, mixW(true)); err != nil {
				t.Fatalf("LoadResidualMix: %v", err)
			}
			if err := m.LoadResidualMix(l, true, mixW(true)); err != nil {
				t.Fatalf("LoadResidualMix: %v", err)
			}
			if err := m.LoadPrefillRouterBF16(l, bf16(numExperts*hidden, 0.05)); err != nil {
				t.Fatalf("LoadPrefillRouterBF16: %v", err)
			}
			if err := m.LoadSharedExpertBF16(l, backend.SharedExpertBF16Weights{
				Gate: bf16(256*hidden, 0.02), Up: bf16(256*hidden, 0.02),
				Down: bf16(hidden*256, 0.02), Score: bf16(hidden, 0.02), Width: 256,
			}); err != nil {
				t.Fatalf("LoadSharedExpertBF16: %v", err)
			}
			if l < 3 {
				if err := m.LoadDeltaNetPrefillLayer(l, backend.DeltaNetPrefillWeights{
					KeyHeads: 4, ValueHeads: 8, KeyWidth: 128, ValueWidth: 128, ConvolutionWidth: 4, Epsilon: 1e-6,
					QKV: q4(qkvRows, hidden), Z: q4(8*128, hidden), A: q4(8, hidden), B: q4(8, hidden),
					Output: q4(hidden, 8*128), Convolution: vec(4*qkvRows, 0.1), DecayLog: vec(8, 0.1), TimeBias: vec(8, 0.1), Norm: vec(128, 0.1),
				}); err != nil {
					t.Fatalf("LoadDeltaNetPrefillLayer: %v", err)
				}
			} else {
				if err := m.LoadIndexedAttention(l, backend.IndexedAttentionWeights{
					Heads: attnHeads, KVHeads: attnKVHeads, Width: attnWidth, RotaryHalf: rotaryHalf, MaxVisible: 64, Epsilon: 1e-6,
					Q: q4(2*attnHeads*attnWidth, hidden), K: q4(attnKVHeads*attnWidth, hidden),
					V: q4(attnKVHeads*attnWidth, hidden), Output: q4(hidden, attnHeads*attnWidth),
					QueryNorm: normVec(attnWidth), KeyNorm: normVec(attnWidth),
				}); err != nil {
					t.Fatalf("LoadIndexedAttention: %v", err)
				}
			}
		}
		if err := m.LoadGreedyReadout(mixW(false)); err != nil {
			t.Fatalf("LoadGreedyReadout: %v", err)
		}
		if kvFmt != "" {
			if err := m.SetKVFormat(kvFmt); err != nil {
				t.Fatalf("SetKVFormat(%s): %v", kvFmt, err)
			}
		}
		dfCfg := backend.RecurrentMoEDFlashConfig{
			HiddenSize: hidden, IntermediateSize: 256, NumLayers: 1, NumHeads: 4, NumKVHeads: 2, HeadDim: 64,
			RMSNormEps: 1e-6, RoPETheta: 10000, BlockSize: blockSize, SlidingWindow: 64,
			TargetLayerIDs: []int{1, 2}, SelectorRank: 64, SelectorTopK: 16, OutputMultiplier: 1.0, MaskTokenID: 1,
		}
		if err := m.LoadRecurrentMoEDFlash(backend.RecurrentMoEDFlashWeights{
			Config: dfCfg, FC: backend.RecurrentMoEDFlashMatrix{Rows: hidden, Cols: 2 * hidden, BF16: bf16(hidden*2*hidden, 0.05)},
			HiddenNorm: normVec(hidden), FinalNorm: normVec(hidden),
			SelectorHiddenProj: backend.RecurrentMoEDFlashMatrix{Rows: 64, Cols: hidden, BF16: bf16(64*hidden, 0.05)},
			Layers: []backend.RecurrentMoEDFlashLayerWeights{{
				InputNorm: normVec(hidden), PostAttnNorm: normVec(hidden), QNorm: normVec(64), KNorm: normVec(64),
				QProj: backend.RecurrentMoEDFlashMatrix{Rows: 256, Cols: hidden, BF16: bf16(256*hidden, 0.05)},
				KProj: backend.RecurrentMoEDFlashMatrix{Rows: 128, Cols: hidden, BF16: bf16(128*hidden, 0.05)},
				VProj: backend.RecurrentMoEDFlashMatrix{Rows: 128, Cols: hidden, BF16: bf16(128*hidden, 0.05)},
				OProj: backend.RecurrentMoEDFlashMatrix{Rows: hidden, Cols: 256, BF16: bf16(hidden*256, 0.05)},
				GateProj: backend.RecurrentMoEDFlashMatrix{Rows: 256, Cols: hidden, BF16: bf16(256*hidden, 0.05)},
				UpProj: backend.RecurrentMoEDFlashMatrix{Rows: 256, Cols: hidden, BF16: bf16(256*hidden, 0.05)},
				DownProj: backend.RecurrentMoEDFlashMatrix{Rows: hidden, Cols: 256, BF16: bf16(hidden*256, 0.05)},
			}},
		}); err != nil {
			t.Fatalf("LoadRecurrentMoEDFlash: %v", err)
		}
		raw, err := m.StartZeroDeltaNetDecode([]int{0, 1, 2})
		if err != nil {
			t.Fatalf("StartZeroDeltaNetDecode: %v", err)
		}
		sess := raw.(*deltaNetDecodeSession)
		t.Cleanup(func() { _ = sess.Close() })
		if ok, err := sess.LoadIndexedAttentionContext([]backend.IndexedAttentionBoundary{{Layer: 3}}, 64); err != nil || !ok {
			t.Fatalf("LoadIndexedAttentionContext: ok=%v err=%v", ok, err)
		}
		if ok, err := sess.StartRoutedDecode(nil, true); err != nil || !ok {
			t.Fatalf("StartRoutedDecode: ok=%v err=%v", ok, err)
		}
		if _, err := sess.StartResidentPrefill(); err != nil {
			t.Fatalf("StartResidentPrefill: %v", err)
		}
		if _, err := sess.StartResidentDFlash(); err != nil {
			t.Fatalf("StartResidentDFlash: %v", err)
		}
		rotAt := func(pos int) []float32 {
			r := make([]float32, 2*rotaryHalf)
			for i := range rotaryHalf {
				ang := float64(pos+1) * float64(i+1) * 0.01
				r[i] = float32(math.Sin(ang))
				r[rotaryHalf+i] = float32(math.Cos(ang))
			}
			return r
		}
		pIn := vec(4*hidden, 0.25)
		var pRot []float32
		for p := range 4 {
			pRot = append(pRot, rotAt(p)...)
		}
		if err := sess.ForwardResidentPrefill(make([]float32, 4*hidden), pIn, pRot, nil); err != nil {
			t.Fatalf("ForwardResidentPrefill: %v", err)
		}
		return m, sess, func(x []float32, pos int) []float32 { return rotAt(pos) }
	}

	genRng := rand.New(rand.NewSource(8080))
	gVec := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = (genRng.Float32()*2 - 1) * 0.25
		}
		return out
	}
	// 8 node inputs: [0]=root, [1]=stem, [2..4]=branchA, [5..7]=branchB (forking from node 1 at depth 2)
	nodeInputs := make([][]float32, 8)
	for i := range 8 {
		nodeInputs[i] = gVec(hidden)
	}
	followIn := gVec(hidden)
	anchorEmb := gVec(hidden)
	maskEmb := gVec(hidden)

	runLinearSeqOracle := func(kvFmt backend.RecurrentMoEKVFormat, pathIdx []int) ([]int32, int32, []int32, []float32, []float32) {
		_, sess, rotAt := newTreeModel(t, kvFmt)
		seqIn := make([]float32, 0, len(pathIdx)*hidden)
		seqRot := make([]float32, 0, len(pathIdx)*2*rotaryHalf)
		toks := make([]int32, 0, len(pathIdx))
		for depth, ni := range pathIdx {
			acc, err := sess.VerifyResidentDraft(append(append([]float32(nil), nodeInputs[ni]...), followIn...),
				append(append([]float32(nil), rotAt(nodeInputs[ni], 4+depth)...), rotAt(followIn, 5+depth)...), nil, []int32{999})
			if err != nil {
				t.Fatalf("oracle step %d: %v", depth, err)
			}
			toks = append(toks, acc[0])
			_ = seqIn
			_ = seqRot
		}
		// One more step with followIn at position 4+len(pathIdx)
		followAcc, err := sess.VerifyResidentDraft(append(append([]float32(nil), followIn...), followIn...),
			append(append([]float32(nil), rotAt(followIn, 4+len(pathIdx))...), rotAt(followIn, 5+len(pathIdx))...), nil, []int32{998})
		if err != nil {
			t.Fatalf("oracle follow: %v", err)
		}
		dIDs, dLog, dHid, err := sess.DraftResidentDFlash(anchorEmb, maskEmb, 7)
		if err != nil {
			t.Fatalf("oracle DFlash: %v", err)
		}
		return toks, followAcc[0], dIDs, dLog, dHid
	}

	for _, kvFmt := range []backend.RecurrentMoEKVFormat{backend.RecurrentMoEKVFP32, backend.RecurrentMoEKVFP16, backend.RecurrentMoEKVQ8} {
		toksA, folA, dIDsA, dLogA, dHidA := runLinearSeqOracle(kvFmt, []int{0, 1, 2, 3})
		toksB, folB, dIDsB, dLogB, dHidB := runLinearSeqOracle(kvFmt, []int{0, 1, 5, 6, 7})
		if toksA[0] != toksB[0] || toksA[1] != toksB[1] {
			t.Fatalf("stem oracle mismatch: A=%v B=%v", toksA[:2], toksB[:2])
		}

		checkTree := func(label string, treeTokens []int32, wantAcc []int32, wantFol int32, wantDIDs []int32, wantDLog, wantDHid []float32) {
			_, sess, rotAt := newTreeModel(t, kvFmt)
			depths := []int32{0, 1, 2, 3, 4, 2, 3, 4}
			parents := []int32{-1, 0, 1, 2, 3, 1, 5, 6}
			flatIn := make([]float32, 0, 8*hidden)
			flatRot := make([]float32, 0, 8*2*rotaryHalf)
			for i := range 8 {
				flatIn = append(flatIn, nodeInputs[i]...)
				flatRot = append(flatRot, rotAt(nodeInputs[i], 4+int(depths[i]))...)
			}
			gotAcc, err := sess.VerifyResidentDraftTree(flatIn, flatRot, nil, backend.RecurrentMoEDraftTree{
				Tokens: treeTokens, Parents: parents, Depths: depths,
			})
			if err != nil {
				t.Fatalf("%s(%s): VerifyResidentDraftTree: %v", kvFmt, label, err)
			}
			if !slices.Equal(gotAcc, wantAcc) {
				t.Fatalf("%s(%s): accepted got=%v want=%v", kvFmt, label, gotAcc, wantAcc)
			}
			gotFol, err := sess.VerifyResidentDraft(append(append([]float32(nil), followIn...), followIn...),
				append(append([]float32(nil), rotAt(followIn, 4+len(wantAcc))...), rotAt(followIn, 5+len(wantAcc))...), nil, []int32{998})
			if err != nil {
				t.Fatalf("%s(%s): follow verify: %v", kvFmt, label, err)
			}
			if gotFol[0] != wantFol {
				t.Fatalf("%s(%s): follow tok got=%d want=%d", kvFmt, label, gotFol[0], wantFol)
			}
			gotDIDs, gotDLog, gotDHid, err := sess.DraftResidentDFlash(anchorEmb, maskEmb, 7)
			if err != nil {
				t.Fatalf("%s(%s): DraftResidentDFlash: %v", kvFmt, label, err)
			}
			if !slices.Equal(gotDIDs, wantDIDs) {
				t.Fatalf("%s(%s): DFlash ids mismatch", kvFmt, label)
			}
			for i := range wantDLog {
				if gotDLog[i] != wantDLog[i] {
					t.Fatalf("%s(%s): DFlash logit[%d] got=%g want=%g", kvFmt, label, i, gotDLog[i], wantDLog[i])
				}
			}
			for i := range wantDHid {
				if gotDHid[i] != wantDHid[i] {
					t.Fatalf("%s(%s): DFlash hid[%d] got=%g want=%g", kvFmt, label, i, gotDHid[i], wantDHid[i])
				}
			}
		}

		// Case 1: Branch A wins 4 tokens ([0,1,2,3]), Branch B has wrong fork token 997.
		treeA := []int32{1, toksA[0], toksA[1], toksA[2], 999, 997, 996, 995}
		checkTree("BranchA", treeA, toksA, folA, dIDsA, dLogA, dHidA)

		// Case 2: Branch B wins 5 tokens ([0,1,5,6,7]), Branch A has wrong fork token 999!
		// Non-contiguous path compaction for DeltaNet, IndexedAttention KV (FP16 + Q8), and DFlash2 taps!
		treeB := []int32{1, toksB[0], 999, 998, 997, toksB[1], toksB[2], toksB[3]}
		checkTree("BranchB", treeB, toksB, folB, dIDsB, dLogB, dHidB)
	}
	t.Log("CUDA 1-Fork / 2-Branch Speculative Tree Verification PASS (FP16+Q8, BranchA + BranchB compaction + follow decode + DFlash2 100% bit-exact)")
}
