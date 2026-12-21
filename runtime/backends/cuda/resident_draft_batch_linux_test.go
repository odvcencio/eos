//go:build linux && (amd64 || arm64)

package cuda

import (
	"context"
	"encoding/binary"
	"math"
	"math/rand"
	"slices"
	"testing"
	"time"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

type draftBatchTestModel struct {
	m           *ResidentExperts
	hidden      int
	streams     int
	width       int
	qkvRows     int
	valueHeads  int
	deltaW      int
	kvHeads     int
	attnW       int
	rotaryWords int
	maxVisible  int
	pleLayers   int
	pleEmbed    int
	pleKernel   int
	pleNGram    int
}

func newDraftBatchTestModel(t *testing.T, fp16Delta bool, seed int64) *draftBatchTestModel {
	t.Helper()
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
		prefillToks = 32
		pleKernel   = 4
		pleNGram    = 3
	)
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	rng := rand.New(rand.NewSource(seed))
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
		t.Skipf("CUDA unavailable: %v", err)
	}
	m.SetFP16State(false, fp16Delta)
	if err := m.EnableTQ3PrefillWithTile(prefillToks, 16); err != nil {
		_ = m.Close()
		t.Fatalf("EnableTQ3PrefillWithTile: %v", err)
	}
	width := streams * hidden
	for l := range numLayers {
		for _, mlp := range []bool{false, true} {
			if err := m.LoadResidualMix(l, mlp, backend.ResidualMixWeights{
				Down: q4(rank, width), Up: q4(width, rank), Norm: normVec(width),
				Injection: vec(width*streams, 0.01), Streams: streams, Epsilon: 1e-6,
			}); err != nil {
				_ = m.Close()
				t.Fatalf("LoadResidualMix(%d,%v): %v", l, mlp, err)
			}
		}
		if err := m.LoadSharedExpertBF16(l, backend.SharedExpertBF16Weights{
			Gate: bf16(sharedWidth*hidden, 0.02), Up: bf16(sharedWidth*hidden, 0.02),
			Down: bf16(hidden*sharedWidth, 0.02), Score: bf16(hidden, 0.02), Width: sharedWidth,
		}); err != nil {
			_ = m.Close()
			t.Fatalf("LoadSharedExpertBF16(%d): %v", l, err)
		}
		if err := m.LoadPrefillRouterBF16(l, bf16(numExperts*hidden, 0.05)); err != nil {
			_ = m.Close()
			t.Fatalf("LoadPrefillRouterBF16(%d): %v", l, err)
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
			_ = m.Close()
			t.Fatalf("LoadDeltaNetPrefillLayer(%d): %v", l, err)
		}
	}
	if err := m.LoadIndexedAttention(3, backend.IndexedAttentionWeights{
		Q: q4(2*attnHeads*attnW, hidden), K: q4(kvHeads*attnW, hidden), V: q4(kvHeads*attnW, hidden), Output: q4(hidden, attnHeads*attnW),
		QueryNorm: normVec(attnW), KeyNorm: normVec(attnW),
		Heads: attnHeads, KVHeads: kvHeads, Width: attnW, RotaryHalf: rotaryHalf, MaxVisible: maxVisible, Epsilon: 1e-6,
	}); err != nil {
		_ = m.Close()
		t.Fatalf("LoadIndexedAttention: %v", err)
	}
	if err := m.LoadDecodePLE(0, backend.RecurrentMoEDecodePLEWeights{
		Key: q4(width, hidden), Value: q4(hidden, hidden), KeyNorm: normVec(width), QueryNorm: normVec(width),
		ConvNorm: normVec(width), Conv: vec(pleKernel*width, 0.05), Kernel: pleKernel, NGram: pleNGram, Epsilon: 1e-6,
	}); err != nil {
		_ = m.Close()
		t.Fatalf("LoadDecodePLE: %v", err)
	}
	vocabW := q4(vocabSize, hidden)
	if err := m.LoadQ4VocabHead(vocabSize, hidden, vocabW.Codes, vocabW.Scales); err != nil {
		_ = m.Close()
		t.Fatalf("LoadQ4VocabHead: %v", err)
	}
	if err := m.LoadGreedyReadout(backend.ResidualMixWeights{
		Down: q4(rank, width), Up: q4(width, rank), Norm: normVec(width), Streams: streams, Epsilon: 1e-6,
	}); err != nil {
		_ = m.Close()
		t.Fatalf("LoadGreedyReadout: %v", err)
	}
	if err := m.EnableRoutedDecodeGraph(); err != nil {
		_ = m.Close()
		t.Fatalf("EnableRoutedDecodeGraph: %v", err)
	}
	return &draftBatchTestModel{
		m:           m,
		hidden:      hidden,
		streams:     streams,
		width:       width,
		qkvRows:     qkvRows,
		valueHeads:  valueHeads,
		deltaW:      deltaW,
		kvHeads:     kvHeads,
		attnW:       attnW,
		rotaryWords: 2 * rotaryHalf,
		maxVisible:  maxVisible,
		pleLayers:   1,
		pleEmbed:    hidden,
		pleKernel:   pleKernel,
		pleNGram:    pleNGram,
	}
}

func (tm *draftBatchTestModel) startSessionWithPrefix(t *testing.T, pos int, seed int64) *deltaNetDecodeSession {
	t.Helper()
	rng := rand.New(rand.NewSource(seed))
	vec := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = (rng.Float32()*2 - 1) * scale
		}
		return out
	}
	var delta []backend.DeltaNetBoundary
	for l := range 3 {
		delta = append(delta, backend.DeltaNetBoundary{
			Layer:       l,
			Convolution: vec(3*tm.qkvRows, 0.1),
			Recurrent:   vec(tm.valueHeads*tm.deltaW*tm.deltaW, 0.02),
		})
	}
	raw, err := tm.m.StartDeltaNetDecode(delta)
	if err != nil {
		t.Fatalf("StartDeltaNetDecode: %v", err)
	}
	s := raw.(*deltaNetDecodeSession)
	ready, err := s.LoadIndexedAttentionContext([]backend.IndexedAttentionBoundary{{
		Layer:  3,
		Keys:   vec(pos*tm.kvHeads*tm.attnW, 0.2),
		Values: vec(pos*tm.kvHeads*tm.attnW, 0.2),
	}}, tm.maxVisible)
	if err != nil || !ready {
		t.Fatalf("LoadIndexedAttentionContext: ready=%v err=%v", ready, err)
	}
	ready, err = s.StartRoutedDecode([]backend.RecurrentMoEDecodePLEBoundary{{
		Layer:   0,
		History: vec(tm.width*(tm.pleKernel-1)*tm.pleNGram, 0.1),
	}}, true)
	if err != nil || !ready {
		t.Fatalf("StartRoutedDecode: ready=%v err=%v", ready, err)
	}
	ready, err = s.StartResidentPrefill()
	if err != nil || !ready {
		t.Fatalf("StartResidentPrefill: ready=%v err=%v", ready, err)
	}
	return s
}

func makeDraftBatchInputs(tm *draftBatchTestModel, n int, seed int64) (in, rot []float32, ples [][]float32) {
	rng := rand.New(rand.NewSource(seed))
	in = make([]float32, n*tm.hidden)
	for i := range in {
		in[i] = float32(rng.NormFloat64()) * 0.2
	}
	rot = make([]float32, n*tm.rotaryWords)
	half := tm.rotaryWords / 2
	for tok := range n {
		for d := range half {
			ang := float64(tok+int(seed%17)) * math.Pow(10000.0, -float64(2*d)/float64(tm.rotaryWords))
			rot[tok*tm.rotaryWords+d] = float32(math.Cos(ang))
			rot[tok*tm.rotaryWords+half+d] = float32(math.Sin(ang))
		}
	}
	ples = make([][]float32, tm.pleLayers)
	for p := range ples {
		e := make([]float32, n*tm.pleEmbed)
		for i := range e {
			e[i] = float32(rng.NormFloat64()) * 0.2
		}
		ples[p] = e
	}
	return in, rot, ples
}

func (tm *draftBatchTestModel) followUpToken(t *testing.T, s *deltaNetDecodeSession, in, rot []float32, ples [][]float32) int32 {
	t.Helper()
	streamsBuf := make([]float32, tm.width)
	for k := range tm.streams {
		copy(streamsBuf[k*tm.hidden:], in)
	}
	tok, err := s.ForwardRoutedDecodeGreedy(streamsBuf, rot, ples)
	if err != nil {
		t.Fatalf("ForwardRoutedDecodeGreedy: %v", err)
	}
	return tok
}

func TestResidentDraftBatch(t *testing.T) {
	for _, fp16Delta := range []bool{false, true} {
		mode := "fp32"
		if fp16Delta {
			mode = "fp16"
		}
		t.Run(mode, func(t *testing.T) {
			tm := newDraftBatchTestModel(t, fp16Delta, 777)
			defer func() { _ = tm.m.Close() }()

			exec, ok := any(tm.m).(backend.RecurrentMoEDraftBatchExecutor)
			if !ok {
				t.Fatalf("*ResidentExperts does not implement backend.RecurrentMoEDraftBatchExecutor")
			}
			// Initialize one session so lazy prefillStack & routedDecode workspaces are live (matches scheduler call order).
			warmup := tm.startSessionWithPrefix(t, 2, 1)
			defer func() { _ = warmup.Close() }()

			maxTok := exec.MaxDraftBatchTokens()
			t.Logf("MaxDraftBatchTokens=%d (fp16Delta=%v)", maxTok, fp16Delta)
			if maxTok < 16 {
				t.Fatalf("expected MaxDraftBatchTokens >= 16, got %d", maxTok)
			}

			for _, cfg := range []struct {
				name       string
				prefixLens []int
				draftSizes []int
				forceMatch bool
			}{
				{"two_sessions_early_mismatch", []int{3, 7}, []int{3, 3}, false},
				{"three_sessions_mixed_lengths_gt8", []int{2, 5, 9}, []int{2, 3, 4}, false},
				{"four_sessions_max16_mismatch", []int{4, 6, 8, 10}, []int{3, 3, 3, 3}, false},
				{"three_sessions_all_accept", []int{3, 6, 9}, []int{3, 3, 3}, true},
				{"three_sessions_partial_accept", []int{4, 7, 11}, []int{4, 4, 4}, true},
			} {
				t.Run(cfg.name, func(t *testing.T) {
					G := len(cfg.prefixLens)
					refSessions := make([]*deltaNetDecodeSession, G)
					batSessions := make([]*deltaNetDecodeSession, G)
					inputs := make([][]float32, G)
					rotaries := make([][]float32, G)
					ples := make([][][]float32, G)
					drafts := make([][]int32, G)

					for gi := range G {
						pSeed := int64(100 + gi*31)
						refSessions[gi] = tm.startSessionWithPrefix(t, cfg.prefixLens[gi], pSeed)
						batSessions[gi] = tm.startSessionWithPrefix(t, cfg.prefixLens[gi], pSeed)
						n := cfg.draftSizes[gi] + 1
						inputs[gi], rotaries[gi], ples[gi] = makeDraftBatchInputs(tm, n, int64(500+gi*19))
						drafts[gi] = make([]int32, cfg.draftSizes[gi])
						for j := range drafts[gi] {
							drafts[gi][j] = int32(10 + j)
						}
					}

					if cfg.forceMatch {
						for gi := range G {
							pSeed := int64(100 + gi*31)
							probe := tm.startSessionWithPrefix(t, cfg.prefixLens[gi], pSeed)
							dLen := cfg.draftSizes[gi]
							n := dLen + 1
							greedy := make([]int32, 0, n)
							for step := range n {
								subPLE := make([][]float32, len(ples[gi]))
								for p, e := range ples[gi] {
									subPLE[p] = e[step*tm.pleEmbed : (step+1)*tm.pleEmbed]
								}
								tok := tm.followUpToken(t, probe,
									inputs[gi][step*tm.hidden:(step+1)*tm.hidden],
									rotaries[gi][step*tm.rotaryWords:(step+1)*tm.rotaryWords],
									subPLE)
								greedy = append(greedy, tok)
							}
							copy(drafts[gi], greedy[:dLen])
							if cfg.name == "three_sessions_partial_accept" && dLen >= 3 {
								corrupt := (gi + 1) % dLen
								drafts[gi][corrupt] = (drafts[gi][corrupt] + 77) % 2048
							}
							_ = probe.Close()
						}
					}

					tSer := time.Now()
					refReplies := make([][]int32, G)
					for gi := range G {
						acc, err := refSessions[gi].VerifyResidentDraft(inputs[gi], rotaries[gi], ples[gi], drafts[gi])
						if err != nil {
							t.Fatalf("serial VerifyResidentDraft[%d]: %v", gi, err)
						}
						refReplies[gi] = acc
					}
					serMs := float64(time.Since(tSer).Microseconds()) / 1000.0

					items := make([]backend.RecurrentMoEDraftBatchItem, G)
					for gi := range G {
						items[gi] = backend.RecurrentMoEDraftBatchItem{
							Session:    batSessions[gi],
							Input:      inputs[gi],
							Rotary:     rotaries[gi],
							Embeddings: ples[gi],
							Draft:      drafts[gi],
						}
					}
					tBat := time.Now()
					batReplies, err := exec.VerifyResidentDraftBatch(items)
					if err != nil {
						t.Fatalf("VerifyResidentDraftBatch: %v", err)
					}
					batMs := float64(time.Since(tBat).Microseconds()) / 1000.0

					t.Logf("%s: serial=%.3f ms batch=%.3f ms (ref=%v bat=%v)", cfg.name, serMs, batMs, refReplies, batReplies)
					for gi := range G {
						if !slices.Equal(refReplies[gi], batReplies[gi]) {
							t.Errorf("group %d mismatch: serial=%v batch=%v", gi, refReplies[gi], batReplies[gi])
						}
						if refSessions[gi].indexedPosition() != batSessions[gi].indexedPosition() {
							t.Errorf("group %d position mismatch: serial=%d batch=%d",
								gi, refSessions[gi].indexedPosition(), batSessions[gi].indexedPosition())
						}
					}

					// Compare post-verify / post-rollback follow-up decode against fresh 1-by-1 decode probe.
					// (Also verify each serial session right after its own VerifyResidentDraft avoids
					// pre-existing ping-pong shadow-tail aliasing across concurrent sessions.)
					for gi := range G {
						fIn, fRot, fPLE := makeDraftBatchInputs(tm, 1, int64(900+gi*23))
						batTok := tm.followUpToken(t, batSessions[gi], fIn, fRot, fPLE)
						committed := len(batReplies[gi])

						pSeed := int64(100 + gi*31)
						probe := tm.startSessionWithPrefix(t, cfg.prefixLens[gi], pSeed)
						for step := range committed {
							subPLE := make([][]float32, len(ples[gi]))
							for p, e := range ples[gi] {
								subPLE[p] = e[step*tm.pleEmbed : (step+1)*tm.pleEmbed]
							}
							_ = tm.followUpToken(t, probe,
								inputs[gi][step*tm.hidden:(step+1)*tm.hidden],
								rotaries[gi][step*tm.rotaryWords:(step+1)*tm.rotaryWords],
								subPLE)
						}
						probeTok := tm.followUpToken(t, probe, fIn, fRot, fPLE)
						_ = probe.Close()
						if batTok != probeTok {
							t.Errorf("group %d post-verify follow-up token mismatch (committed=%d/%d): batch=%d probe=%d",
								gi, committed, cfg.draftSizes[gi]+1, batTok, probeTok)
						}
						_ = refSessions[gi].Close()
						_ = batSessions[gi].Close()
					}
				})
			}
		})
	}
}

func TestResidentDraftShadowBankMultiSession(t *testing.T) {
	for _, fp16Delta := range []bool{false, true} {
		mode := "fp32"
		if fp16Delta {
			mode = "fp16"
		}
		t.Run(mode, func(t *testing.T) {
			tm := newDraftBatchTestModel(t, fp16Delta, 901)
			defer func() { _ = tm.m.Close() }()

			exec := any(tm.m).(backend.RecurrentMoEDraftBatchExecutor)
			const G = 3
			prefixLens := [G]int{3, 6, 9}
			draftSizes := [G]int{1, 3, 2} // mix of n=2 ping-pong and n>=3 shadow verify

			sessions := make([]*deltaNetDecodeSession, G)
			probes := make([]*deltaNetDecodeSession, G)
			batSessions := make([]*deltaNetDecodeSession, G)
			for gi := range G {
				pSeed := int64(200 + gi*37)
				sessions[gi] = tm.startSessionWithPrefix(t, prefixLens[gi], pSeed)
				probes[gi] = tm.startSessionWithPrefix(t, prefixLens[gi], pSeed)
				batSessions[gi] = tm.startSessionWithPrefix(t, prefixLens[gi], pSeed)
				defer func(s *deltaNetDecodeSession) { _ = s.Close() }(sessions[gi])
				defer func(s *deltaNetDecodeSession) { _ = s.Close() }(probes[gi])
				defer func(s *deltaNetDecodeSession) { _ = s.Close() }(batSessions[gi])
			}

			// Run two interleaved rounds of serial VerifyResidentDraft across sessions
			// AND a batched VerifyResidentDraftBatch round, checking exact token & position parity
			// against independent 1-by-1 decode probes.
			for round := range 2 {
				items := make([]backend.RecurrentMoEDraftBatchItem, G)
				inputs := make([][]float32, G)
				rotaries := make([][]float32, G)
				ples := make([][][]float32, G)
				drafts := make([][]int32, G)
				serReplies := make([][]int32, G)

				for gi := range G {
					n := draftSizes[gi] + 1
					in, rot, ple := makeDraftBatchInputs(tm, n, int64(1000+round*100+gi*29))
					inputs[gi], rotaries[gi], ples[gi] = in, rot, ple
					d := make([]int32, draftSizes[gi])
					// Force all-accept on round 0 for session 0 (flips pingPongBank 0 -> 1!).
					if round == 0 && gi == 0 {
						probe0 := tm.startSessionWithPrefix(t, prefixLens[gi], int64(200+gi*37))
						subPLE := make([][]float32, len(ple))
						for p, e := range ple {
							subPLE[p] = e[:tm.pleEmbed]
						}
						d[0] = tm.followUpToken(t, probe0, in[:tm.hidden], rot[:tm.rotaryWords], subPLE)
						_ = probe0.Close()
					} else {
						for j := range d {
							d[j] = int32(50 + round*17 + gi*7 + j)
						}
					}
					drafts[gi] = d

					acc, err := sessions[gi].VerifyResidentDraft(in, rot, ple, d)
					if err != nil {
						t.Fatalf("round %d serial VerifyResidentDraft[%d]: %v", round, gi, err)
					}
					serReplies[gi] = acc
					items[gi] = backend.RecurrentMoEDraftBatchItem{
						Session: batSessions[gi], Input: in, Rotary: rot, Embeddings: ple, Draft: d,
					}
				}

				// Confirm only at most one session owns aliased prefill scratch.
				aliasedCount := 0
				for gi := range G {
					if sessions[gi].draft != nil && sessions[gi].draft.aliasedScratch {
						aliasedCount++
					}
				}
				if aliasedCount > 1 {
					t.Fatalf("round %d: expected <= 1 aliased shadow owner, got %d", round, aliasedCount)
				}

				batReplies, err := exec.VerifyResidentDraftBatch(items)
				if err != nil {
					t.Fatalf("round %d VerifyResidentDraftBatch: %v", round, err)
				}
				for gi := range G {
					if !slices.Equal(serReplies[gi], batReplies[gi]) {
						t.Errorf("round %d group %d serial=%v != batch=%v", round, gi, serReplies[gi], batReplies[gi])
					}
				}

				// Advance independent 1-by-1 probes by committed tokens and compare follow-up token
				// across ALL sessions AFTER all sessions in this round have executed.
				for gi := range G {
					committed := len(serReplies[gi])
					for step := range committed {
						subPLE := make([][]float32, len(ples[gi]))
						for p, e := range ples[gi] {
							subPLE[p] = e[step*tm.pleEmbed : (step+1)*tm.pleEmbed]
						}
						_ = tm.followUpToken(t, probes[gi],
							inputs[gi][step*tm.hidden:(step+1)*tm.hidden],
							rotaries[gi][step*tm.rotaryWords:(step+1)*tm.rotaryWords],
							subPLE)
					}
					fIn, fRot, fPLE := makeDraftBatchInputs(tm, 1, int64(2000+round*100+gi*13))
					serTok := tm.followUpToken(t, sessions[gi], fIn, fRot, fPLE)
					batTok := tm.followUpToken(t, batSessions[gi], fIn, fRot, fPLE)
					probeTok := tm.followUpToken(t, probes[gi], fIn, fRot, fPLE)
					if serTok != probeTok || batTok != probeTok {
						t.Errorf("round %d group %d post-interleave follow-up mismatch (committed=%d, pingPongBank=%d, aliased=%v): serial=%d batch=%d probe=%d",
							round, gi, committed, sessions[gi].draft.pingPongBank, sessions[gi].draft.aliasedScratch, serTok, batTok, probeTok)
					}
				}
			}

			// Verify closing owner clears activeShadowOwners cleanly.
			_ = sessions[0].Close()
			activeShadowMu.Lock()
			stillOwner := activeShadowOwners[tm.m] == sessions[0]
			activeShadowMu.Unlock()
			if stillOwner {
				t.Errorf("activeShadowOwners still holds closed session 0")
			}
		})
	}
}
