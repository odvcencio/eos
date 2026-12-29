//go:build linux && (amd64 || arm64)

package cuda

import (
	"context"
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"slices"
	"testing"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

func TestRecurrentMoECUDABatchParity(t *testing.T) {
	testRecurrentMoECUDABatchParity(t, false)
}

func testRecurrentMoECUDABatchParity(t *testing.T, paged bool) {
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
		prefillToks = 128
		pleKernel   = 4
		pleNGram    = 3
	)
	rng := rand.New(rand.NewSource(901))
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
	var m *ResidentExperts
	maxBatch := 16
	if paged {
		maxBatch = 4
		m = newPagedBatchTestExperts(t, hidden, expertWidth, topK, numLayers, numExperts, maxBatch)
	} else {
		spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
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

		var err error
		m, err = NewResidentExperts(context.Background(), 0, hidden, expertWidth, topK, numLayers, numExperts, packing, spec,
			func(layer int, down bool) ([]byte, error) {
				if down {
					return downBanks[layer], nil
				}
				return gateBanks[layer], nil
			}, 1)
		if err != nil {
			t.Fatalf("NewResidentExperts: %v", err)
		}
		t.Cleanup(func() { _ = m.Close() })
		if err := m.EnableTQ3PrefillWithTile(prefillToks, 16); err != nil {
			t.Fatalf("EnableTQ3PrefillWithTile: %v", err)
		}
	}
	width := streams * hidden
	for l := range numLayers {
		for _, mlp := range []bool{false, true} {
			if err := m.LoadResidualMix(l, mlp, backend.ResidualMixWeights{
				Down: q4(rank, width), Up: q4(width, rank), Norm: normVec(width),
				Injection: vec(width*streams, 0.01), Streams: streams, Epsilon: 1e-6,
			}); err != nil {
				t.Fatalf("LoadResidualMix(%d,%v): %v", l, mlp, err)
			}
		}
		if paged {
			if err := m.LoadSharedExpertQ4(l, backend.SharedExpertQ4Weights{
				Gate: q4(sharedWidth, hidden), Up: q4(sharedWidth, hidden),
				Down: q4(hidden, sharedWidth), Score: bf16(hidden, 0.02), Width: sharedWidth,
			}); err != nil {
				t.Fatalf("LoadSharedExpertQ4(%d): %v", l, err)
			}
		} else if err := m.LoadSharedExpertBF16(l, backend.SharedExpertBF16Weights{
			Gate: bf16(sharedWidth*hidden, 0.02), Up: bf16(sharedWidth*hidden, 0.02),
			Down: bf16(hidden*sharedWidth, 0.02), Score: bf16(hidden, 0.02), Width: sharedWidth,
		}); err != nil {
			t.Fatalf("LoadSharedExpertBF16(%d): %v", l, err)
		}
		if err := m.LoadPrefillRouterBF16(l, bf16(numExperts*hidden, 0.05)); err != nil {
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
			t.Fatalf("LoadDeltaNetPrefillLayer(%d): %v", l, err)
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
	if err := m.EnableRoutedDecodeGraph(); err != nil {
		t.Fatalf("EnableRoutedDecodeGraph: %v", err)
	}
	if got := m.MaxResidentBatch(); got != maxBatch {
		t.Fatalf("MaxResidentBatch() = %d, want %d", got, maxBatch)
	}

	// Build a helper that spawns an initialized resident session at an arbitrary starting KV length.
	type seqInit struct {
		delta  []backend.DeltaNetBoundary
		kvK    []float32
		kvV    []float32
		pleH   []float32
		steps  int
		inputs [][]float32
		rotary [][]float32
		pleEmb [][]float32
	}
	newSession := func(init seqInit) *deltaNetDecodeSession {
		raw, err := m.StartDeltaNetDecode(init.delta)
		if err != nil {
			t.Fatalf("StartDeltaNetDecode: %v", err)
		}
		s := raw.(*deltaNetDecodeSession)
		ready, err := s.LoadIndexedAttentionContext([]backend.IndexedAttentionBoundary{{Layer: 3, Keys: init.kvK, Values: init.kvV}}, maxVisible)
		if err != nil || !ready {
			t.Fatalf("LoadIndexedAttentionContext: ready=%v err=%v", ready, err)
		}
		ready, err = s.StartRoutedDecode([]backend.RecurrentMoEDecodePLEBoundary{{Layer: 0, History: init.pleH}}, true)
		if err != nil || !ready {
			t.Fatalf("StartRoutedDecode: ready=%v err=%v", ready, err)
		}
		ready, err = s.StartResidentPrefill()
		if err != nil || !ready {
			t.Fatalf("StartResidentPrefill: ready=%v err=%v", ready, err)
		}
		return s
	}

	const steps = 3
	staggeredPos := []int{3, 17, 45, 7, 29, 11, 63, 2, 19, 5, 37, 81, 13, 52, 9, 41}
	inits := make([]seqInit, maxBatch)
	for i, pos := range staggeredPos[:maxBatch] {
		var delta []backend.DeltaNetBoundary
		for l := range 3 {
			delta = append(delta, backend.DeltaNetBoundary{
				Layer:       l,
				Convolution: vec(3*qkvRows, 0.1),
				Recurrent:   vec(valueHeads*deltaW*deltaW, 0.02),
			})
		}
		si := seqInit{
			delta:  delta,
			kvK:    vec(pos*kvHeads*attnW, 0.2),
			kvV:    vec(pos*kvHeads*attnW, 0.2),
			pleH:   vec(width*(pleKernel-1)*pleNGram, 0.1),
			steps:  steps,
			inputs: make([][]float32, steps),
			rotary: make([][]float32, steps),
			pleEmb: make([][]float32, steps),
		}
		for st := range steps {
			si.inputs[st] = vec(hidden, 0.5)
			si.rotary[st] = vec(2*rotaryHalf, 0.7)
			si.pleEmb[st] = vec(hidden, 0.4)
		}
		inits[i] = si
	}

	// Ground truth: run every sequence independently with single-stream ForwardRoutedDecodeGreedy AND B=1 StepResidentBatch.
	wantTokens := make([][]int32, maxBatch)
	refLogits := make([][][]float32, maxBatch)
	for i := range maxBatch {
		s := newSession(inits[i])
		wantTokens[i] = make([]int32, steps)
		for st := range steps {
			streamsBuf := make([]float32, width)
			for k := range streams {
				copy(streamsBuf[k*hidden:], inits[i].inputs[st])
			}
			tok, err := s.ForwardRoutedDecodeGreedy(streamsBuf, inits[i].rotary[st], [][]float32{inits[i].pleEmb[st]})
			if err != nil {
				t.Fatalf("single-stream seq %d step %d: %v", i, st, err)
			}
			wantTokens[i][st] = tok
		}
		if err := s.Close(); err != nil {
			t.Fatalf("close single-stream seq %d: %v", i, err)
		}
		s1 := newSession(inits[i])
		refLogits[i] = make([][]float32, steps)
		for st := range steps {
			res, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
				Session: s1, Input: inits[i].inputs[st], Rotary: inits[i].rotary[st],
				Embeddings: [][]float32{inits[i].pleEmb[st]}, NeedLogits: true,
			}})
			if err != nil {
				t.Fatalf("B=1 seq %d step %d: %v", i, st, err)
			}
			refLogits[i][st] = slices.Clone(res[0].Logits)
		}
		if err := s1.Close(); err != nil {
			t.Fatalf("close B=1 seq %d: %v", i, err)
		}
	}
	t.Logf("refLogits[0][0][:4] = %v", refLogits[0][0][:4])

	// Now verify StepResidentBatch across batch sizes 1, 2, 3, 4, 6, 8, 12, 16!
	for _, batch := range []int{1, 2, 3, 4, 6, 8, 12, 16} {
		if batch > maxBatch {
			break
		}
		before := m.Stats()
		if paged {
			// Force an imperative reset, then capture and replay the same shape.
			m.paged.device.populated = 0
		}
		sessions := make([]*deltaNetDecodeSession, batch)
		for i := range batch {
			sessions[i] = newSession(inits[i])
		}
		var maxDiff float64
		for st := range steps {
			items := make([]backend.RecurrentMoEBatchStepItem, batch)
			for i := range batch {
				items[i] = backend.RecurrentMoEBatchStepItem{
					Session:    sessions[i],
					Input:      inits[i].inputs[st],
					Rotary:     inits[i].rotary[st],
					Embeddings: [][]float32{inits[i].pleEmb[st]},
					NeedLogits: true,
				}
			}
			res, err := m.StepResidentBatch(items)
			if err != nil {
				t.Fatalf("StepResidentBatch(B=%d, step=%d): %v", batch, st, err)
			}
			for i := range batch {
				for k, v := range res[i].Logits {
					if d := math.Abs(float64(v - refLogits[i][st][k])); d > maxDiff {
						maxDiff = d
					}
				}
				if res[i].GreedyToken != wantTokens[i][st] {
					t.Errorf("B=%d seq=%d step=%d: greedy token = %d, want %d", batch, i, st, res[i].GreedyToken, wantTokens[i][st])
				}
				if items[i].NeedLogits {
					if len(res[i].Logits) != vocabSize {
						t.Fatalf("B=%d seq=%d step=%d: logits len = %d, want %d", batch, i, st, len(res[i].Logits), vocabSize)
					}
					bestID, bestVal := 0, res[i].Logits[0]
					for id, v := range res[i].Logits {
						if v > bestVal {
							bestID, bestVal = id, v
						}
					}
					if int32(bestID) != res[i].GreedyToken {
						t.Errorf("B=%d seq=%d step=%d: logits argmax %d != GreedyToken %d", batch, i, st, bestID, res[i].GreedyToken)
					}
				} else if res[i].Logits != nil {
					t.Errorf("B=%d seq=%d step=%d: unexpected logits slice when NeedLogits=false", batch, i, st)
				}
			}
		}
		if paged {
			checkPagedBatchStats(t, before, m.Stats(), batch, steps, numLayers)
		}
		if batch > 1 {
			t.Logf("B=%d all-seq max |logits - B1_logits| = %.8g", batch, maxDiff)
			if maxDiff != 0 {
				t.Errorf("B=%d max |logits - B1_logits| = %.8g, want bit-exact 0", batch, maxDiff)
			}
		}
		for i := range batch {
			if err := sessions[i].Close(); err != nil {
				t.Fatalf("close batch seq %d: %v", i, err)
			}
		}
	}

	if paged {
		return
	}

	// Verify chunked vocab readout (batch > logitCap, as on 35B 248k vocab with B=12,16).
	if m.batch != nil {
		origCap := m.batch.logitCap
		m.batch.logitCap = 8
		if m.batch.graphs[0][batchModeGreedy][12] != 0 {
			_ = m.r.withContext(func() error { return m.r.decodeGraphs.release(m.batch.graphs[0][batchModeGreedy][12]) })
			m.batch.graphs[0][batchModeGreedy][12] = 0
		}
		sessions := make([]*deltaNetDecodeSession, 12)
		for i := range 12 {
			sessions[i] = newSession(inits[i])
		}
		items := make([]backend.RecurrentMoEBatchStepItem, 12)
		for i := range 12 {
			items[i] = backend.RecurrentMoEBatchStepItem{
				Session: sessions[i], Input: inits[i].inputs[0], Rotary: inits[i].rotary[0],
				Embeddings: [][]float32{inits[i].pleEmb[0]}, NeedLogits: true,
			}
		}
		res, err := m.StepResidentBatch(items)
		if err != nil {
			t.Fatalf("chunked B=12: %v", err)
		}
		var maxChunkDiff float64
		for i := range 12 {
			if res[i].GreedyToken != wantTokens[i][0] {
				t.Errorf("chunked B=12 seq %d greedy = %d, want %d", i, res[i].GreedyToken, wantTokens[i][0])
			}
			for k, v := range res[i].Logits {
				if d := math.Abs(float64(v - refLogits[i][0][k])); d > maxChunkDiff {
					maxChunkDiff = d
				}
			}
			_ = sessions[i].Close()
		}
		t.Logf("Chunked vocab readout (B=12, logitCap=8) max |logits - B1| = %.8g", maxChunkDiff)
		if maxChunkDiff != 0 {
			t.Errorf("chunked B=12 maxDiff = %.8g, want 0", maxChunkDiff)
		}
		m.batch.logitCap = origCap
	}
}

func TestRecurrentMoECUDABatchProfile(t *testing.T) {
	if os.Getenv("EOS_PROFILE_RECURRENT_MOE") != "1" {
		t.Skip("set EOS_PROFILE_RECURRENT_MOE=1 to run RecurrentMoE batched CUDA profile")
	}
	const (
		hidden      = 2048
		expertWidth = 512
		sharedWidth = 512
		numExperts  = 256
		topK        = 8
		numLayers   = 4 // exact 3:1 DeltaNet:Attention ratio (scale body x10 for 40L estimate)
		streams     = 4
		rank        = 256
		keyHeads    = 16
		valueHeads  = 32
		deltaW      = 128
		attnHeads   = 16
		kvHeads     = 2
		attnW       = 256
		rotaryHalf  = 32
		maxVisible  = 1024
		past        = 512
		vocabSize   = 248320
		prefillToks = 512
		pleKernel   = 4
		pleNGram    = 3
	)
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	rng := rand.New(rand.NewSource(707))
	q4 := func(rows, cols int) backend.Q4Projection {
		codes := make([]byte, rows*cols/2)
		scales := make([]float32, rows*(cols/64))
		for i := range scales {
			scales[i] = 0.01
		}
		return backend.Q4Projection{Rows: rows, Cols: cols, Codes: codes, Scales: scales}
	}
	f32 := func(n int, v float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = v
		}
		return out
	}
	bf16 := func(n int) []byte { return make([]byte, 2*n) }
	packing := backend.ExpertTQ3
	expertBank := func(rows, cols int) []byte {
		page := packing.MatrixBytes(rows, cols)
		codes := rows * cols * 3 / 8
		bank := make([]byte, numExperts*page)
		_, _ = rng.Read(bank[:codes])
		for i := codes; i < page; i += 4 {
			binary.LittleEndian.PutUint32(bank[i:], math.Float32bits(1.0/32))
		}
		for i := page; i < len(bank); i += page {
			copy(bank[i:i+page], bank[:page])
		}
		return bank
	}
	gateBuf := expertBank(2*expertWidth, hidden)
	downBuf := expertBank(hidden, expertWidth)

	m, err := NewResidentExperts(context.Background(), 0, hidden, expertWidth, topK, numLayers, numExperts, packing, spec,
		func(_ int, down bool) ([]byte, error) {
			if down {
				return downBuf, nil
			}
			return gateBuf, nil
		}, 1)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Close() })
	if err := m.EnableTQ3PrefillWithTile(prefillToks, 16); err != nil {
		t.Fatal(err)
	}
	width := streams * hidden
	mixW := backend.ResidualMixWeights{
		Down: q4(rank, width), Up: q4(width, rank), Norm: f32(width, 1),
		Injection: f32(width*streams, 0.01), Streams: streams, Epsilon: 1e-6,
	}
	for l := range numLayers {
		if err := m.LoadResidualMix(l, false, mixW); err != nil {
			t.Fatal(err)
		}
		if err := m.LoadResidualMix(l, true, mixW); err != nil {
			t.Fatal(err)
		}
		if err := m.LoadSharedExpertBF16(l, backend.SharedExpertBF16Weights{
			Gate: bf16(sharedWidth * hidden), Up: bf16(sharedWidth * hidden),
			Down: bf16(hidden * sharedWidth), Score: bf16(hidden), Width: sharedWidth,
		}); err != nil {
			t.Fatal(err)
		}
		// Give routers distinct weights so sequences pick realistic varied experts across 256.
		rBuf := make([]byte, 2*numExperts*hidden)
		for i := range numExperts * hidden {
			bits := math.Float32bits((rng.Float32()*2 - 1) * 0.05)
			binary.LittleEndian.PutUint16(rBuf[2*i:], uint16(bits>>16))
		}
		if err := m.LoadPrefillRouterBF16(l, rBuf); err != nil {
			t.Fatal(err)
		}
	}
	qkvRows := (2*keyHeads + valueHeads) * deltaW
	valDim := valueHeads * deltaW
	deltaWts := backend.DeltaNetPrefillWeights{
		QKV: q4(qkvRows, hidden), Z: q4(valDim, hidden), A: q4(valueHeads, hidden), B: q4(valueHeads, hidden),
		Output: q4(hidden, valDim), Convolution: f32(qkvRows*4, 0.1), DecayLog: f32(valueHeads, -2),
		TimeBias: f32(valueHeads, 0), Norm: f32(deltaW, 1),
		KeyHeads: keyHeads, ValueHeads: valueHeads, KeyWidth: deltaW, ValueWidth: deltaW, ConvolutionWidth: 4, Epsilon: 1e-6,
	}
	for l := range 3 {
		if err := m.LoadDeltaNetPrefillLayer(l, deltaWts); err != nil {
			t.Fatal(err)
		}
	}
	if err := m.LoadIndexedAttention(3, backend.IndexedAttentionWeights{
		Q: q4(2*attnHeads*attnW, hidden), K: q4(kvHeads*attnW, hidden), V: q4(kvHeads*attnW, hidden), Output: q4(hidden, attnHeads*attnW),
		QueryNorm: f32(attnW, 1), KeyNorm: f32(attnW, 1),
		Heads: attnHeads, KVHeads: kvHeads, Width: attnW, RotaryHalf: rotaryHalf, MaxVisible: maxVisible, Epsilon: 1e-6,
	}); err != nil {
		t.Fatal(err)
	}
	if err := m.LoadDecodePLE(0, backend.RecurrentMoEDecodePLEWeights{
		Key: q4(width, hidden), Value: q4(hidden, hidden), KeyNorm: f32(width, 1), QueryNorm: f32(width, 1),
		ConvNorm: f32(width, 1), Conv: f32(pleKernel*width, 0), Kernel: pleKernel, NGram: pleNGram, Epsilon: 1e-6,
	}); err != nil {
		t.Fatal(err)
	}
	vocabW := q4(vocabSize, hidden)
	if err := m.LoadQ4VocabHead(vocabSize, hidden, vocabW.Codes, vocabW.Scales); err != nil {
		t.Fatal(err)
	}
	readout := mixW
	readout.Injection = nil
	if err := m.LoadGreedyReadout(readout); err != nil {
		t.Fatal(err)
	}
	if err := m.EnableRoutedDecodeGraph(); err != nil {
		t.Fatal(err)
	}

	sessions := make([]*deltaNetDecodeSession, residentBatchMaxTokens)
	inputs := make([][]float32, residentBatchMaxTokens)
	rotaries := make([][]float32, residentBatchMaxTokens)
	ples := make([][]float32, residentBatchMaxTokens)
	for i := range residentBatchMaxTokens {
		raw, err := m.StartZeroDeltaNetDecode([]int{0, 1, 2})
		if err != nil {
			t.Fatal(err)
		}
		s := raw.(*deltaNetDecodeSession)
		ready, err := s.LoadIndexedAttentionContext([]backend.IndexedAttentionBoundary{
			{Layer: 3, Keys: f32(past*kvHeads*attnW, 0.01), Values: f32(past*kvHeads*attnW, 0.01)},
		}, maxVisible)
		if err != nil || !ready {
			t.Fatalf("LoadIndexedAttentionContext: %v %v", ready, err)
		}
		ready, err = s.StartRoutedDecode([]backend.RecurrentMoEDecodePLEBoundary{{Layer: 0, History: f32(width*(pleKernel-1)*pleNGram, 0)}}, true)
		if err != nil || !ready {
			t.Fatalf("StartRoutedDecode: %v %v", ready, err)
		}
		if _, err := s.StartResidentPrefill(); err != nil {
			t.Fatal(err)
		}
		sessions[i] = s
		t.Cleanup(func() { _ = s.Close() })
		inputs[i] = make([]float32, hidden)
		for j := range inputs[i] {
			inputs[i][j] = rng.Float32() - 0.5
		}
		rotaries[i] = f32(2*rotaryHalf, 0.5)
		ples[i] = f32(hidden, 0.2)
	}

	for _, batch := range []int{1, 2, 3, 4, 6, 8, 12, 16} {
		items := make([]backend.RecurrentMoEBatchStepItem, batch)
		for i := range batch {
			items[i] = backend.RecurrentMoEBatchStepItem{
				Session:    sessions[i],
				Input:      inputs[i],
				Rotary:     rotaries[i],
				Embeddings: [][]float32{ples[i]},
			}
		}
		// Reset KV positions to `past` before measuring each batch size.
		for i := range batch {
			sessions[i].indexed.layers[3].position = past
		}
		for range 3 {
			if _, err := m.StepResidentBatch(items); err != nil {
				t.Fatalf("warmup B=%d: %v", batch, err)
			}
		}
		const iters = 20
		samples := make([]float64, iters)
		for it := range iters {
			t0 := time.Now()
			if _, err := m.StepResidentBatch(items); err != nil {
				t.Fatalf("B=%d iter %d: %v", batch, it, err)
			}
			samples[it] = float64(time.Since(t0).Microseconds()) / 1000.0
		}
		slices.Sort(samples)
		med := samples[len(samples)/2]
		t.Logf("BATCH B=%d (4L+248k vocab, past=%d): median=%.3f ms  (agg %.0f tok/s on 4L)", batch, past, med, float64(batch)/(med/1000.0))
	}

	// Detailed per-stage GPU breakdown for B=1, 2, 4, 6, 8 (extrapolated to 40L: 30 DeltaNet + 10 IndexedAttn + 1 PLE + 1 Vocab).
	r := m.r
	st := m.batch
	const maxB = residentBatchMaxTokens
	deltaConvAddr := func(layer int) uint64 { return st.allocation + uint64(4*(st.deltaConvOff+layer*2*maxB)) }
	deltaRecurAddr := func(layer int) uint64 { return st.allocation + uint64(4*(st.deltaRecurOff+layer*2*maxB)) }
	kvKeysAddr := func(layer int) uint64 { return st.allocation + uint64(4*(st.kvKeysOff+layer*2*maxB)) }
	kvValuesAddr := func(layer int) uint64 { return st.allocation + uint64(4*(st.kvValuesOff+layer*2*maxB)) }
	pleHistAddr := st.allocation + uint64(4*st.pleHistOff)
	pleEmbAddr := st.allocation + uint64(4*st.pleEmbOff)
	posAddr := st.allocation + uint64(4*st.posOff)
	rotaryAddr := st.allocation + uint64(4*st.rotaryOff)
	statusAddr := st.allocation + uint64(4*st.controlOff)
	choicesAddr := statusAddr + 8

	measure := func(name string, fn func() error) float64 {
		// Capture a 10-iteration CUDA graph of just this stage so launch overhead = 0!
		var exec uintptr
		err := r.withContext(func() error {
			var e error
			exec, e = r.decodeGraphs.capture(r, func() error {
				for range 10 {
					if err := fn(); err != nil {
						return err
					}
				}
				return nil
			})
			return e
		})
		if err != nil {
			t.Fatalf("capture %s: %v", name, err)
		}
		defer func() { _ = r.withContext(func() error { return r.decodeGraphs.release(exec) }) }()
		var times [7]float64
		var sink int32
		_ = r.withContext(func() error {
			for range 2 {
				_ = r.decodeGraphs.launch(exec, r.decodeGraphs.stream)
				_ = r.d.download(unsafe.Pointer(&sink), statusAddr, 4)
			}
			for it := range times {
				t0 := time.Now()
				if code := r.decodeGraphs.launch(exec, r.decodeGraphs.stream); code != 0 {
					t.Fatalf("launch %s: %d", name, code)
				}
				_ = r.d.download(unsafe.Pointer(&sink), statusAddr, 4)
				times[it] = float64(time.Since(t0).Nanoseconds()) / 1e6 / 10.0
			}
			return nil
		})
		s := times[:]
		slices.Sort(s)
		return s[len(s)/2]
	}

	for _, batch := range []int{1, 2, 4, 6, 8, 12, 16} {
		// Seed staging buffer via one StepResidentBatch call so pointers/routes are realistic!
		items := make([]backend.RecurrentMoEBatchStepItem, batch)
		for i := range batch {
			sessions[i].indexed.layers[3].position = past
			items[i] = backend.RecurrentMoEBatchStepItem{
				Session: sessions[i], Input: inputs[i], Rotary: rotaries[i], Embeddings: [][]float32{ples[i]},
			}
		}
		if _, err := m.StepResidentBatch(items); err != nil {
			t.Fatal(err)
		}
		routes := batch * r.topK
		tile := m.prefill.batchRouteTile(batch)
		groups := (routes + (tile-1)*min(m.numExperts, routes)) / tile

		msRes := measure("res", func() error {
			if batch == 1 {
				return m.residual.forwardDecodeAfterInject(r, m.residual.layers[0][0], m.prefillStack.streams, m.delta.output, m.residual.injection, m.residual.mixed, m.residual.injection)
			}
			return m.residual.injectBeforeMix(r, m.residual.layers[0][0], m.prefillStack.streams, m.delta.output, batch)
		})
		msDelta := measure("delta", func() error {
			return m.delta.forwardBatchWithPrecision(r, m.delta.layers[0], batch, m.residual.mixed, deltaConvAddr(0), deltaRecurAddr(0), st.fp16Delta)
		})
		msAttn := measure("attn", func() error {
			return m.indexed.forwardBatchWithPrecision(r, m.indexed.layers[3], m.residual.mixed, rotaryAddr, kvKeysAddr(3), kvValuesAddr(3), posAddr, m.indexed.shape.maxVisible, batch, st.fp16KV)
		})
		msRoute := measure("route", func() error {
			if batch == 1 {
				if err := m.prefill.router.enqueue(r, 0, 1, m.numExperts, m.residual.mixed); err != nil {
					return err
				}
				return m.enqueueRouteSelection(0, 1, st.normalize, m.prefill.router.output, r.coef, m.ids, statusAddr)
			}
			return m.enqueueBatchRoutes(0, batch, st.normalize, m.residual.mixed, statusAddr)
		})
		msShared := measure("shared", func() error {
			return m.shared.forwardStore(r, 0, batch, m.residual.mixed)
		})
		msExperts := measure("experts", func() error {
			if batch == 1 {
				if err := m.enqueueRouted(0, m.residual.mixed, r.topK); err != nil {
					return err
				}
				return r.reduceExpertsWithBias(r.topK, m.shared.out)
			}
			return m.enqueuePrefillExpertsWithBias(0, batch, m.residual.mixed, groups, m.prefillStack.active, false, false)
		})
		msPLE := measure("ple", func() error {
			return m.enqueueBatchPLE(0, batch, pleEmbAddr, pleHistAddr)
		})
		msVocab := measure("vocab", func() error {
			for off := 0; off < batch; off += st.logitCap {
				chunk := min(st.logitCap, batch-off)
				inAddr := m.residual.mixed + uint64(4*off*r.hidden)
				quantized, err := m.delta.quantizeInput(r, inAddr, r.hidden, chunk)
				if err != nil {
					return err
				}
				if err := m.delta.project(r, m.vocabWeights, inAddr, st.logits, m.vocabRows, r.hidden, chunk, quantized); err != nil {
					return err
				}
				if err := m.enqueueVocabChoices(st.logits, st.partial, choicesAddr+uint64(8*off), chunk); err != nil {
					return err
				}
			}
			return nil
		})
		est40 := 81*msRes + 30*msDelta + 10*msAttn + 40*msRoute + 40*msExperts + msPLE + msVocab
		t.Logf("STAGE B=%d (40L est=%.2f ms = %.0f tok/s): 81*Res=%.2f (%.3f) | 30*Delta=%.2f (%.3f) | 10*Attn=%.2f (%.3f) | 40*Route=%.2f (%.3f) | 40*Shared=%.2f (%.3f) | 40*Experts=%.2f (%.3f) | PLE=%.2f | Vocab=%.2f",
			batch, est40, float64(batch)/(est40/1000.0),
			81*msRes, msRes, 30*msDelta, msDelta, 10*msAttn, msAttn, 40*msRoute, msRoute, 40*msShared, msShared, 40*msExperts, msExperts, msPLE, msVocab)
		if batch == 4 || batch == 8 {
			// Fine-grained sub-stage kernel breakdown inside Res, Delta, Attn, Experts, Vocab.
			mix := m.residual
			d := m.delta
			a := m.indexed
			b := m.prefill
			wRes := mix.layers[0][0]
			hidden32 := int32(r.hidden)
			msResNorm := measure("res_addnorm", func() error {
				return r.gpuLaunch(mix.addNorm, mix.streams, batch, mix.shortNormThreads(),
					unsafe.Pointer(&m.prefillStack.streams), unsafe.Pointer(&d.output), unsafe.Pointer(&mix.injection), unsafe.Pointer(&wRes.norm),
					unsafe.Pointer(&mix.input), unsafe.Pointer(&mix.quantized), unsafe.Pointer(&mix.inputScales),
					unsafe.Pointer(&hidden32), unsafe.Pointer(&wRes.epsilon))
			})
			msResDown := measure("res_down", func() error {
				return mix.enqueueShortDown(r, wRes, batch)
			})
			msResUp := measure("res_up", func() error {
				return mix.finishBlock(r, wRes, batch)
			})

			bankD := d.layers[0]
			msDeltaIn := measure("delta_in", func() error {
				return d.projectInputs(r, bankD, batch, mix.mixed)
			})
			msDeltaConv := measure("delta_conv", func() error {
				s := d.shape
				keyHeads, heads, qkvRows := int32(s.keyHeads), int32(s.valueHeads), int32(s.qkvRows())
				convPtrs := deltaConvAddr(0)
				return r.gpuLaunch(d.convQKGatesBatch, s.keyHeads+s.valueHeads, batch, deltaHeadWidth,
					unsafe.Pointer(&d.qkv), unsafe.Pointer(&convPtrs), unsafe.Pointer(&bankD.conv),
					unsafe.Pointer(&d.convOut), unsafe.Pointer(&d.dot), unsafe.Pointer(&d.a), unsafe.Pointer(&d.b),
					unsafe.Pointer(&bankD.decayLog), unsafe.Pointer(&bankD.timeBias), unsafe.Pointer(&d.decay), unsafe.Pointer(&d.beta),
					unsafe.Pointer(&keyHeads), unsafe.Pointer(&heads), unsafe.Pointer(&qkvRows))
			})
			msDeltaRecur := measure("delta_recur", func() error {
				s := d.shape
				keyHeads, heads, qkvRows := int32(s.keyHeads), int32(s.valueHeads), int32(s.qkvRows())
				recurPtrs := deltaRecurAddr(0)
				kern := d.recurrentBatch
				if st.fp16Delta {
					kern = d.recurrentBatchFP16
				}
				return r.gpuLaunch(kern, s.valueHeads*4, batch, 64,
					unsafe.Pointer(&d.convOut), unsafe.Pointer(&d.dot), unsafe.Pointer(&d.decay), unsafe.Pointer(&d.beta),
					unsafe.Pointer(&recurPtrs), unsafe.Pointer(&d.gated),
					unsafe.Pointer(&keyHeads), unsafe.Pointer(&heads), unsafe.Pointer(&qkvRows))
			})
			msDeltaOut := measure("delta_out", func() error {
				s := d.shape
				heads32 := int32(s.valueHeads)
				if err := r.gpuLaunch(d.outputGate, s.valueHeads, batch, deltaHeadWidth,
					unsafe.Pointer(&d.gated), unsafe.Pointer(&d.z), unsafe.Pointer(&bankD.norm),
					unsafe.Pointer(&d.quantized), unsafe.Pointer(&d.inputScales), unsafe.Pointer(&bankD.epsilon),
					unsafe.Pointer(&bankD.silu), unsafe.Pointer(&heads32)); err != nil {
					return err
				}
				return d.project(r, bankD.output, d.gated, d.output, s.hidden, s.valueColumns(), batch, true)
			})

			layerA := a.layers[3]
			msAttnQKV := measure("attn_qkv", func() error {
				return a.projectInputs(r, layerA, mix.mixed, a.nextKey, a.nextValue, batch)
			})
			msAttnCore := measure("attn_core", func() error {
				s := a.shape
				heads, kvHeads, w, half := int32(s.heads), int32(s.kvHeads), int32(s.width), int32(s.rotaryHalf)
				keysPtrs, valsPtrs := kvKeysAddr(3), kvValuesAddr(3)
				prepKern := a.prepareBatch
				splitKern := a.attendSplitKBatch
				if st.fp16KV {
					prepKern = a.prepareBatchFP16
					splitKern = a.attendSplitKBatchFP16
				}
				if err := r.gpuLaunch(prepKern, s.heads+s.kvHeads, batch, 256,
					unsafe.Pointer(&a.query), unsafe.Pointer(&a.nextKey), unsafe.Pointer(&a.nextValue),
					unsafe.Pointer(&layerA.queryNorm), unsafe.Pointer(&layerA.keyNorm), unsafe.Pointer(&rotaryAddr),
					unsafe.Pointer(&keysPtrs), unsafe.Pointer(&valsPtrs), unsafe.Pointer(&posAddr),
					unsafe.Pointer(&heads), unsafe.Pointer(&kvHeads), unsafe.Pointer(&w), unsafe.Pointer(&half), unsafe.Pointer(&layerA.epsilon)); err != nil {
					return err
				}
				const splits = indexedAttentionDecodeSplits
				splitOutWords := batch * s.heads * splits * s.width
				splitMeta := a.intermediate + uint64(4*splitOutWords)
				mode, scale := prefillAVXMode(s.width), float32(1/math.Sqrt(float64(s.width)))
				maxN := (s.maxVisible + splits - 1) / splits
				splitScoreBytes := 4 * maxN
				splits32 := int32(splits)
				if err := r.gpuLaunchShared(splitKern, s.heads*splits, batch, 256, splitScoreBytes,
					unsafe.Pointer(&a.query), unsafe.Pointer(&keysPtrs), unsafe.Pointer(&valsPtrs), unsafe.Pointer(&posAddr),
					unsafe.Pointer(&a.intermediate), unsafe.Pointer(&splitMeta),
					unsafe.Pointer(&heads), unsafe.Pointer(&kvHeads),
					unsafe.Pointer(&splits32), unsafe.Pointer(&scale), unsafe.Pointer(&mode)); err != nil {
					return err
				}
				return r.gpuLaunch(a.attendReduce, s.heads, batch, 256,
					unsafe.Pointer(&a.query), unsafe.Pointer(&a.intermediate), unsafe.Pointer(&splitMeta),
					unsafe.Pointer(&a.quantized), unsafe.Pointer(&a.inputScales),
					unsafe.Pointer(&heads), unsafe.Pointer(&splits32))
			})
			msAttnOut := measure("attn_out", func() error {
				return a.project(r, layerA.output, a.intermediate, a.output, a.shape.hidden, a.shape.output(), batch, true)
			})

			msExpGate := measure("exp_gate", func() error {
				return m.prefillMatVec(m.banks[0][0], b.inputRot, b.gate, b.tokenIDs, m.prefillStack.active, 2*r.width, r.hidden, m.gateBytes, groups, batch)
			})
			msExpDown := measure("exp_down", func() error {
				return m.prefillMatVec(m.banks[0][1], b.act, b.partial, 0, m.prefillStack.active, r.hidden, r.width, m.downBytes, groups, batch)
			})
			msExpMisc := measure("exp_misc", func() error {
				if err := m.rotateInput(mix.mixed, b.inputRot, r.hidden, batch); err != nil {
					return err
				}
				if err := m.swigluRotate(b.gate, b.act, r.width, routes); err != nil {
					return err
				}
				topK32 := int32(r.topK)
				var bias uint64
				return r.gpuLaunch(b.reduce, (r.hidden/4+31)/32, batch, 32, unsafe.Pointer(&b.partial),
					unsafe.Pointer(&b.scatter), unsafe.Pointer(&b.weights), unsafe.Pointer(&b.out), unsafe.Pointer(&bias),
					unsafe.Pointer(&hidden32), unsafe.Pointer(&topK32))
			})

			t.Logf("  SUB B=%d: Res(81x)=[norm=%.2f down=%.2f up=%.2f] | Delta(30x)=[in=%.2f conv=%.2f recur=%.2f out=%.2f] | Attn(10x)=[qkv=%.2f core=%.2f out=%.2f] | Exp(40x)=[gate=%.2f down=%.2f misc=%.2f]",
				batch,
				81*msResNorm, 81*msResDown, 81*msResUp,
				30*msDeltaIn, 30*msDeltaConv, 30*msDeltaRecur, 30*msDeltaOut,
				10*msAttnQKV, 10*msAttnCore, 10*msAttnOut,
				40*msExpGate, 40*msExpDown, 40*msExpMisc)
		}
	}
}

func TestRecurrentMoECUDAFP16StateParity(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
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
		maxVisible  = 256
		vocabSize   = 2048
		prefillToks = 128
		pleKernel   = 4
		pleNGram    = 3
		steps       = 3
	)
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	rng := rand.New(rand.NewSource(919))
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
		t.Fatalf("NewResidentExperts: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	if err := m.EnableTQ3PrefillWithTile(prefillToks, 16); err != nil {
		t.Fatalf("EnableTQ3PrefillWithTile: %v", err)
	}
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
			Gate: bf16(sharedWidth*hidden, 0.02), Up: bf16(sharedWidth*hidden, 0.02),
			Down: bf16(hidden*sharedWidth, 0.02), Score: bf16(hidden, 0.02), Width: sharedWidth,
		}); err != nil {
			t.Fatalf("LoadSharedExpertBF16: %v", err)
		}
		if err := m.LoadPrefillRouterBF16(l, bf16(numExperts*hidden, 0.05)); err != nil {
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
	if err := m.EnableRoutedDecodeGraph(); err != nil {
		t.Fatalf("EnableRoutedDecodeGraph: %v", err)
	}

	type seqInit struct {
		delta  []backend.DeltaNetBoundary
		kvK    []float32
		kvV    []float32
		pleH   []float32
		inputs [][]float32
		rotary [][]float32
		pleEmb [][]float32
	}
	staggeredPos := []int{3, 17, 45, 7, 29, 11, 63, 2}
	inits := make([]seqInit, 8)
	for i, pos := range staggeredPos {
		var delta []backend.DeltaNetBoundary
		for l := range 3 {
			delta = append(delta, backend.DeltaNetBoundary{
				Layer:       l,
				Convolution: vec(3*qkvRows, 0.1),
				Recurrent:   vec(valueHeads*deltaW*deltaW, 0.02),
			})
		}
		si := seqInit{
			delta: delta, kvK: vec(pos*kvHeads*attnW, 0.2), kvV: vec(pos*kvHeads*attnW, 0.2),
			pleH: vec(width*(pleKernel-1)*pleNGram, 0.1),
			inputs: make([][]float32, steps), rotary: make([][]float32, steps), pleEmb: make([][]float32, steps),
		}
		for st := range steps {
			si.inputs[st] = vec(hidden, 0.5)
			si.rotary[st] = vec(2*rotaryHalf, 0.7)
			si.pleEmb[st] = vec(hidden, 0.4)
		}
		inits[i] = si
	}
	newSession := func(init seqInit) *deltaNetDecodeSession {
		raw, err := m.StartDeltaNetDecode(init.delta)
		if err != nil {
			t.Fatalf("StartDeltaNetDecode: %v", err)
		}
		s := raw.(*deltaNetDecodeSession)
		ready, err := s.LoadIndexedAttentionContext([]backend.IndexedAttentionBoundary{{Layer: 3, Keys: init.kvK, Values: init.kvV}}, maxVisible)
		if err != nil || !ready {
			t.Fatalf("LoadIndexedAttentionContext: ready=%v err=%v", ready, err)
		}
		ready, err = s.StartRoutedDecode([]backend.RecurrentMoEDecodePLEBoundary{{Layer: 0, History: init.pleH}}, true)
		if err != nil || !ready {
			t.Fatalf("StartRoutedDecode: ready=%v err=%v", ready, err)
		}
		ready, err = s.StartResidentPrefill()
		if err != nil || !ready {
			t.Fatalf("StartResidentPrefill: ready=%v err=%v", ready, err)
		}
		return s
	}

	// 0. Direct single-layer precision proof (no MoE routing boundary flips):
	// DeltaNet FP16 vs FP32 and IndexedAttention FP16 vs FP32 must agree to ~1e-3.
	{
		m.SetFP16State(false, false)
		s32 := newSession(inits[0])
		d32 := make([]float32, hidden)
		a32 := make([]float32, hidden)
		if err := s32.ForwardDeltaNetToken(0, d32, inits[0].inputs[0]); err != nil {
			t.Fatalf("ForwardDeltaNetToken FP32: %v", err)
		}
		if err := s32.ForwardIndexedAttentionToken(3, a32, inits[0].inputs[0], inits[0].rotary[0]); err != nil {
			t.Fatalf("ForwardIndexedAttentionToken FP32: %v", err)
		}
		_ = s32.Close()

		m.SetFP16State(true, true)
		s16 := newSession(inits[0])
		d16 := make([]float32, hidden)
		a16 := make([]float32, hidden)
		if err := s16.ForwardDeltaNetToken(0, d16, inits[0].inputs[0]); err != nil {
			t.Fatalf("ForwardDeltaNetToken FP16: %v", err)
		}
		if err := s16.ForwardIndexedAttentionToken(3, a16, inits[0].inputs[0], inits[0].rotary[0]); err != nil {
			t.Fatalf("ForwardIndexedAttentionToken FP16: %v", err)
		}
		_ = s16.Close()

		var maxD, maxA float64
		for i := range hidden {
			if d := math.Abs(float64(d16[i] - d32[i])); d > maxD {
				maxD = d
			}
			if d := math.Abs(float64(a16[i] - a32[i])); d > maxA {
				maxA = d
			}
		}
		t.Logf("Single-layer FP16 vs FP32: DeltaNet maxDiff=%.6g, IndexedAttn maxDiff=%.6g", maxD, maxA)
		if maxD > 1e-2 || maxA > 1e-2 {
			t.Fatalf("single-layer FP16 precision error too high: delta=%g attn=%g", maxD, maxA)
		}
	}

	// 1. FP32 baseline
	m.SetFP16State(false, false)
	var fp32DeltaBytes, fp32KVBytes int
	fp32Logits := make([][][]float32, 8)
	for i := range 8 {
		s := newSession(inits[i])
		fp32DeltaBytes, fp32KVBytes = s.bytes, s.indexed.bytes
		fp32Logits[i] = make([][]float32, steps)
		for st := range steps {
			res, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
				Session: s, Input: inits[i].inputs[st], Rotary: inits[i].rotary[st],
				Embeddings: [][]float32{inits[i].pleEmb[st]}, NeedLogits: true,
			}})
			if err != nil {
				t.Fatalf("FP32 B=1: %v", err)
			}
			fp32Logits[i][st] = res[0].Logits
		}
		_ = s.Close()
	}

	// 2. FP16 B=1 reference + exact VRAM halving check
	m.SetFP16State(true, true)
	var fp16DeltaBytes, fp16KVBytes int
	fp16Ref := make([][][]float32, 8)
	var maxVsFP32 float64
	argmaxMatch, argmaxTotal := 0, 0
	for i := range 8 {
		s := newSession(inits[i])
		fp16DeltaBytes, fp16KVBytes = s.bytes, s.indexed.bytes
		fp16Ref[i] = make([][]float32, steps)
		for st := range steps {
			res, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
				Session: s, Input: inits[i].inputs[st], Rotary: inits[i].rotary[st],
				Embeddings: [][]float32{inits[i].pleEmb[st]}, NeedLogits: true,
			}})
			if err != nil {
				t.Fatalf("FP16 B=1: %v", err)
			}
			fp16Ref[i][st] = res[0].Logits
			best32, best16 := 0, 0
			for j := range vocabSize {
				if fp32Logits[i][st][j] > fp32Logits[i][st][best32] {
					best32 = j
				}
				if res[0].Logits[j] > res[0].Logits[best16] {
					best16 = j
				}
				if d := math.Abs(float64(res[0].Logits[j] - fp32Logits[i][st][j])); d > maxVsFP32 {
					maxVsFP32 = d
				}
			}
			if best32 == best16 {
				argmaxMatch++
			}
			argmaxTotal++
		}
		_ = s.Close()
	}
	if fp16KVBytes != fp32KVBytes/2 {
		t.Fatalf("FP16 KV bytes = %d, want %d (half of %d)", fp16KVBytes, fp32KVBytes/2, fp32KVBytes)
	}
	wantDelta := 3 * (4*3*qkvRows + 2*valueHeads*deltaW*deltaW)
	if fp16DeltaBytes != wantDelta {
		t.Fatalf("FP16 Delta bytes = %d, want %d (FP32=%d)", fp16DeltaBytes, wantDelta, fp32DeltaBytes)
	}
	t.Logf("VRAM/session (4L): KV %d -> %d B (-50%%), Delta %d -> %d B (-%.1f%%)",
		fp32KVBytes, fp16KVBytes, fp32DeltaBytes, fp16DeltaBytes, 100*(1-float64(fp16DeltaBytes)/float64(fp32DeltaBytes)))
	t.Logf("FP16 vs FP32 (4L 256-expert MoE): max |logit diff| = %.6g, argmax match = %d/%d", maxVsFP32, argmaxMatch, argmaxTotal)
	if argmaxMatch != argmaxTotal {
		t.Fatalf("FP16 vs FP32 argmax mismatch: %d/%d", argmaxMatch, argmaxTotal)
	}

	// 3. Bit-exact 0.0 parity between FP16 B=8 and FP16 B=1
	batchSess := make([]*deltaNetDecodeSession, 8)
	for i := range 8 {
		batchSess[i] = newSession(inits[i])
		defer batchSess[i].Close()
	}
	var maxBatchDiff float64
	for st := range steps {
		items := make([]backend.RecurrentMoEBatchStepItem, 8)
		for i := range 8 {
			items[i] = backend.RecurrentMoEBatchStepItem{
				Session: batchSess[i], Input: inits[i].inputs[st], Rotary: inits[i].rotary[st],
				Embeddings: [][]float32{inits[i].pleEmb[st]}, NeedLogits: true,
			}
		}
		res, err := m.StepResidentBatch(items)
		if err != nil {
			t.Fatalf("FP16 B=8 step %d: %v", st, err)
		}
		for i := range 8 {
			for j := range vocabSize {
				if d := math.Abs(float64(res[i].Logits[j] - fp16Ref[i][st][j])); d > maxBatchDiff {
					maxBatchDiff = d
				}
			}
		}
	}
	t.Logf("FP16 B=8 vs FP16 B=1 max |logit diff| = %g", maxBatchDiff)
	if maxBatchDiff != 0 {
		t.Fatalf("FP16 B=8 diverged from FP16 B=1 by %g (want 0)", maxBatchDiff)
	}

	// 4. Verify ForwardPrefillBlock (prompt prefill -> decode) on zero-init FP16 session
	rawZ, err := m.StartZeroDeltaNetDecode([]int{0, 1, 2})
	if err != nil {
		t.Fatalf("StartZeroDeltaNetDecode FP16: %v", err)
	}
	sessZ := rawZ.(*deltaNetDecodeSession)
	defer sessZ.Close()
	ready, err := sessZ.LoadIndexedAttentionContext([]backend.IndexedAttentionBoundary{{Layer: 3}}, maxVisible)
	if err != nil || !ready {
		t.Fatalf("LoadIndexedAttentionContext zero FP16: ready=%v err=%v", ready, err)
	}
	ready, err = sessZ.StartRoutedDecode([]backend.RecurrentMoEDecodePLEBoundary{{Layer: 0, History: make([]float32, width*(pleKernel-1)*pleNGram)}}, true)
	if err != nil || !ready {
		t.Fatalf("StartRoutedDecode zero FP16: ready=%v err=%v", ready, err)
	}
	ready, err = sessZ.StartResidentPrefill()
	if err != nil || !ready {
		t.Fatalf("StartResidentPrefill zero FP16: ready=%v err=%v", ready, err)
	}
	const promptLen = 12
	lastStreams := make([]float32, width)
	promptIn := vec(promptLen*hidden, 0.2)
	promptRot := vec(promptLen*2*rotaryHalf, 0.7)
	promptPLE := [][]float32{vec(promptLen*hidden, 0.4)}
	if err := sessZ.ForwardResidentPrefill(lastStreams, promptIn, promptRot, promptPLE); err != nil {
		t.Fatalf("ForwardResidentPrefill FP16: %v", err)
	}
	if sessZ.indexed.layers[3].position != promptLen {
		t.Fatalf("FP16 prefill position = %d, want %d", sessZ.indexed.layers[3].position, promptLen)
	}
	resZ, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
		Session: sessZ, Input: inits[0].inputs[0], Rotary: inits[0].rotary[0],
		Embeddings: [][]float32{inits[0].pleEmb[0]}, NeedLogits: true,
	}})
	if err != nil {
		t.Fatalf("StepResidentBatch after FP16 prefill: %v", err)
	}
	for i, v := range resZ[0].Logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("NaN/Inf logit[%d] after FP16 prefill: %v", i, v)
		}
	}
	t.Logf("FP16 ForwardResidentPrefill (%d tokens) -> StepResidentBatch PASS, logit[0]=%.5f", promptLen, resZ[0].Logits[0])
}

func TestRecurrentMoECUDACloneAndCopyFromParity(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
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
		maxVisible  = 256
		vocabSize   = 2048
		prefillToks = 128
		pleKernel   = 4
		pleNGram    = 3
	)
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	rng := rand.New(rand.NewSource(903))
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
		t.Fatalf("NewResidentExperts: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	if err := m.EnableTQ3PrefillWithTile(prefillToks, 16); err != nil {
		t.Fatalf("EnableTQ3PrefillWithTile: %v", err)
	}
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
			Gate: bf16(sharedWidth*hidden, 0.02), Up: bf16(sharedWidth*hidden, 0.02),
			Down: bf16(hidden*sharedWidth, 0.02), Score: bf16(hidden, 0.02), Width: sharedWidth,
		}); err != nil {
			t.Fatalf("LoadSharedExpertBF16: %v", err)
		}
		if err := m.LoadPrefillRouterBF16(l, bf16(numExperts*hidden, 0.05)); err != nil {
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
	if err := m.EnableRoutedDecodeGraph(); err != nil {
		t.Fatalf("EnableRoutedDecodeGraph: %v", err)
	}

	const promptLen = 24
	promptIn := vec(promptLen*hidden, 0.25)
	promptRot := vec(promptLen*2*rotaryHalf, 0.7)
	promptPLE := [][]float32{vec(promptLen*hidden, 0.35)}
	sharedIn := vec(hidden, 0.4)
	sharedRot := vec(2*rotaryHalf, 0.6)
	sharedPLE := [][]float32{vec(hidden, 0.3)}
	branchIn := make([][]float32, 8)
	for i := range 8 {
		branchIn[i] = vec(hidden, 0.5)
	}

	for _, fp16 := range []bool{false, true} {
		label := "FP32"
		if fp16 {
			label = "FP16"
		}
		m.SetFP16State(fp16, fp16)

		raw0, err := m.StartZeroDeltaNetDecode([]int{0, 1, 2})
		if err != nil {
			t.Fatalf("%s StartZeroDeltaNetDecode: %v", label, err)
		}
		s0 := raw0.(*deltaNetDecodeSession)
		ready, err := s0.LoadIndexedAttentionContext([]backend.IndexedAttentionBoundary{{Layer: 3}}, maxVisible)
		if err != nil || !ready {
			t.Fatalf("%s LoadIndexedAttentionContext: %v %v", label, ready, err)
		}
		ready, err = s0.StartRoutedDecode([]backend.RecurrentMoEDecodePLEBoundary{{Layer: 0, History: make([]float32, width*(pleKernel-1)*pleNGram)}}, true)
		if err != nil || !ready {
			t.Fatalf("%s StartRoutedDecode: %v %v", label, ready, err)
		}
		ready, err = s0.StartResidentPrefill()
		if err != nil || !ready {
			t.Fatalf("%s StartResidentPrefill: %v %v", label, ready, err)
		}
		if err := s0.ForwardResidentPrefill(make([]float32, width), promptIn, promptRot, promptPLE); err != nil {
			t.Fatalf("%s ForwardResidentPrefill: %v", label, err)
		}

		// Fork 7 clones from single prefill via GPU D2D Clone().
		sessions := make([]*deltaNetDecodeSession, 8)
		sessions[0] = s0
		cloneStart := time.Now()
		for i := 1; i < 8; i++ {
			cloned, err := s0.Clone()
			if err != nil {
				t.Fatalf("%s Clone[%d]: %v", label, i, err)
			}
			sessions[i] = cloned.(*deltaNetDecodeSession)
		}
		cloneMs := float64(time.Since(cloneStart).Microseconds()) / 1000.0

		bytesBeforeCheckpoint := m.Stats().TotalDeviceBufferBytes
		restoreSlot0, err := sessions[0].CheckpointResidentPrompt()
		if err != nil {
			t.Fatalf("%s CheckpointResidentPrompt[0]: %v", label, err)
		}
		if got := m.Stats().TotalDeviceBufferBytes; got != bytesBeforeCheckpoint {
			t.Fatalf("%s CheckpointResidentPrompt allocated bytes: before=%d after=%d", label, bytesBeforeCheckpoint, got)
		}
		// Step 1: identical input across all 8 -> bit-exact 0.0 logit parity.
		items := make([]backend.RecurrentMoEBatchStepItem, 8)
		for i := range 8 {
			items[i] = backend.RecurrentMoEBatchStepItem{
				Session: sessions[i], Input: sharedIn, Rotary: sharedRot, Embeddings: sharedPLE, NeedLogits: true,
			}
		}
		res, err := m.StepResidentBatch(items)
		if err != nil {
			t.Fatalf("%s StepResidentBatch post-clone: %v", label, err)
		}
		var maxCloneDiff float64
		for i := 1; i < 8; i++ {
			for j := range vocabSize {
				if d := math.Abs(float64(res[i].Logits[j] - res[0].Logits[j])); d > maxCloneDiff {
					maxCloneDiff = d
				}
			}
		}
		if maxCloneDiff != 0 {
			t.Fatalf("%s post-Clone maxDiff = %g, want 0", label, maxCloneDiff)
		}

		initialLogits0 := append([]float32(nil), res[0].Logits...)
		// Diverge all 8 sessions for 3 steps with distinct inputs.
		for range 3 {
			for i := range 8 {
				items[i].Input = branchIn[i]
			}
			res, err = m.StepResidentBatch(items)
			if err != nil {
				t.Fatalf("%s diverge step: %v", label, err)
			}
		}
		var divergeDiff float64
		for j := range vocabSize {
			if d := math.Abs(float64(res[5].Logits[j] - res[2].Logits[j])); d > divergeDiff {
				divergeDiff = d
			}
		}
		if divergeDiff == 0 {
			t.Fatalf("%s expected branches 2 and 5 to diverge", label)
		}

		// Beam prune: overwrite slots 5 and 7 in-place from survivor slot 2 with ZERO VRAM allocation.
		bytesBefore := m.Stats().TotalDeviceBufferBytes
		copyStart := time.Now()
		if err := sessions[5].CopyFrom(sessions[2]); err != nil {
			t.Fatalf("%s CopyFrom(5<-2): %v", label, err)
		}
		if err := sessions[7].CopyFrom(sessions[2]); err != nil {
			t.Fatalf("%s CopyFrom(7<-2): %v", label, err)
		}
		copyMs := float64(time.Since(copyStart).Microseconds()) / 1000.0
		if got := m.Stats().TotalDeviceBufferBytes; got != bytesBefore {
			t.Fatalf("%s CopyFrom allocated bytes: before=%d after=%d", label, bytesBefore, got)
		}

		// Next 2 steps with identical input: slots 2, 5, 7 must match bit-exact 0.0, while slot 0 remains distinct.
		for range 2 {
			for i := range 8 {
				items[i].Input = sharedIn
			}
			res, err = m.StepResidentBatch(items)
			if err != nil {
				t.Fatalf("%s post-CopyFrom step: %v", label, err)
			}
			var maxCopyDiff, keepDiff float64
			for j := range vocabSize {
				if d := math.Abs(float64(res[5].Logits[j] - res[2].Logits[j])); d > maxCopyDiff {
					maxCopyDiff = d
				}
				if d := math.Abs(float64(res[7].Logits[j] - res[2].Logits[j])); d > maxCopyDiff {
					maxCopyDiff = d
				}
				if d := math.Abs(float64(res[0].Logits[j] - res[2].Logits[j])); d > keepDiff {
					keepDiff = d
				}
			}
			if maxCopyDiff != 0 {
				t.Fatalf("%s post-CopyFrom maxDiff = %g, want 0", label, maxCopyDiff)
			}
			if keepDiff == 0 {
				t.Fatalf("%s slot 0 unexpectedly collided with slot 2", label)
			}
		}

		if err := restoreSlot0(); err != nil {
			t.Fatalf("%s restore slot0: %v", label, err)
		}
		for i := range 8 {
			items[i] = backend.RecurrentMoEBatchStepItem{
				Session: sessions[i], Input: sharedIn, Rotary: sharedRot, Embeddings: sharedPLE, NeedLogits: true,
			}
		}
		res, err = m.StepResidentBatch(items)
		if err != nil {
			t.Fatalf("%s StepResidentBatch post-restore: %v", label, err)
		}
		for j := range vocabSize {
			got, want := res[0].Logits[j], initialLogits0[j]
			if math.IsNaN(float64(got)) || math.IsInf(float64(got), 0) {
				t.Fatalf("%s post-restore slot0 logit[%d] not finite: %v", label, j, got)
			}
			if math.Float32bits(got) != math.Float32bits(want) {
				t.Fatalf("%s post-restore slot0 logit[%d] bits=%08x want %08x", label, j, math.Float32bits(got), math.Float32bits(want))
			}
		}
		if err := restoreSlot0(); err == nil {
			t.Fatal("reused a consumed prompt checkpoint")
		}
		for i := range 8 {
			if err := sessions[i].Close(); err != nil {
				t.Fatalf("%s close[%d]: %v", label, i, err)
			}
		}
		t.Logf("%s GPU D2D state fork PASS: 7x Clone=%.3f ms, 2x in-place CopyFrom=%.3f ms (0 B alloc), maxDiff=0.0", label, cloneMs, copyMs)
	}
}

func TestRecurrentMoECUDATopKAndSkipReadoutParity(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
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
		vocabSize   = 248320 // exact RecurrentMoE-35B vocab size!
		prefillToks = 128
		pleKernel   = 4
		pleNGram    = 3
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
		t.Fatalf("NewResidentExperts: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	if err := m.EnableTQ3PrefillWithTile(prefillToks, 16); err != nil {
		t.Fatalf("EnableTQ3PrefillWithTile: %v", err)
	}
	width := streams * hidden
	for l := range numLayers {
		for _, mlp := range []bool{false, true} {
			if err := m.LoadResidualMix(l, mlp, backend.ResidualMixWeights{
				Down: q4(rank, width), Up: q4(width, rank), Norm: normVec(width), Injection: vec(width*streams, 0.01), Streams: streams, Epsilon: 1e-6,
			}); err != nil {
				t.Fatalf("LoadResidualMix: %v", err)
			}
		}
		if err := m.LoadSharedExpertBF16(l, backend.SharedExpertBF16Weights{
			Gate: bf16(sharedWidth*hidden, 0.02), Up: bf16(sharedWidth*hidden, 0.02),
			Down: bf16(hidden*sharedWidth, 0.02), Score: bf16(hidden, 0.02), Width: sharedWidth,
		}); err != nil {
			t.Fatalf("LoadSharedExpertBF16: %v", err)
		}
		if err := m.LoadPrefillRouterBF16(l, bf16(numExperts*hidden, 0.05)); err != nil {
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
	if err := m.EnableRoutedDecodeGraph(); err != nil {
		t.Fatalf("EnableRoutedDecodeGraph: %v", err)
	}
	if !m.SupportsCompactReadout() {
		t.Fatalf("expected ResidentExperts.SupportsCompactReadout() == true")
	}

	m.SetFP16State(true, true)
	openSess := func() *deltaNetDecodeSession {
		raw, err := m.StartZeroDeltaNetDecode([]int{0, 1, 2})
		if err != nil {
			t.Fatalf("StartZeroDeltaNetDecode: %v", err)
		}
		s := raw.(*deltaNetDecodeSession)
		if ok, err := s.LoadIndexedAttentionContext([]backend.IndexedAttentionBoundary{{Layer: 3}}, maxVisible); err != nil || !ok {
			t.Fatalf("LoadIndexedAttentionContext: %v %v", ok, err)
		}
		if ok, err := s.StartRoutedDecode([]backend.RecurrentMoEDecodePLEBoundary{{Layer: 0, History: make([]float32, width*(pleKernel-1)*pleNGram)}}, true); err != nil || !ok {
			t.Fatalf("StartRoutedDecode: %v %v", ok, err)
		}
		if ok, err := s.StartResidentPrefill(); err != nil || !ok {
			t.Fatalf("StartResidentPrefill: %v %v", ok, err)
		}
		return s
	}

	selectedIDs := []int32{0, 7, 128, 4095, 65535, 123456, 200000, 248319}
	for _, batch := range []int{1, 8, 12, 16} {
		// Create two identical sets of sessions: ref (full logits) vs test (TopK / SelectedLogits / SkipReadout).
		refSess := make([]*deltaNetDecodeSession, batch)
		testSess := make([]*deltaNetDecodeSession, batch)
		inputs := make([][]float32, batch)
		rot := vec(2*rotaryHalf, 0.5)
		ple := [][]float32{vec(hidden, 0.3)}
		for b := range batch {
			refSess[b] = openSess()
			defer refSess[b].Close()
			testSess[b] = openSess()
			defer testSess[b].Close()
			inputs[b] = vec(hidden, 0.4)
		}

		// 1. Test SkipReadout over 2 advance steps followed by TopK+SelectedLogits step vs full-logit ref.
		for range 2 {
			refItems := make([]backend.RecurrentMoEBatchStepItem, batch)
			skipItems := make([]backend.RecurrentMoEBatchStepItem, batch)
			for b := range batch {
				refItems[b] = backend.RecurrentMoEBatchStepItem{Session: refSess[b], Input: inputs[b], Rotary: rot, Embeddings: ple}
				skipItems[b] = backend.RecurrentMoEBatchStepItem{Session: testSess[b], Input: inputs[b], Rotary: rot, Embeddings: ple, SkipReadout: true}
			}
			if _, err := m.StepResidentBatch(refItems); err != nil {
				t.Fatalf("B=%d ref advance: %v", batch, err)
			}
			if _, err := m.StepResidentBatch(skipItems); err != nil {
				t.Fatalf("B=%d skip advance: %v", batch, err)
			}
		}

		// 2. Step 3: full logits on ref vs TopK=64 + SelectedLogits on test!
		refItems := make([]backend.RecurrentMoEBatchStepItem, batch)
		testItems := make([]backend.RecurrentMoEBatchStepItem, batch)
		for b := range batch {
			refItems[b] = backend.RecurrentMoEBatchStepItem{Session: refSess[b], Input: inputs[b], Rotary: rot, Embeddings: ple, NeedLogits: true}
			testItems[b] = backend.RecurrentMoEBatchStepItem{Session: testSess[b], Input: inputs[b], Rotary: rot, Embeddings: ple, TopK: 64, SelectedLogits: selectedIDs}
		}
		refRes, err := m.StepResidentBatch(refItems)
		if err != nil {
			t.Fatalf("B=%d ref full logits: %v", batch, err)
		}
		testRes, err := m.StepResidentBatch(testItems)
		if err != nil {
			t.Fatalf("B=%d compact TopK+Selected: %v", batch, err)
		}

		type pair struct {
			id  int32
			val float32
		}
		var maxLogZErr, maxEntErr float64
		for b := range batch {
			full := refRes[b].Logits
			if testRes[b].GreedyToken != refRes[b].GreedyToken {
				t.Fatalf("B=%d slot %d GreedyToken=%d, want %d", batch, b, testRes[b].GreedyToken, refRes[b].GreedyToken)
			}
			// Reference Top-64 + FP64 online-softmax (max, logZ, entropy).
			pairs := make([]pair, len(full))
			maxV := math.Inf(-1)
			for i, v := range full {
				pairs[i] = pair{int32(i), v}
				if float64(v) > maxV {
					maxV = float64(v)
				}
			}
			// Partial sort top 64 (exact tie-break by smaller id).
			for i := range 64 {
				best := i
				for j := i + 1; j < len(pairs); j++ {
					if pairs[j].val > pairs[best].val || (pairs[j].val == pairs[best].val && pairs[j].id < pairs[best].id) {
						best = j
					}
				}
				pairs[i], pairs[best] = pairs[best], pairs[i]
			}
			var sumExp, sumDiffExp float64
			for _, v := range full {
				d := float64(v) - maxV
				e := math.Exp(d)
				sumExp += e
				sumDiffExp += d * e
			}
			refLogZ := maxV + math.Log(sumExp)
			refEnt := math.Log(sumExp) - sumDiffExp/sumExp
			if refEnt < 0 {
				refEnt = 0
			}

			if len(testRes[b].TopKIDs) != 64 || len(testRes[b].TopKLogits) != 64 {
				t.Fatalf("B=%d slot %d TopK len = (%d, %d), want 64", batch, b, len(testRes[b].TopKIDs), len(testRes[b].TopKLogits))
			}
			for j := range 64 {
				if testRes[b].TopKIDs[j] != pairs[j].id || testRes[b].TopKLogits[j] != pairs[j].val {
					t.Fatalf("B=%d slot %d TopK[%d]=(%d,%g), want (%d,%g)",
						batch, b, j, testRes[b].TopKIDs[j], testRes[b].TopKLogits[j], pairs[j].id, pairs[j].val)
				}
			}
			if testRes[b].LogitMax != float32(maxV) {
				t.Fatalf("B=%d slot %d LogitMax=%g, want %g", batch, b, testRes[b].LogitMax, float32(maxV))
			}
			if d := math.Abs(float64(testRes[b].LogZ) - refLogZ); d > maxLogZErr {
				maxLogZErr = d
			}
			if d := math.Abs(float64(testRes[b].Entropy) - refEnt); d > maxEntErr {
				maxEntErr = d
			}
			if len(testRes[b].SelectedValues) != len(selectedIDs) {
				t.Fatalf("B=%d slot %d SelectedValues len = %d, want %d", batch, b, len(testRes[b].SelectedValues), len(selectedIDs))
			}
			for j, id := range selectedIDs {
				if testRes[b].SelectedValues[j] != full[id] {
					t.Fatalf("B=%d slot %d SelectedValues[%d](id=%d)=%g, want %g", batch, b, j, id, testRes[b].SelectedValues[j], full[id])
				}
			}
		}
		if maxLogZErr > 1e-4 || maxEntErr > 1e-4 {
			t.Fatalf("B=%d softmax metrics error too large: logZErr=%g entErr=%g", batch, maxLogZErr, maxEntErr)
		}

		// 3. Measure timing comparison (warmed graphs): FullLogits vs TopK vs SkipReadout!
		benchMode := func(build func(b int) backend.RecurrentMoEBatchStepItem) float64 {
			items := make([]backend.RecurrentMoEBatchStepItem, batch)
			for b := range batch {
				items[b] = build(b)
			}
			// Warmup (captures graph if needed)
			if _, err := m.StepResidentBatch(items); err != nil {
				t.Fatalf("bench warmup: %v", err)
			}
			const iters = 6
			start := time.Now()
			for range iters {
				if _, err := m.StepResidentBatch(items); err != nil {
					t.Fatalf("bench step: %v", err)
				}
			}
			return float64(time.Since(start).Microseconds()) / (1000.0 * iters)
		}
		msFull := benchMode(func(b int) backend.RecurrentMoEBatchStepItem {
			return backend.RecurrentMoEBatchStepItem{Session: testSess[b], Input: inputs[b], Rotary: rot, Embeddings: ple, NeedLogits: true}
		})
		msTopK := benchMode(func(b int) backend.RecurrentMoEBatchStepItem {
			return backend.RecurrentMoEBatchStepItem{Session: testSess[b], Input: inputs[b], Rotary: rot, Embeddings: ple, TopK: 64}
		})
		msSkip := benchMode(func(b int) backend.RecurrentMoEBatchStepItem {
			return backend.RecurrentMoEBatchStepItem{Session: testSess[b], Input: inputs[b], Rotary: rot, Embeddings: ple, SkipReadout: true}
		})
		t.Logf("B=%d (vocab=%d, logitCap=%d) PASS: Top-64/Selected/SkipReadout BIT-EXACT (0.0), logZErr=%.2e entErr=%.2e | FullLogits=%.2f ms vs GPU-Top64=%.2f ms vs SkipReadout=%.2f ms",
			batch, vocabSize, m.batch.logitCap, maxLogZErr, maxEntErr, msFull, msTopK, msSkip)
	}
}

func TestRecurrentMoECUDAMultiLoRAParity(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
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
		vocabSize   = 2048
		prefillToks = 128
		pleKernel   = 4
		pleNGram    = 3
		loraRank    = 8
	)
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	rng := rand.New(rand.NewSource(8842))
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
	m, err := NewResidentExperts(context.Background(), 0, hidden, expertWidth, topK, numLayers, numExperts, packing, spec,
		func(layer int, down bool) ([]byte, error) {
			if down {
				return downBanks[layer], nil
			}
			return gateBanks[layer], nil
		}, 1)
	if err != nil {
		t.Fatalf("NewResidentExperts: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	if err := m.EnableTQ3PrefillWithTile(prefillToks, 16); err != nil {
		t.Fatalf("EnableTQ3PrefillWithTile: %v", err)
	}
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
	if err := m.EnableRoutedDecodeGraph(); err != nil {
		t.Fatalf("EnableRoutedDecodeGraph: %v", err)
	}

	makeNeedle := func(id, digest string, bScale float32) backend.RecurrentMoELoRAWeights {
		projs := make([]backend.RecurrentMoELoRAProjection, 0, numLayers*2)
		for l := range numLayers {
			projs = append(projs,
				backend.RecurrentMoELoRAProjection{
					Layer: l, Target: backend.RecurrentMoELoRATargetAttnOut,
					InDim: valDim, OutDim: hidden, Rank: loraRank, Scale: 1.0,
					A: bf16U16(loraRank*valDim, 0.08),
					B: bf16U16(hidden*loraRank, bScale),
				},
				backend.RecurrentMoELoRAProjection{
					Layer: l, Target: backend.RecurrentMoELoRATargetSharedDown,
					InDim: sharedWidth, OutDim: hidden, Rank: loraRank, Scale: 1.0,
					A: bf16U16(loraRank*sharedWidth, 0.08),
					B: bf16U16(hidden*loraRank, bScale),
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

	// Check exact 4-layer size scales cleanly to 40-layer 5.31 MiB Path A budget.
	perLayerKB := float64(hA.DeviceBytes()) / (1024.0 * float64(numLayers))
	t.Logf("Loaded 4L rank-%d RecurrentMoE Needle = %.1f KiB (40L projected = %.2f MiB)", loraRank, float64(hA.DeviceBytes())/1024.0, perLayerKB*40.0/1024.0)

	inputs := make([][]float32, 8)
	for i := range 8 {
		inputs[i] = vec(hidden, 0.35)
	}
	rot := vec(2*rotaryHalf, 0.5)
	ple := [][]float32{vec(hidden, 0.3)}

	openBase := func() *deltaNetDecodeSession {
		raw, err := m.StartZeroDeltaNetDecode([]int{0, 1, 2})
		if err != nil {
			t.Fatalf("StartZeroDeltaNetDecode: %v", err)
		}
		s := raw.(*deltaNetDecodeSession)
		if ok, err := s.LoadIndexedAttentionContext([]backend.IndexedAttentionBoundary{{Layer: 3}}, maxVisible); err != nil || !ok {
			t.Fatalf("LoadIndexedAttentionContext: %v %v", ok, err)
		}
		if ok, err := s.StartRoutedDecode([]backend.RecurrentMoEDecodePLEBoundary{{Layer: 0, History: make([]float32, width*(pleKernel-1)*pleNGram)}}, true); err != nil || !ok {
			t.Fatalf("StartRoutedDecode: %v %v", ok, err)
		}
		if ok, err := s.StartResidentPrefill(); err != nil || !ok {
			t.Fatalf("StartResidentPrefill: %v %v", ok, err)
		}
		return s
	}

	adapters := []backend.RecurrentMoELoRAHandle{nil, nil, hA, hA, hB, hB, hZero, hZero}

	for _, fp16 := range []bool{false, true} {
		label := "FP32"
		if fp16 {
			label = "FP16"
		}
		m.SetFP16State(fp16, fp16)

		// 1. Run independent B=1 reference sessions for all 8 slots across 4 steps.
		refLogits := make([][][]float32, 4)
		refSess := make([]*deltaNetDecodeSession, 8)
		for b := range 8 {
			refSess[b] = openBase()
			if adapters[b] != nil {
				if err := refSess[b].ActivateAdapter(adapters[b], 0); err != nil {
					t.Fatalf("%s ref ActivateAdapter[%d]: %v", label, b, err)
				}
			}
		}
		for step := range 4 {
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
		// Verify zero-init B matches pure base (same input test on slots 0 vs 6 after running slot 0's input on ZeroB).
		// Verify Needle A and Needle B diverge from base (different logits).
		for b := range 8 {
			_ = refSess[b].Close()
		}

		// 2. Run mixed-adapter B=8 batch (steps 0..2 normal order, step 3 REVERSED slot permutation -> zero recapture!).
		mixSess := make([]*deltaNetDecodeSession, 8)
		for b := range 8 {
			mixSess[b] = openBase()
			if adapters[b] != nil {
				if err := mixSess[b].ActivateAdapter(adapters[b], 0); err != nil {
					t.Fatalf("%s mix ActivateAdapter[%d]: %v", label, b, err)
				}
			}
		}
		// Verify switching adapter on an already-activated session is rejected!
		if err := mixSess[2].ActivateAdapter(hB, 0); err == nil {
			t.Fatalf("%s expected error when switching adapter A->B on mutated session", label)
		}
		if err := mixSess[2].ActivateAdapter(nil, 0); err == nil {
			t.Fatalf("%s expected error when deactivating adapter A on session", label)
		}

		var capturedGraph uintptr
		for step := range 4 {
			items := make([]backend.RecurrentMoEBatchStepItem, 8)
			perm := make([]int, 8)
			for i := range 8 {
				if step == 3 {
					perm[i] = 7 - i // reverse slot permutation!
				} else {
					perm[i] = i
				}
				orig := perm[i]
				items[i] = backend.RecurrentMoEBatchStepItem{
					Session: mixSess[orig], Input: inputs[orig], Rotary: rot, Embeddings: ple, NeedLogits: true,
				}
			}
			res, err := m.StepResidentBatch(items)
			if err != nil {
				t.Fatalf("%s mixed B=8 step %d: %v", label, step, err)
			}
			if step == 0 {
				capturedGraph = m.batch.graphs[1][batchModeGreedy][8]
				if capturedGraph == 0 {
					t.Fatalf("%s expected LoRA graph[1][greedy][8] to be captured", label)
				}
			} else if m.batch.graphs[1][batchModeGreedy][8] != capturedGraph {
				t.Fatalf("%s unexpected CUDA graph recapture at step %d!", label, step)
			}
			var maxDiff float64
			for i := range 8 {
				orig := perm[i]
				for j := range vocabSize {
					if d := math.Abs(float64(res[i].Logits[j] - refLogits[step][orig][j])); d > maxDiff {
						maxDiff = d
					}
				}
			}
			if maxDiff != 0 {
				t.Fatalf("%s mixed B=8 step %d (perm=%v) maxDiff=%g, want 0.0 bit-exact", label, step, step == 3, maxDiff)
			}
		}

		// 3. Verify ZeroB == PureBase (0.0 bit-exact) and NeedleA != PureBase on identical input!
		sBase := openBase()
		sZero := openBase()
		sA := openBase()
		_ = sZero.ActivateAdapter(hZero, 0)
		_ = sA.ActivateAdapter(hA, 0)
		res3, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{
			{Session: sBase, Input: inputs[0], Rotary: rot, Embeddings: ple, NeedLogits: true},
			{Session: sZero, Input: inputs[0], Rotary: rot, Embeddings: ple, NeedLogits: true},
			{Session: sA, Input: inputs[0], Rotary: rot, Embeddings: ple, NeedLogits: true},
		})
		if err != nil {
			t.Fatalf("%s ZeroB identity step: %v", label, err)
		}
		var zeroDiff, aDiff float64
		for j := range vocabSize {
			if d := math.Abs(float64(res3[1].Logits[j] - res3[0].Logits[j])); d > zeroDiff {
				zeroDiff = d
			}
			if d := math.Abs(float64(res3[2].Logits[j] - res3[0].Logits[j])); d > aDiff {
				aDiff = d
			}
		}
		if zeroDiff != 0 {
			t.Fatalf("%s zero-init B adapter deviated from base by %g, want 0.0", label, zeroDiff)
		}
		if aDiff == 0 {
			t.Fatalf("%s non-zero Needle A produced 0.0 diff vs base!", label)
		}
		_ = sBase.Close()
		_ = sZero.Close()
		_ = sA.Close()

		// 4. Verify Clone + CopyFrom provenance transfer (copy NeedleA slot 2 into NeedleB slot 4!).
		if err := mixSess[4].CopyFrom(mixSess[2]); err != nil {
			t.Fatalf("%s CopyFrom(4<-2): %v", label, err)
		}
		if got := mixSess[4].AdapterIdentity(); got.AdapterID != "needle-a" || got.Digest != "sha256:aaa" || !got.Active {
			t.Fatalf("%s CopyFrom failed to transfer adapter provenance: %+v", label, got)
		}
		clonedRaw, err := mixSess[2].Clone()
		if err != nil {
			t.Fatalf("%s Clone(2): %v", label, err)
		}
		clonedSess := clonedRaw.(*deltaNetDecodeSession)
		if got := clonedSess.AdapterIdentity(); got.AdapterID != "needle-a" || !got.Active {
			t.Fatalf("%s Clone failed to preserve adapter provenance: %+v", label, got)
		}
		resClone, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{
			{Session: mixSess[2], Input: inputs[0], Rotary: rot, Embeddings: ple, NeedLogits: true},
			{Session: mixSess[4], Input: inputs[0], Rotary: rot, Embeddings: ple, NeedLogits: true},
			{Session: clonedSess, Input: inputs[0], Rotary: rot, Embeddings: ple, NeedLogits: true},
		})
		if err != nil {
			t.Fatalf("%s post-Clone/CopyFrom step: %v", label, err)
		}
		var cloneDiff, copyDiff float64
		for j := range vocabSize {
			if d := math.Abs(float64(resClone[1].Logits[j] - resClone[0].Logits[j])); d > copyDiff {
				copyDiff = d
			}
			if d := math.Abs(float64(resClone[2].Logits[j] - resClone[0].Logits[j])); d > cloneDiff {
				cloneDiff = d
			}
		}
		if cloneDiff != 0 || copyDiff != 0 {
			t.Fatalf("%s post-Clone/CopyFrom diff=(%g, %g), want (0, 0)", label, cloneDiff, copyDiff)
		}
		_ = clonedSess.Close()

		// 5. Measure warmed B=8 all-base graph[0] vs mixed-LoRA graph[1] latency!
		base8 := make([]*deltaNetDecodeSession, 8)
		baseItems := make([]backend.RecurrentMoEBatchStepItem, 8)
		mixItems := make([]backend.RecurrentMoEBatchStepItem, 8)
		for i := range 8 {
			base8[i] = openBase()
			baseItems[i] = backend.RecurrentMoEBatchStepItem{Session: base8[i], Input: inputs[i], Rotary: rot, Embeddings: ple}
			mixItems[i] = backend.RecurrentMoEBatchStepItem{Session: mixSess[i], Input: inputs[i], Rotary: rot, Embeddings: ple}
		}
		_, _ = m.StepResidentBatch(baseItems)
		_, _ = m.StepResidentBatch(mixItems)
		const iters = 10
		t0 := time.Now()
		for range iters {
			if _, err := m.StepResidentBatch(baseItems); err != nil {
				t.Fatal(err)
			}
		}
		msBase := float64(time.Since(t0).Microseconds()) / (1000.0 * iters)
		t1 := time.Now()
		for range iters {
			if _, err := m.StepResidentBatch(mixItems); err != nil {
				t.Fatal(err)
			}
		}
		msLoRA := float64(time.Since(t1).Microseconds()) / (1000.0 * iters)
		for i := range 8 {
			_ = base8[i].Close()
			_ = mixSess[i].Close()
		}
		t.Logf("%s Multi-LoRA B=8 PASS: bit-exact 0.0 (normal+permuted+ZeroB+Clone+CopyFrom), zero recapture | 4L Base=%.3f ms vs MixedLoRA=%.3f ms (delta=+%.3f ms -> 40L est +%.2f ms)",
			label, msBase, msLoRA, msLoRA-msBase, (msLoRA-msBase)*10.0)
	}

	// 6. Eviction lifetime test: release hA while a live session holds a lease, verify it keeps working,
	// then close the session and verify GPU memory is freed!
	sLive := openBase()
	if err := sLive.ActivateAdapter(hA, 0); err != nil {
		t.Fatalf("eviction ActivateAdapter: %v", err)
	}
	bytesWithA := m.Stats().TotalDeviceBufferBytes
	if err := hA.Release(); err != nil {
		t.Fatalf("hA.Release while leased: %v", err)
	}
	if m.Stats().TotalDeviceBufferBytes != bytesWithA {
		t.Fatalf("adapter freed prematurely while session held a lease!")
	}
	if _, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
		Session: sLive, Input: inputs[0], Rotary: rot, Embeddings: ple,
	}}); err != nil {
		t.Fatalf("step failed after caller Release() while session still held lease: %v", err)
	}
	bytesBeforeClose := m.Stats().TotalDeviceBufferBytes
	if err := sLive.Close(); err != nil {
		t.Fatalf("close sLive: %v", err)
	}
	if m.Stats().TotalDeviceBufferBytes >= bytesBeforeClose-uint64(hA.DeviceBytes())+1 {
		t.Fatalf("adapter VRAM was not reclaimed after last leased session closed: before=%d after=%d adapterBytes=%d",
			bytesBeforeClose, m.Stats().TotalDeviceBufferBytes, hA.DeviceBytes())
	}
}
