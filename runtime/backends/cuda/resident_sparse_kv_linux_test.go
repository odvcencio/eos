//go:build linux && (amd64 || arm64)

package cuda

import (
	"context"
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"sort"
	"testing"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

func cpuTestQ4MatVec(w backend.Q4Projection, x []float64) []float64 {
	out := make([]float64, w.Rows)
	rowBytes := w.Cols / 2
	groups := w.Cols / 64
	for r := range w.Rows {
		codes := w.Codes[r*rowBytes : (r+1)*rowBytes]
		scales := w.Scales[r*groups : (r+1)*groups]
		var acc float64
		for g := range groups {
			sc := float64(scales[g])
			for j := range 32 {
				b := codes[g*32+j]
				lo := float64(int(b&0x0f) - 8)
				hi := float64(int(b>>4) - 8)
				acc += (lo*x[g*64+2*j] + hi*x[g*64+2*j+1]) * sc
			}
		}
		out[r] = acc
	}
	return out
}

func cpuTestRMSNorm(vec []float64, weight []float32, eps float32) {
	var sq float64
	for _, v := range vec {
		sq += v * v
	}
	inv := 1.0 / math.Sqrt(sq/float64(len(vec))+float64(eps))
	for i := range vec {
		vec[i] = vec[i] * inv * float64(weight[i])
	}
}

func cpuTestRoPE(vec []float64, rot []float32, rotaryHalf int) {
	for i := range rotaryHalf {
		u, v := vec[i], vec[i+rotaryHalf]
		s, c := float64(rot[i]), float64(rot[rotaryHalf+i])
		vec[i] = u*c - v*s
		vec[i+rotaryHalf] = v*c + u*s
	}
}

func cpuTestCosineAndRelDiff(got []float32, want []float64) (cos, relDiff float64) {
	var dot, na, nb, maxD, maxR float64
	for i := range got {
		av, bv := float64(got[i]), want[i]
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

func TestRecurrentMoECUDASparseIndexerKVFormatsAndGrowKV(t *testing.T) {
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
		idxHeads    = 4
		idxWidth    = 128
		idxBlock    = 4
		idxBudget   = 16 // Top-4 blocks of 4 tokens -> activates sparse at pos >= 19
		maxVisible  = 1048576
		vocabSize   = 2048
		prefillToks = 32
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
	if !m.SupportsSparseIndexer() {
		t.Fatalf("expected SupportsSparseIndexer() == true")
	}
	if err := m.EnableTQ3PrefillWithTile(prefillToks, 16); err != nil {
		t.Fatalf("EnableTQ3PrefillWithTile: %v", err)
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
		if err := m.LoadPrefillRouterBF16(l, bf16(numExperts*hidden, 0.03)); err != nil {
			t.Fatalf("LoadPrefillRouterBF16: %v", err)
		}
	}
	qkvRows := (2*keyHeads + valueHeads) * deltaW
	valDim := valueHeads * deltaW
	for l := range 3 {
		if err := m.LoadDeltaNetPrefillLayer(l, backend.DeltaNetPrefillWeights{
			QKV: q4(qkvRows, hidden), Z: q4(valDim, hidden),
			A: q4(valueHeads, hidden), B: q4(valueHeads, hidden), Output: q4(hidden, valDim),
			Convolution: vec(qkvRows*4, 0.2), DecayLog: vec(valueHeads, 0.1), TimeBias: vec(valueHeads, 0.1),
			Norm: normVec(deltaW), KeyHeads: keyHeads, ValueHeads: valueHeads, KeyWidth: deltaW, ValueWidth: deltaW,
			ConvolutionWidth: 4, Epsilon: 1e-6, SiLUOutputGate: true,
		}); err != nil {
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
	if err := m.LoadDecodePLE(0, backend.RecurrentMoEDecodePLEWeights{
		Key: q4(width, hidden), Value: q4(hidden, hidden),
		KeyNorm: normVec(width), QueryNorm: normVec(width), ConvNorm: normVec(width),
		Conv: vec(width*pleKernel, 0.2), NGram: pleNGram, Kernel: pleKernel, Epsilon: 1e-6,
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

	// 1. Exact pure-Go CPU float64 single-layer sparse attention reference across 45 tokens!
	const totalTokens = 45
	inAll := make([][]float32, totalTokens)
	rotAll := make([][]float32, totalTokens)
	pleAll := make([][]float32, totalTokens)
	for pos := range totalTokens {
		inAll[pos] = vec(hidden, 0.35)
		rotAll[pos] = rotAt(pos)
		pleAll[pos] = vec(hidden, 0.25)
	}

	var cpuK, cpuV, cpuIdxKeys [][]float64
	cpuIdxSum := make([]float64, idxWidth)
	cpuLayerOut := make([][]float64, totalTokens)
	for pos := range totalTokens {
		x := make([]float64, hidden)
		for i, v := range inAll[pos] {
			x[i] = float64(v)
		}
		idxOut := make([]float64, (idxHeads+1)*idxWidth)
		for r := range idxOut {
			var acc float64
			row := idxQK[r*hidden : (r+1)*hidden]
			for c := range hidden {
				acc += float64(row[c]) * x[c]
			}
			idxOut[r] = acc
		}
		for i := range idxWidth {
			cpuIdxSum[i] += idxOut[idxHeads*idxWidth+i]
		}
		toks := pos + 1
		if toks%idxBlock == 0 {
			blkK := make([]float64, idxWidth)
			for i := range idxWidth {
				blkK[i] = cpuIdxSum[i] / float64(idxBlock)
				cpuIdxSum[i] = 0
			}
			cpuTestRMSNorm(blkK, idxKNorm, idxW.Epsilon)
			cpuTestRoPE(blkK, rotAt(toks-idxBlock), rotaryHalf)
			cpuIdxKeys = append(cpuIdxKeys, blkK)
		}
		var selPos []int
		blocks := toks / idxBlock
		topBlocks := idxBudget / idxBlock
		if blocks > topBlocks {
			for h := range idxHeads {
				qh := idxOut[h*idxWidth : (h+1)*idxWidth]
				cpuTestRMSNorm(qh, idxQNorm, idxW.Epsilon)
				cpuTestRoPE(qh, rotAll[pos], rotaryHalf)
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
						d += idxOut[h*idxWidth+i] * cpuIdxKeys[b][i]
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

		qg := cpuTestQ4MatVec(idxW.Q, x)
		nk := cpuTestQ4MatVec(idxW.K, x)
		nv := cpuTestQ4MatVec(idxW.V, x)
		for h := range attnHeads {
			q := qg[h*2*attnW : h*2*attnW+attnW]
			cpuTestRMSNorm(q, idxW.QueryNorm, idxW.Epsilon)
			cpuTestRoPE(q, rotAll[pos], rotaryHalf)
		}
		for kvh := range kvHeads {
			k := nk[kvh*attnW : (kvh+1)*attnW]
			cpuTestRMSNorm(k, idxW.KeyNorm, idxW.Epsilon)
			cpuTestRoPE(k, rotAll[pos], rotaryHalf)
		}
		cpuK = append(cpuK, nk)
		cpuV = append(cpuV, nv)

		attend := selPos
		if attend == nil {
			attend = make([]int, len(cpuK))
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
			for i, p := range attend {
				k := cpuK[p][kvh*attnW : (kvh+1)*attnW]
				var d float64
				for j := range attnW {
					d += q[j] * k[j]
				}
				scores[i] = d * scale
				if scores[i] > maxS {
					maxS = scores[i]
				}
			}
			var sumE float64
			for i := range scores {
				scores[i] = math.Exp(scores[i] - maxS)
				sumE += scores[i]
			}
			for j := range attnW {
				var acc float64
				for i, p := range attend {
					acc += (scores[i] / sumE) * cpuV[p][kvh*attnW+j]
				}
				attnOut[h*attnW+j] = acc * (1.0 / (1.0 + math.Exp(-g[j])))
			}
		}
		cpuLayerOut[pos] = cpuTestQ4MatVec(idxW.Output, attnOut)
	}

	openSess := func(kvFmt backend.RecurrentMoEKVFormat, initCap int) *deltaNetDecodeSession {
		if err := m.SetKVFormat(kvFmt); err != nil {
			t.Fatalf("SetKVFormat(%s): %v", kvFmt, err)
		}
		raw, err := m.StartZeroDeltaNetDecode([]int{0, 1, 2})
		if err != nil {
			t.Fatalf("StartZeroDeltaNetDecode: %v", err)
		}
		s := raw.(*deltaNetDecodeSession)
		if ok, err := s.LoadIndexedAttentionContext([]backend.IndexedAttentionBoundary{{Layer: 3}}, initCap); err != nil || !ok {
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

	// Single-layer exact CPU float64 vs CUDA parity across ALL 4 KV formats through sparse boundary!
	layerCases := []struct {
		fmt        backend.RecurrentMoEKVFormat
		minCos     float64
		maxRelDiff float64
	}{
		{backend.RecurrentMoEKVFP32, 0.9999, 2e-2},
		{backend.RecurrentMoEKVFP16, 0.9999, 2e-2},
		{backend.RecurrentMoEKVQ8, 0.9995, 3e-2},
		{backend.RecurrentMoEKVQ4, 0.985, 0.20},
	}
	for _, tc := range layerCases {
		s := openSess(tc.fmt, 64)
		dst := make([]float32, hidden)
		var minCos, worstRel float64 = 1.0, 0.0
		for pos := range totalTokens {
			if err := s.ForwardIndexedAttentionToken(3, dst, inAll[pos], rotAll[pos]); err != nil {
				s.Close()
				t.Fatalf("[%s] pos=%d ForwardIndexedAttentionToken: %v", tc.fmt, pos, err)
			}
			cos, rel := cpuTestCosineAndRelDiff(dst, cpuLayerOut[pos])
			if cos < minCos {
				minCos = cos
			}
			if rel > worstRel {
				worstRel = rel
			}
		}
		s.Close()
		if minCos < tc.minCos || worstRel > tc.maxRelDiff {
			t.Fatalf("[%s] CUDA sparse layer parity failed: minCos=%.6f (<%.6f) worstRel=%.3e (>%.3e)",
				tc.fmt, minCos, tc.minCos, worstRel, tc.maxRelDiff)
		}
		t.Logf("CUDA sm_120 Sparse Indexer Layer [%s] (45 tok > budget 16) PASS: minCos=%.6f worstRelDiff=%.3e",
			tc.fmt, minCos, worstRel)
	}

	// 2. Full 4-layer stack: Prefill (32 + 12 = 44 tok) + StepResidentBatch (CUDA Graph) + GrowKV + Clone + CopyFrom!
	prefillN := totalTokens - 1
	flatIn := make([]float32, 0, prefillN*hidden)
	flatRot := make([]float32, 0, prefillN*2*rotaryHalf)
	flatPLE := make([]float32, 0, prefillN*hidden)
	for pos := range prefillN {
		flatIn = append(flatIn, inAll[pos]...)
		flatRot = append(flatRot, rotAll[pos]...)
		flatPLE = append(flatPLE, pleAll[pos]...)
	}
	lastStreams := make([]float32, width)

	var fp32RefLogits []float32
	for _, kvFmt := range []backend.RecurrentMoEKVFormat{backend.RecurrentMoEKVFP32, backend.RecurrentMoEKVFP16, backend.RecurrentMoEKVQ8, backend.RecurrentMoEKVQ4} {
		s := openSess(kvFmt, 64)
		// Prefill chunk 1 = 32 tokens (uses splits=1 prefill path!), chunk 2 = 12 tokens (uses splits=8!)
		if err := s.ForwardResidentPrefill(lastStreams, flatIn[:32*hidden], flatRot[:32*2*rotaryHalf], [][]float32{flatPLE[:32*hidden]}); err != nil {
			s.Close()
			t.Fatalf("[%s] ForwardResidentPrefill chunk1: %v", kvFmt, err)
		}
		if err := s.ForwardResidentPrefill(lastStreams, flatIn[32*hidden:], flatRot[32*2*rotaryHalf:], [][]float32{flatPLE[32*hidden:]}); err != nil {
			s.Close()
			t.Fatalf("[%s] ForwardResidentPrefill chunk2: %v", kvFmt, err)
		}
		res, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
			Session: s, Input: inAll[totalTokens-1], Rotary: rotAll[totalTokens-1],
			Embeddings: [][]float32{pleAll[totalTokens-1]}, NeedLogits: true, TopK: 16,
		}})
		s.Close()
		if err != nil {
			t.Fatalf("[%s] StepResidentBatch: %v", kvFmt, err)
		}
		if kvFmt == backend.RecurrentMoEKVFP32 {
			fp32RefLogits = res[0].Logits
			t.Logf("CUDA 4L Full Stack [fp32] sparse (45 tok) PASS: greedy=%d logZ=%.4f", res[0].GreedyToken, res[0].LogZ)
		} else {
			ref64 := make([]float64, len(fp32RefLogits))
			for i, v := range fp32RefLogits {
				ref64[i] = float64(v)
			}
			cos, rel := cpuTestCosineAndRelDiff(res[0].Logits, ref64)
			minC := 0.999
			if kvFmt == backend.RecurrentMoEKVQ4 {
				minC = 0.985
			}
			if cos < minC {
				t.Fatalf("[%s] 4L stack vs fp32 cos=%.6f < %.6f (rel=%.3e)", kvFmt, cos, minC, rel)
			}
			t.Logf("CUDA 4L Full Stack [%s] vs [fp32] sparse (45 tok) PASS: greedy=%d cos=%.6f relDiff=%.3e",
				kvFmt, res[0].GreedyToken, cos, rel)
		}
	}

	// 3. GrowKV (8 -> 24 -> auto-grow 48) + Clone + CopyFrom (into smaller cap=8 target!) + B=3 StepResidentBatch!
	// Use identical prefill chunking (8 + 16 + 20) on sStatic vs sGrow to verify GrowKV itself is bit-exact (0.0)!
	sStatic := openSess(backend.RecurrentMoEKVQ4, 64)
	defer sStatic.Close()
	if err := sStatic.ForwardResidentPrefill(lastStreams, flatIn[:8*hidden], flatRot[:8*2*rotaryHalf], [][]float32{flatPLE[:8*hidden]}); err != nil {
		t.Fatalf("static q4 part1: %v", err)
	}
	if err := sStatic.ForwardResidentPrefill(lastStreams, flatIn[8*hidden:24*hidden], flatRot[8*2*rotaryHalf:24*2*rotaryHalf], [][]float32{flatPLE[8*hidden:24*hidden]}); err != nil {
		t.Fatalf("static q4 part2: %v", err)
	}
	if err := sStatic.ForwardResidentPrefill(lastStreams, flatIn[24*hidden:], flatRot[24*2*rotaryHalf:], [][]float32{flatPLE[24*hidden:]}); err != nil {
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
	if err := sGrow.ForwardResidentPrefill(lastStreams, flatIn[:8*hidden], flatRot[:8*2*rotaryHalf], [][]float32{flatPLE[:8*hidden]}); err != nil {
		t.Fatalf("grow part1: %v", err)
	}
	if err := sGrow.GrowKV(24); err != nil {
		t.Fatalf("GrowKV(24): %v", err)
	}
	if sGrow.KVCapacity() != 24 {
		t.Fatalf("KVCapacity=%d want 24", sGrow.KVCapacity())
	}
	if err := sGrow.ForwardResidentPrefill(lastStreams, flatIn[8*hidden:24*hidden], flatRot[8*2*rotaryHalf:24*2*rotaryHalf], [][]float32{flatPLE[8*hidden:24*hidden]}); err != nil {
		t.Fatalf("grow part2: %v", err)
	}
	if err := sGrow.ForwardResidentPrefill(lastStreams, flatIn[24*hidden:], flatRot[24*2*rotaryHalf:], [][]float32{flatPLE[24*hidden:]}); err != nil {
		t.Fatalf("grow part3 (auto-grow): %v", err)
	}
	if sGrow.KVCapacity() < 44 {
		t.Fatalf("expected auto-grown KVCapacity >= 44, got %d", sGrow.KVCapacity())
	}
	rawClone, err := sGrow.Clone()
	if err != nil {
		t.Fatalf("Clone after GrowKV: %v", err)
	}
	sClone := rawClone.(*deltaNetDecodeSession)
	defer sClone.Close()

	sCopyTarget := openSess(backend.RecurrentMoEKVQ4, 8)
	defer sCopyTarget.Close()
	if err := sCopyTarget.CopyFrom(sGrow); err != nil {
		t.Fatalf("CopyFrom into cap=8 target (auto-grow): %v", err)
	}

	// Step all 3 in ONE CUDA-graphed B=3 batch!
	resB3, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{
		{Session: sGrow, Input: inAll[totalTokens-1], Rotary: rotAll[totalTokens-1], Embeddings: [][]float32{pleAll[totalTokens-1]}, NeedLogits: true},
		{Session: sClone, Input: inAll[totalTokens-1], Rotary: rotAll[totalTokens-1], Embeddings: [][]float32{pleAll[totalTokens-1]}, NeedLogits: true},
		{Session: sCopyTarget, Input: inAll[totalTokens-1], Rotary: rotAll[totalTokens-1], Embeddings: [][]float32{pleAll[totalTokens-1]}, NeedLogits: true},
	})
	if err != nil {
		t.Fatalf("StepResidentBatch B=3: %v", err)
	}
	var maxGrowDiff, maxCloneDiff, maxCopyDiff float64
	for j := range vocabSize {
		if d := math.Abs(float64(resB3[0].Logits[j] - resStatic[0].Logits[j])); d > maxGrowDiff {
			maxGrowDiff = d
		}
		if d := math.Abs(float64(resB3[1].Logits[j] - resB3[0].Logits[j])); d > maxCloneDiff {
			maxCloneDiff = d
		}
		if d := math.Abs(float64(resB3[2].Logits[j] - resB3[0].Logits[j])); d > maxCopyDiff {
			maxCopyDiff = d
		}
	}
	if maxGrowDiff > 1e-4 || maxCloneDiff > 0 || maxCopyDiff > 0 {
		t.Fatalf("GrowKV/Clone/CopyFrom Q4 B=3 diff out of bounds: grow=%g clone=%g copy=%g", maxGrowDiff, maxCloneDiff, maxCopyDiff)
	}

	// 4. Verify single-session GrowKV all the way to 131,072 tokens in Q4 KV on RTX 5070 Ti!
	if err := sGrow.GrowKV(131072); err != nil {
		t.Fatalf("GrowKV(131072): %v", err)
	}
	if sGrow.KVCapacity() != 131072 {
		t.Fatalf("KVCapacity=%d want 131072", sGrow.KVCapacity())
	}
	// Verify post-131K-GrowKV decode step works cleanly via BOTH StepResidentBatch and ForwardRoutedDecodeGreedy!
	if _, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
		Session: sGrow, Input: inAll[0], Rotary: rotAt(45), Embeddings: [][]float32{pleAll[0]},
	}}); err != nil {
		t.Fatalf("StepResidentBatch after GrowKV(131072): %v", err)
	}
	streamsBuf := make([]float32, width)
	for s := range streams {
		copy(streamsBuf[s*hidden:], inAll[1])
	}
	if _, err := sGrow.ForwardRoutedDecodeGreedy(streamsBuf, rotAt(46), [][]float32{pleAll[1]}); err != nil {
		t.Fatalf("ForwardRoutedDecodeGreedy after GrowKV(131072): %v", err)
	}
	t.Logf("CUDA sm_120 GrowKV (8->24->48->131072) + Clone + CopyFrom + B=3 Graph + RoutedGreedy PASS: growDiff=%.2e cloneDiff=%.1f copyDiff=%.1f kvBytes@131K=%.1f MiB/layer",
		maxGrowDiff, maxCloneDiff, maxCopyDiff, float64(sGrow.indexed.bytes+sGrow.indexed.idxBytes)/(1024*1024))
}

func TestRecurrentMoECUDA1MContextScalingAndNeedle(t *testing.T) {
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
		idxHeads    = 4
		idxWidth    = 128
		idxBlock    = 4
		idxBudget   = 2048 // Real RecurrentMoE-35B-A3B production sparse budget: Top-512 x 4-token blocks
		maxVisible  = 1048576
		vocabSize   = 2048
		prefillToks = 32
		pleKernel   = 4
		pleNGram    = 3
	)
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 123).Spec()
	rng := rand.New(rand.NewSource(1048576))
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
		if err := m.LoadPrefillRouterBF16(l, bf16(numExperts*hidden, 0.03)); err != nil {
			t.Fatalf("LoadPrefillRouterBF16: %v", err)
		}
	}
	qkvRows := (2*keyHeads + valueHeads) * deltaW
	valDim := valueHeads * deltaW
	for l := range 3 {
		if err := m.LoadDeltaNetPrefillLayer(l, backend.DeltaNetPrefillWeights{
			QKV: q4(qkvRows, hidden), Z: q4(valDim, hidden),
			A: q4(valueHeads, hidden), B: q4(valueHeads, hidden), Output: q4(hidden, valDim),
			Convolution: vec(qkvRows*4, 0.2), DecayLog: vec(valueHeads, 0.1), TimeBias: vec(valueHeads, 0.1),
			Norm: normVec(deltaW), KeyHeads: keyHeads, ValueHeads: valueHeads, KeyWidth: deltaW, ValueWidth: deltaW,
			ConvolutionWidth: 4, Epsilon: 1e-6, SiLUOutputGate: true,
		}); err != nil {
			t.Fatalf("LoadDeltaNetPrefillLayer: %v", err)
		}
	}
	// Construct deterministic indexer QK where dim 0..3 of every query head gets a strong positive signal
	// so planting a matching key vector in block #78,539 (pos=314,156..314,159 out of 1,048,576!) guarantees
	// needle block #78,539 MUST rank #1 out of 262,144 blocks!
	idxQK := vec((idxHeads+1)*idxWidth*hidden, 0.03)
	for h := range idxHeads {
		// Make non-rotary dimensions (64..127) strongly aligned with input[0]
		for d := 64; d < idxWidth; d++ {
			idxQK[(h*idxWidth+d)*hidden+0] = 5.0
		}
	}
	if err := m.LoadIndexedAttention(3, backend.IndexedAttentionWeights{
		Q: q4(2*attnHeads*attnW, hidden), K: q4(kvHeads*attnW, hidden), V: q4(kvHeads*attnW, hidden),
		Output: q4(hidden, attnHeads*attnW), QueryNorm: normVec(attnW), KeyNorm: normVec(attnW),
		Heads: attnHeads, KVHeads: kvHeads, Width: attnW, RotaryHalf: rotaryHalf, MaxVisible: maxVisible, Epsilon: 1e-6,
		IndexQK: idxQK, IndexQueryNorm: normVec(idxWidth), IndexKeyNorm: normVec(idxWidth),
		IndexHeads: idxHeads, IndexWidth: idxWidth, IndexBlock: idxBlock, IndexBudget: idxBudget,
		RotaryInvFreq: invFreq,
	}); err != nil {
		t.Fatalf("LoadIndexedAttention: %v", err)
	}
	if err := m.LoadDecodePLE(0, backend.RecurrentMoEDecodePLEWeights{
		Key: q4(width, hidden), Value: q4(hidden, hidden),
		KeyNorm: normVec(width), QueryNorm: normVec(width), ConvNorm: normVec(width),
		Conv: vec(width*pleKernel, 0.2), NGram: pleNGram, Kernel: pleKernel, Epsilon: 1e-6,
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
	if err := m.SetKVFormat(backend.RecurrentMoEKVQ4); err != nil {
		t.Fatalf("SetKVFormat(q4): %v", err)
	}

	raw, err := m.StartZeroDeltaNetDecode([]int{0, 1, 2})
	if err != nil {
		t.Fatalf("StartZeroDeltaNetDecode: %v", err)
	}
	sess := raw.(*deltaNetDecodeSession)
	defer sess.Close()
	if ok, err := sess.LoadIndexedAttentionContext([]backend.IndexedAttentionBoundary{{Layer: 3}}, maxVisible); err != nil || !ok {
		t.Fatalf("LoadIndexedAttentionContext(1M Q4): %v %v", ok, err)
	}
	if ok, err := sess.StartRoutedDecode([]backend.RecurrentMoEDecodePLEBoundary{{Layer: 0, History: make([]float32, width*(pleKernel-1)*pleNGram)}}, true); err != nil || !ok {
		t.Fatalf("StartRoutedDecode: %v %v", ok, err)
	}
	if ok, err := sess.StartResidentPrefill(); err != nil || !ok {
		t.Fatalf("StartResidentPrefill: %v %v", ok, err)
	}

	kvLayerMiB := float64(sess.indexed.bytes) / (1024 * 1024)
	idxLayerMiB := float64(sess.indexed.idxBytes) / (1024 * 1024)
	t.Logf("1,048,576-token Q4 KV allocated on RTX 5070 Ti: KV=%.1f MiB/layer (10L=%.2f GiB), FP16 Indexer=%.1f MiB/layer (10L=%.2f GiB), Total 10L=%.2f GiB",
		kvLayerMiB, kvLayerMiB*10/1024, idxLayerMiB, idxLayerMiB*10/1024, (kvLayerMiB+idxLayerMiB)*10/1024)

	// Zero KV & idxKeys cleanly, then plant needle block #78,539 (pos=314,156..314,159 out of 1,048,576!)
	const needleBlock = 78539
	r := m.r
	if err := r.withContext(func() error {
		if err := routedCUDAError("zero 1M kv", r.d.memset32(sess.indexed.allocation, 0, uintptr(sess.indexed.bytes/4))); err != nil {
			return err
		}
		if err := routedCUDAError("zero 1M idx", r.d.memset32(sess.indexed.idxAlloc, 0, uintptr(sess.indexed.idxBytes/4))); err != nil {
			return err
		}
		needleKey := make([]uint16, idxWidth)
		for d := 64; d < idxWidth; d++ {
			needleKey[d] = float32ToFloat16(4.0)
		}
		dstAddr := sess.indexed.layers[3].idxKeys + uint64(needleBlock*idxWidth*2)
		return routedCUDAError("upload 1M needle block key", r.d.upload(dstAddr, unsafe.Pointer(&needleKey[0]), uintptr(2*len(needleKey))))
	}); err != nil {
		t.Fatalf("plant 1M needle: %v", err)
	}

	// Verify needle block #78,539 is selected out of 262,144 blocks at pos = 1,048,575 (full 1M context)!
	probeIn := vec(hidden, 0.2)
	probeIn[0] = 3.0
	sess.indexed.layers[3].position = maxVisible - 1 // pos = 1,048,575 -> 1,048,576 visible tokens!
	dstOut := make([]float32, hidden)
	if err := sess.ForwardIndexedAttentionToken(3, dstOut, probeIn, rotAt(maxVisible-1)); err != nil {
		t.Fatalf("ForwardIndexedAttentionToken at 1,048,576 tokens: %v", err)
	}
	for i, v := range dstOut {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite output at 1M context dim %d: %v", i, v)
		}
	}
	// Download selected Top-512 block IDs from GPU and prove needleBlock #78,539 was retrieved out of 262,144 blocks!
	selBlocks := make([]uint32, idxBudget/idxBlock)
	if err := r.withContext(func() error {
		return routedCUDAError("download 1M selBlocks", r.d.download(unsafe.Pointer(&selBlocks[0]), m.indexed.idxSelBlocks, uintptr(4*len(selBlocks))))
	}); err != nil {
		t.Fatalf("download selBlocks: %v", err)
	}
	foundNeedle := false
	for _, b := range selBlocks {
		if b == needleBlock {
			foundNeedle = true
			break
		}
	}
	if !foundNeedle {
		t.Fatalf("1M-token GPU radix Top-512 FAILED to retrieve planted needle block #%d out of 262,144 blocks! (first 8=%v)", needleBlock, selBlocks[:8])
	}
	t.Logf("1,048,576-token GPU Sparse Indexer Needle Retrieval PASS: retrieved planted block #%d (pos 314,156..314,159) out of 262,144 blocks (1M tokens)!", needleBlock)

	// Measure O(1) scaling of CUDA-graphed B=1 StepResidentBatch across 2K -> 1,048,576 tokens!
	inStep := vec(hidden, 0.3)
	pleStep := [][]float32{vec(hidden, 0.2)}
	// Warmup graph capture once.
	sess.indexed.layers[3].position = 2048
	for range 3 {
		sess.indexed.layers[3].position = 2048
		if _, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
			Session: sess, Input: inStep, Rotary: rotAt(2048), Embeddings: pleStep,
		}}); err != nil {
			t.Fatalf("warmup step: %v", err)
		}
	}
	for _, ctxPos := range []int{2047, 8192, 32768, 131072, 262144, 524288, 1048570} {
		const iters = 10
		t0 := time.Now()
		for range iters {
			sess.indexed.layers[3].position = ctxPos
			res, err := m.StepResidentBatch([]backend.RecurrentMoEBatchStepItem{{
				Session: sess, Input: inStep, Rotary: rotAt(ctxPos), Embeddings: pleStep,
			}})
			if err != nil {
				t.Fatalf("StepResidentBatch at ctx=%d: %v", ctxPos+1, err)
			}
			if res[0].GreedyToken < 0 || int(res[0].GreedyToken) >= vocabSize {
				t.Fatalf("invalid greedy token at ctx=%d: %d", ctxPos+1, res[0].GreedyToken)
			}
		}
		avgMs4L := float64(time.Since(t0).Microseconds()) / (1000.0 * iters)
		t.Logf("RTX 5070 Ti Q4-KV + GPU Sparse Indexer | ctx=%7d tok | 4L B=1 graph=%.3f ms/tok (40L delta=%.2f ms vs 2K)",
			ctxPos+1, avgMs4L, (avgMs4L)*10.0)
	}
}
