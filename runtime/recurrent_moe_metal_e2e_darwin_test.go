//go:build darwin && cgo

package eosruntime

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/metal"
)

func buildLiveMetalRecurrentMoETestModel(t *testing.T) (*RecurrentMoETextModel, *HFBPETokenizer, *metal.RecurrentMoEResident) {
	t.Helper()
	const (
		hidden      = 2048
		expertWidth = 512
		sharedWidth = 512
		topK        = 8
		numLayers   = 4 // 3 DeltaNet + 1 IndexedAttention (exact RecurrentMoE 3:1 hybrid block)
		numExperts  = 256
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
		pleKernel   = 4
		pleNGram    = 3
		vocabSize   = 64
	)
	rng := rand.New(rand.NewSource(20261206))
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
			scales[i] = 0.004 + 0.004*rng.Float32()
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
	for l := range numLayers {
		gateBanks[l] = expertBank(2*expertWidth, hidden)
		downBanks[l] = expertBank(hidden, expertWidth)
	}

	m, err := metal.NewRecurrentMoEResident(context.Background(), hidden, expertWidth, topK, numLayers, numExperts,
		packing, RecurrentMoETQ3Spec(), func(layer int, down bool) ([]byte, error) {
			if down {
				return downBanks[layer], nil
			}
			return gateBanks[layer], nil
		}, 1)
	if err != nil {
		t.Fatalf("metal.NewRecurrentMoEResident: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	m.SetFP16State(true, true)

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
	readoutDown := q4(rank, width)
	readoutUp := q4(width, rank)
	readoutNorm := normVec(width)
	if err := m.LoadGreedyReadout(backend.ResidualMixWeights{
		Down: readoutDown, Up: readoutUp, Norm: readoutNorm, Streams: streams, Epsilon: 1e-6,
	}); err != nil {
		t.Fatalf("LoadGreedyReadout: %v", err)
	}

	// Build matching RecurrentMoETextModel with live Metal 4 resident executor.
	vocabMap := map[string]int{
		"a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5, "g": 6, "h": 7,
		"i": 8, "j": 9, "k": 10, "l": 11, "m": 12, "n": 13, "o": 14, "p": 15,
		" ": 16, "\n": 17, "?": 18, ":": 19, "Yes": 20, "No": 21, "<|im_end|>": 63,
	}
	for id := 22; id < 63; id++ {
		vocabMap[fmt.Sprintf("t%d", id)] = id
	}
	tokJSON, err := json.Marshal(map[string]any{
		"model": map[string]any{"type": "BPE", "vocab": vocabMap, "merges": []any{}},
		"added_tokens": []map[string]any{
			{"id": 20, "content": "Yes", "special": false},
			{"id": 21, "content": "No", "special": false},
			{"id": 63, "content": "<|im_end|>", "special": true},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	tok, err := LoadHFBPETokenizerFromBytes(tokJSON)
	if err != nil {
		t.Fatal(err)
	}

	embedRows := make([][]byte, vocabSize)
	for id := range vocabSize {
		row := make([]byte, 4*hidden)
		for j := range hidden {
			v := (rng.Float32()*2 - 1) * 0.25
			binary.LittleEndian.PutUint32(row[4*j:], math.Float32bits(v))
		}
		embedRows[id] = row
	}
	pleRow := make([]byte, 4*hidden)
	for j := range hidden {
		binary.LittleEndian.PutUint32(pleRow[4*j:], math.Float32bits(0.05))
	}
	readTensor := func(name string, index *int64) (SafeTensorData, error) {
		if strings.Contains(name, "embed_tokens") && index != nil {
			id := int(*index)
			if id < 0 || id >= vocabSize {
				id = 0
			}
			return SafeTensorData{Name: name, DType: "F32", Shape: []int64{hidden}, Bytes: embedRows[id]}, nil
		}
		if strings.Contains(name, "ngram_embedding") {
			rowWidth := hidden / ((pleNGram - 1) * 8)
			return SafeTensorData{Name: name, DType: "F32", Shape: []int64{int64(rowWidth)}, Bytes: pleRow[:4*rowWidth]}, nil
		}
		return SafeTensorData{}, fmt.Errorf("unexpected tensor read %q", name)
	}

	invFreq := make([]float64, rotaryHalf)
	for i := range invFreq {
		invFreq[i] = math.Pow(10000.0, -float64(i)/float64(rotaryHalf))
	}
	pleLayer := &recurrentMoEPLE{
		read:         readTensor,
		prefix:       "ple.",
		ngram:        pleNGram,
		heads:        8,
		eos:          63,
		history:      (pleKernel - 1) * pleNGram,
		embedWidth:   hidden,
		rowsPerShard: 1024,
		mult:         []int64{131, 257, 521},
		offsets:      make([]int64, 16),
		sizes:        []int64{17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79},
	}
	attnLayer := &recurrentMoEAttention{
		heads:        attnHeads,
		kvHeads:      kvHeads,
		headWidth:    attnW,
		stride:       kvHeads * attnW,
		block:        1,
		budget:       maxVisible,
		eps:          1e-6,
		invFrequency: invFreq,
	}
	mixDownLW := &LinearWeight{Rows: rank, Cols: width, Format: WeightFormatQ4, GroupSize: 64, Q4: readoutDown.Codes, Scales: readoutDown.Scales}
	mixUpLW := &LinearWeight{Rows: width, Cols: rank, Format: WeightFormatQ4, GroupSize: 64, Q4: readoutUp.Codes, Scales: readoutUp.Scales}

	normTrue := true
	cfg := RecurrentMoETextConfig{
		ModelType:         "qwen3_5_moe_text",
		HiddenSize:        hidden,
		NumLayers:         numLayers,
		NumExperts:        numExperts,
		ExpertsPerToken:   topK,
		ExpertWidth:       expertWidth,
		SharedExpertWidth: sharedWidth,
		ResidualStreams:   streams,
		ResidualRank:      rank,
		NormalizeTopK:     &normTrue,
		RMSNormEpsilon:    1e-6,
		LayerTypes:        []string{"linear_attention", "linear_attention", "linear_attention", "full_attention"},
		PLELayers:         []int{1},
		LinearKeyHeads:    keyHeads,
		LinearValueHeads:  valueHeads,
		LinearKeyWidth:    deltaW,
		LinearValueWidth:  deltaW,
		LinearConvWidth:   4,
		AttentionHeads:    attnHeads,
		KVHeads:           kvHeads,
		HeadWidth:         attnW,
		VocabSize:         vocabSize,
		EndToken:          63,
		MaxPositions:      maxVisible,
	}
	layers := []recurrentMoETextLayer{
		{linear: &RecurrentMoELinearLayer{}, ple: pleLayer},
		{linear: &RecurrentMoELinearLayer{}},
		{linear: &RecurrentMoELinearLayer{}},
		{attention: attnLayer},
	}
	model := &RecurrentMoETextModel{
		cfg:              cfg,
		read:             readTensor,
		layers:           layers,
		mixer:            recurrentMoEResidual{streams: streams, eps: 1e-6, norm: readoutNorm, mixDown: mixDownLW, mixUp: mixUpLW},
		vocabHead:        m,
		prefillBlockSize: 64,
		denseDecode:      m,
		routedDecode:     m,
		residentPrefill:  true,
		deviceReadout:    true,
	}
	return model, tok, m
}

func TestRecurrentMoEMetalEndToEndTTCProfilesAndNeedles(t *testing.T) {
	model, tok, metalDev := buildLiveMetalRecurrentMoETestModel(t)

	// 1. Pack a real PEFT LoRA adapter on disk -> `.eosn` v2 -> index with BuildNeedleIndex -> wire DelegateEngine!
	peftDir := t.TempDir()
	needleDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(peftDir, "adapter_config.json"),
		[]byte(`{"peft_type":"LORA","r":4,"lora_alpha":8.0,"base_model_name_or_path":"Qwen/RecurrentMoE-35B-A3B"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	aAttn := make([]float32, 4*4096)
	bAttn := make([]float32, 2048*4)
	aSh := make([]float32, 4*512)
	bSh := make([]float32, 2048*4)
	for i := range 64 {
		aAttn[i] = 0.05
		bAttn[i] = 0.05
		aSh[i] = 0.05
		bSh[i] = 0.05
	}
	writePEFTSafeTensorsForTest(t, filepath.Join(peftDir, "adapter_model.safetensors"), map[string]struct {
		shape []int64
		vals  []float32
	}{
		"base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_A.weight":        {[]int64{4, 4096}, aAttn},
		"base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_B.weight":        {[]int64{2048, 4}, bAttn},
		"base_model.model.model.language_model.layers.3.self_attn.o_proj.lora_A.weight":            {[]int64{4, 4096}, aAttn},
		"base_model.model.model.language_model.layers.3.self_attn.o_proj.lora_B.weight":            {[]int64{2048, 4}, bAttn},
		"base_model.model.model.language_model.layers.0.mlp.shared_expert.down_proj.lora_A.weight": {[]int64{4, 512}, aSh},
		"base_model.model.model.language_model.layers.0.mlp.shared_expert.down_proj.lora_B.weight": {[]int64{2048, 4}, bSh},
	})
	pkg, err := ImportRecurrentMoENeedleV2FromPEFT(peftDir, model.cfg, RecurrentMoENeedleV2Spec{
		NeedleSpec: NeedleSpec{
			ID:          "metal-specialist",
			Description: "Apple Silicon Metal 4 resident specialist needle",
			Languages:   []string{"go"},
			Tags:        []string{"go", "metal"},
		},
		ActivationPolicy: "alora",
		ActivationSuffix: " ",
	})
	if err != nil {
		t.Fatalf("ImportRecurrentMoENeedleV2FromPEFT: %v", err)
	}
	eosnPath := filepath.Join(needleDir, "metal-specialist.eosn")
	if err := SaveRecurrentMoENeedleV2(eosnPath, pkg); err != nil {
		t.Fatalf("SaveRecurrentMoENeedleV2: %v", err)
	}
	idx, err := BuildNeedleIndex(context.Background(), []string{needleDir}, nil)
	if err != nil || len(idx.Entries) != 1 {
		t.Fatalf("BuildNeedleIndex on .eosn: entries=%d err=%v", len(idx.Entries), err)
	}
	delegateEng, err := NewDelegateEngine(DelegateEngineConfig{
		RecurrentMoEModel: model,
		Tokenizer:  tok,
		Registry:   idx,
	})
	if err != nil {
		t.Fatalf("NewDelegateEngine(RecurrentMoE Metal): %v", err)
	}
	defer delegateEng.Close()

	srv, err := NewEmbedServer(context.Background(), EmbedServerConfig{
		RecurrentMoELMs: map[string]RecurrentMoEServerModel{
			"recurrentMoE": {
				Decoder:                  model,
				Tokenizer:                tok,
				ActiveBackend:            "metal_resident",
				Packing:                  backend.ExpertTQ3,
				Storage:                  "gpu",
				MaxContext:               256,
				AdaptiveEntropyThreshold: 0.5,
			},
		},
		Delegate: delegateEng,
	})
	if err != nil {
		t.Fatalf("NewEmbedServer: %v", err)
	}
	defer srv.Close()
	h := srv.Handler()

	// 2. Verify /v1/models lists all virtual intelligence profiles on live Metal 4!
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	if w.Code != http.StatusOK {
		t.Fatalf("/v1/models HTTP %d: %s", w.Code, w.Body.String())
	}
	var modelsResp struct {
		LMs []string `json:"lms"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &modelsResp); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"recurrentMoE", "recurrentMoE-auto", "recurrentMoE-think", "recurrentMoE-max"} {
		if !slices.Contains(modelsResp.LMs, want) {
			t.Fatalf("/v1/models missing %q: %v", want, modelsResp.LMs)
		}
	}

	// 3. Base fast single-stream batched prefill (20 tokens = 16 + 4) + streaming SSE on Metal 4.
	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/completions",
		strings.NewReader(`{"model":"recurrentMoE","prompt":"a b c d e f g h i j","max_tokens":4,"stream":true}`)))
	if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), "data: [DONE]") {
		t.Fatalf("base Metal 4 SSE HTTP %d: %s", w.Code, w.Body.String())
	}
	if got := w.Header().Get("X-Eos-Backend"); got != "metal_resident" {
		t.Fatalf("X-Eos-Backend = %q, want metal_resident", got)
	}

	// 4. Adaptive TTC (recurrentMoE-auto, SSE streaming) — high threshold stays B=1, low threshold escalates via D2D Clone!
	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/completions",
		strings.NewReader(`{"model":"recurrentMoE-auto","prompt":"a b c d","max_tokens":4,"stream":true,"adaptive_entropy_threshold":10.0}`)))
	if w.Code != http.StatusOK || w.Header().Get("X-Eos-TTC-Escalated") != "false" || w.Header().Get("X-Eos-TTC-Samples") != "1" {
		t.Fatalf("recurrentMoE-auto fast path HTTP %d headers=%v body=%s", w.Code, w.Header(), w.Body.String())
	}

	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/completions",
		strings.NewReader(`{"model":"recurrentMoE-auto","prompt":"a b c d","max_tokens":4,"stream":true,"adaptive_entropy_threshold":0.1}`)))
	if w.Code != http.StatusOK || w.Header().Get("X-Eos-TTC-Escalated") != "true" || w.Header().Get("X-Eos-TTC-Samples") != "4" {
		t.Fatalf("recurrentMoE-auto escalated HTTP %d headers=%v body=%s", w.Code, w.Header(), w.Body.String())
	}

	// 5. Tree Search (recurrentMoE-max, B=8, in-state 35B majority_verify + D2D CopyFrom pruning) on Metal 4!
	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/completions",
		strings.NewReader(`{"model":"recurrentMoE-max","prompt":"a b c d","max_tokens":18,"step_tokens":8,"survivors":4}`)))
	if w.Code != http.StatusOK || w.Header().Get("X-Eos-TTC-Mode") != "tree_search" || w.Header().Get("X-Eos-TTC-Samples") != "8" {
		t.Fatalf("recurrentMoE-max HTTP %d headers=%v body=%s", w.Code, w.Header(), w.Body.String())
	}

	// 6. Live Activated-LoRA `.eosn` v2 Needle ensemble over `/v1/completions` AND `/v1/delegate` on Metal 4!
	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/completions",
		strings.NewReader(`{"model":"recurrentMoE-think","prompt":"a b c d","max_tokens":4,"needles":["metal-specialist"]}`)))
	if w.Code != http.StatusOK || w.Header().Get("X-Eos-TTC-Needles") != "metal-specialist" {
		t.Fatalf("recurrentMoE-think + Needle HTTP %d headers=%v body=%s", w.Code, w.Header(), w.Body.String())
	}

	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/delegate",
		strings.NewReader(`{"task":"Fix Go metal code","language":"go","prefix":"a b","max_new_tokens":4,"candidates":4,"require_verify":false}`)))
	if w.Code != http.StatusOK {
		t.Fatalf("/v1/delegate on Metal 4 HTTP %d: %s", w.Code, w.Body.String())
	}

	st := metalDev.Stats()
	t.Logf("LIVE APPLE M4 PRO E2E PASS (%s): routedTokens=%d, vocabEvals=%d, expertEvals=%d, fp16KV=%v, fp16Delta=%v",
		st.Device, st.RoutedDecodeTokens, st.VocabHeadEvaluations, st.ExpertEvaluations, st.FP16KV, st.FP16Delta)
}
