package eosruntime

import (
	"context"
	"strings"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

// loopedMoEFastMockExecutor is a scripted backend.LoopedMoEFastExecutor for
// the runtime fast paths. It records call counts and plays back token
// sequences, so tests can assert PrefillGreedy/DecodeGreedy skip the
// logits-producing ForwardLoopedTokenGPU path, and that BestOf restores a
// snapshot (resetting step to 1) between candidates.
type loopedMoEFastMockExecutor struct {
	prefillCalls          int
	forwardWithLogitsCalls int
	decodeGreedyCalls     int
	snapshotCalls         int
	restoreCalls          int
	resetCalls            int

	// step is the next index into badToks/goodToks. Prefill's Forward call
	// advances it past token 0, RestoreLoopedStateGPU resets it to 1, and
	// candidate 0's DecodeGreedy advances it through badToks.
	step int
	// greedySeq/greedyIdx script DecodeGreedyLoopedTokenGPU for the plain
	// greedy (StopStrings) test.
	greedySeq []int32
	greedyIdx int

	badToks  []int32
	goodToks []int32
}

func (m *loopedMoEFastMockExecutor) InitLoopedDevice(backend.LoopedModelDeviceConfig) error {
	return nil
}

func (m *loopedMoEFastMockExecutor) LoadLoopedDenseLayer(backend.LoopedLayerDenseWeightsQ4) error {
	return nil
}

func (m *loopedMoEFastMockExecutor) LoadLoopedLoRA(backend.MoELoRAWeights) (backend.MoELoRAHandle, error) {
	var zero backend.MoELoRAHandle
	return zero, nil
}

func (m *loopedMoEFastMockExecutor) SetActiveLoopedLoRA(backend.MoELoRAHandle) error {
	return nil
}

func (m *loopedMoEFastMockExecutor) ResetLoopedStateGPU() error {
	m.resetCalls++
	m.step = 0
	m.greedyIdx = 0
	return nil
}

func (m *loopedMoEFastMockExecutor) ForwardLoopedTokenGPU(embedRow []float32, computeLogits bool, logitsOut []float32, maxPass int) (int32, error) {
	if computeLogits {
		m.forwardWithLogitsCalls++
	}
	if len(m.goodToks) > 0 {
		for i := range logitsOut {
			logitsOut[i] = 0
		}
		idx := m.step
		m.step++
		if idx < len(m.goodToks) {
			tok := m.goodToks[idx]
			if tok >= 0 && int(tok) < len(logitsOut) {
				logitsOut[tok] = 100.0
			}
			return tok, nil
		}
		return 0, nil
	}
	return 0, nil
}

func (m *loopedMoEFastMockExecutor) SnapshotLoopedStateGPU() (*backend.LoopedMoEStateSnapshot, error) {
	m.snapshotCalls++
	return &backend.LoopedMoEStateSnapshot{Pos: 1}, nil
}

func (m *loopedMoEFastMockExecutor) RestoreLoopedStateGPU(snap *backend.LoopedMoEStateSnapshot) error {
	m.restoreCalls++
	m.step = 1
	return nil
}

func (m *loopedMoEFastMockExecutor) PrefillLoopedTokenGPU(embedRow []float32, maxPass int) error {
	m.prefillCalls++
	return nil
}

func (m *loopedMoEFastMockExecutor) DecodeGreedyLoopedTokenGPU(embedRow []float32, maxPass int) (int32, error) {
	m.decodeGreedyCalls++
	if len(m.badToks) > 0 {
		idx := m.step
		m.step++
		if idx < len(m.badToks) {
			return m.badToks[idx], nil
		}
		return m.badToks[len(m.badToks)-1], nil
	}
	if len(m.greedySeq) > 0 {
		idx := m.greedyIdx
		m.greedyIdx++
		if idx < len(m.greedySeq) {
			return m.greedySeq[idx], nil
		}
		return m.greedySeq[len(m.greedySeq)-1], nil
	}
	return 0, nil
}

func buildLoopedMoEFastTestFixture(t *testing.T, mock *loopedMoEFastMockExecutor) (*LoopedMoEDecoder, *HFBPETokenizer, int) {
	t.Helper()
	dec := buildLoopedServeTestDecoder(t)
	tok := buildLoopedServeTestTokenizer(t)
	vocabN := 300
	eos32, ok := tok.EOSTokenID()
	if !ok {
		t.Fatal("missing EOS token ID in test tokenizer")
	}
	eosID := int(eos32)
	dec.cfg.VocabSize = vocabN
	dec.cfg.UnpaddedVocabSize = vocabN
	dec.cfg.EndToken = eosID
	dec.cfg.EosTokenID = eosID
	dec.cfg.EOSTokenID = eosID
	dec.embedCache = make(map[int][]float32, vocabN)
	for id := 0; id < vocabN; id++ {
		dec.embedCache[id] = make([]float32, dec.cfg.HiddenSize)
	}
	dec.gpuActive = true
	dec.deviceExec = mock
	return dec, tok, eosID
}

func TestLoopedMoEFastExecutorPrefillAndStopStrings(t *testing.T) {
	mock := &loopedMoEFastMockExecutor{}
	dec, tok, eosID := buildLoopedMoEFastTestFixture(t, mock)

	// PrefillGreedy fast path: all but the last prompt token go through
	// PrefillLoopedTokenGPU, the last through DecodeGreedyLoopedTokenGPU,
	// and nothing needs logits.
	if _, err := dec.PrefillGreedy(dec.NewState(), []int{10, 11, 12, 13}); err != nil {
		t.Fatalf("PrefillGreedy: %v", err)
	}
	if mock.prefillCalls != 3 {
		t.Fatalf("PrefillLoopedTokenGPU calls=%d, want 3", mock.prefillCalls)
	}
	if mock.decodeGreedyCalls != 1 {
		t.Fatalf("DecodeGreedyLoopedTokenGPU calls=%d, want 1", mock.decodeGreedyCalls)
	}
	if mock.forwardWithLogitsCalls != 0 {
		t.Fatalf("forwardWithLogitsCalls=%d, want 0", mock.forwardWithLogitsCalls)
	}

	// Reset counters (dec.NewState() inside loopedGenerateTokens calls
	// ResetLoopedStateGPU, which resets the mock's playback indices), then
	// script a greedy sequence that runs past a stop string.
	mock.prefillCalls = 0
	mock.forwardWithLogitsCalls = 0
	mock.decodeGreedyCalls = 0
	mock.snapshotCalls = 0
	mock.restoreCalls = 0
	mock.resetCalls = 0
	mock.step = 0
	mock.greedyIdx = 0
	mock.greedySeq = append(tok.Encode("    return 1\ndef bad():\n    return 2\n"), int32(eosID))

	res, err := loopedGenerateTokens(context.Background(), dec, tok, tok.Encode("def f(x):\n"), loopedGenerationOptions{
		MaxNewTokens:  32,
		Temperature:   0,
		StopStrings:   []string{"\ndef "},
	})
	if err != nil {
		t.Fatalf("loopedGenerateTokens: %v", err)
	}
	if res.StopReason != "stop_string" {
		t.Fatalf("StopReason=%q, want stop_string (text=%q tokens=%v)", res.StopReason, res.Text, res.TokenIDs)
	}
	if strings.TrimSpace(res.Text) != "return 1" {
		t.Fatalf("Text=%q, want trimmed %q", res.Text, "return 1")
	}
	if len(res.TokenIDs) >= 32 {
		t.Fatalf("TokenIDs len=%d, want < 32 (early stop)", len(res.TokenIDs))
	}
	if mock.forwardWithLogitsCalls != 0 {
		t.Fatalf("forwardWithLogitsCalls=%d, want 0 on greedy fast path", mock.forwardWithLogitsCalls)
	}
}

func TestLoopedMoEBestOfSyntaxSelection(t *testing.T) {
	mock := &loopedMoEFastMockExecutor{}
	dec, tok, eosID := buildLoopedMoEFastTestFixture(t, mock)

	promptText := "def f(x):"
	promptIDs := tok.Encode(promptText)
	badToks := tok.Encode("\n    x = (\n")
	goodToks := tok.Encode("\n    return x + 1\n")
	if len(badToks) == 0 || len(goodToks) == 0 {
		t.Fatalf("empty encodings: bad=%v good=%v", badToks, goodToks)
	}
	// Both completions start with the same token (newline), so Prefill's
	// huge logit at goodToks[0] drives candidate 0's argmax and candidates
	// 1-2's sampling alike; the candidates diverge only afterwards.
	if badToks[0] != goodToks[0] {
		t.Fatalf("first tokens differ: bad=%d good=%d", badToks[0], goodToks[0])
	}
	badToks = append(badToks, int32(eosID))
	goodToks = append(goodToks, int32(eosID))
	mock.badToks = badToks
	mock.goodToks = goodToks

	res, err := loopedGenerateTokens(context.Background(), dec, tok, promptIDs, loopedGenerationOptions{
		MaxNewTokens: 20,
		Temperature:  0.55,
		BestOf:       3,
		Verifier:     "majority_syntax",
		PromptText:   promptText,
		StopStrings:  []string{"\ndef "},
	})
	if err != nil {
		t.Fatalf("loopedGenerateTokens: %v", err)
	}
	if mock.snapshotCalls != 1 {
		t.Fatalf("snapshotCalls=%d, want 1", mock.snapshotCalls)
	}
	if mock.restoreCalls != 2 {
		t.Fatalf("restoreCalls=%d, want 2", mock.restoreCalls)
	}
	if !strings.Contains(res.Text, "return x + 1") {
		t.Fatalf("Text=%q, want it to contain %q", res.Text, "return x + 1")
	}
	if !loopedCandidatePassesSyntax(promptText, res.Text) {
		t.Fatalf("selected candidate fails syntax: prompt=%q text=%q", promptText, res.Text)
	}
}

type loopedMoEBatchPrefillMock struct {
	*loopedMoEFastMockExecutor
	batchCalls    int
	batchRowCount int
}

func (b *loopedMoEBatchPrefillMock) PrefillLoopedTokensGPU(rows [][]float32, maxPass int) error {
	b.batchCalls++
	b.batchRowCount += len(rows)
	return nil
}

func TestLoopedMoEBatchPrefillExecutorHook(t *testing.T) {
	base := &loopedMoEFastMockExecutor{greedySeq: []int32{42}}
	mock := &loopedMoEBatchPrefillMock{loopedMoEFastMockExecutor: base}
	dec, _, _ := buildLoopedMoEFastTestFixture(t, base)
	dec.deviceExec = mock

	st := dec.NewState()
	tok, err := dec.PrefillGreedy(st, []int{10, 11, 12, 13})
	if err != nil {
		t.Fatalf("PrefillGreedy with batch prefill: %v", err)
	}
	if tok != 42 {
		t.Fatalf("PrefillGreedy token = %d, want 42", tok)
	}
	if mock.batchCalls != 1 || mock.batchRowCount != 3 {
		t.Fatalf("batch prefill calls=%d rows=%d, want 1 and 3", mock.batchCalls, mock.batchRowCount)
	}
	if base.prefillCalls != 0 || base.decodeGreedyCalls != 1 || st.pos != 4 {
		t.Fatalf("prefillCalls=%d decodeGreedy=%d pos=%d, want 0, 1, 4", base.prefillCalls, base.decodeGreedyCalls, st.pos)
	}
}

type loopedMoETopKMock struct {
	*loopedMoEFastMockExecutor
	topKCalls int
	topKSeq   []backend.LoopedTopKResult
}

func (m *loopedMoETopKMock) DecodeTopKLoopedTokenGPU(embedRow []float32, maxPass int) (backend.LoopedTopKResult, error) {
	idx := m.topKCalls
	m.topKCalls++
	if idx < len(m.topKSeq) {
		return m.topKSeq[idx], nil
	}
	if len(m.topKSeq) > 0 {
		return m.topKSeq[len(m.topKSeq)-1], nil
	}
	return backend.LoopedTopKResult{IDs: []int32{0}, Logits: []float32{0}}, nil
}

func TestLoopedMoETopKSamplingNoFullLogits(t *testing.T) {
	base := &loopedMoEFastMockExecutor{}
	dec, tok, eosID := buildLoopedMoEFastTestFixture(t, base)
	good := tok.Encode("    return 1\n")
	seq := make([]backend.LoopedTopKResult, 0, len(good)+1)
	for _, id := range good {
		seq = append(seq, backend.LoopedTopKResult{
			IDs:      []int32{id, 99},
			Logits:   []float32{30.0, -30.0},
			LogZ:     30.0,
			MaxLogit: 30.0,
		})
	}
	seq = append(seq, backend.LoopedTopKResult{
		IDs:      []int32{int32(eosID), 99},
		Logits:   []float32{30.0, -30.0},
		LogZ:     30.0,
		MaxLogit: 30.0,
	})
	mock := &loopedMoETopKMock{loopedMoEFastMockExecutor: base, topKSeq: seq}
	dec.deviceExec = mock

	res, err := loopedGenerateTokens(context.Background(), dec, tok, tok.Encode("def f(x):\n"), loopedGenerationOptions{
		MaxNewTokens: 20,
		Temperature:  0.7,
		TopK:         8,
		TopP:         0.95,
	})
	if err != nil {
		t.Fatalf("loopedGenerateTokens topK: %v", err)
	}
	if base.forwardWithLogitsCalls != 0 {
		t.Fatalf("forwardWithLogitsCalls=%d, want 0 when DecodeTopKLoopedTokenGPU is available", base.forwardWithLogitsCalls)
	}
	if mock.topKCalls == 0 || !strings.Contains(res.Text, "return 1") {
		t.Fatalf("expected DecodeTopKLoopedTokenGPU calls>0 and 'return 1', got calls=%d text=%q", mock.topKCalls, res.Text)
	}
}

func TestLoopedMoEBestOfTopKSampling(t *testing.T) {
	base := &loopedMoEFastMockExecutor{}
	dec, tok, eosID := buildLoopedMoEFastTestFixture(t, base)
	badToks := tok.Encode("\n    x = (\n")
	goodToks := tok.Encode("\n    return x + 1\n")
	badToks = append(badToks, int32(eosID))
	base.badToks = badToks
	seq := make([]backend.LoopedTopKResult, 0, 1+2*len(goodToks)+2)
	// First call: prefill top-k result -> emits '\n'
	seq = append(seq, backend.LoopedTopKResult{
		IDs: []int32{goodToks[0], 99}, Logits: []float32{40.0, -40.0}, LogZ: 40.0, MaxLogit: 40.0,
	})
	// Remaining calls across candidates 1 and 2 emit valid return tokens + EOS
	for c := 0; c < 2; c++ {
		for _, id := range goodToks[1:] {
			seq = append(seq, backend.LoopedTopKResult{
				IDs: []int32{id, 99}, Logits: []float32{40.0, -40.0}, LogZ: 40.0, MaxLogit: 40.0,
			})
		}
		seq = append(seq, backend.LoopedTopKResult{
			IDs: []int32{int32(eosID), 99}, Logits: []float32{40.0, -40.0}, LogZ: 40.0, MaxLogit: 40.0,
		})
	}
	mock := &loopedMoETopKMock{loopedMoEFastMockExecutor: base, topKSeq: seq}
	dec.deviceExec = mock

	res, err := loopedGenerateTokens(context.Background(), dec, tok, tok.Encode("def f(x):"), loopedGenerationOptions{
		MaxNewTokens: 20,
		Temperature:  0.55,
		BestOf:       3,
		Verifier:     "majority_syntax",
		PromptText:   "def f(x):",
		StopStrings:  []string{"\ndef "},
	})
	if err != nil {
		t.Fatalf("BestOf TopK: %v", err)
	}
	if base.forwardWithLogitsCalls != 0 {
		t.Fatalf("BestOf used full logits (%d calls); want 0 with DecodeTopKLoopedTokenGPU", base.forwardWithLogitsCalls)
	}
	if mock.topKCalls < 3 || !strings.Contains(res.Text, "return x + 1") {
		t.Fatalf("expected topKCalls>=3 and valid syntax text, got calls=%d text=%q", mock.topKCalls, res.Text)
	}
}
