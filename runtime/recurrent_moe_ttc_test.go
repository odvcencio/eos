package eosruntime

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"m31labs.dev/eos/runtime/backend"
)

type fakeTTCBatchBackend struct {
	maxBatch         int
	vocabSize        int
	eosToken         int32
	yesToken         int32
	noToken          int32
	checkTok         int32 // trigger token signaling verification suffix
	goodTok          int32 // branch token that earns high Yes probability
	spikeAtPos       int   // when > 0, emit low-entropy peaked logits for pos < spikeAtPos and spread logits at pos >= spikeAtPos
	stepDelay        time.Duration
	mu               sync.Mutex
	openSessions     int
	prefillCalls     int
	cloneCalls       int
	copyFromCalls    int
	stepCalls        int
	skipReadoutCalls int
	topKCalls        int
	selectedCalls    int
	maxObservedBatch int
	lastAcc          int
	lastPos          int
}

type fakeTTCLoRAHandle struct {
	id         string
	digest     string
	biasTok    int32 // boosts this token when activated!
	released   bool
	leaseCount int
}

func (h *fakeTTCLoRAHandle) AdapterID() string { return h.id }
func (h *fakeTTCLoRAHandle) Digest() string    { return h.digest }
func (h *fakeTTCLoRAHandle) DeviceBytes() int  { return 5 * 1024 * 1024 }
func (h *fakeTTCLoRAHandle) Release() error    { h.released = true; return nil }

type fakeTTCBatchSession struct {
	parent  *fakeTTCBatchBackend
	acc     int
	pos     int
	hasGood bool
	sawChk  bool
	closed  bool
	adapter *fakeTTCLoRAHandle
	ident   backend.RecurrentMoEAdapterIdentity
}

func (b *fakeTTCBatchBackend) MaxResidentBatch() int        { return b.maxBatch }
func (b *fakeTTCBatchBackend) SupportsCompactReadout() bool { return true }

func (b *fakeTTCBatchBackend) StartDeltaNetDecode(_ []backend.DeltaNetBoundary) (backend.DeltaNetDecodeSession, error) {
	return b.openSession()
}

func (b *fakeTTCBatchBackend) StartZeroDeltaNetDecode(_ []int) (backend.DeltaNetDecodeSession, error) {
	return b.openSession()
}

func (b *fakeTTCBatchBackend) openSession() (backend.DeltaNetDecodeSession, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.openSessions++
	return &fakeTTCBatchSession{
		parent: b,
		ident:  backend.RecurrentMoEAdapterIdentity{ActivatedAtPos: -1},
	}, nil
}

func (b *fakeTTCBatchBackend) LoadDecodePLE(_ int, _ backend.RecurrentMoEDecodePLEWeights) error { return nil }

func (b *fakeTTCBatchBackend) nextLogits(acc, pos int, hasGood, sawChk bool) (int32, []float32) {
	logits := make([]float32, b.vocabSize)
	if sawChk {
		for i := range logits {
			logits[i] = -4.0
		}
		if hasGood {
			logits[b.yesToken] = 6.0
			logits[b.noToken] = -2.0
			return b.yesToken, logits
		}
		logits[b.yesToken] = -2.0
		logits[b.noToken] = 6.0
		return b.noToken, logits
	}
	if b.spikeAtPos > 0 && pos < b.spikeAtPos {
		for i := range logits {
			logits[i] = -6.0
		}
		best := int32((acc + pos) % 5)
		logits[best] = 10.0
		return best, logits
	}
	// Spread logits across regular tokens 0..4 so sampling explores diverse branches cleanly.
	for i := range logits {
		logits[i] = -3.0
	}
	for tok := 0; tok <= 4; tok++ {
		logits[tok] = 1.0 + 0.15*float32((acc+pos+tok)%4)
	}
	best := int32((acc + pos) % 5)
	logits[best] = 2.0
	if pos >= 48 {
		logits[b.eosToken] = 10.0
		best = b.eosToken
	}
	return best, logits
}

func (b *fakeTTCBatchBackend) StepResidentBatch(items []backend.RecurrentMoEBatchStepItem) ([]backend.RecurrentMoEBatchStepResult, error) {
	if b.stepDelay > 0 {
		time.Sleep(b.stepDelay)
	}
	allSkip := len(items) > 0
	for _, it := range items {
		if !it.SkipReadout || it.NeedLogits || it.TopK > 0 || len(it.SelectedLogits) > 0 {
			allSkip = false
			break
		}
	}
	b.mu.Lock()
	b.stepCalls++
	if allSkip {
		b.skipReadoutCalls++
	}
	if len(items) > b.maxObservedBatch {
		b.maxObservedBatch = len(items)
	}
	b.mu.Unlock()

	results := make([]backend.RecurrentMoEBatchStepResult, len(items))
	for i, item := range items {
		s, ok := item.Session.(*fakeTTCBatchSession)
		if !ok || s == nil || s.closed {
			return nil, fmt.Errorf("invalid fake TTC session at slot %d", i)
		}
		tokVal := int32(math.Round(float64(item.Input[0])))
		if tokVal == b.goodTok {
			s.hasGood = true
		}
		if tokVal == b.checkTok {
			s.sawChk = true
		}
		s.acc = (s.acc*7 + int(tokVal) + 1) % 97
		s.pos++
		if allSkip {
			continue
		}
		best, logits := b.nextLogits(s.acc, s.pos, s.hasGood, s.sawChk)
		if s.adapter != nil && !s.sawChk && s.pos < 48 {
			logits[s.adapter.biasTok] = 8.0
			best = s.adapter.biasTok
		}
		results[i].GreedyToken = best
		if item.NeedLogits {
			results[i].Logits = logits
		}
		if item.TopK > 0 {
			b.mu.Lock()
			b.topKCalls++
			b.mu.Unlock()
			k := min(item.TopK, len(logits))
			ids := make([]int32, len(logits))
			for j := range ids {
				ids[j] = int32(j)
			}
			slices.SortFunc(ids, func(a, c int32) int {
				if logits[a] > logits[c] {
					return -1
				}
				if logits[a] < logits[c] {
					return 1
				}
				return int(a - c)
			})
			topIDs := make([]int32, k)
			topVals := make([]float32, k)
			for j := range k {
				topIDs[j] = ids[j]
				topVals[j] = logits[ids[j]]
			}
			maxV := float64(logits[ids[0]])
			var sumExp, sumDiffExp float64
			for _, v := range logits {
				d := float64(v) - maxV
				e := math.Exp(d)
				sumExp += e
				sumDiffExp += d * e
			}
			results[i].TopKIDs = topIDs
			results[i].TopKLogits = topVals
			results[i].LogitMax = float32(maxV)
			results[i].LogZ = float32(maxV + math.Log(sumExp))
			ent := math.Log(sumExp) - sumDiffExp/sumExp
			if ent < 0 {
				ent = 0
			}
			results[i].Entropy = float32(ent)
		}
		if len(item.SelectedLogits) > 0 {
			b.mu.Lock()
			b.selectedCalls++
			b.mu.Unlock()
			sel := make([]float32, len(item.SelectedLogits))
			for j, id := range item.SelectedLogits {
				if int(id) >= 0 && int(id) < len(logits) {
					sel[j] = logits[id]
				} else {
					sel[j] = float32(math.Inf(-1))
				}
			}
			results[i].SelectedValues = sel
		}
	}
	return results, nil
}

func (s *fakeTTCBatchSession) AdapterIdentity() backend.RecurrentMoEAdapterIdentity {
	return s.ident
}

func (s *fakeTTCBatchSession) ActivateAdapter(raw backend.RecurrentMoELoRAHandle, atPos int) error {
	if raw == nil {
		if s.ident.Active {
			return fmt.Errorf("cannot deactivate already-activated adapter %q", s.ident.AdapterID)
		}
		return nil
	}
	h, ok := raw.(*fakeTTCLoRAHandle)
	if !ok {
		return fmt.Errorf("unexpected fake LoRA handle type")
	}
	if s.ident.Active {
		if s.ident.Digest == h.digest {
			return nil
		}
		return fmt.Errorf("cannot switch adapter from %q to %q on mutated recurrent state", s.ident.AdapterID, h.id)
	}
	s.adapter = h
	h.leaseCount++
	s.ident = backend.RecurrentMoEAdapterIdentity{
		AdapterID:      h.id,
		Digest:         h.digest,
		ActivatedAtPos: atPos,
		Active:         true,
	}
	return nil
}

func (s *fakeTTCBatchSession) Clone() (backend.DeltaNetDecodeSession, error) {
	s.parent.mu.Lock()
	defer s.parent.mu.Unlock()
	if s.closed {
		return nil, fmt.Errorf("cannot clone closed session")
	}
	s.parent.openSessions++
	s.parent.cloneCalls++
	cp := *s
	if cp.adapter != nil {
		cp.adapter.leaseCount++
	}
	return &cp, nil
}

func (s *fakeTTCBatchSession) CopyFrom(raw backend.DeltaNetDecodeSession) error {
	src, ok := raw.(*fakeTTCBatchSession)
	if !ok || src == nil || src.closed || s.closed {
		return fmt.Errorf("invalid CopyFrom session")
	}
	s.parent.mu.Lock()
	s.parent.copyFromCalls++
	s.parent.mu.Unlock()
	if s.adapter != src.adapter {
		if s.adapter != nil {
			s.adapter.leaseCount--
		}
		s.adapter = src.adapter
		if s.adapter != nil {
			s.adapter.leaseCount++
		}
	}
	s.ident = src.ident
	s.acc = src.acc
	s.pos = src.pos
	s.hasGood = src.hasGood
	s.sawChk = src.sawChk
	return nil
}

func (s *fakeTTCBatchSession) ForwardDeltaNetToken(_ int, _, _ []float32) error { return nil }

func (s *fakeTTCBatchSession) Close() error {
	s.parent.mu.Lock()
	defer s.parent.mu.Unlock()
	if !s.closed {
		s.closed = true
		if s.adapter != nil {
			s.adapter.leaseCount--
			s.adapter = nil
		}
		s.parent.openSessions--
	}
	return nil
}

func (s *fakeTTCBatchSession) LoadIndexedAttentionContext(_ []backend.IndexedAttentionBoundary, _ int) (bool, error) {
	return true, nil
}
func (s *fakeTTCBatchSession) ForwardIndexedAttentionToken(_ int, _, _, _ []float32) error { return nil }
func (s *fakeTTCBatchSession) StartRoutedDecode(_ []backend.RecurrentMoEDecodePLEBoundary, _ bool) (bool, error) {
	return true, nil
}
func (s *fakeTTCBatchSession) ForwardRoutedDecodeToken(streams, _ []float32, _ [][]float32) error {
	s.pos++
	streams[0] = 1
	return nil
}
func (s *fakeTTCBatchSession) ForwardRoutedDecodeGreedy(streams, _ []float32, _ [][]float32) (int32, error) {
	s.pos++
	best, _ := s.parent.nextLogits(s.acc, s.pos, s.hasGood, s.sawChk)
	return best, nil
}
func (s *fakeTTCBatchSession) StartResidentPrefill() (bool, error) { return true, nil }
func (s *fakeTTCBatchSession) ForwardResidentPrefill(lastStreams, input, _ []float32, _ [][]float32) error {
	for _, v := range input {
		s.acc = (s.acc*7 + int(math.Round(float64(v))) + 1) % 97
		s.pos++
	}
	s.parent.mu.Lock()
	s.parent.prefillCalls++
	s.parent.lastAcc = s.acc
	s.parent.lastPos = s.pos
	s.parent.mu.Unlock()
	if len(lastStreams) > 0 {
		lastStreams[0] = 1
	}
	return nil
}

type fakeTTCVocabHead struct{ backend *fakeTTCBatchBackend }

func (h *fakeTTCVocabHead) LoadQ4VocabHead(_, _ int, _ []byte, _ []float32) error { return nil }
func (h *fakeTTCVocabHead) ForwardVocabHead(logits, _ []float32) error {
	h.backend.mu.Lock()
	acc, pos := h.backend.lastAcc, h.backend.lastPos
	h.backend.mu.Unlock()
	_, src := h.backend.nextLogits(acc, pos, false, false)
	copy(logits, src)
	return nil
}
func (h *fakeTTCVocabHead) ForwardGreedyVocabHead(_ []float32) (int32, error) {
	h.backend.mu.Lock()
	acc, pos := h.backend.lastAcc, h.backend.lastPos
	h.backend.mu.Unlock()
	best, _ := h.backend.nextLogits(acc, pos, false, false)
	return best, nil
}

func newFakeTTCTestModel(t *testing.T, fb *fakeTTCBatchBackend) (*RecurrentMoETextModel, *HFBPETokenizer) {
	t.Helper()
	tokJSON := `{"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"d":3,"e":4,"Yes":5,"No":6,"?":7,"<|im_end|>":8},"merges":[]},"added_tokens":[{"id":5,"content":"Yes","special":false},{"id":6,"content":"No","special":false},{"id":8,"content":"<|im_end|>","special":true}]}`
	tok, err := LoadHFBPETokenizerFromBytes([]byte(tokJSON))
	if err != nil {
		t.Fatal(err)
	}
	fb.vocabSize = 9
	fb.eosToken = 8
	fb.yesToken = 5
	fb.noToken = 6
	fb.checkTok = 7
	fb.goodTok = 3 // token "d" marks a "good" solution!

	linear := func(rows int, values ...float32) *LinearWeight {
		return &LinearWeight{Rows: rows, Cols: 1, Format: WeightFormatF32, F32: values}
	}
	decoder := &RecurrentMoETextModel{
		cfg: RecurrentMoETextConfig{
			HiddenSize:      1,
			ResidualStreams: 1,
			EndToken:        8,
			VocabSize:       9,
			MaxPositions:    256,
		},
		mixer:            recurrentMoEResidual{norm: []float32{1}, mixDown: linear(1, 0), mixUp: linear(1, 0), streams: 1, eps: 1e-6},
		vocabHead:        &fakeTTCVocabHead{backend: fb},
		prefillBlockSize: 32,
		denseDecode:      fb,
		routedDecode:     fb,
		residentPrefill:  true,
		deviceReadout:    true,
		read: func(_ string, index *int64) (SafeTensorData, error) {
			val := float32(0)
			if index != nil {
				val = float32(*index)
			}
			return SafeTensorData{
				Shape: []int64{1},
				DType: "F32",
				Bytes: binary.LittleEndian.AppendUint32(nil, math.Float32bits(val)),
			}, nil
		},
	}
	return decoder, tok
}

func TestRecurrentMoETTCExtractCanonicalAnswerAndRepetition(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{`<think>maybe 99</think> Therefore the result is \boxed{42}.`, `42`},
		{`Step 1: \boxed{3} then corrected to \boxed{\frac{1}{2}}`, `1/2`},
		{`We add 1000 and 234. #### 1,234`, `1234`},
		{`Therefore, Final Answer: **-17.5**.`, `-17.5`},
		{`Some derivation...` + "\n\n" + `Yes`, `yes`},
	}
	for _, tc := range cases {
		if got := extractCanonicalAnswer(tc.in); got != tc.want {
			t.Errorf("extractCanonicalAnswer(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}

	// Repetition collapse detection
	fluent := make([]int32, 64)
	for i := range fluent {
		fluent[i] = int32(i)
	}
	if pen := ttcRepetitionPenalty(fluent); pen != 0 {
		t.Errorf("fluent repetition penalty = %g, want 0", pen)
	}
	looping := make([]int32, 64)
	for i := range looping {
		looping[i] = int32(i % 4)
	}
	if pen := ttcRepetitionPenalty(looping); pen < 2.0 {
		t.Errorf("looping repetition penalty = %g, want >= 2.0", pen)
	}
}

func TestRecurrentMoETTCBestOfNZeroWasteCloneAndVerifiers(t *testing.T) {
	fb := &fakeTTCBatchBackend{maxBatch: 8}
	dec, tok := newFakeTTCTestModel(t, fb)
	prompt := tok.Encode("abc")

	// 1. Best-of-8 with in-state self_verify (verify prompt "?" triggers Yes/No logits based on whether branch emitted "d"!)
	res, err := dec.GenerateTTC(context.Background(), prompt, RecurrentMoETTCOptions{
		Mode:                RecurrentMoETTCBestOfN,
		Verifier:            RecurrentMoETTCVerifySelf,
		Samples:             8,
		MaxNewTokens:        16,
		Temperature:         0.9,
		Seed:                42,
		IncludeGreedyAnchor: true,
		Tokenizer:           tok,
		VerifyPrompt:        "?",
	})
	if err != nil {
		t.Fatalf("GenerateTTC best_of_n: %v", err)
	}
	if fb.prefillCalls != 1 {
		t.Fatalf("prefillCalls = %d, want 1 (zero duplicate prefills!)", fb.prefillCalls)
	}
	if fb.cloneCalls != 7 || res.Stats.PrefillsSaved != 7 || !res.Stats.UsedGPUClone {
		t.Fatalf("clone stats mismatch: clones=%d saved=%d used=%v", fb.cloneCalls, res.Stats.PrefillsSaved, res.Stats.UsedGPUClone)
	}
	if fb.openSessions != 0 {
		t.Fatalf("session leak: openSessions = %d, want 0", fb.openSessions)
	}
	if len(res.Candidates) != 8 {
		t.Fatalf("len(Candidates) = %d, want 8", len(res.Candidates))
	}
	if !res.Candidates[0].GreedyAnchor {
		t.Fatalf("candidate 0 should be marked greedy_anchor")
	}
	// Verify self_verify scored every candidate and picked one containing "d" (high P(Yes)).
	anyGood := false
	for _, c := range res.Candidates {
		if !c.SelfVerified {
			t.Errorf("candidate %d was not self_verified", c.Index)
		}
		if strings.Contains(c.Text, "d") {
			anyGood = true
			if c.SelfVerifyProb < 0.99 {
				t.Errorf("candidate %d with 'd' got SelfVerifyProb=%g, want >0.99", c.Index, c.SelfVerifyProb)
			}
		} else if c.SelfVerifyProb > 0.01 {
			t.Errorf("candidate %d without 'd' got SelfVerifyProb=%g, want <0.01", c.Index, c.SelfVerifyProb)
		}
	}
	if anyGood && !strings.Contains(res.Winner.Text, "d") {
		t.Fatalf("self_verify winner %q did not contain 'd' despite good candidates existing", res.Winner.Text)
	}

	// 2. Custom execution VerifierFunc picks passing candidate over all others.
	targetIdx := 5
	res2, err := dec.GenerateTTC(context.Background(), prompt, RecurrentMoETTCOptions{
		Mode:         RecurrentMoETTCBestOfN,
		Verifier:     RecurrentMoETTCVerifyLogProb,
		Samples:      8,
		MaxNewTokens: 12,
		Temperature:  0.8,
		Seed:         101,
		Tokenizer:    tok,
		VerifierFunc: func(_ context.Context, cand RecurrentMoETTCCandidate) (float64, bool, string, error) {
			if cand.Index == targetIdx {
				return 1.0, true, "tests passed", nil
			}
			return 0.0, false, "failed", nil
		},
	})
	if err != nil {
		t.Fatalf("GenerateTTC custom verifier: %v", err)
	}
	if res2.WinnerIndex != targetIdx || !res2.Winner.CustomPassed || res2.Winner.CustomDetail != "tests passed" {
		t.Fatalf("custom verifier picked %d (passed=%v), want %d", res2.WinnerIndex, res2.Winner.CustomPassed, targetIdx)
	}
	if fb.openSessions != 0 {
		t.Fatalf("session leak after custom verifier: openSessions = %d", fb.openSessions)
	}
}

func TestRecurrentMoETTCTreeSearchPruningAndNonMutatingPRM(t *testing.T) {
	fb := &fakeTTCBatchBackend{maxBatch: 12}
	dec, tok := newFakeTTCTestModel(t, fb)
	prompt := tok.Encode("ab")

	res, err := dec.GenerateTTC(context.Background(), prompt, RecurrentMoETTCOptions{
		Mode:             RecurrentMoETTCTreeSearch,
		Verifier:         RecurrentMoETTCVerifyMajoritySelf,
		StepVerifier:     RecurrentMoETTCVerifySelf,
		Samples:          6,
		Survivors:        2,
		StepTokens:       10,
		MaxNewTokens:     32,
		Temperature:      0.9,
		Seed:             7,
		Tokenizer:        tok,
		VerifyPrompt:     "?",
		StepVerifyPrompt: "?",
	})
	if err != nil {
		t.Fatalf("GenerateTTC tree_search: %v", err)
	}
	if fb.prefillCalls != 1 {
		t.Fatalf("tree_search prefillCalls = %d, want 1", fb.prefillCalls)
	}
	if res.Stats.PruneRounds < 2 {
		t.Fatalf("tree_search PruneRounds = %d, want >= 2", res.Stats.PruneRounds)
	}
	if res.Stats.D2DCopyFroms == 0 || fb.copyFromCalls == 0 {
		t.Fatalf("tree_search expected D2D CopyFrom calls for pruning & PRM probes, got stats=%d backend=%d", res.Stats.D2DCopyFroms, fb.copyFromCalls)
	}
	if fb.openSessions != 0 {
		t.Fatalf("tree_search leaked sessions: openSessions = %d", fb.openSessions)
	}
	// Verify all surviving candidates share at least one elite prefix from the final prune round and did not get mutated by "?" check tokens.
	for _, c := range res.Candidates {
		if strings.Contains(c.Text, "?") {
			t.Errorf("PRM probe leaked '?' check token into live candidate %d: %q", c.Index, c.Text)
		}
		if len(c.StepScores) == 0 {
			t.Errorf("candidate %d missing intermediate StepScores", c.Index)
		}
	}
	// Check that non-mutating PRM steered the winner onto a "d"-containing branch.
	if !strings.Contains(res.Winner.Text, "d") {
		t.Errorf("tree_search winner %q did not contain 'd' despite PRM selecting for 'd'", res.Winner.Text)
	}
	// Verify prefix sharing among children created in the final prune round.
	prefixes := make(map[string]int)
	for _, c := range res.Candidates {
		if len(c.Tokens) >= 10 {
			key := fmt.Sprint(c.Tokens[:10])
			prefixes[key]++
		}
	}
	if len(prefixes) > 2 {
		t.Errorf("after pruning to survivors=2, expected <= 2 distinct 10-token prefixes, got %d (%v)", len(prefixes), prefixes)
	}
}

func TestRecurrentMoETTCHTTPReasonAndCompletionsConcurrent(t *testing.T) {
	fb := &fakeTTCBatchBackend{maxBatch: 8, stepDelay: time.Millisecond}
	dec, tok := newFakeTTCTestModel(t, fb)

	srv, err := NewEmbedServer(context.Background(), EmbedServerConfig{
		RecurrentMoELMs: map[string]RecurrentMoEServerModel{
			"recurrentMoE": {Decoder: dec, Tokenizer: tok, ActiveBackend: "test_cuda_resident", MaxBatch: 8},
		},
	})
	if err != nil {
		t.Fatalf("NewEmbedServer: %v", err)
	}
	defer srv.Close()

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	// 1. POST /v1/reason (tree_search) concurrently with regular POST /v1/completions to test drainActive & race safety!
	var wg sync.WaitGroup
	errs := make(chan error, 4)

	for i := range 2 {
		wg.Go(func() {
			body := fmt.Sprintf(`{"model":"recurrentMoE","prompt":"ab","max_tokens":10,"temperature":0,"seed":%d}`, i+1)
			resp, err := http.Post(ts.URL+"/v1/completions", "application/json", strings.NewReader(body))
			if err != nil {
				errs <- err
				return
			}
			defer resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				errs <- fmt.Errorf("regular completion status %d", resp.StatusCode)
			}
		})
	}

	wg.Go(func() {
		payload := map[string]any{
			"model":              "recurrentMoE",
			"prompt":             "abc",
			"mode":               "tree_search",
			"verifier":           "majority_verify",
			"step_verifier":      "logprob",
			"samples":            4,
			"survivors":          2,
			"step_tokens":        8,
			"max_tokens":         20,
			"temperature":        0.8,
			"verify_prompt":      "?",
			"return_candidates":  true,
		}
		raw, _ := json.Marshal(payload)
		resp, err := http.Post(ts.URL+"/v1/reason", "application/json", bytes.NewReader(raw))
		if err != nil {
			errs <- err
			return
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			errs <- fmt.Errorf("/v1/reason status %d", resp.StatusCode)
			return
		}
		var out struct {
			Object  string `json:"object"`
			Choices []struct {
				Text string `json:"text"`
			} `json:"choices"`
			TTC struct {
				Winner     RecurrentMoETTCCandidate   `json:"winner"`
				Candidates []RecurrentMoETTCCandidate `json:"candidates"`
				Stats      RecurrentMoETTCStats       `json:"stats"`
			} `json:"ttc"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
			errs <- err
			return
		}
		if out.Object != "reasoning.completion" || len(out.Choices) != 1 || out.Choices[0].Text != out.TTC.Winner.Text {
			errs <- fmt.Errorf("unexpected /v1/reason response: %+v", out)
			return
		}
		if out.TTC.Stats.PrefillsSaved != 3 || out.TTC.Stats.PruneRounds < 1 {
			errs <- fmt.Errorf("unexpected /v1/reason stats: %+v", out.TTC.Stats)
		}
		if len(out.TTC.Candidates) != 4 {
			errs <- fmt.Errorf("expected 4 candidates, got %d", len(out.TTC.Candidates))
		}
	})

	// 2. POST /v1/completions with best_of=4 (OpenAI-compatible TTC routing).
	wg.Go(func() {
		body := `{"model":"recurrentMoE","prompt":"ab","max_tokens":12,"temperature":0.8,"best_of":4,"verifier":"majority"}`
		resp, err := http.Post(ts.URL+"/v1/completions", "application/json", strings.NewReader(body))
		if err != nil {
			errs <- err
			return
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			errs <- fmt.Errorf("/v1/completions best_of status %d", resp.StatusCode)
			return
		}
		if got := resp.Header.Get("X-Eos-TTC-Prefills-Saved"); got != "3" {
			errs <- fmt.Errorf("X-Eos-TTC-Prefills-Saved = %q, want 3", got)
		}
	})

	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
	if fb.openSessions != 0 {
		t.Fatalf("HTTP TTC leaked sessions: openSessions = %d", fb.openSessions)
	}
}

func TestRecurrentMoETTCHardeningEligibilityPartitionAndAncestry(t *testing.T) {
	// 1. Hard eligibility partitioning: a failing candidate with CustomScore=1e9
	// MUST NEVER beat a passing candidate with CustomScore=0.
	cands := []RecurrentMoETTCCandidate{
		{Index: 0, Text: `\boxed{99}`, ExtractedAnswer: "99", MeanLogProb: -0.05, CustomScore: 1e9, CustomPassed: false, CustomStatus: RecurrentMoETTCVerifyFailed},
		{Index: 1, Text: `\boxed{42}`, ExtractedAnswer: "42", MeanLogProb: -2.00, CustomScore: 0.0, CustomPassed: true, CustomStatus: RecurrentMoETTCVerifyPassed},
		{Index: 2, Text: `\boxed{42}`, ExtractedAnswer: "42", MeanLogProb: -1.00, CustomScore: 0.5, CustomPassed: true, CustomStatus: RecurrentMoETTCVerifyPassed},
	}
	winIdx, passing := rankTTCCandidates(cands, RecurrentMoETTCVerifyMajoritySelf, true)
	if passing != 2 {
		t.Fatalf("passingCount = %d, want 2", passing)
	}
	if winIdx != 2 {
		t.Fatalf("eligibility partition picked candidate %d (status=%s), want passing candidate 2", winIdx, cands[winIdx].CustomStatus)
	}

	// 2. When zero candidates pass, passingCount==0 and highest fallback is returned.
	allFail := []RecurrentMoETTCCandidate{
		{Index: 0, Text: `\boxed{1}`, ExtractedAnswer: "1", CustomScore: 0.2, CustomPassed: false, CustomStatus: RecurrentMoETTCVerifyFailed},
		{Index: 1, Text: `\boxed{2}`, ExtractedAnswer: "2", CustomScore: 0.9, CustomPassed: false, CustomStatus: RecurrentMoETTCVerifyFailed},
	}
	winIdx, passing = rankTTCCandidates(allFail, RecurrentMoETTCVerifyLogProb, true)
	if passing != 0 || winIdx != 1 {
		t.Fatalf("all-fail ranking = (win=%d, passing=%d), want (1, 0)", winIdx, passing)
	}

	// 3. Ancestry-aware consensus discounting & exact-text deduplication:
	// 5 correlated descendants from one pruned parent ("r1_p0") voting for "wrong" (including 2 exact-text dupes)
	// MUST NOT outweigh 2 independent lineages voting for "right".
	treeCands := []RecurrentMoETTCCandidate{
		{Index: 0, Text: `path A \boxed{wrong}`, ExtractedAnswer: "wrong", MeanLogProb: -0.2, LineageKey: "r1_p0"},
		{Index: 1, Text: `path A \boxed{wrong}`, ExtractedAnswer: "wrong", MeanLogProb: -0.2, LineageKey: "r1_p0"}, // exact duplicate text -> 0 vote
		{Index: 2, Text: `path B \boxed{wrong}`, ExtractedAnswer: "wrong", MeanLogProb: -0.2, LineageKey: "r1_p0"}, // correlated sibling
		{Index: 3, Text: `path C \boxed{wrong}`, ExtractedAnswer: "wrong", MeanLogProb: -0.2, LineageKey: "r1_p0"}, // correlated sibling
		{Index: 4, Text: `path D \boxed{wrong}`, ExtractedAnswer: "wrong", MeanLogProb: -0.2, LineageKey: "r1_p0"}, // correlated sibling
		{Index: 5, Text: `indep 1 \boxed{right}`, ExtractedAnswer: "right", MeanLogProb: -0.2, LineageKey: "r0_5"},
		{Index: 6, Text: `indep 2 \boxed{right}`, ExtractedAnswer: "right", MeanLogProb: -0.2, LineageKey: "r0_6"},
	}
	winIdx, _ = rankTTCCandidates(treeCands, RecurrentMoETTCVerifyMajority, false)
	if treeCands[winIdx].ExtractedAnswer != "right" {
		t.Fatalf("ancestry-aware consensus picked %q (wrongW=%.3f vs rightW=%.3f), want 'right'",
			treeCands[winIdx].ExtractedAnswer, treeCands[0].ConsensusWeight, treeCands[5].ConsensusWeight)
	}
}

func TestRecurrentMoETTCHardeningProtectedGreedyAnchorAndAsyncVerifier(t *testing.T) {
	// 1. Greedy anchor protection during TreeSearch pruning even when StepVerifierFunc scores anchor lowest.
	fb := &fakeTTCBatchBackend{maxBatch: 8}
	dec, tok := newFakeTTCTestModel(t, fb)
	prompt := tok.Encode("ab")

	res, err := dec.GenerateTTC(context.Background(), prompt, RecurrentMoETTCOptions{
		Mode:                RecurrentMoETTCTreeSearch,
		Verifier:            RecurrentMoETTCVerifyLogProb,
		StepVerifier:        RecurrentMoETTCVerifyLogProb,
		Samples:             6,
		Survivors:           2,
		StepTokens:          6,
		MaxNewTokens:        18,
		Temperature:         0.9,
		Seed:                19,
		IncludeGreedyAnchor: true,
		Tokenizer:           tok,
		StepVerifierFunc: func(_ context.Context, cand RecurrentMoETTCCandidate) (float64, bool, string, error) {
			if cand.GreedyAnchor {
				return -100.0, false, "forced low score on greedy anchor", nil
			}
			return float64(cand.Index), false, "", nil
		},
	})
	if err != nil {
		t.Fatalf("GenerateTTC protected anchor: %v", err)
	}
	if res.Stats.PruneRounds < 1 {
		t.Fatalf("expected >= 1 prune round, got %d", res.Stats.PruneRounds)
	}
	anchorFound := false
	for _, c := range res.Candidates {
		if c.GreedyAnchor {
			anchorFound = true
			if c.PruneRound != 0 {
				t.Fatalf("greedy anchor was overwritten in prune round %d, want 0", c.PruneRound)
			}
		}
	}
	if !anchorFound {
		t.Fatalf("greedy anchor disappeared after tree search pruning")
	}

	// 2. External VerifierFunc runs OUTSIDE GPU scheduler exclusion AND deduplicates exact candidate text.
	fb2 := &fakeTTCBatchBackend{maxBatch: 8}
	dec2, tok2 := newFakeTTCTestModel(t, fb2)
	srv, err := NewEmbedServer(context.Background(), EmbedServerConfig{
		RecurrentMoELMs: map[string]RecurrentMoEServerModel{
			"recurrentMoE": {Decoder: dec2, Tokenizer: tok2, ActiveBackend: "test_cuda_resident", MaxBatch: 8},
		},
	})
	if err != nil {
		t.Fatalf("NewEmbedServer: %v", err)
	}
	defer srv.Close()

	inVerifier := make(chan struct{}, 1)
	releaseVerifier := make(chan struct{})
	var verifierCallsMu sync.Mutex
	verifierCalls := 0
	ttcDone := make(chan RecurrentMoETTCResult, 1)
	ttcErr := make(chan error, 1)

	go func() {
		r, gerr := dec2.GenerateTTC(context.Background(), tok2.Encode("ab"), RecurrentMoETTCOptions{
			Mode:                RecurrentMoETTCBestOfN,
			Verifier:            RecurrentMoETTCVerifyLogProb,
			Samples:             4,
			MaxNewTokens:        8,
			Temperature:         1e-6, // top_k=1 forces all 4 branches to emit identical greedy text -> deduplicated to 1 verifier call!
			TopK:                1,
			IncludeGreedyAnchor: true,
			Tokenizer:           tok2,
			VerifierFunc: func(_ context.Context, cand RecurrentMoETTCCandidate) (float64, bool, string, error) {
				verifierCallsMu.Lock()
				verifierCalls++
				verifierCallsMu.Unlock()
				select {
				case inVerifier <- struct{}{}:
				default:
				}
				<-releaseVerifier
				return 1.0, true, "ok", nil
			},
		})
		if gerr != nil {
			ttcErr <- gerr
			return
		}
		ttcDone <- r
	}()

	// Wait until VerifierFunc is actively running.
	select {
	case <-inVerifier:
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for external VerifierFunc to start")
	}

	// While VerifierFunc is blocked, a normal request MUST complete immediately on the GPU scheduler!
	normalDone := make(chan error, 1)
	go func() {
		_, gerr := dec2.Generate(context.Background(), tok2.Encode("ab"), GenerateOptions{
			MaxNewTokens: 4,
			Tokenizer:    tok2,
		}, nil)
		normalDone <- gerr
	}()
	select {
	case gerr := <-normalDone:
		if gerr != nil {
			t.Fatalf("concurrent normal decode while VerifierFunc blocked failed: %v", gerr)
		}
	case <-time.After(2 * time.Second):
		close(releaseVerifier)
		t.Fatal("GPU scheduler remained blocked while external VerifierFunc was running!")
	}

	close(releaseVerifier)
	select {
	case gerr := <-ttcErr:
		t.Fatalf("TTC failed: %v", gerr)
	case r := <-ttcDone:
		if !r.WinnerVerified || r.PassingCount != 4 {
			t.Fatalf("unexpected async verifier result: verified=%v passing=%d", r.WinnerVerified, r.PassingCount)
		}
		if r.Winner.CustomStatus != RecurrentMoETTCVerifyPassed {
			t.Fatalf("winner CustomStatus = %q, want passed", r.Winner.CustomStatus)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for TTC completion")
	}

	verifierCallsMu.Lock()
	calls := verifierCalls
	verifierCallsMu.Unlock()
	if calls != 1 {
		t.Fatalf("exact-text deduplication expected 1 VerifierFunc call for 4 identical greedy branches, got %d", calls)
	}
}

func TestRecurrentMoETTCActivatedLoRAProvenanceAndBranchLogits(t *testing.T) {
	fb := &fakeTTCBatchBackend{maxBatch: 8}
	dec, tok := newFakeTTCTestModel(t, fb)
	prompt := tok.Encode("abc")

	hNeedleA := &fakeTTCLoRAHandle{id: "needle-go-err", digest: "sha256:aaa", biasTok: 3} // biases token "d"
	hNeedleB := &fakeTTCLoRAHandle{id: "needle-py-ast", digest: "sha256:bbb", biasTok: 4} // biases token "e"

	res, err := dec.GenerateTTC(context.Background(), prompt, RecurrentMoETTCOptions{
		Mode:                  RecurrentMoETTCTreeSearch,
		Verifier:              RecurrentMoETTCVerifyLogProb,
		StepVerifier:          RecurrentMoETTCVerifyLogProb,
		Samples:               6,
		Survivors:             3,
		StepTokens:            6,
		MaxNewTokens:          14,
		Temperature:           0.1,
		TopK:                  4,
		Seed:                  31,
		IncludeGreedyAnchor:   true,
		PreserveAdapterQuotas: true,
		Tokenizer:             tok,
		ActivationSuffix:      "ab", // 2 tokens: token 0 uses SkipReadout, token 1 emits branch-specific logits!
		BranchAdapters: []RecurrentMoEBranchAdapter{
			{}, // slot 0: base greedy anchor
			{}, // slot 1: base stochastic
			{AdapterID: hNeedleA.id, Digest: hNeedleA.digest, Handle: hNeedleA},
			{AdapterID: hNeedleA.id, Digest: hNeedleA.digest, Handle: hNeedleA},
			{AdapterID: hNeedleB.id, Digest: hNeedleB.digest, Handle: hNeedleB},
			{AdapterID: hNeedleB.id, Digest: hNeedleB.digest, Handle: hNeedleB},
		},
	})
	if err != nil {
		t.Fatalf("GenerateTTC Activated LoRA: %v", err)
	}
	if fb.prefillCalls != 1 {
		t.Fatalf("expected 1 shared base prefill, got %d", fb.prefillCalls)
	}
	if fb.skipReadoutCalls == 0 {
		t.Fatalf("expected SkipReadout on non-final Activated LoRA invocation suffix token")
	}
	if fb.openSessions != 0 || hNeedleA.leaseCount != 0 || hNeedleB.leaseCount != 0 {
		t.Fatalf("session/lease leak: open=%d leaseA=%d leaseB=%d", fb.openSessions, hNeedleA.leaseCount, hNeedleB.leaseCount)
	}

	// Verify provenance and branch-specific first token (token 0 MUST reflect each branch's adapter!).
	seenBase, seenA, seenB := false, false, false
	for _, c := range res.Candidates {
		switch c.AdapterID {
		case "":
			seenBase = true
			if c.ActivatedAtPos != -1 {
				t.Errorf("base candidate %d has ActivatedAtPos=%d, want -1", c.Index, c.ActivatedAtPos)
			}
		case "needle-go-err":
			seenA = true
			if c.ActivatedAtPos != len(prompt) || c.AdapterDigest != "sha256:aaa" {
				t.Errorf("needle A candidate %d provenance mismatch: pos=%d digest=%q", c.Index, c.ActivatedAtPos, c.AdapterDigest)
			}
			if len(c.Tokens) == 0 || c.Tokens[0] != 3 {
				t.Errorf("needle A candidate %d first token = %v, want 3 ('d') from branch-specific aLoRA logits!", c.Index, c.Tokens)
			}
		case "needle-py-ast":
			seenB = true
			if c.ActivatedAtPos != len(prompt) || c.AdapterDigest != "sha256:bbb" {
				t.Errorf("needle B candidate %d provenance mismatch: pos=%d digest=%q", c.Index, c.ActivatedAtPos, c.AdapterDigest)
			}
			if len(c.Tokens) == 0 || c.Tokens[0] != 4 {
				t.Errorf("needle B candidate %d first token = %v, want 4 ('e') from branch-specific aLoRA logits!", c.Index, c.Tokens)
			}
		}
	}
	if !seenBase || !seenA || !seenB {
		t.Fatalf("PreserveAdapterQuotas failed to preserve all 3 adapter families: base=%v A=%v B=%v", seenBase, seenA, seenB)
	}
}
