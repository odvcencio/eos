package eosruntime

import (
	"context"
	"errors"
	"slices"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

type jointSemanticFakeStack struct {
	backend.RecurrentMoERoutedDecodeSession
	err            error
	rowSigns       map[int]float32
	onCall         func()
	calls          int
	promptRows     int
	inputRows      int
	finishCalls    int
	finishAccepted int
	finishRejected int
}

func (s *jointSemanticFakeStack) ForwardResidentJointRows(output, input, _ []float32, _ [][]float32, promptRows int) (func(bool), error) {
	s.calls++
	s.promptRows = promptRows
	s.inputRows = len(input) / 2
	if s.onCall != nil {
		s.onCall()
	}
	if s.err != nil {
		return nil, s.err
	}
	clear(output)
	for row := 0; 2*row+1 < len(output); row++ {
		sign := float32(1)
		if v, ok := s.rowSigns[row]; ok {
			sign = v
		}
		output[2*row] = sign
	}
	return func(accepted bool) {
		s.finishCalls++
		if accepted {
			s.finishAccepted++
		} else {
			s.finishRejected++
		}
	}, nil
}

func TestRecurrentMoESemanticVerifyJointPlan(t *testing.T) {
	errRestore := errors.New("restore rejected")
	errBackend := errors.New("backend failure")
	const want = `{"a":"Alice Johnson","b":"Alice Johnson"}`

	r0, g0, tok0, _ := semanticAnswerFixtureFor(t)
	prePlan, err := r0.draftPlanner().planSemanticAnswer(g0, int(tok0.maxVocabID)+1, -1, nil, 128, func(int, int) []float32 {
		return []float32{1, 0}
	})
	if err != nil || len(prePlan.openers) != 2 {
		t.Fatalf("prerequisite plan = %+v err=%v", prePlan, err)
	}
	const suffixLen = 2
	firstOpenerRow := suffixLen + prePlan.openers[0]
	secondOpenerRow := suffixLen + prePlan.openers[1]
	expectedRows := suffixLen + prePlan.openers[1] + 1

	for _, tc := range []struct {
		name             string
		rowSigns         map[int]float32
		restoreErr       error
		backendErr       error
		cancelBefore     bool
		cancelDuring     bool
		wantErr          error
		wantAccept       bool
		wantRestoreCalls int
		wantStackCalls   int
		wantFinishCalls  int
		wantFinishAccept int
	}{
		{"full accept", nil, nil, nil, false, false, nil, true, 1, 1, 1, 1},
		{"wrong first opener row", map[int]float32{firstOpenerRow: -1}, nil, nil, false, false, nil, false, 1, 1, 1, 0},
		{"wrong second opener row", map[int]float32{secondOpenerRow: -1}, nil, nil, false, false, nil, false, 1, 1, 1, 0},
		{"non-opener rows ignored", map[int]float32{firstOpenerRow - 1: -1, suffixLen: -1}, nil, nil, false, false, nil, true, 1, 1, 1, 1},
		{"restore failure", nil, errRestore, nil, false, false, errRestore, false, 1, 0, 0, 0},
		{"backend failure", nil, nil, errBackend, false, false, errBackend, false, 1, 1, 0, 0},
		{"canceled before", nil, nil, nil, true, false, context.Canceled, false, 0, 0, 0, 0},
		{"canceled during", nil, nil, nil, false, true, context.Canceled, false, 1, 1, 1, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, g, tok, rootNode := semanticAnswerFixtureFor(t)
			vocab := int(tok.maxVocabID) + 1
			beforeCur := slices.Clone(g.cur)
			beforePending := slices.Clone(g.pending)

			model := &RecurrentMoETextModel{prefillBlockSize: 128}
			model.cfg.HiddenSize = 2
			model.cfg.ResidualStreams = 1
			model.cfg.MaxPositions = 256
			model.cfg.VocabSize = vocab
			model.mixer = recurrentMoEResidual{streams: 1, eps: 1e-5, norm: []float32{1, 1}, mixDown: &LinearWeight{}, mixUp: &LinearWeight{}}
			model.read = func(name string, index *int64) (SafeTensorData, error) {
				if name != "model.language_model.embed_tokens.weight" || index == nil {
					t.Fatalf("unexpected tensor %q", name)
				}
				return SafeTensorData{DType: "F32", Shape: []int64{2}, Bytes: make([]byte, 8)}, nil
			}

			restoreCalls := 0
			device := &recurrentMoEDeviceDecode{promptRestore: func() error {
				restoreCalls++
				return tc.restoreErr
			}}
			state := &RecurrentMoETextState{model: model, position: 2}
			root := &recurrentMoEResidentSnapshot{device: device, state: state, capacity: 256}

			x, _ := tok.TokenID("x")
			y, _ := tok.TokenID("y")
			backing := []int32{x, y, 99, 99}
			suffix := backing[:suffixLen]
			beforeSuffix := slices.Clone(suffix)

			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			if tc.cancelBefore {
				cancel()
			}
			stack := &jointSemanticFakeStack{err: tc.backendErr, rowSigns: tc.rowSigns}
			if tc.cancelDuring {
				stack.onCall = cancel
			}

			ids, err := model.verifyJointPlan(ctx, &r, g, 128, vocab, -1, nil, suffix, root, stack)
			if tc.wantErr == nil {
				if err != nil {
					t.Fatalf("err = %v", err)
				}
			} else if !errors.Is(err, tc.wantErr) {
				t.Fatalf("err = %v, want %v", err, tc.wantErr)
			}

			if tc.wantAccept {
				if txt := tok.DecodeWithOptions(ids, true); txt != want {
					t.Fatalf("text = %q, ids = %v", txt, ids)
				}
			} else if ids != nil {
				t.Fatalf("ids = %v, err = %v", ids, err)
			}

			if restoreCalls != tc.wantRestoreCalls {
				t.Fatalf("promptRestore calls = %d, want %d", restoreCalls, tc.wantRestoreCalls)
			}
			if stack.calls != tc.wantStackCalls {
				t.Fatalf("joint stack calls = %d, want %d", stack.calls, tc.wantStackCalls)
			}
			if stack.finishCalls != tc.wantFinishCalls || stack.finishAccepted != tc.wantFinishAccept {
				t.Fatalf("finish calls = %d accepted = %d, want %d/%d", stack.finishCalls, stack.finishAccepted, tc.wantFinishCalls, tc.wantFinishAccept)
			}
			if stack.calls > 0 {
				if stack.promptRows != suffixLen {
					t.Fatalf("promptRows = %d, want suffix length %d", stack.promptRows, suffixLen)
				}
				if stack.inputRows != expectedRows {
					t.Fatalf("joint input rows = %d, want absolute rows %d", stack.inputRows, expectedRows)
				}
			}

			if !slices.Equal(g.cur, beforeCur) || g.complete || !slices.Equal(g.pending, beforePending) {
				t.Fatal("live grammar mutated")
			}
			if state.position != 2 || state.failed {
				t.Fatalf("root state mutated: position = %d, failed = %v", state.position, state.failed)
			}
			if r.root != rootNode || r.tree != rootNode {
				t.Fatal("semantic tree mutated")
			}
			if !slices.Equal(suffix, beforeSuffix) || backing[2] != 99 || backing[3] != 99 {
				t.Fatal("suffix backing mutated")
			}
		})
	}
}

func validJointEnv() map[string]string {
	return map[string]string{
		"EOS_RECURRENT_MOE_SEMANTIC_JOINT":  "1",
		"EOS_RECURRENT_MOE_SEMANTIC_DRAFT":  "1",
		"EOS_RECURRENT_MOE_SEMANTIC_ANSWER": "1",
		"EOS_RECURRENT_MOE_SEMANTIC_BLOCK":  "8",
	}
}

// Keep a valid path in the same matrix as the guards so a broken
// precondition cannot accidentally make all fallback cases pass.
func TestRecurrentMoESemanticJointEligibility(t *testing.T) {
	for _, tt := range []string{"accepted", "missing switch", "wrong prefix", "wrong cut", "no device", "small capacity", "tiny limit", "stop string", "stop token", "not greedy", "mtp", "context", "wrong model", "no cache", "no grammar", "not move only", "failed verification", "too many rows"} {
		t.Run(tt, func(t *testing.T) {
			for key, value := range validJointEnv() {
				t.Setenv(key, value)
			}
			r, g, tok, _ := semanticAnswerFixtureFor(t)
			r.adapter.Version = 2
			m := &RecurrentMoETextModel{prefillBlockSize: 128, residentPrefill: true, evidence: r.adapter}
			m.cfg.MaxPositions = 256
			m.cfg.HiddenSize = 2
			m.cfg.ResidualStreams = 1
			m.cfg.VocabSize = int(tok.maxVocabID) + 1
			m.cfg.EndToken = 0
			m.mixer = recurrentMoEResidual{streams: 1, eps: 1e-5, norm: []float32{1, 1}, mixDown: &LinearWeight{}, mixUp: &LinearWeight{}}
			m.read = func(name string, index *int64) (SafeTensorData, error) {
				return SafeTensorData{DType: "F32", Shape: []int64{2}, Bytes: make([]byte, 8)}, nil
			}
			prompt := tok.Encode("xyxy")
			stack := &jointSemanticFakeStack{}
			restored := 0
			device := &recurrentMoEDeviceDecode{routed: stack, promptRestore: func() error { restored++; return nil }}
			root := recurrentMoEResidentSnapshot{tokens: slices.Clone(prompt[:2]), capacity: 256, device: device, state: &RecurrentMoETextState{model: m, position: 2}}
			shared := &recurrentMoESharedPrefix{root: root, semantic: &semanticPrefix{tok: tok, ids: slices.Clone(prompt[:2]), archive: r.memory.semanticArchive}}
			cache := &recurrentMoEPromptCache{limit: 1, moveOnly: true, archiveTokens: 2, shared: shared}
			opts := GenerateOptions{Tokenizer: tok, recurrentMoEGrammar: g}
			limit := 128
			switch tt {
			case "missing switch":
				t.Setenv("EOS_RECURRENT_MOE_SEMANTIC_DRAFT", "0")
			case "wrong prefix":
				prompt[0] = prompt[1]
			case "wrong cut":
				cache.archiveTokens = 1
			case "no device":
				shared.root.device = nil
			case "small capacity":
				shared.root.capacity = 5
			case "tiny limit":
				limit = 1
			case "stop string":
				opts.StopStrings = []string{"done"}
			case "stop token":
				opts.StopTokenIDs = tok.Encode("A")
			case "not greedy":
				opts.Temperature = 1
			case "mtp":
				m.mtpDraftTokens = 2
			case "context":
				r.adapter.Intent = &recurrentMoEIntentProjection{Context: &recurrentMoEIntentContext{}}
			case "wrong model":
				r.adapter.Version = 1
			case "no cache":
				cache.limit = 0
			case "no grammar":
				opts.recurrentMoEGrammar = nil
			case "not move only":
				cache.moveOnly = false
			case "failed verification":
				stack.rowSigns = map[int]float32{}
				for i := 0; i < 128; i++ {
					stack.rowSigns[i] = -1
				}
			case "too many rows":
				m.prefillBlockSize = 4
			}
			beforeCur, saved := slices.Clone(g.cur), slices.Clone(prompt)
			res, ok, err := m.jointSemanticAnswer(t.Context(), prompt, opts, limit, cache)
			if err != nil || ok != (tt == "accepted") {
				t.Fatalf("ok=%v err=%v calls=%d", ok, err, stack.calls)
			}
			if !slices.Equal(prompt, saved) || shared.root.state.position != 2 {
				t.Fatal("mutated prompt or root")
			}
			if ok {
				if res.GeneratedText != `{"a":"Alice Johnson","b":"Alice Johnson"}` || res.StopReason != "eos" || !g.complete || cache.resumed != 2 || restored != 1 || stack.finishAccepted != 1 || !slices.Equal(res.PromptTokens, prompt) {
					t.Fatalf("bad verified response: %+v", res)
				}
			} else {
				if g.complete || !slices.Equal(beforeCur, g.cur) || cache.resumed != 0 || len(res.GeneratedTokens) > 0 {
					t.Fatal("fallback leaked draft state")
				}
				if (tt == "failed verification") != (restored == 1 && stack.finishRejected == 1) || stack.finishAccepted != 0 {
					t.Fatalf("restore count=%d, rejected=%d", restored, stack.finishRejected)
				}
			}
		})
	}
}
