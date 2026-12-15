package eosruntime

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestRecurrentMoETTCBuiltInSyntaxVerifier(t *testing.T) {
	// Direct coverage of the built-in verifier behind the "syntax" and
	// "majority_syntax" TTC verifiers (see also the end-to-end GenerateTTC
	// coverage below, which exercises both verifier modes through BestOfN).
	cases := []struct {
		name         string
		text         string
		want         bool
		detailPrefix string
	}{
		{name: "python valid function", text: "def f(x):\n    return x + 1\n", want: true, detailPrefix: "syntax ok"},
		{name: "python valid assignment", text: "x = 1\n", want: true, detailPrefix: "syntax ok"},
		{name: "go valid package", text: "package p\nfunc F() int { return 1 }\n", want: true, detailPrefix: "syntax ok"},
		{name: "go valid fragment", text: "func F() int { return 1 }\n", want: true, detailPrefix: "syntax ok"},
		{name: "json valid object", text: `{"a": 1}`, want: true, detailPrefix: "syntax ok"},
		{name: "json valid array", text: `[1, 2, 3]`, want: true, detailPrefix: "syntax ok"},
		{name: "think then valid python", text: "<think>thinking about broken ((( code</think>def f():\n    return 1\n", want: true, detailPrefix: "syntax ok"},
		{name: "fenced valid python", text: "```python\ndef f():\n    return 1\n```", want: true, detailPrefix: "syntax ok"},
		{name: "python broken signature", text: "def f(:\n    pass\n", want: false, detailPrefix: "python syntax error"},
		{name: "python unterminated string", text: "x = 'unterminated\n", want: false, detailPrefix: "python syntax error"},
		{name: "python pass-only stub", text: "pass\n", want: false, detailPrefix: "python syntax error: pass-only stub"},
		{name: "go broken signature", text: "package p\nfunc F( { return 1 }\n", want: false, detailPrefix: "go syntax error"},
		{name: "go unterminated body", text: "package p\nfunc F() int { return 1 \n", want: false, detailPrefix: "go syntax error"},
		{name: "json missing value", text: `{"a": }`, want: false, detailPrefix: "json syntax error"},
		{name: "json truncated object", text: `{"a": 1`, want: false, detailPrefix: "json syntax error"},
		{name: "think then broken python", text: "<think>thinking</think>def f(:\n    pass\n", want: false, detailPrefix: "python syntax error"},
		{name: "think then pass-only stub", text: "<think>unclosed def f(:</think>pass\n", want: false, detailPrefix: "python syntax error: pass-only stub"},
		{name: "undetected language", text: "abcdabcd", want: false, detailPrefix: "syntax error: undetected language"},
		{name: "empty candidate", text: "", want: false, detailPrefix: "empty candidate"},
		{name: "fenced broken go", text: "```go\npackage p\nfunc F( { }\n```", want: false, detailPrefix: "go syntax error"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			passed, detail := verifyCandidateSyntax(tc.text)
			if passed != tc.want {
				t.Fatalf("verifyCandidateSyntax(%q) passed=%v detail=%q, want passed=%v", tc.text, passed, detail, tc.want)
			}
			if tc.want {
				if detail != "syntax ok" {
					t.Errorf("verifyCandidateSyntax(%q) detail=%q, want %q", tc.text, detail, "syntax ok")
				}
			} else if !strings.HasPrefix(detail, tc.detailPrefix) {
				t.Errorf("verifyCandidateSyntax(%q) detail=%q, want prefix %q", tc.text, detail, tc.detailPrefix)
			}
		})
	}

	// End-to-end: drive GenerateTTC BestOfN with each built-in syntax verifier
	// over a fakeTTCBatchBackend whose token IDs are whole code snippets:
	//
	//	0: valid Python   "x=1\n"
	//	1: broken Python  "def f(:\npass\n"
	//	2: valid Go       "package p\nfunc F()int{return 1}\n"
	//	3: broken Go      "package p\nfunc F()int{return\n"
	//	4: Python stub    "pass\n" (fails as a pass-only stub)
	//	5..8: Yes/No/?/EOS, mirroring newFakeTTCTestModel's tokenizer layout.
	//
	// The fake backend's per-token logits depend on its accumulator state
	// (see fakeTTCBatchBackend.nextLogits), so the prompt {1, 1} plus seed 42
	// deterministically make the broken-Go token (3) the greedy anchor and
	// the highest-mean-logprob candidate, while sampled branches also emit
	// the broken-Python token (1) and the valid tokens (0, 2) at lower
	// logprob. If the fake logits change, retune the prompt/seed by
	// inspecting the candidates produced here. The syntax verifiers must
	// partition passing candidates ahead of every failing candidate, so the
	// winner is a valid snippet despite its lower logprob.
	const (
		brokenPython = "def f(:\npass\n"
		brokenGo     = "package p\nfunc F()int{return\n"
		validPython  = "x=1\n"
	)
	newSyntaxModel := func(t *testing.T) (*RecurrentMoETextModel, *HFBPETokenizer, *fakeTTCBatchBackend) {
		t.Helper()
		vocab := map[string]int{
			validPython:  0,
			brokenPython: 1,
			"package p\nfunc F()int{return 1}\n": 2,
			brokenGo:                             3,
			"pass\n":                            4,
			"Yes":                                5,
			"No":                                 6,
			"?":                                  7,
			"<|im_end|>":                        8,
		}
		tokJSON := map[string]any{
			"model":        map[string]any{"type": "BPE", "vocab": vocab, "merges": []any{}},
			"added_tokens": []any{map[string]any{"id": 5, "content": "Yes", "special": false}, map[string]any{"id": 6, "content": "No", "special": false}, map[string]any{"id": 8, "content": "<|im_end|>", "special": true}},
		}
		raw, err := json.Marshal(tokJSON)
		if err != nil {
			t.Fatal(err)
		}
		tok, err := LoadHFBPETokenizerFromBytes(raw)
		if err != nil {
			t.Fatal(err)
		}
		fb := &fakeTTCBatchBackend{maxBatch: 8}
		dec, _ := newFakeTTCTestModel(t, fb)
		return dec, tok, fb
	}
	for _, ver := range []RecurrentMoETTCVerifier{RecurrentMoETTCVerifySyntax, RecurrentMoETTCVerifyMajoritySyntax} {
		t.Run(string(ver), func(t *testing.T) {
			dec, tok, fb := newSyntaxModel(t)
			res, err := dec.GenerateTTC(context.Background(), []int32{1, 1}, RecurrentMoETTCOptions{
				Mode: RecurrentMoETTCBestOfN, Verifier: ver, Samples: 8, MaxNewTokens: 1,
				Temperature: 0.9, Seed: 42, IncludeGreedyAnchor: true, Tokenizer: tok,
			})
			if err != nil {
				t.Fatalf("GenerateTTC verifier=%s: %v", ver, err)
			}
			if len(res.Candidates) != 8 {
				t.Fatalf("len(Candidates)=%d, want 8", len(res.Candidates))
			}
			if fb.openSessions != 0 {
				t.Fatalf("session leak: openSessions=%d, want 0", fb.openSessions)
			}
			if !res.WinnerVerified || !res.Winner.CustomPassed || res.Winner.CustomStatus != RecurrentMoETTCVerifyPassed {
				t.Fatalf("winner was not syntax-verified as passing: %+v", res.Winner)
			}
			if res.PassingCount != 2 {
				t.Fatalf("PassingCount=%d, want 2 (valid Python and valid Go snippets)", res.PassingCount)
			}
			if res.Winner.Text != validPython {
				t.Fatalf("winner text=%q, want valid Python %q", res.Winner.Text, validPython)
			}
			maxIdx := 0
			brokenPythonHigherLogProb, brokenGoHigherLogProb := false, false
			for i, c := range res.Candidates {
				if c.MeanLogProb > res.Candidates[maxIdx].MeanLogProb {
					maxIdx = i
				}
				if c.CustomPassed {
					continue
				}
				if c.CombinedScore >= res.Winner.CombinedScore {
					t.Errorf("failing candidate %d (%q) CombinedScore=%g, want < winner %g", c.Index, c.Text, c.CombinedScore, res.Winner.CombinedScore)
				}
				if c.MeanLogProb > res.Winner.MeanLogProb {
					switch c.Text {
					case brokenPython:
						brokenPythonHigherLogProb = true
					case brokenGo:
						brokenGoHigherLogProb = true
					}
				}
			}
			highest := res.Candidates[maxIdx]
			if highest.CustomPassed {
				t.Fatalf("highest-logprob candidate %d passed syntax (%q); test setup must make a broken snippet the logprob leader", highest.Index, highest.Text)
			}
			if highest.Text != brokenGo {
				t.Fatalf("highest-logprob candidate text=%q, want broken Go %q", highest.Text, brokenGo)
			}
			if !(res.Winner.MeanLogProb < highest.MeanLogProb) {
				t.Fatalf("winner MeanLogProb=%g, want < broken-Go candidate %g", res.Winner.MeanLogProb, highest.MeanLogProb)
			}
			if !brokenPythonHigherLogProb {
				t.Fatalf("no broken Python candidate with MeanLogProb > winner %g", res.Winner.MeanLogProb)
			}
			if !brokenGoHigherLogProb {
				t.Fatalf("no broken Go candidate with MeanLogProb > winner %g", res.Winner.MeanLogProb)
			}
		})
	}

	// HTTP acceptance: /v1/reason always runs TTC, and /v1/chat/completions
	// runs TTC when best_of > 1 (see handleRecurrentMoECompletionWithProfile
	// routing). Both handlers in serve_recurrent_moe_ttc.go copy the
	// lower-cased verifier string into RecurrentMoETTCOptions without an
	// allowlist, and GenerateTTC accepts "syntax"/"majority_syntax", so
	// neither endpoint may reject those verifier names as unsupported.
	// The fake tokenizer only emits letter tokens, which the syntax
	// verifier rejects as an undetected language; a 200 response whose
	// stats carry the requested verifier and whose winner was actually
	// syntax-checked (custom_status != not_run) proves acceptance.
	t.Run("http_accepts_syntax_verifiers", func(t *testing.T) {
		fb := &fakeTTCBatchBackend{maxBatch: 8}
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

		post := func(path string, payload map[string]any, wantVerifier RecurrentMoETTCVerifier) {
			t.Helper()
			raw, err := json.Marshal(payload)
			if err != nil {
				t.Fatalf("marshal %s request: %v", path, err)
			}
			resp, err := http.Post(ts.URL+path, "application/json", bytes.NewReader(raw))
			if err != nil {
				t.Fatalf("POST %s verifier=%s: %v", path, wantVerifier, err)
			}
			defer resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("POST %s verifier=%s status=%d, want 200 (verifier must be accepted)", path, wantVerifier, resp.StatusCode)
			}
			var out struct {
				TTC struct {
					Winner RecurrentMoETTCCandidate `json:"winner"`
					Stats  RecurrentMoETTCStats     `json:"stats"`
				} `json:"ttc"`
			}
			if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
				t.Fatalf("decode POST %s response: %v", path, err)
			}
			if out.TTC.Stats.Verifier != wantVerifier {
				t.Fatalf("POST %s stats.verifier=%q, want %q", path, out.TTC.Stats.Verifier, wantVerifier)
			}
			if out.TTC.Winner.Text == "" {
				t.Fatalf("POST %s verifier=%s returned empty winner text", path, wantVerifier)
			}
			if out.TTC.Winner.CustomStatus == RecurrentMoETTCVerifyNotRun {
				t.Fatalf("POST %s verifier=%s winner was not syntax-checked: %+v", path, wantVerifier, out.TTC.Winner)
			}
		}
		for _, ver := range []RecurrentMoETTCVerifier{RecurrentMoETTCVerifySyntax, RecurrentMoETTCVerifyMajoritySyntax} {
			post("/v1/reason", map[string]any{
				"model": "recurrentMoE", "prompt": "ab", "mode": "best_of_n",
				"verifier": string(ver), "samples": 4, "max_tokens": 4,
				"temperature": 0.8, "seed": 42,
			}, ver)
			post("/v1/chat/completions", map[string]any{
				"model": "recurrentMoE",
				"messages": []map[string]string{
					{"role": "user", "content": "ab"},
				},
				"max_tokens": 4, "temperature": 0.8, "seed": 42,
				"best_of": 4, "verifier": string(ver),
			}, ver)
		}
		if fb.openSessions != 0 {
			t.Fatalf("HTTP syntax verifier leaked sessions: openSessions=%d, want 0", fb.openSessions)
		}
	})
}
