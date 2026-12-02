package eosruntime

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func buildDelegateTestModelAndNeedle(t *testing.T, biasToken string) (*PretrainedLMPackage, *NeedleIndex, *mockNeedleEmbedder, string) {
	t.Helper()
	lmPkg := loadSyntheticTestLMPackage(t, "eos/needle-delegate-tiny")
	tok := lmPkg.Tokenizer
	model := lmPkg.Model

	// Make target token strongly favored by LMHead regardless of hidden state.
	targetID, ok := tok.TokenID(biasToken)
	if !ok {
		ids := tok.Encode(biasToken)
		if len(ids) == 0 {
			t.Fatalf("failed to resolve token for %q", biasToken)
		}
		targetID = ids[0]
	}
	if model.LMHead != nil && len(model.LMHead.F32) > 0 {
		cols := model.LMHead.Cols
		for c := 0; c < cols; c++ {
			model.LMHead.F32[int(targetID)*cols+c] = 100.0
		}
		for i := range model.Norm {
			model.Norm[i] = 1.0
		}
		if len(model.EmbedTokens.F32) > 0 {
			for i := range model.EmbedTokens.F32 {
				model.EmbedTokens.F32[i] = 1.0
			}
		}
	}

	// Mint two small geometry-compatible .needle files on disk so NeedleToDecoderLoRA + LRU cache are exercised.
	cfg := model.Config
	rank := 4
	hidden := cfg.HiddenSize
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	zeros := func(n int) []float32 { return make([]float32, n) }

	needleDir := t.TempDir()
	makeNeedle := func(id, desc, lang string, tags []string) (string, NeedleSpec) {
		spec := NeedleSpec{
			ID:               id,
			Name:             id,
			Description:      desc,
			Category:         "bugfix",
			Languages:        []string{lang},
			Tags:             tags,
			BaseModel:        "eos-needle-tiny",
			BaseGeometryHash: DecoderConfigGeometryHash(cfg),
			Rank:             rank,
			Alpha:            8,
			Targets:          []string{"q_proj"},
			Verifier: NeedleVerifierSpec{
				VerifyAST: true,
			},
		}
		weights := map[string][]float32{
			"layer.0.q_proj.lora_A": zeros(rank * hidden),
			"layer.0.q_proj.lora_B": zeros(qDim * rank),
		}
		pkg, err := QuantizeNeedleFromF32(spec, weights, WeightFormatQ8, 16)
		if err != nil {
			t.Fatalf("QuantizeNeedleFromF32(%s): %v", id, err)
		}
		p := filepath.Join(needleDir, id+".needle")
		if err := SaveNeedleFile(p, pkg); err != nil {
			t.Fatalf("SaveNeedleFile(%s): %v", id, err)
		}
		return p, pkg.Spec
	}

	makeNeedle("go-close-brace", "close Go function block cleanly with brace", "go", []string{"go", "brace", "function"})
	makeNeedle("py-indent-fix", "fix Python function return indentation", "python", []string{"python", "indent"})

	emb := &mockNeedleEmbedder{
		dim:     4,
		spaceID: "mock-delegate-v1",
		fn: func(_ string, text string) []float32 {
			low := strings.ToLower(text)
			if strings.Contains(low, "python") || strings.Contains(low, "indent") {
				return []float32{0.1, 0.9, 0.0, 0.0}
			}
			return []float32{0.9, 0.1, 0.0, 0.0}
		},
	}

	idx, err := BuildNeedleIndex(context.Background(), []string{needleDir}, emb)
	if err != nil {
		t.Fatalf("BuildNeedleIndex: %v", err)
	}
	return lmPkg, idx, emb, needleDir
}

func TestDelegateEngine_RoutesVerifiesAndEscalates(t *testing.T) {
	ctx := context.Background()

	// 1. Passing AST-valid Go completion case with repo context + LRU eviction + shell verifier.
	lmPkg, idx, emb, _ := buildDelegateTestModelAndNeedle(t, "}")
	defer lmPkg.Model.Close()

	repoDir := t.TempDir()
	goFile := filepath.Join(repoDir, "calc.go")
	if err := os.WriteFile(goFile, []byte("package main\n\nfunc add(a, b int) int {\n\treturn a + b\n}\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	eng, err := NewDelegateEngine(DelegateEngineConfig{
		Model:           lmPkg.Model,
		Tokenizer:       lmPkg.Tokenizer,
		Registry:        idx,
		Embedder:        emb,
		MaxCacheNeedles: 1, // exercise LRU eviction across 2 needles
	})
	if err != nil {
		t.Fatalf("NewDelegateEngine: %v", err)
	}
	defer eng.Close()

	resp, err := eng.Delegate(ctx, DelegateRequest{
		Task:          "close Go function block cleanly with brace",
		Language:      "go",
		FilePath:      goFile,
		RepoRoot:      repoDir,
		Prefix:        "package main\n\nfunc answer() int {\n\treturn 42\n",
		Suffix:        "\n",
		Candidates:    2,
		MaxNewTokens:  4,
		ASTLookaheadK: 4,
		VerifyCommand: "test -f {file}",
	})
	if err != nil {
		t.Fatalf("Delegate(verified case): %v", err)
	}
	if resp.Status != "verified" {
		t.Fatalf("Status = %q, want verified (reason=%q diags=%+v patch=%q)", resp.Status, resp.Reason, resp.Diagnostics, resp.Patch)
	}
	if !resp.ASTValid || !resp.VerifierPassed {
		t.Fatalf("expected ASTValid=true and VerifierPassed=true, got %+v", resp)
	}
	if resp.CandidateIndex != 0 || resp.CandidatesTried != 1 {
		t.Fatalf("unexpected candidate indices: %+v", resp)
	}
	if len(resp.SelectedNeedles) == 0 || resp.SelectedNeedles[0].Entry.Spec.ID != "go-close-brace" {
		t.Fatalf("expected routed needle go-close-brace, got %+v", resp.SelectedNeedles)
	}
	if active := lmPkg.Model.ActiveLoRA(); len(active) != 0 {
		t.Fatalf("expected ClearLoRA after Delegate, got %d active adapters", len(active))
	}

	// Exercise second needle to verify LRU cache cap=1 evicts cleanly.
	_, err = eng.Delegate(ctx, DelegateRequest{
		Task:          "fix Python function return indentation",
		Language:      "python",
		NeedleIDs:     []string{"py-indent-fix"},
		Prefix:        "def ok():\n    return 1\n",
		Candidates:    1,
		MaxNewTokens:  2,
		RequireVerify: func() *bool { b := false; return &b }(),
	})
	if err != nil {
		t.Fatalf("Delegate(LRU second needle): %v", err)
	}
	eng.cacheMu.Lock()
	cacheLen := len(eng.cache)
	eng.cacheMu.Unlock()
	if cacheLen > 1 {
		t.Fatalf("LRU cache len = %d, want <= 1", cacheLen)
	}

	// Failing shell verifier must escalate even if AST passes.
	failCmdResp, err := eng.Delegate(ctx, DelegateRequest{
		Task:          "close Go function block cleanly with brace",
		Language:      "go",
		Prefix:        "package main\n\nfunc answer() int {\n\treturn 42\n",
		Suffix:        "\n",
		Candidates:    1,
		MaxNewTokens:  4,
		VerifyCommand: "echo bad-check && exit 2",
	})
	if err != nil {
		t.Fatalf("Delegate(failing verifier): %v", err)
	}
	if failCmdResp.Status != "escalate" || failCmdResp.VerifierPassed {
		t.Fatalf("expected escalate when shell verifier fails, got %+v", failCmdResp)
	}
	if !strings.Contains(failCmdResp.VerifierOutput, "bad-check") {
		t.Fatalf("expected VerifierOutput to contain command output, got %q", failCmdResp.VerifierOutput)
	}

	// 2. Intentionally unfixable AST error case must escalate with diagnostics.
	badPkg, badIdx, badEmb, _ := buildDelegateTestModelAndNeedle(t, "func")
	defer badPkg.Model.Close()

	badEng, err := NewDelegateEngine(DelegateEngineConfig{
		Model:     badPkg.Model,
		Tokenizer: badPkg.Tokenizer,
		Registry:  badIdx,
		Embedder:  badEmb,
	})
	if err != nil {
		t.Fatalf("NewDelegateEngine(bad): %v", err)
	}
	defer badEng.Close()

	escResp, err := badEng.Delegate(ctx, DelegateRequest{
		Task:          "broken go signature",
		Language:      "go",
		Prefix:        "package main\n\nfunc broken(( {\n",
		Suffix:        "",
		Candidates:    2,
		MaxNewTokens:  4,
		ASTLookaheadK: 2,
	})
	if err != nil {
		t.Fatalf("Delegate(escalate case): %v", err)
	}
	if escResp.Status != "escalate" {
		t.Fatalf("Status = %q, want escalate", escResp.Status)
	}
	if escResp.ASTValid || escResp.VerifierPassed {
		t.Fatalf("expected ASTValid=false and VerifierPassed=false, got %+v", escResp)
	}
	if escResp.CandidatesTried != 2 {
		t.Fatalf("CandidatesTried = %d, want 2", escResp.CandidatesTried)
	}
	if escResp.Reason == "" || len(escResp.Diagnostics) == 0 {
		t.Fatalf("expected non-empty Reason and Diagnostics on escalation, got %+v", escResp)
	}
}

func TestMCPServer_InitializeListAndCallTools(t *testing.T) {
	ctx := context.Background()
	lmPkg, idx, emb, _ := buildDelegateTestModelAndNeedle(t, "}")
	defer lmPkg.Model.Close()

	eng, err := NewDelegateEngine(DelegateEngineConfig{
		Model:     lmPkg.Model,
		Tokenizer: lmPkg.Tokenizer,
		Registry:  idx,
		Embedder:  emb,
	})
	if err != nil {
		t.Fatalf("NewDelegateEngine: %v", err)
	}
	defer eng.Close()

	srv := NewMCPServer(MCPServerConfig{
		Delegate:     eng,
		NeedleOutDir: t.TempDir(),
	})

	requests := []string{
		`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"0.1"}}}`,
		`{"jsonrpc":"2.0","method":"notifications/initialized"}`,
		`{"jsonrpc":"2.0","id":2,"method":"ping"}`,
		`{"jsonrpc":"2.0","id":3,"method":"tools/list"}`,
		`{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"eos_list_needles","arguments":{"language":"go"}}}`,
		`{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"eos_route_needles","arguments":{"task":"close Go function block cleanly with brace","language":"go","top_k":2}}}`,
		`{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"eos_delegate_edit","arguments":{"task":"close Go function block cleanly with brace","language":"go","prefix":"package main\n\nfunc f() int {\n\treturn 7\n","suffix":"\n","candidates":2,"max_tokens":4}}}`,
	}

	in := bytes.NewBufferString(strings.Join(requests, "\n") + "\n")
	var out bytes.Buffer
	if err := srv.Serve(ctx, in, &out); err != nil {
		t.Fatalf("MCPServer.Serve: %v", err)
	}

	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	// 6 responses (notification has no response).
	if len(lines) != 6 {
		t.Fatalf("response line count = %d, want 6; raw:\n%s", len(lines), out.String())
	}

	parseResp := func(line string) jsonRPCResponse {
		var r jsonRPCResponse
		if err := json.Unmarshal([]byte(line), &r); err != nil {
			t.Fatalf("unmarshal response %q: %v", line, err)
		}
		if r.Error != nil {
			t.Fatalf("unexpected JSON-RPC error in %q: %+v", line, r.Error)
		}
		return r
	}

	// id=1 initialize
	initResp := parseResp(lines[0])
	initBytes, _ := json.Marshal(initResp.Result)
	var initResult struct {
		ProtocolVersion string `json:"protocolVersion"`
		ServerInfo      struct {
			Name    string `json:"name"`
			Version string `json:"version"`
		} `json:"serverInfo"`
	}
	if err := json.Unmarshal(initBytes, &initResult); err != nil {
		t.Fatal(err)
	}
	if initResult.ProtocolVersion != "2024-11-05" || initResult.ServerInfo.Name != "eos-needle-foundry" {
		t.Fatalf("unexpected initialize result: %+v", initResult)
	}

	// id=2 ping
	_ = parseResp(lines[1])

	// id=3 tools/list
	listResp := parseResp(lines[2])
	listBytes, _ := json.Marshal(listResp.Result)
	var toolsList struct {
		Tools []mcpToolDef `json:"tools"`
	}
	if err := json.Unmarshal(listBytes, &toolsList); err != nil {
		t.Fatal(err)
	}
	if len(toolsList.Tools) != 4 {
		t.Fatalf("tools count = %d, want 4", len(toolsList.Tools))
	}

	// id=4 eos_list_needles
	listNeedlesResp := parseResp(lines[3])
	lnBytes, _ := json.Marshal(listNeedlesResp.Result)
	var lnCall mcpToolCallResult
	if err := json.Unmarshal(lnBytes, &lnCall); err != nil || lnCall.IsError || len(lnCall.Content) == 0 {
		t.Fatalf("unexpected eos_list_needles result: %s", string(lnBytes))
	}
	var lnPayload struct {
		Count int `json:"count"`
	}
	if err := json.Unmarshal([]byte(lnCall.Content[0].Text), &lnPayload); err != nil {
		t.Fatal(err)
	}
	if lnPayload.Count != 1 {
		t.Fatalf("filtered go needles count = %d, want 1", lnPayload.Count)
	}

	// id=5 eos_route_needles
	routeResp := parseResp(lines[4])
	rtBytes, _ := json.Marshal(routeResp.Result)
	var rtCall mcpToolCallResult
	if err := json.Unmarshal(rtBytes, &rtCall); err != nil || rtCall.IsError || len(rtCall.Content) == 0 {
		t.Fatalf("unexpected eos_route_needles result: %s", string(rtBytes))
	}
	var rtPayload struct {
		Count   int            `json:"count"`
		Matches []RoutedNeedle `json:"matches"`
	}
	if err := json.Unmarshal([]byte(rtCall.Content[0].Text), &rtPayload); err != nil {
		t.Fatal(err)
	}
	if rtPayload.Count == 0 || rtPayload.Matches[0].Entry.Spec.ID != "go-close-brace" {
		t.Fatalf("unexpected eos_route_needles payload: %+v", rtPayload)
	}

	// id=6 eos_delegate_edit
	delResp := parseResp(lines[5])
	dlBytes, _ := json.Marshal(delResp.Result)
	var dlCall mcpToolCallResult
	if err := json.Unmarshal(dlBytes, &dlCall); err != nil || dlCall.IsError || len(dlCall.Content) == 0 {
		t.Fatalf("unexpected eos_delegate_edit result: %s", string(dlBytes))
	}
	var delResult DelegateResponse
	if err := json.Unmarshal([]byte(dlCall.Content[0].Text), &delResult); err != nil {
		t.Fatal(err)
	}
	if delResult.Status != "verified" || !delResult.ASTValid || !delResult.VerifierPassed {
		t.Fatalf("unexpected eos_delegate_edit result: %+v", delResult)
	}
}

func TestEmbedServer_DelegateAndNeedlesHTTP(t *testing.T) {
	ctx := context.Background()
	lmPkg, idx, emb, _ := buildDelegateTestModelAndNeedle(t, "}")
	defer lmPkg.Model.Close()

	eng, err := NewDelegateEngine(DelegateEngineConfig{
		Model:     lmPkg.Model,
		Tokenizer: lmPkg.Tokenizer,
		Registry:  idx,
		Embedder:  emb,
	})
	if err != nil {
		t.Fatalf("NewDelegateEngine: %v", err)
	}
	defer eng.Close()

	srv, err := NewEmbedServer(ctx, EmbedServerConfig{
		Delegate: eng,
	})
	if err != nil {
		t.Fatalf("NewEmbedServer: %v", err)
	}
	defer srv.Close()

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	// GET /v1/needles
	resp, err := http.Get(ts.URL + "/v1/needles")
	if err != nil {
		t.Fatalf("GET /v1/needles: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/needles status = %d, want 200", resp.StatusCode)
	}
	var needlesOut struct {
		Count   int                `json:"count"`
		Entries []NeedleIndexEntry `json:"entries"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&needlesOut); err != nil {
		t.Fatalf("decode /v1/needles: %v", err)
	}
	if needlesOut.Count != 2 || len(needlesOut.Entries) != 2 {
		t.Fatalf("GET /v1/needles count=%d entries=%d, want 2", needlesOut.Count, len(needlesOut.Entries))
	}

	// POST /v1/delegate
	reqBody := `{"task":"close Go function block cleanly with brace","language":"go","prefix":"package main\n\nfunc g() int {\n\treturn 9\n","suffix":"\n","candidates":2,"max_new_tokens":4}`
	delHTTPResp, err := http.Post(ts.URL+"/v1/delegate", "application/json", strings.NewReader(reqBody))
	if err != nil {
		t.Fatalf("POST /v1/delegate: %v", err)
	}
	defer delHTTPResp.Body.Close()
	if delHTTPResp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/delegate status = %d, want 200", delHTTPResp.StatusCode)
	}
	var delOut DelegateResponse
	if err := json.NewDecoder(delHTTPResp.Body).Decode(&delOut); err != nil {
		t.Fatalf("decode /v1/delegate: %v", err)
	}
	if delOut.Status != "verified" || !delOut.ASTValid || !delOut.VerifierPassed {
		t.Fatalf("unexpected /v1/delegate response: %+v", delOut)
	}

	// Method checks
	badGet, err := http.Get(ts.URL + "/v1/delegate")
	if err != nil {
		t.Fatal(err)
	}
	badGet.Body.Close()
	if badGet.StatusCode != http.StatusMethodNotAllowed {
		t.Fatalf("GET /v1/delegate status = %d, want 405", badGet.StatusCode)
	}

	badPost, err := http.Post(ts.URL+"/v1/needles", "application/json", strings.NewReader("{}"))
	if err != nil {
		t.Fatal(err)
	}
	badPost.Body.Close()
	if badPost.StatusCode != http.StatusMethodNotAllowed {
		t.Fatalf("POST /v1/needles status = %d, want 405", badPost.StatusCode)
	}
}

func TestSurgicalPromptFormatDetectionAndVerificationGuards(t *testing.T) {
	_, chatTok, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		Texts:         []string{"func f() { return 1 }\n"},
		VocabSize:     300,
		MinFreq:       1,
		SpecialTokens: []string{"<|endoftext|>", "<|im_start|>", "<|im_end|>"},
		Workers:       1,
	})
	if err != nil {
		t.Fatalf("TrainByteBPETokenizer(chat): %v", err)
	}
	_, fimTok, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		Texts:         []string{"func f() { return 1 }\n"},
		VocabSize:     300,
		MinFreq:       1,
		SpecialTokens: DefaultCodeSpecialTokens(),
		Workers:       1,
	})
	if err != nil {
		t.Fatalf("TrainByteBPETokenizer(fim): %v", err)
	}

	if got := DetectSurgicalPromptFormat(chatTok, ""); got != "chatml" {
		t.Fatalf("DetectSurgicalPromptFormat(chatTok) = %q, want chatml", got)
	}
	if got := DetectSurgicalPromptFormat(fimTok, ""); got != "fim" {
		t.Fatalf("DetectSurgicalPromptFormat(fimTok) = %q, want fim", got)
	}

	chatPrompt := FormatSurgicalPrompt(chatTok, "", "wrap error", "go", "", "if err != nil {\n", "", "}\n")
	if !strings.Contains(chatPrompt, "<|im_start|>assistant\n") || strings.Contains(chatPrompt, "<|fim_middle|>") {
		t.Fatalf("unexpected ChatML prompt:\n%s", chatPrompt)
	}
	fimPrompt := FormatSurgicalPrompt(fimTok, "", "wrap error", "go", "", "if err != nil {\n", "", "}\n")
	if !strings.HasPrefix(fimPrompt, "<|needle_spec|>wrap error") || !strings.HasSuffix(fimPrompt, "<|fim_middle|>") {
		t.Fatalf("unexpected FIM prompt:\n%s", fimPrompt)
	}

	fenced := "```go\n\treturn nil, err\n```"
	if unwrapped := stripCodeFenceWrapper(fenced); unwrapped != "\treturn nil, err\n" {
		t.Fatalf("stripCodeFenceWrapper = %q, want inner block", unwrapped)
	}

	goEntry := resolveTreeSitterLanguage("go", "")
	valid, ok, _, reason := verifyCandidateAST(goEntry, "package p\nfunc f() {}\n", "   \n\t ", "", nil)
	if valid || ok || reason != "empty completion" {
		t.Fatalf("whitespace completion should fail with empty completion, got valid=%v ok=%v reason=%q", valid, ok, reason)
	}
}

func TestVerifyCandidateTreeSitterQueriesAndScope(t *testing.T) {
	goEntry := resolveTreeSitterLanguage("go", "")
	if goEntry == nil {
		t.Fatalf("missing Go tree-sitter grammar")
	}

	prefix := "package cache\nimport \"sync\"\ntype Store struct { mu sync.RWMutex; m map[string]string }\nfunc keepBefore() int { return 1 }\nfunc (s *Store) Get(k string) (string, bool) {\n"
	suffix := "\tv, ok := s.m[k]\n\treturn v, ok\n}\nfunc keepAfter() int { return 2 }\n"

	selected := []RoutedNeedle{{
		Entry: NeedleIndexEntry{
			Spec: NeedleSpec{
				ID: "go-rwmutex-safe",
				Verifier: NeedleVerifierSpec{
					RequiredQueries:  []string{`(defer_statement) @d`},
					ForbiddenQueries: []string{`(go_statement) @g`},
					PreserveSiblings: true,
				},
			},
		},
	}}

	// 1. Valid surgical patch passes RequiredQueries, ForbiddenQueries, and PreserveSiblings.
	goodPatch := "\ts.mu.RLock()\n\tdefer s.mu.RUnlock()\n"
	if ok, reason := verifyCandidateTreeSitterQueriesAndScope(goEntry, prefix, "", goodPatch, suffix, selected); !ok {
		t.Fatalf("expected valid patch to pass, got reason=%q", reason)
	}

	// 2. Comment spoofing RequiredQueries must FAIL.
	spoofPatch := "\ts.mu.RLock()\n\t// defer s.mu.RUnlock()\n"
	if ok, _ := verifyCandidateTreeSitterQueriesAndScope(goEntry, prefix, "", spoofPatch, suffix, selected); ok {
		t.Fatalf("expected comment-spoofed defer to fail RequiredQueries")
	}

	// 3. Comment containing forbidden syntax stays safe, while real go_statement FAILS.
	commentSafePatch := "\ts.mu.RLock()\n\tdefer s.mu.RUnlock()\n\t// go func(){}()\n"
	if ok, reason := verifyCandidateTreeSitterQueriesAndScope(goEntry, prefix, "", commentSafePatch, suffix, selected); !ok {
		t.Fatalf("expected comment with forbidden pattern to pass, got reason=%q", reason)
	}
	realGoPatch := "\ts.mu.RLock()\n\tdefer s.mu.RUnlock()\n\tgo func(){}()\n"
	if ok, _ := verifyCandidateTreeSitterQueriesAndScope(goEntry, prefix, "", realGoPatch, suffix, selected); ok {
		t.Fatalf("expected real go_statement inside patch to fail ForbiddenQueries")
	}

	// 4. Patch closing target function early and injecting/corrupting outside siblings must FAIL PreserveSiblings.
	scopeLeakPatch := "\ts.mu.RLock()\n\tdefer s.mu.RUnlock()\n}\nfunc injected() {}\nfunc extra() {\n"
	if ok, _ := verifyCandidateTreeSitterQueriesAndScope(goEntry, prefix, "", scopeLeakPatch, suffix, selected); ok {
		t.Fatalf("expected scope-leaking patch to fail PreserveSiblings")
	}
}

func TestRunCandidateShellVerifier_MaterializesIsolatedCandidate(t *testing.T) {
	ctx := context.Background()
	repoDir := t.TempDir()
	subDir := filepath.Join(repoDir, "pkg")
	if err := os.MkdirAll(subDir, 0o755); err != nil {
		t.Fatal(err)
	}
	helperFile := filepath.Join(repoDir, "helper.txt")
	if err := os.WriteFile(helperFile, []byte("sibling-ok\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	targetFile := filepath.Join(subDir, "calc.go")

	// Case 1: Original file on disk passes check, candidate breaks it -> verifier MUST fail and preserve disk file.
	origPass := "package pkg\nfunc Answer() int { return 42 }\n"
	if err := os.WriteFile(targetFile, []byte(origPass), 0o644); err != nil {
		t.Fatal(err)
	}
	passed, _, _ := runCandidateShellVerifier(ctx, DelegateRequest{
		FilePath:      "pkg/calc.go",
		RepoRoot:      repoDir,
		Prefix:        "package pkg\nfunc Answer() int { ",
		Suffix:        " }\n",
		VerifyCommand: "test -f helper.txt && grep -q 'return 42' {file}",
	}, "return 99", nil, 10)
	if passed {
		t.Fatalf("expected verifier to fail when candidate breaks check even though disk file passed")
	}
	diskBytes, err := os.ReadFile(targetFile)
	if err != nil || string(diskBytes) != origPass {
		t.Fatalf("disk file mutated or unreadable: %q err=%v", string(diskBytes), err)
	}

	// Case 2: Original file on disk fails check, candidate fixes it -> verifier MUST pass and preserve disk file.
	origFail := "package pkg\nfunc Answer() int { return 0 }\n"
	if err := os.WriteFile(targetFile, []byte(origFail), 0o644); err != nil {
		t.Fatal(err)
	}
	passed, out, reason := runCandidateShellVerifier(ctx, DelegateRequest{
		FilePath:      targetFile,
		RepoRoot:      repoDir,
		Prefix:        "package pkg\nfunc Answer() int { ",
		Suffix:        " }\n",
		VerifyCommand: "test -f helper.txt && grep -q 'return 42' {file} && test -n \"$EOS_CANDIDATE_FILE_SHA256\" && test -n \"$EOS_CANDIDATE_PATCH_SHA256\"",
	}, "return 42", nil, 10)
	if !passed {
		t.Fatalf("expected verifier to pass against materialized candidate fix (reason=%q out=%q)", reason, out)
	}
	diskBytes, err = os.ReadFile(targetFile)
	if err != nil || string(diskBytes) != origFail {
		t.Fatalf("disk file mutated or unreadable: %q err=%v", string(diskBytes), err)
	}
}
