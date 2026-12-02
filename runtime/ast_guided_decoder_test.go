package eosruntime

import (
	"strings"
	"testing"
	"time"
)

func TestASTGuidedDecoder_GoFIMStopsAtBalancedBrace(t *testing.T) {
	prefix := "package main\n\nfunc add(a, b int) int {\n"
	suffix := "\n\nfunc main() {\n\t_ = add(1, 2)\n}\n"

	hook, err := NewASTGuidedDecoder(ASTGuidedDecoderConfig{
		Language: "go",
		Prefix:   prefix,
		Suffix:   suffix,
	})
	if err != nil {
		t.Fatalf("NewASTGuidedDecoder(go): %v", err)
	}
	defer hook.Close()

	chunks := []string{
		"\treturn ",
		"a + ",
		"b\n",
		"}",
		"\nfunc extra() {}",
	}

	var generated string
	var tokens []int32
	stoppedAt := -1
	var finalDecision ASTDecodeDecision

	for i, chunk := range chunks {
		generated += chunk
		tokens = append(tokens, int32(i+1))
		dec := hook.Observe(tokens, generated)
		finalDecision = dec
		if i < 3 && dec.Stop {
			t.Fatalf("stopped prematurely at step %d (%q): %+v", i, generated, dec)
		}
		if i == 1 && dec.SyntaxValid {
			t.Fatalf("expected syntax error on incomplete expression %q", generated)
		}
		if dec.Stop {
			stoppedAt = i
			break
		}
	}

	if stoppedAt != 3 {
		t.Fatalf("stoppedAt = %d, want 3 (closing brace); last=%+v", stoppedAt, finalDecision)
	}
	if !finalDecision.SyntaxValid || finalDecision.ErrorCount != 0 || finalDecision.Score != 1.0 {
		t.Fatalf("expected clean syntax decision on stop, got %+v", finalDecision)
	}
	if finalDecision.Reason != "ast_block_complete" {
		t.Fatalf("stop reason = %q, want ast_block_complete", finalDecision.Reason)
	}
}

func TestASTGuidedDecoder_PythonFIMStopsAtCleanBlockCompletion(t *testing.T) {
	prefix := "def compute(a: int, b: int) -> int:\n"
	suffix := "\n\ndef main() -> int:\n    return compute(1, 2)\n"

	hook, err := NewASTGuidedDecoder(ASTGuidedDecoderConfig{
		Language: "python",
		Prefix:   prefix,
		Suffix:   suffix,
	})
	if err != nil {
		t.Fatalf("NewASTGuidedDecoder(python): %v", err)
	}
	defer hook.Close()

	chunks := []string{
		"    total = a + ",
		"b\n",
		"    return total\n",
		"    extra_dead_code = 1\n",
	}

	var generated string
	var tokens []int32
	stoppedAt := -1
	var finalDecision ASTDecodeDecision

	for i, chunk := range chunks {
		generated += chunk
		tokens = append(tokens, int32(i+1))
		dec := hook.Observe(tokens, generated)
		finalDecision = dec
		if i == 0 {
			if dec.SyntaxValid || dec.ErrorCount == 0 || dec.Score >= 1.0 {
				t.Fatalf("expected syntax error for incomplete Python %q, got %+v", generated, dec)
			}
			if dec.Stop {
				t.Fatalf("unexpected stop on broken Python %q", generated)
			}
		}
		if dec.Stop {
			stoppedAt = i
			break
		}
	}

	if stoppedAt < 1 || stoppedAt > 2 {
		t.Fatalf("stoppedAt = %d, want 1 or 2 after complete Python statement; last=%+v", stoppedAt, finalDecision)
	}
	if !finalDecision.SyntaxValid || finalDecision.ErrorCount != 0 || finalDecision.Score != 1.0 {
		t.Fatalf("expected clean Python syntax on stop, got %+v", finalDecision)
	}
}

func TestASTGuidedDecoder_FlagsBrokenSyntaxAndScores(t *testing.T) {
	cases := []struct {
		name     string
		language string
		filename string
		prefix   string
		broken   string
		suffix   string
	}{
		{
			name:     "broken_go",
			language: "go",
			prefix:   "package main\n\nfunc broken(",
			broken:   " { return ???",
			suffix:   "",
		},
		{
			name:     "broken_python",
			filename: "module.py",
			prefix:   "def broken(",
			broken:   ":\n    return @@@",
			suffix:   "",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			hook, err := NewASTGuidedDecoder(ASTGuidedDecoderConfig{
				Language: tc.language,
				Filename: tc.filename,
				Prefix:   tc.prefix,
				Suffix:   tc.suffix,
			})
			if err != nil {
				t.Fatalf("NewASTGuidedDecoder: %v", err)
			}
			defer hook.Close()

			dec := hook.Observe([]int32{1, 2}, tc.broken)
			if dec.Stop {
				t.Fatalf("must not trigger Stop on broken syntax: %+v", dec)
			}
			if dec.SyntaxValid {
				t.Fatalf("expected SyntaxValid=false on broken syntax")
			}
			if dec.ErrorCount == 0 || len(dec.Diagnostics) == 0 {
				t.Fatalf("expected diagnostics on broken syntax, got %+v", dec)
			}
			if dec.Score >= 1.0 {
				t.Fatalf("expected Score < 1.0 on broken syntax, got %v", dec.Score)
			}
		})
	}
}

func TestASTGuidedDecoder_IntegrationWithDecoderModelGenerate(t *testing.T) {
	rawTok := buildTestByteLevelTokenizerJSON(t, false)
	tok, err := LoadHFBPETokenizerFromBytes(rawTok)
	if err != nil {
		t.Fatalf("LoadHFBPETokenizerFromBytes: %v", err)
	}

	closeBraceID, ok := tok.TokenID("}")
	if !ok {
		t.Fatalf("expected '}' token in test vocab")
	}

	cfg := DecoderConfig{
		ModelType:             "qwen2",
		VocabSize:             tok.VocabSize(),
		HiddenSize:            32,
		IntermediateSize:      64,
		NumHiddenLayers:       1,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               8,
		MaxPositionEmbeddings: 64,
		UseQKVBiases:          true,
	}
	model := buildSyntheticDecoderModel(t, cfg, 111, WeightFormatF32)
	model.Tokenizer = tok

	// Bias LMHead row for '}' strongly positive so greedy decode emits '}' at step 1,
	// completing the Go function block opened in Prefix.
	for c := 0; c < model.LMHead.Cols; c++ {
		model.LMHead.F32[int(closeBraceID)*model.LMHead.Cols+c] = 100.0
	}
	// Make norm weights positive so hidden dot with positive LMHead row is large.
	for i := range model.Norm {
		model.Norm[i] = 1.0
	}
	// Ensure EmbedTokens -> residual stays positive or override last token's LMHead bias via positive hidden:
	// Even simpler: set row `return` hidden projection? Actually check: if `xNorm` could be negative,
	// set all entries of EmbedTokens positive and layer weights small so residual dominates positively!
	for i := range model.EmbedTokens.F32 {
		model.EmbedTokens.F32[i] = 1.0
	}

	prefix := "package main\n\nfunc f() int {\n\treturn 1\n"
	hook, err := NewASTGuidedDecoder(ASTGuidedDecoderConfig{
		Language: "go",
		Prefix:   prefix,
		Suffix:   "",
	})
	if err != nil {
		t.Fatalf("NewASTGuidedDecoder: %v", err)
	}
	defer hook.Close()

	promptIDs := tok.Encode(prefix)
	res, err := model.Generate(promptIDs, GenerateOptions{
		MaxNewTokens: 8,
		Temperature:  0,
		Tokenizer:    tok,
		ASTHook:      hook,
	})
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if res.StopReason != "ast_block_complete" {
		t.Fatalf("StopReason = %q, want ast_block_complete (generated=%q)", res.StopReason, res.GeneratedText)
	}
	if res.GeneratedText != "}" {
		t.Fatalf("GeneratedText = %q, want \"}\"", res.GeneratedText)
	}
	if res.ASTDecision == nil || !res.ASTDecision.SyntaxValid {
		t.Fatalf("expected valid ASTDecision, got %+v", res.ASTDecision)
	}
}

func TestASTGuidedDecoder_ScoreCandidatesGoAndPython(t *testing.T) {
	t.Run("go_fim_candidates", func(t *testing.T) {
		prefix := "package main\n\nfunc add(a, b int) int {\n"
		suffix := "\n}\n"
		hook, err := NewASTGuidedDecoder(ASTGuidedDecoderConfig{
			Language: "go",
			Prefix:   prefix,
			Suffix:   suffix,
		})
		if err != nil {
			t.Fatalf("NewASTGuidedDecoder(go): %v", err)
		}
		defer hook.Close()

		// Advance one incremental step first so d.prevTree is active.
		initDec := hook.Observe([]int32{1}, "\treturn ")
		prevDecBefore := hook.LastDecision()
		prevGenBefore := hook.prevGenerated

		cands := []string{
			"\treturn a + b", // valid complete syntax -> 1.0
			"\treturn a + ",  // partial incomplete expression -> (0, 1)
			"\treturn ???",   // broken syntax -> -1.0
			"\treturn )",     // broken syntax -> -1.0
		}
		scores := hook.ScoreCandidates("\treturn ", cands)
		if len(scores) != len(cands) {
			t.Fatalf("scores len = %d, want %d", len(scores), len(cands))
		}
		if scores[0] != 1.0 {
			t.Fatalf("expected valid candidate score = 1.0, got %v (scores=%v)", scores[0], scores)
		}
		if scores[1] <= 0.0 || scores[1] >= 1.0 {
			t.Fatalf("expected partial expression smooth decay in (0, 1), got %v (scores=%v)", scores[1], scores)
		}
		if scores[2] >= 0.0 {
			t.Fatalf("expected broken syntax '???' score < 0, got %v (scores=%v)", scores[2], scores)
		}
		if scores[3] >= 0.0 {
			t.Fatalf("expected broken syntax ')' score < 0, got %v (scores=%v)", scores[3], scores)
		}

		// Ensure ScoreCandidates did not mutate d.lastDecision or d.prevGenerated or corrupt d.prevTree.
		if hook.prevGenerated != prevGenBefore || hook.LastDecision().Score != prevDecBefore.Score || hook.LastDecision().ErrorCount != initDec.ErrorCount {
			t.Fatalf("ScoreCandidates mutated decoder state")
		}
		afterDec := hook.Observe([]int32{1, 2}, "\treturn a + b")
		if !afterDec.SyntaxValid || afterDec.ErrorCount != 0 || afterDec.Score != 1.0 {
			t.Fatalf("expected clean Observe after ScoreCandidates, got %+v", afterDec)
		}
	})

	t.Run("python_candidates", func(t *testing.T) {
		prefix := "def mul(a: int, b: int) -> int:\n"
		suffix := "\n\ndef ok() -> int:\n    return 1\n"
		hook, err := NewASTGuidedDecoder(ASTGuidedDecoderConfig{
			Language: "python",
			Prefix:   prefix,
			Suffix:   suffix,
		})
		if err != nil {
			t.Fatalf("NewASTGuidedDecoder(python): %v", err)
		}
		defer hook.Close()

		cands := []string{
			"    return a * b", // valid
			"    return a * ",  // partial incomplete expression
			"    return @@@",   // broken syntax
			"    return (",     // unclosed paren partial
		}
		scores := hook.ScoreCandidates("", cands)
		if scores[0] != 1.0 {
			t.Fatalf("expected valid Python candidate score = 1.0, got %v (scores=%v)", scores[0], scores)
		}
		if scores[1] <= 0.0 || scores[1] >= 1.0 {
			t.Fatalf("expected partial Python expression score in (0, 1), got %v (scores=%v)", scores[1], scores)
		}
		if scores[2] >= 0.0 {
			t.Fatalf("expected broken Python '@@@' score < 0, got %v (scores=%v)", scores[2], scores)
		}
		if scores[3] <= 0.0 || scores[3] >= 1.0 {
			t.Fatalf("expected unclosed '(' Python partial score in (0, 1), got %v (scores=%v)", scores[3], scores)
		}
	})

	t.Run("reduces_prefix_errors_scores_one", func(t *testing.T) {
		prefix := "package main\n\nfunc f() int {\n\treturn 1\n"
		hook, err := NewASTGuidedDecoder(ASTGuidedDecoderConfig{
			Language: "go",
			Prefix:   prefix,
			Suffix:   "",
		})
		if err != nil {
			t.Fatalf("NewASTGuidedDecoder: %v", err)
		}
		defer hook.Close()
		if hook.prefixErrors == 0 {
			t.Fatalf("expected non-zero prefixErrors for unclosed Go func")
		}

		scores := hook.ScoreCandidates("", []string{"}", "\t???"})
		if scores[0] != 1.0 {
			t.Fatalf("expected closing brace candidate to score 1.0, got %v", scores[0])
		}
		if scores[1] >= 0.0 {
			t.Fatalf("expected broken candidate to score < 0, got %v", scores[1])
		}
	})
}

func TestASTGuidedDecoder_LargeFileWindowedLookaheadSpeed(t *testing.T) {
	filler := strings.Repeat("func helperPadding(x int) int {\n\treturn x + 1\n}\n\n", 400)
	prefix := "package main\n\n" + filler + "func targetFunc(a, b int) int {\n"
	suffix := "\n\n" + filler
	if len(prefix)+len(suffix) < 25000 {
		t.Fatalf("expected >= 25KB fixture, got %d bytes", len(prefix)+len(suffix))
	}

	hook, err := NewASTGuidedDecoder(ASTGuidedDecoderConfig{
		Language: "go",
		Prefix:   prefix,
		Suffix:   suffix,
	})
	if err != nil {
		t.Fatalf("NewASTGuidedDecoder(go): %v", err)
	}
	defer hook.Close()

	start := time.Now()
	scores := hook.ScoreCandidates("\treturn a + b", []string{"\n}", " + c", "\t???", " ("})
	elapsed := time.Since(start)
	if len(scores) != 4 {
		t.Fatalf("expected 4 scores, got %d", len(scores))
	}
	if scores[0] <= scores[2] {
		t.Fatalf("expected valid completion score (%v) > syntax-error score (%v)", scores[0], scores[2])
	}
	if !hook.specWindowed || len(hook.specPrefix) > 2560 || len(hook.specSuffix) > 1024 {
		t.Fatalf("expected active speculative window (windowed=%v prefix=%d suffix=%d)", hook.specWindowed, len(hook.specPrefix), len(hook.specSuffix))
	}
	coldElapsed := elapsed
	start = time.Now()
	scores = hook.ScoreCandidates("\treturn a + b", []string{"\n}", " + c", "\t???", " ("})
	elapsed = time.Since(start)
	t.Logf("windowed ScoreCandidates cold=%v steady=%v prefix=%d suffix=%d scores=%v", coldElapsed, elapsed, len(hook.specPrefix), len(hook.specSuffix), scores)
	if elapsed > 750*time.Millisecond {
		t.Fatalf("expected steady-state windowed ScoreCandidates < 750ms on >30KB Go file, took %v", elapsed)
	}
}
