package eosruntime

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
)

func buildTestByteLevelTokenizerJSON(t *testing.T, arrayMerges bool) []byte {
	t.Helper()
	b2u, _ := buildGPT2ByteToUnicode()

	vocab := make(map[string]int32, 300)
	nextID := int32(0)
	for b := 0; b < 256; b++ {
		vocab[string(b2u[b])] = nextID
		nextID++
	}

	// Add merged tokens corresponding to common code/prose subwords.
	mergePairs := [][2]string{
		{string(b2u['f']), string(b2u['u'])},
		{"fu", string(b2u['n'])},
		{"fun", string(b2u['c'])},
		{string(b2u[' ']), string(b2u['r'])},
		{"Ġr", string(b2u['e'])},
		{"Ġre", string(b2u['t'])},
		{"Ġret", string(b2u['u'])},
		{"Ġretu", string(b2u['r'])},
		{"Ġretur", string(b2u['n'])},
		{string(b2u['d']), string(b2u['e'])},
		{"de", string(b2u['f'])},
		{string(b2u[' ']), string(b2u[' '])},
		{"ĠĠ", "ĠĠ"}, // 4-space indent
		{string(b2u['a']), string(b2u['a'])},
	}

	var merges []any
	for _, pair := range mergePairs {
		merged := pair[0] + pair[1]
		if _, ok := vocab[merged]; !ok {
			vocab[merged] = nextID
			nextID++
		}
		if arrayMerges {
			merges = append(merges, []string{pair[0], pair[1]})
		} else {
			merges = append(merges, pair[0]+" "+pair[1])
		}
	}

	specials := []string{
		"<|endoftext|>",
		"<|im_end|>",
		"<|fim_prefix|>",
		"<|fim_middle|>",
		"<|fim_suffix|>",
		"<|repo_ctx|>",
	}
	added := make([]map[string]any, 0, len(specials))
	for _, sp := range specials {
		id := nextID
		nextID++
		added = append(added, map[string]any{
			"id":          id,
			"content":     sp,
			"single_word": false,
			"lstrip":      false,
			"rstrip":      false,
			"normalized":  false,
			"special":     true,
		})
	}

	payload := map[string]any{
		"version":      "1.0",
		"added_tokens": added,
		"model": map[string]any{
			"type":   "BPE",
			"vocab":  vocab,
			"merges": merges,
		},
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		t.Fatalf("marshal tokenizer.json: %v", err)
	}
	return raw
}

func TestHFBPE_ParsesBothMergeFormatsAndSpecialTokens(t *testing.T) {
	for _, arrayMerges := range []bool{false, true} {
		raw := buildTestByteLevelTokenizerJSON(t, arrayMerges)
		tok, err := LoadHFBPETokenizerFromBytes(raw)
		if err != nil {
			t.Fatalf("arrayMerges=%v: load failed: %v", arrayMerges, err)
		}

		fimPrefixID, ok := tok.TokenID("<|fim_prefix|>")
		if !ok {
			t.Fatalf("missing <|fim_prefix|> token ID")
		}
		eosID, ok := tok.EOSTokenID()
		if !ok {
			t.Fatalf("missing EOS token ID")
		}
		if eosID == fimPrefixID {
			t.Fatalf("expected distinct EOS and FIM prefix IDs")
		}

		ids := tok.Encode("<|fim_prefix|>func add(x int) int {\n\treturn x + 1\n}<|fim_suffix|><|fim_middle|><|endoftext|>")
		if len(ids) == 0 || ids[0] != fimPrefixID {
			t.Fatalf("expected leading <|fim_prefix|> id %d, got %v", fimPrefixID, ids)
		}
		if ids[len(ids)-1] != eosID {
			t.Fatalf("expected trailing EOS id %d, got %v", eosID, ids)
		}
		funcID, ok := tok.TokenID("func")
		if !ok {
			t.Fatalf("expected merged token 'func' in vocab")
		}
		if !slices.Contains(ids, funcID) {
			t.Fatalf("expected merged token 'func' (%d) in encoded ids %v", funcID, ids)
		}
	}
}

func TestHFBPE_RoundTripCodeWhitespaceUTF8AndFIM(t *testing.T) {
	raw := buildTestByteLevelTokenizerJSON(t, false)
	tok, err := LoadHFBPETokenizerFromBytes(raw)
	if err != nil {
		t.Fatalf("load tokenizer: %v", err)
	}

	samples := []struct {
		name string
		text string
	}{
		{
			name: "go_code_tabs_and_newlines",
			text: "package main\n\nfunc sum(xs []int) int {\n\ttotal := 0\n\tfor _, x := range xs {\n\t\ttotal += x\n\t}\n\treturn total\n}\n",
		},
		{
			name: "python_code_4space_indent_crlf",
			text: "def greet(name: str) -> str:\r\n    if not name:\r\n        return 'world'\r\n    return f\"hello {name}!\"\r\n",
		},
		{
			name: "utf8_multibyte_and_emojis",
			text: "// café 中文 🚀 日本語 — π≈3.14159\nconst msg = \"héllo 🌍\"\n",
		},
		{
			name: "fim_and_repo_ctx",
			text: "<|repo_ctx|>// file: math.go\n<|fim_prefix|>func mul(a, b int) int {\n    <|fim_suffix|>\n}<|fim_middle|>return a * b<|im_end|>",
		},
		{
			name: "repeated_run_and_contractions",
			text: "aaa bbb I'm we're don't 1234567890",
		},
	}

	for _, tc := range samples {
		t.Run(tc.name, func(t *testing.T) {
			ids := tok.Encode(tc.text)
			if len(ids) == 0 {
				t.Fatalf("expected non-empty token ids for %q", tc.name)
			}
			got := tok.Decode(ids)
			if got != tc.text {
				t.Fatalf("round-trip mismatch:\ngot:  %q\nwant: %q", got, tc.text)
			}
		})
	}

	// Verify skipSpecialTokens removes special tokens while preserving code.
	fim := "<|fim_prefix|>def f():\n    pass<|endoftext|>"
	ids := tok.Encode(fim)
	withoutSpecial := tok.DecodeWithOptions(ids, true)
	if withoutSpecial != "def f():\n    pass" {
		t.Fatalf("DecodeWithOptions(skipSpecial=true) = %q, want %q", withoutSpecial, "def f():\n    pass")
	}
}

func TestHFBPEEncodeLongRepeatedPieceAndConcurrency(t *testing.T) {
	tok, err := LoadHFBPETokenizerFromBytes(buildTestByteLevelTokenizerJSON(t, false))
	if err != nil {
		t.Fatal(err)
	}
	text := strings.Repeat("aaaaaaaaaaaaaaaa", 1000)
	want := tok.Encode(text)
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 10; j++ {
				if got := tok.Encode(text); !slices.Equal(got, want) {
					t.Errorf("concurrent encoding differs")
					return
				}
			}
		}()
	}
	wg.Wait()
}

func BenchmarkHFBPEEncode(b *testing.B) {
	tok, err := LoadHFBPETokenizerFromBytes(buildBenchmarkTokenizerJSON())
	if err != nil {
		b.Fatal(err)
	}
	text := strings.Repeat("func return aaa ", 256)
	b.SetBytes(int64(len(text)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = tok.Encode(text)
	}
}

func buildBenchmarkTokenizerJSON() []byte {
	// benchmark helper avoids requiring a testing.T instance
	b2u, _ := buildGPT2ByteToUnicode()
	vocab := make(map[string]int32, 256)
	for b := 0; b < 256; b++ {
		vocab[string(b2u[b])] = int32(b)
	}
	payload := map[string]any{"model": map[string]any{"type": "BPE", "vocab": vocab, "merges": []any{}}}
	raw, _ := json.Marshal(payload)
	return raw
}

func TestHFBPE_All256BytesRoundTrip(t *testing.T) {
	raw := buildTestByteLevelTokenizerJSON(t, true)
	tok, err := LoadHFBPETokenizerFromBytes(raw)
	if err != nil {
		t.Fatalf("load tokenizer: %v", err)
	}

	// Verify all valid UTF-8 runes across ASCII control chars, printable ASCII,
	// Latin-1, and 3/4-byte UTF-8 sequences round-trip cleanly.
	var allRunes []rune
	for r := rune(1); r <= 0x2FF; r++ {
		allRunes = append(allRunes, r)
	}
	allRunes = append(allRunes, '€', '中', '文', '🚀', '🧪')
	text := string(allRunes)

	ids := tok.Encode(text)
	decoded := tok.Decode(ids)
	if decoded != text {
		t.Fatalf("all-byte UTF-8 round-trip failed")
	}
}

func TestHFBPETokenizer_VocabMergesFallbackSpanishAndSpecialTokens(t *testing.T) {
	b2u, _ := buildGPT2ByteToUnicode()
	encodeBytes := func(s string) string {
		var out strings.Builder
		for i := 0; i < len(s); i++ {
			out.WriteRune(b2u[s[i]])
		}
		return out.String()
	}

	vocab := make(map[string]int32, 300)
	nextID := int32(0)
	for b := 0; b < 256; b++ {
		vocab[string(b2u[b])] = nextID
		nextID++
	}

	// Build competing merges to verify merges.txt rank order:
	// ("a", "b") has lower rank than ("b", "c"), so "abc" must merge as ("ab", "c").
	// Multi-byte UTF-8 characters like "é" (0xC3 0xA9) and "ñ" (0xC3 0xB1) merge
	// at the byte level first in GPT-2/Qwen2/Qwen3 byte-level BPE.
	mergePairs := [][2]string{
		{encodeBytes("a"), encodeBytes("b")},
		{encodeBytes("b"), encodeBytes("c")},
		{encodeBytes("l"), encodeBytes("o")},
		{encodeBytes("lo"), encodeBytes("c")},
		{encodeBytes("\xc3"), encodeBytes("\xa9")}, // "é"
		{encodeBytes("\xc3"), encodeBytes("\xb1")}, // "ñ"
		{encodeBytes("Q"), encodeBytes("u")},
		{encodeBytes("Qu"), encodeBytes("é")},
		{encodeBytes(" "), encodeBytes("s")},
		{encodeBytes(" s"), encodeBytes("e")},
		{encodeBytes(" se"), encodeBytes("ñ")},
		{encodeBytes(" señ"), encodeBytes("o")},
		{encodeBytes(" seño"), encodeBytes("r")},
	}
	var mergesLines []string
	mergesLines = append(mergesLines, "#version: 0.2")
	for _, pair := range mergePairs {
		merged := pair[0] + pair[1]
		if _, ok := vocab[merged]; !ok {
			vocab[merged] = nextID
			nextID++
		}
		mergesLines = append(mergesLines, pair[0]+" "+pair[1])
	}

	imStartID := int32(151644)
	imEndID := int32(151645)
	eosObjID := int32(151643)
	tokCfg := map[string]any{
		"added_tokens_decoder": map[string]any{
			"151643": map[string]any{
				"content":     "<|endoftext|>",
				"single_word": false,
				"lstrip":      false,
				"rstrip":      false,
				"normalized":  false,
				"special":     true,
			},
			"151644": map[string]any{
				"content":     "<|im_start|>",
				"single_word": false,
				"lstrip":      false,
				"rstrip":      false,
				"normalized":  false,
				"special":     true,
			},
			"151645": map[string]any{
				"content":     "<|im_end|>",
				"single_word": false,
				"lstrip":      false,
				"rstrip":      false,
				"normalized":  false,
				"special":     true,
			},
		},
		"bos_token": "<|im_start|>",
		"eos_token": map[string]any{"content": "<|im_end|>"},
	}

	vocabJSON, err := json.Marshal(vocab)
	if err != nil {
		t.Fatal(err)
	}
	mergesTxt := []byte(strings.Join(mergesLines, "\n") + "\n")
	tokCfgJSON, err := json.Marshal(tokCfg)
	if err != nil {
		t.Fatal(err)
	}

	// Test direct loader
	tok, err := LoadHFBPETokenizerFromVocabMerges(vocabJSON, mergesTxt, tokCfgJSON)
	if err != nil {
		t.Fatalf("LoadHFBPETokenizerFromVocabMerges failed: %v", err)
	}
	if got, ok := tok.EOSTokenID(); !ok || got != imEndID {
		t.Fatalf("EOSTokenID() = (%d, %v), want (%d, true)", got, ok, imEndID)
	}
	if got, ok := tok.BOSTokenID(); !ok || got != imStartID {
		t.Fatalf("BOSTokenID() = (%d, %v), want (%d, true)", got, ok, imStartID)
	}
	if got, ok := tok.TokenID("<|endoftext|>"); !ok || got != eosObjID {
		t.Fatalf("TokenID(<|endoftext|>) = (%d, %v), want (%d, true)", got, ok, eosObjID)
	}

	// Verify merge ranking: "abc" merges ("a","b") before ("b","c").
	abID := vocab[encodeBytes("ab")]
	bcID := vocab[encodeBytes("bc")]
	abcIDs := tok.Encode("abc")
	if !slices.Equal(abcIDs, []int32{abID, vocab[encodeBytes("c")]}) || slices.Contains(abcIDs, bcID) {
		t.Fatalf("merge ranking mismatch for \"abc\": got %v, want [%d %d]", abcIDs, abID, vocab[encodeBytes("c")])
	}

	// Verify Spanish accented text + chat template special tokens round-trip cleanly.
	spanish := "<|im_start|>assistant\n¡Qué locura, señor! ¿Estás listo?<|im_end|>\n"
	ids := tok.Encode(spanish)
	if len(ids) == 0 || ids[0] != imStartID {
		t.Fatalf("expected leading <|im_start|> (%d), got %v", imStartID, ids)
	}
	if !slices.Contains(ids, imEndID) {
		t.Fatalf("expected <|im_end|> (%d) in %v", imEndID, ids)
	}
	if !slices.Contains(ids, vocab[encodeBytes("Qué")]) {
		t.Fatalf("expected merged token 'Qué' in %v", ids)
	}
	if !slices.Contains(ids, vocab[encodeBytes(" señor")]) {
		t.Fatalf("expected merged token ' señor' in %v", ids)
	}
	if got := tok.Decode(ids); got != spanish {
		t.Fatalf("Spanish round-trip mismatch:\ngot:  %q\nwant: %q", got, spanish)
	}
	wantNoSpecial := "assistant\n¡Qué locura, señor! ¿Estás listo?\n"
	if got := tok.DecodeWithOptions(ids, true); got != wantNoSpecial {
		t.Fatalf("DecodeWithOptions(skipSpecial=true) = %q, want %q", got, wantNoSpecial)
	}

	// Test LoadHFBPETokenizerFromDir fallback when tokenizer.json is absent.
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "vocab.json"), vocabJSON, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "merges.txt"), mergesTxt, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tokenizer_config.json"), tokCfgJSON, 0o644); err != nil {
		t.Fatal(err)
	}
	dirTok, err := LoadHFBPETokenizerFromDir(dir)
	if err != nil {
		t.Fatalf("LoadHFBPETokenizerFromDir fallback failed: %v", err)
	}
	if !slices.Equal(dirTok.Encode(spanish), ids) {
		t.Fatalf("dir fallback Encode mismatch")
	}

	// Also verify fallback works without tokenizer_config.json.
	if err := os.Remove(filepath.Join(dir, "tokenizer_config.json")); err != nil {
		t.Fatal(err)
	}
	dirTokNoCfg, err := LoadHFBPETokenizerFromDir(dir)
	if err != nil {
		t.Fatalf("LoadHFBPETokenizerFromDir without tokenizer_config.json failed: %v", err)
	}
	plain := "¡Qué locura, señor! ¿Estás listo?"
	if got := dirTokNoCfg.Decode(dirTokNoCfg.Encode(plain)); got != plain {
		t.Fatalf("no-config fallback round-trip mismatch: got %q, want %q", got, plain)
	}
}
