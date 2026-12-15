package eosruntime

import (
	"encoding/json"
	"slices"
	"strings"
	"testing"
)

// Retain the uncached piece-by-piece traversal as a reference.
func encodeUncachedHF(tok *HFBPETokenizer, text string) []int32 {
	var ids []int32
	for _, seg := range tok.splitAddedTokens(text) {
		if seg.isAdded {
			ids = append(ids, seg.id)
			continue
		}
		for _, piece := range pretokenizeByteLevel(seg.text) {
			ids = tok.appendBPEPiece(ids, piece)
		}
	}
	return ids
}

func TestHFBPELongPieceCache(t *testing.T) {
	raw := buildTestByteLevelTokenizerJSON(t, true)
	tok, err := LoadHFBPETokenizerFromBytes(raw)
	if err != nil {
		t.Fatalf("load tokenizer: %v", err)
	}
	if tok == nil {
		t.Fatal("nil tokenizer")
	}

	// >2048 unique short pieces: letters only, space-separated so the
	// pre-tokenizer does not split them further (digits would split).
	var uniq strings.Builder
	for i := 0; i < 2200; i++ {
		n := i
		var p [4]byte
		for j := 3; j >= 0; j-- {
			p[j] = byte('a' + n%26)
			n /= 26
		}
		if i > 0 {
			uniq.WriteByte(' ')
		}
		uniq.Write(p[:])
	}
	uniqueText := uniq.String()
	if len(uniqueText) < 4096 {
		t.Fatalf("unique-piece fixture too short: %d bytes", len(uniqueText))
	}

	// One pre-token >64 bytes, and one multibyte piece >64 bytes.
	longPiece := strings.Repeat("abcdefghij", 30)    // 300 bytes, single letters run
	longPieceMultibyte := strings.Repeat("é", 90)    // 180 bytes as UTF-8
	longPieceAlt := strings.Repeat("wörldhéllo", 25) // 275 bytes as UTF-8

	multi := "héllo wörld, こんにちは世界, Γειά σου κόσμε, мир, مرحبا بالعالم, 北京你好, 🚀✨ — naïve façade señor über. "
	longRepeated := strings.Repeat(multi, 60) // >4096 bytes, repeated
	if len(longRepeated) <= 4096 {
		t.Fatalf("fixture too short: %d bytes", len(longRepeated))
	}

	invalid := string([]byte{0xff, 0xfe, 'a', 0x80, 0xc3, 0x28, 'b', 0x00, 0xed, 0xa0, 0x80, 'é', 0xff})
	invalidLong := strings.Repeat(invalid+" \t", 400)

	cases := []struct {
		name string
		text string
	}{
		{"empty", ""},
		{"long_repeated_multilingual", longRepeated},
		{"long_repeated_multilingual_with_specials", "<|fim_prefix|>" + longRepeated + "<|im_end|>" + longRepeated + "<|endoftext|>"},
		{"mixed_whitespace", strings.Repeat("  word\t\tnext\n\n  indented\r\n\ttabs   trailing   \n", 120)},
		{"invalid_bytes", invalidLong},
		{"invalid_bytes_with_specials", invalid + "<|repo_ctx|>" + invalidLong + "<|fim_suffix|>"},
		{"many_unique_short_pieces", uniqueText},
		{"many_unique_short_pieces_repeated", uniqueText + " " + uniqueText},
		{"piece_over_64_bytes", strings.Repeat(longPiece+" "+longPieceMultibyte+" "+longPieceAlt+" ", 20)},
		{"piece_over_64_bytes_with_specials", "<|fim_middle|>" + strings.Repeat(longPiece, 15) + "<|fim_prefix|>" + strings.Repeat(longPieceMultibyte, 15)},
		{"specials_only_adjacent", "<|endoftext|><|im_end|><|fim_prefix|><|fim_middle|><|fim_suffix|><|repo_ctx|>"},
		{"specials_embedded", "before<|im_end|>after <|fim_prefix|> middle<|endoftext|> end"},
		{"single_char_and_spaces", strings.Repeat("a b  c\té\n", 300)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := tok.Encode(tc.text)
			want := encodeUncachedHF(tok, tc.text)
			if !slices.Equal(got, want) {
				t.Fatalf("Encode mismatch (len got=%d want=%d)", len(got), len(want))
			}
			if tc.text == "" && got != nil {
				t.Fatalf("empty text: got %v, want nil", got)
			}
		})
	}

}

func TestHFBPEAddedTokenIndex(t *testing.T) {
	raw := buildTestByteLevelTokenizerJSON(t, true)
	const (
		shortCustomID = int32(100000) // "<|custom|>"
		longCustomID  = int32(100001) // "<|custom|>XYZ" -- short is a prefix, same starting byte
		boundaryID    = int32(100002) // "BOUNDARYWORD", single_word=true
		stripID       = int32(100003) // "<|strip|>", lstrip+rstrip=true
	)
	var payload map[string]any
	if err := json.Unmarshal(raw, &payload); err != nil {
		t.Fatalf("unmarshal builder JSON: %v", err)
	}
	addedRaw, _ := payload["added_tokens"].([]any)
	addTok := func(content string, id int32, singleWord, lstrip, rstrip, special bool) {
		addedRaw = append(addedRaw, map[string]any{
			"id":          id,
			"content":     content,
			"single_word": singleWord,
			"lstrip":      lstrip,
			"rstrip":      rstrip,
			"normalized":  false,
			"special":     special,
		})
	}
	addTok("<|custom|>", shortCustomID, false, false, false, true)
	addTok("<|custom|>XYZ", longCustomID, false, false, false, true)
	addTok("BOUNDARYWORD", boundaryID, true, false, false, false)
	addTok("<|strip|>", stripID, false, true, true, true)
	payload["added_tokens"] = addedRaw

	mutated, err := json.Marshal(payload)
	if err != nil {
		t.Fatalf("marshal mutated JSON: %v", err)
	}
	tok2, err := LoadHFBPETokenizerFromBytes(mutated)
	if err != nil {
		t.Fatalf("load mutated tokenizer: %v", err)
	}

	fimPrefixID, ok := tok2.TokenID("<|fim_prefix|>")
	if !ok {
		t.Fatal("missing <|fim_prefix|> in mutated tokenizer")
	}
	if id, ok := tok2.TokenID("<|custom|>XYZ"); !ok || id != longCustomID {
		t.Fatalf("long custom token ID = %d,%v want %d,true", id, ok, longCustomID)
	}

	// Literal expected order: longest-prefix token wins over its prefix,
	// then the short token, then a builder special. No splitAddedTokens use.
	literalText := "<|custom|>XYZ<|custom|><|fim_prefix|>"
	wantLiteral := []int32{longCustomID, shortCustomID, fimPrefixID}
	if got := tok2.Encode(literalText); !slices.Equal(got, wantLiteral) {
		t.Fatalf("longest-wins literal: got %v want %v", got, wantLiteral)
	}
	if got := tok2.Encode("<|custom|>"); !slices.Equal(got, []int32{shortCustomID}) {
		t.Fatalf("short custom alone: got %v want [%d]", got, shortCustomID)
	}
	if got := tok2.Encode("<|custom|>XYZ"); !slices.Equal(got, []int32{longCustomID}) {
		t.Fatalf("long custom alone: got %v want [%d]", got, longCustomID)
	}

	// single_word=true: matches at word boundaries only.
	if got := tok2.Encode("BOUNDARYWORD"); !slices.Equal(got, []int32{boundaryID}) {
		t.Fatalf("single_word standalone: got %v want [%d]", got, boundaryID)
	}
	for _, embedded := range []string{"xBOUNDARYWORD", "BOUNDARYWORDx", "xBOUNDARYWORDx"} {
		for _, id := range tok2.Encode(embedded) {
			if id == boundaryID {
				t.Fatalf("single_word %q: unexpectedly matched boundary token in %v", embedded, tok2.Encode(embedded))
			}
		}
		if got, want := tok2.Encode(embedded), encodeUncachedHF(tok2, embedded); !slices.Equal(got, want) {
			t.Fatalf("single_word embedded %q: got %d ids, uncached %d ids", embedded, len(got), len(want))
		}
	}

	// lstrip/rstrip: surrounding whitespace is stripped from adjacent text.
	if got := tok2.Encode("  \t<|strip|>\t  "); !slices.Equal(got, []int32{stripID}) {
		t.Fatalf("lstrip/rstrip: got %v want [%d]", got, stripID)
	}

	// Mutated tokenizer still agrees with uncached encoding on long text
	// containing the custom tokens.
	longCustom := strings.Repeat("héllo<|custom|>XYZ wörld<|custom|> BOUNDARYWORD <|strip|> fin\n", 80)
	if got, want := tok2.Encode(longCustom), encodeUncachedHF(tok2, longCustom); !slices.Equal(got, want) {
		t.Fatalf("mutated long text mismatch (len got=%d want=%d)", len(got), len(want))
	}
}
