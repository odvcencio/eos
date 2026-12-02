package eosruntime

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"
)

func sampleCodeCorpusTexts() []string {
	return []string{
		`<|file|>runtime/math.go
<|repo_ctx|>package mathutil
func Add(a, b int) int
<|fim_prefix|>package mathutil

func Sum(xs []int) int {
	total := 0
	for _, x := range xs {
		total += x
	}
	return total
}
<|fim_suffix|>
func Mul(a, b int) int {
	return a * b
}
<|fim_middle|>
func Avg(xs []int) float64 {
	if len(xs) == 0 {
		return 0
	}
	return float64(Sum(xs)) / float64(len(xs))
}
<|endoftext|>`,
		`<|task|>Implement Python parser helper
<|before|>def parse(src: str) -> list[str]:
    return []
<|edit|>def parse(src: str) -> list[str]:
    lines = src.splitlines()
    out: list[str] = []
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        out.append(f"{idx}:{stripped}")
    return out
<|endoftext|>`,
		"// UTF-8: café, naïve, résumé, 中文, 日本語, 한국어, 🚀🧪✨ — π≈3.14159\r\n" +
			"const greeting = \"héllo 🌍\" // I'm we're don't they'll 1234567890\r\n",
	}
}

func TestDefaultCodeSpecialTokens(t *testing.T) {
	want := []string{
		"<|endoftext|>",
		"<|pad|>",
		"<|mask|>",
		"<|file|>",
		"<|repo_ctx|>",
		"<|fim_prefix|>",
		"<|fim_suffix|>",
		"<|fim_middle|>",
		"<|before|>",
		"<|task|>",
		"<|edit|>",
		"<|needle_spec|>",
		"<|fim_end|>",
	}
	got := DefaultCodeSpecialTokens()
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("DefaultCodeSpecialTokens() = %v, want %v", got, want)
	}
	// Mutating returned slice must not affect subsequent calls.
	got[0] = "mutated"
	if got2 := DefaultCodeSpecialTokens(); !reflect.DeepEqual(got2, want) {
		t.Fatalf("DefaultCodeSpecialTokens() mutated across calls: %v", got2)
	}
}

func TestByteBPETrain_ValidationErrors(t *testing.T) {
	if _, _, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		Texts:     []string{"hello world"},
		VocabSize: 0,
	}); err == nil {
		t.Fatal("expected error for VocabSize=0")
	}

	minValid := len(DefaultCodeSpecialTokens()) + 256
	if _, _, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		Texts:     []string{"hello world"},
		VocabSize: minValid - 1,
	}); err == nil {
		t.Fatalf("expected error for VocabSize < %d", minValid)
	}

	if _, _, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		VocabSize: 512,
	}); err == nil {
		t.Fatal("expected error when both CorpusPaths and Texts are empty")
	}

	if _, _, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		Texts:     []string{"", ""},
		VocabSize: 512,
	}); err == nil {
		t.Fatal("expected error for empty corpus text")
	}

	if _, _, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		Texts:         []string{"hello"},
		VocabSize:     512,
		SpecialTokens: []string{"<|endoftext|>", ""},
	}); err == nil {
		t.Fatal("expected error for empty special token")
	}

	if _, _, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		CorpusPaths: []string{filepath.Join(t.TempDir(), "does-not-exist.txt")},
		VocabSize:   512,
	}); err == nil {
		t.Fatal("expected error for missing corpus path")
	}
}

func TestByteBPETrain_RoundTripCodeIndentationUTF8AndSpecials(t *testing.T) {
	// Repeat corpus enough times to learn multi-char code & indent merges.
	var texts []string
	base := sampleCodeCorpusTexts()
	for i := 0; i < 12; i++ {
		texts = append(texts, base...)
	}

	rawJSON, tok, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		Texts:     texts,
		VocabSize: 600,
		MinFreq:   2,
		Workers:   4,
	})
	if err != nil {
		t.Fatalf("TrainByteBPETokenizer failed: %v", err)
	}

	reloaded, err := LoadHFBPETokenizerFromBytes(rawJSON)
	if err != nil {
		t.Fatalf("LoadHFBPETokenizerFromBytes failed: %v", err)
	}

	if tok.VocabSize() > 600 {
		t.Fatalf("VocabSize() = %d, want <= 600", tok.VocabSize())
	}
	if tok.VocabSize() <= len(DefaultCodeSpecialTokens())+256 {
		t.Fatalf("expected learned merges beyond base+specials, got VocabSize()=%d", tok.VocabSize())
	}

	// Verify every DefaultCodeSpecialTokens() entry encodes to its exact single ID
	// and round-trips cleanly.
	for _, sp := range DefaultCodeSpecialTokens() {
		id, ok := reloaded.TokenID(sp)
		if !ok {
			t.Fatalf("missing special token %q in vocab", sp)
		}
		ids := reloaded.Encode(sp)
		if len(ids) != 1 || ids[0] != id {
			t.Fatalf("Encode(%q) = %v, want [%d]", sp, ids, id)
		}
		if dec := reloaded.Decode(ids); dec != sp {
			t.Fatalf("Decode(%v) = %q, want %q", ids, dec, sp)
		}
	}

	// Verify all 256 GPT-2 byte-to-unicode symbols are present in vocab and
	// arbitrary UTF-8 / control / high-byte text never hits UNK.
	b2u, _ := buildGPT2ByteToUnicode()
	for b := 0; b < 256; b++ {
		if _, ok := reloaded.TokenID(string(b2u[b])); !ok {
			t.Fatalf("missing base byte-to-unicode symbol for byte 0x%02x", b)
		}
	}

	roundTripCases := []struct {
		name string
		text string
	}{
		{
			name: "go_tabs_and_blank_lines",
			text: "package main\n\nfunc main() {\n\tfor i := 0; i < 10; i++ {\n\t\tprintln(i)\n\t}\n}\n",
		},
		{
			name: "python_4space_8space_and_crlf",
			text: "def outer(x: int) -> int:\r\n    def inner(y: int) -> int:\r\n        return x + y\r\n    return inner(42)\r\n",
		},
		{
			name: "unicode_cjk_emoji_and_contractions",
			text: "// café 日本語 中文 한국어 🚀🧪 — I'm we're don't they'll won't 9876543210\n",
		},
		{
			name: "all_default_special_tokens_mixed",
			text: strings.Join(DefaultCodeSpecialTokens(), " code ") + "<|pad|><|mask|>",
		},
		{
			name: "all_valid_runes_control_and_latin1",
			text: func() string {
				var b strings.Builder
				for r := rune(1); r <= 0x2FF; r++ {
					b.WriteRune(r)
				}
				b.WriteString("€中🚀🧪")
				return b.String()
			}(),
		},
	}

	for _, tc := range roundTripCases {
		t.Run(tc.name, func(t *testing.T) {
			ids := reloaded.Encode(tc.text)
			if len(ids) == 0 {
				t.Fatalf("expected non-empty token IDs")
			}
			got := reloaded.Decode(ids)
			if got != tc.text {
				t.Fatalf("round-trip mismatch:\ngot:  %q\nwant: %q", got, tc.text)
			}
			if !slices.Equal(tok.Encode(tc.text), ids) {
				t.Fatalf("returned tokenizer Encode differs from reloaded tokenizer Encode")
			}
		})
	}

	// Verify special tokens are omitted when skipSpecialTokens=true.
	withSpecials := "<|fim_prefix|>func f() {\n\treturn\n}<|fim_suffix|><|fim_middle|><|endoftext|>"
	ids := reloaded.Encode(withSpecials)
	if got := reloaded.DecodeWithOptions(ids, true); got != "func f() {\n\treturn\n}" {
		t.Fatalf("DecodeWithOptions(skipSpecial=true) = %q", got)
	}
}

func TestByteBPETrain_DeterministicAcrossWorkers(t *testing.T) {
	// Build a corpus with intentional pair frequency ties so tie-breaking
	// across different worker counts is thoroughly exercised.
	var sb strings.Builder
	prefixes := []string{"un", "re", "pre", "dis", "sub", "inter", "over", "under"}
	roots := []string{"compute", "parse", "format", "encode", "decode", "stream", "merge", "token", "compile", "eval", "index", "search", "train", "infer", "quantize", "cache"}
	suffixes := []string{"", "er", "ed", "ing", "able", "tion", "ment", "less", "ness"}
	for i, p := range prefixes {
		for j, r := range roots {
			for k, s := range suffixes {
				// Concatenate without '_' so pretokenizeByteLevel keeps the
				// full compound identifier as one piece with rich subword ties.
				word := fmt.Sprintf("func %s%s%s(val int) int {\n\treturn val + %d\n}\n", p, r, s, (i+j+k)%97)
				reps := 2 + (i*13+j*7+k*3)%5
				for n := 0; n < reps; n++ {
					sb.WriteString(word)
				}
			}
		}
	}
	corpus := sb.String()

	baselineJSON, baselineTok, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		Texts:     []string{corpus},
		VocabSize: 700,
		MinFreq:   2,
		Workers:   1,
	})
	if err != nil {
		t.Fatalf("baseline train (workers=1) failed: %v", err)
	}
	if baselineTok.VocabSize() != 700 {
		t.Fatalf("expected full 700-token vocab on synthetic tie corpus, got %d", baselineTok.VocabSize())
	}

	for _, workers := range []int{2, 4, 8, 16} {
		gotJSON, gotTok, err := TrainByteBPETokenizer(ByteBPETrainConfig{
			Texts:     []string{corpus},
			VocabSize: 700,
			MinFreq:   2,
			Workers:   workers,
		})
		if err != nil {
			t.Fatalf("train (workers=%d) failed: %v", workers, err)
		}
		if !bytes.Equal(baselineJSON, gotJSON) {
			t.Fatalf("workers=%d produced non-identical tokenizer.json bytes compared to workers=1", workers)
		}
		if !slices.Equal(baselineTok.Encode(corpus[:2000]), gotTok.Encode(corpus[:2000])) {
			t.Fatalf("workers=%d Encode differs from workers=1", workers)
		}
	}
}

func TestByteBPETrain_JSONLAndRawCorpusIngestionAndJSONSchema(t *testing.T) {
	dir := t.TempDir()

	// Create a .jsonl corpus with:
	// - standard {"text": ...} records
	// - empty "text" record
	// - JSON object without "text" field (falls back to raw line)
	// - non-JSON raw line fallback
	// - a very large (>128KB) JSONL line to verify no bufio.Scanner line limit
	largeCode := strings.Repeat("func bigLine(v int) int { return v + 1 }\n", 5000) // ~200KB single JSONL line
	rec1, _ := json.Marshal(map[string]any{"repo": "eos", "text": "<|file|>a.go\nfunc alpha() int { return 1 }\n"})
	rec2, _ := json.Marshal(map[string]any{"repo": "eos", "text": ""})
	rec3, _ := json.Marshal(map[string]any{"repo": "eos", "other": "fallback_json_line"})
	rec4, _ := json.Marshal(map[string]any{"text": largeCode})

	jsonlPath := filepath.Join(dir, "corpus.jsonl")
	jsonlContent := strings.Join([]string{
		string(rec1),
		"",
		string(rec2),
		string(rec3),
		"plain raw line inside jsonl fallback",
		string(rec4),
	}, "\n") + "\n"
	if err := os.WriteFile(jsonlPath, []byte(jsonlContent), 0o644); err != nil {
		t.Fatalf("write jsonl: %v", err)
	}

	// Create a raw text file >256KB containing "\n\n" across chunk boundaries to
	// verify streaming preserves [\r\n]+ runs identically to whole-file reads.
	rawPath := filepath.Join(dir, "raw_code.txt")
	var rawBuilder strings.Builder
	for i := 0; i < 6000; i++ {
		rawBuilder.WriteString("func beta(x int) int {\n\treturn x * 2\n}\n\n")
	}
	if err := os.WriteFile(rawPath, []byte(rawBuilder.String()), 0o644); err != nil {
		t.Fatalf("write raw file: %v", err)
	}

	extracted, err := LoadByteBPECorpusTexts([]string{jsonlPath})
	if err != nil {
		t.Fatalf("LoadByteBPECorpusTexts failed: %v", err)
	}
	if len(extracted) != 4 {
		t.Fatalf("extracted %d records from jsonl, want 4", len(extracted))
	}
	if !strings.Contains(extracted[0], "func alpha()") {
		t.Fatalf("unexpected first extracted record: %q", extracted[0])
	}
	if !strings.Contains(extracted[1], "fallback_json_line") {
		t.Fatalf("expected non-text JSON line fallback, got %q", extracted[1])
	}
	if extracted[2] != "plain raw line inside jsonl fallback\n" {
		t.Fatalf("expected raw line fallback, got %q", extracted[2])
	}
	if extracted[3] != largeCode {
		t.Fatalf("large JSONL record mismatch (got len=%d, want len=%d)", len(extracted[3]), len(largeCode))
	}

	rawJSON, tok, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		CorpusPaths: []string{jsonlPath, rawPath},
		VocabSize:   500,
		MinFreq:     2,
		Workers:     4,
	})
	if err != nil {
		t.Fatalf("TrainByteBPETokenizer with files failed: %v", err)
	}

	// Verify emitted JSON structure matches Hugging Face tokenizer.json expectations.
	var parsed struct {
		Version     string `json:"version"`
		Truncation  any    `json:"truncation"`
		Normalizer  any    `json:"normalizer"`
		AddedTokens []struct {
			ID         int32  `json:"id"`
			Content    string `json:"content"`
			SingleWord bool   `json:"single_word"`
			LStrip     bool   `json:"lstrip"`
			RStrip     bool   `json:"rstrip"`
			Normalized bool   `json:"normalized"`
			Special    bool   `json:"special"`
		} `json:"added_tokens"`
		PreTokenizer  map[string]any `json:"pre_tokenizer"`
		PostProcessor any            `json:"post_processor"`
		Model         struct {
			Type         string           `json:"type"`
			ByteFallback bool             `json:"byte_fallback"`
			Vocab        map[string]int32 `json:"vocab"`
			Merges       []string         `json:"merges"`
		} `json:"model"`
	}
	if err := json.Unmarshal(rawJSON, &parsed); err != nil {
		t.Fatalf("unmarshal emitted tokenizer.json: %v", err)
	}
	if parsed.Version != "1.0" {
		t.Fatalf("version = %q, want 1.0", parsed.Version)
	}
	if parsed.Truncation != nil || parsed.Normalizer != nil || parsed.PostProcessor != nil {
		t.Fatalf("expected null truncation/normalizer/post_processor, got %v / %v / %v",
			parsed.Truncation, parsed.Normalizer, parsed.PostProcessor)
	}
	if parsed.Model.Type != "BPE" || parsed.Model.ByteFallback {
		t.Fatalf("unexpected model header: type=%q byte_fallback=%v", parsed.Model.Type, parsed.Model.ByteFallback)
	}
	if parsed.PreTokenizer["type"] != "ByteLevel" {
		t.Fatalf("pre_tokenizer.type = %v, want ByteLevel", parsed.PreTokenizer["type"])
	}
	if len(parsed.AddedTokens) != len(DefaultCodeSpecialTokens()) {
		t.Fatalf("added_tokens len = %d, want %d", len(parsed.AddedTokens), len(DefaultCodeSpecialTokens()))
	}
	for _, at := range parsed.AddedTokens {
		if !at.Special {
			t.Fatalf("added token %q missing special=true", at.Content)
		}
		if id, ok := parsed.Model.Vocab[at.Content]; !ok || id != at.ID {
			t.Fatalf("model.vocab[%q] = (%d, %v), want (%d, true)", at.Content, id, ok, at.ID)
		}
	}
	if len(parsed.Model.Merges) == 0 {
		t.Fatal("expected non-empty merges")
	}

	// Reload through LoadHFBPETokenizerFromBytes and verify encoding of \n\n and code.
	reloaded, err := LoadHFBPETokenizerFromBytes(rawJSON)
	if err != nil {
		t.Fatalf("LoadHFBPETokenizerFromBytes failed: %v", err)
	}
	probe := "func beta(x int) int {\n\treturn x * 2\n}\n\n"
	if got := reloaded.Decode(reloaded.Encode(probe)); got != probe {
		t.Fatalf("probe round-trip failed: got %q, want %q", got, probe)
	}
	if !slices.Equal(tok.Encode(probe), reloaded.Encode(probe)) {
		t.Fatal("reloaded tokenizer Encode mismatch")
	}
}

func TestByteBPETrain_MultiMBCodeThroughput(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping multi-MB throughput test in -short mode")
	}
	// Construct ~4MB of realistic Go/Python code with >5000 distinct alphabetic
	// identifiers so BPE learns a full 4096-token vocabulary.
	domains := []string{"auth", "cache", "decode", "encode", "graph", "index", "kernel", "layer", "matrix", "parse", "quant", "route", "serve", "shard", "stream", "tensor"}
	actions := []string{"Build", "Check", "Clear", "Clone", "Close", "Count", "Fetch", "Flush", "Load", "Merge", "Reset", "Scale", "Slice", "Split", "Store", "Write"}
	nouns := []string{"Batch", "Block", "Buffer", "Chunk", "Config", "Cursor", "Frame", "Header", "Input", "Output", "Packet", "Record", "Result", "State", "Token", "Vector"}

	var sb strings.Builder
	sb.Grow(4 * 1024 * 1024)
	for i := 0; i < 20000; i++ {
		d := domains[i%len(domains)]
		a := actions[(i/16)%len(actions)]
		n := nouns[(i/256)%len(nouns)]
		tag := domains[(i*7+3)%len(domains)] + nouns[(i*5+1)%len(nouns)]
		fmt.Fprintf(&sb, "<|file|>pkg/%s/%s.go\nfunc %s%s%s(ctx Context, req *%sRequest) (*%sResponse, error) {\n\tif req == nil {\n\t\treturn nil, ErrInvalidInput\n\t}\n\tval := req.%sCount + %d\n\treturn &%sResponse{Result: val}, nil\n}\n\n",
			d, tag, a, n, tag, d, d, n, i%97, d)
	}
	corpus := sb.String()

	start := time.Now()
	_, tok, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		Texts:     []string{corpus},
		VocabSize: 4096,
		MinFreq:   2,
	})
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("TrainByteBPETokenizer 4MB/4096 failed: %v", err)
	}
	if tok.VocabSize() != 4096 {
		t.Fatalf("VocabSize() = %d, want 4096", tok.VocabSize())
	}
	t.Logf("Trained 4096-vocab byte BPE on %.2f MB in %v", float64(len(corpus))/(1024*1024), elapsed)
}
