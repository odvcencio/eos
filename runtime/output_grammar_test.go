package eosruntime

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func newOutputGrammarTestTokenizer(t *testing.T, vocab map[string]int) *HFBPETokenizer {
	t.Helper()
	dir := t.TempDir()
	raw, err := json.Marshal(map[string]any{
		"version": "1.0",
		"model": map[string]any{
			"type":   "BPE",
			"vocab":  vocab,
			"merges": []any{},
		},
		"added_tokens": []any{
			map[string]any{"id": 999, "content": "<|eot|>", "special": true},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), raw, 0o600); err != nil {
		t.Fatal(err)
	}
	tok, err := LoadHFBPETokenizerFromDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func TestOutputGrammarRequiredOptionalEnumNumberArray(t *testing.T) {
	schema := json.RawMessage(`{
		"$schema": "https://json-schema.org/draft/2020-12/schema",
		"title": "Report",
		"type": "object",
		"properties": {
			"action": {"type": "string", "enum": ["add", "fix"]},
			"score": {"type": "number", "minimum": 0, "maximum": 1},
			"tags": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
			"note": {"type": "string", "maxLength": 80}
		},
		"required": ["action", "score"]
	}`)
	g, err := CompileJSONSchemaGrammar(schema)
	if err != nil {
		t.Fatalf("CompileJSONSchemaGrammar failed: %v", err)
	}
	if n := outputGrammarInstCount(g); n == 0 || n >= maxRecurrentMoEGrammarInsts {
		t.Fatalf("unexpected inst count: %d", n)
	}
	for _, valid := range []string{
		`{"action":"add","score":0.5}`,
		`{"action":"fix","note":"ok","score":-1.25e+2,"tags":["a","b"]}`,
		`{"action":"add","score":10,"tags":[]}`,
	} {
		f := g.inner.fork()
		ok, done := f.advance(valid, true)
		if !ok || !done {
			t.Errorf("expected valid+complete for %s (ok=%v done=%v)", valid, ok, done)
		}
	}
	for _, bad := range []string{
		`{"action":"delete","score":1}`,
		`{"score":1}`,
		`{"action":"add","score":1,"extra":true}`,
		`not json`,
	} {
		f := g.inner.fork()
		ok, done := f.advance(bad, true)
		if ok && done {
			t.Errorf("expected invalid for %s", bad)
		}
	}
}

func TestOutputGrammarJSONObjectInstBudget(t *testing.T) {
	g, err := CompileJSONObjectGrammar()
	if err != nil {
		t.Fatalf("CompileJSONObjectGrammar failed: %v", err)
	}
	if n := outputGrammarInstCount(g); n <= 0 || n >= maxRecurrentMoEGrammarInsts {
		t.Fatalf("CompileJSONObjectGrammar inst count %d out of budget (limit %d)", n, maxRecurrentMoEGrammarInsts)
	}
	for _, valid := range []string{
		`{}`,
		`{"a":1,"b":"hi","c":true,"d":null,"e":[1,2,3]}`,
		`{"nested":{"k":"v","arr":["x","y"]}}`,
	} {
		f := g.inner.fork()
		if ok, done := f.advance(valid, true); !ok || !done {
			t.Errorf("json_object rejected valid %s (ok=%v done=%v)", valid, ok, done)
		}
	}
}

func TestOutputGrammarPickForcesValidJSON(t *testing.T) {
	vocab := map[string]int{
		"X": 0, "{": 1, "}": 2, `"`: 3, ":": 4, "o": 5, "k": 6, "t": 7, "r": 8, "u": 9, "e": 10,
	}
	tok := newOutputGrammarTestTokenizer(t, vocab)
	g, err := CompileJSONSchemaGrammar(json.RawMessage(`{
		"type": "object",
		"properties": {"ok": {"type": "boolean"}},
		"required": ["ok"],
		"additionalProperties": false
	}`))
	if err != nil {
		t.Fatal(err)
	}
	var out strings.Builder
	want := `{"ok":true}`
	for i := 0; i < 32; i++ {
		logits := make([]float32, 11)
		// Deliberately make invalid token "X" the unconstrained argmax every step.
		logits[0] = 100.0
		for id := 1; id < len(logits); id++ {
			logits[id] = 1.0
		}
		if i < len(want) {
			logits[vocab[string(want[i])]] = 50.0
		}
		id, complete, err := g.Pick(logits, tok, []int{999})
		if err != nil {
			t.Fatalf("Pick step %d failed: %v", i, err)
		}
		if id == 0 {
			t.Fatalf("Pick step %d emitted forbidden argmax token X", i)
		}
		out.WriteString(tok.DecodeWithOptions([]int32{int32(id)}, true))
		if complete {
			break
		}
	}
	if out.String() != want || !g.Complete() {
		t.Fatalf("got %q (complete=%v), want %q", out.String(), g.Complete(), want)
	}
}
