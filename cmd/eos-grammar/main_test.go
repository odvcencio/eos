package main

import (
	"testing"

	"github.com/odvcencio/gotreesitter/grammargen"
	"m31labs.dev/eos/syntax/dsl"
)

func TestGrammarGeneratesParser(t *testing.T) {
	lang, blob, err := grammargen.GenerateLanguageAndBlob(dsl.EosGrammar())
	if err != nil {
		t.Fatal(err)
	}
	if lang == nil || len(blob) == 0 {
		t.Fatalf("language=%v blob bytes=%d", lang, len(blob))
	}
}
