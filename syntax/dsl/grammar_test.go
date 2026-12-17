package dsl

import (
	"testing"

	"github.com/odvcencio/gotreesitter/grammargen"
)

func TestEosGrammarGeneratesLanguage(t *testing.T) {
	lang, blob, err := grammargen.GenerateLanguageAndBlob(EosGrammar())
	if err != nil {
		t.Fatal(err)
	}
	if lang == nil || len(blob) == 0 {
		t.Fatalf("language=%v blob bytes=%d", lang, len(blob))
	}
}
