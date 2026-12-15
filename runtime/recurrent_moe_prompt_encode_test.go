package eosruntime

import (
	"slices"
	"strings"
	"sync"
	"testing"
)

func TestRecurrentMoESharedPrefixEncoding(t *testing.T) {
	tok := semanticTestTokenizer(t)
	slot := recurrentMoELMSlot{model: RecurrentMoEServerModel{Tokenizer: tok, MaxContext: 524288}, shared: &recurrentMoESharedPrefix{}}
	body := semanticUser + strings.Repeat("abc QA-123 x.y?\n", 4500)
	prefix := body + "\n"
	a, b := prefix+"Alice Johnson?<|im_end|>", prefix+" Bob Smith?<|im_end|>"
	first, cut := slot.encodePrompt(a)
	if cut != len(tok.Encode(prefix)) || !slices.Equal(first, tok.Encode(a)) {
		t.Fatal("cold tokens changed")
	}
	saved := slot.encoded.Load()
	if saved == nil || saved.prefix != prefix {
		t.Fatal("expected archive without question")
	}
	first[4] = -1
	if next, n := slot.encodePrompt(b); n != cut || !slices.Equal(next, tok.Encode(b)) || slot.encoded.Load() != saved {
		t.Fatal("bad warm entry")
	}
	for _, p := range []string{body + "\n\rabc", body + "\n\n  abc", body + "\nabc\n\nfollow-up", prefix + "\t\tx", prefix + "<|im_end|>" + semanticUser + "x\n\ny", strings.Replace(a, "QA-123", "QA-234", 1)} {
		if got, _ := slot.encodePrompt(p); !slices.Equal(got, tok.Encode(p)) {
			t.Fatal("tokenization mismatch", p[len(p)-20:])
		}
	}
	// Independent replacement under concurrent HTTP tokenization.
	var wg sync.WaitGroup
	for _, p := range []string{a, b, strings.Replace(b, "abc", "def", 1)} {
		wg.Add(1)
		go func() {
			defer wg.Done()
			want := tok.Encode(p)
			for range 3 {
				if got, _ := slot.encodePrompt(p); !slices.Equal(got, want) {
					t.Error("concurrent miss changed tokens")
				}
			}
		}()
	}
	wg.Wait()
}

func TestRecurrentMoESharedPrefixEncodingBypass(t *testing.T) {
	tok := semanticTestTokenizer(t)
	prompt := semanticUser + strings.Repeat("a\n", 35000) + "\nq"
	slot := recurrentMoELMSlot{model: RecurrentMoEServerModel{Tokenizer: tok, MaxContext: 524288}}
	check := func() {
		if got, cut := slot.encodePrompt(prompt); cut != 0 || !slices.Equal(got, tok.Encode(prompt)) || slot.encoded.Load() != nil {
			t.Fatal("expected uncached tokens")
		}
	}
	check()
	slot.shared = &recurrentMoESharedPrefix{}
	slot.model.MaxContext = 128
	check()
	slot.model.MaxContext = 524288
	tok.addedTokens = append(tok.addedTokens, hfBPEAddedToken{Content: "\nq", ID: 2048})
	tok.addedByFirst['\n'] = []int{len(tok.addedTokens) - 1}
	check()
}
