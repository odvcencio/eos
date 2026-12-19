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

func TestRecurrentMoESharedPrefixEncodingShortSemanticArchive(t *testing.T) {
	tok := semanticTestTokenizer(t)
	// Exercise an actual BPE merge at the blank line between archive and question.
	const blankLine = 2048
	tok.mergeRanks[bpePair{"Ċ", "Ċ"}] = 0
	tok.vocab["ĊĊ"] = blankLine
	tok.idToToken[blankLine] = "ĊĊ"
	const minimum = 4 << 10
	prefix := semanticUser + strings.Repeat("a", minimum-len(semanticUser)-2) + "\n\n"
	wantPrefix := tok.Encode(prefix)
	if wantPrefix[len(wantPrefix)-1] != blankLine {
		t.Fatal("fixture did not merge the blank line")
	}
	for _, tc := range []struct {
		name, flag string
		version    int
		wantCut    bool
	}{
		{"disabled", "0", 2, false},
		{"noncanonical flag", "true", 2, false},
		{"no adapter", "1", 0, false},
		{"numeric adapter", "1", 1, false},
		{"semantic adapter", "1", 2, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("EOS_RECURRENT_MOE_ARCHIVE_CUT", tc.flag)
			m := &RecurrentMoETextModel{}
			if tc.version != 0 {
				m.evidence = &recurrentMoEEvidenceAdapter{Version: tc.version}
			}
			slot := recurrentMoELMSlot{
				model:  RecurrentMoEServerModel{Tokenizer: tok, MaxContext: 8192, Decoder: m},
				shared: &recurrentMoESharedPrefix{},
			}
			// A long question cannot bring an undersized archive over the threshold.
			short := strings.Replace(prefix, "aa", "a", 1) + "QA-123?"
			if ids, cut := slot.encodePrompt(short); cut != 0 || slot.encoded.Load() != nil || !slices.Equal(ids, tok.Encode(short)) {
				t.Fatal("split below minimum archive size")
			}
			var cached *recurrentMoEEncodedArchive
			for i, question := range []string{"QA-123?", " Bob Smith?"} {
				prompt := prefix + question + "<|im_end|>"
				ids, cut := slot.encodePrompt(prompt)
				if !slices.Equal(ids, tok.Encode(prompt)) {
					t.Fatalf("request %d changed prompt token IDs", i)
				}
				entry := slot.encoded.Load()
				if !tc.wantCut {
					if cut != 0 || entry != nil {
						t.Fatal("short archive split without semantic opt-in")
					}
					continue
				}
				if cut != len(wantPrefix) || !slices.Equal(ids[:cut], wantPrefix) || entry == nil || entry.prefix != prefix {
					t.Fatalf("request %d has wrong archive boundary %d", i, cut)
				}
				if i > 0 && cached != entry {
					t.Fatal("missed warm archive")
				}
				cached = entry
				ids[0] = -1
			}
		})
	}
}

func TestRecurrentMoESharedPrefixEncodingPreservesPrefillPartition(t *testing.T) {
	t.Setenv("EOS_RECURRENT_MOE_ARCHIVE_CUT", "1")
	tok := semanticTestTokenizer(t)
	m := &RecurrentMoETextModel{evidence: &recurrentMoEEvidenceAdapter{Version: 2}}
	slot := recurrentMoELMSlot{model: RecurrentMoEServerModel{Tokenizer: tok, MaxContext: 8192, Decoder: m}, shared: &recurrentMoESharedPrefix{}}
	prefix := semanticUser + strings.Repeat("a", 4113) + "\n\n"
	archive := tok.Encode(prefix)
	for _, tc := range []struct{ block, index, common int }{{64, 4, 64}, {64, 24, 192}, {1024, 4, 1024}, {8192, 8, 8192}} {
		m.prefillBlockSize, m.cfg.IndexerBlock = tc.block, tc.index
		for _, suffix := range []string{"QA-123?", "Bob Smith?"} {
			prompt := prefix + suffix
			got, n := slot.encodePrompt(prompt)
			if !slices.Equal(got, tok.Encode(prompt)) || n != len(archive)/tc.common*tc.common || !slices.Equal(slot.encoded.Load().ids, archive) {
				t.Fatalf("prefill block %d indexer %d archive length %d got cut %d", tc.block, tc.index, len(archive), n)
			}
		}
	}
}
