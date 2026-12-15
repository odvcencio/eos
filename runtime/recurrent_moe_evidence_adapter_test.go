package eosruntime

import (
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"testing"
)

func recurrentMoETestTokenizer(t *testing.T) *HFBPETokenizer {
	t.Helper()
	var b strings.Builder
	b.WriteString(`{"model":{"type":"BPE","vocab":{`)
	comma := false
	add := func(s string, id int32) {
		if comma {
			b.WriteByte(',')
		}
		comma = true
		fmt.Fprintf(&b, "%s:%d", strconv.Quote(s), id)
	}
	next := int32(0)
	for _, r := range "abcdefghijklmnopqrstuvwxyz" {
		if next == recurrentMoEZero {
			next = recurrentMoEZero + 10
		}
		add(string(r), next)
		next++
	}
	for d := range 10 {
		add(strconv.Itoa(d), recurrentMoEZero+int32(d))
	}
	add("Ċ", next)
	b.WriteString(`},"merges":[]}}`)

	tok, err := LoadHFBPETokenizerFromBytes([]byte(b.String()))
	if err != nil {
		t.Fatal(err)
	}
	if err := checkRecurrentMoEDigits(tok); err != nil {
		t.Fatal(err)
	}
	return tok
}

func recurrentMoETestIDs(t *testing.T, tok *HFBPETokenizer, s string) []int32 {
	t.Helper()
	ids := make([]int32, 0, len(s))
	for _, r := range s {
		if r == '\n' {
			r = 'Ċ'
		}
		id, ok := tok.TokenID(string(r))
		if !ok {
			t.Fatalf("missing test token %q", r)
		}
		ids = append(ids, id)
	}
	return ids
}

func recurrentMoETestMemory(t *testing.T, tok *HFBPETokenizer, s string) *recurrentMoENumberMemory {
	t.Helper()
	return recurrentMoENumberKeys(recurrentMoETestIDs(t, tok, s), tok)
}

func TestRecurrentMoENumberKeyGeneralizesAcrossValues(t *testing.T) {
	tok := recurrentMoETestTokenizer(t)
	mem := recurrentMoETestMemory(t, tok, "abcdefgh12hgfedcbaabcdefgh987zyxwvuts")

	if len(mem.spans) != 2 {
		t.Fatalf("spans = %d, want 2", len(mem.spans))
	}
	if mem.spans[0].kind == mem.spans[1].kind {
		t.Fatalf("identical right context collapsed only via values; kinds unexpectedly equal")
	}

	same := recurrentMoETestMemory(t, tok, "abcdefgh12hgfedcbaxabcdefgh987hgfedcba")
	// The differing separator changes neither eight-token neighborhood of
	// either number: positions 8 and 19 have the same surrounding tokens.
	if same.spans[0].kind != same.spans[1].kind {
		t.Fatalf("same-context numbers got kinds %d and %d", same.spans[0].kind, same.spans[1].kind)
	}
	if !slices.Equal(same.kinds[same.spans[0].kind], same.kinds[same.spans[1].kind]) {
		t.Fatal("same kind does not imply identical key features")
	}
}

func TestRecurrentMoENumberMatchingRelationsAreRelative(t *testing.T) {
	tok := recurrentMoETestTokenizer(t)
	const prompt = "abcdefgh1hgfedcba\nabcdefgh2hgfedcba"
	mem := recurrentMoETestMemory(t, tok, prompt)
	matched := mem.groups(recurrentMoETestIDs(t, tok, "2"))
	unmatched := mem.groups(recurrentMoETestIDs(t, tok, "3"))

	if len(matched) != 2 || len(unmatched) != 2 {
		t.Fatalf("group counts = %d matched, %d unmatched; want 2,2", len(matched), len(unmatched))
	}
	matchedSecond := matched[1]
	unmatchedSecond := unmatched[1]
	if slices.Equal(matchedSecond.Features, unmatchedSecond.Features) {
		t.Fatalf("generated match did not change second group features: %q", matchedSecond.Features)
	}
	if !slices.Contains(matchedSecond.Features, "m0/0") {
		t.Fatalf("second group lacks most-recent relative match m0/0: %q", matchedSecond.Features)
	}

	// Same relational pattern with different absolute values and history.
	other := recurrentMoETestMemory(t, tok, "abcdefgh7hgfedcba\nabcdefgh9hgfedcba")
	otherMatched := other.groups(recurrentMoETestIDs(t, tok, "9"))
	for i := range matched {
		if !slices.Equal(matched[i].Features, otherMatched[i].Features) {
			t.Fatalf("relational group %d differs under value renaming:\n%q\n%q",
				i, matched[i].Features, otherMatched[i].Features)
		}
	}
}

func TestRecurrentMoENumberRepeatedHistoryAndSpansCollapse(t *testing.T) {
	tok := recurrentMoETestTokenizer(t)
	mem := recurrentMoETestMemory(t, tok,
		"abcdefgh5hgfedcba\nabcdefgh5hgfedcba\nabcdefgh5hgfedcba")

	once := mem.groups(recurrentMoETestIDs(t, tok, "5"))
	repeated := mem.groups(recurrentMoETestIDs(t, tok, "5a5a5"))
	empty := mem.groups(nil)

	for name, groups := range map[string][]recurrentMoENumberGroup{
		"once": once, "repeated": repeated, "empty": empty,
	} {
		if len(groups) != 1 {
			t.Fatalf("%s: groups = %d, want 1", name, len(groups))
		}
		if groups[0].Count != 3 || len(groups[0].members) != 3 {
			t.Fatalf("%s: count/members = %d/%d, want 3/3", name, groups[0].Count, len(groups[0].members))
		}
	}
	if !slices.Equal(once[0].Features, repeated[0].Features) {
		t.Fatalf("repeated history changed features:\n%q\n%q", once[0].Features, repeated[0].Features)
	}
	if !slices.Equal(once[0].members, repeated[0].members) {
		t.Fatalf("repeated history changed members: %v vs %v", once[0].members, repeated[0].members)
	}
	if !slices.Equal(once[0].Features, empty[0].Features) {
		t.Fatalf("recent-history fallback changed features:\n%q\n%q", once[0].Features, empty[0].Features)
	}
}

func TestRecurrentMoENumberLocateUsesSourceRelation(t *testing.T) {
	tok := recurrentMoETestTokenizer(t)
	mem := recurrentMoETestMemory(t, tok, "a1b2c3")
	groups := mem.groups(nil)

	got, err := mem.locate(groups, 1, "2")
	if err != nil {
		t.Fatal(err)
	}
	if got < 0 || !slices.Contains(groups[got].members, 1) {
		t.Fatalf("locate(1,2) = group %d, want group containing span 1", got)
	}
	if got, err := mem.locate(groups, 0, "not-present"); got != -1 || err != nil {
		t.Fatalf("locate(0,...) = %d, %v; want -1, nil", got, err)
	}
	if _, err := mem.locate(groups, 2, "3"); err == nil || !strings.Contains(err.Error(), "teacher source 2") {
		t.Fatalf("locate(2,3) error = %v, want missing first-span source", err)
	}
	if _, err := mem.locate(groups, 1, "9"); err == nil {
		t.Fatal("locate(1,9) unexpectedly succeeded")
	}

	ambiguous := recurrentMoETestMemory(t, tok, "a1b2\na1b2")
	if _, err := ambiguous.locate(ambiguous.groups(nil), 1, "2"); err == nil ||
		!strings.Contains(err.Error(), "ambiguous") {
		t.Fatalf("duplicate source/value error = %v, want ambiguous", err)
	}
}

func TestRecurrentMoEEvidenceLoRA(t *testing.T) {
	a := &recurrentMoEEvidenceAdapter{Version: 1, Revision: "rev", Hidden: 2, A: [][]float32{{1, 2}, {3, 4}, {5, 6}, {7, 8}}, B: make([][]float32, 10)}
	for i := range a.B {
		a.B[i] = []float32{1, 0, -1, 2}
	}
	if a.validate("wrong", 2) == nil || a.validate("rev", 20) == nil {
		t.Fatal("accepted mismatched base")
	}
	if err := a.validate("rev", 2); err != nil {
		t.Fatal(err)
	}
	a.Keys = []string{"bias"}
	a.W = [][]float32{{1, 2}}
	if err := a.validate("rev", 2); err != nil {
		t.Fatalf("hidden-only attention: %v", err)
	}
	a.Query = []string{"extra"}
	if a.validate("rev", 2) == nil {
		t.Fatal("accepted a missing query column")
	}
	a.Query = nil
	logits := make([]float32, 34)
	a.project([]float32{2, 1}, logits)
	for i, x := range logits {
		want := float32(0)
		if recurrentMoEDigit(int32(i)) {
			want = 4 - 16 + 44
		}
		if x != want {
			t.Fatalf("row %d got %v want %v", i, x, want)
		}
	}
	a.B[0][0] = float32(math.NaN())
	if a.validate("rev", 2) == nil {
		t.Fatal("non-finite matrix accepted")
	}
	a.B[0] = []float32{1}
	if a.validate("rev", 2) == nil {
		t.Fatal("invalid shape accepted")
	}
}

func TestRecurrentMoEEvidenceMixture(t *testing.T) {
	r := recurrentMoENumberReadout{null: 1, weights: map[string]float64{"123": 0.1}}
	logits := make([]float32, 32)
	r.mix(logits, "")
	if !slices.Equal(logits, make([]float32, 32)) {
		t.Fatal("null modified logits")
	}
	r.null = 0.01
	r.weights = map[string]float64{"123": 0.9, "129": 0.1}
	r.mix(logits, "12")
	if logits[recurrentMoEZero+3] <= logits[recurrentMoEZero+9] || logits[0] != 0 {
		t.Fatal("wrong next digit")
	}
	clear(logits)
	r.mix(logits, "123")
	if logits[recurrentMoEZero] >= 0 || logits[0] != 0 {
		t.Fatal("terminal did not preserve punctuation")
	}
	for _, x := range logits {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			t.Fatal("unstable mixture")
		}
	}
}

func TestRecurrentMoEEvidenceHiddenQuery(t *testing.T) {
	tok := recurrentMoETestTokenizer(t)
	mem := recurrentMoETestMemory(t, tok, "a123b\nc456d")
	key := mem.kinds[mem.spans[0].kind][8]
	r := recurrentMoENumberReadout{adapter: &recurrentMoEEvidenceAdapter{Hidden: 2, keyIDs: map[string]int{key: 0}, W: [][]float32{{4, 0}}}, memory: mem}
	r.attend([]float32{1, 0}, nil)
	if r.weights["123"] <= r.weights["456"] {
		t.Fatal("native query did not prefer the first span")
	}
	r.attend([]float32{-1, 0}, nil)
	if r.weights["123"] >= r.weights["456"] {
		t.Fatal("hidden state did not affect attention")
	}
}
