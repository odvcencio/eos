package eosruntime

import (
	"math"
	"slices"
	"strings"
	"testing"
)

func spanPairsForTest(line string) [][2]string {
	var out [][2]string
	for _, s := range semanticSpans(line) {
		out = append(out, [2]string{s.kind, s.value})
	}
	return out
}

func TestRecurrentMoESemanticDetectionMixedLayouts(t *testing.T) {
	want := [][2]string{
		{"date", "2026-01-15"},
		{"ref", "TASK-42"},
		{"symbol", "eosruntime.semanticSpans"},
		{"symbol", "ns::Thing"},
		{"title", "Alice Johnson"},
	}
	table := "| 2026-01-15 | TASK-42 | eosruntime.semanticSpans | ns::Thing | Alice Johnson |"
	jsonl := `{"when":"2026-01-15","ref":"TASK-42","code":"eosruntime.semanticSpans","alt":"ns::Thing","who":"Alice Johnson"}`
	if got := spanPairsForTest(table); !slices.Equal(got, want) {
		t.Fatalf("table spans = %v, want %v", got, want)
	}
	if got := spanPairsForTest(jsonl); !slices.Equal(got, want) {
		t.Fatalf("JSONL spans = %v, want %v", got, want)
	}
}

func TestRecurrentMoESemanticQuotedPunctuationExcluded(t *testing.T) {
	got := spanPairsForTest(`("2026-01-15"), ['TASK-42']; "Alice Johnson," eosruntime.semanticSpans.`)
	want := [][2]string{
		{"date", "2026-01-15"},
		{"ref", "TASK-42"},
		{"title", "Alice Johnson"},
		{"symbol", "eosruntime.semanticSpans"},
	}
	if !slices.Equal(got, want) {
		t.Fatalf("spans = %v, want %v", got, want)
	}
}

func TestRecurrentMoESemanticPromptOnlyLastUserCandidates(t *testing.T) {
	prompt := "<|im_start|>system\nschema 1999-12-31<|im_end|>\n" +
		"<|im_start|>user\n| 2000-01-01 |\n\nold?<|im_end|>\n" +
		"<|im_start|>user\n| Alice Johnson | 2026-01-15 |\n\nWhen?<|im_end|>"
	m := semanticPrompt(prompt)
	if m == nil {
		t.Fatal("semanticPrompt returned nil")
	}
	_, candidates := m.groups(nil)
	var vals []string
	for _, c := range candidates {
		vals = append(vals, c.value)
	}
	if !slices.Equal(vals, []string{"Alice Johnson", "2026-01-15"}) {
		t.Fatalf("candidates = %v, want only last user message", vals)
	}
}

func mixProbs(t *testing.T, logits []float32) []float64 {
	t.Helper()
	hi := float64(logits[0])
	for _, x := range logits[1:] {
		if float64(x) > hi {
			hi = float64(x)
		}
	}
	var sum float64
	out := make([]float64, len(logits))
	for i, x := range logits {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			t.Fatalf("logit %d is not finite: %v", i, x)
		}
		out[i] = math.Exp(float64(x) - hi)
		sum += out[i]
	}
	for i := range out {
		out[i] /= sum
	}
	return out
}

func wantProbs(t *testing.T, got []float64, want []float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("len(got)=%d len(want)=%d", len(got), len(want))
	}
	for i := range want {
		if math.Abs(got[i]-want[i]) > 1e-6 {
			t.Errorf("p[%d]=%v want %v (all got=%v want=%v)", i, got[i], want[i], got, want)
		}
	}
}

// Exact ratio: D=1 (null .5 + terminal .5), E0=2, E1=1, M=3.
// P' = [(1/3+2)/4, (1/3+1)/4, (1/3)/4] = [7/12, 1/3, 1/12].
func TestRecurrentMoECopyNodeMixExactProbabilityRatio(t *testing.T) {
	node := &recurrentMoECopyNode{
		terminal: 0.5,
		children: map[int32]*recurrentMoECopyNode{
			0: {extend: 2},
			1: {extend: 1},
		},
	}
	logits := []float32{0, 0, 0}
	node.mix(logits, 0.5)
	wantProbs(t, mixProbs(t, logits), []float64{7.0 / 12, 1.0 / 3, 1.0 / 12})
}

func TestRecurrentMoESemanticCursor(t *testing.T) {
	for _, s := range []string{`{"a":null,"b":"`, `{"n":4,"b":"`, `{"a":"z"}`, `{"a":"z","b":"open`, `{"a":["x"],"b":"`, `{"a":"z"}{"b":"`} {
		if _, ok := semanticHistory(s); ok {
			t.Errorf("unexpected field in %q", s)
		}
	}
	history, ok := semanticHistory(`{"ignored":"say \"hi\"","x":"Beta Park","y":"`)
	if !ok || !slices.Equal(history, []string{`say "hi"`, "Beta Park"}) {
		t.Fatalf("bad history: %v", history)
	}
}

func TestRecurrentMoESemanticDelimiterAndCopyEnd(t *testing.T) {
	tok, err := LoadHFBPETokenizerFromBytes([]byte(`{"model":{"type":"BPE",
		"vocab":{"\"":0,":":1,"\":":2,"\":\"":3,"\"[":4,"\",\"":5,"\"}":6,"[":7},
		"merges":[["\"",":"],["\":","\""],["\"","["]]}}`))
	if err != nil {
		t.Fatal(err)
	}
	g, err := newRecurrentMoEGrammar(`\{"a":"[^"]*","b":"[^"]*"\}`)
	if err != nil {
		t.Fatal(err)
	}
	r := recurrentMoESemanticReadout{tokenizer: tok, memory: newSemanticMemory("QA-123", ""), null: 0.25}
	const prefix = `{"a`
	if ok, _ := g.advance(prefix, true); !ok {
		t.Fatal("bad prefix")
	}
	logits := []float32{0, 1, 30, 1, 50, 0, 0, 0}
	if err := r.apply(nil, logits, prefix, nil, g); err != nil {
		t.Fatal(err)
	}
	if id, err := g.pick(logits, tok, -1, nil); err != nil || id != 3 {
		t.Fatalf("grammar split the string opener: %d, %v", id, err)
	}
	if _, ok := semanticDelimiter(prefix+`":"`, tok, g); ok {
		t.Fatal("chose value text from the grammar")
	}
	node := &recurrentMoECopyNode{terminal: 1, children: map[int32]*recurrentMoECopyNode{7: {extend: 0.75}}}
	if _, ok := r.closeToken(node, 8, g); ok {
		t.Fatal("truncated an ambiguous copy")
	}
	node.children[7].extend = 0.5
	if id, ok := r.closeToken(node, 8, g); !ok || id != 5 {
		t.Fatalf("first end token %d, %v", id, ok)
	}
	if ok, _ := g.advance(`QA-123","b":"Bob Smith`, true); !ok {
		t.Fatal("delimiter probe changed grammar")
	}
	if id, ok := r.closeToken(node, 8, g); !ok || id != 6 {
		t.Fatalf("last end token %d, %v", id, ok)
	}
	if _, ok := r.closeToken(node, 6, g); ok {
		t.Fatal("selected a delimiter outside the vocabulary")
	}
}

func TestRecurrentMoESemanticRelations(t *testing.T) {
	archive := "| Alice Johnson | 2026-01-15 |\n| Bob Smith | 2027-02-03 |"
	mem := newSemanticMemory(archive, "")
	groups, _ := mem.groups(nil)
	if len(groups) != 2 || groups[0].Count != 2 || groups[1].Count != 2 {
		t.Fatal("equivalent spans should share scores")
	}
	var step recurrentMoETeacherStep
	if err := mem.align(&step, nil, 1, "2026-01-15"); err == nil {
		t.Fatal("ambiguous positive")
	}
	if err := mem.align(&step, []string{"Alice Johnson"}, 1, "2026-01-15"); err != nil {
		t.Fatal(err)
	}
	keys := step.Groups[step.Positive].Features
	if !slices.Contains(keys, "link/p0") || slices.Contains(keys, "self/p0") {
		t.Fatal(keys)
	}
	for _, k := range keys {
		if strings.Contains(k, "alice") || strings.Contains(k, "2026") {
			t.Fatalf("raw value in key: %q", k)
		}
	}
	if err := mem.align(&step, []string{"Alice Johnson"}, 2, "2026-01-15"); err == nil {
		t.Fatal("wrong source accepted")
	}
}

func TestRecurrentMoESemanticVersionAndAbstention(t *testing.T) {
	a := recurrentMoEEvidenceAdapter{Version: 2, Revision: "v", Hidden: 2, Keys: []string{"kind/date"}, W: [][]float32{{1, 2}}}
	if err := a.validate("v", 2); err != nil {
		t.Fatal(err)
	}
	a.Query = []string{"label"}
	if a.validate("v", 2) == nil {
		t.Fatal("semantic head accepted extra query")
	}
	for _, null := range []float64{0.5, 2} {
		n := recurrentMoECopyNode{terminal: 0.5, children: map[int32]*recurrentMoECopyNode{1: {extend: 1}, 100: {extend: 10}}}
		logits := []float32{1, -3}
		n.mix(logits, null)
		if !slices.Equal(logits, []float32{1, -3}) {
			t.Fatal(logits)
		}
	}
}
