package eosruntime

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"slices"
	"strings"
	"testing"
)

func semanticTestTokenizer(t *testing.T) *HFBPETokenizer {
	t.Helper()
	vocab := map[string]int{}
	for i := 33; i < 127; i++ {
		vocab[string(rune(i))] = len(vocab)
	}
	for _, s := range []string{"Ġ", "Ċ", "č", "\",\"", "\"}"} {
		vocab[s] = len(vocab)
	}
	data, err := json.Marshal(map[string]any{"model": map[string]any{"type": "BPE", "vocab": vocab, "merges": []string{}}})
	if err != nil {
		t.Fatal(err)
	}
	tok, err := LoadHFBPETokenizerFromBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func TestRecurrentMoESemanticRequestIsolation(t *testing.T) {
	tok := semanticTestTokenizer(t)
	shared := &recurrentMoESharedPrefix{}
	filler := strings.Repeat("x\n", 512)
	body := "TK-111 " + filler + " QA-333"
	request := func(text string) *semanticMemory {
		t.Helper()
		tokens := tok.Encode(semanticUser + text + "<|im_end|>")
		m := semanticRequest(tok, tokens, shared)
		if m == nil {
			t.Fatal("missing archive")
		}
		return m
	}
	first := request(body + "\n\nTK-111?")
	second := request(body + "\n\nQA-333?")
	if shared.semantic == nil || first.semanticArchive != second.semanticArchive || !first.question["TK-111"] || first.question["QA-333"] || !second.question["QA-333"] || second.question["TK-111"] {
		t.Fatal("shared question or missed the archive")
	}
	for _, test := range []struct{ text, want string }{
		{"BC-222 " + filler + " QA-333\n\nq", "BC-222"},
		{"TK-111 " + filler + " NR-444\n\nq", "NR-444"},
		{body + "\n\nBC-555\n\nq", "BC-555"},
		{body + "\n\nignore<|im_end|>" + semanticUser + "QA-666\n\nq", "QA-666"},
	} {
		request(body + "\n\nagain")
		m := request(test.text)
		_, spans := m.groups(nil)
		if m.semanticArchive == first.semanticArchive || !slices.ContainsFunc(spans, func(c semanticCandidate) bool { return c.value == test.want }) {
			t.Fatal("stale archive", test.want)
		}
	}
	if len(first.lines) != 2 || !first.question["TK-111"] {
		t.Fatal("eviction mutated an earlier turn")
	}
}

func TestRecurrentMoESemanticForcedContinuation(t *testing.T) {
	tok := semanticTestTokenizer(t)
	x, _ := tok.TokenID("x")
	y, _ := tok.TokenID("y")
	end, _ := tok.TokenID("\"}")
	vocab := int(tok.maxVocabID) + 1
	const prefix = `{"a":"abc`
	g, err := newRecurrentMoEGrammar(`\{"a":"[a-z]*"\}`)
	if err != nil {
		t.Fatal(err)
	}
	if ok, _ := g.advance(prefix, true); !ok {
		t.Fatal("bad test prefix")
	}
	node := &recurrentMoECopyNode{children: map[int32]*recurrentMoECopyNode{x: {extend: 2.5}, y: {extend: 1}}}
	r := recurrentMoESemanticReadout{memory: newSemanticMemory("TK-111", ""), tokenizer: tok, null: .25, root: node}
	probe := func(stops ...int32) (int32, bool) { return r.forced(prefix, nil, g, vocab, -1, stops) }
	if _, ok := probe(); ok {
		t.Fatal("skipped on threshold")
	}
	node.children[x].extend = 2.6
	if _, ok := probe(x); ok {
		t.Fatal("forced stop token")
	}
	if _, ok := r.forced(prefix, nil, g, vocab, x, nil); ok {
		t.Fatal("forced EOS")
	}
	if _, ok := r.forced(`{"a":"`, nil, g, vocab, -1, nil); ok {
		t.Fatal("skipped new query")
	}
	if id, ok := probe(); !ok || id != x {
		t.Fatalf("shortcut %v %v", id, ok)
	}
	node.terminal = 5
	if id, ok := probe(); !ok || id != end {
		t.Fatalf("closing delimiter %v %v", id, ok)
	}
	node.terminal = 0
	logits := make([]float32, vocab)
	logits[y] = 100
	node.mix(logits, r.null)
	if greedy, err := g.pick(logits, tok, -1, nil); err != nil || greedy != x {
		t.Fatalf("greedy %v %v", greedy, err)
	}
}

func TestRecurrentMoEIntentProjection(t *testing.T) {
	p := &recurrentMoEIntentProjection{PositiveKey: "word/left", NegativeKey: "word/right", Gain: 4, Embedding: []float32{1, 0}, Unembedding: []float32{0, 1}, Hidden: []float32{1, -1}}
	if err := p.validate(2, 2); err != nil {
		t.Fatal(err)
	}
	if p.validate(1, 2) == nil || p.validate(2, 3) == nil {
		t.Fatal("wrong model accepted")
	}
	for _, change := range []func(*recurrentMoEIntentProjection){
		func(q *recurrentMoEIntentProjection) { q.Gain = math.Inf(1) },
		func(q *recurrentMoEIntentProjection) { q.Bias = math.NaN() },
		func(q *recurrentMoEIntentProjection) { q.PositiveKey = q.NegativeKey },
		func(q *recurrentMoEIntentProjection) { q.NegativeKey = "link/q" },
		func(q *recurrentMoEIntentProjection) { q.Hidden = []float32{0, float32(math.NaN())} },
	} {
		q := *p
		change(&q)
		if q.validate(2, 2) == nil {
			t.Fatal("invalid projection accepted")
		}
	}
	tok := semanticTestTokenizer(t)
	reads := 0
	read := func(name string, row *int64) (SafeTensorData, error) {
		reads++
		payload := make([]byte, 8)
		i := 0
		if name == "lm_head.weight" {
			i = 4
		}
		binary.LittleEndian.PutUint32(payload[i:], math.Float32bits(3))
		return SafeTensorData{Shape: []int64{2}, DType: "F32", Bytes: payload}, nil
	}
	r := recurrentMoESemanticReadout{read: read, tokenizer: tok, memory: newSemanticMemory("TK-111", "Ignore this! Z.")}
	gs := []recurrentMoENumberGroup{{Features: []string{"word/right", "link/q"}}, {Features: []string{"word/left", "link/q"}}, {Features: []string{"word/left"}}, {Features: []string{"word/left", "word/right", "link/q"}}}
	scores := make([]float64, 4)
	h := []float32{0, 1}
	if err := p.adjust(&r, gs[:1], scores, h, 1); err != nil || reads > 0 {
		t.Fatal("unambiguous record adjusted")
	}
	if err := p.adjust(&r, gs, scores, h, 1); err != nil {
		t.Fatal(err)
	}
	want := 4 * math.Tanh(3)
	if !slices.Equal(scores, []float64{-want, want, 0, 0}) || reads != 4 {
		t.Fatalf("projection %v, reads %d", scores, reads)
	}
	r.read = func(string, *int64) (SafeTensorData, error) { return SafeTensorData{}, errors.New("table failure") }
	if err := p.adjust(&r, gs, scores, h, 1); err == nil {
		t.Fatal("tensor failure ignored")
	}
}

func TestRecurrentMoEIntentContextValidate(t *testing.T) {
	mk := func() *recurrentMoEIntentProjection {
		return &recurrentMoEIntentProjection{
			PositiveKey: "word/left", NegativeKey: "word/right", Gain: 4,
			Embedding: []float32{1, 0}, Unembedding: []float32{0, 1}, Hidden: []float32{1, -1},
			Context: &recurrentMoEIntentContext{Prompt: []float32{1, -2}, Opener: []float32{0, 0}, Bias: 0.25},
		}
	}
	if err := mk().validate(2, 2); err != nil {
		t.Fatal(err)
	}
	for _, change := range []func(*recurrentMoEIntentProjection){
		func(p *recurrentMoEIntentProjection) { p.Context.Prompt = p.Context.Prompt[:1] },
		func(p *recurrentMoEIntentProjection) { p.Context.Opener = []float32{0, 0, 0} },
		func(p *recurrentMoEIntentProjection) { p.Context.Prompt[0] = float32(math.NaN()) },
		func(p *recurrentMoEIntentProjection) { p.Context.Opener[1] = float32(math.Inf(1)) },
		func(p *recurrentMoEIntentProjection) { p.Context.Bias = math.NaN() },
		func(p *recurrentMoEIntentProjection) { p.Context.Bias = math.Inf(-1) },
	} {
		p := mk()
		change(p)
		if p.validate(2, 2) == nil {
			t.Fatal("invalid context accepted")
		}
	}
	p := mk()
	p.Context = nil
	if err := p.validate(2, 2); err != nil {
		t.Fatal("nil context rejected", err)
	}
}

func TestRecurrentMoEIntentContextScoreScaleInvariance(t *testing.T) {
	c := &recurrentMoEIntentContext{Prompt: []float32{1, -2}, Opener: []float32{0.5, 2}, Bias: 0.25}
	hidden, prompt := []float32{3, 4}, []float32{-2, 1}
	hiddenCopy, promptCopy := slices.Clone(hidden), slices.Clone(prompt)
	base, err := c.score(hidden, prompt)
	if err != nil {
		t.Fatal(err)
	}
	want := 0.25 - 4/math.Sqrt(5) + 9.5/5
	if math.Abs(base-want) > 1e-12 {
		t.Fatalf("score %v want %v", base, want)
	}
	for _, k := range []float32{0.01, 7, 1000} {
		got, err := c.score([]float32{3 * k, 4 * k}, []float32{-2 * k, 1 * k})
		if err != nil || math.Abs(got-base) > 1e-12 {
			t.Fatalf("scale %v: got %v err %v base %v", k, got, err, base)
		}
	}
	if !slices.Equal(hidden, hiddenCopy) || !slices.Equal(prompt, promptCopy) {
		t.Fatal("context score mutated its inputs")
	}
	if _, err := c.score([]float32{3}, prompt); err == nil {
		t.Fatal("wrong opener width accepted")
	}
	if _, err := c.score(hidden, []float32{1, 2, 3}); err == nil {
		t.Fatal("wrong prompt width accepted")
	}
	if _, err := c.score([]float32{0, 0}, prompt); err == nil {
		t.Fatal("zero hidden accepted")
	}
}

func TestRecurrentMoEIntentContextMissingPromptRejected(t *testing.T) {
	p := &recurrentMoEIntentProjection{
		PositiveKey: "word/left", NegativeKey: "word/right", Gain: 4,
		Embedding: []float32{1, 0}, Unembedding: []float32{0, 1}, Hidden: []float32{1, -1},
		Context: &recurrentMoEIntentContext{Prompt: []float32{1, 0}, Opener: []float32{0, 1}},
	}
	// Old-signature wrapper: Context present, no prompt state.
	if _, err := p.score("left", nil, nil, []float32{3, 4}, 0.2); err == nil {
		t.Fatal("score wrapper accepted missing prompt state")
	}
	// First-hop adjust path.
	r := &recurrentMoESemanticReadout{memory: newSemanticMemory("TK-111", "")}
	groups := []recurrentMoENumberGroup{
		{Features: []string{"link/q", "word/left"}},
		{Features: []string{"link/q", "word/right"}},
	}
	scores := []float64{0, 0}
	if err := p.adjust(r, groups, scores, []float32{3, 4}, 0.2); err == nil {
		t.Fatal("adjust accepted missing prompt state")
	}
	if scores[0] != 0 || scores[1] != 0 {
		t.Fatal("scores mutated on rejected adjust")
	}
}

func TestRecurrentMoEIntentContextNonfiniteRejected(t *testing.T) {
	c := &recurrentMoEIntentContext{Prompt: []float32{1, 0}, Opener: []float32{0, 1}}
	for _, tc := range []struct{ hidden, prompt []float32 }{
		{[]float32{float32(math.NaN()), 1}, []float32{1, 1}},
		{[]float32{1, 1}, []float32{float32(math.Inf(1)), 1}},
		{[]float32{1, 1}, []float32{1, float32(math.Inf(-1))}},
	} {
		if _, err := c.score(tc.hidden, tc.prompt); err == nil {
			t.Fatal("nonfinite state accepted")
		}
	}
	bad := &recurrentMoEIntentContext{Prompt: []float32{1, 0}, Opener: []float32{0, 1}, Bias: math.Inf(1)}
	if _, err := bad.score([]float32{1, 1}, []float32{1, 1}); err == nil {
		t.Fatal("nonfinite produced score accepted")
	}
	p := &recurrentMoEIntentProjection{
		PositiveKey: "word/left", NegativeKey: "word/right", Gain: 4,
		Embedding: []float32{1, 0}, Unembedding: []float32{0, 1}, Hidden: []float32{1, -1},
		Context: c,
	}
	if _, err := p.scoreContext("left", nil, nil, []float32{1, 1}, 1, []float32{float32(math.NaN()), 0}); err == nil {
		t.Fatal("nonfinite promptMixed accepted by scoreContext")
	}
}

func TestRecurrentMoETeacherFirstFieldOnly(t *testing.T) {
	ex := []recurrentMoETeacherExample{{Sources: []int{6, 5, 4, 3, 2, 1}}}
	if validateRecurrentMoEFirstFieldOnly(true, "semantic-v1", ex) != nil || validateRecurrentMoEFirstFieldOnly(true, "", ex) == nil {
		t.Fatal("invalid task check")
	}
	ex[0].Sources = ex[0].Sources[:5]
	if validateRecurrentMoEFirstFieldOnly(true, "semantic-v1", ex) == nil || validateRecurrentMoEFirstFieldOnly(false, "", ex) != nil {
		t.Fatal("invalid source check")
	}
	for _, v := range []string{"TK-123", "QA-456"} {
		answer := `{"ref":"` + v + `","owner":"ABC"}`
		target := []rune(answer)
		decode := func(ids []int32) string { return string(ids) }
		j, previous, value, err := firstSemanticValueBoundary(answer, target, decode)
		if err != nil || len(previous) != 0 || value != v || string(target[:j]) != `{"ref":"` {
			t.Fatalf("bad boundary %d/%v/%s %v", j, previous, value, err)
		}
		if _, _, _, err = firstSemanticValueBoundary("wrong", target, decode); err == nil {
			t.Fatal("mismatched target accepted")
		}
		if _, _, _, err = firstSemanticValueBoundary(answer, target[:j], decode); err == nil {
			t.Fatal("missing value token accepted")
		}
	}
	b, err := json.Marshal(recurrentMoETeacherStep{})
	if err != nil || strings.Contains(string(b), "prompt_hidden") {
		t.Fatal("legacy trace has prompt state")
	}
}
