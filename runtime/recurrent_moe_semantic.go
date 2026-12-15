package eosruntime

import (
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"regexp/syntax"
	"slices"
	"strconv"
	"strings"
)

// Recognize lexical shapes, independent of any field name or record layout.
// Match positions are byte offsets. JSON quotes and Markdown delimiters are
// outside the match so a value has the same representation in either format.
var semanticLexemes = regexp.MustCompile(`\b(?:(\d{4}[-/]\d{1,2}[-/]\d{1,2})|([a-zA-Z]{1,12}[-_]\d[a-zA-Z0-9_-]*)|([a-zA-Z_][a-zA-Z0-9_]*(?:(?:\.|::)[a-zA-Z_][a-zA-Z0-9_]*)+)|([A-Z][a-z]+(?:[ '-][A-Z][a-z]+){1,3}))\b`)
var semanticWords = regexp.MustCompile(`[a-zA-Z]{2,32}`)

type semanticSpan struct {
	start, end  int
	kind, value string
	base        int
}

func semanticSpans(line string) []semanticSpan {
	var spans []semanticSpan
	for _, m := range semanticLexemes.FindAllStringSubmatchIndex(line, -1) {
		for i, kind := range []string{"date", "ref", "symbol", "title"} {
			if m[2+2*i] >= 0 {
				spans = append(spans, semanticSpan{start: m[0], end: m[1], kind: kind, value: line[m[0]:m[1]]})
				break
			}
		}
	}
	return spans
}

// A record carries masked lexical context and the types of all its spans.
// Only the copy distribution sees raw values. The feature vocabulary sees
// equality with the question and prior outputs, never the values themselves.
type semanticLine struct {
	number int
	spans  []semanticSpan
}

// The archive has no question or generated history. A shared serving slot
// can hold one immutable archive while each turn owns its own readout.
type semanticArchive struct {
	lines   []semanticLine
	bases   [][]string
	encoded [][]int32
}

type semanticMemory struct {
	*semanticArchive
	question map[string]bool
	text     string
}

func (a *semanticArchive) ask(question string) *semanticMemory {
	m := &semanticMemory{semanticArchive: a, text: question, question: make(map[string]bool)}
	for _, s := range semanticSpans(question) {
		m.question[s.value] = true
	}
	return m
}

func newSemanticMemory(archive, question string) *semanticMemory {
	return parseSemanticArchive(archive, nil).ask(question)
}

func parseSemanticArchive(archive string, tok *HFBPETokenizer) *semanticArchive {
	m := &semanticArchive{}
	templates := make(map[string]int)
	encoded := make(map[string][]int32)
	n := 0
	for line := range strings.SplitSeq(archive, "\n") {
		n++
		spans := semanticSpans(line)
		if len(spans) == 0 {
			continue
		}
		var keys []string
		words := func(s string) {
			if len(keys) >= 32 {
				return
			}
			for _, w := range semanticWords.FindAllString(s, 32-len(keys)) {
				keys = append(keys, "word/"+strings.ToLower(w))
			}
		}
		pos := 0
		for _, s := range spans {
			words(line[pos:s.start])
			keys = append(keys, "has/"+s.kind)
			pos = s.end
		}
		words(line[pos:])
		slices.Sort(keys)
		keys = slices.Compact(keys)
		sig := strings.Join(keys, " ")
		for i, s := range spans {
			name := sig + " kind/" + s.kind
			id, ok := templates[name]
			if !ok {
				id = len(m.bases)
				templates[name] = id
				m.bases = append(m.bases, append(slices.Clone(keys), "kind/"+s.kind))
			}
			spans[i].base = id
			if tok != nil {
				ids, ok := encoded[s.value]
				if !ok {
					ids = tok.Encode(s.value)
					encoded[s.value] = ids
				}
				m.encoded = append(m.encoded, ids)
			}
		}
		m.lines = append(m.lines, semanticLine{n, spans})
	}
	return m
}

const semanticUser = "<|im_start|>user\n"

func semanticParts(prompt string) (archive, question string, end int) {
	begin := strings.LastIndex(prompt, semanticUser)
	if begin < 0 {
		return
	}
	begin += len(semanticUser)
	body, _, _ := strings.Cut(prompt[begin:], "<|im_end|>")
	i := strings.LastIndex(body, "\n\n")
	if i < 0 {
		return
	}
	return body[:i], body[i+2:], begin + i + 2
}

func semanticPrompt(prompt string) *semanticMemory {
	archive, question, end := semanticParts(prompt)
	if end == 0 {
		return nil
	}
	return newSemanticMemory(archive, question)
}

// Verify the complete prefix up through the blank line, including any BPE
// token that straddles the archive boundary. A miss decodes the full prompt.
// Prefix access is serialized by recurrentMoESharedPrefix.active. Suspended turns
// retain their own memory when another question replaces the cache.
type semanticPrefix struct {
	tok     *HFBPETokenizer
	ids     []int32
	tail    string
	archive *semanticArchive
}

func semanticRequest(tok *HFBPETokenizer, prompt []int32, shared *recurrentMoESharedPrefix) *semanticMemory {
	if shared != nil {
		c := shared.semantic
		if c != nil && c.tok == tok && len(prompt) >= len(c.ids) && slices.Equal(c.ids, prompt[:len(c.ids)]) {
			suffix := tok.DecodeWithOptions(prompt[len(c.ids):], false)
			if rest, ok := strings.CutPrefix(suffix, c.tail); ok && !strings.Contains(rest, semanticUser) {
				q, _, _ := strings.Cut(rest, "<|im_end|>")
				if !strings.HasPrefix(q, "\n") && !strings.Contains(q, "\n\n") {
					return c.archive.ask(q)
				}
			}
		}
	}
	text := tok.DecodeWithOptions(prompt, false)
	archive, q, end := semanticParts(text)
	if end == 0 {
		return nil
	}
	// Lexemes are substrings. Keep the backing storage of a shared archive
	// independent of the previous user question and the chat envelope.
	if shared != nil && len(prompt) > 512 {
		archive = strings.Clone(archive)
	}
	a := parseSemanticArchive(archive, tok)
	if shared != nil && len(prompt) > 512 {
		cut := len(prompt) - 512
		suffix := tok.DecodeWithOptions(prompt[cut:], false)
		start := len(text) - len(suffix)
		if start >= 0 && start <= end && strings.HasSuffix(text, suffix) {
			shared.semantic = &semanticPrefix{tok, slices.Clone(prompt[:cut]), strings.Clone(text[start:end]), a}
		}
	}
	return a.ask(q)
}

type semanticCandidate struct {
	line  int
	value string
}

// Groups share an attention score per occurrence. The count participates in
// the training softmax. Each member receives its own mass at inference.
func (m *semanticMemory) groups(previous []string) ([]recurrentMoENumberGroup, []semanticCandidate) {
	return m.groupSpans(previous, true)
}

func (m *semanticMemory) groupSpans(previous []string, collect bool) ([]recurrentMoENumberGroup, []semanticCandidate) {
	// Keys are generated once per distinct (lexical template, line links,
	// self links), in the same order as the teacher's original feature list.
	const question = 1 << 8
	type signature struct {
		base       int
		line, self uint16
	}
	seen := make(map[signature]int)
	prior := make(map[string]uint16, 8)
	for i := 0; i < min(8, len(previous)); i++ {
		value := previous[len(previous)-1-i]
		if prior[value] == 0 {
			prior[value] = 1 << i
		}
	}
	var groups []recurrentMoENumberGroup
	var candidates []semanticCandidate
	var links []uint16
	index := 0
	for _, line := range m.lines {
		links = links[:0]
		var matched uint16
		for _, s := range line.spans {
			mask := prior[s.value]
			if m.question[s.value] {
				mask |= question
			}
			links = append(links, mask)
			matched |= mask
		}
		for i, s := range line.spans {
			sig := signature{s.base, matched, links[i]}
			j, ok := seen[sig]
			if !ok {
				j = len(groups)
				seen[sig] = j
				keys := slices.Clone(m.bases[s.base])
				for i := range 8 {
					if matched&(1<<i) != 0 {
						keys = append(keys, "link/p"+strconv.Itoa(i))
					}
				}
				if matched&question != 0 {
					keys = append(keys, "link/q")
				}
				if sig.self&question != 0 {
					keys = append(keys, "self/q")
				}
				for i := range 8 {
					if sig.self&(1<<i) != 0 {
						keys = append(keys, "self/p"+strconv.Itoa(i))
					}
				}
				groups = append(groups, recurrentMoENumberGroup{Features: keys})
			}
			groups[j].Count++
			groups[j].members = append(groups[j].members, index)
			if collect {
				candidates = append(candidates, semanticCandidate{line.number, s.value})
			}
			index++
		}
	}
	return groups, candidates
}

// semanticHistory detects an opening string value in a compact JSON object.
// Read the prior values in output order. Field names never enter the keys.
func semanticHistory(prefix string) ([]string, bool) {
	if !strings.HasSuffix(prefix, `":"`) {
		return nil, false
	}
	dec := json.NewDecoder(strings.NewReader(prefix + `"}`))
	if tok, err := dec.Token(); err != nil || tok != json.Delim('{') {
		return nil, false
	}
	var history []string
	for dec.More() {
		if _, err := dec.Token(); err != nil {
			return nil, false
		}
		token, err := dec.Token()
		value, ok := token.(string)
		if err != nil || !ok {
			return nil, false
		}
		history = append(history, value)
	}
	if _, err := dec.Token(); err != nil || dec.InputOffset() != int64(len(prefix)+2) || len(history) == 0 {
		return nil, false
	}
	return history[:len(history)-1], true
}

type recurrentMoESemanticReadout struct {
	promptMixed []float32
	read        RecurrentMoETensorReader
	memory      *semanticMemory
	tokenizer   *HFBPETokenizer
	adapter     *recurrentMoEEvidenceAdapter
	root        *recurrentMoECopyNode
	tree        *recurrentMoECopyNode
	paths       [][]*recurrentMoECopyNode
	null        float64
	start       int
}

type recurrentMoECopyNode struct {
	children         map[int32]*recurrentMoECopyNode
	extend, terminal float64
}

func (r *recurrentMoESemanticReadout) attend(hidden []float32, previous []string) error {
	a := r.adapter
	if len(hidden) != a.Hidden {
		return fmt.Errorf("missing semantic query")
	}
	inv := 1 / math.Max(1e-12, math.Sqrt(recurrentMoEEvidenceDot(hidden, hidden)))
	projections := make([]float64, len(a.W))
	for i, row := range a.W {
		projections[i] = recurrentMoEEvidenceDot(row, hidden) * inv
	}
	groups, _ := r.memory.groupSpans(previous, false)
	scores := make([]float64, len(groups))
	for i, g := range groups {
		for _, k := range g.Features {
			if j, ok := a.keyIDs[k]; ok {
				scores[i] += projections[j]
			}
		}
	}
	if len(previous) == 0 && a.Intent != nil {
		if err := a.Intent.adjust(r, groups, scores, hidden, inv); err != nil {
			return err
		}
	}
	peak := 0.0
	for _, score := range scores {
		peak = max(peak, score)
	}
	r.null = math.Exp(-peak)
	if r.tree == nil {
		r.tree = &recurrentMoECopyNode{}
		for _, line := range r.memory.lines {
			for _, span := range line.spans {
				var ids []int32
				if r.memory.encoded != nil {
					ids = r.memory.encoded[len(r.paths)]
				} else {
					ids = r.tokenizer.Encode(span.value)
				}
				node := r.tree
				path := make([]*recurrentMoECopyNode, 0, len(ids)+1)
				path = append(path, node)
				for _, id := range ids {
					if node.children == nil {
						node.children = make(map[int32]*recurrentMoECopyNode)
					}
					if node.children[id] == nil {
						node.children[id] = &recurrentMoECopyNode{}
					}
					node = node.children[id]
					path = append(path, node)
				}
				r.paths = append(r.paths, path)
			}
		}
	} else {
		for _, path := range r.paths {
			for _, node := range path {
				node.extend, node.terminal = 0, 0
			}
		}
	}
	r.root = r.tree
	for i, g := range groups {
		mass := math.Exp(scores[i] - peak)
		for _, ix := range g.members {
			path := r.paths[ix]
			for _, node := range path[1:] {
				node.extend += mass
			}
			path[len(path)-1].terminal += mass
		}
	}
	return nil
}

// The same JSON bytes can have different tokenizations. A token like `"[`
// can consume both the opening quote and the first character of the value,
// skipping the trained query entirely. Use the teacher's BPE for a required
// literal ending exactly at a string boundary. Never choose between keys.
func semanticDelimiter(prefix string, tok *HFBPETokenizer, g *recurrentMoEGrammar) (int32, bool) {
	if g == nil || len(g.cur) != 1 || len(g.pending) != 0 {
		return 0, false
	}
	var literal strings.Builder
	pc := g.cur[0]
	for literal.Len() < 256 {
		inst := &g.prog.Inst[pc]
		if inst.Op != syntax.InstRune1 {
			break
		}
		literal.WriteRune(inst.Rune[0])
		pc = int(inst.Out)
	}
	if literal.Len() == 0 {
		return 0, false
	}
	if _, ok := semanticHistory(prefix + literal.String()); !ok {
		return 0, false
	}
	ids := tok.Encode(literal.String())
	if len(ids) == 0 {
		return 0, false
	}
	piece := tok.DecodeWithOptions(ids[:1], true)
	return ids[0], piece != "" && strings.HasPrefix(literal.String(), piece)
}

// End a confident copy at a legal JSON delimiter, keeping the language
// model in control on ties, ambiguous endings and abstentions.
func (r *recurrentMoESemanticReadout) closeToken(node *recurrentMoECopyNode, vocab int, g *recurrentMoEGrammar) (int32, bool) {
	if node.terminal <= r.null {
		return 0, false
	}
	other := r.null
	for id, child := range node.children {
		if id >= 0 && int(id) < vocab {
			other += child.extend
		}
	}
	if node.terminal <= other {
		return 0, false
	}
	var found int32 = -1
	for _, piece := range []string{`","`, `"}`} {
		if valid, _ := g.advance(piece, false); !valid {
			continue
		}
		id, ok := r.tokenizer.TokenID(piece)
		if !ok || id < 0 || int(id) >= vocab || found >= 0 {
			return 0, false
		}
		found = id
	}
	return found, found >= 0
}

// forced reports a greedy token that can be selected before projecting the
// vocabulary. Required literals and confident terminators are preferred by
// apply. For a continuation, even assigning all LM probability to the
// runner-up can add at most null+terminal to its copy mass. Require twice
// that worst-case combined mass to leave a margin for floating-point error.
// Never skip the hidden-state query at the beginning of a new value.
func (r *recurrentMoESemanticReadout) forced(prefix string, generated []int32, g *recurrentMoEGrammar, vocab int, end int32, stops []int32) (int32, bool) {
	if r.memory == nil || len(r.memory.lines) == 0 || g == nil {
		return 0, false
	}
	if id, ok := semanticDelimiter(prefix, r.tokenizer, g); ok {
		if !r.legalCopy(id, g, vocab, end, stops) {
			return 0, false
		}
		r.root = nil
		return id, true
	}
	if r.root == nil || r.start > len(generated) {
		return 0, false
	}
	if _, opening := semanticHistory(prefix); opening {
		return 0, false
	}
	node := r.root
	for _, id := range generated[r.start:] {
		node = node.children[id]
		if node == nil {
			return 0, false
		}
	}
	return r.forcedCopy(node, g, vocab, end, stops)
}

func (r *recurrentMoESemanticReadout) legalCopy(id int32, g *recurrentMoEGrammar, vocab int, end int32, stops []int32) bool {
	if id < 0 || int(id) >= vocab || id == end || slices.Contains(stops, id) {
		return false
	}
	piece := r.tokenizer.DecodeWithOptions([]int32{id}, true)
	valid, _ := g.advance(piece, false)
	return piece != "" && valid
}

func (r *recurrentMoESemanticReadout) forcedCopy(node *recurrentMoECopyNode, g *recurrentMoEGrammar, vocab int, end int32, stops []int32) (int32, bool) {
	if id, ok := r.closeToken(node, vocab, g); ok {
		return id, r.legalCopy(id, g, vocab, end, stops)
	}
	var best, next float64
	var winner int32
	for id, child := range node.children {
		if id < 0 || int(id) >= vocab {
			continue
		}
		if child.extend > best {
			winner, best, next = id, child.extend, best
		} else {
			next = max(next, child.extend)
		}
	}
	return winner, best > 2*(next+max(r.null+node.terminal, 1e-100)) && r.legalCopy(winner, g, vocab, end, stops)
}

func (r *recurrentMoESemanticReadout) apply(hidden, logits []float32, prefix string, generated []int32, g *recurrentMoEGrammar) error {
	if r.memory == nil || len(r.memory.lines) == 0 {
		return nil
	}
	if id, ok := semanticDelimiter(prefix, r.tokenizer, g); ok {
		preferSemanticToken(logits, id)
		r.root = nil
		return nil
	}
	if previous, ok := semanticHistory(prefix); ok {
		if err := r.attend(hidden, previous); err != nil {
			return err
		}
		r.start = len(generated)
	}
	if r.root == nil {
		return nil
	}
	node := r.root
	for _, id := range generated[r.start:] {
		node = node.children[id]
		if node == nil {
			r.root = nil
			return nil
		}
	}
	r.mixCopy(node, logits, g)
	return nil
}

func preferSemanticToken(logits []float32, id int32) {
	if id < 0 || int(id) >= len(logits) || !(logits[id] >= -math.MaxFloat32 && logits[id] <= math.MaxFloat32) {
		return
	}
	// pick breaks ties toward smaller IDs. Leave nonfinite values visible
	// to its validation even when the grammar prescribes a delimiter.
	for i, x := range logits[:id] {
		if x == math.MaxFloat32 {
			logits[i] = math.Nextafter32(x, 0)
		}
	}
	logits[id] = math.MaxFloat32
}

func (r *recurrentMoESemanticReadout) mixCopy(node *recurrentMoECopyNode, logits []float32, g *recurrentMoEGrammar) {
	if id, ok := r.closeToken(node, len(logits), g); ok {
		preferSemanticToken(logits, id)
	} else {
		node.mix(logits, r.null)
	}
}

// pickAttended consumes a fresh first-token query. The grammar is a private
// fork. Projection is required whenever a legal copy cannot be proved.
func (r *recurrentMoESemanticReadout) pickAttended(g *recurrentMoEGrammar, logits []float32, end int32, stops []int32, project func() error) (int32, error) {
	if r.root != nil {
		if id, ok := r.forcedCopy(r.root, g, len(logits), end, stops); ok {
			return id, nil
		}
	}
	if err := project(); err != nil {
		return 0, err
	}
	if r.root != nil {
		r.mixCopy(r.root, logits, g)
	}
	return g.pick(logits, r.tokenizer, end, stops)
}

// The trie assigns each next token the total probability of matching spans.
// A completed span hands control back to the constrained language model.
func (node *recurrentMoECopyNode) mix(logits []float32, null float64) {
	var more float64
	for id, child := range node.children {
		if id >= 0 && int(id) < len(logits) {
			more += child.extend
		}
	}
	if more <= null+node.terminal || len(logits) == 0 {
		return
	}
	hi := float64(slices.Max(logits))
	// A giant common offset can erase even a decisive copy margin on
	// conversion back to float32. Preserve nonfinite inputs for pick.
	if !(math.Abs(hi) <= math.MaxFloat32) {
		return
	}
	if math.Abs(hi) >= 1<<20 {
		for i, x := range logits {
			if x >= -math.MaxFloat32 && x <= math.MaxFloat32 {
				logits[i] = float32(max(float64(x)-hi, -math.MaxFloat32))
			}
		}
		hi = 0
	}
	var sum float64
	for _, x := range logits {
		sum += math.Exp(float64(x) - hi)
	}
	denom := max(null+node.terminal, 1e-100)
	for id, child := range node.children {
		if id < 0 || int(id) >= len(logits) || logits[id] < -math.MaxFloat32 {
			continue
		}
		lm := math.Exp(float64(logits[id]) - hi)
		logits[id] = float32(hi + math.Log(max(1e-100, lm+child.extend*sum/denom)))
	}
}
