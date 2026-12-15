package eosruntime

import (
	"fmt"
	"math"
	"regexp/syntax"
	"slices"
	"unicode/utf8"
)

const maxRecurrentMoEGrammarInsts = 4096

type recurrentMoEGrammar struct {
	complete bool
	prog     *syntax.Prog
	cur      []int
	bufA     []int
	bufB     []int
	stack    []int
	seen     []uint32
	gen      uint32
	pending  []byte
}

func newRecurrentMoEGrammar(pattern string) (*recurrentMoEGrammar, error) {
	if pattern == "" {
		return nil, fmt.Errorf("recurrentMoE grammar: empty pattern")
	}
	re, err := syntax.Parse(pattern, syntax.Perl)
	if err != nil {
		return nil, fmt.Errorf("recurrentMoE grammar: %w", err)
	}
	prog, err := syntax.Compile(re.Simplify())
	if err != nil {
		return nil, fmt.Errorf("recurrentMoE grammar: %w", err)
	}
	if len(prog.Inst) == 0 {
		return nil, fmt.Errorf("recurrentMoE grammar: empty program")
	}
	if len(prog.Inst) > maxRecurrentMoEGrammarInsts {
		return nil, fmt.Errorf("recurrentMoE grammar: program too large (%d > %d insts)", len(prog.Inst), maxRecurrentMoEGrammarInsts)
	}
	for i := range prog.Inst {
		if prog.Inst[i].Op == syntax.InstEmptyWidth {
			return nil, fmt.Errorf("recurrentMoE grammar: zero-width assertion unsupported")
		}
	}
	g := &recurrentMoEGrammar{
		prog: prog,
		seen: make([]uint32, len(prog.Inst)),
	}
	g.bumpGen()
	g.cur = g.closure(prog.Start, nil)
	return g, nil
}

func (g *recurrentMoEGrammar) bumpGen() {
	g.gen++
	if g.gen == 0 {
		for i := range g.seen {
			g.seen[i] = 0
		}
		g.gen = 1
	}
}

// closure adds pc and its epsilon successors to list, using g.gen as the
// visited generation. InstMatch and consuming instructions are included.
func (g *recurrentMoEGrammar) closure(pc int, list []int) []int {
	stack := g.stack[:0]
	stack = append(stack, pc)
	for len(stack) > 0 {
		pc = stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if pc < 0 || pc >= len(g.prog.Inst) || g.seen[pc] == g.gen {
			continue
		}
		g.seen[pc] = g.gen
		inst := &g.prog.Inst[pc]
		switch inst.Op {
		case syntax.InstFail:
			// Dead branch.
		case syntax.InstAlt, syntax.InstAltMatch:
			stack = append(stack, int(inst.Out), int(inst.Arg))
		case syntax.InstCapture, syntax.InstEmptyWidth, syntax.InstNop:
			stack = append(stack, int(inst.Out))
		default: // InstMatch, InstRune, InstRune1, InstRuneAny, InstRuneAnyNotNL
			list = append(list, pc)
		}
	}
	g.stack = stack
	return list
}

// A partial UTF-8 sequence is legal only if at least one rune in its
// possible completion range can advance the current automaton.
func (g *recurrentMoEGrammar) partial(cur []int, s string) bool {
	n := 2
	if s[0] >= 0xe0 {
		n = 3
	}
	if s[0] >= 0xf0 {
		n = 4
	}
	var lo, hi [4]byte
	copy(lo[:], s)
	copy(hi[:], s)
	for i := len(s); i < n; i++ {
		lo[i] = 0x80
		hi[i] = 0xbf
	}
	if len(s) == 1 {
		switch s[0] {
		case 0xe0:
			lo[1] = 0xa0
		case 0xed:
			hi[1] = 0x9f
		case 0xf0:
			lo[1] = 0x90
		case 0xf4:
			hi[1] = 0x8f
		}
	}
	a, _ := utf8.DecodeRune(lo[:n])
	b, _ := utf8.DecodeRune(hi[:n])
	for _, pc := range cur {
		inst := &g.prog.Inst[pc]
		if inst.Op == syntax.InstMatch {
			continue
		}
		if inst.MatchRune(a) {
			return true
		}
		for _, v := range inst.Rune {
			if a <= v && v <= b {
				return true
			}
		}
	}
	return false
}

func (g *recurrentMoEGrammar) advance(piece string, commit bool) (valid, complete bool) {
	s := piece
	if len(g.pending) > 0 {
		s = string(g.pending) + piece
	}

	// Simulate into scratch buffers; g.cur/g.pending change only on commit.
	start := append(g.bufA[:0], g.cur...)
	next := g.bufB[:0]
	var pendingNew []byte

	for len(s) > 0 {
		if !utf8.FullRuneInString(s) {
			if !g.partial(start, s) {
				return false, false
			}
			pendingNew = []byte(s)
			break
		}
		r, size := utf8.DecodeRuneInString(s)
		if r == utf8.RuneError && size == 1 {
			g.bufA, g.bufB = start, next
			return false, false
		}
		s = s[size:]

		next = next[:0]
		g.bumpGen()
		for _, pc := range start {
			if inst := &g.prog.Inst[pc]; inst.Op != syntax.InstMatch && inst.MatchRune(r) {
				next = g.closure(int(g.prog.Inst[pc].Out), next)
			}
		}
		if len(next) == 0 {
			g.bufA, g.bufB = start, next
			return false, false
		}
		start, next = next, start
	}

	complete = false
	for _, pc := range start {
		if g.prog.Inst[pc].Op == syntax.InstMatch {
			complete = len(pendingNew) == 0
			break
		}
	}

	if commit {
		g.complete = complete
		oldCur := g.cur
		g.cur = start
		g.bufA = next
		g.bufB = oldCur
		g.pending = append(g.pending[:0], pendingNew...)
	} else {
		g.bufA, g.bufB = start, next
	}
	return len(start) > 0, complete
}

type moeGrammarPiece struct {
	id   int32
	text string
}

// Group decoded pieces by first byte. Schema punctuation and enum choices
// usually admit only a few groups. Use the actual IDs, including sparse IDs.
type moeGrammarVocab [256][]moeGrammarPiece

func indexMoEGrammarVocab(tok *HFBPETokenizer) *moeGrammarVocab {
	index := new(moeGrammarVocab)
	add := func(id int32) {
		text := tok.DecodeWithOptions([]int32{id}, true)
		if id >= 0 && text != "" {
			index[text[0]] = append(index[text[0]], moeGrammarPiece{id, text})
		}
	}
	for id := range tok.idToToken {
		add(id)
	}
	for id := range tok.addedByID {
		if _, ok := tok.idToToken[id]; !ok {
			add(id)
		}
	}
	return index
}

// Check the unconstrained winner first. If masked, only decode candidates
// that could beat the best valid token found so far. Never edit shared logits.
func (g *recurrentMoEGrammar) pick(logits []float32, tokenizer *HFBPETokenizer, end int32, stop []int32) (int32, error) {
	best := int32(-1)
	for id, value := range logits {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			return 0, fmt.Errorf("RecurrentMoE vocabulary logit %d is non-finite", id)
		}
		if best < 0 || value > logits[best] {
			best = int32(id)
		}
	}
	piece := func(id int32) string {
		if id == end || slices.Contains(stop, id) {
			return ""
		}
		return tokenizer.DecodeWithOptions([]int32{id}, true)
	}
	if best >= 0 {
		if text := piece(best); text != "" {
			if ok, _ := g.advance(text, true); ok {
				return best, nil
			}
		}
	}
	best = -1
	var winner string
	if tokenizer != nil && tokenizer.grammarVocab != nil {
		index := tokenizer.grammarVocab()
		for b, group := range index {
			if len(group) == 0 {
				continue
			}
			// Check one raw byte, including a pending UTF-8 continuation,
			// with the same prefix rules as a single-byte token.
			if valid, _ := g.advance(string([]byte{byte(b)}), false); !valid {
				continue
			}
			for _, p := range group {
				id := p.id
				if int(id) >= len(logits) || id == end || slices.Contains(stop, id) {
					continue
				}
				if best >= 0 && (logits[id] < logits[best] || (logits[id] == logits[best] && id >= best)) {
					continue
				}
				if ok, _ := g.advance(p.text, false); ok {
					best, winner = id, p.text
				}
			}
		}
	} else {
		for id, v := range logits {
			if best >= 0 && v <= logits[best] {
				continue
			}
			text := piece(int32(id))
			if text == "" {
				continue
			}
			if ok, _ := g.advance(text, false); ok {
				best = int32(id)
				winner = text
			}
		}
	}
	if best < 0 {
		return 0, fmt.Errorf("RecurrentMoE grammar has no valid token")
	}
	g.advance(winner, true)
	return best, nil
}

// fork shares only the immutable compiled program.
func (g *recurrentMoEGrammar) fork() *recurrentMoEGrammar {
	if g == nil {
		return nil
	}
	f := *g
	f.cur = slices.Clone(g.cur)
	f.bufA = slices.Clone(g.bufA)
	f.bufB = slices.Clone(g.bufB)
	f.stack = slices.Clone(g.stack)
	f.seen = slices.Clone(g.seen)
	f.pending = slices.Clone(g.pending)
	return &f
}

func (g *recurrentMoEGrammar) validDraft(tokens []int32, tok *HFBPETokenizer, end int32, stop []int32) bool {
	if g == nil || tok == nil || len(tokens) == 0 || g.prog == nil {
		return false
	}
	f := g.fork()
	if f == nil {
		return false
	}
	for i, id := range tokens {
		if id < 0 || id == end || slices.Contains(stop, id) {
			return false
		}
		text := tok.DecodeWithOptions([]int32{id}, true)
		if text == "" {
			return false
		}
		valid, complete := f.advance(text, true)
		if !valid {
			return false
		}
		if complete && i != len(tokens)-1 {
			return false
		}
	}
	return true
}
