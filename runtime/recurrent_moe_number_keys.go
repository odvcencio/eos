package eosruntime

import (
	"slices"
	"strconv"
	"strings"
)

// RecurrentMoE's stock tokenizer splits each decimal digit into its own token.
const recurrentMoEZero int32 = 15

func recurrentMoEDigit(t int32) bool { return t >= recurrentMoEZero && t < recurrentMoEZero+10 }

// A span's value is available to the copy distribution, never to the learned
// key projection. Identical contexts can share one dot product.
type recurrentMoENumberSpan struct {
	digits           string
	kind, first, end int
}

type recurrentMoENumberMemory struct {
	spans  []recurrentMoENumberSpan
	kinds  [][]string
	recent []string
}

func recurrentMoEDigitRun(ids []int32) (string, int) {
	var b strings.Builder
	i := 0
	for i < len(ids) && recurrentMoEDigit(ids[i]) {
		b.WriteByte(byte(ids[i]-recurrentMoEZero) + '0')
		i++
	}
	return b.String(), i
}

// Collapse numeric runs before forming local key features. A line break
// limits the neighborhood. No record syntax or field names are assumed.
func recurrentMoENumberKeys(ids []int32, tok *HFBPETokenizer) *recurrentMoENumberMemory {
	mem := &recurrentMoENumberMemory{}
	breaks := make(map[int32]bool)
	type window [16]int32
	kinds := make(map[window]int)
	var line []int32
	var offsets []int
	flush := func() {
		first := len(mem.spans) - len(offsets)
		for j, at := range offsets {
			var key window
			for k := range key {
				ix := at + k - 8
				if k >= 8 {
					ix++
				}
				key[k] = -2
				if ix >= 0 && ix < len(line) {
					key[k] = line[ix]
				}
			}
			kind, ok := kinds[key]
			if !ok {
				kind = len(mem.kinds)
				kinds[key] = kind
				features := []string{"bias"}
				for k, id := range key {
					features = append(features, "k"+strconv.Itoa(k)+"/"+strconv.Itoa(int(id)))
				}
				mem.kinds = append(mem.kinds, features)
			}
			s := &mem.spans[first+j]
			s.kind, s.first, s.end = kind, first, len(mem.spans)
		}
		line, offsets = line[:0], offsets[:0]
	}
	for i := 0; i < len(ids); {
		id := ids[i]
		if recurrentMoEDigit(id) {
			value, n := recurrentMoEDigitRun(ids[i:])
			offsets = append(offsets, len(line))
			line = append(line, -1)
			mem.spans = append(mem.spans, recurrentMoENumberSpan{digits: value})
			// Bound work on unusually long single-line inputs.
			if len(offsets) == 32 {
				flush()
			}
			i += n
			continue
		}
		newline, ok := breaks[id]
		if !ok {
			newline = strings.Contains(tok.DecodeWithOptions([]int32{id}, false), "\n")
			breaks[id] = newline
		}
		line = append(line, id)
		if newline {
			flush()
		}
		i++
	}
	flush()
	for i := len(mem.spans) - 1; i >= 0 && len(mem.recent) < 8; i-- {
		mem.recent = append(mem.recent, mem.spans[i].digits)
	}
	return mem
}

type recurrentMoENumberGroup struct {
	Features []string `json:"keys"`
	Count    int      `json:"count"`
	// Inference only. References into the request's token spans.
	members []int
}

func (m *recurrentMoENumberMemory) groups(generated []int32) []recurrentMoENumberGroup {
	var history []string
	for i := 0; i < len(generated); {
		if !recurrentMoEDigit(generated[i]) {
			i++
			continue
		}
		v, n := recurrentMoEDigitRun(generated[i:])
		history = append(history, v)
		i += n
	}
	slices.Reverse(history)
	history = append(history, m.recent...)
	history = history[:min(8, len(history))]
	type signature struct {
		kind  int
		match [8]int8
	}
	seen := make(map[signature]int)
	var groups []recurrentMoENumberGroup
	for i, s := range m.spans {
		sig := signature{kind: s.kind}
		for j := s.first; j < s.end; j++ {
			if k := slices.Index(history, m.spans[j].digits); k >= 0 {
				sig.match[k] = int8(32 + j - i)
			}
		}
		g, ok := seen[sig]
		if !ok {
			g = len(groups)
			seen[sig] = g
			f := slices.Clone(m.kinds[s.kind])
			for k, d := range sig.match {
				if d != 0 {
					f = append(f, "m"+strconv.Itoa(k)+"/"+strconv.Itoa(int(d)-32))
				}
			}
			groups = append(groups, recurrentMoENumberGroup{Features: f})
		}
		groups[g].Count++
		groups[g].members = append(groups[g].members, i)
	}
	return groups
}

func recurrentMoENumberQuery(generated []int32) []string {
	q := make([]string, 0, 6)
	for j := 0; j < 6 && j < len(generated); j++ {
		id := generated[len(generated)-1-j]
		if recurrentMoEDigit(id) {
			id = -1
		}
		q = append(q, "q"+strconv.Itoa(j)+"/"+strconv.Itoa(int(id)))
	}
	return q
}
