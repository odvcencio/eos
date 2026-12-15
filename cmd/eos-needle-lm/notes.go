package main

import (
	"bufio"
	"compress/gzip"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"strings"
	"unicode/utf8"

	eos "m31labs.dev/eos/runtime"
)

// Optional local question index. A posting fits two 23-bit word IDs (zero
// in the high field for unigrams) and an 18-bit note number into one word.
// Only questions enter the index. The model reads the answers after search.
const (
	noteBits      = 18
	wordBits      = 23
	maxWords      = 3_500_000
	maxNotesBytes = 32 << 20
)

type notes struct {
	rows     [][2]string
	terms    map[string]uint64
	postings []uint64
	lengths  []float64
	scores   []float64 // reused by the serial JSONL loop
}

func noteWords(s string) []string {
	chunks := strings.FieldsFunc(s, func(r rune) bool {
		return !(r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9')
	})
	for i, w := range chunks {
		chunks[i] = strings.ToLower(w)
	}
	return chunks
}

func openNotes(path string) (*notes, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return nil, err
	}
	defer gz.Close()
	limited := &io.LimitedReader{R: gz, N: maxNotesBytes + 1}
	sc := bufio.NewScanner(limited)
	sc.Buffer(make([]byte, 4096), 8192)
	n := &notes{terms: make(map[string]uint64)}
	total := 0
	for sc.Scan() {
		var pair []string
		if !utf8.Valid(sc.Bytes()) || json.Unmarshal(sc.Bytes(), &pair) != nil || len(pair) != 2 {
			return nil, fmt.Errorf("note %d must be a JSON array of two strings", len(n.rows)+1)
		}
		for _, s := range pair {
			if strings.TrimSpace(s) == "" || len(s) > 2048 || strings.ContainsAny(s, "\r\n\x00") || strings.Contains(s, "<|") {
				return nil, fmt.Errorf("invalid note %d", len(n.rows)+1)
			}
		}
		count := len(noteWords(pair[0]))
		total += count
		if len(n.rows) >= 1<<noteBits || total > maxWords {
			return nil, fmt.Errorf("note collection exceeds index capacity")
		}
		n.rows = append(n.rows, [2]string{pair[0], pair[1]})
		n.lengths = append(n.lengths, float64(count))
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if limited.N <= 0 || total == 0 {
		return nil, fmt.Errorf("oversized or empty notes file")
	}
	avg := max(1., float64(total)/float64(len(n.rows)))
	n.postings = make([]uint64, 0, 2*total)
	for i, pair := range n.rows {
		n.lengths[i] = .65 + .35*n.lengths[i]/avg
		for _, feature := range n.features(pair[0], true) {
			n.postings = append(n.postings, feature<<noteBits|uint64(i))
		}
	}
	slices.Sort(n.postings)
	n.scores = make([]float64, len(n.rows))
	return n, nil
}

func (n *notes) features(q string, build bool) []uint64 {
	tokens := noteWords(q)
	keys := make([]uint64, 0, len(tokens)*2)
	var prev uint64
	for _, word := range tokens {
		id := n.terms[word]
		if id == 0 && build {
			id = uint64(len(n.terms) + 1)
			n.terms[strings.Clone(word)] = id
		}
		if id != 0 {
			keys = append(keys, id)
			if prev != 0 {
				keys = append(keys, prev<<wordBits|id)
			}
		}
		prev = id
	}
	slices.Sort(keys)
	return slices.Compact(keys)
}

// Keep this weighting and tie break in sync with notes.py. No questions
// from evaluation are needed to load or query the collection.
func (n *notes) search(q string) []int {
	count := len(n.rows)
	clear(n.scores)
	for _, key := range n.features(q, false) {
		lo, _ := slices.BinarySearch(n.postings, key<<noteBits)
		hi, _ := slices.BinarySearch(n.postings, (key+1)<<noteBits)
		df := hi - lo
		if df == 0 || float64(df) >= .12*float64(count) {
			continue
		}
		w := math.Log(float64(count+1) / (float64(df) + .5))
		if key >= 1<<wordBits {
			if df == 1 {
				continue
			}
			w *= .55
		}
		for _, entry := range n.postings[lo:hi] {
			n.scores[entry&((1<<noteBits)-1)] += w
		}
	}
	best := make([]int, 0, 4)
	for i, raw := range n.scores {
		if raw <= 0 {
			continue
		}
		score := math.RoundToEven(raw / n.lengths[i] * 1e6)
		n.scores[i] = score
		if score <= 0 || len(best) == 3 && score <= n.scores[best[2]] {
			continue
		}
		pos := len(best)
		for pos > 0 && score > n.scores[best[pos-1]] {
			pos--
		}
		best = slices.Insert(best, pos, i)
		if len(best) > 3 {
			best = best[:3]
		}
	}
	return best
}

func (n *notes) augment(r *eos.NeedleLMRequest) ([]int, error) {
	switch r.Use {
	case "", "auto", "facts", "choose", "verify", "base":
	default:
		return nil, fmt.Errorf("--notes expects --use facts, choose, verify or base")
	}
	if r.Context != "" || len(r.Question) > 4096 {
		return nil, fmt.Errorf("--notes takes a standalone question up to 4096 bytes")
	}
	ids := n.search(r.Question)
	lines := make([]string, 0, len(ids))
	for _, id := range ids {
		row := n.rows[id]
		lines = append(lines, "Q: "+row[0]+" A: "+row[1])
	}
	r.Context = strings.Join(lines, "\n")
	if len(ids) == 0 {
		r.Context = "No notes."
	}
	if r.Use == "" || r.Use == "auto" {
		r.Use = "facts"
	}
	return ids, nil
}

// The optional extractive reader emits one position. Preserve this raw
// prediction separately. An invalid or truncated choice selects nothing.
func (n *notes) extract(r *result, adapter string) {
	r.Choice = r.Answer
	// Only the selective reader saw '?' as a supervised target.
	if adapter == "verify" && r.Choice == "?" && r.StopReason == "eos_token" {
		r.Answer, r.StopReason = "", "abstained"
		return
	}
	index := -1
	if len(r.Choice) == 1 {
		index = strings.IndexByte("ABC", r.Choice[0])
	}
	if index < 0 || index >= len(r.NoteIDs) || r.StopReason != "eos_token" {
		r.Answer = ""
		r.StopReason = "invalid_choice"
		return
	}
	r.Answer = n.rows[r.NoteIDs[index]][1]
}
