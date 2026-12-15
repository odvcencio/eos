package eosfind

import (
	"cmp"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"unicode"
)

type Hit struct {
	Path    string  `json:"path"`
	Line    int     `json:"line"`
	End     int     `json:"end"`
	Symbol  string  `json:"symbol"`
	Preview string  `json:"preview"`
	Score   float64 `json:"score"`
}

func queryTerms(query string) []string {
	const stop = " a an the this it in at for with is of how does to and or when where are from we what do can i whether decide about should "
	var out []string
	for t := range strings.FieldsSeq(splitTerms(query)) {
		if !strings.Contains(stop, " "+t+" ") && !slices.Contains(out, t) {
			out = append(out, t)
		}
		if len(out) == 24 {
			break
		}
	}
	if len(out) == 0 {
		all := strings.Fields(splitTerms(query))
		return all[:min(24, len(all))]
	}
	return out
}

func (c catalog) search(root *os.Root, query, mode string, limit int) ([]Hit, error) {
	terms := queryTerms(query)
	if len(terms) == 0 {
		return nil, fmt.Errorf("expected words or an identifier")
	}
	sem := make(map[int]float64)
	effSem := make(map[int]float64)
	semLeadFileRank := make(map[int]int)
	semSubRank := make(map[int]int)
	var semMed, semTopGap float64
	semSpread := 0.06
	wantTest := strings.Contains(strings.ToLower(query), "test")
	if mode != "lexical" {
		hits, err := c.idx.Search(query, 100)
		if err != nil {
			return nil, err
		}
		for _, h := range hits {
			sem[int(h.Row)] = h.Score
		}
		if mode == "hybrid" {
			type adjusted struct {
				row int
				es  float64
			}
			adjustedHits := make([]adjusted, 0, len(hits))
			for _, h := range hits {
				es := h.Score
				if !wantTest && strings.HasSuffix(c.rows[int(h.Row)].Path, "_test.go") {
					es *= 0.86
				}
				effSem[int(h.Row)] = es
				adjustedHits = append(adjustedHits, adjusted{int(h.Row), es})
			}
			slices.SortFunc(adjustedHits, func(a, b adjusted) int {
				if diff := cmp.Compare(b.es, a.es); diff != 0 {
					return diff
				}
				return cmp.Compare(a.row, b.row)
			})
			if len(adjustedHits) > 0 {
				semTop := adjustedHits[0].es
				semMed = adjustedHits[len(adjustedHits)/2].es
				semSpread = max(0.06, semTop-semMed)
				seenPath := make(map[string]bool)
				chunkRank := make(map[string]int)
				leadRank := 0
				var lead1Es, lead2Es float64
				hasLead2 := false
				for _, ah := range adjustedHits {
					p := c.rows[ah.row].Path
					if !seenPath[p] {
						seenPath[p] = true
						leadRank++
						semLeadFileRank[ah.row] = leadRank
						if leadRank == 1 {
							lead1Es = ah.es
						}
						if leadRank == 2 {
							lead2Es = ah.es
							hasLead2 = true
						}
					} else {
						chunkRank[p]++
						semSubRank[ah.row] = chunkRank[p]
					}
				}
				if hasLead2 {
					semTopGap = lead1Es - lead2Es
				} else {
					semTopGap = semTop - semMed
				}
			}
		}
	}
	type candidate struct {
		i     int
		score float64
	}
	var ranks []candidate
	if mode == "semantic" {
		for i, v := range sem {
			ranks = append(ranks, candidate{i, v})
		}
	} else {
		// Count documents per query term. Keep a sparse list of matches.
		type match struct {
			i, j   int
			weight float64
		}
		var matches []match
		phrase := " " + splitTerms(query) + " "
		df := make([]int, len(terms))
		scores := make([]float64, len(c.rows))
		hitCount := make([]int, len(c.rows))
		for i, r := range c.rows {
			sym := " " + splitTerms(r.Symbol) + " "
			path := " " + splitTerms(r.Path) + " "
			if r.Symbol != "" && (strings.EqualFold(r.Symbol, query) || strings.HasSuffix(strings.ToLower(r.Symbol), "."+strings.ToLower(query))) {
				scores[i] = 3
			} else if strings.HasSuffix(r.Path, ".go") {
				// "can retry" should surface a method called canRetry even
				// when the query includes other words.
				name := splitTerms(r.Symbol[strings.LastIndexByte(r.Symbol, '.')+1:])
				if strings.Contains(name, " ") && strings.Contains(phrase, " "+name+" ") {
					if mode == "hybrid" {
						nw := len(strings.Fields(name))
						cov := float64(min(nw, len(terms))) / float64(max(2, len(terms)))
						scores[i] = 1.25 * cov * cov
					} else {
						scores[i] = 1.4
					}
				}
			}
			for j, t := range terms {
				key := " " + t + " "
				w := 0.
				if strings.Contains(r.Terms, key) || strings.HasPrefix(r.Terms, t+" ") || strings.HasSuffix(r.Terms, " "+t) || r.Terms == t {
					w = 1
				}
				if strings.Contains(path, key) {
					w += .45
				}
				if strings.Contains(sym, key) {
					w += 1.35
				}
				if w > 0 {
					matches = append(matches, match{i, j, w})
					df[j]++
					hitCount[i]++
				}
			}
		}
		idf := make([]float64, len(df))
		total := 0.
		for j, n := range df {
			if n > 0 {
				idf[j] = math.Log1p(float64(len(c.rows)) / float64(n))
				total += idf[j]
			}
		}
		for _, m := range matches {
			contrib := m.weight * idf[m.j] / total
			if mode == "hybrid" && len(terms) >= 3 && hitCount[m.i] == 1 && scores[m.i] < 3 {
				contrib *= 0.68
			}
			scores[m.i] += contrib
		}
		for i, s := range scores {
			if s == 0 && sem[i] <= 0 {
				continue
			}
			var score float64
			if mode == "hybrid" {
				sLex := s
				if !wantTest && strings.HasSuffix(c.rows[i].Path, "_test.go") {
					sLex *= 0.86
				}
				es := effSem[i]
				semRel := 0.0
				if sem[i] > 0 {
					semRel = max(0, es-semMed) / semSpread
				}
				fr := semLeadFileRank[i]
				sr := semSubRank[i]
				semRRF := 0.0
				if fr > 0 {
					semRRF = 1.15 / float64(3+fr)
				} else if sr > 0 {
					semRRF = 0.45 / float64(6+sr)
				}
				leadBonus := 0.0
				if fr == 1 {
					leadBonus = min(0.32, 3.0*semTopGap)
				}
				score = sLex + 1.40*es + 0.45*semRel + semRRF + leadBonus
			} else {
				score = s + 1.45*sem[i]
				if strings.HasSuffix(c.rows[i].Path, "_test.go") && !strings.Contains(strings.ToLower(query), "test") {
					score *= .86
				}
			}
			ranks = append(ranks, candidate{i, score})
		}
	}
	slices.SortFunc(ranks, func(a, b candidate) int {
		if diff := cmp.Compare(b.score, a.score); diff != 0 {
			return diff
		}
		return cmp.Compare(a.i, b.i)
	})
	if mode == "hybrid" {
		var deduped []candidate
		seenKey := make(map[string]bool)
		for _, v := range ranks {
			r := c.rows[v.i]
			var key string
			if r.Symbol != "" {
				key = r.Path + "\x00S\x00" + r.Symbol
			} else {
				key = r.Path + "\x00L\x00" + fmt.Sprint(r.Line)
			}
			if seenKey[key] {
				continue
			}
			seenKey[key] = true
			deduped = append(deduped, v)
		}
		pathCount := make(map[string]int)
		for idx := range deduped {
			p := c.rows[deduped[idx].i].Path
			pathCount[p]++
			switch {
			case pathCount[p] == 2:
				deduped[idx].score *= 0.72
			case pathCount[p] >= 3:
				deduped[idx].score *= 0.50
			}
		}
		ranks = deduped
		slices.SortFunc(ranks, func(a, b candidate) int {
			if diff := cmp.Compare(b.score, a.score); diff != 0 {
				return diff
			}
			return cmp.Compare(a.i, b.i)
		})
	}
	out := make([]Hit, 0, limit)
	seen := map[[2]string]bool{}
	for _, v := range ranks {
		r := c.rows[v.i]
		key := [2]string{r.Path, r.Symbol}
		if r.Symbol != "" && seen[key] {
			continue
		}
		seen[key] = true
		text, err := r.preview(root, terms)
		if err != nil {
			return nil, err
		}
		out = append(out, Hit{r.Path, r.Line, r.End, r.Symbol, text, v.score})
		if len(out) == limit {
			break
		}
	}
	return out, nil
}

func clean(s string) string {
	return strings.Map(func(r rune) rune {
		if unicode.IsControl(r) {
			return ' '
		}
		return r
	}, s)
}

func Run(args []string, out, diag io.Writer) error {
	fs := flag.NewFlagSet("eos find", flag.ContinueOnError)
	fs.SetOutput(diag)
	scope := fs.String("path", "", "restrict indexing to a repository-relative file or directory")
	dir := fs.String("dir", ".", "Git checkout or subdirectory")
	top := fs.Int("top", 5, "maximum results (1-100)")
	machine := fs.Bool("json", false, "print a JSON array")
	mode := fs.String("mode", "hybrid", "hybrid, semantic (Omni index alone), or lexical")
	rebuild := fs.Bool("rebuild", false, "ignore the cached index")
	stats := fs.Bool("stats", false, "report indexing statistics to stderr")
	probeRoot := fs.String("probe-root", "", "run embedded developer probes under this sibling root")
	outPath := fs.String("out", "", "output file for probes or output directory for mining")
	minePilot := fs.String("mine-pilot", "", "pilot probe results JSON for hard-negative mining")
	mineBlind := fs.String("mine-blind", "", "blind set JSON excluded from mining")
	fs.Usage = func() { fmt.Fprintln(diag, "Usage: eos find [options] <query>"); fs.PrintDefaults() }
	if err := fs.Parse(args); err != nil {
		if err == flag.ErrHelp {
			return nil
		}
		return err
	}
	if *probeRoot != "" {
		if *outPath == "" {
			fs.Usage()
			return fmt.Errorf("expected --out with --probe-root")
		}
		return runProbes(*probeRoot, *outPath)
	}
	if *minePilot != "" || *mineBlind != "" {
		if *minePilot == "" || *mineBlind == "" || *outPath == "" {
			fs.Usage()
			return fmt.Errorf("expected --mine-pilot, --mine-blind and --out")
		}
		return runMine(*minePilot, *mineBlind, *outPath)
	}
	query := strings.TrimSpace(strings.Join(fs.Args(), " "))
	if query == "" || len(query) > 4096 || *top < 1 || *top > 100 || !slices.Contains([]string{"hybrid", "lexical", "semantic"}, *mode) {
		fs.Usage()
		return fmt.Errorf("invalid search options or empty query")
	}
	path, paths, err := discover(*dir)
	if err != nil {
		return fmt.Errorf("cannot enumerate Git checkout at %q: %w", *dir, err)
	}
	prefix := filepath.ToSlash(filepath.Clean(*scope))
	if prefix != "." {
		if !filepath.IsLocal(prefix) {
			return fmt.Errorf("expected a repository-relative path")
		}
		paths = slices.DeleteFunc(paths, func(p string) bool { return p != prefix && !strings.HasPrefix(p, prefix+"/") })
	}
	root, err := os.OpenRoot(path)
	if err != nil {
		return err
	}
	defer root.Close()
	name, err := cacheName(path + "\x00" + prefix)
	if err != nil {
		return err
	}
	c, err := build(root, paths, name, *rebuild)
	if err != nil {
		return err
	}
	if *stats {
		fmt.Fprintf(diag, "%d files, %d chunks, %d files reindexed, %d rows reused\n", c.files, len(c.rows), c.changed, c.reused)
	}
	hits, err := c.search(root, query, *mode, *top)
	if err != nil {
		return err
	}
	if *machine {
		return json.NewEncoder(out).Encode(hits)
	}
	if len(hits) == 0 {
		_, err = fmt.Fprintln(out, "No matches.")
		return err
	}
	for _, h := range hits {
		if _, err = fmt.Fprintf(out, "%s:%d  %s\n  %s\n", h.Path, h.Line, clean(h.Symbol), clean(h.Preview)); err != nil {
			return err
		}
	}
	return nil
}
