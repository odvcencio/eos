package eosfind

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"m31labs.dev/eos/runtime/omni"
)

type probe struct {
	Repo, Target, Query string
	Rank                map[string]int
}

// TestBlind500 is opt-in. Build a comment-free index entirely in memory.
// Store only paths and ranks alongside the local held-out questions.
func TestBlind500(t *testing.T) {
	out := os.Getenv("EOS_FIND_EVAL")
	if out == "" {
		t.Skip("set EOS_FIND_EVAL to a new private results directory")
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	write := func(name string, v any) {
		b, err := json.MarshalIndent(v, "", "  ")
		check(err)
		f, err := os.OpenFile(filepath.Join(out, name), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
		check(err)
		_, err = f.Write(b)
		check(err)
		check(f.Close())
	}
	var pilot []struct {
		Repo, Target string
		Hybrid       struct{ Paths []string }
	}
	b, err := os.ReadFile(os.Getenv("EOS_FIND_PILOT"))
	check(err)
	check(json.Unmarshal(b, &pilot))
	exclude := map[string]bool{}
	for _, p := range pilot {
		exclude[p.Repo+"/"+p.Target] = true
		for _, v := range p.Hybrid.Paths {
			exclude[p.Repo+"/"+v] = true
		}
	}
	checkout, _, err := discover(".")
	check(err)
	model, err := omni.Decode(modelData)
	check(err)
	indexes := map[string]catalog{}
	roots := map[string]*os.Root{}
	var pool []probe
	for _, repo := range []string{"eos", "buckley", "corkscrewdb"} {
		base, paths, err := discover(filepath.Join(filepath.Dir(checkout), repo))
		check(err)
		root, err := os.OpenRoot(base)
		check(err)
		defer root.Close()
		roots[repo] = root
		var c catalog
		for _, path := range paths {
			data, err := readSource(root, path)
			check(err)
			if len(data) == 0 || path == "scripts/eosfind/dogfood.py" {
				continue
			}
			f := &file{Path: path, Sum: sha256.Sum256(data)}
			if strings.HasSuffix(path, ".go") {
				fs := token.NewFileSet()
				tree, err := parser.ParseFile(fs, path, data, parser.ParseComments|parser.SkipObjectResolution)
				if err != nil {
					continue
				}
				if !strings.HasSuffix(path, "_test.go") && !exclude[repo+"/"+path] {
					for _, decl := range tree.Decls {
						fn, ok := decl.(*ast.FuncDecl)
						if !ok || fn.Doc == nil || fn.Body == nil {
							continue
						}
						words := strings.Fields(strings.SplitN(fn.Doc.Text(), ". ", 2)[0])
						if len(words) < 8 || words[0] != fn.Name.Name {
							continue
						}
						q := strings.Join(words[1:min(17, len(words))], " ")
						if strings.Contains(strings.ToLower(q), strings.ToLower(fn.Name.Name)) || len(queryTerms(q)) < 5 {
							continue
						}
						pool = append(pool, probe{repo, path, q, map[string]int{}})
					}
				}
				for _, group := range tree.Comments {
					for _, comment := range group.List {
						for i := fs.PositionFor(comment.Pos(), false).Offset; i < fs.PositionFor(comment.End(), false).Offset; i++ {
							if data[i] != '\n' {
								data[i] = ' '
							}
						}
					}
				}
			}
			f.Chunks = chunks(path, data)
			for j := range f.Chunks {
				c.rows = append(c.rows, location{f, &f.Chunks[j]})
			}
		}
		var buf bytes.Buffer
		_, err = model.WriteHybridIndex(&buf, func(yield func(string, error) bool) {
			for _, r := range c.rows {
				if !yield(r.text, nil) {
					break
				}
			}
		})
		check(err)
		c.idx, err = model.OpenIndex(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
		check(err)
		indexes[repo] = c
		t.Log(repo, len(c.rows), len(pool))
	}
	hash := func(p probe) [32]byte {
		return sha256.Sum256([]byte("blind-v1/" + p.Repo + "/" + p.Target + "/" + p.Query))
	}
	slices.SortFunc(pool, func(a, b probe) int { x, y := hash(a), hash(b); return bytes.Compare(x[:], y[:]) })
	var selected []probe
	seen := map[string]bool{}
	for _, p := range pool {
		q := splitTerms(p.Query)
		if seen[q] || seen[p.Repo+"/"+p.Target] {
			continue
		}
		seen[q] = true
		seen[p.Repo+"/"+p.Target] = true
		selected = append(selected, p)
		if len(selected) == 500 {
			break
		}
	}
	if len(selected) != 500 {
		t.Fatalf("only %d eligible unique files", len(selected))
	}
	write("blind.json", selected)
	for i, p := range selected {
		for _, mode := range []string{"hybrid", "lexical", "semantic"} {
			hits, err := indexes[p.Repo].search(roots[p.Repo], p.Query, mode, 5)
			check(err)
			p.Rank[mode] = 0
			for j, h := range hits {
				if h.Path == p.Target {
					p.Rank[mode] = j + 1
					break
				}
			}
		}
		if (i+1)%100 == 0 {
			fmt.Println("evaluated", i+1)
		}
	}
	write("ranks.json", selected)
}
