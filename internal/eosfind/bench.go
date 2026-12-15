package eosfind

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"
)

//go:embed testdata/probes.json
var probesData []byte

//go:embed testdata/judgments.json
var judgmentsData []byte

type devProbe struct {
	Repo   string `json:"repo"`
	Query  string `json:"query"`
	Target string `json:"target"`
}

type devProbeModeResult struct {
	Seconds float64  `json:"seconds"`
	Rank    *int     `json:"rank"`
	Paths   []string `json:"paths"`
}

type devProbeResult struct {
	Repo     string             `json:"repo"`
	Query    string             `json:"query"`
	Target   string             `json:"target"`
	Hybrid   devProbeModeResult `json:"hybrid"`
	Lexical  devProbeModeResult `json:"lexical"`
	Semantic devProbeModeResult `json:"semantic"`
}

type judgment struct {
	Repo     string `json:"repo"`
	Query    string `json:"query"`
	Positive string `json:"positive"`
	Negative string `json:"negative"`
	Kind     string `json:"kind"`
	Reason   string `json:"reason"`
}

type blindEntry struct {
	Repo   string
	Target string
	Query  string
}

type mineRecord struct {
	Repo     string         `json:"repo"`
	Query    string         `json:"query"`
	Positive string         `json:"positive"`
	Negative string         `json:"negative"`
	Kind     string         `json:"kind,omitempty"`
	Reason   string         `json:"reason,omitempty"`
	Ranks    map[string]int `json:"ranks"`
}

func runProbes(rootDir, outPath string) error {
	var probes []devProbe
	if err := json.Unmarshal(probesData, &probes); err != nil {
		return err
	}
	type repoCatalog struct {
		cat  catalog
		root *os.Root
		base string
	}
	repos := make(map[string]*repoCatalog)
	defer func() {
		for _, rc := range repos {
			rc.root.Close()
		}
	}()
	results := make([]devProbeResult, 0, len(probes))
	for _, p := range probes {
		rc, ok := repos[p.Repo]
		if !ok {
			base, paths, err := discover(filepath.Join(rootDir, p.Repo))
			if err != nil {
				return fmt.Errorf("cannot enumerate %q: %w", p.Repo, err)
			}
			root, err := os.OpenRoot(base)
			if err != nil {
				return err
			}
			name, err := cacheName(base + "\x00.")
			if err != nil {
				root.Close()
				return err
			}
			cat, err := build(root, paths, name, false)
			if err != nil {
				root.Close()
				return err
			}
			rc = &repoCatalog{cat: cat, root: root, base: base}
			repos[p.Repo] = rc
		}
		info, err := os.Stat(filepath.Join(rc.base, p.Target))
		if err != nil || info.IsDir() {
			return fmt.Errorf("probe target %s/%s: %w", p.Repo, p.Target, err)
		}
		result := devProbeResult{Repo: p.Repo, Query: p.Query, Target: p.Target}
		for _, mode := range []string{"hybrid", "lexical", "semantic"} {
			start := time.Now()
			hits, err := rc.cat.search(rc.root, p.Query, mode, 5)
			if err != nil {
				return err
			}
			elapsed := time.Since(start).Seconds()
			paths := make([]string, 0, len(hits))
			var rank *int
			for i, h := range hits {
				paths = append(paths, h.Path)
				if h.Path == p.Target && rank == nil {
					r := i + 1
					rank = &r
				}
			}
			mr := devProbeModeResult{Seconds: elapsed, Rank: rank, Paths: paths}
			switch mode {
			case "hybrid":
				result.Hybrid = mr
			case "lexical":
				result.Lexical = mr
			case "semantic":
				result.Semantic = mr
			}
		}
		results = append(results, result)
	}
	data, err := json.MarshalIndent(results, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(outPath, append(data, '\n'), 0644)
}

func runMine(pilotPath, blindPath, outDir string) error {
	pilotData, err := os.ReadFile(pilotPath)
	if err != nil {
		return err
	}
	var pilot []devProbeResult
	if err := json.Unmarshal(pilotData, &pilot); err != nil {
		return err
	}
	blindData, err := os.ReadFile(blindPath)
	if err != nil {
		return err
	}
	var blind []blindEntry
	if err := json.Unmarshal(blindData, &blind); err != nil {
		return err
	}
	blockedTargets := make(map[[2]string]bool)
	blockedQueries := make(map[string]bool)
	for _, b := range blind {
		blockedTargets[[2]string{b.Repo, b.Target}] = true
		blockedQueries[strings.ToLower(b.Query)] = true
	}
	var judgments []judgment
	if err := json.Unmarshal(judgmentsData, &judgments); err != nil {
		return err
	}
	type judgmentKey struct {
		repo, query, positive, negative string
	}
	judged := make(map[judgmentKey]judgment, len(judgments))
	for _, j := range judgments {
		if j.Kind != "negative" && j.Kind != "ambiguous" {
			return fmt.Errorf("judgment for %s/%s has kind %q", j.Repo, j.Negative, j.Kind)
		}
		judged[judgmentKey{j.Repo, j.Query, j.Positive, j.Negative}] = j
	}
	var negatives, ambiguous, review []mineRecord
	for _, row := range pilot {
		if blockedTargets[[2]string{row.Repo, row.Target}] || blockedQueries[strings.ToLower(row.Query)] {
			continue
		}
		var order []string
		ranksByNegative := make(map[string]map[string]int)
		for _, mode := range []string{"hybrid", "semantic", "lexical"} {
			var paths []string
			switch mode {
			case "hybrid":
				paths = row.Hybrid.Paths
			case "semantic":
				paths = row.Semantic.Paths
			case "lexical":
				paths = row.Lexical.Paths
			}
			for i, path := range paths {
				if path == row.Target {
					break
				}
				if blockedTargets[[2]string{row.Repo, path}] {
					continue
				}
				if _, ok := ranksByNegative[path]; !ok {
					ranksByNegative[path] = make(map[string]int)
					order = append(order, path)
				}
				ranksByNegative[path][mode] = i + 1
			}
		}
		for _, neg := range order {
			rec := mineRecord{Repo: row.Repo, Query: row.Query, Positive: row.Target, Negative: neg, Ranks: ranksByNegative[neg]}
			j, ok := judged[judgmentKey{row.Repo, row.Query, row.Target, neg}]
			if !ok {
				review = append(review, rec)
				continue
			}
			rec.Kind = j.Kind
			rec.Reason = j.Reason
			if j.Kind == "negative" {
				negatives = append(negatives, rec)
			} else {
				ambiguous = append(ambiguous, rec)
			}
		}
	}
	if err := os.MkdirAll(outDir, 0755); err != nil {
		return err
	}
	write := func(name string, rows []mineRecord) error {
		f, err := os.OpenFile(filepath.Join(outDir, name), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0644)
		if err != nil {
			return err
		}
		for _, row := range rows {
			if err := json.NewEncoder(f).Encode(row); err != nil {
				f.Close()
				return err
			}
		}
		return f.Close()
	}
	if err := write("negatives.jsonl", negatives); err != nil {
		return err
	}
	if err := write("ambiguous.jsonl", ambiguous); err != nil {
		return err
	}
	return write("review.jsonl", review)
}
