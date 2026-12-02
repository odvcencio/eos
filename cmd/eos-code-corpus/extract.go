package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"

	"github.com/odvcencio/gotreesitter"
	"github.com/odvcencio/gotreesitter/grammars"
	"m31labs.dev/eos/runtime/codeindex"
)

// EmbedPairRecord is a JSONL training record for dense/reranker embedding pairs.
type EmbedPairRecord struct {
	Repo     string `json:"repo"`
	File     string `json:"file"`
	Language string `json:"language"`
	Symbol   string `json:"symbol"`
	PairType string `json:"pair_type"`
	Query    string `json:"query"`
	Positive string `json:"positive"`
	SHA256   string `json:"sha256"`
}

// TypeInfo aliases codeindex.TypeInfo.
type TypeInfo = codeindex.TypeInfo

// FunctionInfo aliases codeindex.FunctionInfo.
type FunctionInfo = codeindex.FunctionInfo

// FileSymbols aliases codeindex.FileSymbols.
type FileSymbols = codeindex.FileSymbols

// ParsedCorpusFile stores extracted metadata and raw source after releasing the BoundTree.
type ParsedCorpusFile struct {
	Repo          string
	AbsPath       string
	RelPath       string
	Language      string
	Source        []byte
	Symbols       FileSymbols
	Facts         gotreesitter.FactSet
	FIMCandidates []FIMCandidate
	SemanticSpans []codeindex.SemanticSpan
}

// ExtractConfig controls repository walking, parsing, and filtering.
type ExtractConfig struct {
	Roots         []string
	Langs         map[string]bool
	Workers       int
	MinASTNodes   int
	MaxFileBytes  int64
	MaxFIMPerFile int
	CollectFIM    bool
	CollectMLM    bool
	DedupPairs    bool
}

func detectLanguage(filename string, src []byte) *grammars.LangEntry {
	return codeindex.DetectLanguage(filename, src)
}

func parseWithEntry(src []byte, entry *grammars.LangEntry) (*gotreesitter.BoundTree, error) {
	return codeindex.ParseWithEntry(src, entry)
}

func parseWithEntryContext(ctx context.Context, src []byte, entry *grammars.LangEntry) (*gotreesitter.BoundTree, error) {
	return codeindex.ParseWithEntryContext(ctx, src, entry)
}

func hasSyntaxError(root *gotreesitter.Node) bool {
	return codeindex.HasSyntaxError(root)
}

func countASTNodes(root *gotreesitter.Node) int {
	return codeindex.CountASTNodes(root)
}

func isGeneratedSource(path string, src []byte) bool {
	return codeindex.IsGeneratedSource(path, src)
}

func normalizeLangName(name string) string {
	return codeindex.NormalizeLangName(name)
}

func extractFileSymbols(repo, relPath, langName string, bt *gotreesitter.BoundTree) FileSymbols {
	return codeindex.ExtractFileSymbols(repo, relPath, langName, bt, CanonicalSkeletonHash)
}

func sha256Hex(parts ...string) string {
	h := sha256.New()
	for i, p := range parts {
		if i > 0 {
			h.Write([]byte{'\x00'})
		}
		h.Write([]byte(p))
	}
	return hex.EncodeToString(h.Sum(nil))
}

// walkAndParseRepos discovers, parses, and validates source files across roots concurrently.
func walkAndParseRepos(ctx context.Context, cfg ExtractConfig) ([]ParsedCorpusFile, error) {
	if cfg.Workers <= 0 {
		cfg.Workers = runtime.GOMAXPROCS(0)
	}
	if cfg.MinASTNodes <= 0 {
		cfg.MinASTNodes = 6
	}
	if cfg.MaxFileBytes <= 0 {
		cfg.MaxFileBytes = 512 * 1024
	}
	if cfg.MaxFIMPerFile <= 0 {
		cfg.MaxFIMPerFile = 8
	}

	candidates, err := codeindex.WalkRepoFiles(ctx, cfg.Roots, cfg.MaxFileBytes, nil)
	if err != nil {
		return nil, err
	}

	jobs := make(chan codeindex.WalkCandidate, cfg.Workers*2)
	results := make(chan ParsedCorpusFile, cfg.Workers*2)

	var wg sync.WaitGroup
	for w := 0; w < cfg.Workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for cand := range jobs {
				if ctx != nil && ctx.Err() != nil {
					return
				}
				parsed, ok := parseCandidateFile(ctx, cand.Repo, cand.AbsPath, cand.RelPath, cfg)
				if ok {
					results <- parsed
				}
			}
		}()
	}

	go func() {
		for _, c := range candidates {
			if ctx.Err() != nil {
				break
			}
			jobs <- c
		}
		close(jobs)
		wg.Wait()
		close(results)
	}()

	var out []ParsedCorpusFile
	for res := range results {
		out = append(out, res)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Repo != out[j].Repo {
			return out[i].Repo < out[j].Repo
		}
		return out[i].RelPath < out[j].RelPath
	})
	return out, nil
}

func parseCandidateFile(ctx context.Context, repo, absPath, relPath string, cfg ExtractConfig) (ParsedCorpusFile, bool) {
	if ctx != nil && ctx.Err() != nil {
		return ParsedCorpusFile{}, false
	}
	src, err := os.ReadFile(absPath)
	if err != nil || len(src) == 0 {
		return ParsedCorpusFile{}, false
	}
	if ctx != nil && ctx.Err() != nil {
		return ParsedCorpusFile{}, false
	}
	if isGeneratedSource(absPath, src) {
		return ParsedCorpusFile{}, false
	}
	entry := detectLanguage(absPath, src)
	if entry == nil {
		return ParsedCorpusFile{}, false
	}
	langName := normalizeLangName(entry.Name)
	if len(cfg.Langs) > 0 && !cfg.Langs[langName] && !cfg.Langs[entry.Name] {
		return ParsedCorpusFile{}, false
	}

	bt, err := parseWithEntryContext(ctx, src, entry)
	if err != nil || bt == nil {
		return ParsedCorpusFile{}, false
	}
	defer bt.Release()

	root := bt.RootNode()
	if hasSyntaxError(root) || countASTNodes(root) < cfg.MinASTNodes {
		return ParsedCorpusFile{}, false
	}

	syms := extractFileSymbols(repo, relPath, langName, bt)
	var (
		facts    gotreesitter.FactSet
		fimCands []FIMCandidate
		mlmSpans []codeindex.SemanticSpan
	)
	if cfg.CollectFIM {
		if fs, err := codeindex.ExtractFactsBound(bt, entry); err == nil {
			facts = fs
		}
		fimCands = collectFIMCandidates(bt, langName, syms, cfg.MaxFIMPerFile)
	}
	if cfg.CollectMLM {
		if spans, err := codeindex.ExtractSemanticSpansBound(bt, entry); err == nil {
			mlmSpans = spans
		}
	}

	return ParsedCorpusFile{
		Repo:          repo,
		AbsPath:       absPath,
		RelPath:       filepath.ToSlash(relPath),
		Language:      langName,
		Source:        src,
		Symbols:       syms,
		Facts:         facts,
		FIMCandidates: fimCands,
		SemanticSpans: mlmSpans,
	}, true
}

// ExtractEmbedPairs extracts docstring->body, signature->impl, and caller->callee retrieval pairs.
func ExtractEmbedPairs(ctx context.Context, cfg ExtractConfig) ([]EmbedPairRecord, error) {
	files, err := walkAndParseRepos(ctx, cfg)
	if err != nil {
		return nil, err
	}

	type fnEntry struct {
		file ParsedCorpusFile
		fn   FunctionInfo
	}
	repoFuncs := map[string]map[string][]fnEntry{}
	fileFuncs := map[string]map[string]FunctionInfo{}
	for _, f := range files {
		if repoFuncs[f.Repo] == nil {
			repoFuncs[f.Repo] = map[string][]fnEntry{}
		}
		fKey := f.Repo + ":" + f.RelPath
		fileFuncs[fKey] = map[string]FunctionInfo{}
		for _, fn := range f.Symbols.Functions {
			repoFuncs[f.Repo][fn.Name] = append(repoFuncs[f.Repo][fn.Name], fnEntry{file: f, fn: fn})
			fileFuncs[fKey][fn.Name] = fn
		}
	}

	var pairs []EmbedPairRecord
	seenSHA := map[string]bool{}
	emit := func(rec EmbedPairRecord) {
		rec.Query = strings.TrimSpace(rec.Query)
		rec.Positive = strings.TrimSpace(rec.Positive)
		if rec.Query == "" || rec.Positive == "" || rec.Query == rec.Positive {
			return
		}
		rec.SHA256 = sha256Hex(rec.PairType, rec.Language, rec.Symbol, rec.Query, rec.Positive)
		if cfg.DedupPairs && seenSHA[rec.SHA256] {
			return
		}
		seenSHA[rec.SHA256] = true
		pairs = append(pairs, rec)
	}

	for _, f := range files {
		fKey := f.Repo + ":" + f.RelPath
		for _, fn := range f.Symbols.Functions {
			if fn.Docstring != "" {
				emit(EmbedPairRecord{
					Repo:     f.Repo,
					File:     f.RelPath,
					Language: f.Language,
					Symbol:   fn.Name,
					PairType: "docstring_to_body",
					Query:    fn.Docstring,
					Positive: fn.FullText,
				})
			}
			if fn.Signature != "" && fn.FullText != "" {
				emit(EmbedPairRecord{
					Repo:     f.Repo,
					File:     f.RelPath,
					Language: f.Language,
					Symbol:   fn.Name,
					PairType: "signature_to_impl",
					Query:    fn.Signature,
					Positive: fn.FullText,
				})
			}
			for _, callee := range fn.Calls {
				if callee == fn.Name || isCommonNoiseSymbol(callee) {
					continue
				}
				var target *FunctionInfo
				if sameFileTarget, ok := fileFuncs[fKey][callee]; ok {
					target = &sameFileTarget
				} else if candidates := repoFuncs[f.Repo][callee]; len(candidates) > 0 && len(candidates) <= 3 {
					for i := range candidates {
						if candidates[i].file.Language == f.Language {
							t := candidates[i].fn
							target = &t
							break
						}
					}
				}
				if target == nil || target.FullText == "" {
					continue
				}
				emit(EmbedPairRecord{
					Repo:     f.Repo,
					File:     f.RelPath,
					Language: f.Language,
					Symbol:   fn.Name + "->" + target.Name,
					PairType: "caller_to_callee",
					Query:    fn.FullText,
					Positive: target.FullText,
				})
			}
		}
	}

	return pairs, nil
}

func isCommonNoiseSymbol(name string) bool {
	switch name {
	case "len", "cap", "make", "new", "append", "copy", "delete", "close", "panic", "recover",
		"print", "println", "printf", "sprintf", "errorf", "str", "int", "float", "bool",
		"list", "dict", "set", "tuple", "range", "enumerate", "super", "isinstance", "type",
		"log", "warn", "error", "info", "debug", "String", "Error", "main", "init":
		return true
	default:
		return len(name) < 2
	}
}
