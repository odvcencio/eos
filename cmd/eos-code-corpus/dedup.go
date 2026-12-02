package main

import (
	"context"
	"path"
	"path/filepath"
	"sort"
	"strings"

	"github.com/odvcencio/gotreesitter"
)

// RepoPackFileEntry records per-file metadata inside a packed repository document.
type RepoPackFileEntry struct {
	File          string   `json:"file"`
	Language      string   `json:"language"`
	PackageName   string   `json:"package_name,omitempty"`
	SkeletonHash  string   `json:"skeleton_hash"`
	Imports       []string `json:"imports,omitempty"`
	ExportedTypes []string `json:"exported_types,omitempty"`
	ExportedFuncs []string `json:"exported_funcs,omitempty"`
}

// RepoPackRecord is a dependency-ordered, deduplicated repository document JSONL record.
type RepoPackRecord struct {
	Repo             string              `json:"repo"`
	Languages        []string            `json:"languages"`
	FileCount        int                 `json:"file_count"`
	DedupedFiles     int                 `json:"deduped_files"`
	DedupedFunctions int                 `json:"deduped_functions"`
	Files            []RepoPackFileEntry `json:"files"`
	Text             string              `json:"text"`
	SHA256           string              `json:"sha256"`
}

var commentNodeTypes = map[string]bool{
	"comment":       true,
	"line_comment":  true,
	"block_comment": true,
}

var identifierNodeTypes = map[string]bool{
	"identifier":                    true,
	"field_identifier":              true,
	"type_identifier":               true,
	"property_identifier":           true,
	"package_identifier":            true,
	"namespace_identifier":          true,
	"shorthand_property_identifier": true,
	"shorthand_field_identifier":    true,
	"simple_identifier":             true,
	"label_name":                    true,
}

var literalNodeTypes = map[string]bool{
	"int_literal":                true,
	"float_literal":              true,
	"imaginary_literal":          true,
	"number_literal":             true,
	"number":                     true,
	"integer":                    true,
	"float":                      true,
	"string_literal":             true,
	"interpreted_string_literal": true,
	"raw_string_literal":         true,
	"string":                     true,
	"string_content":             true,
	"template_string":            true,
	"char_literal":               true,
	"rune_literal":               true,
	"true":                       true,
	"false":                      true,
	"boolean":                    true,
	"null":                       true,
	"nil":                        true,
	"none":                       true,
}

func isCommentNodeType(nodeType string) bool {
	return commentNodeTypes[nodeType]
}

// CanonicalASTSkeleton renders an S-expression-like structural skeleton where
// comments are omitted and identifiers/literals are replaced by their node kind.
// Two alpha-renamed clones yield the exact same skeleton string.
func CanonicalASTSkeleton(node *gotreesitter.Node, lang *gotreesitter.Language, src []byte) string {
	var b strings.Builder
	writeCanonicalSkeleton(&b, node, lang, src)
	return b.String()
}

// CanonicalSkeletonHash returns the SHA-256 hex digest of CanonicalASTSkeleton.
func CanonicalSkeletonHash(node *gotreesitter.Node, lang *gotreesitter.Language, src []byte) string {
	return sha256Hex(CanonicalASTSkeleton(node, lang, src))
}

func writeCanonicalSkeleton(b *strings.Builder, n *gotreesitter.Node, lang *gotreesitter.Language, src []byte) {
	if n == nil {
		return
	}
	typ := n.Type(lang)
	if commentNodeTypes[typ] {
		return
	}
	if identifierNodeTypes[typ] || literalNodeTypes[typ] {
		b.WriteByte('(')
		b.WriteString(typ)
		b.WriteByte(')')
		return
	}
	if n.ChildCount() == 0 {
		b.WriteByte('(')
		if n.IsNamed() {
			b.WriteString(typ)
		} else {
			tok := strings.TrimSpace(n.Text(src))
			if tok == "" {
				tok = typ
			}
			b.WriteString(tok)
		}
		b.WriteByte(')')
		return
	}

	b.WriteByte('(')
	b.WriteString(typ)
	for i := 0; i < n.ChildCount(); i++ {
		ch := n.Child(i)
		if ch == nil || commentNodeTypes[ch.Type(lang)] {
			continue
		}
		b.WriteByte(' ')
		writeCanonicalSkeleton(b, ch, lang, src)
	}
	b.WriteByte(')')
}

// DeduplicateFunctions collapses functions with identical canonical AST-skeleton hashes,
// preserving deterministic order of first occurrence.
func DeduplicateFunctions(funcs []FunctionInfo) ([]FunctionInfo, int) {
	if len(funcs) == 0 {
		return nil, 0
	}
	seen := make(map[string]bool, len(funcs))
	out := make([]FunctionInfo, 0, len(funcs))
	dropped := 0
	for _, fn := range funcs {
		if fn.SkeletonHash != "" && seen[fn.SkeletonHash] {
			dropped++
			continue
		}
		if fn.SkeletonHash != "" {
			seen[fn.SkeletonHash] = true
		}
		out = append(out, fn)
	}
	return out, dropped
}

// BuildRepoPacks groups parsed files by repo, topologically orders definitions
// before usages, deduplicates via canonical AST-skeleton hashes, and emits
// repo documents with <|file|> markers.
func BuildRepoPacks(ctx context.Context, cfg ExtractConfig) ([]RepoPackRecord, error) {
	files, err := walkAndParseRepos(ctx, cfg)
	if err != nil {
		return nil, err
	}

	byRepo := map[string][]ParsedCorpusFile{}
	var repoNames []string
	for _, f := range files {
		if _, ok := byRepo[f.Repo]; !ok {
			repoNames = append(repoNames, f.Repo)
		}
		byRepo[f.Repo] = append(byRepo[f.Repo], f)
	}
	sort.Strings(repoNames)

	records := make([]RepoPackRecord, 0, len(repoNames))
	for _, repo := range repoNames {
		ordered := topoSortRepoFiles(byRepo[repo])
		seenFileHashes := map[string]bool{}
		seenFuncHashes := map[string]bool{}
		langSet := map[string]bool{}
		var keptEntries []RepoPackFileEntry
		var docBuilder strings.Builder
		dedupedFiles := 0
		dedupedFuncs := 0

		for _, f := range ordered {
			if f.Symbols.SkeletonHash != "" && seenFileHashes[f.Symbols.SkeletonHash] {
				dedupedFiles++
				continue
			}

			// If a file defines no unique types and all of its functions are
			// canonical AST-skeleton clones of already-emitted functions, collapse it.
			if len(f.Symbols.Types) == 0 && len(f.Symbols.Functions) > 0 {
				allClones := true
				for _, fn := range f.Symbols.Functions {
					if fn.SkeletonHash == "" || !seenFuncHashes[fn.SkeletonHash] {
						allClones = false
						break
					}
				}
				if allClones {
					dedupedFiles++
					dedupedFuncs += len(f.Symbols.Functions)
					continue
				}
			}

			if f.Symbols.SkeletonHash != "" {
				seenFileHashes[f.Symbols.SkeletonHash] = true
			}
			for _, fn := range f.Symbols.Functions {
				if fn.SkeletonHash != "" {
					if seenFuncHashes[fn.SkeletonHash] {
						dedupedFuncs++
					} else {
						seenFuncHashes[fn.SkeletonHash] = true
					}
				}
			}

			langSet[f.Language] = true
			entry := RepoPackFileEntry{
				File:          f.RelPath,
				Language:      f.Language,
				PackageName:   f.Symbols.PackageName,
				SkeletonHash:  f.Symbols.SkeletonHash,
				Imports:       append([]string(nil), f.Symbols.Imports...),
				ExportedTypes: exportedTypeNames(f.Symbols.Types),
				ExportedFuncs: exportedFuncNames(f.Symbols.Functions),
			}
			keptEntries = append(keptEntries, entry)

			if docBuilder.Len() > 0 {
				docBuilder.WriteByte('\n')
			}
			docBuilder.WriteString("<|file|> ")
			docBuilder.WriteString(f.RelPath)
			docBuilder.WriteByte('\n')
			docBuilder.WriteString(strings.TrimRight(string(f.Source), "\n"))
			docBuilder.WriteByte('\n')
		}

		if len(keptEntries) == 0 {
			continue
		}
		langs := make([]string, 0, len(langSet))
		for l := range langSet {
			langs = append(langs, l)
		}
		sort.Strings(langs)

		text := docBuilder.String()
		records = append(records, RepoPackRecord{
			Repo:             repo,
			Languages:        langs,
			FileCount:        len(keptEntries),
			DedupedFiles:     dedupedFiles,
			DedupedFunctions: dedupedFuncs,
			Files:            keptEntries,
			Text:             text,
			SHA256:           sha256Hex(repo, text),
		})
	}
	return records, nil
}

func exportedTypeNames(types []TypeInfo) []string {
	var out []string
	for _, t := range types {
		if t.Exported {
			out = append(out, t.Name)
		}
	}
	return out
}

func exportedFuncNames(funcs []FunctionInfo) []string {
	var out []string
	for _, f := range funcs {
		if f.Exported {
			out = append(out, f.Name)
		}
	}
	return out
}

// topoSortRepoFiles orders files so definitions/dependencies precede consumers.
func topoSortRepoFiles(files []ParsedCorpusFile) []ParsedCorpusFile {
	n := len(files)
	if n <= 1 {
		return files
	}

	sorted := append([]ParsedCorpusFile(nil), files...)
	sort.Slice(sorted, func(i, j int) bool {
		return sorted[i].RelPath < sorted[j].RelPath
	})

	// Index defined symbols per file and which files own which directory/module paths.
	definedInFile := make([]map[string]bool, n)
	symbolOwners := map[string][]int{}
	identSet := make([]map[string]bool, n)
	for i, f := range sorted {
		definedInFile[i] = map[string]bool{}
		for _, t := range f.Symbols.Types {
			definedInFile[i][t.Name] = true
			symbolOwners[t.Name] = append(symbolOwners[t.Name], i)
		}
		for _, fn := range f.Symbols.Functions {
			definedInFile[i][fn.Name] = true
			symbolOwners[fn.Name] = append(symbolOwners[fn.Name], i)
		}
		identSet[i] = make(map[string]bool, len(f.Symbols.Identifiers))
		for _, id := range f.Symbols.Identifiers {
			identSet[i][id] = true
		}
	}

	// Build adjacency: edge dep -> consumer.
	adj := make([]map[int]bool, n)
	inDeg := make([]int, n)
	for i := 0; i < n; i++ {
		adj[i] = map[int]bool{}
	}
	addEdge := func(dep, consumer int) {
		if dep == consumer || adj[dep][consumer] {
			return
		}
		adj[dep][consumer] = true
		inDeg[consumer]++
	}

	for consumerIdx, consumer := range sorted {
		// 1. Explicit import matching.
		for _, imp := range consumer.Symbols.Imports {
			for depIdx, dep := range sorted {
				if depIdx == consumerIdx {
					continue
				}
				if importMatchesFile(consumer.RelPath, imp, dep) {
					addEdge(depIdx, consumerIdx)
				}
			}
		}
		// 2. Unique cross-file symbol reference within same repo (when consumer references symbol not defined in itself).
		for sym, owners := range symbolOwners {
			if len(owners) != 1 {
				continue
			}
			ownerIdx := owners[0]
			if ownerIdx == consumerIdx || definedInFile[consumerIdx][sym] {
				continue
			}
			if identSet[consumerIdx][sym] && sorted[ownerIdx].Language == consumer.Language {
				addEdge(ownerIdx, consumerIdx)
			}
		}
	}

	// Deterministic Kahn's topological sort with lexical tie-breaking.
	emitted := make([]bool, n)
	result := make([]ParsedCorpusFile, 0, n)
	for len(result) < n {
		var ready []int
		for i := 0; i < n; i++ {
			if !emitted[i] && inDeg[i] == 0 {
				ready = append(ready, i)
			}
		}
		var pick int
		if len(ready) > 0 {
			pick = ready[0] // already sorted by RelPath
		} else {
			// Break cycle deterministically: lowest remaining in-degree, then RelPath.
			pick = -1
			for i := 0; i < n; i++ {
				if emitted[i] {
					continue
				}
				if pick < 0 || inDeg[i] < inDeg[pick] {
					pick = i
				}
			}
		}
		emitted[pick] = true
		result = append(result, sorted[pick])
		for next := range adj[pick] {
			if inDeg[next] > 0 {
				inDeg[next]--
			}
		}
	}
	return result
}

func importMatchesFile(consumerRel, imp string, dep ParsedCorpusFile) bool {
	imp = strings.TrimSpace(imp)
	if imp == "" {
		return false
	}
	depRel := filepath.ToSlash(dep.RelPath)
	depDir := path.Dir(depRel)
	depBase := strings.TrimSuffix(path.Base(depRel), path.Ext(depRel))
	depNoExt := strings.TrimSuffix(depRel, path.Ext(depRel))

	switch dep.Language {
	case "go":
		if depDir == "." {
			return false
		}
		return imp == depDir || strings.HasSuffix(imp, "/"+depDir)
	case "python":
		mod := strings.ReplaceAll(strings.TrimSuffix(depNoExt, "/__init__"), "/", ".")
		cleanImp := strings.TrimLeft(imp, ".")
		if cleanImp == "" {
			return false
		}
		if mod == cleanImp || strings.HasSuffix(mod, "."+cleanImp) || strings.HasPrefix(cleanImp, mod+".") {
			return true
		}
		if strings.HasPrefix(imp, ".") {
			consumerDir := path.Dir(filepath.ToSlash(consumerRel))
			target := path.Clean(path.Join(consumerDir, strings.ReplaceAll(cleanImp, ".", "/")))
			return target == depNoExt || target == depDir
		}
		return depBase == cleanImp
	case "typescript", "javascript":
		if strings.HasPrefix(imp, ".") {
			consumerDir := path.Dir(filepath.ToSlash(consumerRel))
			resolved := path.Clean(path.Join(consumerDir, imp))
			return resolved == depNoExt || resolved+"/index" == depNoExt
		}
		return imp == depNoExt || strings.HasSuffix(depNoExt, "/"+imp)
	case "rust":
		clean := strings.TrimPrefix(imp, "crate::")
		parts := strings.Split(clean, "::")
		if len(parts) > 0 && (parts[0] == depBase || strings.Contains(depNoExt, strings.Join(parts, "/"))) {
			return true
		}
	case "c", "cpp":
		return path.Base(imp) == path.Base(depRel) || strings.HasSuffix(depRel, imp)
	case "java":
		javaPath := strings.ReplaceAll(imp, ".", "/")
		return strings.HasSuffix(depNoExt, javaPath)
	}
	return false
}
