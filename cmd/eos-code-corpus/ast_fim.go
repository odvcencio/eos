package main

import (
	"context"
	"fmt"
	"path"
	"path/filepath"
	"sort"
	"strings"

	"github.com/odvcencio/gotreesitter"
)

// FIMCandidate holds a valid semantic AST span before BoundTree release.
type FIMCandidate struct {
	NodeType   string
	Symbol     string
	StartByte  uint32
	EndByte    uint32
	Referenced []string
}

// ASTFIMRecord is a JSONL record for AST-node-aligned Fill-in-the-Middle training.
type ASTFIMRecord struct {
	Repo      string `json:"repo"`
	File      string `json:"file"`
	Language  string `json:"language"`
	NodeType  string `json:"node_type"`
	Symbol    string `json:"symbol,omitempty"`
	RepoCtx   string `json:"repo_ctx"`
	FIMPrefix string `json:"fim_prefix"`
	FIMSuffix string `json:"fim_suffix"`
	FIMMiddle string `json:"fim_middle"`
	Text      string `json:"text"`
	SHA256    string `json:"sha256"`
}

// MaskByteSpan records a semantic AST byte range within ASTMLMRecord.Text
// for AST-aware Masked Language Modeling.
type MaskByteSpan struct {
	StartByte uint32 `json:"start_byte"`
	EndByte   uint32 `json:"end_byte"`
	Kind      string `json:"kind"`
}

// ASTMLMRecord is a JSONL record for AST-aware Masked Language Modeling (ast-mlm).
type ASTMLMRecord struct {
	Repo        string         `json:"repo"`
	File        string         `json:"file"`
	Language    string         `json:"language"`
	Text        string         `json:"text"`
	MaskSpans   []MaskByteSpan `json:"mask_spans"`
	SymbolCount int            `json:"symbol_count"`
	SHA256      string         `json:"sha256"`
}

type repoSymbolEntry struct {
	file      string
	pkg       string
	language  string
	name      string
	signature string
	isType    bool
}

var fimControlFlowTypes = map[string]bool{
	"if_statement":                true,
	"for_statement":               true,
	"for_in_statement":            true,
	"while_statement":             true,
	"switch_statement":            true,
	"expression_switch_statement": true,
	"type_switch_statement":       true,
	"match_expression":            true,
	"try_statement":               true,
	"with_statement":              true,
}

var fimFunctionParentTypes = map[string]bool{
	"function_declaration":    true,
	"method_declaration":      true,
	"function_definition":     true,
	"method_definition":       true,
	"function_item":           true,
	"constructor_declaration": true,
	"arrow_function":          true,
	"function_expression":     true,
}

// collectFIMCandidates walks a BoundTree and extracts bounded semantic AST spans.
func collectFIMCandidates(bt *gotreesitter.BoundTree, langName string, syms FileSymbols, maxPerFile int) []FIMCandidate {
	root := bt.RootNode()
	lang := bt.Language()
	src := bt.Source()
	if root == nil || len(src) == 0 {
		return nil
	}

	var raw []FIMCandidate
	seenSpan := map[uint64]bool{}
	fileLen := uint32(len(src))

	gotreesitter.Walk(root, func(n *gotreesitter.Node, _ int) gotreesitter.WalkAction {
		if n == nil || n == root || n.IsError() || n.IsMissing() {
			return gotreesitter.WalkContinue
		}
		typ := n.Type(lang)
		start := n.StartByte()
		end := n.EndByte()
		if end <= start || end > fileLen {
			return gotreesitter.WalkContinue
		}
		spanLen := end - start
		if spanLen < 12 || spanLen > 4096 || (start == 0 && end == fileLen) {
			return gotreesitter.WalkContinue
		}

		isCandidate := false
		switch {
		case typ == "block" || typ == "statement_block" || typ == "compound_statement":
			if p := n.Parent(); p != nil && fimFunctionParentTypes[p.Type(lang)] {
				isCandidate = true
			}
		case fimControlFlowTypes[typ]:
			isCandidate = true
		case typ == "return_statement":
			isCandidate = true
		case typ == "expression_statement":
			if containsCallNode(n, lang) {
				isCandidate = true
			}
		}
		if !isCandidate {
			return gotreesitter.WalkContinue
		}

		key := (uint64(start) << 32) | uint64(end)
		if seenSpan[key] {
			return gotreesitter.WalkContinue
		}
		seenSpan[key] = true

		text := strings.TrimSpace(n.Text(src))
		if len(text) < 12 {
			return gotreesitter.WalkContinue
		}

		enclosing := findEnclosingFunctionName(n, syms.Functions)
		refs := collectNodeIdentifiers(n, lang, src)
		raw = append(raw, FIMCandidate{
			NodeType:   typ,
			Symbol:     enclosing,
			StartByte:  start,
			EndByte:    end,
			Referenced: refs,
		})
		return gotreesitter.WalkContinue
	})

	// Prefer diverse node types (function body, control flow, return/call) deterministically.
	sort.Slice(raw, func(i, j int) bool {
		pi := fimNodePriority(raw[i].NodeType)
		pj := fimNodePriority(raw[j].NodeType)
		if pi != pj {
			return pi < pj
		}
		return raw[i].StartByte < raw[j].StartByte
	})

	if maxPerFile > 0 && len(raw) > maxPerFile {
		raw = raw[:maxPerFile]
	}
	return raw
}

func fimNodePriority(typ string) int {
	switch typ {
	case "block", "statement_block", "compound_statement":
		return 0
	case "return_statement", "expression_statement":
		return 2
	default:
		return 1
	}
}

func containsCallNode(n *gotreesitter.Node, lang *gotreesitter.Language) bool {
	found := false
	gotreesitter.Walk(n, func(cur *gotreesitter.Node, _ int) gotreesitter.WalkAction {
		ct := cur.Type(lang)
		if ct == "call_expression" || ct == "call" || ct == "method_invocation" {
			found = true
			return gotreesitter.WalkStop
		}
		return gotreesitter.WalkContinue
	})
	return found
}

func findEnclosingFunctionName(n *gotreesitter.Node, funcs []FunctionInfo) string {
	s := n.StartByte()
	e := n.EndByte()
	for _, fn := range funcs {
		if s >= fn.StartByte && e <= fn.EndByte {
			return fn.Name
		}
	}
	return ""
}

func collectNodeIdentifiers(n *gotreesitter.Node, lang *gotreesitter.Language, src []byte) []string {
	seen := map[string]bool{}
	var out []string
	gotreesitter.Walk(n, func(cur *gotreesitter.Node, _ int) gotreesitter.WalkAction {
		if identifierNodeTypes[cur.Type(lang)] {
			txt := strings.TrimSpace(cur.Text(src))
			if len(txt) >= 2 && !seen[txt] {
				seen[txt] = true
				out = append(out, txt)
			}
		}
		return gotreesitter.WalkContinue
	})
	sort.Strings(out)
	return out
}

// BuildASTFIM generates AST-aligned Fill-in-the-Middle records with resolved <|repo_ctx|> blocks.
func BuildASTFIM(ctx context.Context, cfg ExtractConfig) ([]ASTFIMRecord, error) {
	cfg.CollectFIM = true
	files, err := walkAndParseRepos(ctx, cfg)
	if err != nil {
		return nil, err
	}

	// Build repo-scoped symbol index mapping repo -> symbol name -> definitions.
	repoIndex := map[string]map[string][]repoSymbolEntry{}
	repoFiles := map[string][]ParsedCorpusFile{}
	for _, f := range files {
		repoFiles[f.Repo] = append(repoFiles[f.Repo], f)
		if repoIndex[f.Repo] == nil {
			repoIndex[f.Repo] = map[string][]repoSymbolEntry{}
		}
		for _, t := range f.Symbols.Types {
			repoIndex[f.Repo][t.Name] = append(repoIndex[f.Repo][t.Name], repoSymbolEntry{
				file:      f.RelPath,
				pkg:       f.Symbols.PackageName,
				language:  f.Language,
				name:      t.Name,
				signature: t.Signature,
				isType:    true,
			})
		}
		for _, fn := range f.Symbols.Functions {
			repoIndex[f.Repo][fn.Name] = append(repoIndex[f.Repo][fn.Name], repoSymbolEntry{
				file:      f.RelPath,
				pkg:       f.Symbols.PackageName,
				language:  f.Language,
				name:      fn.Name,
				signature: fn.Signature,
				isType:    false,
			})
		}
	}

	var out []ASTFIMRecord
	seenSHA := map[string]bool{}

	for _, f := range files {
		idx := repoIndex[f.Repo]
		srcStr := string(f.Source)
		for _, cand := range f.FIMCandidates {
			if int(cand.EndByte) > len(srcStr) || cand.StartByte >= cand.EndByte {
				continue
			}
			prefix := srcStr[:cand.StartByte]
			middle := srcStr[cand.StartByte:cand.EndByte]
			suffix := srcStr[cand.EndByte:]

			repoCtx := buildRepoContextBlock(f, cand, idx, repoFiles[f.Repo])
			text := fmt.Sprintf("<|repo_ctx|>%s\n<|fim_prefix|>%s<|fim_suffix|>%s<|fim_middle|>%s",
				repoCtx, prefix, suffix, middle)

			h := sha256Hex(f.Repo, f.RelPath, cand.NodeType, repoCtx, prefix, suffix, middle)
			if seenSHA[h] {
				continue
			}
			seenSHA[h] = true

			out = append(out, ASTFIMRecord{
				Repo:      f.Repo,
				File:      f.RelPath,
				Language:  f.Language,
				NodeType:  cand.NodeType,
				Symbol:    cand.Symbol,
				RepoCtx:   repoCtx,
				FIMPrefix: prefix,
				FIMSuffix: suffix,
				FIMMiddle: middle,
				Text:      text,
				SHA256:    h,
			})
		}
	}
	return out, nil
}

func buildRepoContextBlock(f ParsedCorpusFile, cand FIMCandidate, idx map[string][]repoSymbolEntry, peers []ParsedCorpusFile) string {
	var lines []string
	lines = append(lines, fmt.Sprintf("// file: %s (%s)", f.RelPath, f.Language))
	if f.Symbols.PackageName != "" {
		lines = append(lines, fmt.Sprintf("// package: %s", f.Symbols.PackageName))
	}
	if len(f.Symbols.Imports) > 0 {
		imps := append([]string(nil), f.Symbols.Imports...)
		sort.Strings(imps)
		if len(imps) > 8 {
			imps = imps[:8]
		}
		lines = append(lines, fmt.Sprintf("// imports: %s", strings.Join(imps, ", ")))
	}

	seenSig := map[string]bool{}
	var ctxSigs []string
	addSig := func(file, sig string) {
		sig = strings.TrimSpace(sig)
		if sig == "" || seenSig[sig] {
			return
		}
		seenSig[sig] = true
		ctxSigs = append(ctxSigs, fmt.Sprintf("// from %s\n%s", file, sig))
	}

	// 1. Resolve identifiers referenced in the masked node and file against repo symbols.
	queryIdents := make([]string, 0, len(cand.Referenced)+len(f.Symbols.Identifiers))
	queryIdents = append(queryIdents, cand.Referenced...)
	queryIdents = append(queryIdents, f.Symbols.Identifiers...)

	fDir := path.Dir(filepath.ToSlash(f.RelPath))
	for _, id := range queryIdents {
		if id == cand.Symbol {
			continue
		}
		entries := idx[id]
		if len(entries) == 0 {
			continue
		}
		// Prefer same-file types, then same-package/dir peers, then imported/repo peers.
		best := entries[0]
		bestScore := -1
		for _, e := range entries {
			if e.language != f.Language {
				continue
			}
			score := 1
			if e.file == f.RelPath && e.isType {
				score = 4
			} else if e.file != f.RelPath && ((f.Symbols.PackageName != "" && e.pkg == f.Symbols.PackageName) || path.Dir(filepath.ToSlash(e.file)) == fDir) {
				score = 3
			} else if e.file != f.RelPath {
				score = 2
			}
			if score > bestScore {
				bestScore = score
				best = e
			}
		}
		if bestScore > 0 && !(best.file == f.RelPath && !best.isType) {
			addSig(best.file, best.signature)
		}
		if len(ctxSigs) >= 12 {
			break
		}
	}

	// 2. Include key types and sibling function signatures from the same file (via FileSymbols & Facts).
	for _, t := range f.Symbols.Types {
		if len(ctxSigs) >= 12 {
			break
		}
		addSig(f.RelPath, t.Signature)
	}
	for _, fn := range f.Symbols.Functions {
		if len(ctxSigs) >= 12 {
			break
		}
		if fn.Name == cand.Symbol {
			continue
		}
		addSig(f.RelPath, fn.Signature)
	}
	if len(ctxSigs) < 12 && len(f.Facts.Declarations) > 0 {
		containerFields := map[string][]string{}
		for _, d := range f.Facts.Declarations {
			if d.Container != "" && d.Name != "" && (d.Kind == "field" || d.Kind == "method") {
				containerFields[d.Container] = append(containerFields[d.Container], d.Name)
			}
		}
		containers := make([]string, 0, len(containerFields))
		for c := range containerFields {
			containers = append(containers, c)
		}
		sort.Strings(containers)
		for _, c := range containers {
			if len(ctxSigs) >= 12 {
				break
			}
			members := containerFields[c]
			if len(members) > 6 {
				members = members[:6]
			}
			sig := fmt.Sprintf("// members %s: %s", c, strings.Join(members, ", "))
			if !seenSig[sig] {
				seenSig[sig] = true
				ctxSigs = append(ctxSigs, sig)
			}
		}
	}

	// 3. Include peer signatures from same package/dir or imported files if budget remains.
	if len(ctxSigs) < 10 {
		for _, peer := range peers {
			if peer.RelPath == f.RelPath || peer.Language != f.Language {
				continue
			}
			samePkg := (f.Symbols.PackageName != "" && peer.Symbols.PackageName == f.Symbols.PackageName) ||
				path.Dir(filepath.ToSlash(peer.RelPath)) == fDir
			imported := false
			for _, imp := range f.Symbols.Imports {
				if importMatchesFile(f.RelPath, imp, peer) {
					imported = true
					break
				}
			}
			if !samePkg && !imported {
				continue
			}
			for _, t := range peer.Symbols.Types {
				addSig(peer.RelPath, t.Signature)
				if len(ctxSigs) >= 12 {
					break
				}
			}
			for _, fn := range peer.Symbols.Functions {
				if fn.Exported {
					addSig(peer.RelPath, fn.Signature)
				}
				if len(ctxSigs) >= 12 {
					break
				}
			}
			if len(ctxSigs) >= 12 {
				break
			}
		}
	}

	if len(ctxSigs) > 0 {
		lines = append(lines, ctxSigs...)
	}
	return strings.Join(lines, "\n")
}

// BuildASTMLM extracts ASTMLMRecord entries with semantic AST MaskSpans for native eos train-mlm.
func BuildASTMLM(ctx context.Context, cfg ExtractConfig) ([]ASTMLMRecord, error) {
	cfg.CollectMLM = true
	files, err := walkAndParseRepos(ctx, cfg)
	if err != nil {
		return nil, err
	}

	out := make([]ASTMLMRecord, 0, len(files))
	seen := map[string]bool{}
	for _, f := range files {
		srcLen := uint32(len(f.Source))
		if srcLen == 0 {
			continue
		}
		spans := make([]MaskByteSpan, 0, len(f.SemanticSpans))
		for _, sp := range f.SemanticSpans {
			if sp.StartByte < sp.EndByte && sp.EndByte <= srcLen {
				spans = append(spans, MaskByteSpan{
					StartByte: sp.StartByte,
					EndByte:   sp.EndByte,
					Kind:      sp.Kind,
				})
			}
		}
		if len(spans) == 0 {
			continue
		}

		text := string(f.Source)
		recSHA := sha256Hex(f.Repo, f.RelPath, f.Language, text)
		dedupKey := recSHA
		if cfg.DedupPairs {
			dedupKey = sha256Hex(f.Language, text)
		}
		if seen[dedupKey] {
			continue
		}
		seen[dedupKey] = true

		out = append(out, ASTMLMRecord{
			Repo:        f.Repo,
			File:        f.RelPath,
			Language:    f.Language,
			Text:        text,
			MaskSpans:   spans,
			SymbolCount: len(f.Symbols.Types) + len(f.Symbols.Functions),
			SHA256:      recSHA,
		})
	}
	return out, nil
}
