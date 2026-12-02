package codeindex

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io/fs"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"unicode"

	"github.com/odvcencio/gotreesitter"
	"github.com/odvcencio/gotreesitter/grammars"
)

// TypeInfo describes an extracted type/class/struct/interface/enum declaration.
type TypeInfo struct {
	Name      string `json:"name"`
	Kind      string `json:"kind"`
	Signature string `json:"signature"`
	FullText  string `json:"full_text,omitempty"`
	Exported  bool   `json:"exported"`
	StartByte uint32 `json:"start_byte"`
	EndByte   uint32 `json:"end_byte"`
	StartLine int    `json:"start_line,omitempty"`
	EndLine   int    `json:"end_line,omitempty"`
}

// FunctionInfo describes an extracted function or method declaration.
type FunctionInfo struct {
	Name         string   `json:"name"`
	Kind         string   `json:"kind"`
	Signature    string   `json:"signature"`
	Docstring    string   `json:"docstring,omitempty"`
	Body         string   `json:"body"`
	FullText     string   `json:"full_text"`
	SkeletonHash string   `json:"skeleton_hash"`
	Calls        []string `json:"calls,omitempty"`
	Exported     bool     `json:"exported"`
	StartByte    uint32   `json:"start_byte"`
	EndByte      uint32   `json:"end_byte"`
	BodyStart    uint32   `json:"body_start"`
	BodyEnd      uint32   `json:"body_end"`
	StartLine    int      `json:"start_line,omitempty"`
	EndLine      int      `json:"end_line,omitempty"`
}

// FileSymbols aggregates parsed AST symbols, imports, and identifiers for one file.
type FileSymbols struct {
	Repo         string         `json:"repo"`
	RelPath      string         `json:"file"`
	Language     string         `json:"language"`
	PackageName  string         `json:"package_name,omitempty"`
	Imports      []string       `json:"imports,omitempty"`
	Types        []TypeInfo     `json:"types,omitempty"`
	Functions    []FunctionInfo `json:"functions,omitempty"`
	Identifiers  []string       `json:"identifiers,omitempty"`
	SkeletonHash string         `json:"skeleton_hash"`
}

// WalkCandidate represents a discovered regular source file under a root.
type WalkCandidate struct {
	Repo    string
	AbsPath string
	RelPath string
}

// SkeletonHashFunc optionally hashes an AST subtree into a canonical digest.
type SkeletonHashFunc func(node *gotreesitter.Node, lang *gotreesitter.Language, src []byte) string

var (
	parserPoolsMu sync.RWMutex
	parserPools   = map[string]*gotreesitter.ParserPool{}
)

// DefaultSkipDirs names build/vendor/vcs/output directories skipped by repository walkers.
var DefaultSkipDirs = map[string]bool{
	".git":         true,
	".hg":          true,
	".svn":         true,
	".eos-index":   true,
	"node_modules": true,
	"vendor":       true,
	"dist":         true,
	"build":        true,
	"target":       true,
	"__pycache__":  true,
	".venv":        true,
	"venv":         true,
	".idea":        true,
	".vscode":      true,
}

var extensionFallbackMap = map[string]string{
	".go":   "go",
	".py":   "python",
	".pyi":  "python",
	".ts":   "typescript",
	".mts":  "typescript",
	".cts":  "typescript",
	".tsx":  "tsx",
	".js":   "javascript",
	".mjs":  "javascript",
	".cjs":  "javascript",
	".jsx":  "javascript",
	".rs":   "rust",
	".c":    "c",
	".h":    "c",
	".cpp":  "cpp",
	".cc":   "cpp",
	".cxx":  "cpp",
	".hpp":  "cpp",
	".hh":   "cpp",
	".hxx":  "cpp",
	".java": "java",
}

var commentNodeTypes = map[string]bool{
	"comment":       true,
	"line_comment":  true,
	"block_comment": true,
}

func getParserPool(entry *grammars.LangEntry) *gotreesitter.ParserPool {
	parserPoolsMu.RLock()
	pool, ok := parserPools[entry.Name]
	parserPoolsMu.RUnlock()
	if ok {
		return pool
	}
	parserPoolsMu.Lock()
	defer parserPoolsMu.Unlock()
	if pool, ok = parserPools[entry.Name]; ok {
		return pool
	}
	pool = gotreesitter.NewParserPool(entry.Language(), gotreesitter.WithParserPoolTimeoutMicros(10_000_000))
	parserPools[entry.Name] = pool
	return pool
}

// DetectLanguage resolves a gotreesitter LangEntry using grammars.DetectLanguage,
// an explicit extension fallback map, and shebang inspection.
func DetectLanguage(filename string, src []byte) *grammars.LangEntry {
	if entry := grammars.DetectLanguage(filename); entry != nil && entry.Language != nil {
		return entry
	}
	ext := strings.ToLower(filepath.Ext(filename))
	if langName, ok := extensionFallbackMap[ext]; ok {
		if entry := grammars.DetectLanguageByName(langName); entry != nil && entry.Language != nil {
			return entry
		}
	}
	if len(src) > 0 {
		firstLine := string(src)
		if idx := strings.IndexByte(firstLine, '\n'); idx >= 0 {
			firstLine = firstLine[:idx]
		}
		if entry := grammars.DetectLanguageByShebang(firstLine); entry != nil && entry.Language != nil {
			return entry
		}
	}
	return nil
}

// ParseWithEntry parses source bytes using a pooled parser for entry.
func ParseWithEntry(src []byte, entry *grammars.LangEntry) (*gotreesitter.BoundTree, error) {
	if entry == nil || entry.Language == nil {
		return nil, fmt.Errorf("missing language entry")
	}
	lang := entry.Language()
	if lang == nil {
		return nil, fmt.Errorf("nil language for %s", entry.Name)
	}
	pool := getParserPool(entry)
	var (
		tree *gotreesitter.Tree
		err  error
	)
	if entry.TokenSourceFactory != nil {
		ts := entry.TokenSourceFactory(src, lang)
		tree, err = pool.ParseWithTokenSource(src, ts)
	} else {
		tree, err = pool.Parse(src)
	}
	if err != nil {
		return nil, err
	}
	return gotreesitter.Bind(tree), nil
}

// ParseWithEntryContext parses source bytes with cooperative cancellation using
// entry.ParseContext when ctx carries a deadline/cancellation channel or when
// entry has no pool key, falling back safely to the pooled parser otherwise.
func ParseWithEntryContext(ctx context.Context, src []byte, entry *grammars.LangEntry) (*gotreesitter.BoundTree, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if entry == nil || entry.Language == nil {
		return nil, fmt.Errorf("missing language entry")
	}
	lang := entry.Language()
	if lang == nil {
		return nil, fmt.Errorf("nil language for %s", entry.Name)
	}
	if ctx.Done() != nil || entry.Name == "" {
		tree, err := entry.ParseContext(ctx, src)
		if err != nil {
			if tree != nil {
				tree.Release()
			}
			return nil, err
		}
		if tree != nil {
			return gotreesitter.Bind(tree), nil
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
	}
	return ParseWithEntry(src, entry)
}

// HasSyntaxError returns true when root is nil, HasError() is set, or any node is an error/missing node.
func HasSyntaxError(root *gotreesitter.Node) bool {
	if root == nil || root.HasError() {
		return true
	}
	found := false
	gotreesitter.Walk(root, func(n *gotreesitter.Node, _ int) gotreesitter.WalkAction {
		if n.IsError() || n.IsMissing() {
			found = true
			return gotreesitter.WalkStop
		}
		return gotreesitter.WalkContinue
	})
	return found
}

// CountASTNodes returns the total node count in the syntax tree.
func CountASTNodes(root *gotreesitter.Node) int {
	if root == nil {
		return 0
	}
	count := 0
	gotreesitter.Walk(root, func(_ *gotreesitter.Node, _ int) gotreesitter.WalkAction {
		count++
		return gotreesitter.WalkContinue
	})
	return count
}

// IsGeneratedSource rejects generated files by filename suffix, binary content, or generated header banners.
func IsGeneratedSource(path string, src []byte) bool {
	lowerName := strings.ToLower(filepath.Base(path))
	for _, suffix := range []string{".pb.go", "_pb2.py", "_pb2_grpc.py", ".gen.go", ".generated.ts", ".generated.js", ".min.js"} {
		if strings.HasSuffix(lowerName, suffix) {
			return true
		}
	}
	headLen := len(src)
	if headLen > 2048 {
		headLen = 2048
	}
	if bytes.IndexByte(src[:headLen], 0) >= 0 {
		return true
	}
	head := strings.ToLower(string(src[:headLen]))
	for _, marker := range []string{
		"do not edit",
		"code generated",
		"auto-generated",
		"automatically generated",
		"@generated",
		"generated by ",
		"this file is generated",
	} {
		if strings.Contains(head, marker) {
			return true
		}
	}
	return false
}

// NormalizeLangName normalizes language aliases (e.g. tsx -> typescript).
func NormalizeLangName(name string) string {
	switch strings.ToLower(name) {
	case "tsx":
		return "typescript"
	default:
		return strings.ToLower(name)
	}
}

// WalkRepoFiles walks roots concurrently-safely in sorted deterministic order,
// filtering ignored/hidden directories and oversized files.
func WalkRepoFiles(ctx context.Context, roots []string, maxFileBytes int64, extraSkipDirs map[string]bool) ([]WalkCandidate, error) {
	if maxFileBytes <= 0 {
		maxFileBytes = 512 * 1024
	}
	var candidates []WalkCandidate
	for _, rawRoot := range roots {
		root := strings.TrimSpace(rawRoot)
		if root == "" {
			continue
		}
		absRoot, err := filepath.Abs(root)
		if err != nil {
			return nil, fmt.Errorf("resolve root %q: %w", root, err)
		}
		repoName := filepath.Base(absRoot)
		err = filepath.WalkDir(absRoot, func(path string, d fs.DirEntry, walkErr error) error {
			if ctx != nil && ctx.Err() != nil {
				return ctx.Err()
			}
			if walkErr != nil {
				return nil
			}
			if d.IsDir() {
				name := d.Name()
				if path != absRoot && (DefaultSkipDirs[name] || extraSkipDirs[name] || strings.HasPrefix(name, ".")) {
					return filepath.SkipDir
				}
				return nil
			}
			if !d.Type().IsRegular() {
				return nil
			}
			info, err := d.Info()
			if err != nil || info.Size() == 0 || info.Size() > maxFileBytes {
				return nil
			}
			rel, err := filepath.Rel(absRoot, path)
			if err != nil {
				rel = filepath.Base(path)
			}
			candidates = append(candidates, WalkCandidate{
				Repo:    repoName,
				AbsPath: path,
				RelPath: filepath.ToSlash(rel),
			})
			return nil
		})
		if err != nil {
			return nil, fmt.Errorf("walk %q: %w", root, err)
		}
	}
	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].Repo != candidates[j].Repo {
			return candidates[i].Repo < candidates[j].Repo
		}
		return candidates[i].RelPath < candidates[j].RelPath
	})
	return candidates, nil
}

// ByteOffsetToLine returns 1-based line number for a byte offset inside src.
func ByteOffsetToLine(src []byte, offset uint32) int {
	n := int(offset)
	if n < 0 {
		n = 0
	}
	if n > len(src) {
		n = len(src)
	}
	return 1 + bytes.Count(src[:n], []byte{'\n'})
}

func defaultNodeSHA256(n *gotreesitter.Node, _ *gotreesitter.Language, src []byte) string {
	if n == nil {
		return ""
	}
	sum := sha256.Sum256([]byte(strings.TrimSpace(n.Text(src))))
	return hex.EncodeToString(sum[:])
}

// ExtractFileSymbols parses imports, types, functions, identifiers, and 1-based line ranges.
func ExtractFileSymbols(repo, relPath, langName string, bt *gotreesitter.BoundTree, skeletonFn SkeletonHashFunc) FileSymbols {
	if skeletonFn == nil {
		skeletonFn = defaultNodeSHA256
	}
	root := bt.RootNode()
	lang := bt.Language()
	src := bt.Source()

	fsym := FileSymbols{
		Repo:         repo,
		RelPath:      relPath,
		Language:     langName,
		SkeletonHash: skeletonFn(root, lang, src),
	}

	seenImports := map[string]bool{}
	seenIdents := map[string]bool{}
	addImport := func(imp string) {
		imp = strings.TrimSpace(strings.Trim(imp, `"'<>`))
		if imp == "" || seenImports[imp] {
			return
		}
		seenImports[imp] = true
		fsym.Imports = append(fsym.Imports, imp)
	}

	gotreesitter.Walk(root, func(n *gotreesitter.Node, _ int) gotreesitter.WalkAction {
		typ := n.Type(lang)
		switch typ {
		case "package_clause":
			if fsym.PackageName == "" {
				if id := firstChildTextByTypes(n, lang, src, "package_identifier", "identifier"); id != "" {
					fsym.PackageName = id
				}
			}
		case "package_declaration":
			if fsym.PackageName == "" {
				if id := firstChildTextByTypes(n, lang, src, "scoped_identifier", "identifier"); id != "" {
					fsym.PackageName = id
				}
			}
		case "import_spec":
			if pathNode := n.ChildByFieldName("path", lang); pathNode != nil {
				addImport(pathNode.Text(src))
			} else if s := firstChildTextByTypes(n, lang, src, "interpreted_string_literal", "raw_string_literal"); s != "" {
				addImport(s)
			}
		case "import_statement", "import_from_statement":
			switch langName {
			case "python":
				extractPythonImports(n, lang, src, addImport)
			case "typescript", "javascript":
				if srcNode := n.ChildByFieldName("source", lang); srcNode != nil {
					addImport(srcNode.Text(src))
				} else if s := firstChildTextByTypes(n, lang, src, "string", "string_fragment"); s != "" {
					addImport(s)
				}
			}
		case "import_declaration":
			if langName == "java" {
				if id := firstChildTextByTypes(n, lang, src, "scoped_identifier", "identifier"); id != "" {
					addImport(id)
				}
			}
		case "use_declaration":
			if langName == "rust" {
				raw := strings.TrimSpace(strings.TrimPrefix(strings.TrimSuffix(n.Text(src), ";"), "use "))
				addImport(raw)
			}
		case "preproc_include":
			if pathNode := n.ChildByFieldName("path", lang); pathNode != nil {
				addImport(pathNode.Text(src))
			} else if s := firstChildTextByTypes(n, lang, src, "string_literal", "system_lib_string"); s != "" {
				addImport(s)
			}
		case "type_spec", "class_definition", "class_declaration", "interface_declaration",
			"type_alias_declaration", "enum_declaration", "struct_item", "enum_item",
			"trait_item", "struct_specifier", "class_specifier":
			if ti, ok := extractTypeInfo(n, bt, langName); ok {
				fsym.Types = append(fsym.Types, ti)
			}
		case "function_declaration", "method_declaration", "function_definition",
			"method_definition", "function_item", "constructor_declaration":
			if fn, ok := extractFunctionInfo(n, bt, langName, skeletonFn); ok {
				fsym.Functions = append(fsym.Functions, fn)
			}
			return gotreesitter.WalkSkipChildren
		case "lexical_declaration", "variable_declaration":
			if langName == "typescript" || langName == "javascript" {
				extractArrowFunctions(n, bt, langName, &fsym.Functions, skeletonFn)
			}
		case "identifier", "type_identifier", "field_identifier":
			txt := strings.TrimSpace(n.Text(src))
			if len(txt) >= 2 && !seenIdents[txt] {
				seenIdents[txt] = true
				fsym.Identifiers = append(fsym.Identifiers, txt)
			}
		}
		return gotreesitter.WalkContinue
	})

	sort.Strings(fsym.Identifiers)
	return fsym
}

func extractPythonImports(n *gotreesitter.Node, lang *gotreesitter.Language, src []byte, add func(string)) {
	typ := n.Type(lang)
	if typ == "import_from_statement" {
		if mod := n.ChildByFieldName("module_name", lang); mod != nil {
			add(mod.Text(src))
			return
		}
		for i := 0; i < n.NamedChildCount(); i++ {
			ch := n.NamedChild(i)
			ct := ch.Type(lang)
			if ct == "dotted_name" || ct == "relative_import" {
				add(ch.Text(src))
				return
			}
		}
		return
	}
	for i := 0; i < n.NamedChildCount(); i++ {
		ch := n.NamedChild(i)
		switch ch.Type(lang) {
		case "dotted_name":
			add(ch.Text(src))
		case "aliased_import":
			if name := ch.ChildByFieldName("name", lang); name != nil {
				add(name.Text(src))
			} else if dn := firstChildTextByTypes(ch, lang, src, "dotted_name"); dn != "" {
				add(dn)
			}
		}
	}
}

func extractTypeInfo(n *gotreesitter.Node, bt *gotreesitter.BoundTree, langName string) (TypeInfo, bool) {
	lang := bt.Language()
	src := bt.Source()
	nameNode := n.ChildByFieldName("name", lang)
	if nameNode == nil {
		nameNode = firstChildNodeByTypes(n, lang, "type_identifier", "identifier")
	}
	if nameNode == nil {
		return TypeInfo{}, false
	}
	name := strings.TrimSpace(nameNode.Text(src))
	if name == "" {
		return TypeInfo{}, false
	}
	full := strings.TrimSpace(n.Text(src))
	sig := compactTypeSignature(full)
	kind := n.Type(lang)
	switch kind {
	case "type_spec":
		if strings.Contains(full, "struct") {
			kind = "struct"
		} else if strings.Contains(full, "interface") {
			kind = "interface"
		} else {
			kind = "type"
		}
	case "class_definition", "class_declaration", "class_specifier":
		kind = "class"
	case "interface_declaration":
		kind = "interface"
	case "struct_item", "struct_specifier":
		kind = "struct"
	case "enum_item", "enum_declaration":
		kind = "enum"
	case "trait_item":
		kind = "trait"
	}
	startLine := ByteOffsetToLine(src, n.StartByte())
	endLine := ByteOffsetToLine(src, n.EndByte())
	return TypeInfo{
		Name:      name,
		Kind:      kind,
		Signature: sig,
		FullText:  full,
		Exported:  isSymbolExported(name, full, langName),
		StartByte: n.StartByte(),
		EndByte:   n.EndByte(),
		StartLine: startLine,
		EndLine:   endLine,
	}, true
}

func compactTypeSignature(full string) string {
	lines := strings.Split(strings.TrimSpace(full), "\n")
	if len(lines) <= 6 && len(full) <= 240 {
		return strings.TrimSpace(full)
	}
	head := strings.TrimSpace(lines[0])
	if len(head) > 200 {
		head = head[:200] + "..."
	}
	return head
}

func extractArrowFunctions(decl *gotreesitter.Node, bt *gotreesitter.BoundTree, langName string, out *[]FunctionInfo, skeletonFn SkeletonHashFunc) {
	lang := bt.Language()
	src := bt.Source()
	for i := 0; i < decl.NamedChildCount(); i++ {
		ch := decl.NamedChild(i)
		if ch.Type(lang) != "variable_declarator" {
			continue
		}
		nameNode := ch.ChildByFieldName("name", lang)
		valNode := ch.ChildByFieldName("value", lang)
		if nameNode == nil || valNode == nil {
			continue
		}
		vt := valNode.Type(lang)
		if vt != "arrow_function" && vt != "function_expression" && vt != "function" {
			continue
		}
		body := valNode.ChildByFieldName("body", lang)
		if body == nil {
			body = firstChildNodeByTypes(valNode, lang, "statement_block", "block")
		}
		if body == nil || body.StartByte() <= decl.StartByte() {
			continue
		}
		name := strings.TrimSpace(nameNode.Text(src))
		full := strings.TrimSpace(decl.Text(src))
		sig := strings.TrimSpace(string(src[decl.StartByte():body.StartByte()]))
		doc := extractLeadingComment(decl, lang, src)
		calls := extractCalls(body, lang, src)
		*out = append(*out, FunctionInfo{
			Name:         name,
			Kind:         "function",
			Signature:    sig,
			Docstring:    doc,
			Body:         strings.TrimSpace(body.Text(src)),
			FullText:     full,
			SkeletonHash: skeletonFn(valNode, lang, src),
			Calls:        calls,
			Exported:     isSymbolExported(name, full, langName),
			StartByte:    decl.StartByte(),
			EndByte:      decl.EndByte(),
			BodyStart:    body.StartByte(),
			BodyEnd:      body.EndByte(),
			StartLine:    ByteOffsetToLine(src, decl.StartByte()),
			EndLine:      ByteOffsetToLine(src, decl.EndByte()),
		})
	}
}

func extractFunctionInfo(n *gotreesitter.Node, bt *gotreesitter.BoundTree, langName string, skeletonFn SkeletonHashFunc) (FunctionInfo, bool) {
	lang := bt.Language()
	src := bt.Source()
	body := n.ChildByFieldName("body", lang)
	if body == nil {
		body = firstChildNodeByTypes(n, lang, "block", "statement_block", "compound_statement")
	}
	if body == nil || body.StartByte() < n.StartByte() || body.EndByte() > uint32(len(src)) {
		return FunctionInfo{}, false
	}
	name := extractFunctionName(n, lang, src)
	if name == "" {
		return FunctionInfo{}, false
	}
	bodyText := strings.TrimSpace(body.Text(src))
	if len(bodyText) < 4 {
		return FunctionInfo{}, false
	}
	sig := strings.TrimSpace(string(src[n.StartByte():body.StartByte()]))
	if sig == "" {
		return FunctionInfo{}, false
	}
	doc := extractLeadingComment(n, lang, src)
	if langName == "python" {
		if pyDoc := extractPythonBodyDocstring(body, lang, src); pyDoc != "" {
			if doc != "" {
				doc = doc + "\n" + pyDoc
			} else {
				doc = pyDoc
			}
		}
	}
	full := strings.TrimSpace(n.Text(src))
	kind := "function"
	if nt := n.Type(lang); strings.Contains(nt, "method") {
		kind = "method"
	}
	return FunctionInfo{
		Name:         name,
		Kind:         kind,
		Signature:    sig,
		Docstring:    doc,
		Body:         bodyText,
		FullText:     full,
		SkeletonHash: skeletonFn(n, lang, src),
		Calls:        extractCalls(body, lang, src),
		Exported:     isSymbolExported(name, full, langName),
		StartByte:    n.StartByte(),
		EndByte:      n.EndByte(),
		BodyStart:    body.StartByte(),
		BodyEnd:      body.EndByte(),
		StartLine:    ByteOffsetToLine(src, n.StartByte()),
		EndLine:      ByteOffsetToLine(src, n.EndByte()),
	}, true
}

func extractFunctionName(n *gotreesitter.Node, lang *gotreesitter.Language, src []byte) string {
	if nameNode := n.ChildByFieldName("name", lang); nameNode != nil {
		if txt := strings.TrimSpace(nameNode.Text(src)); txt != "" {
			return txt
		}
	}
	if decl := n.ChildByFieldName("declarator", lang); decl != nil {
		if id := findFirstDeclaratorIdentifier(decl, lang, src); id != "" {
			return id
		}
	}
	return firstChildTextByTypes(n, lang, src, "identifier", "field_identifier", "property_identifier")
}

func findFirstDeclaratorIdentifier(n *gotreesitter.Node, lang *gotreesitter.Language, src []byte) string {
	if n == nil {
		return ""
	}
	switch n.Type(lang) {
	case "identifier", "field_identifier", "destructor_name", "operator_name":
		return strings.TrimSpace(n.Text(src))
	}
	for i := 0; i < n.NamedChildCount(); i++ {
		if id := findFirstDeclaratorIdentifier(n.NamedChild(i), lang, src); id != "" {
			return id
		}
	}
	return ""
}

func extractLeadingComment(n *gotreesitter.Node, lang *gotreesitter.Language, src []byte) string {
	anchor := n
	if p := n.Parent(); p != nil {
		pt := p.Type(lang)
		if pt == "decorated_definition" || pt == "export_statement" {
			anchor = p
		}
	}
	var comments []string
	cur := anchor.PrevSibling()
	nextStartRow := anchor.StartPoint().Row
	for cur != nil {
		ct := cur.Type(lang)
		if !commentNodeTypes[ct] {
			break
		}
		endRow := cur.EndPoint().Row
		if nextStartRow > endRow+2 {
			break
		}
		cleaned := cleanCommentText(cur.Text(src))
		if cleaned != "" {
			comments = append([]string{cleaned}, comments...)
		}
		nextStartRow = cur.StartPoint().Row
		cur = cur.PrevSibling()
	}
	return strings.TrimSpace(strings.Join(comments, "\n"))
}

func extractPythonBodyDocstring(body *gotreesitter.Node, lang *gotreesitter.Language, src []byte) string {
	if body == nil || body.NamedChildCount() == 0 {
		return ""
	}
	first := body.NamedChild(0)
	if first.Type(lang) != "expression_statement" || first.NamedChildCount() == 0 {
		return ""
	}
	expr := first.NamedChild(0)
	if expr.Type(lang) != "string" {
		return ""
	}
	return cleanDocstringLiteral(expr.Text(src))
}

func cleanCommentText(raw string) string {
	lines := strings.Split(strings.TrimSpace(raw), "\n")
	var cleaned []string
	for _, line := range lines {
		s := strings.TrimSpace(line)
		s = strings.TrimPrefix(s, "///")
		s = strings.TrimPrefix(s, "//!")
		s = strings.TrimPrefix(s, "//")
		s = strings.TrimPrefix(s, "/**")
		s = strings.TrimPrefix(s, "/*")
		s = strings.TrimSuffix(s, "*/")
		s = strings.TrimPrefix(s, "*")
		s = strings.TrimPrefix(s, "#")
		s = strings.TrimSpace(s)
		if s != "" {
			cleaned = append(cleaned, s)
		}
	}
	return strings.Join(cleaned, " ")
}

func cleanDocstringLiteral(raw string) string {
	s := strings.TrimSpace(raw)
	for _, prefix := range []string{"r", "u", "f", "b", "R", "U", "F", "B"} {
		if strings.HasPrefix(s, prefix+`"""`) || strings.HasPrefix(s, prefix+`'''`) ||
			strings.HasPrefix(s, prefix+`"`) || strings.HasPrefix(s, prefix+`'`) {
			s = s[1:]
			break
		}
	}
	switch {
	case strings.HasPrefix(s, `"""`) && strings.HasSuffix(s, `"""`) && len(s) >= 6:
		s = s[3 : len(s)-3]
	case strings.HasPrefix(s, `'''`) && strings.HasSuffix(s, `'''`) && len(s) >= 6:
		s = s[3 : len(s)-3]
	case strings.HasPrefix(s, `"`) && strings.HasSuffix(s, `"`) && len(s) >= 2:
		s = s[1 : len(s)-1]
	case strings.HasPrefix(s, `'`) && strings.HasSuffix(s, `'`) && len(s) >= 2:
		s = s[1 : len(s)-1]
	}
	return strings.TrimSpace(s)
}

func extractCalls(body *gotreesitter.Node, lang *gotreesitter.Language, src []byte) []string {
	seen := map[string]bool{}
	var calls []string
	gotreesitter.Walk(body, func(n *gotreesitter.Node, _ int) gotreesitter.WalkAction {
		typ := n.Type(lang)
		if typ != "call_expression" && typ != "call" && typ != "method_invocation" && typ != "macro_invocation" {
			return gotreesitter.WalkContinue
		}
		target := n.ChildByFieldName("function", lang)
		if target == nil {
			target = n.ChildByFieldName("name", lang)
		}
		if target == nil && n.NamedChildCount() > 0 {
			target = n.NamedChild(0)
		}
		if target == nil {
			return gotreesitter.WalkContinue
		}
		callee := extractCalleeLeaf(target, lang, src)
		if callee != "" && !seen[callee] {
			seen[callee] = true
			calls = append(calls, callee)
		}
		return gotreesitter.WalkContinue
	})
	return calls
}

func extractCalleeLeaf(n *gotreesitter.Node, lang *gotreesitter.Language, src []byte) string {
	if n == nil {
		return ""
	}
	switch n.Type(lang) {
	case "identifier", "field_identifier", "property_identifier":
		return strings.TrimSpace(n.Text(src))
	case "selector_expression", "member_expression", "field_expression", "attribute":
		if f := n.ChildByFieldName("field", lang); f != nil {
			return strings.TrimSpace(f.Text(src))
		}
		if f := n.ChildByFieldName("property", lang); f != nil {
			return strings.TrimSpace(f.Text(src))
		}
		if f := n.ChildByFieldName("attribute", lang); f != nil {
			return strings.TrimSpace(f.Text(src))
		}
		if cnt := n.NamedChildCount(); cnt > 0 {
			return extractCalleeLeaf(n.NamedChild(cnt-1), lang, src)
		}
	case "scoped_identifier":
		if name := n.ChildByFieldName("name", lang); name != nil {
			return strings.TrimSpace(name.Text(src))
		}
	}
	return ""
}

func isSymbolExported(name, fullText, langName string) bool {
	if name == "" {
		return false
	}
	switch langName {
	case "go":
		return unicode.IsUpper(rune(name[0]))
	case "python":
		return !strings.HasPrefix(name, "_")
	case "typescript", "javascript":
		return strings.HasPrefix(strings.TrimSpace(fullText), "export ") || !strings.HasPrefix(name, "_")
	case "rust":
		return strings.HasPrefix(strings.TrimSpace(fullText), "pub ")
	case "java":
		return strings.Contains(fullText, "public ")
	default:
		return !strings.HasPrefix(name, "_")
	}
}

func firstChildNodeByTypes(n *gotreesitter.Node, lang *gotreesitter.Language, types ...string) *gotreesitter.Node {
	if n == nil {
		return nil
	}
	for i := 0; i < n.NamedChildCount(); i++ {
		ch := n.NamedChild(i)
		ct := ch.Type(lang)
		for _, want := range types {
			if ct == want {
				return ch
			}
		}
	}
	return nil
}

func firstChildTextByTypes(n *gotreesitter.Node, lang *gotreesitter.Language, src []byte, types ...string) string {
	if ch := firstChildNodeByTypes(n, lang, types...); ch != nil {
		return strings.TrimSpace(ch.Text(src))
	}
	return ""
}

// DefaultCorpusWorkers returns a sensible worker count for parallel AST parsing.
func DefaultCorpusWorkers() int {
	w := runtime.GOMAXPROCS(0)
	if w <= 0 {
		return 1
	}
	return w
}
