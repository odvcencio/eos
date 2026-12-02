package eosruntime

import (
	"fmt"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/odvcencio/gotreesitter"
	"github.com/odvcencio/gotreesitter/grammars"
)

// ASTGuidedDecoderConfig configures incremental tree-sitter AST monitoring
// for streaming causal LM generation and FIM completion.
type ASTGuidedDecoderConfig struct {
	Language           string
	Filename           string
	Prefix             string
	Suffix             string
	MinGeneratedTokens int
	// StopOnValidMiddle stops as soon as a clean AST is formed inside an enclosing
	// block whose closing delimiter is already provided by Suffix.
	StopOnValidMiddle bool
}

// ASTGuidedDecoder implements ASTDecodeHook and ASTCandidateScorer using gotreesitter
// incremental parsing over prefix + generated + suffix.
type ASTGuidedDecoder struct {
	cfg              ASTGuidedDecoderConfig
	langName         string
	lang             *gotreesitter.Language
	parser           *gotreesitter.Parser
	tsFactory        func(src []byte, lang *gotreesitter.Language) gotreesitter.TokenSource
	prevTree         *gotreesitter.Tree
	prevGenerated    string
	lastDecision     ASTDecodeDecision
	prefixErrors     int
	specReady        bool
	specWindowed     bool
	specPrefix       string
	specSuffix       string
	specPrefixErrors int
}

var (
	_ ASTDecodeHook      = (*ASTGuidedDecoder)(nil)
	_ ASTCandidateScorer = (*ASTGuidedDecoder)(nil)
)

// NewASTGuidedDecoder initializes an incremental gotreesitter AST monitor for the given language.
func NewASTGuidedDecoder(cfg ASTGuidedDecoderConfig) (*ASTGuidedDecoder, error) {
	entry := resolveTreeSitterLanguage(cfg.Language, cfg.Filename)
	if entry == nil {
		return nil, fmt.Errorf("unsupported tree-sitter language %q (filename=%q)", cfg.Language, cfg.Filename)
	}
	lang := entry.Language()
	if lang == nil {
		return nil, fmt.Errorf("failed to load tree-sitter grammar for %q", entry.Name)
	}
	parser := gotreesitter.NewParser(lang)

	d := &ASTGuidedDecoder{
		cfg:       cfg,
		langName:  entry.Name,
		lang:      lang,
		parser:    parser,
		tsFactory: entry.TokenSourceFactory,
	}

	// Parse initial prefix + suffix baseline so subsequent Observe calls can use ParseIncremental.
	if cfg.Prefix != "" || cfg.Suffix != "" {
		initSrc := []byte(cfg.Prefix + cfg.Suffix)
		tree, err := d.parseFresh(initSrc)
		if err == nil && tree != nil {
			d.prevTree = tree
			if root := tree.RootNode(); root != nil {
				d.prefixErrors = countASTErrors(root)
			}
		}
	}
	return d, nil
}

func resolveTreeSitterLanguage(language, filename string) *grammars.LangEntry {
	norm := strings.ToLower(strings.TrimSpace(language))
	switch norm {
	case "py":
		norm = "python"
	case "golang":
		norm = "go"
	case "js":
		norm = "javascript"
	case "ts":
		norm = "typescript"
	case "rs":
		norm = "rust"
	}
	if norm != "" {
		if entry := grammars.DetectLanguageByName(norm); entry != nil {
			return entry
		}
	}
	if filename != "" {
		if entry := grammars.DetectLanguage(filename); entry != nil {
			return entry
		}
	}
	return nil
}

// Close releases any cached tree-sitter parse tree.
func (d *ASTGuidedDecoder) Close() {
	if d != nil && d.prevTree != nil {
		d.prevTree.Release()
		d.prevTree = nil
	}
}

// LanguageName returns the resolved tree-sitter grammar name.
func (d *ASTGuidedDecoder) LanguageName() string {
	if d == nil {
		return ""
	}
	return d.langName
}

// LastDecision returns the most recent ASTDecodeDecision computed by Observe.
func (d *ASTGuidedDecoder) LastDecision() ASTDecodeDecision {
	if d == nil {
		return ASTDecodeDecision{}
	}
	return d.lastDecision
}

// ScoreCandidates speculatively evaluates candidate generated texts (each representing
// the full candidate generated text so far) without mutating d.prevTree or d.lastDecision.
// Returns a score per candidate: 1.0 when syntax-error-free (or fewer errors than d.prefixErrors),
// smooth decay in (0, 1) for partial incomplete expressions at the generation frontier,
// and -1.0 when new syntax errors appear inside the generated region.
func (d *ASTGuidedDecoder) ScoreCandidates(generatedText string, candidateTexts []string) []float64 {
	scores := make([]float64, len(candidateTexts))
	if d == nil || d.parser == nil || d.lang == nil {
		return scores
	}
	started := time.Now()
	d.ensureSpeculativeWindow()
	for i, candText := range candidateTexts {
		if i > 0 && time.Since(started) > 40*time.Millisecond {
			break
		}
		scores[i] = d.scoreOneCandidate(generatedText, candText)
	}
	return scores
}

func (d *ASTGuidedDecoder) ensureSpeculativeWindow() {
	if d == nil || d.specReady {
		return
	}
	d.specReady = true
	if len(d.cfg.Prefix)+len(d.cfg.Suffix) <= 4096 {
		d.specPrefix = d.cfg.Prefix
		d.specSuffix = d.cfg.Suffix
		d.specPrefixErrors = d.prefixErrors
		d.specWindowed = false
		return
	}

	d.specWindowed = true
	winPrefix := sliceSpeculativePrefixWindow(d.cfg.Prefix, d.langName, 2048)
	winSuffix := sliceSpeculativeSuffixWindow(d.cfg.Suffix, 1024)
	d.specPrefix = winPrefix
	d.specSuffix = winSuffix

	initSrc := []byte(winPrefix + winSuffix)
	tree, err := d.parseFresh(initSrc)
	if err == nil && tree != nil {
		if root := tree.RootNode(); root != nil {
			d.specPrefixErrors = countASTErrors(root)
		}
		tree.Release()
	}
}

func sliceSpeculativePrefixWindow(prefix, langName string, maxBytes int) string {
	if len(prefix) <= maxBytes {
		return prefix
	}
	start := len(prefix) - maxBytes
	if nl := strings.IndexByte(prefix[start:], '\n'); nl >= 0 && start+nl+1 < len(prefix) {
		start += nl + 1
	}

	// Prefer starting at the nearest enclosing top-level declaration within the window.
	window := prefix[start:]
	declMarkers := []string{"\nfunc ", "\ntype ", "\ndef ", "\nclass ", "\nasync def ", "\nfn ", "\nfunction "}
	bestDecl := -1
	for _, marker := range declMarkers {
		if idx := strings.LastIndex(window, marker); idx >= 0 && idx+1 > bestDecl {
			bestDecl = idx + 1
		}
	}
	if bestDecl > 0 {
		window = window[bestDecl:]
	}

	if langName == "go" && !strings.HasPrefix(window, "package ") {
		pkgLine := extractGoPackageHeader(prefix)
		if pkgLine != "" {
			window = pkgLine + "\n\n" + window
		} else {
			window = "package main\n\n" + window
		}
	}
	return window
}

func extractGoPackageHeader(src string) string {
	idx := strings.Index(src, "package ")
	if idx < 0 || idx > 4096 {
		return ""
	}
	nl := strings.IndexByte(src[idx:], '\n')
	if nl < 0 {
		return strings.TrimSpace(src[idx:])
	}
	return strings.TrimSpace(src[idx : idx+nl])
}

func sliceSpeculativeSuffixWindow(suffix string, maxBytes int) string {
	if len(suffix) <= maxBytes {
		return suffix
	}
	cut := maxBytes
	if nl := strings.LastIndexByte(suffix[:cut], '\n'); nl > 0 {
		cut = nl + 1
	}
	return suffix[:cut]
}

func (d *ASTGuidedDecoder) scoreOneCandidate(generatedText, candText string) float64 {
	specPrefix := d.specPrefix
	specSuffix := d.specSuffix
	basePrefixErrs := d.specPrefixErrors
	fullStr := specPrefix + candText + specSuffix
	fullSrc := []byte(fullStr)

	tree, err := d.parseSpeculative(fullSrc, candText)
	if err != nil || tree == nil || tree.RootNode() == nil {
		if tree != nil {
			tree.Release()
		}
		return -1.0
	}
	defer tree.Release()

	root := tree.RootNode()
	genStart := uint32(len(specPrefix))
	genEnd := uint32(len(specPrefix) + len(candText))
	trimmedCand := strings.TrimRight(candText, " \t\r\n")
	trimmedGenEnd := uint32(len(specPrefix) + len(trimmedCand))
	prevEnd := uint32(len(specPrefix) + len(generatedText))
	if prevEnd < genStart {
		prevEnd = genStart
	}
	if prevEnd > genEnd {
		prevEnd = genEnd
	}

	totalErrors, namedCount, interiorErrors, frontierErrors, missingOnly := d.inspectCandidateErrors(
		root, genStart, genEnd, trimmedGenEnd,
	)

	if totalErrors == 0 && !root.HasError() {
		return 1.0
	}
	if basePrefixErrs > 0 && totalErrors < basePrefixErrs && interiorErrors == 0 && frontierErrors == 0 {
		return 1.0
	}
	if interiorErrors > 0 {
		return -1.0
	}

	// If errors exist inside or overlapping the generated region, verify whether it is
	// a valid partial expression at the frontier or an unrecoverable syntax break.
	if frontierErrors > 0 || totalErrors > basePrefixErrs {
		isPartial := false
		if missingOnly && totalErrors <= basePrefixErrs+1 {
			isPartial = true
		} else if len(candText) <= 256 && !looksLikeRepetitiveNoise(candText) &&
			frontierErrors <= 1 && totalErrors <= basePrefixErrs+1 && d.isPartialFrontierContinuation(candText, totalErrors) {
			isPartial = true
		}
		if !isPartial {
			return -1.0
		}
		return smoothDecayScore(namedCount, totalErrors)
	}

	// totalErrors <= basePrefixErrs and no errors inside the generated region
	// (e.g., Suffix == "" and Prefix opened a block not yet closed).
	return smoothDecayScore(namedCount, totalErrors)
}

func looksLikeRepetitiveNoise(s string) bool {
	if len(s) < 48 {
		return false
	}
	tail := s[len(s)-32:]
	return strings.Count(tail, "@") >= 3 || strings.Count(tail, tail[:8]) >= 3
}

func (d *ASTGuidedDecoder) parseSpeculative(fullSrc []byte, candText string) (*gotreesitter.Tree, error) {
	if !d.specWindowed && d.prevTree != nil && d.prevTree.RootNode() != nil && !d.prevTree.RootNode().HasError() && strings.HasPrefix(candText, d.prevGenerated) {
		clone := d.prevTree.Copy()
		if clone != nil {
			delta := candText[len(d.prevGenerated):]
			startByte := uint32(len(d.cfg.Prefix) + len(d.prevGenerated))
			startPoint := byteOffsetPoint(d.cfg.Prefix + d.prevGenerated)
			newEndPoint := advancePoint(startPoint, delta)

			clone.Edit(gotreesitter.InputEdit{
				StartByte:   startByte,
				OldEndByte:  startByte,
				NewEndByte:  startByte + uint32(len(delta)),
				StartPoint:  startPoint,
				OldEndPoint: startPoint,
				NewEndPoint: newEndPoint,
			})

			var tree *gotreesitter.Tree
			var err error
			if d.tsFactory != nil {
				ts := d.tsFactory(fullSrc, d.lang)
				tree, err = d.parser.ParseIncrementalWithTokenSource(fullSrc, clone, ts)
			} else {
				tree, err = d.parser.ParseIncremental(fullSrc, clone)
			}
			if err == nil && tree != nil && tree.RootNode() != nil && !tree.RootNode().IsError() {
				clone.Release()
				return tree, nil
			}
			if tree != nil {
				tree.Release()
			}
			clone.Release()
		}
	}
	return d.parseFresh(fullSrc)
}

func (d *ASTGuidedDecoder) inspectCandidateErrors(
	root *gotreesitter.Node,
	genStart, genEnd, trimmedGenEnd uint32,
) (totalErrors, namedCount, interiorErrors, frontierErrors int, missingOnly bool) {
	missingOnly = true
	gotreesitter.Walk(root, func(node *gotreesitter.Node, _ int) gotreesitter.WalkAction {
		if node == nil {
			return gotreesitter.WalkContinue
		}
		if node.IsNamed() {
			namedCount++
		}
		isErr := node.IsError()
		isMissing := node.IsMissing()
		if !isErr && !isMissing {
			return gotreesitter.WalkContinue
		}
		totalErrors++
		if isErr {
			missingOnly = false
		}
		sb := node.StartByte()
		eb := node.EndByte()
		// Overlaps the generated region [genStart, genEnd].
		overlapsGen := (eb > genStart && sb <= genEnd) || (isMissing && sb >= genStart && sb <= genEnd)
		if !overlapsGen {
			return gotreesitter.WalkContinue
		}
		if isErr && eb < trimmedGenEnd {
			interiorErrors++
		} else {
			frontierErrors++
		}
		return gotreesitter.WalkContinue
	})
	return totalErrors, namedCount, interiorErrors, frontierErrors, missingOnly
}

func (d *ASTGuidedDecoder) isPartialFrontierContinuation(candText string, baseErrors int) bool {
	trimmed := strings.TrimRight(candText, " \t\r\n")
	if trimmed == "" {
		return true
	}
	// Check if probing with an identifier operand at the frontier reduces syntax errors.
	for _, probe := range []string{"x", "x)"} {
		probeSrc := []byte(d.specPrefix + candText + probe + d.specSuffix)
		tree, err := d.parseSpeculative(probeSrc, candText+probe)
		if err != nil || tree == nil || tree.RootNode() == nil {
			if tree != nil {
				tree.Release()
			}
			continue
		}
		probeErrors := countASTErrors(tree.RootNode())
		probeHasErr := tree.RootNode().HasError()
		tree.Release()
		if probeErrors < baseErrors || (!probeHasErr && probeErrors == 0) {
			return true
		}
		// Only try "x)" when candText has an unclosed '('.
		if !strings.Contains(candText, "(") {
			break
		}
	}
	return false
}

func smoothDecayScore(namedCount, errCount int) float64 {
	if errCount <= 0 {
		return 1.0
	}
	denom := float64(max(2, namedCount/2+errCount+1))
	score := 1.0 - float64(errCount)/denom
	if score < 0.15 {
		score = 0.15
	}
	if score > 0.90 {
		score = 0.90
	}
	return score
}

// Observe incrementally parses prefix + generatedText + suffix and evaluates
// syntax validity, diagnostics, and clean completion boundaries.
func (d *ASTGuidedDecoder) Observe(generatedTokens []int32, generatedText string) ASTDecodeDecision {
	if d == nil {
		return ASTDecodeDecision{}
	}
	fullStr := d.cfg.Prefix + generatedText + d.cfg.Suffix
	fullSrc := []byte(fullStr)

	tree, err := d.parseStep(fullSrc, generatedText)
	if err != nil || tree == nil || tree.RootNode() == nil {
		decision := ASTDecodeDecision{
			Stop:        false,
			SyntaxValid: false,
			Score:       0,
			ErrorCount:  1,
			Diagnostics: []ASTDiagnostic{{Message: fmt.Sprintf("parse error: %v", err)}},
		}
		d.lastDecision = decision
		return decision
	}

	root := tree.RootNode()
	genStart := uint32(len(d.cfg.Prefix))
	genEnd := uint32(len(d.cfg.Prefix) + len(generatedText))

	var diagnostics []ASTDiagnostic
	namedCount := 0
	gotreesitter.Walk(root, func(node *gotreesitter.Node, _ int) gotreesitter.WalkAction {
		if node == nil {
			return gotreesitter.WalkContinue
		}
		if node.IsNamed() {
			namedCount++
		}
		if node.IsError() || node.IsMissing() {
			kind := "syntax_error"
			if node.IsMissing() {
				kind = fmt.Sprintf("missing_%s", node.Type(d.lang))
			}
			sp := node.StartPoint()
			diagnostics = append(diagnostics, ASTDiagnostic{
				Message:   kind,
				StartByte: node.StartByte(),
				EndByte:   node.EndByte(),
				Row:       sp.Row,
				Column:    sp.Column,
			})
		}
		return gotreesitter.WalkContinue
	})

	errCount := len(diagnostics)
	syntaxValid := errCount == 0 && !root.HasError()

	var score float64
	if syntaxValid {
		score = 1.0
	} else {
		denom := float64(max(1, namedCount/2+errCount))
		score = 1.0 - float64(errCount)/denom
		if score < 0 {
			score = 0
		}
	}

	decision := ASTDecodeDecision{
		SyntaxValid: syntaxValid,
		Score:       score,
		ErrorCount:  errCount,
		Diagnostics: diagnostics,
	}

	minTokens := d.cfg.MinGeneratedTokens
	if minTokens <= 0 {
		minTokens = 1
	}
	if len(generatedTokens) >= minTokens && strings.TrimSpace(generatedText) != "" {
		if stop, reason := d.shouldStop(root, generatedText, genStart, genEnd, diagnostics); stop {
			decision.Stop = true
			decision.Reason = reason
		}
	}

	d.lastDecision = decision
	return decision
}

func (d *ASTGuidedDecoder) parseFresh(src []byte) (*gotreesitter.Tree, error) {
	if d.tsFactory != nil {
		ts := d.tsFactory(src, d.lang)
		return d.parser.ParseWithTokenSource(src, ts)
	}
	return d.parser.Parse(src)
}

func (d *ASTGuidedDecoder) parseStep(fullSrc []byte, generatedText string) (*gotreesitter.Tree, error) {
	if d.prevTree != nil && d.prevTree.RootNode() != nil && !d.prevTree.RootNode().HasError() && strings.HasPrefix(generatedText, d.prevGenerated) {
		delta := generatedText[len(d.prevGenerated):]
		startByte := uint32(len(d.cfg.Prefix) + len(d.prevGenerated))
		startPoint := byteOffsetPoint(d.cfg.Prefix + d.prevGenerated)
		newEndPoint := advancePoint(startPoint, delta)

		d.prevTree.Edit(gotreesitter.InputEdit{
			StartByte:   startByte,
			OldEndByte:  startByte,
			NewEndByte:  startByte + uint32(len(delta)),
			StartPoint:  startPoint,
			OldEndPoint: startPoint,
			NewEndPoint: newEndPoint,
		})

		var tree *gotreesitter.Tree
		var err error
		if d.tsFactory != nil {
			ts := d.tsFactory(fullSrc, d.lang)
			tree, err = d.parser.ParseIncrementalWithTokenSource(fullSrc, d.prevTree, ts)
		} else {
			tree, err = d.parser.ParseIncremental(fullSrc, d.prevTree)
		}
		if err == nil && tree != nil && tree.RootNode() != nil && !tree.RootNode().IsError() {
			if d.prevTree != tree {
				d.prevTree.Release()
			}
			d.prevTree = tree
			d.prevGenerated = generatedText
			return tree, nil
		}
	}

	tree, err := d.parseFresh(fullSrc)
	if err == nil && tree != nil {
		if d.prevTree != nil && d.prevTree != tree {
			d.prevTree.Release()
		}
		d.prevTree = tree
		d.prevGenerated = generatedText
	}
	return tree, err
}

func (d *ASTGuidedDecoder) shouldStop(
	root *gotreesitter.Node,
	generatedText string,
	genStart, genEnd uint32,
	diagnostics []ASTDiagnostic,
) (bool, string) {
	// Locate the smallest named AST node covering the generated span (or the last byte of generatedText).
	lastByte := genEnd
	if lastByte > genStart {
		lastByte--
	}
	enclosing := findEnclosingNamedNode(root, genStart, genEnd, lastByte)
	if enclosing == nil {
		return false, ""
	}
	if spanHasErrors(enclosing, diagnostics) || enclosing.HasError() {
		return false, ""
	}

	// Check if generatedText closed an enclosing block/function/type that started in Prefix.
	if d.isBraceLanguage() {
		if closed := d.closedBracedConstruct(root, genStart, genEnd, diagnostics); closed {
			return true, "ast_block_complete"
		}
		if d.cfg.StopOnValidMiddle && len(diagnostics) == 0 && !root.HasError() {
			if strings.HasSuffix(generatedText, "\n") || strings.HasSuffix(generatedText, ";") || strings.HasSuffix(generatedText, "}") {
				return true, "ast_valid_middle"
			}
		}
		return false, ""
	}

	// Indentation-scoped languages (e.g., Python): check enclosing function/class/block completion.
	if d.closedIndentedConstruct(root, generatedText, genStart, genEnd, diagnostics) {
		return true, "ast_block_complete"
	}
	if d.cfg.StopOnValidMiddle && len(diagnostics) == 0 && !root.HasError() {
		if strings.HasSuffix(generatedText, "\n") {
			return true, "ast_valid_middle"
		}
	}
	return false, ""
}

func (d *ASTGuidedDecoder) isBraceLanguage() bool {
	switch d.langName {
	case "python", "yaml", "haskell", "nim", "coffee":
		return false
	default:
		return true
	}
}

func (d *ASTGuidedDecoder) closedBracedConstruct(
	root *gotreesitter.Node,
	genStart, genEnd uint32,
	diagnostics []ASTDiagnostic,
) bool {
	var found bool
	gotreesitter.Walk(root, func(node *gotreesitter.Node, _ int) gotreesitter.WalkAction {
		if node == nil || !node.IsNamed() {
			return gotreesitter.WalkContinue
		}
		typ := node.Type(d.lang)
		if !isBlockOrFuncNodeType(typ) {
			return gotreesitter.WalkContinue
		}
		// Node started inside Prefix and ended inside the newly generated region.
		if node.StartByte() < genStart && node.EndByte() > genStart && node.EndByte() <= genEnd {
			if !node.HasError() && !spanHasErrors(node, diagnostics) {
				found = true
				return gotreesitter.WalkStop
			}
		}
		return gotreesitter.WalkContinue
	})
	return found
}

func (d *ASTGuidedDecoder) closedIndentedConstruct(
	root *gotreesitter.Node,
	generatedText string,
	genStart, genEnd uint32,
	diagnostics []ASTDiagnostic,
) bool {
	// Python block/function completion: either a function/class/compound node started
	// in Prefix ends within [genStart, genEnd] followed by a dedent/newline, or
	// generatedText ends with a dedented/blank newline closing an error-free block.
	var found bool
	prefixIndent := trailingLineIndent(d.cfg.Prefix)
	gotreesitter.Walk(root, func(node *gotreesitter.Node, _ int) gotreesitter.WalkAction {
		if node == nil || !node.IsNamed() {
			return gotreesitter.WalkContinue
		}
		typ := node.Type(d.lang)
		if !isBlockOrFuncNodeType(typ) {
			return gotreesitter.WalkContinue
		}
		if node.StartByte() <= genStart && node.EndByte() > genStart && node.EndByte() <= genEnd {
			if !node.HasError() && !spanHasErrors(node, diagnostics) && strings.HasSuffix(generatedText, "\n") {
				// Require either a dedented line or a trailing blank line when suffix is empty.
				if d.cfg.Suffix != "" || strings.HasSuffix(generatedText, "\n\n") || lastLineIndent(generatedText) <= prefixIndent {
					found = true
					return gotreesitter.WalkStop
				}
			}
		}
		return gotreesitter.WalkContinue
	})
	return found
}

func isBlockOrFuncNodeType(nodeType string) bool {
	switch nodeType {
	case "function_declaration", "method_declaration", "func_literal",
		"function_definition", "async_function_definition", "class_definition",
		"class_declaration", "method_definition", "arrow_function",
		"block", "statement_block", "compound_statement",
		"if_statement", "for_statement", "while_statement", "with_statement", "try_statement":
		return true
	default:
		return false
	}
}

func findEnclosingNamedNode(root *gotreesitter.Node, genStart, genEnd, lastByte uint32) *gotreesitter.Node {
	if root == nil {
		return nil
	}
	node := root.NamedDescendantForByteRange(lastByte, lastByte+1)
	if node == nil {
		return root
	}
	for cur := node; cur != nil; cur = cur.Parent() {
		if cur.StartByte() <= genStart && cur.EndByte() >= genEnd {
			return cur
		}
	}
	return root
}

func spanHasErrors(node *gotreesitter.Node, diagnostics []ASTDiagnostic) bool {
	if node == nil {
		return true
	}
	sb := node.StartByte()
	eb := node.EndByte()
	for _, diag := range diagnostics {
		if diag.StartByte >= sb && diag.EndByte <= eb {
			return true
		}
	}
	return false
}

func countASTErrors(root *gotreesitter.Node) int {
	if root == nil {
		return 0
	}
	count := 0
	gotreesitter.Walk(root, func(node *gotreesitter.Node, _ int) gotreesitter.WalkAction {
		if node != nil && (node.IsError() || node.IsMissing()) {
			count++
		}
		return gotreesitter.WalkContinue
	})
	return count
}

func byteOffsetPoint(s string) gotreesitter.Point {
	return advancePoint(gotreesitter.Point{}, s)
}

func advancePoint(pt gotreesitter.Point, delta string) gotreesitter.Point {
	for i := 0; i < len(delta); {
		if delta[i] == '\n' {
			pt.Row++
			pt.Column = 0
			i++
			continue
		}
		_, size := utf8.DecodeRuneInString(delta[i:])
		if size <= 0 {
			size = 1
		}
		pt.Column += uint32(size)
		i += size
	}
	return pt
}

func trailingLineIndent(s string) int {
	idx := strings.LastIndexByte(s, '\n')
	line := s
	if idx >= 0 {
		line = s[idx+1:]
	}
	indent := 0
	for i := 0; i < len(line); i++ {
		if line[i] == ' ' {
			indent++
		} else if line[i] == '\t' {
			indent += 4
		} else {
			break
		}
	}
	return indent
}

func lastLineIndent(s string) int {
	trimmed := strings.TrimSuffix(s, "\n")
	return trailingLineIndent(trimmed)
}
