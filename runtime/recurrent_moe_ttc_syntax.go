package eosruntime

import (
	"encoding/json"
	"fmt"
	"go/parser"
	gotoken "go/token"
	"regexp"
	"strings"
	"unicode"

	"github.com/odvcencio/gotreesitter"
	"github.com/odvcencio/gotreesitter/grammars"
)

// extractCanonicalAnswer pulls the normalized final answer from math/logic/QA responses,
// ignoring scratchpad text inside <think>...</think>.
func extractCanonicalAnswer(text string) string {
	return extractCanonicalAnswerMode(text, true)
}

func extractCanonicalAnswerMode(text string, allowFallbackLine bool) string {
	s := text
	if idx := strings.LastIndex(s, "</think>"); idx >= 0 {
		s = s[idx+len("</think>"):]
	}
	s = strings.TrimSpace(s)
	if s == "" {
		return ""
	}
	if boxed := extractLastBoxed(s); boxed != "" {
		return normalizeAnswer(boxed)
	}
	if m := reGSM8KAnswer.FindAllStringSubmatch(s, -1); len(m) > 0 {
		return normalizeAnswer(m[len(m)-1][1])
	}
	if !allowFallbackLine {
		return ""
	}
	if m := reFinalAnswer.FindAllStringSubmatch(s, -1); len(m) > 0 {
		return normalizeAnswer(m[len(m)-1][1])
	}
	// Fallback: last concise non-empty line if <= 64 runes (avoids clustering long prose paragraphs).
	lines := strings.Split(s, "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		line := strings.TrimSpace(lines[i])
		if line == "" || strings.HasPrefix(line, "```") {
			continue
		}
		if len([]rune(line)) <= 64 {
			return normalizeAnswer(line)
		}
		break
	}
	return ""
}

func extractLastBoxed(s string) string {
	idx := strings.LastIndex(s, `\boxed{`)
	if idx < 0 {
		return ""
	}
	start := idx + len(`\boxed{`)
	depth := 1
	for i := start; i < len(s); i++ {
		switch s[i] {
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				return s[start:i]
			}
		}
	}
	return ""
}

func normalizeAnswer(raw string) string {
	s := strings.TrimSpace(raw)
	s = strings.Trim(s, "*`$ \t\r\n")
	s = strings.TrimSuffix(s, ".")
	s = strings.Trim(s, "*`$ \t\r\n")
	// Collapse internal whitespace and lowercase.
	var b strings.Builder
	prevSpace := false
	for _, r := range strings.ToLower(s) {
		if unicode.IsSpace(r) {
			if !prevSpace {
				b.WriteByte(' ')
				prevSpace = true
			}
			continue
		}
		prevSpace = false
		b.WriteRune(r)
	}
	out := strings.TrimSpace(b.String())
	if m := reLatexFrac.FindStringSubmatch(out); len(m) == 3 {
		out = strings.TrimSpace(m[1]) + "/" + strings.TrimSpace(m[2])
	}
	// Remove thousands separators inside pure numbers (e.g., "1,234" -> "1234").
	if isNumericWithCommas(out) {
		out = strings.ReplaceAll(out, ",", "")
	}
	return out
}

func isNumericWithCommas(s string) bool {
	if s == "" {
		return false
	}
	digits := 0
	for i, r := range s {
		switch {
		case r >= '0' && r <= '9':
			digits++
		case r == ',' || r == '.':
		case (r == '-' || r == '+') && i == 0:
		default:
			return false
		}
	}
	return digits > 0
}

type syntaxBlock struct {
	lang string
	body string
}

// verifyCandidateSyntax checks fenced code syntax purely.
func verifyCandidateSyntax(text string) (bool, string) {
	s := strings.TrimSpace(text)
	if s == "" {
		return false, "empty candidate"
	}
	if strings.HasPrefix(s, "<think>") && !strings.Contains(s, "</think>") {
		return false, "syntax error: unclosed think block"
	}
	if idx := strings.LastIndex(s, "</think>"); idx >= 0 {
		after := strings.TrimSpace(s[idx+len("</think>"):])
		if after == "" {
			return false, "syntax error: empty after </think>"
		}
		s = after
	}
	blocks := extractSyntaxFences(s)
	if len(blocks) == 0 {
		blocks = []syntaxBlock{{lang: "", body: s}}
	}
	checked := 0
	for _, b := range blocks {
		lang := canonicalSyntaxLang(b.lang)
		if strings.TrimSpace(b.lang) != "" {
			if !isSupportedSyntaxLang(lang) && resolveTreeSitterLanguage(lang, "") == nil && grammars.DetectLanguageByName(lang) == nil {
				continue
			}
		} else {
			lang = detectSyntaxLanguage(b.body)
			if lang == "" {
				return false, "syntax error: undetected language"
			}
		}
		checked++
		if ok, detail := validateSyntaxBlock(lang, b.body); !ok {
			return false, detail
		}
	}
	if checked == 0 {
		return false, "syntax error: no supported code block"
	}
	return true, "syntax ok"
}

func extractSyntaxFences(s string) []syntaxBlock {
	var blocks []syntaxBlock
	rest := s
	for {
		idx := strings.Index(rest, "```")
		if idx < 0 {
			break
		}
		after := rest[idx+3:]
		var header, body string
		if nl := strings.Index(after, "\n"); nl >= 0 {
			header = strings.TrimSpace(after[:nl])
			body = after[nl+1:]
		} else {
			header = strings.TrimSpace(after)
			body = ""
		}
		if fields := strings.Fields(header); len(fields) > 0 {
			header = fields[0]
		} else {
			header = ""
		}
		header = strings.Trim(header, "`")
		if closeIdx := strings.Index(body, "```"); closeIdx >= 0 {
			blocks = append(blocks, syntaxBlock{lang: header, body: body[:closeIdx]})
			rest = body[closeIdx+3:]
			if nl := strings.Index(rest, "\n"); nl >= 0 {
				rest = rest[nl+1:]
			}
		} else {
			blocks = append(blocks, syntaxBlock{lang: header, body: body})
			break
		}
	}
	return blocks
}

func canonicalSyntaxLang(tag string) string {
	t := strings.ToLower(strings.TrimSpace(tag))
	t = strings.Trim(t, "`")
	if fields := strings.Fields(t); len(fields) > 0 {
		t = fields[0]
	}
	switch t {
	case "py", "python3":
		return "python"
	case "golang":
		return "go"
	case "js", "jsx", "mjs", "cjs":
		return "javascript"
	case "ts", "tsx":
		return "typescript"
	case "rs":
		return "rust"
	default:
		return t
	}
}

func isSupportedSyntaxLang(lang string) bool {
	switch lang {
	case "json", "go", "python", "rust", "typescript", "javascript":
		return true
	default:
		return false
	}
}

func detectSyntaxLanguage(body string) string {
	trimmed := strings.TrimSpace(body)
	if trimmed == "" {
		return ""
	}
	if entry := grammars.DetectLanguage(trimmed); entry != nil && strings.TrimSpace(entry.Name) != "" {
		return canonicalSyntaxLang(entry.Name)
	}
	if strings.HasPrefix(trimmed, "{") || strings.HasPrefix(trimmed, "[") {
		if json.Valid([]byte(trimmed)) {
			return "json"
		}
		if strings.Contains(trimmed, `":`) || strings.Contains(trimmed, `",`) {
			return "json"
		}
	}
	match := func(pattern string) bool {
		ok, _ := regexp.MatchString(pattern, trimmed)
		return ok
	}
	if match(`(?m)^\s*package\s+\w+`) || match(`\bfunc\s+(\([^)]*\)\s*)?\w+\s*\(`) {
		return "go"
	}
	if match(`(?m)^\s*(pub\s+)?fn\s+\w+\s*[(<]`) || strings.Contains(trimmed, "fn main") || strings.Contains(trimmed, "let mut ") || strings.Contains(trimmed, "println!") {
		return "rust"
	}
	if strings.Contains(trimmed, "python") && strings.HasPrefix(trimmed, "#!/") {
		return "python"
	}
	pythonPatterns := []string{
		`(?m)^\s*def\s+\w+\s*\(`,
		`(?m)^\s*class\s+\w+\s*[:\(]`,
		`(?m)^\s*import\s+\w+`,
		`(?m)^\s*from\s+[\w\.]+\s+import\s+`,
		`(?m)^\s*@\w+`,
		`(?m)^\s*(if|elif|for|while)\s+.+:\s*(#.*)?$`,
		`(?m)^\s*return\b`,
		`(?m)^\s*raise\b`,
		`(?m)^\s*print\s*\(`,
		`(?m)^\s*[A-Za-z_]\w*(\.[A-Za-z_]\w*)*\s*=\s*[^=]`,
		`(?m)^\s*pass\s*(#.*)?$`,
		`(?m)^\s*try\s*:`,
		`(?m)^\s*with\s+.+:`,
	}
	for _, p := range pythonPatterns {
		if match(p) {
			return "python"
		}
	}
	if match(`:\s*(number|string|boolean|any|unknown|never)\b`) || match(`\b(interface|type|enum)\s+\w+`) || match(`:\s*\w+\[\]\s*([=,\\)])`) {
		return "typescript"
	}
	if match(`(?m)^\s*(const|let|var|function)\s+`) || strings.Contains(trimmed, "console.log") || strings.Contains(trimmed, "=>") {
		return "javascript"
	}
	if strings.ContainsAny(trimmed, "()[]{}<>+-*/%='\"") && !match(`^[A-Za-z_][A-Za-z0-9_]*$`) {
		return "python"
	}
	return ""
}

func validateSyntaxBlock(lang, body string) (bool, string) {
	trimmed := strings.TrimSpace(body)
	if trimmed == "" {
		return false, lang + " syntax error: empty code block"
	}
	switch lang {
	case "json":
		var raw json.RawMessage
		if err := json.Unmarshal([]byte(trimmed), &raw); err != nil {
			return false, fmt.Sprintf("json syntax error: %v", err)
		}
		return true, "syntax ok: json"
	case "go":
		return validateGoSyntax(trimmed)
	}
	if lang == "python" {
		lines := pythonMeaningfulLines(trimmed)
		if len(lines) == 0 {
			return false, "python syntax error: empty code block"
		}
		passOnly := true
		for _, ln := range lines {
			if ln != "pass" {
				passOnly = false
				break
			}
		}
		if passOnly {
			return false, "python syntax error: pass-only stub"
		}
	}
	entry := resolveTreeSitterLanguage(lang, "")
	if entry == nil {
		entry = grammars.DetectLanguageByName(lang)
	}
	if entry == nil {
		entry = grammars.DetectLanguage(lang)
	}
	if entry == nil {
		return false, fmt.Sprintf("%s syntax error: unsupported language", lang)
	}
	tree, glang, err := parseSourceWithEntry(entry, []byte(trimmed))
	if err != nil || tree == nil {
		return false, fmt.Sprintf("%s syntax error: %v", lang, err)
	}
	defer tree.Release()
	root := tree.RootNode()
	if root == nil {
		return false, lang + " syntax error: empty parse tree"
	}
	if root.ChildCount() == 0 {
		return false, lang + " syntax error: empty code block"
	}
	if root.HasError() {
		return false, lang + " syntax error: parse error"
	}
	errs, miss := 0, 0
	gotreesitter.Walk(root, func(node *gotreesitter.Node, _ int) gotreesitter.WalkAction {
		if node == nil {
			return gotreesitter.WalkContinue
		}
		isErr := node.IsError()
		isMiss := node.IsMissing()
		if glang != nil {
			switch node.Type(glang) {
			case "ERROR":
				isErr = true
			case "MISSING":
				isMiss = true
			}
		}
		if isErr {
			errs++
		}
		if isMiss {
			miss++
		}
		return gotreesitter.WalkContinue
	})
	if errs > 0 || miss > 0 {
		return false, fmt.Sprintf("%s syntax error: %d error/missing nodes", lang, errs+miss)
	}
	return true, "syntax ok: " + lang
}

func pythonMeaningfulLines(body string) []string {
	var lines []string
	for _, line := range strings.Split(body, "\n") {
		t := strings.TrimSpace(line)
		if t == "" || strings.HasPrefix(t, "#") {
			continue
		}
		if idx := strings.Index(t, " #"); idx >= 0 {
			t = strings.TrimSpace(t[:idx])
		}
		if t != "" {
			lines = append(lines, t)
		}
	}
	return lines
}

func validateGoSyntax(src string) (bool, string) {
	candidates := []string{src}
	if !strings.HasPrefix(strings.TrimSpace(src), "package ") {
		candidates = append(candidates, "package p\n"+src)
		candidates = append(candidates, "package p\nfunc _ttcCandidate() {\n"+src+"\n}\n")
	}
	var lastErr error
	for _, cand := range candidates {
		_, err := parser.ParseFile(gotoken.NewFileSet(), "candidate.go", cand, parser.AllErrors)
		if err == nil {
			return true, "syntax ok: go"
		}
		lastErr = err
	}
	return false, fmt.Sprintf("go syntax error: %v", lastErr)
}
