package eosfind

import (
	"bytes"
	"go/ast"
	"go/parser"
	"go/token"
	"go/types"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"
)

func discover(dir string) (string, []string, error) {
	raw, err := exec.Command("git", "-C", dir, "rev-parse", "--show-toplevel").Output()
	if err != nil {
		return "", nil, err
	}
	root := strings.TrimSuffix(string(raw), "\n")
	raw, err = exec.Command("git", "-C", root, "ls-files", "-co", "--exclude-standard", "-z").Output()
	if err != nil {
		return "", nil, err
	}
	var paths []string
	for _, p := range strings.Split(string(raw), "\x00") {
		if allowed(p) {
			paths = append(paths, p)
		}
	}
	slices.Sort(paths)
	return root, slices.Compact(paths), nil
}

func allowed(p string) bool {
	if !filepath.IsLocal(p) || !utf8.ValidString(p) || strings.IndexFunc(p, unicode.IsControl) >= 0 {
		return false
	}
	p = strings.ToLower(p)
	for _, part := range strings.Split(p, "/") {
		switch part {
		case "vendor", "node_modules", "dist", "build", "target", ".git", "runs", "tmp", "generated", "secrets", "credentials", "__pycache__":
			return false
		}
	}
	b := path.Base(p)
	if strings.HasPrefix(b, ".env") || strings.HasSuffix(b, ".pb.go") || strings.Contains(b, ".min.") || strings.Contains(b, ".generated.") {
		return false
	}
	switch path.Ext(p) {
	case ".go", ".rs", ".c", ".h", ".cpp", ".hpp", ".java", ".kt", ".py", ".rb", ".js", ".jsx", ".ts", ".tsx", ".swift", ".md", ".sh", ".sql", ".eos", ".zig", ".cs", ".lua", ".proto", ".dmj":
		return true
	}
	return false
}

func readSource(root *os.Root, p string) ([]byte, error) {
	info, err := root.Lstat(p)
	if os.IsNotExist(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() > 1<<20 {
		return nil, nil
	}
	data, err := root.ReadFile(p)
	if err != nil {
		return nil, err
	}
	head := data[:min(len(data), 2048)]
	if bytes.IndexByte(data, 0) >= 0 || !utf8.Valid(data) || bytes.Contains(head, []byte("Code generated")) && bytes.Contains(head, []byte("DO NOT EDIT")) {
		return nil, nil
	}
	return data, nil
}

// splitTerms preserves acronym boundaries such as HTTPServer.
func splitTerms(s string) string {
	var b strings.Builder
	var prev rune
	for i, r := range s {
		if !unicode.IsLetter(r) && !unicode.IsDigit(r) {
			prev = 0
			continue
		}
		next, _ := utf8.DecodeRuneInString(s[i+utf8.RuneLen(r):])
		if b.Len() > 0 && (prev == 0 || unicode.IsUpper(r) && (unicode.IsLower(prev) || unicode.IsLower(next))) {
			b.WriteByte(' ')
		}
		b.WriteRune(unicode.ToLower(r))
		prev = r
	}
	return b.String()
}

type chunk struct {
	Line, End     int
	Symbol, Terms string
	text          string
}

func chunks(p string, data []byte) []chunk {
	lines := strings.Split(strings.TrimSuffix(string(data), "\n"), "\n")
	var out []chunk
	emit := func(a, b int, symbol string) {
		for a <= b {
			end := min(a+31, b)
			src := strings.TrimSpace(strings.Join(lines[a-1:end], "\n"))
			if src != "" {
				if len(src) > 2600 {
					src = strings.ToValidUTF8(src[:2600], "")
				}
				terms := splitTerms(src)
				// Retain unsplit identifiers too, so a lowercase query can match
				// a name like WordPiece without requiring camel case.
				var compact strings.Builder
				for _, word := range strings.FieldsFunc(src, func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) }) {
					if strings.Contains(splitTerms(word), " ") {
						compact.WriteByte(' ')
						compact.WriteString(strings.ToLower(word))
					}
				}
				label := splitTerms(symbol)
				context := splitTerms(strings.TrimSuffix(path.Base(p), path.Ext(p)))
				out = append(out, chunk{a, end, symbol, terms + compact.String(), label + " " + context + " " + label + " " + terms})
			}
			if end == b {
				break
			}
			a = end - 4
		}
	}
	if path.Ext(p) == ".go" {
		fs := token.NewFileSet()
		f, err := parser.ParseFile(fs, p, data, parser.ParseComments|parser.SkipObjectResolution)
		if err == nil {
			line := func(pos token.Pos) int { return fs.PositionFor(pos, false).Line }
			for _, decl := range f.Decls {
				switch d := decl.(type) {
				case *ast.FuncDecl:
					sym := d.Name.Name
					if d.Recv != nil && len(d.Recv.List) > 0 {
						sym = strings.TrimPrefix(types.ExprString(d.Recv.List[0].Type), "*") + "." + sym
					}
					a := line(d.Pos())
					if d.Doc != nil {
						a = line(d.Doc.Pos())
					}
					emit(a, line(d.End()), sym)
				case *ast.GenDecl:
					for _, spec := range d.Specs {
						var sym string
						switch x := spec.(type) {
						case *ast.TypeSpec:
							sym = x.Name.Name
						case *ast.ValueSpec:
							sym = x.Names[0].Name
						default:
							continue
						}
						a := line(spec.Pos())
						if d.Doc != nil && len(d.Specs) == 1 {
							a = line(d.Doc.Pos())
						}
						emit(a, line(spec.End()), sym)
					}
				}
			}
			if len(out) > 0 {
				return out
			}
		}
	}
	start, sym := 1, ""
	for i, s := range lines {
		s = strings.TrimSpace(s)
		if (path.Ext(p) == ".md" && strings.HasPrefix(s, "#")) || strings.HasPrefix(s, "def ") || strings.HasPrefix(s, "class ") || strings.HasPrefix(s, "pub fn ") || strings.HasPrefix(s, "fn ") || strings.HasPrefix(s, "function ") {
			emit(start, i, sym)
			start = i + 1
			sym = strings.TrimSpace(strings.TrimLeft(s, "#"))
			if len(sym) > 140 {
				sym = strings.ToValidUTF8(sym[:140], "")
			}
		}
	}
	emit(start, len(lines), sym)
	return out
}
