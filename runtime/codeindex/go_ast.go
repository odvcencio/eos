package codeindex

import (
	"crypto/sha256"
	"encoding/hex"
	"go/ast"
	"go/parser"
	"go/token"
	"strings"
)

// ExtractGoFileSymbols parses a Go source file using the standard library
// go/parser and extracts package metadata, imports, type declarations, and
// functions/methods without invoking gotreesitter.
func ExtractGoFileSymbols(repo, relPath string, src []byte) (FileSymbols, bool) {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, relPath, src, parser.ParseComments)
	if file == nil || (err != nil && len(file.Decls) == 0) {
		return FileSymbols{}, false
	}
	tf := fset.File(file.Pos())
	if tf == nil {
		return FileSymbols{}, false
	}

	sliceRange := func(start, end token.Pos) (string, int, int, int, int, bool) {
		if !start.IsValid() || !end.IsValid() {
			return "", 0, 0, 0, 0, false
		}
		base := tf.Base()
		limit := base + tf.Size()
		if int(start) < base || int(start) > limit || int(end) < base || int(end) > limit {
			return "", 0, 0, 0, 0, false
		}
		startOff := tf.Offset(start)
		endOff := tf.Offset(end)
		if startOff < 0 || endOff > len(src) || startOff > endOff {
			return "", 0, 0, 0, 0, false
		}
		startLine := fset.Position(start).Line
		endLine := fset.Position(end).Line
		return string(src[startOff:endOff]), startOff, endOff, startLine, endLine, true
	}

	sum := sha256.Sum256([]byte(strings.TrimSpace(string(src))))
	fsym := FileSymbols{
		Repo:         repo,
		RelPath:      relPath,
		Language:     "go",
		SkeletonHash: hex.EncodeToString(sum[:]),
	}
	if file.Name != nil {
		fsym.PackageName = file.Name.Name
	}

	seenImports := map[string]bool{}
	for _, imp := range file.Imports {
		if imp == nil || imp.Path == nil {
			continue
		}
		val := strings.TrimSpace(strings.Trim(imp.Path.Value, `"'`+"`"))
		if val == "" || seenImports[val] {
			continue
		}
		seenImports[val] = true
		fsym.Imports = append(fsym.Imports, val)
	}

	for _, decl := range file.Decls {
		switch d := decl.(type) {
		case *ast.GenDecl:
			if d.Tok != token.TYPE {
				continue
			}
			for _, spec := range d.Specs {
				ts, ok := spec.(*ast.TypeSpec)
				if !ok || ts.Name == nil {
					continue
				}
				fullText, startOff, endOff, startLine, endLine, ok := sliceRange(ts.Pos(), ts.End())
				if !ok {
					continue
				}
				kind := "type"
				switch ts.Type.(type) {
				case *ast.StructType:
					kind = "struct"
				case *ast.InterfaceType:
					kind = "interface"
				}
				sig := firstLineOrHeaderBeforeBrace(fullText)
				fsym.Types = append(fsym.Types, TypeInfo{
					Name:      ts.Name.Name,
					Kind:      kind,
					Signature: sig,
					FullText:  strings.TrimSpace(fullText),
					Exported:  ast.IsExported(ts.Name.Name),
					StartByte: uint32(startOff),
					EndByte:   uint32(endOff),
					StartLine: startLine,
					EndLine:   endLine,
				})
			}

		case *ast.FuncDecl:
			if d.Name == nil {
				continue
			}
			fullText, startOff, endOff, startLine, endLine, ok := sliceRange(d.Pos(), d.End())
			if !ok {
				continue
			}
			kind := "function"
			if d.Recv != nil {
				kind = "method"
			}
			docstring := ""
			if d.Doc != nil {
				docstring = strings.TrimSpace(d.Doc.Text())
			}
			sig := firstLineOrHeaderBeforeBrace(fullText)
			if d.Body != nil && d.Body.Lbrace.IsValid() {
				if sigText, _, _, _, _, ok := sliceRange(d.Pos(), d.Body.Lbrace); ok {
					sigText = strings.TrimSpace(sigText)
					if sigText != "" {
						sig = sigText
					}
				}
			}
			fsym.Functions = append(fsym.Functions, FunctionInfo{
				Name:      d.Name.Name,
				Kind:      kind,
				Signature: sig,
				Docstring: docstring,
				FullText:  strings.TrimSpace(fullText),
				Exported:  ast.IsExported(d.Name.Name),
				StartByte: uint32(startOff),
				EndByte:   uint32(endOff),
				StartLine: startLine,
				EndLine:   endLine,
			})
		}
	}

	return fsym, true
}

func firstLineOrHeaderBeforeBrace(text string) string {
	trimmed := strings.TrimSpace(text)
	if idx := strings.IndexByte(trimmed, '{'); idx > 0 {
		header := strings.TrimSpace(trimmed[:idx])
		if header != "" {
			return header
		}
	}
	if nl := strings.IndexByte(trimmed, '\n'); nl >= 0 {
		return strings.TrimSpace(trimmed[:nl])
	}
	return trimmed
}
