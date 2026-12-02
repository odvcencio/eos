package codeindex

import (
	"fmt"
	"sort"
	"strings"
	"sync"

	"github.com/odvcencio/gotreesitter"
	"github.com/odvcencio/gotreesitter/grammars"
)

// CodeOutlineSymbol aliases gotreesitter.OutlineSymbol from gotreesitter v0.58.0+.
type CodeOutlineSymbol = gotreesitter.OutlineSymbol

// SemanticSpan identifies a meaningful AST token or structural span for
// AST-aware Masked Language Modeling (ast-mlm) and structured repository context.
type SemanticSpan struct {
	Kind      string `json:"kind"`
	Name      string `json:"name,omitempty"`
	StartByte uint32 `json:"start_byte"`
	EndByte   uint32 `json:"end_byte"`
}

var (
	outlinerCacheMu sync.RWMutex
	outlinerCache   = map[string]*gotreesitter.Outliner{}

	factProgCacheMu sync.RWMutex
	factProgCache   = map[string]*gotreesitter.FactProgram{}
)

func getOutliner(entry *grammars.LangEntry, lang *gotreesitter.Language) (*gotreesitter.Outliner, error) {
	if entry.Name != "" {
		outlinerCacheMu.RLock()
		cached, ok := outlinerCache[entry.Name]
		outlinerCacheMu.RUnlock()
		if ok && cached != nil && cached.Language() == lang {
			return cached, nil
		}
	}

	query := grammars.ResolveTagsQuery(*entry)
	outliner, err := gotreesitter.NewOutliner(
		lang,
		query,
		gotreesitter.WithOutlineOwnerRules(grammars.OutlineOwnerRules(*entry)),
	)
	if err != nil {
		return nil, err
	}

	if entry.Name != "" {
		outlinerCacheMu.Lock()
		outlinerCache[entry.Name] = outliner
		outlinerCacheMu.Unlock()
	}
	return outliner, nil
}

func getFactProgram(entry *grammars.LangEntry, lang *gotreesitter.Language) (*gotreesitter.FactProgram, error) {
	if entry.Name != "" {
		factProgCacheMu.RLock()
		cached, ok := factProgCache[entry.Name]
		factProgCacheMu.RUnlock()
		if ok && cached != nil {
			// Ensure language pointer matches before returning cached program.
			if entry.Language != nil && entry.Language() == lang {
				return cached, nil
			}
		}
	}

	kinds := gotreesitter.FactAll |
		gotreesitter.FactDeclarations |
		gotreesitter.FactSignatures |
		gotreesitter.FactCallArguments
	prog, err := gotreesitter.NewFactProgramWithOptions(
		lang,
		kinds,
		gotreesitter.WithDeclarationRules(grammars.DeclarationRules(*entry)),
		gotreesitter.WithSignatureRules(grammars.SignatureRules(*entry)),
		gotreesitter.WithCallArgumentRules(grammars.CallArgumentRules(*entry)),
	)
	if err != nil {
		return nil, err
	}

	if entry.Name != "" && entry.Language != nil && entry.Language() == lang {
		factProgCacheMu.Lock()
		factProgCache[entry.Name] = prog
		factProgCacheMu.Unlock()
	}
	return prog, nil
}

// ExtractCodeOutline extracts a hierarchical symbol outline from src using
// gotreesitter.NewOutliner and grammar-owned OutlineOwnerRules.
func ExtractCodeOutline(src []byte, entry *grammars.LangEntry) ([]gotreesitter.OutlineSymbol, error) {
	if entry == nil || entry.Language == nil {
		return nil, fmt.Errorf("missing language entry")
	}
	bt, err := ParseWithEntry(src, entry)
	if err != nil {
		return nil, err
	}
	defer bt.Release()
	return ExtractCodeOutlineBound(bt, entry)
}

// ExtractCodeOutlineBound projects a symbol outline from an already-parsed BoundTree.
func ExtractCodeOutlineBound(bt *gotreesitter.BoundTree, entry *grammars.LangEntry) ([]gotreesitter.OutlineSymbol, error) {
	if bt == nil || bt.RootNode() == nil {
		return nil, fmt.Errorf("nil bound tree")
	}
	if entry == nil || entry.Language == nil {
		return nil, fmt.Errorf("missing language entry")
	}
	lang := bt.Language()
	if lang == nil {
		lang = entry.Language()
	}
	if lang == nil {
		return nil, fmt.Errorf("nil language for %s", entry.Name)
	}

	outliner, err := getOutliner(entry, lang)
	if err != nil {
		return nil, err
	}
	if outliner.QueryEmpty() {
		return nil, nil
	}
	symbols, report := outliner.OutlineBound(bt)
	if report.DeclineReason != "" && report.DeclineReason != gotreesitter.OutlineDeclineQueryEmpty {
		return nil, fmt.Errorf("outline declined: %s", report.DeclineReason)
	}
	return symbols, nil
}

// ExtractFactsBound extracts structured gotreesitter FactSet (definitions, calls,
// heritage, imports, declarations, signatures, and call arguments) from a BoundTree.
func ExtractFactsBound(bt *gotreesitter.BoundTree, entry *grammars.LangEntry) (gotreesitter.FactSet, error) {
	if bt == nil || bt.RootNode() == nil {
		return gotreesitter.FactSet{}, fmt.Errorf("nil bound tree")
	}
	if entry == nil || entry.Language == nil {
		return gotreesitter.FactSet{}, fmt.Errorf("missing language entry")
	}
	lang := bt.Language()
	if lang == nil {
		lang = entry.Language()
	}
	if lang == nil {
		return gotreesitter.FactSet{}, fmt.Errorf("nil language for %s", entry.Name)
	}
	prog, err := getFactProgram(entry, lang)
	if err != nil {
		return gotreesitter.FactSet{}, err
	}
	return prog.ExtractBound(bt), nil
}

// ExtractSemanticSpans extracts meaningful AST spans (declarations, signatures,
// parameters, type names, call arguments, calls, and identifiers) from tree using
// gotreesitter.NewFactProgramWithOptions (FactDeclarations|FactSignatures|FactCallArguments)
// for supported languages and an AST walk fallback/augmentation for all languages.
func ExtractSemanticSpans(tree *gotreesitter.Tree, entry *grammars.LangEntry, src []byte) ([]SemanticSpan, error) {
	if tree == nil || tree.RootNode() == nil {
		return nil, fmt.Errorf("nil syntax tree")
	}
	if entry == nil || entry.Language == nil {
		return nil, fmt.Errorf("missing language entry")
	}
	lang := tree.Language()
	if lang == nil {
		lang = entry.Language()
	}
	if lang == nil {
		return nil, fmt.Errorf("nil language for %s", entry.Name)
	}
	if len(src) == 0 {
		src = tree.Source()
	}
	prog, err := getFactProgram(entry, lang)
	if err != nil {
		return nil, err
	}
	facts := prog.Extract(tree)
	return collectSemanticSpans(tree.RootNode(), lang, src, facts), nil
}

// ExtractSemanticSpansBound extracts meaningful AST spans from a BoundTree.
func ExtractSemanticSpansBound(bt *gotreesitter.BoundTree, entry *grammars.LangEntry) ([]SemanticSpan, error) {
	if bt == nil || bt.RootNode() == nil {
		return nil, fmt.Errorf("nil bound tree")
	}
	if entry == nil || entry.Language == nil {
		return nil, fmt.Errorf("missing language entry")
	}
	lang := bt.Language()
	if lang == nil {
		lang = entry.Language()
	}
	if lang == nil {
		return nil, fmt.Errorf("nil language for %s", entry.Name)
	}
	prog, err := getFactProgram(entry, lang)
	if err != nil {
		return nil, err
	}
	facts := prog.ExtractBound(bt)
	return collectSemanticSpans(bt.RootNode(), lang, bt.Source(), facts), nil
}

type spanKey struct {
	start uint32
	end   uint32
}

type prioritizedSpan struct {
	span     SemanticSpan
	priority int
}

func collectSemanticSpans(root *gotreesitter.Node, lang *gotreesitter.Language, src []byte, facts gotreesitter.FactSet) []SemanticSpan {
	if root == nil || lang == nil || len(src) == 0 {
		return nil
	}
	srcLen := uint32(len(src))
	best := make(map[spanKey]prioritizedSpan)

	addSpan := func(kind, name string, start, end uint32, priority int) {
		if start >= end || end > srcLen {
			return
		}
		if end-start > 256 {
			return
		}
		if name == "" {
			name = strings.TrimSpace(string(src[start:end]))
		}
		if name == "" {
			return
		}
		k := spanKey{start: start, end: end}
		if prev, ok := best[k]; ok && prev.priority >= priority {
			return
		}
		best[k] = prioritizedSpan{
			span: SemanticSpan{
				Kind:      kind,
				Name:      name,
				StartByte: start,
				EndByte:   end,
			},
			priority: priority,
		}
	}

	// 1. Grammar-owned Signatures (Go, Python, JS, TS, TSX).
	for _, sig := range facts.Signatures {
		headerEnd := sig.NameEndByte
		updateEnd := func(params []gotreesitter.ParameterFact) {
			for _, p := range params {
				if p.EndByte > headerEnd {
					headerEnd = p.EndByte
				}
				if p.Name != "" && p.NameStartByte < p.NameEndByte {
					addSpan("parameter", p.Name, p.NameStartByte, p.NameEndByte, 65)
				}
				if p.Type != "" && p.TypeStartByte < p.TypeEndByte {
					addSpan("type_name", p.Type, p.TypeStartByte, p.TypeEndByte, 60)
				}
			}
		}
		updateEnd(sig.Receiver)
		updateEnd(sig.TypeParameters)
		updateEnd(sig.Parameters)
		updateEnd(sig.Results)
		if headerEnd > sig.StartByte && headerEnd <= srcLen {
			// Include immediate closing ')' if parameters ended right before it.
			if headerEnd < srcLen && src[headerEnd] == ')' {
				headerEnd++
			}
			addSpan("signature", sig.Name, sig.StartByte, headerEnd, 90)
		}
		if sig.Name != "" && sig.NameStartByte < sig.NameEndByte {
			addSpan("declaration", sig.Name, sig.NameStartByte, sig.NameEndByte, 85)
		}
	}

	// 2. Grammar-owned Declarations (Go, Python, JS, TS, TSX).
	for _, decl := range facts.Declarations {
		kind := "declaration"
		if decl.Kind == "type" || decl.Kind == "embed" {
			kind = "type_name"
		}
		if decl.NameStartByte < decl.NameEndByte {
			addSpan(kind, decl.Name, decl.NameStartByte, decl.NameEndByte, 80)
		}
	}

	// 3. Language-neutral DefinitionSpans (covers Java, Rust, etc. too).
	for _, def := range facts.Definitions {
		kind := "declaration"
		if def.Kind == "type" || def.Kind == "class" || def.Kind == "interface" || def.Kind == "enum" || def.Kind == "struct" || def.Kind == "record" {
			kind = "type_name"
		}
		if def.NameStartByte < def.NameEndByte {
			addSpan(kind, def.Name, def.NameStartByte, def.NameEndByte, 75)
		}
	}

	// 4. Grammar-owned CallArguments (Go, Python, JS, TS, TSX).
	for _, arg := range facts.CallArguments {
		if arg.StartByte < arg.EndByte && arg.EndByte-arg.StartByte <= 128 {
			addSpan("call_arg", "", arg.StartByte, arg.EndByte, 70)
		}
	}

	// 5. Calls and Heritage.
	for _, call := range facts.Calls {
		if call.NameStartByte < call.NameEndByte {
			addSpan("call", call.Name, call.NameStartByte, call.NameEndByte, 55)
		}
	}
	for _, her := range facts.Heritage {
		if her.ParentStartByte < her.ParentEndByte {
			addSpan("type_name", her.Parent, her.ParentStartByte, her.ParentEndByte, 58)
		}
	}

	// 6. AST walk fallback / augmentation for any language (local identifiers, types, calls, signatures).
	gotreesitter.Walk(root, func(n *gotreesitter.Node, _ int) gotreesitter.WalkAction {
		if n == nil || n.IsError() || n.IsMissing() {
			return gotreesitter.WalkContinue
		}
		typ := n.Type(lang)
		if commentNodeTypes[typ] {
			return gotreesitter.WalkSkipChildren
		}
		sb := n.StartByte()
		eb := n.EndByte()
		if sb >= eb || eb > srcLen {
			return gotreesitter.WalkContinue
		}

		switch typ {
		case "type_identifier", "scoped_type_identifier":
			addSpan("type_name", "", sb, eb, 50)
		case "identifier", "field_identifier", "property_identifier",
			"package_identifier", "namespace_identifier",
			"shorthand_property_identifier", "shorthand_field_identifier",
			"simple_identifier":
			addSpan("identifier", "", sb, eb, 30)
		case "function_declaration", "method_declaration", "function_definition",
			"method_definition", "function_item", "constructor_declaration":
			if body := n.ChildByFieldName("body", lang); body != nil && body.StartByte() > sb {
				if body.StartByte()-sb <= 256 {
					name := ""
					if nn := n.ChildByFieldName("name", lang); nn != nil {
						name = strings.TrimSpace(nn.Text(src))
					}
					addSpan("signature", name, sb, body.StartByte(), 82)
				}
			}
		case "call_expression", "call", "method_invocation":
			if target := n.ChildByFieldName("function", lang); target != nil {
				addSpan("call", "", target.StartByte(), target.EndByte(), 45)
			} else if target := n.ChildByFieldName("name", lang); target != nil {
				addSpan("call", "", target.StartByte(), target.EndByte(), 45)
			}
			// Fallback call arguments when grammar-owned CallArguments aren't available.
			if args := n.ChildByFieldName("arguments", lang); args != nil {
				for i := 0; i < args.NamedChildCount(); i++ {
					arg := args.NamedChild(i)
					if arg != nil && !arg.IsError() && !arg.IsMissing() {
						asb, aeb := arg.StartByte(), arg.EndByte()
						if asb < aeb && aeb-asb <= 128 && !commentNodeTypes[arg.Type(lang)] {
							addSpan("call_arg", "", asb, aeb, 40)
						}
					}
				}
			}
		}
		return gotreesitter.WalkContinue
	})

	out := make([]SemanticSpan, 0, len(best))
	for _, ps := range best {
		out = append(out, ps.span)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].StartByte != out[j].StartByte {
			return out[i].StartByte < out[j].StartByte
		}
		if out[i].EndByte != out[j].EndByte {
			return out[i].EndByte < out[j].EndByte
		}
		if out[i].Kind != out[j].Kind {
			return out[i].Kind < out[j].Kind
		}
		return out[i].Name < out[j].Name
	})
	return out
}
