package eosruntime

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"slices"
	"sort"
	"strings"
)

const (
	outputGrammarNumberPattern = `-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?`
	outputGrammarShortString   = `"(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*"`
)

// OutputGrammar constrains greedy token generation to a compiled finite-state
// language derived from a JSON schema or generic JSON object specification.
type OutputGrammar struct {
	inner *recurrentMoEGrammar
}

// CompileJSONSchemaGrammar compiles a JSON Schema object into an OutputGrammar.
// Properties are emitted in deterministic sorted key order; required and optional
// properties are both supported, along with object, array, string (with optional
// enum), integer, number, boolean, and null types.
func CompileJSONSchemaGrammar(raw json.RawMessage) (*OutputGrammar, error) {
	if len(bytes.TrimSpace(raw)) == 0 {
		return nil, fmt.Errorf("output grammar: empty schema")
	}
	if len(raw) > maxRecurrentMoESchemaInputBytes {
		return nil, fmt.Errorf("output grammar: schema exceeds %d bytes", maxRecurrentMoESchemaInputBytes)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	root, err := recurrentMoEParseJSON(dec, 0)
	if err != nil {
		return nil, err
	}
	if _, err := dec.Token(); err != io.EOF {
		if err == nil {
			return nil, fmt.Errorf("output grammar: trailing data after schema")
		}
		return nil, fmt.Errorf("output grammar: invalid schema JSON: %w", err)
	}
	rootObj, ok := root.(map[string]any)
	if !ok || rootObj["type"] != "object" {
		return nil, fmt.Errorf("output grammar: root schema must be an object")
	}
	pattern, err := outputGrammarSchemaPattern(rootObj, 0)
	if err != nil {
		return nil, err
	}
	if len(pattern) > maxRecurrentMoEPatternBytes {
		return nil, fmt.Errorf("output grammar: generated pattern exceeds %d bytes", maxRecurrentMoEPatternBytes)
	}
	inner, err := newRecurrentMoEGrammar(pattern)
	if err != nil {
		return nil, err
	}
	return &OutputGrammar{inner: inner}, nil
}

// CompileJSONObjectGrammar compiles a bounded-depth JSON object grammar for
// response_format={"type":"json_object"} without exceeding the NFA instruction cap.
func CompileJSONObjectGrammar() (*OutputGrammar, error) {
	// Compact scalar/array/object grammar (depth 2 objects/arrays) kept well below 4096 NFA insts.
	str := outputGrammarShortString
	num := outputGrammarNumberPattern
	prim := `(?:` + str + `|` + num + `|true|false|null)`
	primArr := `\[(?:` + prim + `(?:,` + prim + `)*)?\]`
	leafVal := `(?:` + prim + `|` + primArr + `)`
	innerObj := `[{](?:` + str + `:` + leafVal + `(?:,` + str + `:` + leafVal + `)*)?[}]`
	val := `(?:` + leafVal + `|` + innerObj + `)`
	root := `[{](?:` + str + `:` + val + `(?:,` + str + `:` + val + `)*)?[}]`
	inner, err := newRecurrentMoEGrammar(root)
	if err != nil {
		return nil, err
	}
	return &OutputGrammar{inner: inner}, nil
}

// Pick selects the highest-logit token allowed by the grammar, advances the
// automaton, and reports whether the constrained string is now complete.
func (g *OutputGrammar) Pick(logits []float32, tok *HFBPETokenizer, stopIDs []int) (int, bool, error) {
	if g == nil || g.inner == nil {
		return 0, false, fmt.Errorf("output grammar: nil grammar")
	}
	stops := make([]int32, len(stopIDs))
	for i, id := range stopIDs {
		stops[i] = int32(id)
	}
	id, err := g.inner.pick(logits, tok, -1, stops)
	if err != nil {
		return 0, false, err
	}
	return int(id), g.inner.complete, nil
}

// AdvanceToken advances the grammar by a single decoded token piece.
func (g *OutputGrammar) AdvanceToken(id int, tok *HFBPETokenizer) (valid, complete bool) {
	if g == nil || g.inner == nil || tok == nil {
		return false, false
	}
	text := tok.DecodeWithOptions([]int32{int32(id)}, true)
	if text == "" {
		return false, g.inner.complete
	}
	return g.inner.advance(text, true)
}

// ValidDraft reports whether all drafted token IDs satisfy the grammar from the current state.
func (g *OutputGrammar) ValidDraft(tokens []int, tok *HFBPETokenizer, stopIDs []int) bool {
	if g == nil || g.inner == nil {
		return false
	}
	draft := make([]int32, len(tokens))
	for i, id := range tokens {
		draft[i] = int32(id)
	}
	stops := make([]int32, len(stopIDs))
	for i, id := range stopIDs {
		stops[i] = int32(id)
	}
	return g.inner.validDraft(draft, tok, -1, stops)
}

// Complete reports whether the grammar is currently in an accepting state.
func (g *OutputGrammar) Complete() bool {
	return g != nil && g.inner != nil && g.inner.complete
}

func outputGrammarInstCount(g *OutputGrammar) int {
	if g == nil || g.inner == nil || g.inner.prog == nil {
		return 0
	}
	return len(g.inner.prog.Inst)
}

var outputGrammarMetaKeys = []string{
	"description", "title", "$schema",
	"maxLength", "minLength",
	"minimum", "maximum",
	"minItems", "maxItems",
	"default",
}

func outputGrammarCheckKeys(schema map[string]any, allowed ...string) error {
	for key := range schema {
		if !slices.Contains(allowed, key) && !slices.Contains(outputGrammarMetaKeys, key) {
			return fmt.Errorf("unsupported schema constraint %q", key)
		}
	}
	return nil
}

func outputGrammarSchemaPattern(schema map[string]any, depth int) (string, error) {
	if depth > maxRecurrentMoESchemaDepth {
		return "", fmt.Errorf("output grammar: schema nesting exceeds %d", maxRecurrentMoESchemaDepth)
	}
	if err := recurrentMoECheckDescription(schema); err != nil {
		return "", err
	}
	rawType, present := schema["type"]
	if !present {
		return "", fmt.Errorf("output grammar: schema missing type")
	}
	typ, ok := rawType.(string)
	if !ok {
		return "", fmt.Errorf("output grammar: schema type must be a string")
	}
	switch typ {
	case "object":
		if err := outputGrammarCheckKeys(schema, "type", "properties", "required", "additionalProperties"); err != nil {
			return "", err
		}
		return outputGrammarObjectPattern(schema, depth)
	case "array":
		if err := outputGrammarCheckKeys(schema, "type", "items"); err != nil {
			return "", err
		}
		rawItems, ok := schema["items"].(map[string]any)
		if !ok {
			return "", fmt.Errorf("output grammar: array items must be a schema object")
		}
		itemPattern, err := outputGrammarSchemaPattern(rawItems, depth+1)
		if err != nil {
			return "", err
		}
		if len(itemPattern)*2+16 > maxRecurrentMoEPatternBytes {
			return "", fmt.Errorf("output grammar: generated pattern exceeds %d bytes", maxRecurrentMoEPatternBytes)
		}
		return `\[(?:` + itemPattern + `(?:,` + itemPattern + `)*)?\]`, nil
	case "string":
		if err := outputGrammarCheckKeys(schema, "type", "enum"); err != nil {
			return "", err
		}
		if _, hasEnum := schema["enum"]; !hasEnum {
			return outputGrammarShortString, nil
		}
		return recurrentMoEStringPattern(schema)
	case "integer":
		if err := outputGrammarCheckKeys(schema, "type"); err != nil {
			return "", err
		}
		return recurrentMoEJSONIntegerPattern, nil
	case "number":
		if err := outputGrammarCheckKeys(schema, "type"); err != nil {
			return "", err
		}
		return outputGrammarNumberPattern, nil
	case "boolean":
		if err := outputGrammarCheckKeys(schema, "type"); err != nil {
			return "", err
		}
		return recurrentMoEJSONBooleanPattern, nil
	case "null":
		if err := outputGrammarCheckKeys(schema, "type"); err != nil {
			return "", err
		}
		return recurrentMoEJSONNullPattern, nil
	default:
		return "", fmt.Errorf("output grammar: unsupported schema type %q", typ)
	}
}

type objPropPattern struct {
	kv       string
	required bool
}

func outputGrammarObjectPattern(schema map[string]any, depth int) (string, error) {
	props, ok := schema["properties"].(map[string]any)
	if !ok {
		return "", fmt.Errorf("output grammar: object schema missing properties")
	}
	if rawAdd, present := schema["additionalProperties"]; present {
		if add, ok := rawAdd.(bool); !ok || add {
			return "", fmt.Errorf("output grammar: object additionalProperties must be false when specified")
		}
	}
	keys := make([]string, 0, len(props))
	for k := range props {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	requiredSet := make(map[string]bool)
	if rawReq, present := schema["required"]; present {
		req, err := recurrentMoEStringList(rawReq)
		if err != nil {
			return "", err
		}
		for _, name := range req {
			if _, exists := props[name]; !exists {
				return "", fmt.Errorf("output grammar: required property %q is not in properties", name)
			}
			requiredSet[name] = true
		}
	}

	items := make([]objPropPattern, 0, len(keys))
	for _, k := range keys {
		child, ok := props[k].(map[string]any)
		if !ok {
			return "", fmt.Errorf("output grammar: property %q schema must be an object", k)
		}
		childPat, err := outputGrammarSchemaPattern(child, depth+1)
		if err != nil {
			return "", err
		}
		items = append(items, objPropPattern{
			kv:       recurrentMoEQuoteJSONString(k) + ":" + childPat,
			required: requiredSet[k],
		})
	}
	return buildOrderedObjectPattern(items)
}

func buildOrderedObjectPattern(items []objPropPattern) (string, error) {
	if len(items) == 0 {
		return `[{][}]`, nil
	}
	// Check if all properties are required (compact linear form).
	firstReq := -1
	for i, it := range items {
		if it.required {
			firstReq = i
			break
		}
	}
	allReq := true
	for _, it := range items {
		if !it.required {
			allReq = false
			break
		}
	}
	if allReq {
		var b strings.Builder
		b.WriteString("[{]")
		for i, it := range items {
			if i > 0 {
				b.WriteByte(',')
			}
			b.WriteString(it.kv)
			if b.Len() > maxRecurrentMoEPatternBytes {
				return "", fmt.Errorf("output grammar: generated pattern exceeds %d bytes", maxRecurrentMoEPatternBytes)
			}
		}
		b.WriteString("[}]")
		return b.String(), nil
	}

	// Build suffix(start) for properties [start..n-1] assuming a previous key was already emitted.
	suffix := func(start int) (string, error) {
		var b strings.Builder
		for i := start; i < len(items); i++ {
			if items[i].required {
				b.WriteByte(',')
				b.WriteString(items[i].kv)
			} else {
				b.WriteString("(?:,")
				b.WriteString(items[i].kv)
				b.WriteString(")?")
			}
			if b.Len() > maxRecurrentMoEPatternBytes {
				return "", fmt.Errorf("output grammar: generated pattern exceeds %d bytes", maxRecurrentMoEPatternBytes)
			}
		}
		return b.String(), nil
	}

	if firstReq == 0 {
		rest, err := suffix(1)
		if err != nil {
			return "", err
		}
		return "[{]" + items[0].kv + rest + "[}]", nil
	}

	// Branch only on which property appears first (either any leading optional
	// or the first required property); once emitted, all remaining items follow suffix().
	limit := firstReq
	if limit < 0 {
		limit = len(items) - 1
	}
	var branches []string
	total := 0
	for i := 0; i <= limit; i++ {
		rest, err := suffix(i + 1)
		if err != nil {
			return "", err
		}
		br := items[i].kv + rest
		total += len(br) + 1
		if total > maxRecurrentMoEPatternBytes {
			return "", fmt.Errorf("output grammar: generated pattern exceeds %d bytes", maxRecurrentMoEPatternBytes)
		}
		branches = append(branches, br)
	}
	if firstReq < 0 {
		// All properties are optional, so empty object {} is valid.
		branches = append(branches, "")
	}
	return "[{](?:" + strings.Join(branches, "|") + ")[}]", nil
}
