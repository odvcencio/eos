package eosruntime

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"regexp"
	"slices"
	"sort"
	"strings"
)

const (
	maxRecurrentMoESchemaInputBytes = 65536
	maxRecurrentMoEPatternBytes     = 32768
	maxRecurrentMoESchemaDepth      = 32
	maxRecurrentMoEJSONDepth        = 64
	recurrentMoEJSONStringPattern   = `"(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u(?:[0-9a-cA-Ce-fE-F][0-9a-fA-F]{3}|[dD][0-7][0-9a-fA-F]{2}|[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2})))*"`
	recurrentMoEJSONIntegerPattern  = `-?(?:0|[1-9][0-9]*)`
	recurrentMoEJSONBooleanPattern  = `(?:true|false)`
	recurrentMoEJSONNullPattern     = `null`
)

func recurrentMoESchemaPattern(raw json.RawMessage) (string, error) {
	if len(raw) == 0 {
		return "", fmt.Errorf("eosruntime: empty schema")
	}
	if len(raw) > maxRecurrentMoESchemaInputBytes {
		return "", fmt.Errorf("eosruntime: schema exceeds %d bytes", maxRecurrentMoESchemaInputBytes)
	}

	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	root, err := recurrentMoEParseJSON(dec, 0)
	if err != nil {
		return "", err
	}
	if tok, err := dec.Token(); err != io.EOF {
		if err == nil {
			_ = tok
			return "", fmt.Errorf("eosruntime: trailing data after schema")
		}
		return "", fmt.Errorf("eosruntime: invalid schema JSON: %w", err)
	}

	rootObject, ok := root.(map[string]any)
	if !ok || rootObject["type"] != "object" {
		return "", fmt.Errorf("eosruntime: root schema must be an object")
	}
	pattern, err := recurrentMoESchemaObjectPattern(rootObject, 0)
	if err != nil {
		return "", err
	}
	if len(pattern) > maxRecurrentMoEPatternBytes {
		return "", fmt.Errorf("eosruntime: generated pattern exceeds %d bytes", maxRecurrentMoEPatternBytes)
	}
	return pattern, nil
}

func recurrentMoEParseJSON(dec *json.Decoder, depth int) (any, error) {
	if depth > maxRecurrentMoEJSONDepth {
		return nil, fmt.Errorf("eosruntime: schema JSON nesting exceeds %d", maxRecurrentMoEJSONDepth)
	}
	tok, err := dec.Token()
	if err != nil {
		return nil, fmt.Errorf("eosruntime: invalid schema JSON: %w", err)
	}
	switch t := tok.(type) {
	case json.Delim:
		switch t {
		case '{':
			obj := make(map[string]any)
			for dec.More() {
				keyTok, err := dec.Token()
				if err != nil {
					return nil, fmt.Errorf("eosruntime: invalid schema JSON: %w", err)
				}
				key, ok := keyTok.(string)
				if !ok {
					return nil, fmt.Errorf("eosruntime: invalid schema object key")
				}
				if _, exists := obj[key]; exists {
					return nil, fmt.Errorf("eosruntime: duplicate schema key %q", key)
				}
				value, err := recurrentMoEParseJSON(dec, depth+1)
				if err != nil {
					return nil, err
				}
				obj[key] = value
			}
			end, err := dec.Token()
			if err != nil {
				return nil, fmt.Errorf("eosruntime: invalid schema JSON: %w", err)
			}
			if d, ok := end.(json.Delim); !ok || d != '}' {
				return nil, fmt.Errorf("eosruntime: invalid schema object")
			}
			return obj, nil
		case '[':
			arr := make([]any, 0)
			for dec.More() {
				value, err := recurrentMoEParseJSON(dec, depth+1)
				if err != nil {
					return nil, err
				}
				arr = append(arr, value)
			}
			end, err := dec.Token()
			if err != nil {
				return nil, fmt.Errorf("eosruntime: invalid schema JSON: %w", err)
			}
			if d, ok := end.(json.Delim); !ok || d != ']' {
				return nil, fmt.Errorf("eosruntime: invalid schema array")
			}
			return arr, nil
		default:
			return nil, fmt.Errorf("eosruntime: unexpected JSON delimiter %q", string(t))
		}
	case string, bool, nil, json.Number:
		return tok, nil
	default:
		return nil, fmt.Errorf("eosruntime: unexpected JSON token %T", tok)
	}
}

func recurrentMoESchemaObjectPattern(schema map[string]any, depth int) (string, error) {
	if depth > maxRecurrentMoESchemaDepth {
		return "", fmt.Errorf("eosruntime: schema nesting exceeds %d", maxRecurrentMoESchemaDepth)
	}
	if err := recurrentMoECheckDescription(schema); err != nil {
		return "", err
	}
	rawType, present := schema["type"]
	if !present {
		return "", fmt.Errorf("eosruntime: schema missing type")
	}
	typ, ok := rawType.(string)
	if !ok {
		return "", fmt.Errorf("eosruntime: schema type must be a string")
	}

	switch typ {
	case "object":
		if err := recurrentMoECheckAllowedKeys(schema, "type", "description", "properties", "required", "additionalProperties"); err != nil {
			return "", err
		}
		return recurrentMoEObjectPattern(schema, depth)
	case "array":
		if err := recurrentMoECheckAllowedKeys(schema, "type", "description", "items"); err != nil {
			return "", err
		}
		return recurrentMoEArrayPattern(schema, depth)
	case "string":
		if err := recurrentMoECheckAllowedKeys(schema, "type", "description", "enum"); err != nil {
			return "", err
		}
		return recurrentMoEStringPattern(schema)
	case "integer":
		if err := recurrentMoECheckAllowedKeys(schema, "type", "description"); err != nil {
			return "", err
		}
		return recurrentMoEJSONIntegerPattern, nil
	case "boolean":
		if err := recurrentMoECheckAllowedKeys(schema, "type", "description"); err != nil {
			return "", err
		}
		return recurrentMoEJSONBooleanPattern, nil
	case "null":
		if err := recurrentMoECheckAllowedKeys(schema, "type", "description"); err != nil {
			return "", err
		}
		return recurrentMoEJSONNullPattern, nil
	default:
		return "", fmt.Errorf("eosruntime: unsupported schema type %q", typ)
	}
}

func recurrentMoEObjectPattern(schema map[string]any, depth int) (string, error) {
	rawProps, present := schema["properties"]
	if !present {
		return "", fmt.Errorf("eosruntime: object schema missing properties")
	}
	props, ok := rawProps.(map[string]any)
	if !ok {
		return "", fmt.Errorf("eosruntime: object properties must be an object")
	}
	if rawAdditional, present := schema["additionalProperties"]; !present {
		return "", fmt.Errorf("missing additionalProperties")
	} else {
		additional, ok := rawAdditional.(bool)
		if !ok || additional {
			return "", fmt.Errorf("eosruntime: object additionalProperties must be false")
		}
	}

	keys := make([]string, 0, len(props))
	for key := range props {
		keys = append(keys, key)
	}
	sort.Strings(keys)

	if rawRequired, present := schema["required"]; !present {
		return "", fmt.Errorf("missing required")
	} else {
		required, err := recurrentMoEStringList(rawRequired)
		if err != nil {
			return "", err
		}
		if len(required) != len(keys) {
			return "", fmt.Errorf("eosruntime: object required must include all properties")
		}
		requiredSet := make(map[string]bool, len(required))
		for _, name := range required {
			if requiredSet[name] {
				return "", fmt.Errorf("eosruntime: duplicate required property %q", name)
			}
			requiredSet[name] = true
			if _, ok := props[name]; !ok {
				return "", fmt.Errorf("eosruntime: required property %q is not in properties", name)
			}
		}
	}

	var b strings.Builder
	b.WriteString("[{]")
	for i, key := range keys {
		child, ok := props[key].(map[string]any)
		if !ok {
			return "", fmt.Errorf("eosruntime: property %q schema must be an object", key)
		}
		childPattern, err := recurrentMoESchemaObjectPattern(child, depth+1)
		if err != nil {
			return "", err
		}
		segment := recurrentMoEQuoteJSONString(key) + ":" + childPattern
		if i > 0 {
			segment = "," + segment
		}
		if b.Len()+len(segment)+3 > maxRecurrentMoEPatternBytes {
			return "", fmt.Errorf("eosruntime: generated pattern exceeds %d bytes", maxRecurrentMoEPatternBytes)
		}
		b.WriteString(segment)
	}
	b.WriteString("[}]")
	if b.Len() > maxRecurrentMoEPatternBytes {
		return "", fmt.Errorf("eosruntime: generated pattern exceeds %d bytes", maxRecurrentMoEPatternBytes)
	}
	return b.String(), nil
}

func recurrentMoEArrayPattern(schema map[string]any, depth int) (string, error) {
	rawItems, present := schema["items"]
	if !present {
		return "", fmt.Errorf("eosruntime: array schema missing items")
	}
	items, ok := rawItems.(map[string]any)
	if !ok {
		return "", fmt.Errorf("eosruntime: array items must be a schema object")
	}
	itemPattern, err := recurrentMoESchemaObjectPattern(items, depth+1)
	if err != nil {
		return "", err
	}
	const overhead = len(`\[(?:(?:,)*)?\]`)
	if len(itemPattern)*2+overhead > maxRecurrentMoEPatternBytes {
		return "", fmt.Errorf("eosruntime: generated pattern exceeds %d bytes", maxRecurrentMoEPatternBytes)
	}
	return `\[(?:` + itemPattern + `(?:,` + itemPattern + `)*)?\]`, nil
}

func recurrentMoEStringPattern(schema map[string]any) (string, error) {
	rawEnum, present := schema["enum"]
	if !present {
		return recurrentMoEJSONStringPattern, nil
	}
	values, err := recurrentMoEStringList(rawEnum)
	if err != nil {
		return "", err
	}
	if len(values) == 0 {
		return "", fmt.Errorf("eosruntime: string enum must not be empty")
	}
	sort.Strings(values)
	for i := 1; i < len(values); i++ {
		if values[i] == values[i-1] {
			return "", fmt.Errorf("eosruntime: duplicate string enum value %q", values[i])
		}
	}
	parts := make([]string, 0, len(values))
	size := 0
	for _, value := range values {
		part := recurrentMoEQuoteJSONString(value)
		size += len(part)
		if size+len(parts)+4 > maxRecurrentMoEPatternBytes {
			return "", fmt.Errorf("eosruntime: generated pattern exceeds %d bytes", maxRecurrentMoEPatternBytes)
		}
		parts = append(parts, part)
	}
	if len(parts) == 1 {
		return parts[0], nil
	}
	return `(?:` + strings.Join(parts, "|") + `)`, nil
}

func recurrentMoECheckAllowedKeys(schema map[string]any, allowed ...string) error {
	for key := range schema {
		if !slices.Contains(allowed, key) {
			return fmt.Errorf("unsupported schema constraint %q", key)
		}
	}
	return nil
}

func recurrentMoECheckDescription(schema map[string]any) error {
	raw, present := schema["description"]
	if !present {
		return nil
	}
	if _, ok := raw.(string); !ok {
		return fmt.Errorf("eosruntime: schema description must be a string")
	}
	return nil
}

func recurrentMoEStringList(raw any) ([]string, error) {
	arr, ok := raw.([]any)
	if !ok {
		return nil, fmt.Errorf("eosruntime: schema field must be an array")
	}
	out := make([]string, 0, len(arr))
	for _, item := range arr {
		value, ok := item.(string)
		if !ok {
			return nil, fmt.Errorf("eosruntime: schema array entries must be strings")
		}
		out = append(out, value)
	}
	return out, nil
}

func recurrentMoEQuoteJSONString(s string) string {
	data, _ := json.Marshal(s)
	return regexp.QuoteMeta(string(data))
}
