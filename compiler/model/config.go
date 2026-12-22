// Package model compiles Eos model source into a typed graph.
package model

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
	"unicode/utf8"

	"m31labs.dev/eos/syntax"
)

// Kind is the type of a config value.
type Kind int

// The kinds of config values.
const (
	Int Kind = iota
	Float
	Bool
	String
	Pattern
	List
)

// Value is a typed config value. Kind says which of the other fields is set.
//
// A Pattern sets Str to the config string and List to one String value per
// character of it: the name that the pattern type gives that letter.
type Value struct {
	Kind  Kind
	Int   int64
	Float float64
	Bool  bool
	Str   string
	List  []Value
}

// BindConfig reads the fields of decl from raw, a model's JSON config, and
// returns them by field name.
//
// A key that is absent or null takes the field's default; without a default it
// is an error. A float list also accepts "inf", "Infinity" and "+inf" for
// positive infinity, and reads null as zero, as nemotronh.ParseConfigJSON does.
// Every field with an error gets a diagnostic and is left out of the result.
func BindConfig(decl *syntax.ConfigDecl, raw []byte) (map[string]Value, []syntax.Diagnostic) {
	root, rootErr := decodeObject(raw)
	values := make(map[string]Value, len(decl.Fields))
	declared := make(map[string]bool, len(decl.Fields))
	var diags []syntax.Diagnostic
	for _, field := range decl.Fields {
		report := func(err error) {
			diags = append(diags, syntax.Diagnostic{
				Severity: syntax.SeverityError,
				Message:  fmt.Sprintf("config field %q (JSON key %q): %v", field.Name, field.Key, err),
				Span:     field.Span,
			})
		}
		switch {
		case declared[field.Name]:
			report(errors.New("field is declared twice"))
		case rootErr != nil:
			report(rootErr)
		default:
			value, errs := bindField(field, root)
			for _, err := range errs {
				report(err)
			}
			if len(errs) == 0 {
				values[field.Name] = value
			}
		}
		declared[field.Name] = true
	}
	return values, diags
}

// decodeObject decodes one JSON object and keeps numbers as their source text.
func decodeObject(raw []byte) (map[string]any, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var value any
	if err := dec.Decode(&value); err != nil {
		return nil, fmt.Errorf("malformed JSON config: %w", err)
	}
	if _, err := dec.Token(); err != io.EOF {
		return nil, errors.New("malformed JSON config: data after the top-level value")
	}
	object, ok := value.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("JSON config is %s, not an object", describe(value))
	}
	return object, nil
}

// bindField returns the value of one field. The default is checked even when
// the config supplies the key, so a bad default never depends on the config.
func bindField(field syntax.ConfigField, root map[string]any) (Value, []error) {
	if err := checkType(field); err != nil {
		return Value{}, []error{err}
	}
	var errs []error
	var fallback Value
	if field.Default != nil {
		literal, err := literalValue(field.Default)
		if err == nil {
			fallback, err = convert(field, literal)
		}
		if err != nil {
			errs = append(errs, fmt.Errorf("default: %w", err))
		}
	}
	found, err := lookup(root, field.Key)
	switch {
	case err != nil:
		errs = append(errs, err)
	case found != nil:
		value, err := convert(field, found)
		if err != nil {
			errs = append(errs, err)
		}
		return value, errs
	case field.Default == nil:
		errs = append(errs, errors.New("key is missing and the field has no default"))
	}
	return fallback, errs
}

// lookup follows a dotted key through nested objects. It returns nil for a key
// that is absent or null.
func lookup(object map[string]any, key string) (any, error) {
	parts := strings.Split(key, ".")
	for i, part := range parts[:len(parts)-1] {
		child := object[part]
		if child == nil {
			return nil, nil
		}
		next, ok := child.(map[string]any)
		if !ok {
			return nil, fmt.Errorf("%q is not an object", strings.Join(parts[:i+1], "."))
		}
		object = next
	}
	return object[parts[len(parts)-1]], nil
}

// literalValue turns a default into the form the JSON decoder produces, so
// that both go through convert.
func literalValue(e syntax.Expr) (any, error) {
	switch e := e.(type) {
	case *syntax.NumberExpr:
		return json.Number(e.Text), nil
	case *syntax.StringExpr:
		return e.Value, nil
	case *syntax.BoolExpr:
		return e.Value, nil
	case *syntax.ListExpr:
		list := make([]any, len(e.Elems))
		for i, elem := range e.Elems {
			value, err := literalValue(elem)
			if err != nil {
				return nil, err
			}
			list[i] = value
		}
		return list, nil
	}
	return nil, errors.New("not a literal")
}

// checkType rejects declared types that a config value cannot have.
func checkType(field syntax.ConfigField) error {
	if field.Pattern != nil {
		names := map[string]bool{}
		letters := map[string]bool{}
		for _, l := range field.Pattern.Letters {
			if utf8.RuneCountInString(l.Letter) != 1 {
				return fmt.Errorf("pattern letter %q must be one character", l.Letter)
			}
			if names[l.Name] || letters[l.Letter] {
				return fmt.Errorf("pattern repeats the name or letter of %s = %q", l.Name, l.Letter)
			}
			names[l.Name], letters[l.Letter] = true, true
		}
		return nil
	}
	switch field.Type.Name {
	case "int", "float", "bool", "string":
	default:
		return fmt.Errorf("unsupported type %q; want int, float, bool, string or pattern", field.Type.Name)
	}
	if len(field.Type.Shape) == 0 {
		return nil
	}
	if len(field.Type.Shape) == 1 {
		if _, err := strconv.ParseUint(field.Type.Shape[0].Text, 10, 31); err == nil {
			return nil
		}
	}
	return errors.New("unsupported list type; want one constant length, as in float[2]")
}

// convert checks a decoded value against the field's type.
func convert(field syntax.ConfigField, raw any) (Value, error) {
	if field.Pattern != nil {
		return convertPattern(field.Pattern, raw)
	}
	if len(field.Type.Shape) == 0 {
		return convertScalar(field.Type.Name, raw)
	}
	list, ok := raw.([]any)
	if !ok {
		return Value{}, fmt.Errorf("want a list, got %s", describe(raw))
	}
	length, _ := strconv.Atoi(field.Type.Shape[0].Text)
	if len(list) != length {
		return Value{}, fmt.Errorf("want %d elements, got %d", length, len(list))
	}
	out := Value{Kind: List, List: make([]Value, len(list))}
	for i, elem := range list {
		if field.Type.Name == "float" {
			switch elem {
			case nil:
				out.List[i] = Value{Kind: Float}
				continue
			case "inf", "Infinity", "+inf":
				out.List[i] = Value{Kind: Float, Float: math.Inf(1)}
				continue
			}
		}
		value, err := convertScalar(field.Type.Name, elem)
		if err != nil {
			return Value{}, fmt.Errorf("element %d: %w", i, err)
		}
		out.List[i] = value
	}
	return out, nil
}

func convertScalar(typ string, raw any) (Value, error) {
	switch typ {
	case "int":
		if n, ok := raw.(json.Number); ok {
			i, err := strconv.ParseInt(n.String(), 10, 64)
			if errors.Is(err, strconv.ErrRange) {
				return Value{}, fmt.Errorf("integer %s is out of the int64 range", n)
			}
			if err != nil {
				return Value{}, fmt.Errorf("want an integer, got %s", n)
			}
			return Value{Kind: Int, Int: i}, nil
		}
		return Value{}, fmt.Errorf("want an integer, got %s", describe(raw))
	case "float":
		if n, ok := raw.(json.Number); ok {
			// ParseFloat also reads the "inf" and "-inf" of a default.
			f, err := strconv.ParseFloat(n.String(), 64)
			if errors.Is(err, strconv.ErrRange) {
				return Value{}, fmt.Errorf("number %s is out of the float64 range", n)
			}
			if err != nil {
				return Value{}, fmt.Errorf("want a number, got %s", n)
			}
			return Value{Kind: Float, Float: f}, nil
		}
		return Value{}, fmt.Errorf("want a number, got %s", describe(raw))
	case "bool":
		if b, ok := raw.(bool); ok {
			return Value{Kind: Bool, Bool: b}, nil
		}
		return Value{}, fmt.Errorf("want true or false, got %s", describe(raw))
	default: // "string"; checkType rejects every other name
		if s, ok := raw.(string); ok {
			return Value{Kind: String, Str: s}, nil
		}
		return Value{}, fmt.Errorf("want a string, got %s", describe(raw))
	}
}

func convertPattern(pattern *syntax.PatternType, raw any) (Value, error) {
	text, ok := raw.(string)
	if !ok {
		return Value{}, fmt.Errorf("want a string, got %s", describe(raw))
	}
	if text == "" {
		return Value{}, errors.New("empty pattern string")
	}
	names := make(map[string]string, len(pattern.Letters))
	for _, l := range pattern.Letters {
		names[l.Letter] = l.Name
	}
	out := Value{Kind: Pattern, Str: text, List: []Value{}}
	for _, r := range text {
		name, ok := names[string(r)]
		if !ok {
			return Value{}, fmt.Errorf("unknown pattern letter %q at position %d", string(r), len(out.List))
		}
		out.List = append(out.List, Value{Kind: String, Str: name})
	}
	return out, nil
}

// describe names a decoded JSON value in an error message.
func describe(raw any) string {
	switch raw := raw.(type) {
	case nil:
		return "null"
	case bool:
		return fmt.Sprintf("the boolean %t", raw)
	case json.Number:
		return "the number " + raw.String()
	case string:
		return fmt.Sprintf("the string %q", raw)
	case []any:
		return "a list"
	default:
		return "an object"
	}
}
