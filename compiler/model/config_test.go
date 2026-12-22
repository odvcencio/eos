package model

import (
	"math"
	"reflect"
	"strings"
	"testing"

	"m31labs.dev/eos/syntax"
)

// configDecl parses the fields of one config declaration.
func configDecl(t *testing.T, fields string) *syntax.ConfigDecl {
	t.Helper()
	file, diags := syntax.Parse("test.eos", []byte("config cfg {\n"+fields+"\n}\n"))
	if len(diags) != 0 {
		t.Fatalf("parse %q: %v", fields, diags)
	}
	return file.Decls[0].(*syntax.ConfigDecl)
}

func intValue(v int64) Value     { return Value{Kind: Int, Int: v} }
func floatValue(v float64) Value { return Value{Kind: Float, Float: v} }
func boolValue(v bool) Value     { return Value{Kind: Bool, Bool: v} }
func stringValue(v string) Value { return Value{Kind: String, Str: v} }
func listValue(v ...Value) Value { return Value{Kind: List, List: v} }
func patternValue(text string, names ...string) Value {
	v := Value{Kind: Pattern, Str: text, List: []Value{}}
	for _, name := range names {
		v.List = append(v.List, stringValue(name))
	}
	return v
}

func TestBindConfig(t *testing.T) {
	const kinds = `kinds: pattern { M, E, A = "*" } = "pattern"`
	inf := math.Inf(1)
	for _, tc := range []struct {
		name  string
		field string
		json  string
		want  Value
	}{
		{"int", `x: int = "k"`, `{"k": 52}`, intValue(52)},
		{"large int stays exact", `x: int = "k"`, `{"k": 9007199254740993}`, intValue(9007199254740993)},
		{"negative int", `x: int = "k"`, `{"k": -3}`, intValue(-3)},
		{"float", `x: float = "k"`, `{"k": 1e-5}`, floatValue(1e-5)},
		{"float from integer", `x: float = "k"`, `{"k": 2}`, floatValue(2)},
		{"bool", `x: bool = "k"`, `{"k": true}`, boolValue(true)},
		{"string", `x: string = "k"`, `{"k": "silu"}`, stringValue("silu")},
		{"nested key", `x: float = "rope_parameters.rope_theta"`, `{"rope_parameters": {"rope_theta": 10000}}`, floatValue(10000)},
		{"missing nested parent with default", `x: int = "a.b.c" default 4`, `{}`, intValue(4)},
		{"missing with default", `x: int = "k" default 7`, `{}`, intValue(7)},
		{"present beats default", `x: int = "k" default 7`, `{"k": 8}`, intValue(8)},
		{"null takes default", `x: int = "k" default 7`, `{"k": null}`, intValue(7)},
		{"negative default", `x: float = "k" default -1e-3`, `{}`, floatValue(-1e-3)},
		{"float default from integer", `x: float = "k" default 2`, `{}`, floatValue(2)},
		{"inf default", `x: float = "k" default inf`, `{}`, floatValue(inf)},
		{"negative inf default", `x: float = "k" default -inf`, `{}`, floatValue(-inf)},
		{"bool default", `x: bool = "k" default false`, `{}`, boolValue(false)},
		{"string default", `x: string = "k" default "relu2"`, `{}`, stringValue("relu2")},
		{"float list", `x: float[2] = "k"`, `{"k": [0, 0.5]}`, listValue(floatValue(0), floatValue(0.5))},
		{"int list", `x: int[3] = "k"`, `{"k": [1, 2, 3]}`, listValue(intValue(1), intValue(2), intValue(3))},
		{"list default", `x: float[2] = "k" default [0, inf]`, `{}`, listValue(floatValue(0), floatValue(inf))},
		{"inf string in list", `x: float[2] = "k"`, `{"k": [0, "inf"]}`, listValue(floatValue(0), floatValue(inf))},
		{"Infinity string in list", `x: float[2] = "k"`, `{"k": [0, "Infinity"]}`, listValue(floatValue(0), floatValue(inf))},
		{"+inf string in list", `x: float[2] = "k"`, `{"k": [0, "+inf"]}`, listValue(floatValue(0), floatValue(inf))},
		// ParseConfigJSON reads a null bound as zero.
		{"null in float list", `x: float[2] = "k" default [0, inf]`, `{"k": [null, null]}`, listValue(floatValue(0), floatValue(0))},
		{"null parent takes default", `x: int = "a.b.c" default 4`, `{"a": null}`, intValue(4)},
		{"null inner parent takes default", `x: int = "a.b.c" default 4`, `{"a": {"b": null}}`, intValue(4)},
		{"pattern", kinds, `{"pattern": "ME*"}`, patternValue("ME*", "M", "E", "A")},
		{"pattern default", kinds + ` default "*M"`, `{}`, patternValue("*M", "A", "M")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			decl := configDecl(t, tc.field)
			got, diags := BindConfig(decl, []byte(tc.json))
			if len(diags) != 0 {
				t.Fatalf("diagnostics: %v", diags)
			}
			want := map[string]Value{decl.Fields[0].Name: tc.want}
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("got %#v, want %#v", got, want)
			}
		})
	}
}

func TestBindConfigErrors(t *testing.T) {
	const kinds = `x: pattern { M, E, A = "*" } = "k"`
	for _, tc := range []struct {
		name  string
		field string
		json  string
		want  string // part of the message
	}{
		{"missing required", `x: int = "k"`, `{}`, "missing"},
		{"null required", `x: int = "k"`, `{"k": null}`, "missing"},
		{"int from string", `x: int = "k"`, `{"k": "3"}`, "integer"},
		{"int from fraction", `x: int = "k"`, `{"k": 1.5}`, "integer"},
		{"int overflow", `x: int = "k"`, `{"k": 9223372036854775808}`, "range"},
		{"float from bool", `x: float = "k"`, `{"k": true}`, "number"},
		{"float overflow", `x: float = "k"`, `{"k": 1e400}`, "range"},
		{"inf string outside a list", `x: float = "k"`, `{"k": "inf"}`, "number"},
		{"other string in float list", `x: float[2] = "k"`, `{"k": [0, "-inf"]}`, "element 1"},
		{"null in int list", `x: int[2] = "k"`, `{"k": [0, null]}`, "element 1"},
		{"list length", `x: float[2] = "k"`, `{"k": [0]}`, "2 elements"},
		{"list from scalar", `x: float[2] = "k"`, `{"k": 0}`, "list"},
		{"bool from int", `x: bool = "k"`, `{"k": 1}`, "true or false"},
		{"string from int", `x: string = "k"`, `{"k": 1}`, "string"},
		{"unknown pattern letter", kinds, `{"k": "ME-"}`, `"-" at position 2`},
		{"pattern from int", kinds, `{"k": 1}`, "string"},
		{"parent not an object", `x: int = "a.b" default 1`, `{"a": 3}`, `"a" is not an object`},
		{"parent null without default", `x: int = "a.b"`, `{"a": null}`, "missing"},
		{"empty pattern", kinds, `{"k": ""}`, "empty pattern"},
		{"empty pattern default", kinds + ` default ""`, `{"k": "M"}`, "default: empty pattern"},
		{"wrong default type", `x: int = "k" default 1.5`, `{}`, "default"},
		{"wrong default type with value present", `x: bool = "k" default 1`, `{"k": true}`, "default"},
		{"wrong default length", `x: float[2] = "k" default [1]`, `{}`, "default"},
		{"wrong default letter", kinds + ` default "Q"`, `{}`, "default"},
		{"inf default for int", `x: int = "k" default inf`, `{}`, "default"},
		{"unknown type", `x: f32 = "k"`, `{"k": 1}`, `unsupported type "f32"`},
		{"symbolic list length", `x: int[n] = "k"`, `{"k": [1]}`, "unsupported"},
		{"two dimensions", `x: int[1, 1] = "k"`, `{"k": [1]}`, "unsupported"},
		{"long pattern letter", `x: pattern { M = "MM" } = "k"`, `{"k": "M"}`, "one character"},
		{"repeated pattern letter", `x: pattern { M, E = "M" } = "k"`, `{"k": "M"}`, "repeats"},
		{"repeated pattern name", `x: pattern { M, M = "E" } = "k"`, `{"k": "M"}`, "repeats"},
		{"malformed JSON", `x: int = "k" default 1`, `{"k": `, "JSON"},
		{"trailing data", `x: int = "k" default 1`, `{} {}`, "JSON"},
		{"trailing bracket", `x: int = "k" default 1`, `{}]`, "JSON"},
		{"top level array", `x: int = "k" default 1`, `[1]`, "object"},
		{"empty input", `x: int = "k" default 1`, ``, "JSON"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			decl := configDecl(t, tc.field)
			got, diags := BindConfig(decl, []byte(tc.json))
			if len(diags) != 1 {
				t.Fatalf("diagnostics = %v, want one", diags)
			}
			checkDiagnostic(t, diags[0], decl.Fields[0], tc.want)
			if _, ok := got["x"]; ok {
				t.Fatalf("failed field has a value: %#v", got["x"])
			}
		})
	}
}

func checkDiagnostic(t *testing.T, d syntax.Diagnostic, f syntax.ConfigField, want string) {
	t.Helper()
	for _, part := range []string{`field "` + f.Name + `"`, `key "` + f.Key + `"`, want} {
		if !strings.Contains(d.Message, part) {
			t.Errorf("message %q does not contain %q", d.Message, part)
		}
	}
	if d.Severity != syntax.SeverityError || d.Span != f.Span || d.Span.Line == 0 {
		t.Errorf("severity %q span %#v, want error at %#v", d.Severity, d.Span, f.Span)
	}
}

func TestBindConfigReportsEveryField(t *testing.T) {
	decl := configDecl(t, `
    a: int = "ka"
    b: int = "kb"
    c: int = "kc"`)
	got, diags := BindConfig(decl, []byte(`{"kb": 2, "kc": false}`))
	if len(diags) != 2 {
		t.Fatalf("diagnostics = %v, want two", diags)
	}
	checkDiagnostic(t, diags[0], decl.Fields[0], "missing")
	checkDiagnostic(t, diags[1], decl.Fields[2], "integer")
	if !reflect.DeepEqual(got, map[string]Value{"b": intValue(2)}) {
		t.Fatalf("values = %#v", got)
	}

	_, diags = BindConfig(decl, []byte(`nonsense`))
	if len(diags) != 3 {
		t.Fatalf("diagnostics for malformed JSON = %v, want one per field", diags)
	}
}

func TestBindConfigRepeatedField(t *testing.T) {
	decl := configDecl(t, `
    a: int = "ka"
    a: int = "kb"`)
	_, diags := BindConfig(decl, []byte(`{"ka": 1, "kb": 2}`))
	if len(diags) != 1 {
		t.Fatalf("diagnostics = %v, want one", diags)
	}
	checkDiagnostic(t, diags[0], decl.Fields[1], "declared twice")
}
