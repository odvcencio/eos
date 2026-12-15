package eosruntime

import (
	"encoding/json"
	"math"
	"strings"
	"testing"
)

func TestRecurrentMoEGrammarRollback(t *testing.T) {
	g, err := newRecurrentMoEGrammar(`(héllo€|héros)[0-9]{2}`)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		text                    string
		commit, valid, complete bool
	}{
		{"\xe2", true, false, false},
		{"h\xc3", true, true, false},
		{"x", true, false, false},
		{"\xa9ros12", false, true, true},
		{"\xa9llo\xe2\x82", true, true, false},
		{"\xac\xff", true, false, false},
		{"\xac1", true, true, false},
		{"23", true, false, false},
		{"2", true, true, true},
		{"\xe2", false, false, false},
	} {
		ok, done := g.advance(tc.text, tc.commit)
		if ok != tc.valid || done != tc.complete {
			t.Fatalf("piece %q got (%v,%v)", tc.text, ok, done)
		}
	}
}

func TestRecurrentMoESchemaEscapesAndNestedArrays(t *testing.T) {
	pattern, err := recurrentMoESchemaPattern(json.RawMessage(`{
 "type":"object","properties":{
 "z":{"type":"string"},
 "b":{"type":"object","properties":{"id":{"type":"string","enum":["x","y\"z","[.*]"]}},"required":["id"],"additionalProperties":false},
 "a":{"type":"array","items":{"type":"integer"}}
 },"required":["z","a","b"],"additionalProperties":false}`))
	if err != nil {
		t.Fatal(err)
	}
	g, err := newRecurrentMoEGrammar(pattern)
	if err != nil {
		t.Fatal(err)
	}
	for _, text := range []string{
		`{"a":[0,3,-2],"b":{"id":"y\"z"},"z":"🦋\n\uD834\uDD1E"}`,
		`{"a":[],"b":{"id":"[.*]"},"z":"\\\""}`,
	} {
		if ok, done := g.advance(text, false); !ok || !done || !json.Valid([]byte(text)) {
			t.Errorf("unexpected rejection %s", text)
		}
	}
	for _, text := range []string{
		`{"a":[01]`, `{"a":[2,]`, `{"a":[false`, `{"a":[],"b":{"id":"any"}`,
		`{"a":[],"b":{"id":"x"},"z":"\uD800"}`, `{"a":[],"b":{"id":"x"},"z":"\p"}`,
	} {
		if ok, _ := g.advance(text, false); ok {
			t.Errorf("accepted impossible prefix %s", text)
		}
	}
}

func TestRecurrentMoESchemaLimits(t *testing.T) {
	for _, schema := range []string{
		`{"type":"array","items":{"type":"integer"}}`,
		`{"type":"object","type":"object","properties":{},"required":[],"additionalProperties":false}`,
		`{"type":"object","properties":{},"required":null,"additionalProperties":false}`,
		`{"type":"object","properties":{"x":{"type":"integer","minimum":1}},"required":["x"],"additionalProperties":false}`,
		`{"type":"object","properties":{"x":` + strings.Repeat(`{"type":"array","items":`, 24) + `{"type":"string"}` + strings.Repeat("}", 24) + `},"required":["x"],"additionalProperties":false}`,
	} {
		if _, err := recurrentMoESchemaPattern(json.RawMessage(schema)); err == nil {
			t.Errorf("accepted %s", schema)
		}
	}
}

func TestRecurrentMoEGrammarPick(t *testing.T) {
	tok := &HFBPETokenizer{idToToken: map[int32]string{0: "z", 1: "a", 2: "b", 3: "c", 4: "b"}}
	g, err := newRecurrentMoEGrammar(`[ab]c`)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := g.pick([]float32{0, 1, float32(math.NaN())}, tok, 4, nil); err == nil {
		t.Fatal("accepted nonfinite logits")
	}
	if id, err := g.pick([]float32{11, 7, 7, 1, 10}, tok, 4, nil); err != nil || id != 1 || g.complete {
		t.Fatalf("masked tie got %d, %v", id, err)
	}
	if _, err := g.pick([]float32{0, 0, 0, 1, 0}, tok, 4, []int32{3}); err == nil {
		t.Fatal("accepted stop")
	}
	if id, err := g.pick([]float32{0, 0, 0, 1, 0}, tok, 4, nil); err != nil || id != 3 || !g.complete {
		t.Fatalf("completion got %d, %v", id, err)
	}
}
