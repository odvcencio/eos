package model

import (
	"math"
	"strings"
	"testing"
)

func intv(i int64) value     { return value{kind: kindInt, i: i} }
func floatv(f float64) value { return value{kind: kindFloat, f: f} }
func boolv(b bool) value     { return value{kind: kindBool, b: b} }

func TestConstNumbers(t *testing.T) {
	for text, want := range map[string]value{
		"7": intv(7), "-5": intv(-5), "--5": intv(5), "0.5": floatv(0.5), "1e-5": floatv(1e-5),
		"1.5e3": floatv(1500), "inf": floatv(math.Inf(1)), "-inf": floatv(math.Inf(-1)),
	} {
		got, err := numberValue(text)
		if err != nil || got.kind != want.kind || got.i != want.i || got.f != want.f {
			t.Errorf("numberValue(%q) = %+v, %v; want %+v", text, got, err, want)
		}
	}
	for _, text := range []string{"99999999999999999999", "1e999", "x"} {
		if _, err := numberValue(text); err == nil {
			t.Errorf("numberValue(%q) succeeded", text)
		}
	}
}

func TestConstArithmetic(t *testing.T) {
	for _, c := range []struct {
		op      string
		x, y    value
		want    value
		wantErr string
	}{
		{op: "+", x: intv(2), y: intv(3), want: intv(5)},
		{op: "-", x: intv(2), y: intv(3), want: intv(-1)},
		{op: "*", x: intv(4), y: intv(3), want: intv(12)},
		{op: "/", x: intv(12), y: intv(3), want: intv(4)},
		{op: "/", x: intv(7), y: intv(2), wantErr: "7 / 2 is not exact"},
		{op: "/", x: intv(7), y: intv(0), wantErr: "division by zero"},
		{op: "/", x: intv(math.MinInt64), y: intv(-1), wantErr: "overflows"},
		{op: "+", x: intv(math.MaxInt64), y: intv(1), wantErr: "overflows"},
		{op: "-", x: intv(math.MinInt64), y: intv(1), wantErr: "overflows"},
		{op: "*", x: intv(math.MaxInt64), y: intv(2), wantErr: "overflows"},
		{op: "*", x: intv(-1), y: intv(math.MinInt64), wantErr: "overflows"},
		{op: "/", x: floatv(7), y: intv(2), want: floatv(3.5)},
		{op: "+", x: intv(1), y: floatv(0.5), want: floatv(1.5)},
		{op: "==", x: intv(1), y: floatv(1), want: boolv(true)},
		{op: "!=", x: intv(1), y: intv(1), want: boolv(false)},
		{op: "<", x: intv(1), y: intv(2), want: boolv(true)},
		{op: "<=", x: floatv(2), y: intv(2), want: boolv(true)},
		{op: ">", x: floatv(math.Inf(1)), y: intv(2), want: boolv(true)},
		{op: ">=", x: intv(1), y: intv(2), want: boolv(false)},
		{op: "==", x: boolv(true), y: boolv(true), want: boolv(true)},
		{op: "+", x: boolv(true), y: intv(1), wantErr: "a boolean"},
		{op: "==", x: boolv(true), y: intv(1), wantErr: "a boolean"},
		{op: "<", x: boolv(true), y: boolv(false), wantErr: "a boolean"},
		{op: "==", x: value{kind: kindLetter, s: "M", letters: []string{"M", "E"}}, y: value{kind: kindLetter, s: "M"}, want: boolv(true)},
		{op: "==", x: value{kind: kindLetter, s: "M", letters: []string{"M", "E"}}, y: value{kind: kindLetter, s: "A"}, wantErr: "not a letter"},
		{op: "<", x: value{kind: kindLetter, s: "M"}, y: value{kind: kindLetter, s: "E"}, wantErr: "pattern letter"},
	} {
		got, err := constBinary(c.op, c.x, c.y)
		if c.wantErr != "" {
			if err == nil || !strings.Contains(err.Error(), c.wantErr) {
				t.Errorf("%v %s %v: error %v, want %q", c.x, c.op, c.y, err, c.wantErr)
			}
			continue
		}
		if err != nil || got.kind != c.want.kind || got.i != c.want.i || got.f != c.want.f || got.b != c.want.b {
			t.Errorf("%v %s %v = %+v, %v; want %+v", c.x, c.op, c.y, got, err, c.want)
		}
	}
}

func TestConstNegate(t *testing.T) {
	if v, err := negate(intv(3)); err != nil || v.i != -3 {
		t.Errorf("negate(3) = %+v, %v", v, err)
	}
	if v, err := negate(floatv(0)); err != nil || !math.Signbit(v.f) {
		t.Errorf("negate(0.0) = %+v, %v", v, err)
	}
	for _, v := range []value{intv(math.MinInt64), boolv(true)} {
		if _, err := negate(v); err == nil {
			t.Errorf("negate(%+v) succeeded", v)
		}
	}
}

func TestConstMinMaxSqrt(t *testing.T) {
	if v, err := minMax("min", intv(2), intv(5)); err != nil || v.kind != kindInt || v.i != 2 {
		t.Errorf("min = %+v, %v", v, err)
	}
	if v, err := minMax("max", intv(2), floatv(1.5)); err != nil || v.kind != kindFloat || v.f != 2 {
		t.Errorf("max = %+v, %v", v, err)
	}
	if _, err := minMax("max", boolv(true), intv(1)); err == nil {
		t.Error("max of a boolean succeeded")
	}
	// The root stays in float64 until the value enters the graph, so that
	// 1/sqrt(n) rounds once, as the reference attention does.
	root, err := squareRoot(intv(128))
	if err != nil {
		t.Fatal(err)
	}
	scale, err := constBinary("/", floatv(1), root)
	if err != nil {
		t.Fatal(err)
	}
	got, err := toFloat32(scale)
	if want := float32(1.0 / math.Sqrt(128)); err != nil || got != want {
		t.Errorf("1/sqrt(128) = %v, %v; want %v", got, err, want)
	}
}

func TestConstToFloat32(t *testing.T) {
	if f, err := toFloat32(intv(0)); err != nil || f != 0 {
		t.Errorf("toFloat32(0) = %v, %v", f, err)
	}
	if f, err := toFloat32(floatv(math.Inf(1))); err != nil || !math.IsInf(float64(f), 1) {
		t.Errorf("toFloat32(inf) = %v, %v", f, err)
	}
	for _, v := range []value{boolv(false), floatv(1e300), intv(1<<24 + 1)} {
		if _, err := toFloat32(v); err == nil {
			t.Errorf("toFloat32(%+v) succeeded", v)
		}
	}
}

func TestConstFromConfig(t *testing.T) {
	v := configValue(Value{Kind: Pattern, Str: "ME", List: []Value{{Kind: String, Str: "M"}, {Kind: String, Str: "E"}}}, []string{"M", "E", "A"})
	if v.kind != kindList || len(v.list) != 2 || v.list[1].kind != kindLetter || v.list[1].s != "E" || len(v.list[1].letters) != 3 {
		t.Errorf("pattern = %+v", v)
	}
	v = configValue(Value{Kind: List, List: []Value{{Kind: Float, Float: 2}}}, nil)
	if v.kind != kindList || v.list[0].kind != kindFloat || v.list[0].f != 2 {
		t.Errorf("list = %+v", v)
	}
}
