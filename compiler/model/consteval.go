package model

// Compile-time values and the operations on them. lower.go walks expressions;
// this file says what each operation on known values means.

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"m31labs.dev/eos/ir/graph"
)

type valueKind uint8

const (
	kindInt    valueKind = iota + 1
	kindFloat            // float64 until it enters the graph, so it rounds once
	kindBool             // never a number
	kindString           //
	kindLetter           // one letter of a pattern, by name
	kindList             // compile-time list
	kindTensor           // a graph node; known only at run time
)

// value is the result of an expression.
type value struct {
	kind    valueKind
	i       int64
	f       float64
	b       bool
	s       string   // a string, or a letter's name
	letters []string // the letters of the pattern a letter came from; nil for a bare name
	list    []value
	read    []bool // for a config pattern: which letters have been read
	node    graph.NodeID
}

func (v value) number() bool { return v.kind == kindInt || v.kind == kindFloat }

func (v value) float() float64 {
	if v.kind == kindInt {
		return float64(v.i)
	}
	return v.f
}

// describe names a compile-time value in an error message.
func (v value) describe() string {
	switch v.kind {
	case kindInt:
		return fmt.Sprintf("the integer %d", v.i)
	case kindFloat:
		return fmt.Sprintf("the number %g", v.f)
	case kindBool:
		return fmt.Sprintf("a boolean (%t)", v.b)
	case kindString:
		return fmt.Sprintf("the string %q", v.s)
	case kindLetter:
		return fmt.Sprintf("the pattern letter %s", v.s)
	case kindList:
		return fmt.Sprintf("a list of %d values", len(v.list))
	}
	return "a tensor"
}

// numberValue reads a numeric literal. Text without a point or an exponent is
// an integer.
func numberValue(text string) (value, error) {
	digits := strings.TrimLeft(text, "-")
	negative := (len(text)-len(digits))%2 == 1
	if negative {
		digits = "-" + digits
	}
	if !strings.ContainsAny(digits, ".eE") && !strings.HasSuffix(digits, "inf") {
		i, err := strconv.ParseInt(digits, 10, 64)
		if err != nil {
			return value{}, fmt.Errorf("integer %s is not a 64-bit integer", text)
		}
		return value{kind: kindInt, i: i}, nil
	}
	f, err := strconv.ParseFloat(digits, 64)
	if err != nil {
		return value{}, fmt.Errorf("number %s is out of range", text)
	}
	return value{kind: kindFloat, f: f}, nil
}

// configValue converts a bound config value. letters names the letters of the
// field's pattern type, if it has one.
func configValue(v Value, letters []string) value {
	switch v.Kind {
	case Int:
		return value{kind: kindInt, i: v.Int}
	case Float:
		return value{kind: kindFloat, f: v.Float}
	case Bool:
		return value{kind: kindBool, b: v.Bool}
	case String:
		return value{kind: kindString, s: v.Str}
	}
	out := value{kind: kindList, list: make([]value, len(v.List))}
	for i, elem := range v.List {
		if v.Kind == Pattern {
			out.list[i] = value{kind: kindLetter, s: elem.Str, letters: letters}
		} else {
			out.list[i] = configValue(elem, nil)
		}
	}
	return out
}

var errOverflow = errors.New("integer arithmetic overflows 64 bits")

func negate(v value) (value, error) {
	switch {
	case v.kind == kindInt && v.i != math.MinInt64:
		v.i = -v.i
	case v.kind == kindInt:
		return value{}, errOverflow
	case v.kind == kindFloat:
		v.f = -v.f
	default:
		return value{}, fmt.Errorf("cannot negate %s", v.describe())
	}
	return v, nil
}

func isComparisonOp(op string) bool {
	switch op {
	case "==", "!=", "<", "<=", ">", ">=":
		return true
	}
	return false
}

// constBinary applies + - * / or a comparison to two compile-time values. An
// integer meeting a float becomes a float. Integer division must be exact.
func constBinary(op string, x, y value) (value, error) {
	if x.number() && y.number() {
		if isComparisonOp(op) {
			return value{kind: kindBool, b: compareNumbers(op, x, y)}, nil
		}
		if x.kind == kindInt && y.kind == kindInt {
			return intArithmetic(op, x.i, y.i)
		}
		return floatArithmetic(op, x.float(), y.float())
	}
	if x.kind == y.kind && (op == "==" || op == "!=") {
		var equal bool
		switch x.kind {
		case kindBool:
			equal = x.b == y.b
		case kindString:
			equal = x.s == y.s
		case kindLetter:
			// A bare letter must belong to the other side's pattern.
			for _, pair := range [2][2]value{{x, y}, {y, x}} {
				if set := pair[0].letters; set != nil && !slices.Contains(set, pair[1].s) {
					return value{}, fmt.Errorf("%s is not a letter of the pattern { %s }", pair[1].s, strings.Join(set, ", "))
				}
			}
			equal = x.s == y.s
		default:
			return value{}, fmt.Errorf("cannot compare %s with %s", x.describe(), y.describe())
		}
		return value{kind: kindBool, b: equal == (op == "==")}, nil
	}
	return value{}, fmt.Errorf("%q does not apply to %s and %s", op, x.describe(), y.describe())
}

// floatArithmetic rejects the results that would put a wrong number into the
// graph without a word. "inf" written in the source stays legal.
func floatArithmetic(op string, a, b float64) (value, error) {
	var out float64
	switch op {
	case "+":
		out = a + b
	case "-":
		out = a - b
	case "*":
		out = a * b
	case "/":
		if b == 0 {
			return value{}, fmt.Errorf("%g / %g is a division by zero", a, b)
		}
		out = a / b
	default:
		return value{}, fmt.Errorf("unsupported operator %q", op)
	}
	switch {
	case math.IsNaN(out):
		return value{}, fmt.Errorf("%g %s %g is not a number", a, op, b)
	case math.IsInf(out, 0) && !math.IsInf(a, 0) && !math.IsInf(b, 0):
		return value{}, fmt.Errorf("%g %s %g overflows", a, op, b)
	}
	return value{kind: kindFloat, f: out}, nil
}

func compareNumbers(op string, x, y value) bool {
	// Two integers compare exactly; float64 cannot hold them all.
	if x.kind == kindInt && y.kind == kindInt {
		return ordered(op, x.i, y.i)
	}
	return ordered(op, x.float(), y.float())
}

func ordered[T int64 | float64](op string, a, b T) bool {
	switch op {
	case "==":
		return a == b
	case "!=":
		return a != b
	case "<":
		return a < b
	case "<=":
		return a <= b
	case ">":
		return a > b
	}
	return a >= b
}

func intArithmetic(op string, a, b int64) (value, error) {
	var out int64
	switch op {
	case "+":
		out = a + b
		if (out > a) != (b > 0) {
			return value{}, errOverflow
		}
	case "-":
		out = a - b
		if (out < a) != (b > 0) {
			return value{}, errOverflow
		}
	case "*":
		out = a * b
		if a != 0 && (out/a != b || (a == -1 && b == math.MinInt64)) {
			return value{}, errOverflow
		}
	case "/":
		switch {
		case b == 0:
			return value{}, fmt.Errorf("%d / 0 is a division by zero", a)
		case a == math.MinInt64 && b == -1:
			return value{}, errOverflow
		case a%b != 0:
			return value{}, fmt.Errorf("%d / %d is not exact; integer division must leave no remainder", a, b)
		}
		out = a / b
	default:
		return value{}, fmt.Errorf("unsupported operator %q", op)
	}
	return value{kind: kindInt, i: out}, nil
}

// minMax is "min" or "max" of two numbers.
func minMax(name string, x, y value) (value, error) {
	if !x.number() || !y.number() {
		return value{}, fmt.Errorf("%s needs two compile-time numbers, got %s and %s", name, x.describe(), y.describe())
	}
	if x.kind == kindInt && y.kind == kindInt {
		if name == "min" {
			return value{kind: kindInt, i: min(x.i, y.i)}, nil
		}
		return value{kind: kindInt, i: max(x.i, y.i)}, nil
	}
	if name == "min" {
		return value{kind: kindFloat, f: min(x.float(), y.float())}, nil
	}
	return value{kind: kindFloat, f: max(x.float(), y.float())}, nil
}

// squareRoot works in float64 and leaves the rounding to toFloat32.
func squareRoot(x value) (value, error) {
	if !x.number() || x.float() < 0 {
		return value{}, fmt.Errorf("sqrt needs a compile-time number of at least 0, got %s", x.describe())
	}
	return value{kind: kindFloat, f: math.Sqrt(x.float())}, nil
}

// toFloat32 is how a compile-time number enters a float tensor.
func toFloat32(v value) (float32, error) {
	switch v.kind {
	case kindFloat:
		f := float32(v.f)
		if math.IsInf(float64(f), 0) && !math.IsInf(v.f, 0) {
			return 0, fmt.Errorf("%g is out of the f32 range", v.f)
		}
		return f, nil
	case kindInt:
		f := float32(v.i)
		if f >= math.MaxInt64 || int64(f) != v.i {
			return 0, fmt.Errorf("the integer %d has no exact f32 value", v.i)
		}
		return f, nil
	}
	return 0, fmt.Errorf("want a number, got %s", v.describe())
}
