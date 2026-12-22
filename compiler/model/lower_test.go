package model

import (
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"m31labs.dev/eos/ir/graph"
	"m31labs.dev/eos/runtime/grapheval"
	"m31labs.dev/eos/runtime/nemotronh"
	"m31labs.dev/eos/syntax"
)

// head declares a small model. Its pipeline body starts on line bodyLine.
const head = `config cfg {
    layers: int = "layers" default 3
    kinds: pattern { M, E } = "kinds" default "EMM"
    H: int = "H" default 4
    flag: bool = "flag" default false
    dt: float[2] = "dt" default [0.5, inf]
}
param embed: tensor[8, cfg.H] @weight("embed")
`

// model is head, more declarations, and a pipeline with the given body.
func model(decls, body string) string {
	return head + decls + "\npipeline step(token: i32) -> f32[cfg.H] {\n" + body + "\n}\n"
}

func mustCompile(t *testing.T, src, config string) *graph.Graph {
	t.Helper()
	g, diags := Compile([]byte(src), []byte(config), Options{Context: 8})
	if len(diags) > 0 {
		t.Fatalf("diagnostics:\n%s\n%s", syntax.DebugString(diags), src)
	}
	if err := g.Validate(); err != nil {
		t.Fatal(err)
	}
	return g
}

// wantError requires one diagnostic that contains every part. It returns it.
func wantError(t *testing.T, src string, parts ...string) syntax.Diagnostic {
	t.Helper()
	g, diags := Compile([]byte(src), []byte(`{}`), Options{Context: 8})
	if len(diags) != 1 || g != nil {
		t.Fatalf("want one diagnostic and no graph, got %v:\n%s\n%s", g != nil, syntax.DebugString(diags), src)
	}
	for _, part := range parts {
		if !strings.Contains(diags[0].Message, part) {
			t.Errorf("diagnostic %q lacks %q", diags[0].Message, part)
		}
	}
	if diags[0].Span.Line == 0 || diags[0].Severity != syntax.SeverityError {
		t.Errorf("diagnostic lacks a line or severity: %+v", diags[0])
	}
	return diags[0]
}

// lineOf is the 1-based line of the first line of src that contains text.
func lineOf(t *testing.T, src, text string) int {
	t.Helper()
	at := strings.Index(src, text)
	if at < 0 {
		t.Fatalf("%q is not in the source", text)
	}
	return strings.Count(src[:at], "\n") + 1
}

func paramNames(g *graph.Graph) []string {
	var out []string
	for _, p := range g.Params {
		out = append(out, p.Name)
	}
	return out
}

func count(g *graph.Graph, op graph.Op) int {
	n := 0
	for _, node := range g.Nodes {
		if node.Op == op {
			n++
		}
	}
	return n
}

const layered = `param w[i in 0..cfg.layers if cfg.kinds[i] == M]: tensor[cfg.H] @weight("m.{i}")
param v[i in 0..cfg.layers if cfg.kinds[i] == E]: tensor[cfg.H] @weight("e.{i}")`

const layeredBody = `    var x = gather(embed, token)
    for i in 0..cfg.layers {
        x = match cfg.kinds[i] {
            M => x * w[i]
            E => x + v[i]
        }
    }
    return x`

func TestLowerLoopWithMatchExpandsInLayerOrder(t *testing.T) {
	g := mustCompile(t, model(layered, layeredBody), `{}`)
	var got []string
	for _, n := range g.Nodes {
		if n.Op == graph.OpAdd || n.Op == graph.OpMul {
			p := g.Nodes[n.In[1]]
			got = append(got, fmt.Sprintf("%v %s", n.Op, g.Params[p.Attr.Index].Name))
		}
	}
	// Only the chosen arm is lowered: the other one reads a param that the
	// layer does not have, and would be an error.
	if want := []string{"add e.0", "mul m.1", "mul m.2"}; !slices.Equal(got, want) {
		t.Fatalf("layers = %q, want %q", got, want)
	}
}

func TestLowerFilteredParamNames(t *testing.T) {
	g := mustCompile(t, model(layered, layeredBody), `{"layers": 4, "kinds": "MEEM"}`)
	if got, want := paramNames(g), []string{"embed", "m.0", "m.3", "e.1", "e.2"}; !slices.Equal(got, want) {
		t.Fatalf("params = %q, want %q", got, want)
	}
}

func TestLowerExcludedIndexNamesTheLayer(t *testing.T) {
	src := model(layered, `    var x = gather(embed, token)
    for i in 0..cfg.layers {
        x = x + w[i]
    }
    return x`)
	d := wantError(t, src, "w", "i = 0", "filter")
	if d.Span.Line != lineOf(t, src, "x = x + w[i]") {
		t.Errorf("line = %d", d.Span.Line)
	}
}

func TestLowerErrorNamesLayerAndBlock(t *testing.T) {
	src := model(layered+`
block mix(x: f32[cfg.H], i: int) -> f32[cfg.H] {
    return x + w[i]
}`, `    var x = gather(embed, token)
    for i in 1..cfg.layers {
        x = mix(x, i)
    }
    return mix(x, 0)`)
	wantError(t, src, "block mix", "w", "i = 0")
	wantError(t, model(`block bad(x: f32[cfg.H], i: int) -> f32[cfg.H] {
    return x + reshape(x, [2, 2])
}`, `    var x = gather(embed, token)
    for i in 2..cfg.layers {
        x = bad(x, i)
    }
    return x`), "i = 2", "block bad", "f32[4]", "f32[2, 2]")
}

func TestLowerInexactShapeDivision(t *testing.T) {
	src := model(`param w: tensor[cfg.H / 3] @weight("w")`, `    return w`)
	d := wantError(t, src, "4 / 3 is not exact")
	if d.Span.Line != lineOf(t, src, "param w") {
		t.Errorf("line = %d", d.Span.Line)
	}
}

func TestLowerShapeMismatchShowsBothShapes(t *testing.T) {
	src := model(`param w: tensor[3] @weight("w")`, `    let x = gather(embed, token)
    return x + w`)
	d := wantError(t, src, "f32[4]", "f32[3]")
	if want := lineOf(t, src, "return x + w"); d.Span.Line != want {
		t.Errorf("line = %d, want %d", d.Span.Line, want)
	}
	if strings.HasPrefix(d.Message, fmt.Sprintf("%d:", d.Span.Line)) {
		t.Errorf("message repeats the position: %q", d.Message)
	}
	src = model(`param w: tensor[3] @weight("w")`, `    return w`)
	wantError(t, src, "f32[4]", "f32[3]")
}

// weights supplies given tensors, and zeros for any other name.
type weights map[string][]float32

func (w weights) Load(name string, shape []int) ([]float32, error) {
	if v, ok := w[name]; ok {
		return v, nil
	}
	n := 1
	for _, d := range shape {
		n *= d
	}
	return make([]float32, n), nil
}

func run(t *testing.T, g *graph.Graph, w grapheval.WeightSource, tokens ...int) [][]float32 {
	t.Helper()
	p, err := grapheval.New(g, w)
	if err != nil {
		t.Fatal(err)
	}
	s := p.NewState()
	var out [][]float32
	for _, token := range tokens {
		logits, err := p.Step(s, token)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, logits)
	}
	return out
}

// rows is an embedding whose row 1 is 1 2 3 4 and whose row 2 is all ones.
func rows() weights {
	embed := make([]float32, 32)
	copy(embed[4:], []float32{1, 2, 3, 4, 1, 1, 1, 1})
	return weights{"embed": embed}
}

func TestLowerStateReadBeforeAndAfterWrite(t *testing.T) {
	g := mustCompile(t, head+`state s: cell f32[cfg.H]
pipeline step(token: i32) -> f32[8] {
    let before = s
    s = s + gather(embed, token)
    return concat(before, s, axis = 0)
}`, `{}`)
	got := run(t, g, rows(), 1, 2)
	want := [][]float32{{0, 0, 0, 0, 1, 2, 3, 4}, {1, 2, 3, 4, 2, 3, 4, 5}}
	for i := range want {
		if !slices.Equal(got[i], want[i]) {
			t.Errorf("step %d = %v, want %v", i, got[i], want[i])
		}
	}
	if len(g.Writes) != 1 || count(g, graph.OpState) != 1 {
		t.Errorf("writes = %v, state reads = %d", g.Writes, count(g, graph.OpState))
	}
}

func TestLowerAppendState(t *testing.T) {
	g := mustCompile(t, model(`state h[i in 0..1]: append f16[cfg.H]`, `    h[0] = append(h[0], gather(embed, token))
    return sum(h[0], axis = 0)`), `{}`)
	got := run(t, g, rows(), 1, 2)
	if want := []float32{2, 3, 4, 5}; !slices.Equal(got[1], want) {
		t.Errorf("step 2 = %v, want %v", got[1], want)
	}
	if s := g.States[0]; s.Name != "h[0]" || !s.Append || s.Type.String() != "f16[<=8, 4]" {
		t.Errorf("state = %+v", s)
	}
	src := model(`state h: append f32[cfg.H]`, `    h = append(h, gather(embed, token))
    return sum(h, axis = 0)`)
	_, diags := Compile([]byte(src), []byte(`{}`), Options{})
	if len(diags) != 1 || !strings.Contains(diags[0].Message, "Options.Context") {
		t.Errorf("without a context: %s", syntax.DebugString(diags))
	}
}

func TestLowerStateRules(t *testing.T) {
	const states = `state s: cell f32[cfg.H]
state r: cell f16[cfg.H]
state h: append f32[cfg.H]
state k: append f32[cfg.H]`
	for name, c := range map[string]struct {
		body  string
		parts []string
	}{
		"two writes":       {"s = x\n s = x\n return x", []string{"s", "twice"}},
		"f16 cell":         {"r = x\n return r", []string{"r", "f16", "rounded"}},
		"wrong shape":      {"s = reshape(x, [2, 2])\n return x", []string{"s", "f32[4]", "f32[2, 2]"}},
		"scalar":           {"s = 0\n return x", []string{"s", "f32[4]", "f32[]"}},
		"not appended":     {"h = x\n return x", []string{"h", "append("}},
		"self":             {"h = h\n return x", []string{"h", "append("}},
		"other state":      {"h = append(k, x)\n return x", []string{"h", "append(h"}},
		"append to cell":   {"s = append(s, x)\n return x", []string{"append state"}},
		"never stored":     {"let a = append(h, x)\n return x", []string{"h", "assigned"}},
		"appended twice":   {"h = append(h, x)\n let a = append(h, x)\n return x", []string{"h", "already"}},
		"stored elsewhere": {"let a = append(h, x)\n h = a\n s = a\n return x", []string{"s", "append"}},
		"parameter":        {"embed = x\n return x", []string{"embed", "parameter"}},
		"element":          {"var y = x\n y[0] = x\n return x", []string{"y", "element"}},
	} {
		t.Run(name, func(t *testing.T) {
			wantError(t, model(states, "let x = gather(embed, token)\n "+c.body), c.parts...)
		})
	}
	// An f16 state may be written when nothing reads it afterwards.
	mustCompile(t, model(states, "let x = gather(embed, token)\n let a = r\n r = x\n return a"), `{}`)
}

func TestLowerBlocksMayNotRecurse(t *testing.T) {
	wantError(t, model(`block f(x: f32[cfg.H]) -> f32[cfg.H] {
    return g(x)
}
block g(x: f32[cfg.H]) -> f32[cfg.H] {
    return f(x)
}`, `    return f(gather(embed, token))`), "recurs", "f", "g")
	// The same block twice in one expression is not recursion.
	mustCompile(t, model(`block f(x: f32[cfg.H]) -> f32[cfg.H] {
    return x + x
}`, `    return f(f(gather(embed, token)))`), `{}`)
}

func TestLowerRejectsExpressionStatements(t *testing.T) {
	const gate = `param gate[i in 0..cfg.layers]: tensor[cfg.H] @weight("g.{i}")
block f(x: f32[cfg.H], i: int) -> f32[cfg.H] {
    `
	const body = `    return gather(embed, token)`
	// The parser reads gate[i](x) as gate[i] and then a discarded (x).
	src := model(gate+"return gate[i](x)\n}", body)
	if d := wantError(t, src, "discarded"); d.Span.Line != lineOf(t, src, "gate[i](x)") {
		t.Errorf("line = %d", d.Span.Line)
	}
	wantError(t, model(gate+"let a = gate[i](x)\n    return a\n}", body), "discarded")
	wantError(t, model(gate+"x\n    return x\n}", body), "discarded")
	wantError(t, model("", "    for i in 0..0 {\n f(i)\n }\n"+body), "discarded")
}

func TestLowerRejectsStatementsAfterReturn(t *testing.T) {
	const body = `    return gather(embed, token)`
	wantError(t, model("", body+"\n    let a = 1"), "after return")
	wantError(t, model(`block f(x: f32[cfg.H]) -> f32[cfg.H] {
    return x
    return x
}`, body), "after return")
	wantError(t, model("", "    for i in 0..1 {\n return token\n }\n"+body), "return")
	wantError(t, model("", "    let a = 1"), "return")
}

func TestLowerNegationAndLiteralPromotion(t *testing.T) {
	g := mustCompile(t, model("", `    let x = gather(embed, token)
    let y = -x * 2 + 1
    return 0 - y`), `{}`)
	if got := run(t, g, rows(), 1)[0]; !slices.Equal(got, []float32{1, 3, 5, 7}) {
		t.Errorf("got %v", got)
	}
	// -x multiplies by -1, as the graph package asks; 0 - x stays a subtraction.
	if count(g, graph.OpMul) != 2 || count(g, graph.OpSub) != 1 {
		t.Errorf("mul %d sub %d", count(g, graph.OpMul), count(g, graph.OpSub))
	}
	g = mustCompile(t, model("const n = cfg.H / 2", `    let a = reshape(gather(embed, token), [n, -(-n)])
    let b = a[:, 1:n] / -n
    return reshape(concat(b, a[0:n, 0:1], axis = 1), [cfg.H])`), `{}`)
	if got := run(t, g, rows(), 1)[0]; !slices.Equal(got, []float32{-1, 1, -2, 3}) {
		t.Errorf("got %v", got)
	}
}

func TestLowerBooleansAndTrueFalse(t *testing.T) {
	const x = "let x = gather(embed, token)\n "
	wantError(t, model("", x+"return x + cfg.flag"), "boolean")
	wantError(t, model("", x+"return x * (cfg.H == 4)"), "boolean")
	wantError(t, model("", x+"return if 1 { x } else { x }"), "condition", "integer 1")
	wantError(t, model("", x+"return if x { x } else { x }"), "compile time")
	wantError(t, model("", x+"return x + (x < 1)"), "compile")
	wantError(t, model("", x+"return if true { x } else { x }"), `"true"`)
	mustCompile(t, model("", x+"let true = cfg.H\n let a = true + 1\n return x"), `{}`)
}

func TestLowerMatchCoversEveryLetter(t *testing.T) {
	const x = "let x = gather(embed, token)\n "
	wantError(t, model("", x+"return match cfg.kinds[0] { E => x }"), "M", "cover")
	wantError(t, model("", x+"return match cfg.kinds[0] { E => x, _ => x }"), "_")
	wantError(t, model("", x+"return match cfg.kinds[0] { E => x, M => x, E => x }"), "E", "twice")
	wantError(t, model("", x+"return match cfg.H { E => x, M => x }"), "pattern")
	wantError(t, model("", x+"return match cfg.kinds[9] { E => x, M => x }"), "9", "3")
	wantError(t, model("", x+"return if cfg.kinds[0] == Q { x } else { x }"), "Q")
}

func TestLowerCompileTimeIf(t *testing.T) {
	g := mustCompile(t, model(`const hi = if cfg.dt[1] <= 0 { inf } else { cfg.dt[1] }
param bias[i in 0..1 if cfg.flag]: tensor[cfg.H] @weight("b.{i}")`, `    let x = gather(embed, token)
    let b = if cfg.flag { bias[0] } else { 0.0 }
    let guard = if cfg.layers + 1 < 4 && cfg.kinds[cfg.layers + 1] == E { 1 } else { 0 }
    return clamp(x + b, min(cfg.dt[0], sqrt(16)), max(hi, 2))`), `{}`)
	if got := run(t, g, rows(), 1)[0]; !slices.Equal(got, []float32{1, 2, 3, 4}) {
		t.Errorf("got %v", got)
	}
}

func TestLowerNames(t *testing.T) {
	const x = "let x = gather(embed, token)\n "
	for name, c := range map[string]struct {
		decls, body string
		parts       []string
	}{
		"undefined":        {"", x + "return y", []string{`"y"`}},
		"assign to let":    {"", x + "x = x\n return x", []string{"x", "var"}},
		"assign unknown":   {"", x + "y = x\n return x", []string{`"y"`}},
		"declared twice":   {"", x + x + "return x", []string{"x"}},
		"two decls":        {"const embed = 1", x + "return x", []string{"embed"}},
		"builtin block":    {"block sum(x: f32[4]) -> f32[4] {\n return x\n }", x + "return x", []string{"sum"}},
		"unknown call":     {"", x + "return tanhh(x)", []string{"tanhh"}},
		"intrinsic":        {"", x + "return @normalize(x)", []string{"@normalize"}},
		"missing argument": {"", x + "return matmul(x)", []string{"matmul", "b"}},
		"extra argument":   {"", x + "return exp(x, x)", []string{"exp"}},
		"unknown argument": {"", x + "return sum(x, dim = 0)", []string{"sum", "dim"}},
		"needs index":      {layered, x + "return x + w", []string{"w", "index"}},
		"const cycle":      {"const a = b\nconst b = a", x + "return x * a", []string{"itself"}},
		"tensor const":     {"const a = exp(1.0)", x + "return x * a", []string{"compile time"}},
		"unknown field":    {"", x + "return x * cfg.nope", []string{"nope"}},
		"element index":    {"", x + "return x[0]", []string{"slice"}},
		"slice bounds":     {"", x + "return x[1:9]", []string{"9", "f32[4]"}},
		"slice count":      {"", x + "return x[:, :]", []string{"f32[4]"}},
		"block argument": {"block f(a: f32[3]) -> f32[4] {\n return a\n }", x + "return f(x)",
			[]string{"a", "f32[3]", "f32[4]"}},
		"block result": {"block f(a: f32[cfg.H]) -> f32[2] {\n return a\n }", x + "return f(x)",
			[]string{"f32[2]", "f32[4]"}},
		"shared name": {"param w[i in 0..2]: tensor[4] @weight(\"same\")", x + "return x", []string{"{i}"}},
		"placeholder": {"param w[i in 0..2]: tensor[4] @weight(\"{i}.{j}\")", x + "return x", []string{"{j}"}},
		"tied shapes": {"param w: tensor[4] @weight(\"embed\")", x + "return x", []string{"embed", "f32[8, 4]", "f32[4]"}},
		"zero dim":    {"param w: tensor[cfg.H - 4] @weight(\"w\")", x + "return x", []string{"w", "0"}},
		"huge range":  {"param w[i in 0..100000000]: tensor[4] @weight(\"{i}\")", x + "return x", []string{"w"}},
		"endless":     {"", x + "for i in 0..100000000 {\n for j in 0..100000000 {\n }\n }\n return x", []string{"too"}},
		"param in a shape": {"param a: tensor[b] @weight(\"a\")\nparam b: tensor[4] @weight(\"b\")", x + "return x",
			[]string{"b", "declaration"}},
		"own shape":   {"param a: tensor[a] @weight(\"a\")", x + "return x", []string{"a", "declaration"}},
		"own filter":  {"param a[i in 0..2 if a[0] == 1]: tensor[4] @weight(\"{i}\")", x + "return x", []string{"a", "declaration"}},
		"state bound": {"state s: cell f32[4]\nparam a[i in 0..s]: tensor[4] @weight(\"{i}\")", x + "return x", []string{"s", "declaration"}},
		"kernel":      {"kernel k(x: f32[4]) -> f32[4] {\n return x\n }", x + "return x", []string{"kernel"}},
	} {
		t.Run(name, func(t *testing.T) { wantError(t, model(c.decls, c.body), c.parts...) })
	}
	wantError(t, "const a = 1", "step")
}

// The sum of w[e] * (m[e] @ x), with a value from outside the body that must
// run once, not once per expert.
func TestLowerExpertSum(t *testing.T) {
	g := mustCompile(t, model(`param m: tensor[2, cfg.H, cfg.H] @weight("m")
param gain: tensor[cfg.H] @weight("gain")`, `    let x = gather(embed, token)
    let scale = exp(x * 0)
    let ids = top_k(x[0:2], 2)
    return sum (e, w) in zip(ids, x[0:2]) {
        w * matmul(gather(m, e), x * gain) * scale
    }`), `{}`)
	w := rows()
	w["gain"] = []float32{1, 1, 1, 1}
	mats := make([]float32, 32)
	for i := range 4 {
		mats[i*4+i] = 1     // expert 0 is the identity
		mats[16+i*4+i] = 10 // expert 1 is ten times the identity
	}
	w["m"] = mats
	// ids are 1, 0 with weights 1, 2.
	if got, want := run(t, g, w, 1)[0], []float32{12, 24, 36, 48}; !slices.Equal(got, want) {
		t.Errorf("got %v, want %v", got, want)
	}
	if len(g.Regions) != 1 {
		t.Fatalf("regions = %d", len(g.Regions))
	}
	var body []graph.Op
	for _, id := range g.Regions[0].Body {
		body = append(body, g.Nodes[id].Op)
	}
	want := []graph.Op{graph.OpRegionInput, graph.OpRegionInput, graph.OpGather, graph.OpMatMul, graph.OpMul, graph.OpMul}
	if !slices.Equal(body, want) {
		t.Errorf("body = %v, want %v", body, want)
	}
}

func TestLowerNestedExpertSum(t *testing.T) {
	g := mustCompile(t, model("", `    let x = gather(embed, token)
    let ids = top_k(x, 2)
    return sum (a, u) in zip(ids, x[0:2]) {
        sum (b, v) in zip(ids, x[2:4]) { x * u * v } + sum (c, z) in zip(ids, x[0:2]) { x * z }
    }`), `{}`)
	// (1*3+1*4+2*3+2*4) x + 2 (1+2) x = 27 x
	if got, want := run(t, g, rows(), 1)[0], []float32{27, 54, 81, 108}; !slices.Equal(got, want) {
		t.Errorf("got %v, want %v", got, want)
	}
	// The second inner sum does not use a or u, so it runs once, outside the
	// outer body; the first stays inside.
	var inside []bool
	for i, n := range g.Nodes {
		if n.Op == graph.OpExpertSum && i != int(g.Output) {
			inOuter := slices.Contains(g.Regions[g.Nodes[g.Output].Attr.Index].Body, graph.NodeID(i))
			inside = append(inside, inOuter)
		}
	}
	if want := []bool{true, false}; !slices.Equal(inside, want) {
		t.Errorf("inner sums inside the outer body = %v, want %v", inside, want)
	}
}

func TestLowerStateOrderAcrossBlockCalls(t *testing.T) {
	g := mustCompile(t, head+`state s: cell f32[cfg.H]
block get() -> f32[cfg.H] {
    return s
}
block set(x: f32[cfg.H]) -> f32[cfg.H] {
    s = x
    return x
}
pipeline step(token: i32) -> f32[8] {
    let before = get()
    let x = set(gather(embed, token))
    return concat(before, get(), axis = 0)
}`, `{}`)
	got := run(t, g, rows(), 1, 2)
	if want := []float32{1, 2, 3, 4, 1, 1, 1, 1}; !slices.Equal(got[1], want) {
		t.Errorf("step 2 = %v, want %v", got[1], want)
	}
}

func TestLowerExpertSumCannotChangeState(t *testing.T) {
	wantError(t, model(`state s: cell f32[cfg.H]
block f(x: f32[cfg.H]) -> f32[cfg.H] {
    s = x
    return x
}`, `    let x = gather(embed, token)
    return sum (e, w) in zip(top_k(x, 2), x[0:2]) { w * f(x) }`), "s", "expert sum")
}

func nemotronSource(t testing.TB) []byte {
	t.Helper()
	src, err := os.ReadFile("../../models/nemotron_h.eos")
	if err != nil {
		t.Fatal(err)
	}
	return src
}

func TestCompileNemotronTinyCheckpoint(t *testing.T) {
	for _, groups := range []int{1, 2} {
		dir := t.TempDir()
		if _, err := nemotronh.WriteTinyCheckpoint(dir, nemotronh.TinyOptions{Seed: 7, Groups: groups}); err != nil {
			t.Fatal(err)
		}
		config, err := os.ReadFile(filepath.Join(dir, "config.json"))
		if err != nil {
			t.Fatal(err)
		}
		g := mustCompile(t, string(nemotronSource(t)), string(config))
		source, err := grapheval.OpenSafetensors(dir)
		if err != nil {
			t.Fatal(err)
		}
		defer source.Close()
		// The checkpoint has every tensor the graph names, in its shape.
		if got := run(t, g, source, 1, 7, 13); len(got[2]) != 32 {
			t.Fatalf("logits = %d", len(got[2]))
		}
		if len(g.States) != 4 || len(g.Writes) != 4 || len(g.Regions) != 1 {
			t.Fatalf("states %d writes %d regions %d", len(g.States), len(g.Writes), len(g.Regions))
		}
	}
}

// A convolution of width 1 keeps no history: conv[i][:, 1:1] is empty.
func TestCompileNemotronConvKernelOne(t *testing.T) {
	dir := t.TempDir()
	cfg, err := nemotronh.WriteTinyCheckpoint(dir, nemotronh.TinyOptions{Seed: 7, Pattern: "M"})
	if err != nil {
		t.Fatal(err)
	}
	cfg.ConvKernel, cfg.UseConvBias, cfg.TimeStepLimit = 1, false, [2]float64{0, 0}
	config, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	g := mustCompile(t, string(nemotronSource(t)), string(config))
	if slices.Contains(paramNames(g), "backbone.layers.0.mixer.conv1d.bias") {
		t.Error("conv_b is declared without a convolution bias")
	}
	run(t, g, weights{}, 1, 7)
}

// Every default of the model file is the Cascade-3 value.
func TestCompileNemotronCascade3(t *testing.T) {
	g := mustCompile(t, string(nemotronSource(t)), `{}`)
	ref := nemotronh.DefaultCascade3Config()
	layers, _ := ref.CountLayers()
	if want := 2 * (layers.Mamba + layers.Attention); len(g.States) != want {
		t.Errorf("states = %d, want %d", len(g.States), want)
	}
	if len(g.Regions) != layers.MoE {
		t.Errorf("regions = %d, want %d", len(g.Regions), layers.MoE)
	}
	if !slices.Contains(paramNames(g), "backbone.layers.51.norm.weight") {
		t.Error("layer 51 is missing")
	}
}

// Damaged source gives diagnostics, never a panic.
func TestCompileDamagedSource(t *testing.T) {
	compile := func(src string) {
		t.Helper()
		defer func() {
			if p := recover(); p != nil {
				t.Fatalf("panic: %v\n%s", p, src)
			}
		}()
		g, diags := Compile([]byte(src), []byte(`{"layers": 3, "num_hidden_layers": 3, "hybrid_override_pattern": "ME*"}`), Options{Context: 4})
		if (g == nil) == (len(diags) == 0) {
			t.Fatalf("want a graph or diagnostics, not both or neither:\n%s", src)
		}
		for _, d := range diags {
			if strings.Contains(d.Message, "internal") || strings.Contains(d.Message, "invalid graph") {
				t.Fatalf("%s\n%s", d.Message, src)
			}
		}
	}
	valid := []string{
		string(nemotronSource(t)),
		model(layered+"\nstate s: cell f32[cfg.H]\nstate h: append f16[cfg.H]", `    var x = gather(embed, token)
    for i in 0..cfg.layers {
        x = match cfg.kinds[i] { M => x * w[i], E => x + v[i] }
    }
    s = s + x
    h = append(h, x)
    return sum (e, q) in zip(top_k(x, 2), x[0:2]) { q * sum(h, axis = 0) }`),
	}
	rng := rand.New(rand.NewSource(1))
	tokens := []string{"", "x", "i", "0", "1", "-", "(", ")", "[", "]", "{", "}", ",", ":", "=", ".", "..", "+", "*", "/", "<", "==",
		"if ", "else ", "match ", "for ", "return ", "let ", "cfg.", "M", "A", "inf", "sum", "append", "step", "f16", "int", "@", "\""}
	for _, src := range valid {
		compile(src)
		for n := 0; n < len(src); n += max(1, len(src)/150) {
			compile(src[:n])
		}
		for range 400 {
			damaged := src
			for range 1 + rng.Intn(3) {
				at := rng.Intn(len(damaged))
				end := min(len(damaged), at+rng.Intn(12))
				switch rng.Intn(3) {
				case 0: // delete
					damaged = damaged[:at] + damaged[end:]
				case 1: // replace
					damaged = damaged[:at] + tokens[rng.Intn(len(tokens))] + damaged[end:]
				default: // copy from elsewhere
					from := rng.Intn(len(damaged))
					damaged = damaged[:at] + damaged[from:min(len(damaged), from+rng.Intn(60))] + damaged[at:]
				}
				if damaged == "" {
					damaged = "x"
				}
			}
			compile(damaged)
		}
	}
}

func TestLowerLoopMessagesUseTheLoopVariable(t *testing.T) {
	d := wantError(t, model("", `    let x = gather(embed, token)
    for head in 5..6 {
        let y = x + reshape(x, [2, 2])
    }
    return x`), "head = 5")
	if strings.Contains(d.Message, "layer") {
		t.Errorf("message calls every loop a layer: %q", d.Message)
	}
}

func TestLowerRejectsHiddenNames(t *testing.T) {
	const x = "var x = gather(embed, token)\n "
	const decls = `const k = 1
param w: tensor[cfg.H] @weight("w")
state s: cell f32[cfg.H]`
	for name, c := range map[string]struct {
		decls, body, hidden string
	}{
		"let in loop":     {"", x + "for i in 0..2 {\n let x = x + x\n }\n return x", "x"},
		"var in loop":     {"", x + "for i in 0..2 {\n var x = x\n }\n return x", "x"},
		"loop variable":   {"", x + "for x in 0..2 {\n }\n return x", "x"},
		"nested loop":     {"", x + "for i in 0..2 {\n for i in 0..2 {\n }\n }\n return x", "i"},
		"state":           {decls, x + "let s = s + x\n return x", "s"},
		"param":           {decls, x + "let w = x\n return x", "w"},
		"const":           {decls, x + "var k = x\n return x", "k"},
		"letter":          {"", x + "let M = x\n return x", "M"},
		"config":          {"", x + "let cfg = x\n return x", "cfg"},
		"sum element":     {"", x + "return sum (x, w) in zip(top_k(x, 2), x[0:2]) { x * w }", "x"},
		"sum weight":      {decls, x + "return sum (e, w) in zip(top_k(x, 2), x[0:2]) { x * w }", "w"},
		"block parameter": {decls + "\nblock f(k: f32[cfg.H]) -> f32[cfg.H] {\n return k\n }", x + "return f(x)", "k"},
		"block local":     {"block f(a: f32[cfg.H]) -> f32[cfg.H] {\n for i in 0..1 {\n let a = a\n }\n return a\n }", x + "return f(x)", "a"},
		"index variable":  {"const i = 1\nparam v[i in 0..2]: tensor[cfg.H] @weight(\"v{i}\")", x + "return x", "i"},
		"token":           {"const token = 1", "return gather(embed, token)", "token"},
	} {
		t.Run(name, func(t *testing.T) {
			wantError(t, model(c.decls, c.body), c.hidden+" would hide")
		})
	}
	// A block does not see its caller's locals.
	mustCompile(t, model(`block f(x: f32[cfg.H], i: int) -> f32[cfg.H] {
    let y = x
    return y
}`, `    var x = gather(embed, token)
    let y = x
    for i in 0..2 {
        x = f(x, i)
    }
    return x`), `{}`)
}

func TestLowerRejectsStateThatIsNeverWritten(t *testing.T) {
	d := wantError(t, model(`state s: cell f32[cfg.H]`, `    return gather(embed, token) + s`), "s", "never written")
	if d.Span.Line == 1 {
		t.Errorf("line = %d", d.Span.Line)
	}
	wantError(t, model(`state h: append f32[cfg.H]`, `    return gather(embed, token) + sum(h, axis = 0)`), "h", "never written")
}

func TestLowerRejectsUnreadPatternLetters(t *testing.T) {
	g, diags := Compile([]byte(model(layered, layeredBody)), []byte(`{"layers": 3, "kinds": "EMMM"}`), Options{})
	if g != nil || len(diags) != 1 {
		t.Fatalf("diagnostics = %s", syntax.DebugString(diags))
	}
	for _, part := range []string{"kinds", "4 letters", "3"} {
		if !strings.Contains(diags[0].Message, part) {
			t.Errorf("diagnostic %q lacks %q", diags[0].Message, part)
		}
	}
	// A pattern that nothing reads is not checked.
	mustCompile(t, model("", `    return gather(embed, token)`), `{"kinds": "EMMMMMM"}`)
}

func TestLowerRejectsUndefinedArithmetic(t *testing.T) {
	const body = "    return gather(embed, token) * a"
	for expr, part := range map[string]string{
		"1.0 / 0":        "division by zero",
		"inf / 0.0":      "division by zero",
		"inf - inf":      "not a number",
		"0.0 * inf":      "not a number",
		"1e308 * 10.0":   "overflows",
		"-1e308 - 1e308": "overflows",
	} {
		wantError(t, model("const a = "+expr, body), part)
	}
	wantError(t, model("", "    return gather(embed, token) / 0"), "division by zero")
	mustCompile(t, model("const a = min(inf, 1.0 / inf + 2) - -inf * 0.5", body), `{}`)
}

// repeated declares a0 = [1, 1], a1 = [a0, a0] and so on.
func repeated(n int) string {
	decls := "const a0 = [1, 1]"
	for i := 1; i <= n; i++ {
		decls += fmt.Sprintf("\nconst a%d = [a%d, a%d]", i, i-1, i-1)
	}
	return decls
}

func TestLowerRejectsNestedLists(t *testing.T) {
	// Three levels are enough to see the check, and cheap without it.
	wantError(t, model(repeated(3), "    return reshape(gather(embed, token), a3)"), "list inside a list")
	wantError(t, model("const b = [4]\nconst a: int = [b]", "    return reshape(gather(embed, token), a)"), "list inside a list")
}

func TestLowerChecksConstListLength(t *testing.T) {
	const body = "    return reshape(gather(embed, token), a)"
	wantError(t, model("const a: int[3] = [4, 1]", body), "3", "2")
	wantError(t, model("const a: int[2] = 4", body), "list")
	wantError(t, model("const a: int[1, 1] = [4]", body), "one length")
	mustCompile(t, model("const a: int[cfg.H / 4] = [4]", body), `{}`)
}

func TestLowerLimitsRank(t *testing.T) {
	src := model("", `    var x = gather(embed, token)[0:1]
    for i in 0..40 {
        x = outer(x, x)
    }
    return gather(embed, token)`)
	wantError(t, src, "axes", "8")
	wantError(t, model(`param w: tensor[1, 1, 1, 1, 1, 1, 1, 1, 1] @weight("w")`, "    return gather(embed, token)"), "axes")
}

func TestLowerLimitsNesting(t *testing.T) {
	const depth = 3000
	chain := "    let x = gather(embed, token)\n    return x" + strings.Repeat(" + x", depth)
	wantError(t, model("", chain), "nested")
	consts := "const c0 = 1"
	for i := 1; i <= depth; i++ {
		consts += fmt.Sprintf("\nconst c%d = c%d", i, i-1)
	}
	wantError(t, model(consts, fmt.Sprintf("    return gather(embed, token) * c%d", depth)), "nested")
	// Fewer loops: the parser takes seconds on thousands of nested ones.
	var loops strings.Builder
	for i := range 1100 {
		fmt.Fprintf(&loops, "for i%d in 0..1 {\n", i)
	}
	loops.WriteString(strings.Repeat("}\n", 1100))
	wantError(t, model("", loops.String()+"    return gather(embed, token)"), "nested")
	// A long expression that a person might write still compiles.
	mustCompile(t, model("", "    let x = gather(embed, token)\n    return x"+strings.Repeat(" + x", 500)), `{}`)
}

func TestLowerBlockResultShapeSeesOnlyParameters(t *testing.T) {
	wantError(t, model(`block f(x: f32[cfg.H]) -> f32[n] {
    let n = 4
    return x
}`, "    return f(gather(embed, token))"), `"n"`)
}

func TestLowerNamedArgumentsRunInSourceOrder(t *testing.T) {
	const decls = `state s: cell f32[cfg.H]
block read(x: f32[cfg.H]) -> f32[cfg.H] {
    return s
}
block write(x: f32[cfg.H]) -> f32[cfg.H] {
    s = x
    return x
}
block pair(a: f32[cfg.H], b: f32[cfg.H]) -> f32[8] {
    return concat(a, b, axis = 0)
}`
	for _, call := range []string{"concat(b = write(x), a = read(x), axis = 0)", "pair(b = write(x), a = read(x))"} {
		g := mustCompile(t, head+decls+`
pipeline step(token: i32) -> f32[8] {
    let x = gather(embed, token)
    return `+call+`
}`, `{}`)
		// write runs first, so read sees the new value.
		if got, want := run(t, g, rows(), 1)[0], []float32{1, 2, 3, 4, 1, 2, 3, 4}; !slices.Equal(got, want) {
			t.Errorf("%s = %v, want %v", call, got, want)
		}
	}
}
