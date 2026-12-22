package syntax

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// show renders a tree compactly so tests can compare whole shapes.
func show(e Expr) string {
	switch e := e.(type) {
	case nil:
		return "_"
	case *IdentExpr:
		return e.Name
	case *NumberExpr:
		return e.Text
	case *StringExpr:
		return fmt.Sprintf("%q", e.Value)
	case *BoolExpr:
		return fmt.Sprint(e.Value)
	case *BinaryExpr:
		return "(" + e.Op + " " + show(e.Left) + " " + show(e.Right) + ")"
	case *CallExpr:
		args := []string{}
		for _, a := range e.Args {
			args = append(args, show(a))
		}
		for _, a := range e.Named {
			args = append(args, a.Name+"="+show(a.Value))
		}
		return e.Callee + "(" + strings.Join(args, ", ") + ")"
	case *FieldExpr:
		return show(e.X) + "." + e.Name
	case *IndexExpr:
		return show(e.X) + "[" + showList(e.Indices) + "]"
	case *SliceExpr:
		return show(e.Low) + ":" + show(e.High)
	case *ListExpr:
		return "list[" + showList(e.Elems) + "]"
	case *IfExpr:
		return "if(" + show(e.Cond) + ", " + show(e.Then) + ", " + show(e.Else) + ")"
	case *MatchExpr:
		arms := []string{}
		for _, a := range e.Arms {
			arms = append(arms, a.Pattern+"=>"+show(a.Value))
		}
		return "match(" + show(e.Subject) + "; " + strings.Join(arms, "; ") + ")"
	case *SumExpr:
		return "sum((" + e.Element + ", " + e.Weight + ") in zip(" + show(e.Elements) + ", " + show(e.Weights) + ") " + show(e.Body) + ")"
	}
	return fmt.Sprintf("?%T", e)
}

func showList(es []Expr) string {
	out := []string{}
	for _, e := range es {
		out = append(out, show(e))
	}
	return strings.Join(out, ", ")
}

func showStmt(s Stmt) string {
	switch s := s.(type) {
	case *LetStmt:
		return "let " + s.Name + " = " + show(s.Expr)
	case *VarStmt:
		return "var " + s.Name + " = " + show(s.Expr)
	case *AssignStmt:
		return show(s.Target) + " = " + show(s.Value)
	case *ForStmt:
		body := []string{}
		for _, b := range s.Body {
			body = append(body, showStmt(b))
		}
		return "for " + s.Var + " in " + show(s.Range.Start) + ".." + show(s.Range.End) + " {" + strings.Join(body, "; ") + "}"
	case *ReturnStmt:
		if s.Expr != nil {
			return "return " + show(s.Expr)
		}
		return "return " + showList(s.Exprs)
	case *ExprStmt:
		return show(s.Expr)
	}
	return fmt.Sprintf("?%T", s)
}

func mustParse(t *testing.T, src string) *File {
	t.Helper()
	file, diags := Parse("m", []byte(src))
	if len(diags) > 0 {
		t.Fatalf("unexpected diagnostics for %q:\n%s", src, DebugString(diags))
	}
	return file
}

func wantStmts(t *testing.T, body string, want ...string) {
	t.Helper()
	file := mustParse(t, "block f() -> f32 {\n"+body+"\n}")
	got := file.Decls[0].(*BlockDecl).Body
	rendered := []string{}
	for _, s := range got {
		rendered = append(rendered, showStmt(s))
	}
	if strings.Join(rendered, "\n") != strings.Join(want, "\n") {
		t.Fatalf("body %q\n got:\n%s\nwant:\n%s", body, strings.Join(rendered, "\n"), strings.Join(want, "\n"))
	}
}

func TestParseConfig(t *testing.T) {
	file := mustParse(t, `
config cfg {
    H: int = "hidden_size"
    eps: float = "layer_norm_epsilon" default 1e-5
    bias: bool = "conv_bias" default false
    dt: float[2] = "time_step_limit" default [-1, inf]
    kinds: pattern { M, E, A = "*" } = "hybrid_override_pattern" default "ME*"
}
`)
	cfg := file.Decls[0].(*ConfigDecl)
	if cfg.Name != "cfg" || len(cfg.Fields) != 5 {
		t.Fatalf("config = %#v", cfg)
	}
	f := cfg.Fields
	if f[0].Name != "H" || f[0].Type.Name != "int" || f[0].Key != "hidden_size" || f[0].Default != nil || f[0].Pattern != nil {
		t.Fatalf("H = %#v", f[0])
	}
	if show(f[1].Default) != "1e-5" || show(f[2].Default) != "false" || show(f[3].Default) != "list[-1, inf]" {
		t.Fatalf("defaults = %s %s %s", show(f[1].Default), show(f[2].Default), show(f[3].Default))
	}
	if f[3].Type.Name != "float" || len(f[3].Type.Shape) != 1 || f[3].Type.Shape[0].Text != "2" {
		t.Fatalf("dt type = %#v", f[3].Type)
	}
	p := f[4].Pattern
	if p == nil || len(p.Letters) != 3 || p.Letters[0].Name != "M" || p.Letters[0].Letter != "M" || p.Letters[2].Name != "A" || p.Letters[2].Letter != "*" {
		t.Fatalf("pattern = %#v", p)
	}
	for _, sp := range []Span{cfg.Span, f[0].Span, f[0].Type.Span, p.Span, p.Letters[0].Span, f[1].Default.ExprSpan()} {
		if sp.End <= sp.Start || sp.Line == 0 {
			t.Fatalf("missing span %#v", sp)
		}
	}
}

func TestParseConstExpression(t *testing.T) {
	file := mustParse(t, `
const inter = cfg.heads * cfg.head_dim
const shape: i32 = [cfg.heads, 1]
const plain = -5
const scale = 1.0 / sqrt(cfg.attn_dim)
`)
	c := file.Decls[0].(*ConstDecl)
	if c.Value != "" || show(c.Expr) != "(* cfg.heads cfg.head_dim)" {
		t.Fatalf("inter = %#v", c)
	}
	if got := show(file.Decls[1].(*ConstDecl).Expr); got != "list[cfg.heads, 1]" {
		t.Fatalf("shape = %s", got)
	}
	if c := file.Decls[2].(*ConstDecl); c.Value != "-5" || c.Expr != nil {
		t.Fatalf("plain = %#v", c)
	}
	if got := show(file.Decls[3].(*ConstDecl).Expr); got != "(/ 1.0 sqrt(cfg.attn_dim))" {
		t.Fatalf("scale = %s", got)
	}
}

func TestParseBlock(t *testing.T) {
	file := mustParse(t, `block f(x: f32[cfg.H], i: int) -> f32[cfg.H] { return x }`)
	b := file.Decls[0].(*BlockDecl)
	if b.Name != "f" || len(b.Params) != 2 || b.Params[1].Type.Name != "int" || len(b.Body) != 1 {
		t.Fatalf("block = %#v", b)
	}
	d := b.Result.Shape[0]
	if d.Text != "cfg.H" || show(d.Expr) != "cfg.H" || b.Params[0].Type.Shape[0].Text != "cfg.H" {
		t.Fatalf("dim = %#v", d)
	}
}

func TestParseIndexedParamAndState(t *testing.T) {
	file := mustParse(t, `
param w[i in 0..cfg.layers if cfg.kinds[i] == M]: tensor[cfg.H] @weight("l.{i}.w")
param e[i in 0..cfg.n]: tensor[cfg.a * cfg.b, 1]
    @weight("e.{i}") @frozen
state kv[i in 0..cfg.layers]: append f16[cfg.kv_heads, cfg.attn_dim]
state ssm: cell f32[cfg.heads]
`)
	w := file.Decls[0].(*ParamDecl)
	if w.Index == nil || w.Index.Var != "i" || show(w.Index.Range.Start) != "0" || show(w.Index.Range.End) != "cfg.layers" ||
		show(w.Index.Filter) != "(== cfg.kinds[i] M)" || w.Binding != "l.{i}.w" {
		t.Fatalf("w = %#v index = %#v", w, w.Index)
	}
	e := file.Decls[1].(*ParamDecl)
	if e.Index.Filter != nil || !e.Frozen || show(e.Type.Shape[0].Expr) != "(* cfg.a cfg.b)" || e.Type.Shape[1].Expr != nil {
		t.Fatalf("e = %#v", e)
	}
	kv := file.Decls[2].(*StateDecl)
	if kv.Name != "kv" || kv.Mode != StateAppend || kv.Type.Name != "f16" || kv.Index == nil || len(kv.Type.Shape) != 2 {
		t.Fatalf("kv = %#v", kv)
	}
	ssm := file.Decls[3].(*StateDecl)
	if ssm.Mode != StateCell || ssm.Index != nil || ssm.Type.Name != "f32" {
		t.Fatalf("ssm = %#v", ssm)
	}
}

func TestParseStatements(t *testing.T) {
	wantStmts(t, `
var x = e
x = e
s[i] = e
for i in 0..cfg.layers {
    x = x + f(x, i)
}
`, "var x = e", "x = e", "s[i] = e", "for i in 0..cfg.layers {x = (+ x f(x, i))}")
}

func TestParseExpressions(t *testing.T) {
	wantStmts(t, "let a = match cfg.kinds[i] {\n M => f(n)\n E => g(n),\n A => h(n)\n }",
		"let a = match(cfg.kinds[i]; M=>f(n); E=>g(n); A=>h(n))")
	wantStmts(t, "let a = match e { M => x, E => y, }", "let a = match(e; M=>x; E=>y)")
	wantStmts(t, "let a = if c { e } else { 0.0 }", "let a = if(c, e, 0.0)")
	wantStmts(t, "let a = x[a:b, :]\nlet b = x[:, 1:cfg.K]\nlet c = y[i][2:]",
		"let a = x[a:b, _:_]", "let b = x[_:_, 1:cfg.K]", "let c = y[i][2:_]")
	wantStmts(t, "let a = x.y.z", "let a = x.y.z")
	wantStmts(t, "let a = f(x, axis = 1)", "let a = f(x, axis=1)")
	wantStmts(t, "let a = a || b && c == d + e * f", "let a = (|| a (&& b (== c (+ d (* e f)))))")
	wantStmts(t, "let a = a != b\nlet b = a < b\nlet c = a <= b\nlet d = a > b\nlet e = a >= b",
		"let a = (!= a b)", "let b = (< a b)", "let c = (<= a b)", "let d = (> a b)", "let e = (>= a b)")
	wantStmts(t, "let a = -x[0] + -c.d", "let a = (+ (- 0 x[0]) (- 0 c.d))")
}

func TestParseExpertSum(t *testing.T) {
	wantStmts(t, "let r = sum (e, w) in zip(ids, probs * cfg.s) {\n w * f(gather(a[i], e))\n }",
		"let r = sum((e, w) in zip(ids, (* probs cfg.s)) (* w f(gather(a[i], e))))")
	wantStmts(t, "let a = sum(x, axis = 1)", "let a = sum(x, axis=1)")
	wantStmts(t, "let a = sum(e, w)\nreturn sum(x, axis = 1) + 1", "let a = sum(e, w)", "return (+ sum(x, axis=1) 1)")
}

func TestParseListLiteral(t *testing.T) {
	wantStmts(t, "let a = reshape(x, [cfg.heads, 1])\nlet b = transpose(x, axes = [1, 2, 0])",
		"let a = reshape(x, list[cfg.heads, 1])", "let b = transpose(x, axes=list[1, 2, 0])")
	// A bracket after a line that ends in a name is an index, never a list.
	wantStmts(t, "let a = x\n[i]", "let a = x[i]")
}

func TestParseNumbers(t *testing.T) {
	wantStmts(t, "let a = 1e-5\nlet b = 1.5e3\nlet c = 1 - 5\nlet d = 1-5\nlet e = inf\nfor i in 0..2 { f(0.5) }",
		"let a = 1e-5", "let b = 1.5e3", "let c = (- 1 5)", "let d = (- 1 5)", "let e = inf", "for i in 0..2 {f(0.5)}")
	file := mustParse(t, "block f() -> f32 { let e = inf }")
	if _, ok := file.Decls[0].(*BlockDecl).Body[0].(*LetStmt).Expr.(*NumberExpr); !ok {
		t.Fatal("inf is not a number")
	}
}

func TestParseContextualWordsAreNames(t *testing.T) {
	for _, name := range []string{"config", "block", "state", "append", "cell", "in", "sum", "default", "pattern"} {
		wantStmts(t, "let "+name+" = x\nlet y = "+name, "let "+name+" = x", "let y = "+name)
	}
	wantStmts(t, "let state = x\nlet config = x\nstate = config", "let state = x", "let config = x", "state = config")
}

func TestParseRejectsBadForms(t *testing.T) {
	for _, src := range []string{
		"block f() -> f32 { let if = x }",
		"block f() -> f32 { let else = x }",
		"block f() -> f32 { let match = x }",
		"block f() -> f32 { let for = x }",
		"block f() -> f32 { let var = x }",
		"block f() -> f32 { [1] }",
		"block f() -> f32 { let a = [1] }",
		"block f() -> f32 { let a = total (e, w) in zip(i, p) { e } }",
		"block f() -> f32 { let a = sum (e, w) in pairs(i, p) { e } }",
		"block f() -> f32 { let a = sum (e, w) in zip(i) { e } }",
		"block f() -> f32 { let a = f(axis = 1, x) }",
		"block f() -> f32 { let a = f(axis = 1, axis = 2) }",
		"block f() -> f32 { x[a:b] = e }",
		"block f() -> f32 { f(x)[0] = e }",
		"block f(x: f32[1.5]) -> f32 { return x }",
		"config c { a: int = \"k\" default x }",
	} {
		if _, diags := Parse("bad", []byte(src)); len(diags) == 0 {
			t.Errorf("no diagnostic for %q", src)
		}
	}
}

func TestParseExamplesWithoutDiagnostics(t *testing.T) {
	paths, err := filepath.Glob("../examples/*.eos")
	if err != nil || len(paths) == 0 {
		t.Fatalf("glob: %v (%d files)", err, len(paths))
	}
	for _, path := range paths {
		src, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if _, diags := Parse(path, src); len(diags) > 0 {
			t.Errorf("%s:\n%s", path, DebugString(diags))
		}
	}
}

// The three blocks of the Nemotron model, copied exactly from the plan.
const nemotronBlocks = `
block mamba2(x: f32[cfg.H], i: int) -> f32[cfg.H] {
    let p = matmul(in_proj[i], x)
    let raw = reshape(p[inter:inter + conv_dim], [conv_dim, 1])
    let window = concat(conv[i][:, 1:cfg.K], raw, axis = 1)
    conv[i] = window
    let bias = if cfg.conv_bias { conv_b[i] } else { 0.0 }
    let a = silu(sum(window * reshape(conv_w[i], [conv_dim, cfg.K]), axis = 1) + bias)

    let u = reshape(a[0:inter], [cfg.heads, cfg.head_dim])
    let b = repeat(reshape(a[inter:inter + gs], [cfg.groups, cfg.S]), per_group, axis = 0)
    let c = repeat(reshape(a[inter + gs:conv_dim], [cfg.groups, cfg.S]), per_group, axis = 0)

    let dt = clamp(softplus(p[inter + conv_dim:in_dim] + dt_bias[i]), dt_lo, dt_hi)
    let decay = exp(-(dt * exp(a_log[i])))
    let next = ssm[i] * reshape(decay, [cfg.heads, 1, 1])
             + outer(reshape(dt, [cfg.heads, 1]) * u, b)
    ssm[i] = next

    let y = sum(next * reshape(c, [cfg.heads, 1, cfg.S]), axis = 2)
          + reshape(skip[i], [cfg.heads, 1]) * u
    let gated = silu(p[0:inter]) * reshape(y, [inter])
    return matmul(out_proj[i], rms_norm(gated, mix_norm[i], cfg.eps, groups = cfg.groups))
}

block attention(x: f32[cfg.H], i: int) -> f32[cfg.H] {
    let q = reshape(matmul(q_proj[i], x), [cfg.kv_heads, rep, cfg.attn_dim])
    kv_k[i] = append(kv_k[i], reshape(matmul(k_proj[i], x), [cfg.kv_heads, cfg.attn_dim]))
    kv_v[i] = append(kv_v[i], reshape(matmul(v_proj[i], x), [cfg.kv_heads, cfg.attn_dim]))
    let score = matmul(q, transpose(kv_k[i], [1, 2, 0])) * attn_scale
    let mixed = matmul(softmax(score, axis = 2), transpose(kv_v[i], [1, 0, 2]))
    return matmul(o_proj[i], reshape(mixed, [cfg.q_heads * cfg.attn_dim]))
}

block experts(x: f32[cfg.H], i: int) -> f32[cfg.H] {
    let score = sigmoid(matmul(gate[i], x))
    let choice = reshape(score + gate_bias[i], [cfg.n_group, group_size])
    let group_score = sum(take(choice, top_k(choice, min(2, group_size))), axis = 1)
    let keep = mask_of(top_k(group_score, topk_groups), cfg.n_group)
    let allowed = where(reshape(keep, [cfg.n_group, 1]), choice, 0.0)
    let ids = top_k(reshape(allowed, [cfg.n_experts]), cfg.top_k)
    let picked = take(score, ids)
    let probs = if cfg.norm_topk_prob { picked / (sum(picked, axis = 0) + 1e-20) } else { picked }
    let routed = sum (e, w) in zip(ids, probs * cfg.routed_scale) {
        w * matmul(gather(fc2[i], e), square(relu(matmul(gather(fc1[i], e), x))))
    }
    return routed + matmul(shared_down[i], square(relu(matmul(shared_up[i], x))))
}

`

func TestParseNemotronBlocks(t *testing.T) {
	file := mustParse(t, nemotronBlocks)
	if len(file.Decls) != 3 {
		t.Fatalf("decls = %d", len(file.Decls))
	}
	for i, want := range []struct {
		name  string
		stmts int
	}{{"mamba2", 16}, {"attention", 6}, {"experts", 10}} {
		b := file.Decls[i].(*BlockDecl)
		if b.Name != want.name || len(b.Body) != want.stmts {
			t.Errorf("block %s has %d statements, want %s with %d", b.Name, len(b.Body), want.name, want.stmts)
		}
	}
}

func TestParseStepPipelineWithComments(t *testing.T) {
	file := mustParse(t, `
pipeline step(token: i32) -> f32[cfg.V] {
    var x = gather(embed, token) // embedding
    for i in 0..cfg.layers {
        let n = rms_norm(x, norm[i], cfg.eps)
        x = x + match cfg.kinds[i] { // by kind
            M => mamba2(n, i) // mixer
            E => experts(n, i)
            A => attention(n, i)
        }
    }
    return matmul(lm_head, rms_norm(x, norm_f, cfg.eps))
}
`)
	body := file.Decls[0].(*CallableDecl).Body
	if len(body) != 3 {
		t.Fatalf("body = %d statements", len(body))
	}
	if got := showStmt(body[1]); got != "for i in 0..cfg.layers {let n = rms_norm(x, norm[i], cfg.eps); x = (+ x match(cfg.kinds[i]; M=>mamba2(n, i); E=>experts(n, i); A=>attention(n, i)))}" {
		t.Fatalf("loop = %s", got)
	}
	wantStmts(t, "let a = x[ // c\n a, // d\n : // e\n ]\nlet b = f( // f\n n = [1, // g\n 2])",
		"let a = x[a, _:_]", "let b = f(n=list[1, 2])")
	wantStmts(t, "let a = sum(p, q) * sum(x)\nlet in = sum(p, q)\nin = a",
		"let a = (* sum(p, q) sum(x))", "let in = sum(p, q)", "in = a")
}

func TestParseRejectsChainedComparisons(t *testing.T) {
	for _, expr := range []string{"a < b < c", "a == b == c", "a < b == c", "a == (b) != c", "x && a <= b > c"} {
		_, diags := Parse("bad", []byte("block f() -> f32 { let r = "+expr+" }"))
		if !strings.Contains(DebugString(diags), "comparisons do not chain") {
			t.Errorf("%q: diagnostics = %q", expr, DebugString(diags))
		}
	}
	wantStmts(t, "let r = (a < b) == c\nlet s = a == (b < c)\nlet u = a < b && c < d",
		"let r = (== (< a b) c)", "let s = (== a (< b c))", "let u = (&& (< a b) (< c d))")
}

func TestParseRejectsInfAsName(t *testing.T) {
	body := func(s string) string { return "block f() -> f32 { " + s + " }" }
	for _, src := range []string{
		body("let inf = x"),
		body("var inf = x"),
		body("for inf in 0..2 { f(x) }"),
		body("let r = sum (inf, w) in zip(i, p) { w }"),
		body("let r = sum (e, inf) in zip(i, p) { e }"),
		`const inf = 1`,
		`param inf: f16[4] @weight("w")`,
		`param w[inf in 0..2]: f16[4] @weight("w")`,
		`state inf: cell f32[4]`,
		`block inf() -> f32 { return x }`,
		`block f(inf: int) -> f32 { return x }`,
		`kernel inf(x: f32) -> f32 { return x }`,
		`pipeline inf(x: f32) -> f32 { return x }`,
		`config inf { a: int = "a" }`,
		`config c { inf: int = "a" }`,
		`config c { k: pattern { inf = "i" } = "k" }`,
	} {
		_, diags := Parse("bad", []byte(src))
		if !strings.Contains(DebugString(diags), `"inf" is a constant`) {
			t.Errorf("%q: diagnostics = %q", src, DebugString(diags))
		}
	}
}

func TestParseParenthesizedIntegerDim(t *testing.T) {
	file := mustParse(t, "block f(x: f32[(4), ((5))]) -> f32 { return x }")
	for i, want := range []string{"4", "5"} {
		d := file.Decls[0].(*BlockDecl).Params[0].Type.Shape[i]
		if d.Text != want || d.Expr != nil {
			t.Errorf("dim %d = %q, %#v", i, d.Text, d.Expr)
		}
	}
}

func TestParseOpenLowSlice(t *testing.T) {
	wantStmts(t, "let a = x[:b]", "let a = x[_:b]")
}
