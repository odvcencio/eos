package codeindex

import (
	"context"
	"errors"
	"testing"
	"time"
)

func TestParseWithEntryContextAndCancellation(t *testing.T) {
	src := []byte("package demo\n\nfunc Add(a, b int) int {\n\treturn a + b\n}\n")
	entry := DetectLanguage("demo.go", src)
	if entry == nil {
		t.Fatal("DetectLanguage(demo.go) returned nil")
	}

	bt, err := ParseWithEntryContext(context.Background(), src, entry)
	if err != nil {
		t.Fatalf("ParseWithEntryContext(Background): %v", err)
	}
	if bt == nil || bt.RootNode() == nil || HasSyntaxError(bt.RootNode()) {
		t.Fatalf("expected clean AST from ParseWithEntryContext")
	}
	bt.Release()

	cancellableCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	bt2, err := ParseWithEntryContext(cancellableCtx, src, entry)
	if err != nil {
		t.Fatalf("ParseWithEntryContext(WithTimeout): %v", err)
	}
	if bt2 == nil || bt2.RootNode() == nil || HasSyntaxError(bt2.RootNode()) {
		t.Fatalf("expected clean AST with cancellable context")
	}
	bt2.Release()

	preCancelled, cancelNow := context.WithCancel(context.Background())
	cancelNow()
	bt3, err := ParseWithEntryContext(preCancelled, src, entry)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled on pre-cancelled context, got err=%v bt=%v", err, bt3)
	}
	if bt3 != nil {
		bt3.Release()
		t.Fatalf("expected nil BoundTree on pre-cancelled context")
	}
}

func TestExtractCodeOutlineMultiLang(t *testing.T) {
	goSrc := []byte(`package store

type Cache[V any] struct {
	items map[string]V
}

func NewCache[V any]() *Cache[V] {
	return &Cache[V]{items: map[string]V{}}
}

func (c *Cache[V]) Get(key string) (V, bool) {
	v, ok := c.items[key]
	return v, ok
}
`)
	goEntry := DetectLanguage("cache.go", goSrc)
	goOutline, err := ExtractCodeOutline(goSrc, goEntry)
	if err != nil {
		t.Fatalf("ExtractCodeOutline(go): %v", err)
	}
	if len(goOutline) == 0 {
		t.Fatal("expected non-empty Go outline")
	}

	var foundNewCache, foundGet bool
	for _, sym := range goOutline {
		if sym.Name == "NewCache" && sym.Kind == "function" {
			foundNewCache = true
		}
		if sym.Name == "Get" && sym.Kind == "method" {
			foundGet = true
			if sym.Owner != "Cache" {
				t.Fatalf("expected Go method Get Owner=\"Cache\", got %q", sym.Owner)
			}
		}
	}
	if !foundNewCache || !foundGet {
		t.Fatalf("missing expected Go outline symbols (NewCache=%v, Get=%v): %+v", foundNewCache, foundGet, goOutline)
	}

	pySrc := []byte(`class RateLimiter:
    def allow(self, cost: int) -> bool:
        return cost > 0

def helper(x: int) -> int:
    return x + 1
`)
	pyEntry := DetectLanguage("limiter.py", pySrc)
	pyOutline, err := ExtractCodeOutline(pySrc, pyEntry)
	if err != nil {
		t.Fatalf("ExtractCodeOutline(python): %v", err)
	}
	var foundClass, foundMethod, foundHelper bool
	for _, sym := range pyOutline {
		if sym.Name == "RateLimiter" && sym.Kind == "class" {
			foundClass = true
			for _, child := range sym.Children {
				if child.Name == "allow" && (child.Kind == "function" || child.Kind == "method") {
					foundMethod = true
				}
			}
		}
		if sym.Name == "helper" && sym.Kind == "function" {
			foundHelper = true
		}
	}
	if !foundClass || !foundMethod || !foundHelper {
		t.Fatalf("missing Python outline symbols (class=%v, method=%v, helper=%v): %+v",
			foundClass, foundMethod, foundHelper, pyOutline)
	}
}

func TestExtractSemanticSpansFactsAndFallback(t *testing.T) {
	cases := []struct {
		name      string
		filename  string
		src       string
		wantKinds []string
		wantNames []string
	}{
		{
			name:     "go_facts",
			filename: "service.go",
			src: `package service

type Config struct {
	TimeoutMs int
}

func RunTask(cfg Config, retries int) int {
	return computeNext(cfg.TimeoutMs, retries)
}
`,
			wantKinds: []string{"type_name", "declaration", "signature", "parameter", "call_arg", "call"},
			wantNames: []string{"Config", "TimeoutMs", "RunTask", "cfg", "retries", "computeNext"},
		},
		{
			name:     "python_facts",
			filename: "worker.py",
			src: `class JobRunner:
    limit: int = 10

    def run(self, job_id: str, dry_run: bool = False) -> int:
        return execute_job(job_id, dry_run)
`,
			wantKinds: []string{"type_name", "signature", "parameter", "call_arg", "call"},
			wantNames: []string{"JobRunner", "run", "job_id", "execute_job"},
		},
		{
			name:     "typescript_facts",
			filename: "client.ts",
			src: `export interface RequestOpts {
  retries: number;
}

export function sendRequest(url: string, opts: RequestOpts): number {
  return dispatchFetch(url, opts.retries);
}
`,
			wantKinds: []string{"type_name", "signature", "parameter", "call_arg", "call"},
			wantNames: []string{"RequestOpts", "sendRequest", "url", "dispatchFetch"},
		},
		{
			name:     "rust_fallback",
			filename: "lib.rs",
			src: `pub struct Vec2 {
    pub x: i32,
}

pub fn norm_sq(v: Vec2) -> i32 {
    dot_self(v.x, v.x)
}
`,
			wantKinds: []string{"type_name", "signature", "call", "call_arg"},
			wantNames: []string{"Vec2", "norm_sq", "dot_self"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			src := []byte(tc.src)
			entry := DetectLanguage(tc.filename, src)
			if entry == nil {
				t.Fatalf("DetectLanguage(%s) returned nil", tc.filename)
			}
			tree, err := entry.ParseContext(context.Background(), src)
			if err != nil {
				t.Fatalf("ParseContext: %v", err)
			}
			defer tree.Release()

			spans, err := ExtractSemanticSpans(tree, entry, src)
			if err != nil {
				t.Fatalf("ExtractSemanticSpans: %v", err)
			}
			if len(spans) == 0 {
				t.Fatalf("expected non-empty semantic spans")
			}

			seenKinds := map[string]bool{}
			seenNames := map[string]bool{}
			for i, sp := range spans {
				if sp.StartByte >= sp.EndByte || int(sp.EndByte) > len(src) {
					t.Fatalf("invalid byte span %+v (len=%d)", sp, len(src))
				}
				if i > 0 {
					prev := spans[i-1]
					if sp.StartByte < prev.StartByte || (sp.StartByte == prev.StartByte && sp.EndByte < prev.EndByte) {
						t.Fatalf("spans not sorted: %+v before %+v", prev, sp)
					}
				}
				seenKinds[sp.Kind] = true
				if sp.Name != "" {
					seenNames[sp.Name] = true
				}
			}
			for _, wk := range tc.wantKinds {
				if !seenKinds[wk] {
					t.Fatalf("missing semantic span kind %q in %v (spans=%+v)", wk, seenKinds, spans)
				}
			}
			for _, wn := range tc.wantNames {
				if !seenNames[wn] {
					t.Fatalf("missing semantic span name %q in %v (spans=%+v)", wn, seenNames, spans)
				}
			}
		})
	}
}
