package eosfind

import (
	"bytes"
	"encoding/json"
	"os"
	"os/exec"
	"strings"
	"testing"
)

func TestServe(t *testing.T) {
	t.Chdir(t.TempDir())
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	if err := exec.Command("git", "init", "-q").Run(); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile("sample.go", []byte("package p\nfunc LocalSymbol(){}"), 0600); err != nil {
		t.Fatal(err)
	}
	in := `{
{"jsonrpc":"2.0","id":1,"method":"initialize"}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"find","arguments":{"query":"LocalSymbol","dir":"/"}}}
{"jsonrpc":"2.0","id":"ok","method":"tools/call","params":{"name":"find","arguments":{"query":"--dir LocalSymbol"}}}
`
	var out bytes.Buffer
	if err := Serve(strings.NewReader(in), &out); err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 5 {
		t.Fatal(out.String())
	}
	for i, want := range []string{"-32700", "protocolVersion", "readOnlyHint", "-32602", "sample.go"} {
		if !json.Valid([]byte(lines[i])) || !strings.Contains(lines[i], want) {
			t.Fatal(lines[i])
		}
	}
}
