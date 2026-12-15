package main

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestNeedleLMSourceIdentity(t *testing.T) {
	dir := t.TempDir()
	if _, err := sourceID(dir); err == nil {
		t.Fatal("accepted missing source")
	}
	var parts []byte
	for i, name := range []string{"config.json", "tokenizer.json", "model.safetensors"} {
		content := []byte{0, byte(i), 255}
		if err := os.WriteFile(filepath.Join(dir, name), content, 0600); err != nil {
			t.Fatal(err)
		}
		sum := sha256.Sum256(content)
		parts = append(parts, sum[:]...)
	}
	want := fmt.Sprintf("sha256:%x", sha256.Sum256(parts))
	for _, src := range []string{dir, dir + "/"} {
		if got, err := sourceID(src); err != nil || got != want {
			t.Fatalf("digest for %q = %q, %v, want %q", src, got, err, want)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), []byte("changed"), 0600); err != nil {
		t.Fatal(err)
	}
	if got, err := sourceID(dir); err != nil || got == want {
		t.Fatalf("tokenizer change was missed: %v %v", got, err)
	}
}

func TestNeedleLMCliInvalidFlags(t *testing.T) {
	var help bytes.Buffer
	if err := run([]string{"--help"}, strings.NewReader(""), &help); err != nil || !strings.Contains(help.String(), "ask --help") {
		t.Fatalf("unexpected help: %q %v", help.String(), err)
	}
	for _, args := range [][]string{
		{}, {"unknown"}, {"ask"}, {"pack"},
		{"ask", "--bundle", "missing", "--jsonl", "--question", "why"},
		{"ask", "--bundle", "missing"},
		{"pack", "--source", "a", "--out", "b", "--group-size", "0"},
	} {
		var buf bytes.Buffer
		err := run(args, strings.NewReader(""), &buf)
		if err == nil || buf.Len() != 0 || (!strings.Contains(err.Error(), "usage:") && !strings.Contains(err.Error(), "unknown command")) {
			t.Errorf("%v did not fail before I/O: %v %q", args, err, buf.String())
		}
	}
}

func TestNeedleLMAdapterRoots(t *testing.T) {
	first, second, empty := t.TempDir(), t.TempDir(), t.TempDir()
	want := []string{filepath.Join(first, "a"), filepath.Join(first, "b"), filepath.Join(second, "c")}
	for _, path := range want {
		if err := os.Mkdir(path, 0700); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(empty, "metrics.json"), []byte("{}"), 0600); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct{ roots, expected []string }{
		{nil, nil}, {[]string{first}, want[:2]}, {[]string{first, second}, want},
	} {
		dirs, err := adapterDirs(tc.roots)
		if err != nil || !slices.Equal(dirs, tc.expected) {
			t.Errorf("adapterDirs(%v) = %v, %v", tc.roots, dirs, err)
		}
	}
	for _, pair := range [][2]string{{empty, first}, {first, empty}, {first, first + "/"}, {first, ""}} {
		var buf bytes.Buffer
		err := pack([]string{"--source", "unused", "--out", "unused", "--adapters", pair[0], "--adapters", pair[1]}, &buf)
		if err == nil || !strings.Contains(err.Error(), "adapter") || buf.Len() != 0 {
			t.Errorf("unexpected result for %v: %v", pair, err)
		}
	}
}

func TestNeedleLMPackAtomicFailure(t *testing.T) {
	root := t.TempDir()
	src := filepath.Join(root, "source")
	if err := os.Mkdir(src, 0700); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"config.json", "tokenizer.json", "model.safetensors"} {
		if err := os.WriteFile(filepath.Join(src, name), []byte("malformed"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	target := filepath.Join(root, "new")
	for _, dest := range []string{src, src + "/", target + "/"} {
		var buf bytes.Buffer
		err := run([]string{"pack", "--source", src, "--out", dest}, strings.NewReader(""), &buf)
		if err == nil || buf.Len() != 0 {
			t.Fatalf("unexpected success %q", dest)
		}
	}
	if files, err := os.ReadDir(root); err != nil || len(files) != 1 || files[0].Name() != "source" {
		t.Fatalf("partial output: %v %v", files, err)
	}
	if data, err := os.ReadFile(filepath.Join(src, "config.json")); err != nil || string(data) != "malformed" {
		t.Fatal("existing data changed")
	}
}
