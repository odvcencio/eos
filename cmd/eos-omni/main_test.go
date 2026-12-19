package main

import (
	"bytes"
	"flag"
	"io"
	"m31labs.dev/eos/runtime/omni"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestModelRequired(t *testing.T) {
	for _, args := range [][]string{nil, {"--model", "missing.pyz"}, {"--not-a-flag"}} {
		if err := run(args, bytes.NewReader(nil), io.Discard, io.Discard); err == nil {
			t.Fatalf("accepted %v", args)
		}
	}
	if err := run([]string{"--help"}, bytes.NewReader(nil), io.Discard, io.Discard); err != flag.ErrHelp {
		t.Fatal(err)
	}
}

func TestIndexOptions(t *testing.T) {
	for _, rest := range [][]string{
		{"--write-index", "a", "--tokens"},
		{"--exact"}, {"--exact", "--write-index", "a"}, {"--hybrid"}, {"--hybrid", "--search-index", "a"},
		{"--write-index", "a", "--search-index", "b"},
		{"--search-index", "a", "--top", "0"},
		{"--search-index", "a", "--tokens"},
		{"--search-index="}, {"--write-index="}, {"--top", "1"},
	} {
		err := run(append([]string{"--model", "missing"}, rest...), strings.NewReader(""), io.Discard, io.Discard)
		if err == nil || !strings.Contains(err.Error(), "choose one mode") {
			t.Fatal(rest, err)
		}
	}
}

func TestIndexInputs(t *testing.T) {
	for _, args := range [][]string{nil, {"a", "", "b"}} {
		var got []string
		for s, err := range inputs(args, strings.NewReader("a\n\nb")) {
			if err != nil {
				t.Fatal(err)
			}
			got = append(got, s)
		}
		if !slices.Equal(got, []string{"a", "", "b"}) {
			t.Fatal(got)
		}
	}
	dest := filepath.Join(t.TempDir(), "existing")
	if err := os.WriteFile(dest, []byte("keep"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := writeIndex((&omni.Model{}).WriteIndex, dest, nil, io.Discard); err == nil {
		t.Fatal("overwrote")
	}
	if b, err := os.ReadFile(dest); err != nil || string(b) != "keep" {
		t.Fatal(b, err)
	}
	if err := writeIndex((&omni.Model{}).WriteIndex, dest+"-other", nil, io.Discard); err == nil {
		t.Fatal("invalid model")
	}
	if dir, err := os.ReadDir(filepath.Dir(dest)); err != nil || len(dir) != 1 {
		t.Fatal(dir, err)
	}
}
