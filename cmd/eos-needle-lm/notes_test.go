package main

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	eos "m31labs.dev/eos/runtime"
)

func noteFile(t *testing.T, body string) string {
	t.Helper()
	file := filepath.Join(t.TempDir(), "notes.jsonl.gz")
	var b bytes.Buffer
	w := gzip.NewWriter(&b)
	if _, err := w.Write([]byte(body)); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(file, b.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	return file
}

func TestNoteRetrieval(t *testing.T) {
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	for i, q := range []string{"fox red scarf", "fox red scarf", "red fox scarf", "red fox scarf"} {
		if err := enc.Encode([2]string{q, fmt.Sprint(i)}); err != nil {
			t.Fatal(err)
		}
	}
	for i := 0; i < 60; i++ {
		if err := enc.Encode([2]string{fmt.Sprintf("a spare record number %d", i), "forbidden"}); err != nil {
			t.Fatal(err)
		}
	}
	n, err := openNotes(noteFile(t, b.String()))
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		q   string
		ids []int
	}{
		{"red FOX", []int{2, 3, 0}},
		{"Red, fox?", []int{2, 3, 0}},
		{"red red RED", []int{0, 1, 2}},
		{"fox RED", []int{0, 1, 2}},
		{"fox missing red", []int{0, 1, 2}},
		{"forbidden", nil},
		{"a spare record", nil},
	} {
		if got := n.search(tc.q); !slices.Equal(got, tc.ids) {
			t.Errorf("%q got %v, want %v", tc.q, got, tc.ids)
		}
	}
	r := eos.NeedleLMRequest{Question: "red fox"}
	ids, err := n.augment(&r)
	if err != nil || len(ids) != 3 || r.Use != "facts" || r.Context != "Q: red fox scarf A: 2\nQ: red fox scarf A: 3\nQ: fox red scarf A: 0" {
		t.Fatalf("%+v %v", r, err)
	}
	r = eos.NeedleLMRequest{Question: "unseen", Use: "base"}
	if _, err = n.augment(&r); err != nil || r.Context != "No notes." || r.Use != "base" {
		t.Fatalf("%+v %v", r, err)
	}
	for _, bad := range []eos.NeedleLMRequest{{Context: "user content"}, {Use: "reader"}, {Question: strings.Repeat("a", 4097)}} {
		if _, err = n.augment(&bad); err == nil {
			t.Errorf("unexpected success %+v", bad)
		}
	}
}

func TestNoteChoice(t *testing.T) {
	book := notes{rows: [][2]string{{"Q0", "first"}, {"Q1", "second"}, {"Q2", "third"}}}
	for _, tc := range []struct{ raw, stop, answer string }{
		{"B", "eos_token", "third"}, {"A", "eos_token", "second"},
		{"D", "eos_token", ""}, {"C", "eos_token", ""}, {"AB", "eos_token", ""},
		{"", "eos_token", ""}, {"a", "eos_token", ""}, {"A", "max_tokens", ""},
	} {
		r := result{NeedleLMResponse: eos.NeedleLMResponse{Answer: tc.raw, StopReason: tc.stop}, NoteIDs: []int{1, 2}}
		book.extract(&r, "choose")
		if r.Answer != tc.answer || r.Choice != tc.raw || (r.Answer == "") != (r.StopReason == "invalid_choice") {
			t.Fatalf("%+v yields %+v", tc, r)
		}
	}
}

func TestSelectiveReader(t *testing.T) {
	book := notes{rows: [][2]string{{"Q0", "first"}}}
	for _, tc := range []struct{ mode, raw, stop, answer, want string }{
		{"verify", "?", "eos_token", "", "abstained"},
		{"verify", "?", "max_tokens", "", "invalid_choice"},
		{"verify", "A", "eos_token", "first", "eos_token"},
		{"verify", "B", "eos_token", "", "invalid_choice"},
		{"verify", "??", "eos_token", "", "invalid_choice"},
		{"choose", "?", "eos_token", "", "invalid_choice"},
	} {
		r := result{NeedleLMResponse: eos.NeedleLMResponse{Answer: tc.raw, StopReason: tc.stop}, NoteIDs: []int{0}}
		book.extract(&r, tc.mode)
		if r.Choice != tc.raw || r.Answer != tc.answer || r.StopReason != tc.want {
			t.Errorf("%+v yields %+v", tc, r)
		}
	}
}

func TestNoteIntegrity(t *testing.T) {
	for _, s := range []string{"", "null", "[]", `["","a"]`, `["a", "b", "c"]`, `["a","<|user|>"]`, `["q","a"]{}`, `["x","a\nb"]`, strings.Repeat("x", 8193)} {
		if _, err := openNotes(noteFile(t, s)); err == nil {
			t.Fatalf("unexpected success for %.50q", s)
		}
	}
	file := noteFile(t, `["one two three","answer"]`)
	b, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(file, b[:len(b)-4], 0600); err != nil {
		t.Fatal(err)
	}
	if _, err = openNotes(file); err == nil {
		t.Fatal("truncated stream was accepted")
	}
}
