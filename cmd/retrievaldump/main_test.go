package main

import (
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

func TestTensorRows(t *testing.T) {
	tensor := &backend.Tensor{Shape: []int{2, 2}, F32: []float32{1, 2, 3, 4}}
	rows, err := tensorRows(tensor, 2)
	if err != nil || rows[1][0] != 3 {
		t.Fatalf("rows=%v err=%v", rows, err)
	}
	if _, err := tensorRows(tensor, 1); err == nil {
		t.Fatal("expected row count validation")
	}
	if _, err := tensorRows(nil, 1); err == nil {
		t.Fatal("expected nil validation")
	}
}

func TestRetrievalHelpers(t *testing.T) {
	if got := buildText(beirDoc{Title: "Title", Text: "body"}); got != "Title body" {
		t.Fatal(got)
	}
	if got := firstN("a\nb", 20); got != "a b" {
		t.Fatal(got)
	}
	if got := dot(normalize([]float32{3, 4}), normalize([]float32{3, 4})); got < .999 || got > 1.001 {
		t.Fatal(got)
	}
}
