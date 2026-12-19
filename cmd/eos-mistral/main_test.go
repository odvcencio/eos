package main

import (
	"slices"
	"testing"
)

func TestPromptIDs(t *testing.T) {
	ids, err := promptIDs("1, 0,7", 2, 8, 5)
	if err != nil || !slices.Equal(ids, []int{1, 0, 7}) {
		t.Fatalf("prompt: %v %v", ids, err)
	}
	for _, p := range []string{"-1", "8", "1,2,", "a", "", "1,2,3,4"} {
		if _, err := promptIDs(p, 2, 8, 5); err == nil {
			t.Errorf("accepted %q", p)
		}
	}
	if _, err := promptIDs("0", 0, 8, 5); err == nil {
		t.Fatal("accepted zero tokens")
	}
}
