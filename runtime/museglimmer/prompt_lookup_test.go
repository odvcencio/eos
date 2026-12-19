package museglimmer

import (
	"reflect"
	"testing"
)

func TestLookupDraft(t *testing.T) {
	// Prompt contains "10 20 30 40 50 60 70 80", trailing tokens repeat "10 20 30".
	hist := []int{10, 20, 30, 40, 50, 60, 70, 80, 99, 10, 20, 30}
	got := lookupDraft(hist, 7)
	want := []int{40, 50, 60, 70, 80, 99, 10}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("lookupDraft(3-gram) = %v, want %v", got, want)
	}
	// Fallback to 2-gram match.
	hist2 := []int{5, 6, 7, 8, 9, 1, 6, 7}
	got2 := lookupDraft(hist2, 3)
	want2 := []int{8, 9, 1}
	if !reflect.DeepEqual(got2, want2) {
		t.Fatalf("lookupDraft(2-gram) = %v, want %v", got2, want2)
	}
	// No match returns nil.
	if miss := lookupDraft([]int{1, 2, 3, 4, 5}, 4); miss != nil {
		t.Fatalf("expected nil on miss, got %v", miss)
	}
}
