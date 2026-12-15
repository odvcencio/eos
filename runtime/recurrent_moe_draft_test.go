package eosruntime

import (
	"slices"
	"testing"
)

func TestRecurrentMoEPromptDraftUsesEarlierContinuation(t *testing.T) {
	for _, test := range []struct {
		name    string
		history []int32
		limit   int
		want    []int32
	}{
		{"no repeat", []int32{1, 2, 3, 4, 5, 6}, 4, nil},
		{"limit", []int32{1, 2, 3, 4, 5, 6, 7, 1, 2, 3}, 2, []int32{4, 5}},
		{"most recent", []int32{0, 1, 2, 3, 4, 6, 1, 2, 3, 5, 7, 1, 2, 3}, 1, []int32{5}},
		{"longest", []int32{0, 1, 2, 3, 4, 1, 2, 3, 5, 0, 1, 2, 3}, 1, []int32{4}},
		{"overlap", []int32{1, 1, 1, 1}, 4, []int32{1}},
	} {
		t.Run(test.name, func(t *testing.T) {
			if got := recurrentMoEPromptDraft(test.history, test.limit); !slices.Equal(got, test.want) {
				t.Fatalf("draft %v, want %v", got, test.want)
			}
		})
	}
}
