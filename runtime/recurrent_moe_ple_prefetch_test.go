package eosruntime

import (
	"errors"
	"slices"
	"testing"
)

func TestRecurrentMoEPLEPrefetchSkipsOnlyResidentRows(t *testing.T) {
	const prefix = "model.language_model.layers.2.ple.ple_embedding.ngram_embedding."
	a := RecurrentMoETensorRow{Tensor: prefix + "shard_0.weight", Index: 37}
	b := RecurrentMoETensorRow{Tensor: prefix + "shard_1.weight", Index: a.Index}
	c := RecurrentMoETensorRow{Tensor: a.Tensor, Index: a.Index + 1}
	// One row fits. A new row evicts the first one.
	store := newRecurrentMoEEmbeddingCacheStore(768)
	if store.wrapPrefetch(nil) != nil {
		t.Fatal("enabled prefetch on an offline reader")
	}
	var reads []RecurrentMoETensorRow
	read := store.wrap(func(name string, index *int64) (SafeTensorData, error) {
		reads = append(reads, RecurrentMoETensorRow{Tensor: name, Index: *index})
		return SafeTensorData{Name: name, Shape: []int64{128}, DType: "BF16", Bytes: make([]byte, 256)}, nil
	})
	touch := func(row RecurrentMoETensorRow) {
		t.Helper()
		if _, err := read(row.Tensor, &row.Index); err != nil {
			t.Fatal(err)
		}
	}
	var staged []RecurrentMoETensorRow
	var calls int
	var failure error
	stage := store.wrapPrefetch(func(rows []RecurrentMoETensorRow) error {
		calls++
		staged = slices.Clone(rows)
		return failure
	})
	touch(a)
	if err := stage([]RecurrentMoETensorRow{a, a}); err != nil || calls != 0 {
		t.Fatalf("fully cached rows triggered %d calls, err %v", calls, err)
	}
	if err := stage([]RecurrentMoETensorRow{a, b, a, c}); err != nil || calls != 1 || !slices.Equal(staged, []RecurrentMoETensorRow{b, c}) {
		t.Fatalf("mixed rows staged %v in %d calls, err %v", staged, calls, err)
	}
	touch(b)
	failure = errors.New("staging failed")
	if err := stage([]RecurrentMoETensorRow{b, a}); !errors.Is(err, failure) || !slices.Equal(staged, []RecurrentMoETensorRow{a}) {
		t.Fatalf("evicted row staged %v, err %v", staged, err)
	}
	touch(a)
	if !slices.Equal(reads, []RecurrentMoETensorRow{a, b, a}) {
		t.Fatalf("underlying reads = %v", reads)
	}
}
