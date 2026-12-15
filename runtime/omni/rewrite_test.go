package omni

import (
	"bytes"
	"testing"
)

func TestRewriteHybrid(t *testing.T) {
	m, err := Decode(focusArchive(t, nil))
	if err != nil {
		t.Fatal(err)
	}
	docs := func(texts ...string) func(func(string, error) bool) {
		return func(yield func(string, error) bool) {
			for _, s := range texts {
				if !yield(s, nil) {
					return
				}
			}
		}
	}
	var src, want, actual bytes.Buffer
	if _, err = m.WriteHybridIndex(&src, docs("a", "b", "a b")); err != nil {
		t.Fatal(err)
	}
	idx, err := m.OpenIndex(bytes.NewReader(src.Bytes()), int64(src.Len()))
	if err != nil {
		t.Fatal(err)
	}
	if _, err = m.WriteHybridIndex(&want, docs("a b", "1", "a")); err != nil {
		t.Fatal(err)
	}
	n, err := idx.RewriteHybrid(&actual, docs("", "1", ""), map[int64]int64{0: 2, 2: 0})
	if err != nil || n != 3 || !bytes.Equal(want.Bytes(), actual.Bytes()) {
		t.Fatal(n, err)
	}
	for _, bad := range []int64{-1, 3} {
		if _, err = idx.RewriteHybrid(&actual, docs(""), map[int64]int64{0: bad}); err == nil {
			t.Fatal("accepted invalid ordinal")
		}
	}
}
