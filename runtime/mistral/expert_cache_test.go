package mistral

import (
	"slices"
	"testing"
)

func TestCachedDecoderParity(t *testing.T) {
	w := decoderTestWeights(t)
	c := smallDecoderConfig()
	ref, err := NewDecoder(c, w, 4)
	if err != nil {
		t.Fatal(err)
	}
	const expert = 3 * (2 + 2 + 4)
	for _, pages := range []uint64{3, 4, 7} {
		d, err := NewDecoder(c, w, 4)
		if err != nil {
			t.Fatal(err)
		}
		if d.EnableExpertCache(expert*3-1) == nil {
			t.Fatal("accepted undersized budget")
		}
		if err := d.EnableExpertCache(expert * pages); err != nil {
			t.Fatal(err)
		}
		for range 2 {
			ref.Reset()
			d.Reset()
			for _, id := range []int{0, 1, 2, 0} {
				want, err := ref.Step(id)
				if err != nil {
					t.Fatal(err)
				}
				got, err := d.Step(id)
				if err != nil || !slices.Equal(got, want) {
					t.Fatalf("pages=%d token=%d output=%v want=%v error=%v", pages, id, got, want, err)
				}
			}
		}
		st := d.ExpertCacheStats()
		if st.Reserved != pages*expert || st.Routes != 16 || st.Read != (2+16-st.Hits)*expert {
			t.Fatal(st)
		}
		if pages == 7 && st.Hits < 12 || pages == 3 && st.Hits != 0 {
			t.Fatalf("wrong hit count for %d slots: %+v", pages, st)
		}
		if err := d.EnableExpertCache(0); err != nil || d.ExpertCacheStats() != nil {
			t.Fatal("cache not released")
		}
	}
}

func TestExpertCacheRetry(t *testing.T) {
	w := decoderTestWeights(t)
	d, err := NewDecoder(smallDecoderConfig(), w, 2)
	if err != nil {
		t.Fatal(err)
	}
	if err := d.EnableExpertCache(512); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"layers.0.experts.0.w2.weight_scale", "layers.0.shared_experts.w2.weight_scale"} {
		original := w.tensors[name]
		delete(w.tensors, name)
		if _, err := d.Step(0); err == nil || d.Len() != 0 {
			t.Fatalf("%s failed to abort", name)
		}
		w.tensors[name] = original
	}
	if _, err := d.Step(0); err != nil {
		t.Fatal(err)
	}
}
