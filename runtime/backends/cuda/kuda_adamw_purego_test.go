//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"slices"
	"testing"
)

func TestKudaAdamWPackBounds(t *testing.T) {
	m := &ResidentExperts{r: &RoutedQ4{}}
	if m.AdamWPackLimit() != 0 {
		t.Fatal("closed workspace offered packed updates")
	}
	for _, n := range []int{1, 5, 4*kudaAdamWLimit + 4} {
		if m.AdamWUpdatePacked(make([]float32, n), 0.02, 0.9, 0.999, 1e-8, 0.1, 1) == nil {
			t.Fatalf("accepted length %d", n)
		}
	}
	got := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	want := slices.Clone(got)
	if err := m.AdamWUpdate(want[:2], want[6:], want[2:4], want[4:6], 0.02, 0.9, 0.999, 1e-8, 0.1, 0); err != nil {
		t.Fatal(err)
	}
	if err := m.AdamWUpdatePacked(got, 0.02, 0.9, 0.999, 1e-8, 0.1, 0); err != nil || !slices.Equal(got, want) {
		t.Fatalf("closed workspace got %v want %v, %v", got, want, err)
	}
}

func kudaPackState(n int) []float32 {
	data := make([]float32, 4*n)
	copy(data, kudaValues(n, 7))
	copy(data[3*n:], kudaValues(n, 5))
	return data
}

func TestKudaCUDAAdamWPack(t *testing.T) {
	r, ld := kudaWorkspace(t)
	m := ld.model
	if m.AdamWPackLimit() != kudaAdamWLimit {
		t.Fatal("missing pack support")
	}
	sizes := []int{1, 127, 128, 129, 2049, kudaAdamWLimit}
	var buf uint64
	for _, n := range sizes {
		data := kudaPackState(n)
		want := slices.Clone(data)
		for step := 1; step <= 3; step++ {
			if err := m.AdamWUpdatePacked(data, 0.02, 0.9, 0.999, 1e-8, 0.1, step); err != nil {
				t.Fatal(err)
			}
			if err := m.AdamWUpdate(want[:n], want[3*n:], want[n:2*n], want[2*n:3*n], 0.02, 0.9, 0.999, 1e-8, 0.1, step); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(want, data) {
				t.Fatalf("packed state mismatch for size %d step %d", n, step)
			}
			td := m.loopedTrainDevice()
			if td.capParam != 4*kudaAdamWLimit || buf != 0 && buf != td.paramBuf {
				t.Fatal("packed scratch changed")
			}
			buf = td.paramBuf
		}
	}
	if stats := r.Stats(); !stats.KudaAdamW || stats.KudaAdamWPacks != uint64(len(sizes)*3) {
		t.Fatalf("pack count %d", stats.KudaAdamWPacks)
	}
}

func BenchmarkKudaCUDAAdamWPack(b *testing.B) {
	for _, shape := range [][2]int{{32, 1024}, {2, 28672}, {1, 65536}} {
		count, width := shape[0], shape[1]
		for _, packed := range []bool{false, true} {
			b.Run(fmt.Sprintf("tensors=%d/width=%d/packed=%v", count, width, packed), func(b *testing.B) {
				_, ld := kudaWorkspace(b)
				m := ld.model
				n := count * width
				data := kudaPackState(n)
				step := func(i int) error {
					if packed {
						return m.AdamWUpdatePacked(data, 0.01, 0.9, 0.999, 1e-8, 0.03, i)
					}
					for k := 0; k < n; k += width {
						if err := m.AdamWUpdate(data[k:k+width], data[3*n+k:3*n+k+width], data[n+k:n+k+width], data[2*n+k:2*n+k+width], 0.01, 0.9, 0.999, 1e-8, 0.03, i); err != nil {
							return err
						}
					}
					return nil
				}
				if err := step(1); err != nil {
					b.Fatal(err)
				}
				b.ReportAllocs()
				b.ResetTimer()
				for i := range b.N {
					if err := step(i + 2); err != nil {
						b.Fatal(err)
					}
				}
				b.StopTimer()
			})
		}
	}
}
