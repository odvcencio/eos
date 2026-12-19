package mistral

import (
	"errors"
	"slices"
	"testing"
)

// Check scheduler lifetime and byte accounting even in CPU-only CI.
type expertTestDevice struct {
	Device
	allocations map[uint64]int
	next        uint64
	failAt      uint64
}

func (f *expertTestDevice) Upload(p []byte) (uint64, error) {
	f.next++
	if f.next == f.failAt {
		return 0, errors.New("injected upload failure")
	}
	f.allocations[f.next] = len(p)
	return f.next, nil
}
func (f *expertTestDevice) Replace(id uint64, p []byte) error {
	if f.allocations[id] != len(p) {
		return errors.New("invalid replacement")
	}
	return nil
}
func (f *expertTestDevice) Free(id uint64) error {
	if _, ok := f.allocations[id]; !ok {
		return errors.New("stale handle")
	}
	delete(f.allocations, id)
	return nil
}
func (f *expertTestDevice) MatVec(id uint64, format, rows, cols, groups int, gain float32, x []float32) ([]float32, error) {
	if f.allocations[id] == 0 || len(x) != cols || groups != 1 || rows != 2 || format != 3 || gain != .5 {
		return nil, errors.New("invalid packed weight")
	}
	return make([]float32, rows), nil
}

func TestGPUExpertPinsAndFailure(t *testing.T) {
	c, w := smallDecoderConfig(), decoderTestWeights(t)
	c.MoE.ExpertsPerToken = 2
	f := &expertTestDevice{allocations: make(map[uint64]int), failAt: 2}
	d, err := NewGPUDecoder(c, w, 2, f, 0, 12)
	if err != nil {
		t.Fatal(err)
	}
	run := func(scores []float32, order []int) (err error) {
		t.Helper()
		b, err := d.gpu.beginExperts(w, 0, "layers.0", scores, nil)
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, b.finish()) }()
		if !slices.Equal(b.selection.order, order) {
			t.Fatalf("order %v, want %v", b.selection.order, order)
		}
		for _, j := range order {
			for _, kind := range []string{"gate", "up", "down"} {
				if _, err = b.project(w, b.selection.ids[j], kind, []float32{1, 1}); err != nil {
					return err
				}
			}
		}
		return nil
	}
	first := []float32{1, 0}
	if err = run(first, []int{0, 1}); err == nil {
		t.Fatal("missing upload error")
	}
	if err = run(first, []int{0, 1}); err != nil {
		t.Fatal(err)
	}
	st := d.DeviceStats()
	if st.ExpertBytes != 12 || st.ExpertHits != 0 || st.ScratchBytes != 4 || len(f.allocations) != 4 {
		t.Fatalf("bad retry %+v", st)
	}
	// Expert zero is needed last. Its pinned slot survives a miss for
	// expert one despite a capacity of only one complete expert.
	if err = run([]float32{0, 1}, []int{1, 0}); err != nil {
		t.Fatal(err)
	}
	after := d.DeviceStats()
	if after.ExpertHits != 3 || after.Uploaded-st.Uploaded != 12 || len(f.allocations) != 4 {
		t.Fatalf("bad pin %+v", after)
	}
}

func TestGPUExpertBatchLifetime(t *testing.T) {
	c, w := smallDecoderConfig(), decoderTestWeights(t)
	f := &expertTestDevice{allocations: make(map[uint64]int)}
	d, err := NewGPUDecoder(c, w, 2, f, 0, 12)
	if err != nil {
		t.Fatal(err)
	}
	begin := func() (*deviceBatch, error) {
		return d.gpu.beginExperts(w, 0, "layers.0", []float32{1, 0}, nil)
	}
	first, err := begin()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := begin(); err == nil {
		t.Fatal("overlapping staging buffers")
	}
	if err := first.finish(); err != nil {
		t.Fatal(err)
	}
	second, err := begin()
	if err != nil {
		t.Fatal(err)
	}
	if err := first.finish(); err != nil {
		t.Fatal(err)
	}
	if _, err := first.project(w, 0, "gate", []float32{1, 1}); err == nil {
		t.Fatal("released batch still accesses live slots")
	}
	if _, err := second.project(w, 0, "gate", []float32{1, 1}); err != nil {
		t.Fatal(err)
	}
	if err := second.finish(); err != nil {
		t.Fatal(err)
	}
}

func BenchmarkGPUExpertBatchAllocations(b *testing.B) {
	c, w := smallDecoderConfig(), decoderTestWeights(b)
	f := &expertTestDevice{allocations: make(map[uint64]int)}
	d, err := NewGPUDecoder(c, w, 2, f, 0, 12)
	if err != nil {
		b.Fatal(err)
	}
	scores := []float32{1, 0}
	// Benchmark a resident hit without disk reads or GPU launches.
	batch, err := d.gpu.beginExperts(w, 0, "layers.0", scores, nil)
	if err != nil {
		b.Fatal(err)
	}
	for _, kind := range []string{"gate", "up", "down"} {
		if _, err := batch.project(w, 0, kind, []float32{1, 1}); err != nil {
			b.Fatal(err)
		}
	}
	if err := batch.finish(); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		batch, err := d.gpu.beginExperts(w, 0, "layers.0", scores, nil)
		if err != nil {
			b.Fatal(err)
		}
		if err := batch.finish(); err != nil {
			b.Fatal(err)
		}
	}
}

func TestGPUExpertReadAbort(t *testing.T) {
	c, w := smallDecoderConfig(), decoderTestWeights(t)
	f := &expertTestDevice{allocations: make(map[uint64]int)}
	d, err := NewGPUDecoder(c, w, 2, f, 0, 12)
	if err != nil {
		t.Fatal(err)
	}
	for n := range 2 {
		batch, err := d.gpu.beginExperts(w, 0, "missing", []float32{1, 0}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if _, err = batch.project(w, 0, "gate", []float32{1, 1}); err == nil {
			t.Fatal("accepted missing weights")
		}
		if err = batch.finish(); err != nil {
			t.Fatal(err)
		}
		if d.DeviceStats().ExpertHits != 0 || len(f.allocations) != 0 {
			t.Fatalf("partial fill published on attempt %d", n)
		}
	}
}
