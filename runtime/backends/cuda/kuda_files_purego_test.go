//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"math"
	"os"
	"testing"

	eos "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
)

// A local adapter is sufficient to check both products. The base model
// is not needed and the inputs here are fixed, not generated text.
func TestKudaCUDAAdapterFile(t *testing.T) {
	path := os.Getenv("EOS_TEST_KUDA_Q4_ADAPTER")
	if path == "" {
		t.Skip("set EOS_TEST_KUDA_Q4_ADAPTER to a v3 Q4 adapter")
	}
	t.Setenv("EOS_KUDA", "1")
	m := newLoopedTestVocab(t, "q4", 8, 1, 8)
	adapter, err := eos.LoadMoENeedleV3(path)
	if err != nil {
		t.Fatal(err)
	}
	checkKudaPackedProjections(t, m, adapter.Weights)
}

// Use the same validated MLL loader as the decoder. Exercise Q4 matrix
// views directly, without materializing any dense weight on the device.
func TestKudaCUDAMLLProjections(t *testing.T) {
	path := os.Getenv("EOS_TEST_KUDA_Q4_MLL")
	if path == "" {
		t.Skip("set EOS_TEST_KUDA_Q4_MLL to a Q4 decoder package")
	}
	t.Setenv("EOS_KUDA", "all")
	m := newLoopedTestGPU(t, "fp32", 8, 1)
	r, ld := m.r, m.loopedDevice()
	pkg, err := eos.LoadPretrainedLMPackage(path)
	if err != nil {
		t.Fatal(err)
	}
	// Reuse one staging area for the largest projection.
	type projection struct {
		layer int
		w     *eos.LinearWeight
	}
	var jobs []projection
	var bytes, rows, cols int
	for i, l := range pkg.Model.Layers {
		for _, w := range []*eos.LinearWeight{l.QProj, l.KProj, l.VProj, l.OProj, l.GateProj, l.UpProj, l.DownProj} {
			if w == nil || w.Format != eos.WeightFormatQ4 || w.Cols%64 != 0 || w.GroupSize != backend.RoutedQ4GroupSize {
				continue
			}
			jobs = append(jobs, projection{i, w})
			bytes = max(bytes, int(w.MemoryBytes()))
			rows = max(rows, w.Rows)
			cols = max(cols, w.Cols)
		}
	}
	if len(jobs) == 0 {
		t.Fatal("no compatible packed Q4 projections")
	}
	err = r.withContext(func() error {
		weight, err := ld.allocBytes(bytes)
		if err != nil {
			return err
		}
		x, err := ld.uploadF32Slice(kudaValues(cols, 11))
		if err != nil {
			return err
		}
		out, err := ld.allocFloats(rows)
		if err != nil {
			return err
		}
		for i, job := range jobs {
			w := job.w
			if err := ld.uploadBytes(weight, w.Q4); err != nil {
				return err
			}
			if err := ld.uploadF32(weight+uint64(len(w.Q4)), w.Scales); err != nil {
				return err
			}
			var want []float32
			for _, kuda := range []bool{false, true} {
				r.kuda.standalone = kuda
				r.stats.KudaQ4Matvec = false
				if err := ld.launchQ4Matvec(weight, x, out, w.Rows, w.Cols, 0); err != nil {
					return err
				}
				if r.stats.KudaQ4Matvec != kuda {
					return fmt.Errorf("unexpected fallback on projection %d", i)
				}
				got, err := ld.downloadF32(w.Rows, out)
				if err != nil {
					return err
				}
				if !kuda {
					want = got
					continue
				}
				for j, v := range got {
					if math.Float32bits(v) != math.Float32bits(want[j]) {
						return fmt.Errorf("layer %d projection %d row %d: %v != %v", job.layer, i, j, v, want[j])
					}
				}
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s: %d packed matrices, %d bytes of weight scratch", pkg.ModelName, len(jobs), bytes)
}
