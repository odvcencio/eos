//go:build linux && (amd64 || arm64)

package cuda

import (
	"math"
	"os"
	"testing"

	"m31labs.dev/eos/runtime/nedo"
)

func TestNeDOCUDACorrectionGuard(t *testing.T) {
	if os.Getenv("EOS_TEST_NEDO_CUDA") != "1" {
		t.Skip("set EOS_TEST_NEDO_CUDA=1")
	}
	cfg := nedo.DefaultConfig(32)
	cfg.KHis, cfg.InputDim = 3, 21
	w, err := nedo.NewDeterministicWeights(cfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	const n = 4096
	p, err := NewNeDOPredictor(w, make([]uint32, n+1), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()

	// The correction kernel normally reads three buffers. Place the
	// non-overlapping regions in one pinned input and copy back just the
	// new history scale. The predictor owns this additional graph too.
	var exec uintptr
	if err := p.r.withContext(func() error {
		var fn uintptr
		if err := routedCUDAError("lookup nedo_correction", p.r.d.function(&fn, p.r.module, "nedo_correction")); err != nil {
			return err
		}
		scale := p.deviceIn + uint64(4*(n*cfg.InputDim+1))
		var err error
		exec, err = p.capture(p.deviceIn, scale, p.hostIn, p.hostOut[:1], func(launch nedoLaunch) {
			launch(fn, 1, 1, 128, p.deviceIn, 0, p.deviceIn, p.deviceIn+4*(16+6*n), n, uint64(cfg.KHis))
		})
		return err
	}); err != nil {
		t.Fatal(err)
	}

	// The four largest squares sum to (1 + 2^-24)^2. Each remaining
	// square is a quarter of one FP64 ulp. Adding them last leaves an
	// exact tie which rounds to 1. Adding them first crosses the midpoint.
	const m = 3 * n
	run := func(reverse bool) float32 {
		clear(p.hostIn)
		p.hostIn[10], p.hostIn[11], p.hostIn[12] = 1e-8, .01, 4
		p.hostIn[16+3*n] = .5 // actual
		pred := p.hostIn[16+6*n : 16+9*n]
		for i := range pred {
			pred[i] = 0x1p-27
		}
		if reverse {
			pred[m-4], pred[m-3], pred[m-2], pred[m-1] = 0x1p-24, 0x1p-12, 0x1p-12, 1
		} else {
			pred[0], pred[1], pred[2], pred[3] = 1, 0x1p-12, 0x1p-12, 0x1p-24
		}
		p.hostIn[16+9*n], p.hostIn[16+9*n+1] = 1, 0 // scale, log
		if err := p.replay(exec); err != nil {
			t.Fatal(err)
		}
		return p.hostOut[0]
	}

	if got := run(false); math.Float32bits(got) != math.Float32bits(0.5) {
		t.Fatalf("scale=%v (%#08x), want 0.5 (%#08x)", got, math.Float32bits(got), math.Float32bits(0.5))
	}
	wantRev := float32(0.5) / math.Nextafter32(1, 2)
	if got := run(true); math.Float32bits(got) != math.Float32bits(wantRev) {
		t.Fatalf("reversed scale=%v (%#08x), want %v (%#08x)", got, math.Float32bits(got), wantRev, math.Float32bits(wantRev))
	}
	if got := run(false); got != .5 {
		t.Fatalf("replayed scale = %v", got)
	}
}

func TestNeDOStageAnalyticalLayout(t *testing.T) {
	n := 2
	c := make([]float32, nedoAnalyticalCtrlFloats(n))
	for i := range c {
		c[i] = -99
	}
	negZero := float32(math.Copysign(0, -1))
	a := nedo.ColliderRecord{A: [4]float32{negZero, 1, 0, 0}, B: [4]float32{0.5, 0, 0, 0}, C: [4]float32{10, 0.3, 0.02, 0}}
	b := nedo.NewSphereCollider([3]float32{1, 2, 3}, 0.25, 20, 0.5, 0.01)
	if !stageAnalyticalColliders(c, n, []nedo.ColliderRecord{a, b}, 0.05, 0.03) {
		t.Fatal("staging rejected valid input")
	}
	base := 16 + 17*n // 50
	if c[base] != 2 || c[base+1] != 0.05 || c[base+2] != 0.03 || c[base+3] != 0 {
		t.Fatalf("header = %v", c[base:base+4])
	}
	if !math.Signbit(float64(c[base+4])) {
		t.Fatal("signed zero not preserved")
	}
	for j := 0; j < 4; j++ {
		if c[base+4+j] != a.A[j] || c[base+8+j] != a.B[j] || c[base+12+j] != a.C[j] ||
			c[base+16+j] != b.A[j] || c[base+20+j] != b.B[j] || c[base+24+j] != b.C[j] {
			t.Fatalf("record order wrong at float %d", j)
		}
	}
	// Common segments untouched (contact-free layout prefix intact).
	if c[0] != -99 || c[16] != -99 || c[base-1] != -99 {
		t.Fatal("staging overwrote common ctrl segments")
	}
}

func TestNeDOStageAnalyticalRejectsAndUpload(t *testing.T) {
	n := 3
	c := make([]float32, nedoAnalyticalCtrlFloats(n))
	for _, cnt := range []int{65, 1000} {
		if stageAnalyticalColliders(c, n, make([]nedo.ColliderRecord, cnt), 0, 0) {
			t.Fatalf("count %d accepted", cnt)
		}
	}
	if got, want := nedoAnalyticalUploadFloats(n, 64), 16+17*n+4+12*64; got != want {
		t.Fatalf("upload64 = %d, want %d", got, want)
	}
	if !stageAnalyticalColliders(c, n, make([]nedo.ColliderRecord, 64), .1, .01) || c[nedoCtrlHeaderOff(n)] != 64 {
		t.Fatal("staging at capacity")
	}
	if !stageAnalyticalColliders(c, n, nil, 0, 0) || c[nedoCtrlHeaderOff(n)] != 0 {
		t.Fatal("stale colliders")
	}
	if stageAnalyticalColliders(c[:nedoCtrlHeaderOff(n)+3], n, nil, 0, 0) {
		t.Fatal("short header accepted")
	}
}
