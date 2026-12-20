//go:build linux && (amd64 || arm64)

package cuda

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/moecache"
)

func mdmaE2M1(n byte) float64 {
	lut := [16]float64{0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6}
	return lut[n&15]
}

func mdmaScale(s byte, format int) float64 {
	if format == 3 {
		e, m := s>>3, s&7
		if e == 0 {
			return float64(m) * 0.001953125
		}
		return (1.0 + float64(m)*0.125) * math.Ldexp(1.0, int(e)-7)
	}
	if s == 0 {
		return math.Ldexp(1.0, -126)
	}
	return math.Ldexp(1.0, int(s)-127)
}

func mdmaPack(rng *rand.Rand, format, rows, cols int) ([]byte, []float64) {
	stride := (cols + 1) / 2
	shift := 4
	if format == 4 {
		shift = 5
	}
	sStride := 1 + ((cols - 1) >> shift)
	p := make([]byte, rows*stride+rows*sStride)
	ref := make([]float64, rows*cols)
	for r := 0; r < rows; r++ {
		for c := 0; c < stride; c++ {
			p[r*stride+c] = byte(rng.Intn(256))
		}
		for g := 0; g < sStride; g++ {
			if format == 3 {
				if g < 8 {
					p[rows*stride+r*sStride+g] = byte(g)
				} else {
					p[rows*stride+r*sStride+g] = byte(0x28 + rng.Intn(0x20))
				}
			} else {
				p[rows*stride+r*sStride+g] = byte(0x78 + rng.Intn(8))
			}
		}
		for c := 0; c < cols; c++ {
			bv := p[r*stride+c/2]
			nib := bv & 15
			if c&1 == 1 {
				nib = bv >> 4
			}
			ref[r*cols+c] = mdmaE2M1(nib) * mdmaScale(p[rows*stride+r*sStride+(c>>shift)], format)
		}
	}
	return p, ref
}

func mdmaMatVecRef(w []float64, rows, cols int, mul float64, x []float32) []float64 {
	out := make([]float64, rows)
	for r := 0; r < rows; r++ {
		var s float64
		for c := 0; c < cols; c++ {
			s += w[r*cols+c] * float64(x[c])
		}
		out[r] = s * mul
	}
	return out
}

func TestMistralDMASplitJoinParity(t *testing.T) {
	p, err := NewMistralProjector(0)
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer p.Close()

	rng := rand.New(rand.NewSource(2026))
	for _, tc := range []struct {
		name               string
		format, dim, hid   int
		topK               int
		clamp              float32
	}{
		{"NVFP4_Small4", 3, 128, 256, 4, 0},
		{"MXFP4_Nano", 4, 128, 256, 4, 10.0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const nExperts = 12
			type expData struct {
				gu, dn       []byte
				w1r, w3r, w2 []float64
				gain         [3]float32
			}
			exps := make([]expData, nExperts)
			for i := range exps {
				w1, w1r := mdmaPack(rng, tc.format, tc.hid, tc.dim)
				w2, w2r := mdmaPack(rng, tc.format, tc.dim, tc.hid)
				var e expData
				e.w1r, e.w2, e.dn = w1r, w2r, w2
				if tc.format == 3 {
					w3, w3r := mdmaPack(rng, tc.format, tc.hid, tc.dim)
					e.w3r = w3r
					e.gu = append(append([]byte(nil), w1...), w3...)
					e.gain = [3]float32{0.85, 0.9, 0.75}
				} else {
					e.gu = w1
					e.gain = [3]float32{1.0, 0, 1.0}
				}
				exps[i] = e
			}
			guSize := len(exps[0].gu)
			dnSize := len(exps[0].dn)
			expBytes := uint64(guSize + dnSize)

			// Test with tight budget (resident=2 experts + transient=2*topK) to force hits, admissions, evictions, and transient scratch!
			makeRun := func(syncMode bool) (*MistralExpertDMA, *moecache.Planner) {
				budget := uint64(2*tc.topK+2) * expBytes
				pl, perr := moecache.New(moecache.Config{
					Layers: 1, Experts: nExperts, TopK: tc.topK,
					ExpertBytes: expBytes, GateUpBytes: uint64(guSize), DownBytes: uint64(dnSize),
					BudgetBytes: budget, TransientSlots: 2 * tc.topK, Unified: false,
				})
				if perr != nil {
					t.Fatalf("moecache.New: %v", perr)
				}
				dma, derr := p.NewExpertDMA(MistralExpertDMAConfig{
					Format: tc.format, Dim: tc.dim, HiddenDim: tc.hid, TopK: tc.topK,
					ResidentSlots: int(pl.ResidentBytes() / expBytes), TransientSlots: 2 * tc.topK,
					TanhClamp: tc.clamp, SyncMode: syncMode,
				})
				if derr != nil {
					t.Fatalf("NewExpertDMA(sync=%v): %v", syncMode, derr)
				}
				return dma, pl
			}

			dmaAsync, plAsync := makeRun(false)
			defer dmaAsync.Close()
			dmaSync, plSync := makeRun(true)
			defer dmaSync.Close()

			x := make([]float32, tc.dim)
			for i := range x {
				x[i] = float32(rng.NormFloat64() * 0.35)
			}
			const scale = float32(1.25)

			routeSeq := [][]int{
				{0, 1, 2, 3}, // 0/4 hits (cold fill + transient overflow)
				{0, 1, 4, 5}, // 2/4 hits (split-join overlap!)
				{0, 1, 6, 7}, // 2/4 hits (different misses)
				{0, 1, 2, 8}, // 2/4 hits (re-touch evicted)
			}
			for step, ids := range routeSeq {
				routes := make([]backend.ExpertRoute, len(ids))
				for i, id := range ids {
					routes[i] = backend.ExpertRoute{Expert: id, Weight: float32(i+1) * 0.1}
				}
				// CPU FP64 reference.
				want := make([]float64, tc.dim)
				for _, rt := range routes {
					e := exps[rt.Expert]
					var mid []float64
					if tc.format == 3 {
						g := mdmaMatVecRef(e.w1r, tc.hid, tc.dim, float64(e.gain[0]), x)
						u := mdmaMatVecRef(e.w3r, tc.hid, tc.dim, float64(e.gain[1]), x)
						mid = make([]float64, tc.hid)
						for k := range mid {
							mid[k] = (g[k] / (1.0 + math.Exp(-g[k]))) * u[k]
						}
					} else {
						u := mdmaMatVecRef(e.w1r, tc.hid, tc.dim, 1.0, x)
						mid = make([]float64, tc.hid)
						cl := float64(tc.clamp)
						for k := range mid {
							v := math.Max(0, u[k])
							t := cl * math.Tanh(v/cl)
							mid[k] = t * t
						}
					}
					mf := make([]float32, tc.hid)
					for k := range mid {
						mf[k] = float32(mid[k])
					}
					mul2 := 1.0
					if tc.format == 3 {
						mul2 = float64(e.gain[2])
					}
					dn := mdmaMatVecRef(e.w2, tc.dim, tc.hid, mul2, mf)
					w := float64(rt.Weight) * float64(scale)
					for d := range want {
						want[d] += dn[d] * w
					}
				}

				runOne := func(dma *MistralExpertDMA, pl *moecache.Planner) ([]float32, int, int) {
					plan, perr := pl.PlanDecode(0, routes)
					if perr != nil {
						t.Fatalf("step %d PlanDecode: %v", step, perr)
					}
					misses := make([]MistralMissPayload, len(plan.Misses))
					for i, m := range plan.Misses {
						e := exps[m.Key.Expert]
						misses[i] = MistralMissPayload{GateUpBytes: e.gu, DownBytes: e.dn, Gain: e.gain}
					}
					got, eerr := dma.ExecuteMoEPlan(plan, x, scale, misses)
					if eerr != nil {
						t.Fatalf("step %d ExecuteMoEPlan: %v", step, eerr)
					}
					for _, m := range plan.Misses {
						if m.Admit {
							if cerr := pl.Complete(m.Slot, m.Generation); cerr != nil {
								t.Fatalf("step %d Complete: %v", step, cerr)
							}
						}
					}
					if rerr := pl.Release(plan); rerr != nil {
						t.Fatalf("step %d Release: %v", step, rerr)
					}
					return got, len(plan.Hits), len(plan.Misses)
				}

				gotAsync, hits, misses := runOne(dmaAsync, plAsync)
				gotSync, _, _ := runOne(dmaSync, plSync)
				var maxDiff, maxSyncDiff float64
				for d := 0; d < tc.dim; d++ {
					if diff := math.Abs(float64(gotAsync[d]) - want[d]); diff > maxDiff {
						maxDiff = diff
					}
					if diff := math.Abs(float64(gotAsync[d] - gotSync[d])); diff > maxSyncDiff {
						maxSyncDiff = diff
					}
					tol := 1e-4 + 1e-5*math.Abs(want[d])
					if math.Abs(float64(gotAsync[d])-want[d]) > tol {
						t.Fatalf("step %d dim %d: async=%g sync=%g want=%g (diff=%g > %g)",
							step, d, gotAsync[d], gotSync[d], want[d], math.Abs(float64(gotAsync[d])-want[d]), tol)
					}
				}
				if maxSyncDiff != 0 {
					t.Fatalf("step %d async vs sync mismatch: maxSyncDiff=%g", step, maxSyncDiff)
				}
				t.Logf("step %d (hits=%d misses=%d): maxErr=%.2e asyncVsSync=%.2e EXACT", step, hits, misses, maxDiff, maxSyncDiff)
			}
		})
	}
}

func TestMistralDMASplitJoinBench(t *testing.T) {
	p, err := NewMistralProjector(0)
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer p.Close()

	rng := rand.New(rand.NewSource(77))
	configs := []struct {
		name              string
		format, dim, hid  int
		topK, layers      int
		clamp             float32
	}{
		{"Small4_119B_A6B_NVFP4", 3, 4096, 2048, 4, 36, 0},
		{"NemoChonk_MXFP4_top8", 4, 4096, 2048, 8, 36, 10.0},
		{"Nano_MXFP4_top10", 4, 768, 4096, 10, 48, 10.0},
	}

	for _, cfg := range configs {
		t.Run(cfg.name, func(t *testing.T) {
			w1Size, _ := mistralPackedBytes(cfg.hid, cfg.dim, cfg.format)
			dnSize, _ := mistralPackedBytes(cfg.dim, cfg.hid, cfg.format)
			guSize := w1Size
			if cfg.format == 3 {
				guSize = 2 * w1Size
			}
			expBytes := uint64(guSize + dnSize)

			// Allocate realistic pinned host expert slabs (topK distinct experts).
			dmaRef, err := p.NewExpertDMA(MistralExpertDMAConfig{
				Format: cfg.format, Dim: cfg.dim, HiddenDim: cfg.hid, TopK: cfg.topK,
				ResidentSlots: cfg.topK, TransientSlots: 2 * cfg.topK, TanhClamp: cfg.clamp, SyncMode: false,
			})
			if err != nil {
				t.Fatalf("NewExpertDMA(async): %v", err)
			}
			defer dmaRef.Close()

			dmaSync, err := p.NewExpertDMA(MistralExpertDMAConfig{
				Format: cfg.format, Dim: cfg.dim, HiddenDim: cfg.hid, TopK: cfg.topK,
				ResidentSlots: cfg.topK, TransientSlots: 2 * cfg.topK, TanhClamp: cfg.clamp, SyncMode: true,
			})
			if err != nil {
				t.Fatalf("NewExpertDMA(sync): %v", err)
			}
			defer dmaSync.Close()

			guSample, _ := mdmaPack(rng, cfg.format, cfg.hid, cfg.dim)
			if cfg.format == 3 {
				w3Sample, _ := mdmaPack(rng, cfg.format, cfg.hid, cfg.dim)
				guSample = append(guSample, w3Sample...)
			}
			dnSample, _ := mdmaPack(rng, cfg.format, cfg.dim, cfg.hid)
			gain := [3]float32{1.0, 1.0, 1.0}
			for s := 0; s < cfg.topK; s++ {
				if err := dmaRef.SetResidentSlot(s, guSample, dnSample, gain); err != nil {
					t.Fatal(err)
				}
				if err := dmaSync.SetResidentSlot(s, guSample, dnSample, gain); err != nil {
					t.Fatal(err)
				}
			}

			guPins := make([]unsafe.Pointer, cfg.topK)
			dnPins := make([]unsafe.Pointer, cfg.topK)
			for i := 0; i < cfg.topK; i++ {
				gp, gbuf, gerr := dmaRef.PinHost(guSize)
				if gerr != nil {
					t.Fatal(gerr)
				}
				defer dmaRef.FreeHost(gp)
				copy(gbuf, guSample)
				dp, dbuf, derr := dmaRef.PinHost(dnSize)
				if derr != nil {
					t.Fatal(derr)
				}
				defer dmaRef.FreeHost(dp)
				copy(dbuf, dnSample)
				guPins[i] = gp
				dnPins[i] = dp
			}

			x := make([]float32, cfg.dim)
			for i := range x {
				x[i] = float32(rng.NormFloat64() * 0.25)
			}

			// Measure 0%, 25%, 50%, 75% hit ratios directly using moecache.Planner + resident preloads.
			t.Logf("%s: expert=%.2f MiB (gateUp=%.2f MiB, down=%.2f MiB, topK=%d)",
				cfg.name, float64(expBytes)/(1<<20), float64(guSize)/(1<<20), float64(dnSize)/(1<<20), cfg.topK)
			for _, hitCount := range []int{0, cfg.topK / 4, cfg.topK / 2, (3 * cfg.topK) / 4} {
				missCount := cfg.topK - hitCount
				routes := make([]backend.ExpertRoute, cfg.topK)
				for i := 0; i < cfg.topK; i++ {
					routes[i] = backend.ExpertRoute{Expert: i, Weight: 1.0 / float32(cfg.topK)}
				}
				// Construct exact hit/miss moecache.Plan using Planner's DAG scheduler via Config+Plan.
				pl, _ := moecache.New(moecache.Config{
					Layers: 1, Experts: 2 * cfg.topK, TopK: cfg.topK,
					ExpertBytes: expBytes, GateUpBytes: uint64(guSize), DownBytes: uint64(dnSize),
					BudgetBytes: uint64(3*cfg.topK) * expBytes, TransientSlots: 2 * cfg.topK, Unified: false,
				})
				// Warm hitCount slots.
				if hitCount > 0 {
					warm, _ := pl.PlanDecode(0, routes[:hitCount])
					for _, m := range warm.Misses {
						if m.Admit {
							_ = pl.Complete(m.Slot, m.Generation)
						}
					}
					_ = pl.Release(warm)
				}
				misses := make([]MistralMissPayload, missCount)
				for i := 0; i < missCount; i++ {
					misses[i] = MistralMissPayload{GateUpPtr: guPins[i], DownPtr: dnPins[i], Gain: gain}
				}
				// Run with transient misses (Expert = cfg.topK + i) so hitCount stays constant every iter.
				evalRoutes := make([]backend.ExpertRoute, cfg.topK)
				for i := 0; i < hitCount; i++ {
					evalRoutes[i] = backend.ExpertRoute{Expert: i, Weight: 1.0 / float32(cfg.topK)}
				}
				for i := 0; i < missCount; i++ {
					evalRoutes[hitCount+i] = backend.ExpertRoute{Expert: cfg.topK + i, Weight: 1.0 / float32(cfg.topK)}
				}
				buildPlan := func() moecache.Plan {
					// Fresh planner with hitCount pre-admitted and zero free slots (forces transient scratch!).
					p2, _ := moecache.New(moecache.Config{
						Layers: 1, Experts: 2 * cfg.topK, TopK: cfg.topK,
						ExpertBytes: expBytes, GateUpBytes: uint64(guSize), DownBytes: uint64(dnSize),
						BudgetBytes: uint64(2*cfg.topK+hitCount) * expBytes, TransientSlots: 2 * cfg.topK, Unified: false,
						AdmitMargin: 1.0,
					})
					if hitCount > 0 {
						warm, _ := p2.PlanDecode(0, evalRoutes[:hitCount])
						for _, m := range warm.Misses {
							if m.Admit {
								_ = p2.Complete(m.Slot, m.Generation)
							}
						}
						_ = p2.Release(warm)
					}
					plan, _ := p2.PlanDecode(0, evalRoutes)
					// Mark miss slots as transient (Admit=false) so every iter exercises the exact same split-join DAG!
					for i := range plan.Misses {
						plan.Misses[i].Admit = false
						plan.Misses[i].Slot = -1
					}
					return plan
				}
				plan := buildPlan()

				const iters = 10
				// Warmup
				if _, err := dmaSync.ExecuteMoEPlan(plan, x, 1.0, misses); err != nil {
					t.Fatal(err)
				}
				if _, err := dmaRef.ExecuteMoEPlan(plan, x, 1.0, misses); err != nil {
					t.Fatal(err)
				}
				t0 := time.Now()
				for it := 0; it < iters; it++ {
					if _, err := dmaSync.ExecuteMoEPlan(plan, x, 1.0, misses); err != nil {
						t.Fatal(err)
					}
				}
				syncMS := float64(time.Since(t0).Microseconds()) / 1000.0 / iters
				t1 := time.Now()
				for it := 0; it < iters; it++ {
					if _, err := dmaRef.ExecuteMoEPlan(plan, x, 1.0, misses); err != nil {
						t.Fatal(err)
					}
				}
				asyncMS := float64(time.Since(t1).Microseconds()) / 1000.0 / iters
				missMiB := float64(uint64(missCount)*expBytes) / (1 << 20)
				effGBs := 0.0
				if missCount > 0 && asyncMS > 0 {
					effGBs = (float64(uint64(missCount)*expBytes) / 1e9) / (asyncMS / 1000.0)
				}
				t.Logf("  hits=%d/%d (%.0f%%) miss=%.1f MiB | sync=%.3f ms/L (%.1f tok/s@%dL) | async=%.3f ms/L (%.1f tok/s@%dL) | speedup=%.2fx | eff_dma=%.1f GB/s",
					hitCount, cfg.topK, 100*float64(hitCount)/float64(cfg.topK), missMiB,
					syncMS, 1000.0/(syncMS*float64(cfg.layers)), cfg.layers,
					asyncMS, 1000.0/(asyncMS*float64(cfg.layers)), cfg.layers,
					syncMS/asyncMS, effGBs)
				_ = fmt.Sprintf("")
			}
		})
	}
}
