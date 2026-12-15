package nedo_test

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"m31labs.dev/eos/runtime/backends/cuda"
	"m31labs.dev/eos/runtime/nedo"
)

func requireNeDOGPU(t testing.TB) {
	t.Helper()
	if os.Getenv("EOS_TEST_NEDO_CUDA") != "1" {
		t.Skip("set EOS_TEST_NEDO_CUDA=1 on an NVIDIA host")
	}
}

func checkBits(t testing.TB, name string, a, b []float32) {
	t.Helper()
	if len(a) != len(b) {
		t.Fatalf("%s: mismatched sizes", name)
	}
	for i, x := range a {
		if math.Float32bits(x) != math.Float32bits(b[i]) || math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			t.Fatalf("%s[%d]: CPU %g (%08x) CUDA %g (%08x)", name, i, x, math.Float32bits(x), b[i], math.Float32bits(b[i]))
		}
	}
}

func TestNeDOCUDAForward(t *testing.T) {
	requireNeDOGPU(t)
	for _, shape := range [][3]int{{1, 1, 0}, {7, 33, 1}, {32, 1, 3}, {32, 33, 3}, {96, 129, 3}, {128, 65, 4}} {
		h, n, k := shape[0], shape[1], shape[2]
		t.Run(fmt.Sprintf("H%d/N%d/K%d", h, n, k), func(t *testing.T) {
			cfg := nedo.DefaultConfig(h)
			cfg.KHis, cfg.InputDim = k, 3+6*k
			w, err := nedo.NewDeterministicWeights(cfg, 7)
			if err != nil {
				t.Fatal(err)
			}
			// Directed graph with an isolated final vertex.
			rows := make([]uint32, n+1)
			var cols []uint32
			for i := range n {
				for j := i + 1; j < min(i+4, n-1); j++ {
					cols = append(cols, uint32(j))
				}
				rows[i+1] = uint32(len(cols))
			}
			p, err := cuda.NewNeDOPredictor(w, rows, cols)
			if err != nil {
				t.Fatal(err)
			}
			defer p.Close()
			state, err := nedo.NewHistoryState(n, cfg)
			if err != nil {
				t.Fatal(err)
			}
			dst, grad := make([]float32, n*3), make([]float32, n*3)
			rng := rand.New(rand.NewSource(41))
			for iter := range 6 {
				for _, xs := range [][]float32{grad, state.GradHist, state.DXHist} {
					for i := range xs {
						xs[i] = (rng.Float32() - 0.5) * 0.01
					}
				}
				if iter == 0 {
					clear(grad)
				}
				state.Scale = 0.002 * float32(iter+1)
				want, err := w.ForwardCPU(grad, state.GradHist, state.DXHist, state.Scale, rows, cols)
				if err != nil {
					t.Fatal(err)
				}
				got, err := p.Forward(dst, grad, state)
				if err != nil {
					t.Fatal(err)
				}
				checkBits(t, "head", []float32{want.ScaleNew, want.LogScaleDelta, want.RMS}, []float32{got.ScaleNew, got.LogScaleDelta, got.RMS})
				checkBits(t, "displacement", want.DXPred, got.DXPred)
			}
			if err := p.Check(w.Clone(), rows, cols); err == nil {
				t.Fatal("accepted replaced weights")
			}
			if len(cols) > 0 {
				changed := slices.Clone(cols)
				changed[0] = uint32(n - 1)
				if err := p.Check(w, rows, changed); err == nil {
					t.Fatal("accepted changed topology")
				}
			}
			if _, err := p.Predict(dst[1:], grad, state); err == nil {
				t.Fatal("accepted short buffer")
			}
			if err := p.Close(); err != nil {
				t.Fatal(err)
			}
			if _, err := p.Predict(dst, grad, state); err == nil {
				t.Fatal("used a closed predictor")
			}
		})
	}
}

func gpuCheckpoint(t testing.TB, h int) *nedo.Weights {
	t.Helper()
	folder := os.Getenv("EOS_NEDO_MODEL_DIR")
	if folder == "" {
		t.Skip("set EOS_NEDO_MODEL_DIR for FP16 checkpoint rollouts")
	}
	w, err := nedo.LoadMLL(filepath.Join(folder, fmt.Sprintf("eos-nedo-%d-fp16.mll", h)))
	if err != nil {
		t.Fatal(err)
	}
	if w.Config.LatentDim != h {
		t.Fatal("checkpoint width")
	}
	return w
}

func TestNeDOCUDARollout(t *testing.T) {
	requireNeDOGPU(t)
	for _, h := range []int{32, 96} {
		w := gpuCheckpoint(t, h)
		for _, kind := range []string{"cloth", "contact", "tet"} {
			t.Run(fmt.Sprintf("H%d/%s", h, kind), func(t *testing.T) {
				makeSim := func() *nedo.DeformableSim {
					if kind == "tet" {
						m, err := buildTetBar(4, 1, 1, 0.25, 0.2, 0.2)
						if err != nil {
							t.Fatal(err)
						}
						s, err := nedo.NewTetSim(m, nedo.DefaultTetMaterial(), w)
						if err != nil {
							t.Fatal(err)
						}
						return s
					}
					mesh, err := buildGridCloth(8, 8, 1, 1, 1.2, false, true)
					if err != nil {
						t.Fatal(err)
					}
					mat := nedo.DefaultClothMaterial()
					mat.EnableSelfContact = kind == "contact"
					s, err := nedo.NewClothSim(mesh, mat, w)
					if err != nil {
						t.Fatal(err)
					}
					return s
				}
				cpu, gpu := makeSim(), makeSim()
				p, err := cuda.NewNeDOSolver(gpu)
				if err != nil {
					t.Fatal(err)
				}
				defer p.Close()
				var colliders []nedo.ColliderRecord
				if kind == "contact" {
					colliders = []nedo.ColliderRecord{nedo.NewSphereCollider([3]float32{0, .6, -.16}, .2, 2000, .4, .015)}
				}
				for j := range 12 {
					for _, s := range []*nedo.DeformableSim{cpu, gpu} {
						s.Positions[3*(s.NumVerts/2)+2] += float32(j+1) * .0003
					}
					want := cpu.Step(1.0/60, 1, 4, colliders)
					got, err := p.Step(1.0/60, 1, 4, colliders)
					if err != nil {
						t.Fatal(err)
					}
					checkSolverStateBits(t, cpu, gpu)
					if got != want {
						t.Fatalf("step %d: CPU %+v CUDA %+v", j, want, got)
					}
				}
			})
		}
	}
}

func checkSolverStateBits(t testing.TB, cpu, gpu *nedo.DeformableSim) {
	t.Helper()
	for _, pair := range []struct {
		name     string
		cpu, gpu []float32
	}{
		{"positions", cpu.Positions, gpu.Positions},
		{"velocities", cpu.Velocities, gpu.Velocities},
		{"normals", cpu.Normals, gpu.Normals},
		{"prevPositions", cpu.PrevPositions, gpu.PrevPositions},
		{"prevVelocities", cpu.PrevVelocities, gpu.PrevVelocities},
		{"inertial", cpu.InertialTarget, gpu.InertialTarget},
		{"anchors", cpu.AnchorPositions, gpu.AnchorPositions},
		{"grad", cpu.Grad, gpu.Grad},
		{"hingeState", cpu.HingeState, gpu.HingeState},
		{"gradHist", cpu.History.GradHist, gpu.History.GradHist},
		{"dxHist", cpu.History.DXHist, gpu.History.DXHist},
		{"historyScale", []float32{cpu.History.Scale}, []float32{gpu.History.Scale}},
	} {
		checkBits(t, pair.name, pair.cpu, pair.gpu)
	}
}

func TestNeDOCUDASolverGrids(t *testing.T) {
	requireNeDOGPU(t)
	for _, h := range []int{32, 96} {
		w := gpuCheckpoint(t, h)
		for _, tc := range []struct{ side, steps int }{{32, 2}, {64, 2}} {
			t.Run(fmt.Sprintf("H%d/Grid%dx%d/Steps%d", h, tc.side, tc.side, tc.steps), func(t *testing.T) {
				makeSim := func() *nedo.DeformableSim {
					mesh, err := buildGridCloth(tc.side, tc.side, 1, 1, 1.2, false, true)
					if err != nil {
						t.Fatal(err)
					}
					s, err := nedo.NewClothSim(mesh, nedo.DefaultClothMaterial(), w)
					if err != nil {
						t.Fatal(err)
					}
					return s
				}
				cpu, gpu := makeSim(), makeSim()
				solver, err := cuda.NewNeDOSolver(gpu)
				if err != nil {
					t.Fatal(err)
				}
				defer solver.Close()

				for step := range tc.steps {
					for _, sim := range []*nedo.DeformableSim{cpu, gpu} {
						sim.SetPinned(0, step == 0)
						sim.SetPinned(tc.side/2, step != 0)
						sim.Material.PlasticYieldAngle = .0001
						sim.Material.PlasticHardening = .03
						sim.Material.Lambda += float32(step)
						sim.Material.Wind = [3]float32{.6, .2, -.4}
						sim.Material.QueryRadius = .001
						sim.Positions[3*(sim.NumVerts/2)+2] += .013
					}
					want := cpu.Step(1.0/60, 1, 4, nil)
					got, err := solver.Step(1.0/60, 1, 4, nil)
					if err != nil || got != want {
						t.Fatalf("step %d: CPU %+v CUDA %+v (%v)", step, want, got, err)
					}
					checkSolverStateBits(t, cpu, gpu)
				}
				if err := solver.AddElasticGradients(cpu); err == nil {
					t.Fatal("accepted different simulation")
				}
				if err := solver.Close(); err != nil {
					t.Fatal(err)
				}
				before := slices.Clone(gpu.Positions)
				if _, err := solver.Step(1.0/60, 1, 4, nil); err == nil || !slices.Equal(before, gpu.Positions) {
					t.Fatal("closed solver did not fail before stepping")
				}
			})
		}
	}
}

func BenchmarkNeDOCUDAStep(b *testing.B) {
	requireNeDOGPU(b)
	for _, h := range []int{32, 96} {
		w := gpuCheckpoint(b, h)
		for _, side := range []int{8, 32, 64} {
			mesh, err := buildGridCloth(side, side, 1, 1, 1.2, false, true)
			if err != nil {
				b.Fatal(err)
			}
			for _, device := range []string{"cpu", "cuda"} {
				b.Run(fmt.Sprintf("H%d/N%d/%s", h, side*side, device), func(b *testing.B) {
					s, err := nedo.NewClothSim(mesh, nedo.DefaultClothMaterial(), w)
					if err != nil {
						b.Fatal(err)
					}
					var p *cuda.NeDOSolver
					if device == "cuda" {
						p, err = cuda.NewNeDOSolver(s)
						if err != nil {
							b.Fatal(err)
						}
						defer p.Close()
					}
					step := func() {
						if p == nil {
							s.Step(1.0/60, 1, 4, nil)
						} else if _, err := p.Step(1.0/60, 1, 4, nil); err != nil {
							b.Fatal(err)
						}
					}
					step()
					b.ReportAllocs()
					b.ResetTimer()
					for range b.N {
						step()
					}
					b.StopTimer()
				})
			}
		}
	}
}

func TestNeDOCUDASolverContactFreeIterations(t *testing.T) {
	requireNeDOGPU(t)
	for _, tc := range []struct{ side, k, seed int }{{5, 0, 7}, {7, 1, 13}, {9, 3, 29}, {5, 3, 41}} {
		t.Run(fmt.Sprintf("Side%d/K%d", tc.side, tc.k), func(t *testing.T) {
			cfg := nedo.DefaultConfig(32)
			cfg.KHis, cfg.InputDim = tc.k, 3+6*tc.k
			w, err := nedo.NewDeterministicWeights(cfg, uint64(tc.seed))
			if err != nil {
				t.Fatal(err)
			}
			makeSim := func() *nedo.DeformableSim {
				mesh, err := buildGridCloth(tc.side, tc.side, 1, 1, 1.2, false, true)
				if err != nil {
					t.Fatal(err)
				}
				mat := nedo.DefaultClothMaterial()
				mat.EnableSelfContact = false
				s, err := nedo.NewClothSim(mesh, mat, w)
				if err != nil {
					t.Fatal(err)
				}
				return s
			}
			cpuSim, gpuSim := makeSim(), makeSim()
			solver, err := cuda.NewNeDOSolver(gpuSim)
			if err != nil {
				t.Fatal(err)
			}
			defer solver.Close()

			baseLambda := cpuSim.Material.Lambda
			schedule := []struct {
				substeps, iterations int
				wind                 [3]float32
				query, yield, scale  float32
				contact              bool
			}{
				{1, 4, [3]float32{}, .01, .02, 0, false},
				{2, 3, [3]float32{.6, .2, -.4}, .001, .02, 0, false},
				{1, 6, [3]float32{-.3, .1, .5}, .005, .00005, 0, false},
				{3, 2, [3]float32{.2, -.1, .3}, .01, .02, .05, false},
				{2, 4, [3]float32{.4, 0, -.2}, .02, .02, 0, true},
				{1, 4, [3]float32{.6, .2, -.4}, .001, .0001, 0, false},
				{2, 5, [3]float32{-.5, .3, .1}, .01, .02, 0, false},
			}
			for step, sc := range schedule {
				for _, sim := range []*nedo.DeformableSim{cpuSim, gpuSim} {
					sim.Material.Wind = sc.wind
					sim.Material.QueryRadius = sc.query
					sim.Material.PlasticYieldAngle = sc.yield
					sim.Material.PlasticHardening = .03
					sim.Material.Lambda = baseLambda + float32(step)
					if sc.scale != 0 {
						sim.History.Scale = sc.scale
					}
					sim.SetPinned(0, step%2 == 0)
					sim.SetPinned(tc.side/2, step%2 != 0)
					sim.SetPinned(sim.NumVerts-1, step == len(schedule)-1)
					sim.Positions[3*(sim.NumVerts/2)+2] += .002 * float32(step+1)
				}
				var colliders []nedo.ColliderRecord
				if sc.contact {
					i := 3 * (cpuSim.NumVerts / 2)
					center := [3]float32{cpuSim.Positions[i], cpuSim.Positions[i+1], cpuSim.Positions[i+2] - .16}
					colliders = []nedo.ColliderRecord{nedo.NewSphereCollider(center, .2, 2000, .4, .015)}
				}
				want := cpuSim.Step(1.0/60, sc.substeps, sc.iterations, colliders)
				got, err := solver.Step(1.0/60, sc.substeps, sc.iterations, colliders)
				if err != nil || got != want {
					t.Fatalf("step %d: CPU %+v CUDA %+v (%v)", step, want, got, err)
				}
				checkSolverStateBits(t, cpuSim, gpuSim)
			}
		})
	}
}

type analyticalSpy struct {
	*cuda.NeDOSolver
	calls, handled int
}

func (s *analyticalSpy) SolveAnalytical(sim *nedo.DeformableSim, invH, invH2, gamma float32, iterations int, colliders []nedo.ColliderRecord) (float32, bool, error) {
	s.calls++
	residual, handled, err := s.NeDOSolver.SolveAnalytical(sim, invH, invH2, gamma, iterations, colliders)
	if handled {
		s.handled++
	}
	return residual, handled, err
}

// hybridAnalytical forces the old hybrid path: fast solver declines by interface.
type hybridAnalytical struct{ *cuda.NeDOSolver }

func (hybridAnalytical) SolveAnalytical(*nedo.DeformableSim, float32, float32, float32, int, []nedo.ColliderRecord) (float32, bool, error) {
	return 0, false, nil
}

func TestNeDOCUDAAnalyticalParity(t *testing.T) {
	requireNeDOGPU(t)
	at := func(base, d [3]float32, ox, oy, oz float32) [3]float32 {
		return [3]float32{base[0] + d[0] + ox, base[1] + d[1] + oy, base[2] + d[2] + oz}
	}
	cases := []struct {
		name          string
		smooth, defRC float32
		overflow      bool
		make          func(base, d [3]float32) []nedo.ColliderRecord
	}{
		{"plane", 0.01, 0.08, false, func(b, d [3]float32) []nedo.ColliderRecord {
			return []nedo.ColliderRecord{nedo.NewPlaneCollider([3]float32{0, 0, 1}, b[2]+d[2]-0.05, 2000, 0.4, 0)}
		}},
		{"sphere", 0.01, 0.02, false, func(b, d [3]float32) []nedo.ColliderRecord {
			return []nedo.ColliderRecord{nedo.NewSphereCollider(at(b, d, 0, 0, -0.16), 0.2, 2000, 0.4, 0.015)}
		}},
		{"capsule", 0.01, 0.02, false, func(b, d [3]float32) []nedo.ColliderRecord {
			return []nedo.ColliderRecord{nedo.NewCapsuleCollider(at(b, d, -0.3, -0.1, -0.16), at(b, d, 0.3, 0.1, -0.16), 0.2, 2000, 0.4, 0.015)}
		}},
		{"box", 0.01, 0.02, false, func(b, d [3]float32) []nedo.ColliderRecord {
			return []nedo.ColliderRecord{nedo.NewBoxCollider(at(b, d, 0, 0, -0.16), [3]float32{0.3, 0.3, 0.16}, 0.02, 2000, 0.4, 0.015)}
		}},
		{"disabled", 0.01, 0.02, false, func(b, d [3]float32) []nedo.ColliderRecord {
			r := nedo.NewSphereCollider(at(b, d, 0, 0, -0.16), 0.2, 2000, 0.4, 0.015)
			r.C[3] = -1
			return []nedo.ColliderRecord{r}
		}},
		{"degenerate", 0.01, 0.02, false, func(b, d [3]float32) []nedo.ColliderRecord {
			return []nedo.ColliderRecord{
				nedo.NewSphereCollider(at(b, d, 0, 0, 0), 0, 2000, 0.4, 0.01),
				nedo.NewCapsuleCollider(at(b, d, 0, 0, 0), at(b, d, 0, 0, 0), 0.05, 2000, 0.4, 0.01),
				nedo.NewBoxCollider(at(b, d, 0, 0, 0), [3]float32{}, 0, 2000, 0.4, 0.01),
				nedo.NewSphereCollider(at(b, d, 0, 0, -0.16), 0.2, 2000, 0.4, 0.015),
			}
		}},
		{"smoothFriction", 0.002, 0.02, false, func(b, d [3]float32) []nedo.ColliderRecord {
			return []nedo.ColliderRecord{nedo.NewSphereCollider(at(b, d, 0, 0, -0.13), 0.2, 3000, 0.8, 0.03)}
		}},
		{"mixed64", .005, .03, false, func(b, d [3]float32) []nedo.ColliderRecord {
			out := make([]nedo.ColliderRecord, 64)
			out[0] = nedo.NewSphereCollider(at(b, d, 0, 0, -.08), .09, 500, .18, 0)
			out[1] = nedo.NewPlaneCollider([3]float32{.03, .04, 1}, b[2]-.004, 800, .4, .02)
			out[2] = nedo.NewCapsuleCollider(at(b, d, -.1, 0, .01), at(b, d, .1, 0, .03), .05, 500, .3, .01)
			out[3] = nedo.NewBoxCollider(at(b, d, 0, 0, -.1), [3]float32{.25, .25, .1}, .015, 700, .2, .02)
			out[63] = nedo.NewSphereCollider(at(b, d, .15, 0, -.04), .1, 600, .1, .01)
			return out
		}},
		{"overflow65", 0.01, 0.02, true, func(b, d [3]float32) []nedo.ColliderRecord {
			out := make([]nedo.ColliderRecord, 65)
			for i := range out {
				out[i] = nedo.NewSphereCollider(at(b, d, 0, 0, -0.16), 0.2, 2000, 0.4, 0.015)
			}
			return out
		}},
	}
	cfg := nedo.DefaultConfig(32)
	w, err := nedo.NewDeterministicWeights(cfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	const side, substeps = 7, 2
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			makeSim := func() *nedo.DeformableSim {
				mesh, err := buildGridCloth(side, side, 1, 1, 1.2, false, true)
				if err != nil {
					t.Fatal(err)
				}
				s, err := nedo.NewClothSim(mesh, nedo.DefaultClothMaterial(), w)
				if err != nil {
					t.Fatal(err)
				}
				return s
			}
			cpuSim, gpuSim := makeSim(), makeSim()
			solver, err := cuda.NewNeDOSolver(gpuSim)
			if err != nil {
				t.Fatal(err)
			}
			defer solver.Close()
			spy := &analyticalSpy{NeDOSolver: solver}
			idx := cpuSim.NumVerts / 2
			base := [3]float32{cpuSim.Positions[3*idx], cpuSim.Positions[3*idx+1], cpuSim.Positions[3*idx+2]}
			const frames = 5
			for frame := range frames {
				delta := [3]float32{0.01 * float32(frame), -0.004 * float32(frame), 0.003 * float32(frame)}
				for _, s := range []*nedo.DeformableSim{cpuSim, gpuSim} {
					s.Material.FrictionSmoothVel = tc.smooth
					s.Material.ContactRadius = tc.defRC
					s.Material.EnableSelfContact = false
					s.SetPinned(0, frame%2 == 0)
					s.SetPinned(idx, frame == 2)
					s.Positions[3*idx+2] += 0.002 * float32(frame+1)
				}
				var colliders []nedo.ColliderRecord
				if frame != 1 && frame != 3 { // nonempty -> empty -> nonempty transitions
					colliders = tc.make(base, delta)
				}
				want := cpuSim.Step(1.0/60, substeps, 3, colliders)
				got, err := gpuSim.StepWithPredictor(1.0/60, substeps, 3, colliders, spy)
				if err != nil || got != want {
					t.Fatalf("frame %d: CPU %+v CUDA %+v (%v)", frame, want, got, err)
				}
				checkSolverStateBits(t, cpuSim, gpuSim)
			}
			if spy.calls != 3*substeps {
				t.Fatalf("SolveAnalytical called %d times, want %d (once per substep)", spy.calls, 3*substeps)
			}
			if tc.overflow {
				if spy.handled != 0 {
					t.Fatalf("65 colliders: handled %d, want fallback for all", spy.handled)
				}
			} else if spy.handled != spy.calls {
				t.Fatalf("handled %d of %d fast calls", spy.handled, spy.calls)
			}
		})
	}
	// Enabling self-contact after graph setup must retain the hybrid path.
	t.Run("selfContactFallback", func(t *testing.T) {
		makeSim := func() *nedo.DeformableSim {
			mesh, err := buildGridCloth(side, side, 1, 1, 1.2, false, true)
			if err != nil {
				t.Fatal(err)
			}
			mat := nedo.DefaultClothMaterial()
			mat.EnableSelfContact = false
			s, err := nedo.NewClothSim(mesh, mat, w)
			if err != nil {
				t.Fatal(err)
			}
			return s
		}
		cpuSim, gpuSim := makeSim(), makeSim()
		solver, err := cuda.NewNeDOSolver(gpuSim)
		if err != nil {
			t.Fatal(err)
		}
		defer solver.Close()
		cpuSim.Material.EnableSelfContact = true
		gpuSim.Material.EnableSelfContact = true
		spy := &analyticalSpy{NeDOSolver: solver}
		idx := cpuSim.NumVerts / 2
		colliders := []nedo.ColliderRecord{nedo.NewSphereCollider([3]float32{cpuSim.Positions[3*idx], cpuSim.Positions[3*idx+1], cpuSim.Positions[3*idx+2] - 0.16}, 0.2, 2000, 0.4, 0.015)}
		for frame := range 2 {
			want := cpuSim.Step(1.0/60, 1, 3, colliders)
			got, err := gpuSim.StepWithPredictor(1.0/60, 1, 3, colliders, spy)
			if err != nil || got != want {
				t.Fatalf("frame %d: CPU %+v CUDA %+v (%v)", frame, want, got, err)
			}
			checkSolverStateBits(t, cpuSim, gpuSim)
		}
		if acc, fb := solver.MeshContactStats(); acc != 0 || fb != 2 {
			t.Fatalf("after opt-in: got %d accelerated and %d hybrid substeps", acc, fb)
		}
		if spy.calls != 0 || spy.handled != 0 {
			t.Fatalf("self-contact: calls=%d handled=%d, want hybrid fallback", spy.calls, spy.handled)
		}
	})
}

func BenchmarkNeDOCUDAAnalyticalStep(b *testing.B) {
	requireNeDOGPU(b)
	for _, h := range []int{32, 96} {
		w := gpuCheckpoint(b, h)
		mesh, err := buildGridCloth(64, 64, 1, 1, 1.2, false, true)
		if err != nil {
			b.Fatal(err)
		}
		for _, mode := range []string{"cpu", "hybrid", "fast"} {
			b.Run(fmt.Sprintf("H%d/64x64/%s", h, mode), func(b *testing.B) {
				s, err := nedo.NewClothSim(mesh, nedo.DefaultClothMaterial(), w)
				if err != nil {
					b.Fatal(err)
				}
				idx := s.NumVerts/2 + 32
				colliders := []nedo.ColliderRecord{
					nedo.NewSphereCollider([3]float32{s.Positions[3*idx], s.Positions[3*idx+1], s.Positions[3*idx+2] - 0.16}, 0.2, 2000, 0.4, 0.015),
					nedo.NewPlaneCollider([3]float32{0, 0, 1}, -0.05, 2000, 0.2, 0.01),
				}
				var solver *cuda.NeDOSolver
				var step func()
				switch mode {
				case "cpu":
					step = func() { s.Step(1.0/60, 1, 4, colliders) }
				case "hybrid":
					solver, err = cuda.NewNeDOSolver(s)
					if err != nil {
						b.Fatal(err)
					}
					defer solver.Close()
					hyb := hybridAnalytical{solver}
					step = func() {
						if _, err := s.StepWithPredictor(1.0/60, 1, 4, colliders, hyb); err != nil {
							b.Fatal(err)
						}
					}
				case "fast":
					solver, err = cuda.NewNeDOSolver(s)
					if err != nil {
						b.Fatal(err)
					}
					defer solver.Close()
					step = func() {
						if _, err := solver.Step(1.0/60, 1, 4, colliders); err != nil {
							b.Fatal(err)
						}
					}
				}
				step() // warmup (graph capture / first header upload)
				b.ReportAllocs()
				b.ResetTimer()
				for range b.N {
					step()
				}
				b.StopTimer()
			})
		}
	}
}
