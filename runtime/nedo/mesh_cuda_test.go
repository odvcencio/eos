//go:build linux && (amd64 || arm64)

package nedo_test

import (
	"testing"

	"m31labs.dev/eos/runtime/backends/cuda"
	"m31labs.dev/eos/runtime/nedo"
)

type meshContactSpy struct {
	*cuda.NeDOSolver
	calls   int
	handled int
}

func (s *meshContactSpy) SolveMeshContacts(sim *nedo.DeformableSim, invH, invH2, gamma float32, iterations int, colliders []nedo.ColliderRecord) (float32, bool, error) {
	s.calls++
	residual, handled, err := s.NeDOSolver.SolveMeshContacts(sim, invH, invH2, gamma, iterations, colliders)
	if handled {
		s.handled++
	}
	return residual, handled, err
}

func buildTwoPlates(t *testing.T) *nedo.ClothMesh {
	t.Helper()
	const n = 5
	const spacing = 0.08
	positions := make([]float32, 0, 2*n*n*3)
	triangles := make([]uint32, 0, 2*2*(n-1)*(n-1)*3)
	pinned := make([]bool, 0, 2*n*n)
	addPlate := func(z, ox, oy float32) {
		base := uint32(len(pinned))
		for j := range n {
			for i := range n {
				positions = append(positions, ox+float32(i)*spacing, oy+float32(j)*spacing, z)
				pinned = append(pinned, false)
			}
		}
		for j := range n - 1 {
			for i := range n - 1 {
				a := base + uint32(j*n+i)
				b := a + 1
				c := a + n
				d := c + 1
				triangles = append(triangles, a, b, c, b, d, c)
			}
		}
	}
	addPlate(0, 0, 0)
	addPlate(0.005, 0.018, -0.012)
	mesh, err := nedo.NewClothMesh(positions, triangles, pinned)
	if err != nil {
		t.Fatal(err)
	}
	return mesh
}

// All triangles lie within the contact radius. Each triangle vertex has
// contributions from the vertices of every other layer. With 35 layers,
// 3*34 exceeds the 96 key limit even apart from point contributions.
func stackedMesh(t *testing.T) *nedo.ClothMesh {
	t.Helper()
	var positions []float32
	var triangles []uint32
	for layer := range 35 {
		z := float32(layer) * .0001
		positions = append(positions, 0, 0, z, .2, 0, z, 0, .2, z)
		b := uint32(3 * layer)
		triangles = append(triangles, b, b+1, b+2)
	}
	mesh, err := nedo.NewClothMesh(positions, triangles, make([]bool, len(positions)/3))
	if err != nil {
		t.Fatal(err)
	}
	return mesh
}

func TestNeDOCUDAMeshContact(t *testing.T) {
	requireNeDOGPU(t)
	cfg := nedo.DefaultConfig(32)
	w, err := nedo.NewDeterministicWeights(cfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	const substeps = 2
	materials := func(s *nedo.DeformableSim) {
		s.Material.EnableSelfContact = true
		s.Material.ContactRadius = 0.02
		s.Material.FrictionSmoothVel = 0.0015
	}
	cases := []struct {
		name                          string
		frames                        int
		mesh                          func(t *testing.T) *nedo.ClothMesh
		configure                     func(s *nedo.DeformableSim, frame int)
		wantAccelerated, wantFallback uint64
	}{
		{
			name: "plates", frames: 4,
			mesh: buildTwoPlates,
			configure: func(s *nedo.DeformableSim, frame int) {
				s.Material.Friction = float32(frame) * .25
				s.SetPinned(0, true)
				s.SetPinned(4, frame%2 == 0)
				s.SetPinned(24, frame == 3)
				s.SetPinned(25, frame != 1)
				s.SetPinned(49, frame == 2)
				if frame == 0 {
					for v := 25; v < 50; v++ {
						s.Velocities[3*v] = 0.55
						s.Velocities[3*v+1] = -0.30
					}
				}
			},
			wantAccelerated: 4 * substeps,
		},
		{
			name: "overflow", frames: 1, mesh: stackedMesh,
			configure: func(s *nedo.DeformableSim, frame int) {
				materials(s)
				// Keep the layers close even after the first substep.
				s.Material.ContactStiffness = 0.001
			}, wantFallback: substeps,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			makeSim := func() *nedo.DeformableSim {
				s, err := nedo.NewClothSim(tc.mesh(t), nedo.DefaultClothMaterial(), w)
				if err != nil {
					t.Fatal(err)
				}
				materials(s)
				return s
			}
			cpuSim, gpuSim := makeSim(), makeSim()
			solver, err := cuda.NewNeDOSolver(gpuSim)
			if err != nil {
				t.Fatal(err)
			}
			defer solver.Close()
			spy := &meshContactSpy{NeDOSolver: solver}
			for frame := range tc.frames {
				for _, s := range []*nedo.DeformableSim{cpuSim, gpuSim} {
					tc.configure(s, frame)
				}
				var colliders []nedo.ColliderRecord
				if frame%2 == 0 && tc.wantFallback == 0 {
					colliders = []nedo.ColliderRecord{
						nedo.NewPlaneCollider([3]float32{0, 0, 1}, -0.006, 2000, 0.45, 0.01),
					}
				}
				if frame == 2 {
					for len(colliders) < 64 {
						colliders = append(colliders, nedo.NewPlaneCollider([3]float32{0, 0, 1}, -2, 120, .35, .02))
					}
				}
				iterations := 2 + frame
				want := cpuSim.Step(1.0/600, substeps, iterations, colliders)
				got, err := gpuSim.StepWithPredictor(1.0/600, substeps, iterations, colliders, spy)
				if err != nil || got != want {
					t.Fatalf("frame %d: CPU %+v CUDA %+v (%v)", frame, want, got, err)
				}
				checkSolverStateBits(t, cpuSim, gpuSim)
			}
			accelerated, fallback := solver.MeshContactStats()
			if accelerated != tc.wantAccelerated || fallback != tc.wantFallback {
				t.Fatalf("MeshContactStats() = (%d, %d), want (%d, %d)",
					accelerated, fallback, tc.wantAccelerated, tc.wantFallback)
			}
			if spy.calls != tc.frames*substeps || spy.handled != int(tc.wantAccelerated) {
				t.Fatalf("SolveMeshContacts calls=%d handled=%d, want calls=%d handled=%d",
					spy.calls, spy.handled, tc.frames*substeps, tc.wantAccelerated)
			}
		})
	}
}
