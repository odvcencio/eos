package cuda

import (
	"fmt"
	"math"

	"m31labs.dev/eos/runtime/nedo"
)

// NeDOSolver binds a simulation to one CUDA workspace. Set EnableSelfContact
// before construction to request the cloth contact graph. Changing it later
// is supported, with a hybrid fallback when the graph is unavailable.
// Use one goroutine per simulation.
type NeDOSolver struct {
	*NeDOPredictor
	sim                    *nedo.DeformableSim
	cloth                  *nedo.ClothMesh
	tet                    *nedo.TetMesh
	vertices               int
	elasticExec            uintptr
	stage                  []float32
	fast                   *nedoIterations
	meshCUDA, meshFallback uint64
}

var _ nedo.ElasticPredictor = (*NeDOSolver)(nil)

// NewNeDOSolver uploads rest geometry, incidence, and network weights once.
// Keep the mesh and weight tensors immutable until Close. Positions, pins,
// velocities and material parameters can change between steps.
func NewNeDOSolver(s *nedo.DeformableSim) (*NeDOSolver, error) {
	if s == nil || s.Weights == nil || s.NumVerts < 1 || len(s.CSRRowPtr) != s.NumVerts+1 || (s.Cloth == nil) == (s.Tet == nil) {
		return nil, fmt.Errorf("cuda nedo: expected a weighted cloth or tet simulation")
	}
	p, err := NewNeDOPredictor(s.Weights, s.CSRRowPtr, s.CSRColIdx)
	if err != nil {
		return nil, err
	}
	solver := &NeDOSolver{NeDOPredictor: p, sim: s, cloth: s.Cloth, tet: s.Tet, vertices: s.NumVerts}
	if err := solver.recordElastic(); err != nil {
		_ = p.Close()
		return nil, err
	}
	return solver, nil
}

// MeshContactStats reports cumulative substeps with the self-contact
// graph and substeps replayed by the hybrid loop. Warmup is included.
func (g *NeDOSolver) MeshContactStats() (accelerated, fallback uint64) {
	return g.meshCUDA, g.meshFallback
}

// Step advances the bound simulation and propagates any accelerator error.
func (g *NeDOSolver) Step(dt float32, substeps, iterations int, colliders []nedo.ColliderRecord) (nedo.StepStats, error) {
	if g == nil || g.sim == nil {
		return nedo.StepStats{}, fmt.Errorf("cuda nedo: uninitialized solver")
	}
	return g.sim.StepWithPredictor(dt, substeps, iterations, colliders, g)
}

func (g *NeDOSolver) Check(w *nedo.Weights, rows, cols []uint32) error {
	if g == nil || g.sim == nil || g.sim.NumVerts != g.vertices || g.sim.Cloth != g.cloth || g.sim.Tet != g.tet {
		return fmt.Errorf("cuda nedo: simulation mesh changed")
	}
	return g.NeDOPredictor.Check(w, rows, cols)
}

// The packed CSR contains N+1 offsets and an ordered list of element-local
// slots for each vertex. Concatenate the triangle and hinge slots first so
// the gather performs every addition in exactly the reference order.
func nedoIncidentCSR(n int, idx []uint32) ([]uint32, error) {
	if n < 1 || n >= math.MaxInt32 || len(idx) > math.MaxInt32-n-1 {
		return nil, fmt.Errorf("cuda nedo: invalid incidence dimensions")
	}
	out := make([]uint32, n+1+len(idx))
	for _, v := range idx {
		if uint64(v) >= uint64(n) {
			return nil, fmt.Errorf("cuda nedo: invalid element vertex %d", v)
		}
		out[v+1]++
	}
	for i := range n {
		out[i+1] += out[i]
	}
	cursor := append([]uint32(nil), out[:n]...)
	for slot, v := range idx {
		out[n+1+int(cursor[v])] = uint32(slot)
		cursor[v]++
	}
	return out, nil
}
