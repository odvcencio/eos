//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"errors"
	"fmt"

	"m31labs.dev/eos/runtime/nedo"
)

var _ nedo.MeshContactPredictor = (*NeDOSolver)(nil)

// Keep in sync with nedo_mesh.cuh.
const nedoMeshCap = 96

var errMeshCapacity = errors.New("cuda nedo: mesh contact capacity exceeded")

// SolveMeshContacts runs the mesh self-contact iteration graph when the
// bound simulation has it enabled and recorded. Unsupported cases fall
// back to the caller without touching the device.
func (g *NeDOSolver) SolveMeshContacts(s *nedo.DeformableSim, invH, invH2, gamma float32, iterations int, colliders []nedo.ColliderRecord) (float32, bool, error) {
	if g == nil || s == nil || s != g.sim || g.fast == nil {
		return 0, false, fmt.Errorf("cuda nedo: invalid mesh solver or simulation")
	}
	if !s.Material.EnableSelfContact || g.fast.meshExec == 0 || len(colliders) > nedoMaxAnalyticalColliders {
		g.meshFallback++
		return 0, false, nil
	}
	residual, err := g.solveIterations(s, invH, invH2, gamma, iterations, colliders, true)
	if err == errMeshCapacity {
		g.meshFallback++
		return 0, false, nil
	}
	if err != nil {
		return 0, false, err
	}
	g.meshCUDA++
	return residual, true, nil
}

// recordMesh records the mesh variant of the iteration graph through
// build, inserting the mesh kernels before the pin and DAT phases.
// Skip unsupported sizes at setup. Never discard a contact to fit the buffer.
func (g *NeDOSolver) recordMesh(indices uint64, build func(beforePins, beforeDAT func(nedoLaunch)) (uintptr, error)) error {
	if !g.sim.Material.EnableSelfContact || g.cloth == nil || g.cloth.NumTris <= 1 {
		return nil
	}
	n, nt := g.vertices, g.cloth.NumTris
	// Bound grid.y, key packing (four slots per pair) and mask storage.
	if n > 65535 || int64(n)*int64(nt) > 1<<26 {
		return nil
	}
	tri := g.cloth.Triangles
	for j := 0; j < len(tri); j += 3 {
		a, b, c := tri[j], tri[j+1], tri[j+2]
		if a == b || a == c || b == c {
			return nil
		}
	}
	blocksN := (n + 127) / 128
	blocksNT := (nt + 127) / 128
	var work uint64
	if err := g.r.allocate(&work, 4*n*(1+nedoMeshCap+4*blocksNT), true); err != nil {
		return err
	}
	var resetFn, pairsFn, gatherFn, planesFn uintptr
	for _, fn := range []struct {
		name string
		ptr  *uintptr
	}{
		{"nedo_mesh_reset", &resetFn},
		{"nedo_mesh_pairs", &pairsFn},
		{"nedo_mesh_gather", &gatherFn},
		{"nedo_mesh_planes", &planesFn},
	} {
		if err := routedCUDAError(fn.name, g.r.d.function(fn.ptr, g.r.module, fn.name)); err != nil {
			return err
		}
	}
	ctrl := g.fast.ctrl
	data := g.fast.data
	beforePins := func(launch nedoLaunch) {
		launch(resetFn, blocksN, 1, 128, ctrl, work, uint64(n))
		launch(pairsFn, blocksNT, n, 128, ctrl, data, indices, work, uint64(n), uint64(nt))
		launch(gatherFn, blocksN, 1, 128, ctrl, data, indices, work, uint64(n), uint64(nt))
	}
	beforeDAT := func(launch nedoLaunch) {
		launch(planesFn, blocksNT, n, 128, ctrl, data, g.deviceOut, indices, work, uint64(n), uint64(nt))
	}
	exec, err := build(beforePins, beforeDAT)
	if err != nil {
		return err
	}
	g.fast.meshExec = exec
	return nil
}
