//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"errors"
	"fmt"
	"math"
	"unsafe"

	"m31labs.dev/eos/runtime/nedo"
)

var _ nedo.ContactFreePredictor = (*NeDOSolver)(nil)

var _ nedo.AnalyticalPredictor = (*NeDOSolver)(nil)

const nedoMaxAnalyticalColliders = 64

// Layout additions over the contact-free ctrl (16+17n floats):
// header at 16+17n = [count, FrictionSmoothVel, ContactRadius, mesh status],
// then count records x 12 floats (A,B,C in order). Capacity is allocated
// for 64 records. Upload only populated records, appending stiffness
// and friction for mesh iterations. Mesh status is 0 (off), 1 (active)
// or 2 (overflow at any point during this substep).
func nedoCtrlHeaderOff(n int) int             { return 16 + 17*n }
func nedoAnalyticalUploadFloats(n, c int) int { return 16 + 17*n + 4 + 12*c }
func nedoAnalyticalCtrlFloats(n int) int {
	return nedoAnalyticalUploadFloats(n, nedoMaxAnalyticalColliders)
}

func stageAnalyticalColliders(c []float32, n int, colliders []nedo.ColliderRecord, frictionSmoothVel, contactRadius float32) bool {
	if len(colliders) > nedoMaxAnalyticalColliders {
		return false
	}
	base := nedoCtrlHeaderOff(n)
	if len(c) < nedoAnalyticalUploadFloats(n, len(colliders)) {
		return false
	}
	c[base] = float32(len(colliders))
	c[base+1] = frictionSmoothVel
	c[base+2] = contactRadius
	c[base+3] = 0
	for i, r := range colliders {
		o := base + 4 + 12*i
		copy(c[o:o+4], r.A[:])
		copy(c[o+4:o+8], r.B[:])
		copy(c[o+8:o+12], r.C[:])
	}
	return true
}

// The iteration graph shares elastic and network buffers with the two
// individual graphs. One stream owns the workspace for the entire substep.
type nedoIterations struct {
	exec     uintptr
	meshExec uintptr
	ctrl     uint64
	data     uint64
	stage    []float32
}

func (g *NeDOSolver) recordIterations(data uint64, indices uint64, elastic func(nedoLaunch)) error {
	n := g.vertices
	if n < 1 || n > (math.MaxInt32-nedoAnalyticalCtrlFloats(0)-2)/17 {
		return fmt.Errorf("cuda nedo: invalid vertex count %d", n)
	}
	ctrlFloats := nedoAnalyticalCtrlFloats(n) + 2
	r := g.r
	var host unsafe.Pointer
	if err := routedCUDAError("allocate NeDO iteration staging", r.d.hostAlloc(&host, uintptr(4*ctrlFloats), 0)); err != nil {
		return err
	}
	r.hostAllocations = append(r.hostAllocations, host)
	g.fast = &nedoIterations{data: data, stage: unsafe.Slice((*float32)(host), ctrlFloats)}
	if err := r.allocate(&g.fast.ctrl, 4*ctrlFloats, true); err != nil {
		return err
	}
	k := g.cfg.KHis
	var inertia, pins, rms, dat, correction, history uintptr
	for _, fn := range []struct {
		name string
		ptr  *uintptr
	}{
		{"nedo_inertia", &inertia},
		{"nedo_pins", &pins},
		{"nedo_rms", &rms},
		{"nedo_dat", &dat},
		{"nedo_correction", &correction},
		{"nedo_history", &history},
	} {
		if err := routedCUDAError(fn.name, r.d.function(fn.ptr, r.module, fn.name)); err != nil {
			return err
		}
	}

	blocks := (n + 127) / 128
	build := func(beforePins, beforeDAT func(nedoLaunch)) (uintptr, error) {
		return g.capture(0, 0, nil, nil, func(launch nedoLaunch) {
			launch(inertia, blocks, 1, 128, g.fast.ctrl, data, g.deviceIn, g.deviceOut, uint64(n), uint64(k))
			elastic(launch)
			if beforePins != nil {
				beforePins(launch)
			}
			launch(pins, blocks, 1, 128, g.fast.ctrl, data, g.deviceIn, g.deviceOut, uint64(n), uint64(k))
			launch(rms, 1, 1, 128, g.fast.ctrl, data, g.deviceIn, g.deviceOut, uint64(n), uint64(k))
			g.network(launch)
			if beforeDAT != nil {
				beforeDAT(launch)
			}
			launch(dat, blocks, 1, 128, g.fast.ctrl, data, g.deviceIn, g.deviceOut, uint64(n), uint64(k))
			launch(correction, 1, 1, 128, g.fast.ctrl, data, g.deviceIn, g.deviceOut, uint64(n), uint64(k))
			launch(history, blocks, 1, 128, g.fast.ctrl, data, g.deviceIn, g.deviceOut, uint64(n), uint64(k))
		})
	}
	exec, err := build(nil, nil)
	if err != nil {
		return err
	}
	g.fast.exec = exec
	return g.recordMesh(indices, build)
}

func (g *NeDOSolver) runIterations(count, uploadFloats int, mesh bool) error {
	n := g.vertices
	r := g.r
	return r.withContext(func() error {
		stream := r.decodeGraphs.stream
		exec := g.fast.exec
		if mesh {
			exec = g.fast.meshExec
		}
		err := func() error {
			if err := routedCUDAError("upload NeDO ctrl", g.upload(g.fast.ctrl, unsafe.Pointer(&g.fast.stage[0]), uintptr(uploadFloats*4), stream)); err != nil {
				return err
			}
			if err := routedCUDAError("upload NeDO data", g.upload(g.fast.data, unsafe.Pointer(&g.stage[0]), uintptr(len(g.stage)*4), stream)); err != nil {
				return err
			}
			if err := routedCUDAError("upload NeDO predictor input", g.upload(g.deviceIn+uint64(12*n), unsafe.Pointer(&g.hostIn[3*n]), uintptr((len(g.hostIn)-3*n)*4), stream)); err != nil {
				return err
			}
			for range count {
				if err := routedCUDAError("launch NeDO iteration graph", r.decodeGraphs.launch(exec, stream)); err != nil {
					return err
				}
			}
			prefix := 16 + 3*n
			if err := routedCUDAError("download NeDO anchors", g.download(unsafe.Pointer(&g.fast.stage[0]), g.fast.ctrl, uintptr(prefix*4), stream)); err != nil {
				return err
			}
			if err := routedCUDAError("download NeDO state", g.download(unsafe.Pointer(&g.stage[6]), g.fast.data+6*4, uintptr((len(g.stage)-6)*4), stream)); err != nil {
				return err
			}
			off := 3 * n
			if err := routedCUDAError("download NeDO predictor history", g.download(unsafe.Pointer(&g.hostIn[off]), g.deviceIn+uint64(off*4), uintptr((len(g.hostIn)-off)*4), stream)); err != nil {
				return err
			}
			if mesh {
				headerOff := nedoCtrlHeaderOff(n)
				if err := routedCUDAError("download NeDO mesh header", g.download(unsafe.Pointer(&g.fast.stage[headerOff+3]), g.fast.ctrl+uint64((headerOff+3)*4), 4, stream)); err != nil {
					return err
				}
			}
			return nil
		}()
		if syncErr := routedCUDAError("synchronize NeDO iterations", g.syncStream(stream)); syncErr != nil {
			return errors.Join(err, syncErr)
		}
		return err
	})
}

// SolveContactFree keeps the entire iteration loop on the device.
func (g *NeDOSolver) SolveContactFree(s *nedo.DeformableSim, invH, invH2, gamma float32, iterations int) (float32, error) {
	return g.solveIterations(s, invH, invH2, gamma, iterations, nil, false)
}

// SolveAnalytical stages colliders once per substep. With larger batches
// the existing hybrid loop still offloads elasticity and learned proposals.
func (g *NeDOSolver) SolveAnalytical(s *nedo.DeformableSim, invH, invH2, gamma float32, iterations int, colliders []nedo.ColliderRecord) (float32, bool, error) {
	if len(colliders) == 0 || len(colliders) > nedoMaxAnalyticalColliders || (s != nil && s.Material.EnableSelfContact) {
		return 0, false, nil
	}
	residual, err := g.solveIterations(s, invH, invH2, gamma, iterations, colliders, false)
	return residual, true, err
}

func (g *NeDOSolver) solveIterations(s *nedo.DeformableSim, invH, invH2, gamma float32, iterations int, colliders []nedo.ColliderRecord, mesh bool) (float32, error) {
	if g == nil || g.fast == nil || g.NeDOPredictor == nil || g.r == nil {
		return 0, fmt.Errorf("cuda nedo: closed solver")
	}
	r := g.r
	r.mu.Lock()
	defer r.mu.Unlock()

	n := g.vertices
	if r.lib == 0 || s == nil || s != g.sim || n <= 0 || iterations <= 0 {
		return 0, fmt.Errorf("cuda nedo: closed solver or changed simulation buffers")
	}
	if !(invH > 0 && invH <= math.MaxFloat32 && invH2 > 0 && invH2 <= math.MaxFloat32 && gamma >= 0 && gamma <= 1) {
		return 0, fmt.Errorf("cuda nedo: invalid inertia parameters")
	}
	history := s.History
	if history == nil || history.NumVerts != n || history.KHis != g.cfg.KHis || !(history.Scale > 0 && history.Scale <= math.MaxFloat32) {
		return 0, fmt.Errorf("cuda nedo: invalid history state")
	}
	k := history.KHis
	n3 := 3 * n

	if len(s.Positions) != n3 || len(s.Velocities) != n3 || len(s.PrevVelocities) != n3 || len(s.PrevPositions) != n3 ||
		len(s.InertialTarget) != n3 || len(s.AnchorPositions) != n3 || len(s.Normals) != n3 || len(s.Grad) != n3 ||
		len(s.Masses) != n || len(s.InvMasses) != n || len(s.Pinned) != n {
		return 0, fmt.Errorf("cuda nedo: changed simulation buffers")
	}
	hingeLen := len(g.stage) - 6 - 2*n3
	if hingeLen < 0 || hingeLen%4 != 0 || len(s.HingeState) != hingeLen {
		return 0, fmt.Errorf("cuda nedo: changed simulation buffers")
	}
	if len(history.GradHist) != k*n3 || len(history.DXHist) != k*n3 {
		return 0, fmt.Errorf("cuda nedo: changed history buffers")
	}
	if len(g.fast.stage) != nedoAnalyticalCtrlFloats(n)+2 || len(g.hostIn) != n*(3+6*k)+2 || len(g.hostOut) < n3+2 {
		return 0, fmt.Errorf("cuda nedo: invalid staging buffers")
	}

	histEps := history.RMSEps
	if histEps <= 0 {
		histEps = nedo.DefaultRMSEps
	}
	histMin := history.ScaleMin
	if histMin <= 0 {
		histMin = nedo.DefaultScaleMin
	}
	histMax := history.ScaleMax
	if histMax <= histMin {
		histMax = nedo.DefaultScaleMax
	}

	// Elastic data: material[6], pos[3n], grad[3n], hinge[4H].
	v := g.stage
	m := s.Material
	v[0], v[1], v[2] = m.Mu, m.Lambda, m.Thickness
	v[3], v[4], v[5] = m.BendingStiffness, m.PlasticYieldAngle, m.PlasticHardening
	copy(v[6:], s.Positions)

	copy(v[6+2*n3:], s.HingeState)

	// ctrl[0..15], then anchor, actual, invMass, mass, target, prev, normal.
	c := g.fast.stage
	c[0], c[1], c[2] = invH, invH2, gamma
	c[3], c[4], c[5] = m.QueryRadius, m.DragCoeff, m.LiftCoeff
	copy(c[6:9], m.Wind[:])
	c[9] = g.cfg.RMSEps
	c[10], c[11], c[12] = histEps, histMin, histMax
	c[13], c[14], c[15] = 0, 0, 0

	anchorOff := 16
	actualOff := anchorOff + n3
	invMassOff := actualOff + n3
	massOff := invMassOff + n
	targetOff := massOff + n
	prevOff := targetOff + n3
	normalOff := prevOff + n3

	copy(c[anchorOff:], s.AnchorPositions)
	copy(c[invMassOff:], s.InvMasses)
	copy(c[massOff:], s.Masses)
	copy(c[targetOff:], s.InertialTarget)
	copy(c[prevOff:], s.PrevPositions)
	copy(c[normalOff:], s.Normals)

	// Network input: gradient[3n], GradHist[k*3n], DXHist[k*3n], rms, scale.
	// The kernel sequence overwrites the gradient segment.

	copy(g.hostIn[n3:], history.GradHist)
	copy(g.hostIn[n3+k*n3:], history.DXHist)
	scaleIdx := n*(3+6*k) + 1
	g.hostIn[scaleIdx-1] = 0
	g.hostIn[scaleIdx] = history.Scale

	if !stageAnalyticalColliders(c, n, colliders, m.FrictionSmoothVel, m.ContactRadius) {
		return 0, fmt.Errorf("cuda nedo: invalid analytical staging")
	}
	uploadFloats := nedoAnalyticalUploadFloats(n, len(colliders))
	if mesh {
		c[nedoCtrlHeaderOff(n)+3] = 1
		c[uploadFloats] = m.ContactStiffness
		c[uploadFloats+1] = m.Friction
		uploadFloats += 2
	}
	if err := g.runIterations(iterations, uploadFloats, mesh); err != nil {
		return 0, err
	}
	if mesh {
		switch c[nedoCtrlHeaderOff(n)+3] {
		case 1:
		case 2:
			// No state has been copied into s yet. The caller can safely
			// replay the full iteration group, including plasticity and history.
			return 0, errMeshCapacity
		default:
			return 0, fmt.Errorf("cuda nedo: invalid mesh solver state")
		}
	}

	switch c[15] {
	case 0:
	case 1:
		return 0, fmt.Errorf("cuda nedo: invalid gradient rms")
	case 2:
		return 0, fmt.Errorf("cuda nedo: invalid prediction or scale")
	default:
		return 0, fmt.Errorf("cuda nedo: invalid solver state")
	}
	scale := g.hostIn[scaleIdx]
	if !(scale > 0 && scale <= math.MaxFloat32) {
		return 0, fmt.Errorf("cuda nedo: invalid prediction or scale")
	}
	residualSq := c[13]
	if residualSq < 0 || math.IsNaN(float64(residualSq)) || math.IsInf(float64(residualSq), 0) {
		return 0, fmt.Errorf("cuda nedo: invalid residual")
	}

	copy(s.Positions, v[6:6+n3])
	copy(s.Grad, v[6+n3:6+2*n3])
	copy(s.HingeState, v[6+2*n3:])
	copy(s.AnchorPositions, c[anchorOff:anchorOff+n3])
	copy(history.GradHist, g.hostIn[n3:n3+k*n3])
	copy(history.DXHist, g.hostIn[n3+k*n3:n3+2*k*n3])
	history.Scale = scale

	return float32(math.Sqrt(float64(residualSq))), nil
}
