//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"math"
	"slices"
	"unsafe"

	"m31labs.dev/eos/runtime/nedo"
)

func (g *NeDOSolver) recordElastic() error {
	n := g.vertices
	var idx []uint32
	var rest []float32
	var slots, elements, hinges, dm int
	kind := "nedo_tri"
	if c := g.cloth; c != nil {
		elements, hinges = c.NumTris, c.NumHinges
		if c.NumVerts != n || elements < 1 || elements > math.MaxInt32/4 || hinges < 0 || hinges > math.MaxInt32/4 || len(c.Triangles) != elements*3 || len(c.DmInv) != elements*4 || len(c.RestAreas) != elements || len(c.HingeVerts) != hinges*4 || len(c.HingeWeights) != hinges {
			return fmt.Errorf("cuda nedo: invalid cloth geometry")
		}
		slots, dm = len(c.Triangles), len(c.DmInv)
		idx = slices.Concat(c.Triangles, c.HingeVerts)
		rest = slices.Concat(c.DmInv, c.RestAreas, c.HingeWeights)
	} else {
		t := g.tet
		elements = t.NumTets
		if t.NumVerts != n || elements < 1 || elements > math.MaxInt32/9 || len(t.Tets) != 4*elements || len(t.DmInv) != elements*9 || len(t.RestVolumes) != elements {
			return fmt.Errorf("cuda nedo: invalid tet geometry")
		}
		kind = "nedo_tet"
		slots, dm = len(t.Tets), len(t.DmInv)
		idx = t.Tets
		rest = slices.Concat(t.DmInv, t.RestVolumes)
	}
	incidence, err := nedoIncidentCSR(n, idx)
	if err != nil {
		return err
	}
	r := g.r
	return r.withContext(func() error {
		var element, bend, gather uintptr
		for _, k := range []struct {
			name string
			fn   *uintptr
		}{{kind, &element}, {"nedo_bend", &bend}, {"nedo_gather", &gather}} {
			if err := routedCUDAError(k.name, r.d.function(k.fn, r.module, k.name)); err != nil {
				return err
			}
		}
		// Pinned input: six material scalars, positions, inertial gradients,
		// hinge states. Only the updated gradient and states need readback.
		count := 6 + 6*n + 4*hinges
		var host unsafe.Pointer
		if err := routedCUDAError("allocate NeDO physics staging", r.d.hostAlloc(&host, uintptr(4*count), 0)); err != nil {
			return err
		}
		r.hostAllocations = append(r.hostAllocations, host)
		g.stage = unsafe.Slice((*float32)(host), count)
		var data, indices, csr, geometry, partials uint64
		for _, buf := range []struct {
			dst   *uint64
			words int
			src   unsafe.Pointer
		}{
			{&data, count, nil}, {&partials, 3 * len(idx), nil},
			{&indices, len(idx), unsafe.Pointer(&idx[0])}, {&csr, len(incidence), unsafe.Pointer(&incidence[0])}, {&geometry, len(rest), unsafe.Pointer(&rest[0])},
		} {
			if err := r.allocate(buf.dst, buf.words*4, true); err != nil {
				return err
			}
			if buf.src != nil {
				if err := routedCUDAError("upload NeDO geometry", r.d.upload(*buf.dst, buf.src, uintptr(buf.words*4))); err != nil {
					return err
				}
			}
		}
		pos := data + 6*4
		grad := pos + uint64(3*n*4)
		measure := geometry + uint64(dm*4)
		elastic := func(launch nedoLaunch) {
			launch(element, (elements+127)/128, 1, 128, pos, indices, geometry, measure, data, partials, uint64(elements))
			if hinges > 0 {
				launch(bend, (hinges+127)/128, 1, 128, pos, indices+uint64(slots*4), measure+uint64(elements*4), data, grad+uint64(3*n*4), partials+uint64(3*slots*4), uint64(hinges))
			}
			launch(gather, (n+127)/128, 1, 128, partials, csr, grad, uint64(n))
		}
		g.elasticExec, err = g.capture(data, grad, g.stage, g.stage[6+3*n:], elastic)
		if err != nil {
			return err
		}
		return g.recordIterations(data, indices, elastic)
	})
}

func (g *NeDOSolver) AddElasticGradients(s *nedo.DeformableSim) error {
	r := g.r
	r.mu.Lock()
	defer r.mu.Unlock()
	n3 := 3 * g.vertices
	if r.lib == 0 || s != g.sim || len(s.Positions) != n3 || len(s.Grad) != n3 || len(s.HingeState) != len(g.stage)-6-2*n3 {
		return fmt.Errorf("cuda nedo: closed solver or changed simulation buffers")
	}
	m := s.Material
	v := g.stage
	v[0], v[1], v[2] = m.Mu, m.Lambda, m.Thickness
	v[3], v[4], v[5] = m.BendingStiffness, m.PlasticYieldAngle, m.PlasticHardening
	copy(v[6:], s.Positions)
	copy(v[6+n3:], s.Grad)
	copy(v[6+2*n3:], s.HingeState)
	if err := g.replay(g.elasticExec); err != nil {
		return err
	}
	copy(s.Grad, v[6+n3:])
	copy(s.HingeState, v[6+2*n3:])
	return nil
}
