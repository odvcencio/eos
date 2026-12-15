package nedo_test

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"m31labs.dev/eos/runtime/nedo"
)

func buildGridCloth(rows, cols int, width, height, yHeight float32, horizontal bool, pinTopCorners bool) (*nedo.ClothMesh, error) {
	n := rows * cols
	pos := make([]float32, 3*n)
	pinned := make([]bool, n)
	for r := 0; r < rows; r++ {
		u := float32(r) / float32(rows-1)
		for c := 0; c < cols; c++ {
			v := float32(c) / float32(cols-1)
			i := r*cols + c
			if horizontal {
				pos[i*3+0] = (v - 0.5) * width
				pos[i*3+1] = yHeight
				pos[i*3+2] = (u - 0.5) * height
			} else {
				pos[i*3+0] = (v - 0.5) * width
				pos[i*3+1] = yHeight - u*height
				pos[i*3+2] = 0
			}
		}
	}
	if pinTopCorners {
		pinned[0] = true
		pinned[cols-1] = true
	}
	tris := make([]uint32, 0, (rows-1)*(cols-1)*6)
	for r := 0; r < rows-1; r++ {
		for c := 0; c < cols-1; c++ {
			i00 := uint32(r*cols + c)
			i01 := uint32(r*cols + c + 1)
			i10 := uint32((r+1)*cols + c)
			i11 := uint32((r+1)*cols + c + 1)
			// Consistent CCW orientation.
			tris = append(tris, i00, i10, i01)
			tris = append(tris, i01, i10, i11)
		}
	}
	return nedo.NewClothMesh(pos, tris, pinned)
}

func buildTetBar(nx, ny, nz int, dx, dy, dz float32) (*nedo.TetMesh, error) {
	vx, vy, vz := nx+1, ny+1, nz+1
	n := vx * vy * vz
	pos := make([]float32, 3*n)
	pinned := make([]bool, n)
	idx := func(ix, iy, iz int) uint32 {
		return uint32((ix*vy+iy)*vz + iz)
	}
	for ix := 0; ix < vx; ix++ {
		for iy := 0; iy < vy; iy++ {
			for iz := 0; iz < vz; iz++ {
				id := int(idx(ix, iy, iz))
				pos[id*3+0] = float32(ix) * dx
				pos[id*3+1] = (float32(iy) - 0.5*float32(ny)) * dy
				pos[id*3+2] = (float32(iz) - 0.5*float32(nz)) * dz
				if ix == 0 {
					pinned[id] = true
				}
			}
		}
	}
	// 5-tet decomposition of each hexahedral cell (with checkerboard parity for
	// conforming shared diagonal faces and strictly positive signed volume).
	tets := make([]uint32, 0, nx*ny*nz*5*4)
	addPositiveTet := func(a, b, c, d uint32) {
		p := func(u uint32) [3]float64 {
			return [3]float64{float64(pos[u*3]), float64(pos[u*3+1]), float64(pos[u*3+2])}
		}
		p0, p1, p2, p3 := p(a), p(b), p(c), p(d)
		e1 := [3]float64{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]}
		e2 := [3]float64{p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]}
		e3 := [3]float64{p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]}
		cr := [3]float64{
			e2[1]*e3[2] - e2[2]*e3[1],
			e2[2]*e3[0] - e2[0]*e3[2],
			e2[0]*e3[1] - e2[1]*e3[0],
		}
		det := e1[0]*cr[0] + e1[1]*cr[1] + e1[2]*cr[2]
		if det < 0 {
			c, d = d, c
		}
		tets = append(tets, a, b, c, d)
	}
	for ix := 0; ix < nx; ix++ {
		for iy := 0; iy < ny; iy++ {
			for iz := 0; iz < nz; iz++ {
				v000 := idx(ix, iy, iz)
				v100 := idx(ix+1, iy, iz)
				v010 := idx(ix, iy+1, iz)
				v110 := idx(ix+1, iy+1, iz)
				v001 := idx(ix, iy, iz+1)
				v101 := idx(ix+1, iy, iz+1)
				v011 := idx(ix, iy+1, iz+1)
				v111 := idx(ix+1, iy+1, iz+1)
				if (ix+iy+iz)%2 == 0 {
					addPositiveTet(v000, v100, v110, v101)
					addPositiveTet(v000, v110, v010, v011)
					addPositiveTet(v000, v011, v001, v101)
					addPositiveTet(v111, v110, v011, v101)
					addPositiveTet(v000, v110, v011, v101)
				} else {
					addPositiveTet(v100, v110, v010, v111)
					addPositiveTet(v000, v100, v010, v001)
					addPositiveTet(v100, v101, v001, v111)
					addPositiveTet(v010, v011, v001, v111)
					addPositiveTet(v100, v010, v001, v111)
				}
			}
		}
	}
	return nedo.NewTetMesh(pos, tets, pinned)
}

func TestColliderRecordBytesRoundTrip(t *testing.T) {
	cols := []nedo.ColliderRecord{
		nedo.NewPlaneCollider([3]float32{0, 1, 0}, 0.25, 1000, 0.4, 0.02),
		nedo.NewSphereCollider([3]float32{1, 2, 3}, 0.5, 1500, 0.3, 0.01),
		nedo.NewCapsuleCollider([3]float32{0, 1, 0}, [3]float32{0, 2, 0}, 0.25, 1200, 0.5, 0.015),
		nedo.NewBoxCollider([3]float32{4, 5, 6}, [3]float32{1, 2, 3}, 0.05, 800, 0.2, 0.01),
	}
	raw := nedo.MarshalCollidersBytes(cols)
	if len(raw) != len(cols)*nedo.ColliderRecordBytes {
		t.Fatalf("packed collider bytes = %d, want %d", len(raw), len(cols)*nedo.ColliderRecordBytes)
	}
	got, err := nedo.UnmarshalCollidersBytes(raw)
	if err != nil {
		t.Fatalf("UnmarshalCollidersBytes: %v", err)
	}
	if len(got) != len(cols) {
		t.Fatalf("decoded collider count = %d, want %d", len(got), len(cols))
	}
	for i := range cols {
		if got[i] != cols[i] {
			t.Fatalf("collider[%d] mismatch: got %+v, want %+v", i, got[i], cols[i])
		}
		if got[i].Kind() != nedo.ColliderKind(i) {
			t.Fatalf("collider[%d].Kind() = %d, want %d", i, got[i].Kind(), i)
		}
	}
}

func TestHangingClothDrapeStability(t *testing.T) {
	mesh, err := buildGridCloth(8, 8, 1.0, 1.0, 2.0, false, true)
	if err != nil {
		t.Fatalf("buildGridCloth: %v", err)
	}
	if mesh.NumVerts != 64 || mesh.NumTris != 98 || mesh.NumHinges == 0 {
		t.Fatalf("unexpected cloth topology: verts=%d tris=%d hinges=%d", mesh.NumVerts, mesh.NumTris, mesh.NumHinges)
	}
	mat := nedo.DefaultClothMaterial()
	mat.Wind = [3]float32{0.0, 0.0, 1.2}
	sim, err := nedo.NewClothSim(mesh, mat, nil)
	if err != nil {
		t.Fatalf("NewClothSim: %v", err)
	}

	p0Init := [3]float32{sim.Positions[0], sim.Positions[1], sim.Positions[2]}
	pCornerIdx := 7 * 3
	pCornerInit := [3]float32{sim.Positions[pCornerIdx], sim.Positions[pCornerIdx+1], sim.Positions[pCornerIdx+2]}

	var lastStats nedo.StepStats
	for step := 0; step < 10; step++ {
		lastStats = sim.Step(1.0/60.0, 2, 6, nil)
		for i, v := range sim.Positions {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("step %d non-finite position[%d] = %v", step, i, v)
			}
			if math.Abs(float64(v)) > 20.0 {
				t.Fatalf("step %d exploded position[%d] = %v", step, i, v)
			}
		}
		// Verify all vertex normals are unit length.
		for i := 0; i < sim.NumVerts; i++ {
			nx, ny, nz := sim.Normals[i*3], sim.Normals[i*3+1], sim.Normals[i*3+2]
			l := math.Sqrt(float64(nx*nx + ny*ny + nz*nz))
			if math.Abs(l-1.0) > 1e-4 {
				t.Fatalf("step %d vertex %d normal length = %g, want 1.0", step, i, l)
			}
		}
	}

	// Pinned corners must remain strictly fixed.
	if sim.Positions[0] != p0Init[0] || sim.Positions[1] != p0Init[1] || sim.Positions[2] != p0Init[2] {
		t.Fatalf("pinned corner 0 moved: %v -> %v", p0Init, sim.Positions[:3])
	}
	if sim.Positions[pCornerIdx] != pCornerInit[0] || sim.Positions[pCornerIdx+1] != pCornerInit[1] || sim.Positions[pCornerIdx+2] != pCornerInit[2] {
		t.Fatalf("pinned corner 7 moved: %v -> %v", pCornerInit, sim.Positions[pCornerIdx:pCornerIdx+3])
	}

	// Bottom middle vertex must deflect under wind + gravity.
	midBottom := (7*8 + 3) * 3
	dz := math.Abs(float64(sim.Positions[midBottom+2] - mesh.RestPositions[midBottom+2]))
	dy := math.Abs(float64(sim.Positions[midBottom+1] - mesh.RestPositions[midBottom+1]))
	if dz+dy < 1e-4 {
		t.Fatalf("cloth failed to deform under gravity/wind: dy=%g dz=%g", dy, dz)
	}
	t.Logf("hanging cloth 10 steps: maxResidual=%.4g bottomDisp=(dy=%.4f, dz=%.4f) scale=%.4g",
		lastStats.MaxResidual, dy, dz, lastStats.FinalScale)
}

func TestClothDropSphereAndGroundDATPenetrationFree(t *testing.T) {
	// Horizontal 9x9 cloth starting at y = 0.72 dropping directly onto a sphere
	// centered at (0, 0.35, 0) with radius 0.30 (top at y = 0.65) and a ground plane y = 0.
	mesh, err := buildGridCloth(9, 9, 1.0, 1.0, 0.72, true, false)
	if err != nil {
		t.Fatalf("buildGridCloth: %v", err)
	}
	mat := nedo.DefaultClothMaterial()
	mat.Mu = 80.0
	mat.Lambda = 80.0
	mat.BendingStiffness = 0.1
	mat.ContactStiffness = 2500.0
	mat.ContactRadius = 0.02
	mat.QueryRadius = 0.12
	mat.DATRelaxation = 0.85
	sim, err := nedo.NewClothSim(mesh, mat, nil)
	if err != nil {
		t.Fatalf("NewClothSim: %v", err)
	}

	sphereCenter := [3]float32{0, 0.35, 0}
	sphereRadius := float32(0.30)
	colliders := []nedo.ColliderRecord{
		nedo.NewPlaneCollider([3]float32{0, 1, 0}, 0.0, 2500.0, 0.5, 0.02),
		nedo.NewSphereCollider(sphereCenter, sphereRadius, 2500.0, 0.4, 0.02),
	}

	var worstPen float32
	var worstHits int
	for step := 0; step < 45; step++ {
		st := sim.Step(1.0/60.0, 2, 6, colliders)
		if st.MaxPenetration > worstPen {
			worstPen = st.MaxPenetration
		}
		if st.Intersections > worstHits {
			worstHits = st.Intersections
		}
		if st.MaxPenetration != 0 || st.Intersections != 0 {
			t.Fatalf("step %d DAT violated penetration-free guarantee: MaxPenetration=%g Intersections=%d",
				step, st.MaxPenetration, st.Intersections)
		}
	}

	// Verify cloth actually fell and draped over the sphere:
	// center vertex stays above sphere apex (y >= 0.65), while corner vertices drape below sphere apex!
	centerVert := 4*9 + 4
	centerY := sim.Positions[centerVert*3+1]
	cornerY := sim.Positions[0*3+1]
	if centerY < sphereCenter[1]+sphereRadius {
		t.Fatalf("center vertex penetrated sphere top: y=%g < %g", centerY, sphereCenter[1]+sphereRadius)
	}
	if cornerY >= centerY-0.02 {
		t.Fatalf("cloth did not drape over sphere: centerY=%g cornerY=%g", centerY, cornerY)
	}
	if cornerY <= 0 {
		t.Fatalf("corner vertex penetrated ground plane: y=%g", cornerY)
	}
	t.Logf("cloth drop sphere+plane 45 steps: MaxPenetration=%g Intersections=%d centerY=%.4f cornerY=%.4f",
		worstPen, worstHits, centerY, cornerY)
}

func TestTetBarTwistElasticityAndEnergyDrop(t *testing.T) {
	mesh, err := buildTetBar(4, 1, 1, 0.25, 0.25, 0.25)
	if err != nil {
		t.Fatalf("buildTetBar: %v", err)
	}
	for i, v := range mesh.RestVolumes {
		if v <= 0 {
			t.Fatalf("tet %d has non-positive rest volume %g", i, v)
		}
	}

	mat := nedo.DefaultTetMaterial()
	mat.Density = 10.0
	mat.Mu = 250.0
	mat.Lambda = 500.0
	mat.Damping = 4.0
	mat.Gravity = [3]float32{0, 0, 0} // isolate pure 3D twist elasticity
	mat.QueryRadius = 0.5
	sim, err := nedo.NewTetSim(mesh, mat, nil)
	if err != nil {
		t.Fatalf("NewTetSim: %v", err)
	}

	if eRest := sim.ElasticEnergy(); eRest > 1e-6 {
		t.Fatalf("rest tet bar energy = %g, want ~0", eRest)
	}

	// Apply a 45-degree linear twist along the X axis around y=0, z=0.
	const maxTwist = math.Pi / 4.0
	for i := 0; i < sim.NumVerts; i++ {
		if sim.Pinned[i] {
			continue
		}
		x := sim.Positions[i*3+0]
		y := sim.Positions[i*3+1]
		z := sim.Positions[i*3+2]
		angle := maxTwist * float64(x) // x in [0, 1]
		c, s := float32(math.Cos(angle)), float32(math.Sin(angle))
		sim.Positions[i*3+1] = c*y - s*z
		sim.Positions[i*3+2] = s*y + c*z
	}
	copy(sim.PrevPositions, sim.Positions)

	initEnergy := sim.ElasticEnergy()
	if initEnergy <= 0.05 {
		t.Fatalf("twisted tet bar initial elastic energy = %g, want > 0.05", initEnergy)
	}

	// Measure initial twist angle at tip (ix == 4).
	tipAngle := func() float64 {
		var sum float64
		count := 0
		for i := 0; i < sim.NumVerts; i++ {
			if mesh.RestPositions[i*3+0] > 0.99 {
				ry, rz := float64(mesh.RestPositions[i*3+1]), float64(mesh.RestPositions[i*3+2])
				cy, cz := float64(sim.Positions[i*3+1]), float64(sim.Positions[i*3+2])
				a0 := math.Atan2(rz, ry)
				a1 := math.Atan2(cz, cy)
				d := a1 - a0
				for d > math.Pi {
					d -= 2 * math.Pi
				}
				for d < -math.Pi {
					d += 2 * math.Pi
				}
				sum += math.Abs(d)
				count++
			}
		}
		return sum / float64(count)
	}
	initTipAngle := tipAngle()

	for step := 0; step < 30; step++ {
		sim.Step(1.0/60.0, 2, 8, nil)
		for idx, val := range sim.Positions {
			if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
				t.Fatalf("step %d non-finite tet pos[%d] = %v", step, idx, val)
			}
		}
	}

	finalEnergy := sim.ElasticEnergy()
	finalTipAngle := tipAngle()
	if finalEnergy >= 0.25*initEnergy {
		t.Fatalf("tet bar elastic energy did not drop sufficiently: init=%g final=%g (ratio=%.3f)",
			initEnergy, finalEnergy, finalEnergy/initEnergy)
	}
	if finalTipAngle >= 0.5*initTipAngle {
		t.Fatalf("tet bar tip did not untwist: initAngle=%.4f rad finalAngle=%.4f rad", initTipAngle, finalTipAngle)
	}
	t.Logf("tet bar twist 30 steps: energy %.4f -> %.4f (%.1f%% drop), tipAngle %.3f -> %.3f rad",
		initEnergy, finalEnergy, 100.0*(1.0-finalEnergy/initEnergy), initTipAngle, finalTipAngle)
}

func TestElastoplasticHingePermanentBendRetention(t *testing.T) {
	// Single interior hinge along edge (0, 1) with wings v2=(0.5, 0, 1) and v3=(0.5, 0, -1).
	restPos := []float32{
		0.0, 0.0, 0.0, // v0 (hinge)
		1.0, 0.0, 0.0, // v1 (hinge)
		0.5, 0.0, 1.0, // v2 (wing A)
		0.5, 0.0, -1.0, // v3 (wing B)
	}
	tris := []uint32{
		0, 1, 2,
		1, 0, 3,
	}
	// Pin hinge edge v0, v1 and wing v3; bend wing v2 past yield, then release v2.
	pinned := []bool{true, true, true, true}

	runCase := func(yieldAngle, hardening float32) (committedPlastic, relaxedAngle float32) {
		mesh, err := nedo.NewClothMesh(restPos, tris, pinned)
		if err != nil {
			t.Fatalf("NewClothMesh: %v", err)
		}
		if mesh.NumHinges != 1 {
			t.Fatalf("expected 1 interior hinge, got %d", mesh.NumHinges)
		}
		mat := nedo.DefaultClothMaterial()
		mat.Density = 0.2
		mat.Mu = 200.0
		mat.Lambda = 200.0
		mat.BendingStiffness = 2.0
		mat.PlasticYieldAngle = yieldAngle
		mat.PlasticHardening = hardening
		mat.Damping = 6.0
		mat.Gravity = [3]float32{0, 0, 0}
		mat.QueryRadius = 0.5
		sim, err := nedo.NewClothSim(mesh, mat, nil)
		if err != nil {
			t.Fatalf("NewClothSim: %v", err)
		}

		// Bend wing v2 upward by 75 degrees (1.309 rad > yieldAngle 0.25 rad) while pinned to load.
		bendRad := 75.0 * math.Pi / 180.0
		sim.Positions[2*3+0] = 0.5
		sim.Positions[2*3+1] = float32(math.Sin(bendRad))
		sim.Positions[2*3+2] = float32(math.Cos(bendRad))
		copy(sim.PrevPositions, sim.Positions)

		// Hold load for 2 steps so Eq. 16 return mapping yields and commits plastic rest angle.
		sim.Step(1.0/60.0, 1, 4, nil)
		sim.Step(1.0/60.0, 1, 4, nil)
		committedPlastic = sim.HingePlasticAngles()[0]

		// Remove load by unpinning wing v2 and allow free elastic relaxation.
		sim.SetPinned(2, false)
		for step := 0; step < 60; step++ {
			sim.Step(1.0/60.0, 2, 8, nil)
		}
		relaxedAngle = sim.HingeAngles()[0]
		return committedPlastic, relaxedAngle
	}

	// Elastic control (PlasticYieldAngle = 0): no plastic angle, springs back flat near 0.
	elPlastic, elRelaxed := runCase(0.0, 0.0)
	if math.Abs(float64(elPlastic)) > 1e-6 {
		t.Fatalf("elastic hinge accumulated plastic angle %g, want 0", elPlastic)
	}
	if math.Abs(float64(elRelaxed)) > 0.12 {
		t.Fatalf("elastic hinge failed to spring back flat: relaxedAngle=%g rad", elRelaxed)
	}

	// Elastoplastic case (yield=0.25 rad, hardening=0.2): retains large permanent bend!
	plPlastic, plRelaxed := runCase(0.25, 0.2)
	if math.Abs(float64(plPlastic)) < 0.7 {
		t.Fatalf("elastoplastic hinge committed plastic angle = %g rad, want |p| >= 0.7", plPlastic)
	}
	if math.Abs(float64(plRelaxed)) < 0.6 {
		t.Fatalf("elastoplastic hinge failed to retain permanent bend after unload: relaxedAngle=%g rad (plastic=%g)",
			plRelaxed, plPlastic)
	}
	if math.Abs(float64(plRelaxed-plPlastic)) > 0.25 {
		t.Fatalf("elastoplastic hinge did not relax near plastic rest angle: relaxed=%g plastic=%g",
			plRelaxed, plPlastic)
	}
	t.Logf("hinge plasticity: elastic=(p=%.4f, relaxed=%.4f rad) plastic=(p=%.4f, relaxed=%.4f rad)",
		elPlastic, elRelaxed, plPlastic, plRelaxed)
}

func TestDeformableSimWithMLLFP16Weights(t *testing.T) {
	dir := t.TempDir()
	cfg := nedo.DefaultConfig(nedo.CompactLatentDim)
	wFP32, err := nedo.NewDeterministicWeights(cfg, 202612)
	if err != nil {
		t.Fatalf("NewDeterministicWeights: %v", err)
	}
	mllPath := filepath.Join(dir, "nedo_h32_fp16.mll")
	if err := wFP32.SaveMLL(mllPath, "fp16"); err != nil {
		t.Fatalf("SaveMLL(fp16): %v", err)
	}
	wMLL, err := nedo.LoadMLL(mllPath)
	if err != nil {
		t.Fatalf("LoadMLL: %v", err)
	}

	runSim := func(w *nedo.Weights) (*nedo.DeformableSim, nedo.StepStats) {
		mesh, err := buildGridCloth(5, 5, 0.8, 0.8, 0.5, true, false)
		if err != nil {
			t.Fatal(err)
		}
		mat := nedo.DefaultClothMaterial()
		mat.QueryRadius = 0.10
		sim, err := nedo.NewClothSim(mesh, mat, w)
		if err != nil {
			t.Fatal(err)
		}
		cols := []nedo.ColliderRecord{
			nedo.NewPlaneCollider([3]float32{0, 1, 0}, 0.0, 2000, 0.4, 0.02),
			nedo.NewSphereCollider([3]float32{0, 0.22, 0}, 0.20, 2000, 0.4, 0.02),
		}
		var st nedo.StepStats
		for step := 0; step < 8; step++ {
			st = sim.Step(1.0/60.0, 1, 4, cols)
			if st.MaxPenetration != 0 || st.Intersections != 0 {
				t.Fatalf("step %d NeDO+DAT penetrated: pen=%g hits=%d", step, st.MaxPenetration, st.Intersections)
			}
		}
		return sim, st
	}

	simFP32, stFP32 := runSim(wFP32)
	simMLL, stMLL := runSim(wMLL)

	var maxPosDiff float64
	for i := range simFP32.Positions {
		a, b := float64(simFP32.Positions[i]), float64(simMLL.Positions[i])
		if math.IsNaN(a) || math.IsNaN(b) || math.IsInf(a, 0) || math.IsInf(b, 0) {
			t.Fatalf("non-finite position at %d: fp32=%v mll=%v", i, a, b)
		}
		if d := math.Abs(a - b); d > maxPosDiff {
			maxPosDiff = d
		}
	}
	if maxPosDiff > 2e-3 {
		t.Fatalf("FP32 vs FP16 .mll trajectory maxPosDiff = %g, want <= 2e-3", maxPosDiff)
	}
	if stMLL.FinalScale <= 0 || math.IsNaN(float64(stMLL.FinalScale)) {
		t.Fatalf("invalid MLL final scale: %v", stMLL.FinalScale)
	}
	t.Logf("MLL FP16 sim parity (8 steps x 4 iters): maxPosDiff=%.3e fp32Scale=%.4g mllScale=%.4g maxPen=%g",
		maxPosDiff, stFP32.FinalScale, stMLL.FinalScale, stMLL.MaxPenetration)
}

func gradL2Norm(grad []float32) float64 {
	var sum float64
	for _, g := range grad {
		sum += float64(g) * float64(g)
	}
	return math.Sqrt(sum)
}

func TestDeformableSimTrainedNeDOvsGD(t *testing.T) {
	dir := os.Getenv("EOS_NEDO_MODEL_DIR")
	required := dir != ""
	if !required {
		dir = filepath.Join("..", "..", "..", "gosx", "examples", "gosx-docs", "public", "models")
	}
	type trainedModel struct {
		name      string
		path      string
		latentDim int
	}
	models := []trainedModel{
		{
			name:      "NeDO-96-FP16",
			path:      filepath.Join(dir, "eos-nedo-96-fp16.mll"),
			latentDim: nedo.DefaultLatentDim,
		},
		{
			name:      "NeDO-32-FP16",
			path:      filepath.Join(dir, "eos-nedo-32-fp16.mll"),
			latentDim: 32,
		},
	}
	// Keep coverage for checkouts that also have the older public models.
	for _, legacy := range []trainedModel{
		{"NeDO-96-Q8", filepath.Join(dir, "nedo-96-q8.mll"), 96},
		{"NeDO-32-FP16-legacy", filepath.Join(dir, "nedo-32-fp16.mll"), 32},
	} {
		if _, err := os.Stat(legacy.path); !os.IsNotExist(err) {
			models = append(models, legacy)
		}
	}

	const (
		dt         = float32(1.0 / 60.0)
		substeps   = 1
		iterations = 20
		numSteps   = 6
	)

	floorCols := []nedo.ColliderRecord{
		nedo.NewPlaneCollider([3]float32{0, 1, 0}, 0.0, 2000.0, 0.4, 0.015),
	}

	checkSimSafety := func(t *testing.T, label string, step int, sim *nedo.DeformableSim, st nedo.StepStats) {
		t.Helper()
		for i, v := range sim.Positions {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("%s step %d non-finite position[%d] = %v", label, step, i, v)
			}
		}
		for i, v := range sim.Grad {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("%s step %d non-finite grad[%d] = %v", label, step, i, v)
			}
		}
		for i := 0; i < sim.NumVerts; i++ {
			if y := sim.Positions[i*3+1]; y < 0 {
				t.Fatalf("%s step %d vertex %d penetrated floor y=%g < 0", label, step, i, y)
			}
		}
		if st.MaxPenetration != 0 || st.Intersections != 0 {
			t.Fatalf("%s step %d floor penetration: MaxPenetration=%g Intersections=%d",
				label, step, st.MaxPenetration, st.Intersections)
		}
	}

	runCloth := func(t *testing.T, w *nedo.Weights, gdStep float32) (finalMaxRes float32, finalGradL2 float64, finalScale float32, finalEnergy float32) {
		t.Helper()
		mesh, err := buildGridCloth(8, 8, 1.0, 1.0, 1.15, false, true)
		if err != nil {
			t.Fatalf("buildGridCloth: %v", err)
		}
		mat := nedo.DefaultClothMaterial()
		mat.Density = 0.5
		mat.Mu = 15.0
		mat.Lambda = 30.0
		mat.BendingStiffness = 1e-4
		mat.Damping = 0.5
		mat.Wind = [3]float32{0, 0, 0.5}
		mat.QueryRadius = 0.25
		mat.GDStepSize = gdStep

		sim, err := nedo.NewClothSim(mesh, mat, w)
		if err != nil {
			t.Fatalf("NewClothSim: %v", err)
		}
		var st nedo.StepStats
		for step := 0; step < numSteps; step++ {
			st = sim.Step(dt, substeps, iterations, floorCols)
			checkSimSafety(t, "cloth", step, sim, st)
		}
		return st.MaxResidual, gradL2Norm(sim.Grad), st.FinalScale, sim.ElasticEnergy()
	}

	runTet := func(t *testing.T, w *nedo.Weights, gdStep float32) (finalMaxRes float32, finalGradL2 float64, finalScale float32, initE, finalE float32) {
		t.Helper()
		mesh, err := buildTetBar(4, 1, 1, 0.25, 0.25, 0.25)
		if err != nil {
			t.Fatalf("buildTetBar: %v", err)
		}
		for i := 0; i < mesh.NumVerts; i++ {
			mesh.RestPositions[i*3+1] += 0.6
		}
		mat := nedo.DefaultTetMaterial()
		mat.Density = 100.0
		mat.Mu = 250.0
		mat.Lambda = 500.0
		mat.Damping = 2.0
		mat.Gravity = [3]float32{0, -9.81, 0}
		mat.QueryRadius = 0.5
		mat.GDStepSize = gdStep

		sim, err := nedo.NewTetSim(mesh, mat, w)
		if err != nil {
			t.Fatalf("NewTetSim: %v", err)
		}
		const maxTwist = math.Pi / 4.0
		for i := 0; i < sim.NumVerts; i++ {
			if sim.Pinned[i] {
				continue
			}
			x := sim.Positions[i*3+0]
			y := sim.Positions[i*3+1] - 0.6
			z := sim.Positions[i*3+2]
			angle := maxTwist * float64(x)
			c, s := float32(math.Cos(angle)), float32(math.Sin(angle))
			sim.Positions[i*3+1] = 0.6 + c*y - s*z
			sim.Positions[i*3+2] = s*y + c*z
		}
		copy(sim.PrevPositions, sim.Positions)
		initE = sim.ElasticEnergy()

		var st nedo.StepStats
		for step := 0; step < numSteps; step++ {
			st = sim.Step(dt, substeps, iterations, floorCols)
			checkSimSafety(t, "tetbar", step, sim, st)
		}
		return st.MaxResidual, gradL2Norm(sim.Grad), st.FinalScale, initE, sim.ElasticEnergy()
	}

	// Compute shared GD baselines once.
	gdClothRes, gdClothL2, _, gdClothE := runCloth(t, nil, 2e-3)
	preClothRes, preClothL2, _, preClothE := runCloth(t, nil, 0)
	gdTetRes, gdTetL2, _, initTetE, gdTetE := runTet(t, nil, 2e-4)
	preTetRes, preTetL2, _, _, preTetE := runTet(t, nil, 0)

	for _, tc := range models {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			if _, err := os.Stat(tc.path); !required && os.IsNotExist(err) {
				t.Skipf("real trained NeDO weights not present at %s: %v", tc.path, err)
			}
			weights, err := nedo.LoadMLL(tc.path)
			if err != nil {
				t.Fatalf("LoadMLL(%s): %v", tc.path, err)
			}
			if weights.Config.LatentDim != tc.latentDim {
				t.Fatalf("loaded trained weights LatentDim = %d, want %d", weights.Config.LatentDim, tc.latentDim)
			}

			t.Run("HangingClothSheet", func(t *testing.T) {
				nedoRes, nedoL2, nedoScale, nedoE := runCloth(t, weights, 0)
				t.Logf("HangingCloth (8x8, %d steps x K=%d): trained %s [maxRes=%.4e gradL2=%.4e scale=%.4e E=%.4e] vs rawGD(2e-3) [maxRes=%.4e gradL2=%.4e E=%.4e] vs diagGD [maxRes=%.4e gradL2=%.4e E=%.4e]",
					numSteps, iterations, tc.name, nedoRes, nedoL2, nedoScale, nedoE, gdClothRes, gdClothL2, gdClothE, preClothRes, preClothL2, preClothE)

				if nedoL2 >= gdClothL2 {
					t.Fatalf("cloth trained %s gradL2 (%.4e) not strictly lower than raw GD (%.4e)", tc.name, nedoL2, gdClothL2)
				}
				if nedoRes >= gdClothRes {
					t.Fatalf("cloth trained %s maxResidual (%.4e) not strictly lower than raw GD (%.4e)", tc.name, nedoRes, gdClothRes)
				}
				if nedoL2 >= preClothL2 {
					t.Fatalf("cloth trained %s gradL2 (%.4e) not strictly lower than diag-preconditioned GD (%.4e)", tc.name, nedoL2, preClothL2)
				}
			})

			t.Run("TwistedTetBar3D", func(t *testing.T) {
				nedoRes, nedoL2, nedoScale, _, nedoE := runTet(t, weights, 0)
				t.Logf("TwistedTetBar3D (4x1x1, %d steps x K=%d, initE=%.4e): trained %s [maxRes=%.4e gradL2=%.4e scale=%.4e E=%.4e] vs rawGD(2e-4) [maxRes=%.4e gradL2=%.4e E=%.4e] vs diagGD [maxRes=%.4e gradL2=%.4e E=%.4e]",
					numSteps, iterations, initTetE, tc.name, nedoRes, nedoL2, nedoScale, nedoE, gdTetRes, gdTetL2, gdTetE, preTetRes, preTetL2, preTetE)

				if nedoL2 >= gdTetL2 {
					t.Fatalf("tet bar trained %s gradL2 (%.4e) not strictly lower than raw GD (%.4e)", tc.name, nedoL2, gdTetL2)
				}
				if nedoRes >= gdTetRes {
					t.Fatalf("tet bar trained %s maxResidual (%.4e) not strictly lower than raw GD (%.4e)", tc.name, nedoRes, gdTetRes)
				}
			})
		})
	}
}

var nedoSink []float32
var nedoSinkF float32

func syntheticWeights(dim int) *nedo.Weights {
	cfg := nedo.DefaultConfig(dim)
	h, f := cfg.LatentDim, cfg.InputDim
	fill := func(n, seed int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(((i*37+seed*11)%199)-99) / 997.0
		}
		return out
	}
	ln := func() []float32 {
		w := fill(h, 7)
		for i := range w {
			w[i] = 1 + w[i]*0.01
		}
		return w
	}
	return &nedo.Weights{
		Config: cfg,
		EncW1:  fill(f*h, 1), EncB1: fill(h, 2), EncW2: fill(h*h, 3), EncB2: fill(h, 4),
		AggLNWeight: ln(), AggLNBias: fill(h, 5), AggW1: fill(4*h*h, 6), AggB1: fill(4*h, 7), AggW2: fill(4*h*h, 8), AggB2: fill(h, 9),
		DirLNWeight: ln(), DirLNBias: fill(h, 10), DirW1: fill(h*h, 11), DirB1: fill(h, 12), DirW2: fill(3*h, 13), DirB2: fill(3, 14),
		ScaleLNWeight: ln(), ScaleLNBias: fill(h, 15), ScaleW1: fill(h*h, 16), ScaleB1: fill(h, 17), ScaleW2: fill(h, 18), ScaleB2: fill(1, 19),
	}
}

func cloneSimState(dst, src *nedo.DeformableSim) {
	copy(dst.Positions, src.Positions)
	copy(dst.Velocities, src.Velocities)
	copy(dst.PrevVelocities, src.PrevVelocities)
	copy(dst.PrevPositions, src.PrevPositions)
	copy(dst.InertialTarget, src.InertialTarget)
	copy(dst.AnchorPositions, src.AnchorPositions)
	copy(dst.Normals, src.Normals)
	copy(dst.Grad, src.Grad)
	copy(dst.Masses, src.Masses)
	copy(dst.InvMasses, src.InvMasses)
	copy(dst.Pinned, src.Pinned)
	copy(dst.CSRRowPtr, src.CSRRowPtr)
	copy(dst.CSRColIdx, src.CSRColIdx)
	copy(dst.HingeState, src.HingeState)
	dst.StepCount = src.StepCount
	if src.History != nil && dst.History != nil {
		copy(dst.History.GradHist, src.History.GradHist)
		copy(dst.History.DXHist, src.History.DXHist)
		dst.History.Scale = src.History.Scale
		dst.History.ScaleMin = src.History.ScaleMin
		dst.History.ScaleMax = src.History.ScaleMax
		dst.History.RMSEps = src.History.RMSEps
		dst.History.NumVerts = src.History.NumVerts
		dst.History.KHis = src.History.KHis
	}
}

func newReusedTestSim(t *testing.T, dim int) *nedo.DeformableSim {
	t.Helper()
	mesh, err := buildGridCloth(4, 4, 1, 1, 1.2, false, true)
	if err != nil {
		t.Fatal(err)
	}
	mat := nedo.DefaultClothMaterial()
	mat.EnableSelfContact = false
	sim, err := nedo.NewClothSim(mesh, mat, syntheticWeights(dim))
	if err != nil {
		t.Fatal(err)
	}
	// Distinct non-zero history/scale so reused accumulators must be reset.
	for i := range sim.History.GradHist {
		sim.History.GradHist[i] = float32((i%13)-6) * 0.01
	}
	for i := range sim.History.DXHist {
		sim.History.DXHist[i] = float32(((i % 17) - 8)) * 0.001
	}
	sim.History.Scale = 0.37
	return sim
}

func TestReusedWorkspaceMatchesFreshPublicSteps(t *testing.T) {
	for _, dim := range []int{32, 96} {
		for step := 0; step < 4; step++ {
			// Fresh sims are seeded with identical (cloned) state/history each
			// step; the reused sim's workspace survives across steps.
			reused := newReusedTestSim(t, dim)
			for s := 0; s < step; s++ {
				reused.Step(1.0/60.0, 1, 3, nil)
			}
			fresh := newReusedTestSim(t, dim)
			cloneSimState(fresh, reused)
			if &fresh.Positions[0] == &reused.Positions[0] {
				t.Fatalf("dim %d: sims alias Positions", dim)
			}
			reused.Step(1.0/60.0, 1, 3, nil)
			fresh.Step(1.0/60.0, 1, 3, nil)
			for i := range reused.Positions {
				if reused.Positions[i] != fresh.Positions[i] {
					t.Fatalf("dim %d pre-steps %d: reused[%d]=%v fresh=%v", dim, step, i, reused.Positions[i], fresh.Positions[i])
				}
			}
			if reused.History.Scale != fresh.History.Scale {
				t.Fatalf("dim %d pre-steps %d: scale reused=%v fresh=%v", dim, step, reused.History.Scale, fresh.History.Scale)
			}
			for i := range reused.History.GradHist {
				if reused.History.GradHist[i] != fresh.History.GradHist[i] || reused.History.DXHist[i] != fresh.History.DXHist[i] {
					t.Fatalf("dim %d pre-steps %d: history mismatch at %d", dim, step, i)
				}
			}
		}
	}
}

func TestStepCPUAllocatingOutputsDoNotAlias(t *testing.T) {
	for _, dim := range []int{32, 96} {
		w := syntheticWeights(dim)
		mesh, err := buildGridCloth(4, 4, 1, 1, 1.2, false, true)
		if err != nil {
			t.Fatal(err)
		}
		n := mesh.NumVerts
		grad := make([]float32, 3*n)
		for i := range grad {
			grad[i] = float32((i%11)-5) * 0.02
		}
		h1, err := nedo.NewHistoryState(n, w.Config)
		if err != nil {
			t.Fatal(err)
		}
		h2, err := nedo.NewHistoryState(n, w.Config)
		if err != nil {
			t.Fatal(err)
		}
		for i := range h1.GradHist {
			h1.GradHist[i] = float32((i%7)-3) * 0.01
			h2.GradHist[i] = h1.GradHist[i]
		}
		for i := range h1.DXHist {
			h1.DXHist[i] = float32((i%5)-2) * 0.003
			h2.DXHist[i] = h1.DXHist[i]
		}
		h1.Scale, h2.Scale = 0.42, 0.42
		dx1, err := w.StepCPU(h1, grad, mesh.CSRRowPtr, mesh.CSRColIdx)
		if err != nil {
			t.Fatal(err)
		}
		dx2, err := w.StepCPU(h2, grad, mesh.CSRRowPtr, mesh.CSRColIdx)
		if err != nil {
			t.Fatal(err)
		}
		if &dx1[0] == &dx2[0] {
			t.Fatalf("dim %d: StepCPU outputs alias", dim)
		}
		want := append([]float32(nil), dx2...)
		for i := range dx1 {
			if dx1[i] != want[i] {
				t.Fatalf("dim %d: identical-history outputs differ at %d", dim, i)
			}
		}
		if h1.Scale != h2.Scale {
			t.Fatalf("dim %d: scales differ %v vs %v", dim, h1.Scale, h2.Scale)
		}
		dx1[0] += 12345
		if dx2[0] != want[0] {
			t.Fatalf("dim %d: mutating first output aliased second", dim)
		}
	}
}

func TestWarmedReusedInferenceAllocsZero(t *testing.T) {
	for _, dim := range []int{32, 96} {
		sim := newReusedTestSim(t, dim)
		for i := 0; i < 5; i++ {
			sim.Step(1.0/60.0, 1, 3, nil)
		} // warm workspace
		allocs := testing.AllocsPerRun(50, func() { sim.Step(1.0/60.0, 1, 3, nil) })
		if allocs != 0 {
			t.Fatalf("dim %d: warmed reused sim Step allocs/run = %v, want 0", dim, allocs)
		}
	}
}

func BenchmarkStepCPUAllocating(b *testing.B) {
	for _, dim := range []int{32, 96} {
		w := syntheticWeights(dim)
		mesh, err := buildGridCloth(8, 8, 1, 1, 1.2, false, true)
		if err != nil {
			b.Fatal(err)
		}
		n := mesh.NumVerts
		grad := make([]float32, 3*n)
		for i := range grad {
			grad[i] = float32((i%11)-5) * 0.02
		}
		hist, err := nedo.NewHistoryState(n, w.Config)
		if err != nil {
			b.Fatal(err)
		}
		b.Run(nedoBenchmarkName(dim)+"StepCPU", func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				dx, err := w.StepCPU(hist, grad, mesh.CSRRowPtr, mesh.CSRColIdx)
				if err != nil {
					b.Fatal(err)
				}
				nedoSink, nedoSinkF = dx, hist.Scale
			}
		})
	}
}

func BenchmarkReusedSimStep(b *testing.B) {
	for _, dim := range []int{32, 96} {
		mesh, err := buildGridCloth(8, 8, 1, 1, 1.2, false, true)
		if err != nil {
			b.Fatal(err)
		}
		mat := nedo.DefaultClothMaterial()
		mat.EnableSelfContact = false
		sim, err := nedo.NewClothSim(mesh, mat, syntheticWeights(dim))
		if err != nil {
			b.Fatal(err)
		}
		sim.Step(1.0/60.0, 1, 3, nil)
		b.Run(nedoBenchmarkName(dim)+"ReusedSim", func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				st := sim.Step(1.0/60.0, 1, 3, nil)
				nedoSinkF = st.FinalScale
			}
		})
	}
}

func BenchmarkReusedSimStep1Iter(b *testing.B) {
	for _, dim := range []int{32, 96} {
		mesh, err := buildGridCloth(8, 8, 1, 1, 1.2, false, true)
		if err != nil {
			b.Fatal(err)
		}
		mat := nedo.DefaultClothMaterial()
		mat.EnableSelfContact = false
		sim, err := nedo.NewClothSim(mesh, mat, syntheticWeights(dim))
		if err != nil {
			b.Fatal(err)
		}
		sim.Step(1.0/60.0, 1, 1, nil)
		b.Run(nedoBenchmarkName(dim)+"ReusedSim1Iter", func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				st := sim.Step(1.0/60.0, 1, 1, nil)
				nedoSinkF = st.FinalScale
			}
		})
	}
}

func nedoBenchmarkName(dim int) string {
	if dim == 32 {
		return "Latent32_"
	}
	return "Latent96_"
}

type v4SkipPredictor struct {
	t                 *testing.T
	predictCalls      int
	elasticCalls      int
	contactFreeCalls  int
	diagCopies        [][]float32
}

var (
	_ nedo.Predictor            = (*v4SkipPredictor)(nil)
	_ nedo.ElasticPredictor     = (*v4SkipPredictor)(nil)
	_ nedo.ContactFreePredictor = (*v4SkipPredictor)(nil)
)

func (p *v4SkipPredictor) Check(*nedo.Weights, []uint32, []uint32) error { return nil }

func (p *v4SkipPredictor) Predict(dst, _ []float32, state *nedo.HistoryState) (float32, error) {
	p.predictCalls++
	if state != nil {
		p.diagCopies = append(p.diagCopies, append([]float32(nil), state.DiagH...))
	} else {
		p.diagCopies = append(p.diagCopies, nil)
	}
	clear(dst)
	return 0.25, nil
}

func (p *v4SkipPredictor) AddElasticGradients(*nedo.DeformableSim) error {
	p.elasticCalls++
	p.t.Errorf("AddElasticGradients called for v4 weights")
	return nil
}

func (p *v4SkipPredictor) SolveContactFree(*nedo.DeformableSim, float32, float32, float32, int) (float32, error) {
	p.contactFreeCalls++
	p.t.Errorf("SolveContactFree called for v4 weights")
	return 0, nil
}

func TestDeformableSimV4SkipsV1ResidentFastPaths(t *testing.T) {
	mesh, err := buildGridCloth(4, 4, 1, 1, 1.2, false, false)
	if err != nil {
		t.Fatal(err)
	}
	weights, err := nedo.NewDeterministicWeights(nedo.DefaultConfigV4(16), 1)
	if err != nil {
		t.Fatal(err)
	}
	mat := nedo.DefaultClothMaterial()
	mat.EnableSelfContact = false
	sim, err := nedo.NewClothSim(mesh, mat, weights)
	if err != nil {
		t.Fatal(err)
	}
	mock := &v4SkipPredictor{t: t}
	if _, err := sim.StepWithPredictor(1.0/60, 1, 2, nil, mock); err != nil {
		t.Fatal(err)
	}
	if mock.contactFreeCalls != 0 {
		t.Fatalf("SolveContactFree called %d times, want 0", mock.contactFreeCalls)
	}
	if mock.elasticCalls != 0 {
		t.Fatalf("AddElasticGradients called %d times, want 0", mock.elasticCalls)
	}
	if mock.predictCalls == 0 {
		t.Fatal("Predict was not called")
	}
	for i, diag := range mock.diagCopies {
		if len(diag) != sim.NumVerts {
			t.Fatalf("Predict %d: len(DiagH) = %d, want %d", i, len(diag), sim.NumVerts)
		}
		for j, v := range diag {
			if !(v > 0) || math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("Predict %d: DiagH[%d] = %v, want finite positive", i, j, v)
			}
		}
	}
}
