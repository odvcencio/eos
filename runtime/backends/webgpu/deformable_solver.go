package webgpu

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"sort"
	"sync"

	"m31labs.dev/eos/runtime/nedo"
)

const (
	// DefaultDeformableIterations is the default per-substep optimization iteration count K.
	DefaultDeformableIterations = 4
	// DefaultDeformableMaxColliders is the default persistent GPU collider buffer capacity.
	DefaultDeformableMaxColliders uint32 = 64
	// DefaultWrinkleGain is the default compression-to-wrinkle amplification gain for strain_wrinkle.
	DefaultWrinkleGain float32 = 1.5
	// DefaultStretchGain is the default tensile stretch amplification gain for strain_wrinkle.
	DefaultStretchGain float32 = 1.2
	// DefaultAOStrength is the default concave crease micro-AO darkening strength for strain_wrinkle.
	DefaultAOStrength float32 = 0.85

	// Exact byte sizes of the 14 Elio deformable WGSL uniform structs (all 16-byte aligned).
	InertialPredictUniformBytes   = 48
	GradInertialUniformBytes      = 48
	TriMembraneUniformBytes       = 32
	HingeBendingUniformBytes      = 32
	TetNeoHookeanUniformBytes     = 32
	AnalyticalContactUniformBytes = 32
	SpatialHashUniformBytes       = 32
	SpatialHashRangeUniformBytes  = 16
	MeshContactUniformBytes       = 32
	ContactPlaneUniformBytes      = 32
	DATUniformBytes               = 32
	ScaleReduceUniformBytes       = 32
	VelNormalUniformBytes         = 32
	StrainWrinkleUniformBytes     = 32
)

// DeformableSolverConfig configures runtime DeformableGPUSolver options
// including the optical strain_wrinkle compression/stretch/crease-AO gains.
type DeformableSolverConfig struct {
	Iterations  int
	WrinkleGain float32
	StretchGain float32
	AOStrength  float32
}

// DefaultDeformableSolverConfig returns the default solver configuration
// (Iterations=4, WrinkleGain=1.5, StretchGain=1.2, AOStrength=0.85).
func DefaultDeformableSolverConfig() DeformableSolverConfig {
	return DeformableSolverConfig{
		Iterations:  DefaultDeformableIterations,
		WrinkleGain: DefaultWrinkleGain,
		StretchGain: DefaultStretchGain,
		AOStrength:  DefaultAOStrength,
	}
}

// WithDefaults returns a copy of c with unset (<= 0) fields populated with
// their canonical defaults.
func (c DeformableSolverConfig) WithDefaults() DeformableSolverConfig {
	if c.Iterations <= 0 {
		c.Iterations = DefaultDeformableIterations
	}
	if c.WrinkleGain <= 0 {
		c.WrinkleGain = DefaultWrinkleGain
	}
	if c.StretchGain <= 0 {
		c.StretchGain = DefaultStretchGain
	}
	if c.AOStrength <= 0 {
		c.AOStrength = DefaultAOStrength
	}
	return c
}

// BuildVertexNeighborCSR builds deterministic sorted, deduplicated 1-ring
// vertex neighbor CSR tables matching Elio's BuildNeighborCSR for
// strain_wrinkle concave crease micro-AO and NeDO graph aggregation.
func BuildVertexNeighborCSR(numVerts int, tris [][3]uint32) (rowPtr, colIdx []uint32) {
	if numVerts <= 0 {
		return []uint32{0}, nil
	}
	adj := make([]map[uint32]struct{}, numVerts)
	for _, tri := range tris {
		edges := [3][2]uint32{{tri[0], tri[1]}, {tri[1], tri[2]}, {tri[2], tri[0]}}
		for _, e := range edges {
			a, b := e[0], e[1]
			if a == b || int(a) >= numVerts || int(b) >= numVerts {
				continue
			}
			if adj[a] == nil {
				adj[a] = make(map[uint32]struct{}, 6)
			}
			if adj[b] == nil {
				adj[b] = make(map[uint32]struct{}, 6)
			}
			adj[a][b] = struct{}{}
			adj[b][a] = struct{}{}
		}
	}
	rowPtr = make([]uint32, numVerts+1)
	total := 0
	for i := 0; i < numVerts; i++ {
		total += len(adj[i])
		rowPtr[i+1] = uint32(total)
	}
	colIdx = make([]uint32, 0, total)
	nbrs := make([]uint32, 0, 16)
	for i := 0; i < numVerts; i++ {
		if len(adj[i]) == 0 {
			continue
		}
		nbrs = nbrs[:0]
		for j := range adj[i] {
			nbrs = append(nbrs, j)
		}
		sort.Slice(nbrs, func(a, b int) bool { return nbrs[a] < nbrs[b] })
		colIdx = append(colIdx, nbrs...)
	}
	return rowPtr, colIdx
}

// DeformableMeshUpload supplies initial mesh geometry, CSR connectivity, rest
// matrices, pinned vertices, and material parameters for uploading to
// DeformableGPUSolver.
type DeformableMeshUpload struct {
	NumVerts  uint32
	Positions []float32 // [3*N]
	Normals   []float32 // optional [3*N]
	InvMass   []float32 // optional [N]; derived from Pinned & Material.Density when empty
	Pinned    []bool    // optional [N]

	// 1-ring vertex adjacency CSR required by NeDO GNN aggregation.
	CSRRowPtr []uint32 // [N+1]
	CSRColIdx []uint32

	// Optional 2D triangle membrane + smooth vertex normal incidence CSR.
	TriRowPtr    []uint32  // [N+1]
	TriIncIdx    []uint32  // [3*T]
	TriLocalSlot []uint32  // [3*T]
	Triangles    []uint32  // [3*T]
	TriDmInv     []float32 // [4*T]
	TriArea      []float32 // [T]

	// Optional interior dihedral hinge bending + elastoplasticity CSR.
	HingeRowPtr    []uint32  // [N+1]
	HingeIncIdx    []uint32  // [4*H]
	HingeLocalSlot []uint32  // [4*H]
	HingeVerts     []uint32  // [4*H]
	HingeWeight    []float32 // [H]
	HingeState     []float32 // [4*H] ([p0, 0, p0, 0])

	// Optional 3D volumetric tetrahedral Stable Neo-Hookean CSR.
	TetRowPtr    []uint32  // [N+1]
	TetIncIdx    []uint32  // [4*M]
	TetLocalSlot []uint32  // [4*M]
	Tets         []uint32  // [4*M]
	TetDmInv     []float32 // [9*M]
	TetVol       []float32 // [M]

	// Optional kinematic target spring tethers.
	TargetPos       []float32 // [3*N]
	TargetWeight    []float32 // [N]
	TargetStiffness float32

	// Material parameters and GPU capacity hints.
	Material           nedo.SimMaterial
	MaxColliders       uint32
	MaxContacts        uint32
	SpatialHashTableSz uint32
}

// DeformableMeshUploadFromCloth constructs a DeformableMeshUpload directly from
// a validated nedo.ClothMesh and material.
func DeformableMeshUploadFromCloth(mesh *nedo.ClothMesh, mat nedo.SimMaterial) (DeformableMeshUpload, error) {
	if mesh == nil {
		return DeformableMeshUpload{}, fmt.Errorf("webgpu deformable: nil ClothMesh")
	}
	if mat.Density <= 0 {
		mat.Density = 0.25
	}
	if mat.Thickness <= 0 {
		mat.Thickness = 1.0
	}
	if mat.DATRelaxation <= 0 || mat.DATRelaxation >= 1.0 {
		mat.DATRelaxation = 0.85
	}
	invMass := make([]float32, mesh.NumVerts)
	for i := 0; i < mesh.NumVerts; i++ {
		if mesh.Pinned[i] {
			continue
		}
		a := mesh.VertexAreas[i]
		if a <= 1e-9 {
			a = 1e-4
		}
		invMass[i] = 1.0 / (mat.Density * a)
	}
	hingeState := make([]float32, mesh.NumHinges*4)
	for h := 0; h < mesh.NumHinges; h++ {
		ang := mesh.RestDihedrals[h]
		hingeState[h*4+0] = ang
		hingeState[h*4+2] = ang
	}
	up := DeformableMeshUpload{
		NumVerts:       uint32(mesh.NumVerts),
		Positions:      append([]float32(nil), mesh.RestPositions...),
		InvMass:        invMass,
		Pinned:         append([]bool(nil), mesh.Pinned...),
		CSRRowPtr:      append([]uint32(nil), mesh.CSRRowPtr...),
		CSRColIdx:      append([]uint32(nil), mesh.CSRColIdx...),
		TriRowPtr:      append([]uint32(nil), mesh.TriRowPtr...),
		TriIncIdx:      append([]uint32(nil), mesh.TriIncIdx...),
		TriLocalSlot:   append([]uint32(nil), mesh.TriLocalSlot...),
		Triangles:      append([]uint32(nil), mesh.Triangles...),
		TriDmInv:       append([]float32(nil), mesh.DmInv...),
		TriArea:        append([]float32(nil), mesh.RestAreas...),
		HingeRowPtr:    append([]uint32(nil), mesh.HingeRowPtr...),
		HingeIncIdx:    append([]uint32(nil), mesh.HingeIncIdx...),
		HingeLocalSlot: append([]uint32(nil), mesh.HingeLocalSlot...),
		HingeVerts:     append([]uint32(nil), mesh.HingeVerts...),
		HingeWeight:    append([]float32(nil), mesh.HingeWeights...),
		HingeState:     hingeState,
		Material:       mat,
		MaxColliders:   DefaultDeformableMaxColliders,
	}
	if err := up.Validate(); err != nil {
		return DeformableMeshUpload{}, err
	}
	return up, nil
}

// DeformableMeshUploadFromTet constructs a DeformableMeshUpload directly from
// a validated nedo.TetMesh and material.
func DeformableMeshUploadFromTet(mesh *nedo.TetMesh, mat nedo.SimMaterial) (DeformableMeshUpload, error) {
	if mesh == nil {
		return DeformableMeshUpload{}, fmt.Errorf("webgpu deformable: nil TetMesh")
	}
	if mat.Density <= 0 {
		mat.Density = 100.0
	}
	if mat.DATRelaxation <= 0 || mat.DATRelaxation >= 1.0 {
		mat.DATRelaxation = 0.85
	}
	invMass := make([]float32, mesh.NumVerts)
	for i := 0; i < mesh.NumVerts; i++ {
		if mesh.Pinned[i] {
			continue
		}
		vol := mesh.VertexVolumes[i]
		if vol <= 1e-9 {
			vol = 1e-4
		}
		invMass[i] = 1.0 / (mat.Density * vol)
	}
	up := DeformableMeshUpload{
		NumVerts:     uint32(mesh.NumVerts),
		Positions:    append([]float32(nil), mesh.RestPositions...),
		InvMass:      invMass,
		Pinned:       append([]bool(nil), mesh.Pinned...),
		CSRRowPtr:    append([]uint32(nil), mesh.CSRRowPtr...),
		CSRColIdx:    append([]uint32(nil), mesh.CSRColIdx...),
		TriRowPtr:    append([]uint32(nil), mesh.SurfTriRowPtr...),
		TriIncIdx:    append([]uint32(nil), mesh.SurfTriIncIdx...),
		Triangles:    append([]uint32(nil), mesh.SurfaceTriangles...),
		TetRowPtr:    append([]uint32(nil), mesh.TetRowPtr...),
		TetIncIdx:    append([]uint32(nil), mesh.TetIncIdx...),
		TetLocalSlot: append([]uint32(nil), mesh.TetLocalSlot...),
		Tets:         append([]uint32(nil), mesh.Tets...),
		TetDmInv:     append([]float32(nil), mesh.DmInv...),
		TetVol:       append([]float32(nil), mesh.RestVolumes...),
		Material:     mat,
		MaxColliders: DefaultDeformableMaxColliders,
	}
	if err := up.Validate(); err != nil {
		return DeformableMeshUpload{}, err
	}
	return up, nil
}

// HasTriangleMembrane reports whether full 2D membrane CSR rest matrices are present.
func (u DeformableMeshUpload) HasTriangleMembrane() bool {
	return len(u.Triangles) > 0 && len(u.TriDmInv) > 0 && len(u.TriArea) > 0 && len(u.TriLocalSlot) > 0
}

// HasSurfaceTriangles reports whether triangle incidence tables exist for smooth normal updates.
func (u DeformableMeshUpload) HasSurfaceTriangles() bool {
	return len(u.Triangles) > 0 && len(u.TriRowPtr) == int(u.NumVerts)+1 && len(u.TriIncIdx) > 0
}

// HasHinges reports whether interior hinge bending CSR tables are present.
func (u DeformableMeshUpload) HasHinges() bool {
	return len(u.HingeVerts) > 0 && len(u.HingeWeight) > 0 && u.Material.BendingStiffness > 0
}

// HasTets reports whether 3D tetrahedral Neo-Hookean CSR tables are present.
func (u DeformableMeshUpload) HasTets() bool {
	return len(u.Tets) > 0 && len(u.TetDmInv) > 0 && len(u.TetVol) > 0
}

// HasTargets reports whether kinematic target positions were provided.
func (u DeformableMeshUpload) HasTargets() bool {
	return len(u.TargetPos) == int(u.NumVerts)*3 && u.NumVerts > 0
}

// EffectiveMaxColliders returns the persistent collider capacity (>= 1).
func (u DeformableMeshUpload) EffectiveMaxColliders() uint32 {
	if u.MaxColliders > 0 {
		return u.MaxColliders
	}
	return DefaultDeformableMaxColliders
}

// EffectiveSpatialHashTableSize returns a positive bucket count for spatial hashing.
func (u DeformableMeshUpload) EffectiveSpatialHashTableSize() uint32 {
	if u.SpatialHashTableSz >= 16 {
		return u.SpatialHashTableSz
	}
	n := u.NumVerts * 4
	if n < 64 {
		n = 64
	}
	// Round up to power of two.
	p := uint32(64)
	for p < n && p < (1<<20) {
		p <<= 1
	}
	return p
}

// Validate checks every required slice length and CSR invariant in DeformableMeshUpload.
func (u DeformableMeshUpload) Validate() error {
	if u.NumVerts == 0 || u.NumVerts > NeDOMaxVerts {
		return fmt.Errorf("webgpu deformable: NumVerts %d must be in [1, %d]", u.NumVerts, NeDOMaxVerts)
	}
	n := int(u.NumVerts)
	if len(u.Positions) != 3*n {
		return fmt.Errorf("webgpu deformable: Positions len %d != 3*NumVerts (%d)", len(u.Positions), 3*n)
	}
	if len(u.Normals) != 0 && len(u.Normals) != 3*n {
		return fmt.Errorf("webgpu deformable: Normals len %d != 3*NumVerts (%d)", len(u.Normals), 3*n)
	}
	if len(u.InvMass) != 0 && len(u.InvMass) != n {
		return fmt.Errorf("webgpu deformable: InvMass len %d != NumVerts (%d)", len(u.InvMass), n)
	}
	if len(u.Pinned) != 0 && len(u.Pinned) != n {
		return fmt.Errorf("webgpu deformable: Pinned len %d != NumVerts (%d)", len(u.Pinned), n)
	}
	if len(u.CSRRowPtr) != n+1 {
		return fmt.Errorf("webgpu deformable: CSRRowPtr len %d != NumVerts+1 (%d)", len(u.CSRRowPtr), n+1)
	}
	for i := 0; i < n; i++ {
		if u.CSRRowPtr[i] > u.CSRRowPtr[i+1] {
			return fmt.Errorf("webgpu deformable: CSRRowPtr not monotonic at %d", i)
		}
	}
	if int(u.CSRRowPtr[n]) > len(u.CSRColIdx) {
		return fmt.Errorf("webgpu deformable: CSRRowPtr[%d]=%d exceeds CSRColIdx len %d", n, u.CSRRowPtr[n], len(u.CSRColIdx))
	}
	if len(u.Triangles)%3 != 0 {
		return fmt.Errorf("webgpu deformable: Triangles len %d not divisible by 3", len(u.Triangles))
	}
	if len(u.Triangles) > 0 {
		tCount := len(u.Triangles) / 3
		if len(u.TriRowPtr) != n+1 {
			return fmt.Errorf("webgpu deformable: TriRowPtr len %d != NumVerts+1 (%d)", len(u.TriRowPtr), n+1)
		}
		if len(u.TriIncIdx) != 3*tCount {
			return fmt.Errorf("webgpu deformable: TriIncIdx len %d != 3*TriCount (%d)", len(u.TriIncIdx), 3*tCount)
		}
		if len(u.TriDmInv) != 0 && len(u.TriDmInv) != 4*tCount {
			return fmt.Errorf("webgpu deformable: TriDmInv len %d != 4*TriCount (%d)", len(u.TriDmInv), 4*tCount)
		}
		if len(u.TriArea) != 0 && len(u.TriArea) != tCount {
			return fmt.Errorf("webgpu deformable: TriArea len %d != TriCount (%d)", len(u.TriArea), tCount)
		}
		if len(u.TriLocalSlot) != 0 && len(u.TriLocalSlot) != 3*tCount {
			return fmt.Errorf("webgpu deformable: TriLocalSlot len %d != 3*TriCount (%d)", len(u.TriLocalSlot), 3*tCount)
		}
	}
	if len(u.HingeVerts)%4 != 0 {
		return fmt.Errorf("webgpu deformable: HingeVerts len %d not divisible by 4", len(u.HingeVerts))
	}
	if len(u.HingeVerts) > 0 {
		hCount := len(u.HingeVerts) / 4
		if len(u.HingeRowPtr) != n+1 || len(u.HingeIncIdx) != 4*hCount || len(u.HingeLocalSlot) != 4*hCount {
			return fmt.Errorf("webgpu deformable: invalid hinge CSR table lengths for %d hinges", hCount)
		}
		if len(u.HingeWeight) != hCount {
			return fmt.Errorf("webgpu deformable: HingeWeight len %d != HingeCount (%d)", len(u.HingeWeight), hCount)
		}
		if len(u.HingeState) != 0 && len(u.HingeState) != 4*hCount {
			return fmt.Errorf("webgpu deformable: HingeState len %d != 4*HingeCount (%d)", len(u.HingeState), 4*hCount)
		}
	}
	if len(u.Tets)%4 != 0 {
		return fmt.Errorf("webgpu deformable: Tets len %d not divisible by 4", len(u.Tets))
	}
	if len(u.Tets) > 0 {
		mCount := len(u.Tets) / 4
		if len(u.TetRowPtr) != n+1 || len(u.TetIncIdx) != 4*mCount || len(u.TetLocalSlot) != 4*mCount {
			return fmt.Errorf("webgpu deformable: invalid tet CSR table lengths for %d tets", mCount)
		}
		if len(u.TetDmInv) != 9*mCount || len(u.TetVol) != mCount {
			return fmt.Errorf("webgpu deformable: invalid tet rest matrix/volume lengths for %d tets", mCount)
		}
	}
	if len(u.TargetPos) != 0 && len(u.TargetPos) != 3*n {
		return fmt.Errorf("webgpu deformable: TargetPos len %d != 3*NumVerts (%d)", len(u.TargetPos), 3*n)
	}
	if len(u.TargetWeight) != 0 && len(u.TargetWeight) != n {
		return fmt.Errorf("webgpu deformable: TargetWeight len %d != NumVerts (%d)", len(u.TargetWeight), n)
	}
	return nil
}

// DeformableFrameParams configures one frame recorded onto GoSX's shared GPUCommandEncoder.
type DeformableFrameParams struct {
	DT            float32
	Substeps      int
	Iterations    int // <= 0 uses the solver's QualityLadder Iterations() setting
	Wind          [3]float32
	Gravity       [3]float32
	ColliderBytes []byte
	ColliderCount uint32
	EnableDAT     bool
	WrinkleGain   float32 // <= 0 uses solver config / DefaultWrinkleGain (1.5)
	StretchGain   float32 // <= 0 uses solver config / DefaultStretchGain (1.2)
	AOStrength    float32 // <= 0 uses solver config / DefaultAOStrength (0.85)
}

// Validate checks frame parameter sanity and collider buffer sizing.
func (p DeformableFrameParams) Validate() error {
	if p.DT < 0 || math.IsNaN(float64(p.DT)) || math.IsInf(float64(p.DT), 0) {
		return fmt.Errorf("webgpu deformable: invalid DT %v", p.DT)
	}
	if p.Substeps < 0 {
		return fmt.Errorf("webgpu deformable: Substeps %d must be >= 0", p.Substeps)
	}
	if p.Iterations < 0 {
		return fmt.Errorf("webgpu deformable: Iterations %d must be >= 0", p.Iterations)
	}
	if p.ColliderCount > 0 {
		wantBytes := int(p.ColliderCount) * nedo.ColliderRecordBytes
		if len(p.ColliderBytes) < wantBytes {
			return fmt.Errorf("webgpu deformable: ColliderBytes len %d < %d (%d colliders * 48B)",
				len(p.ColliderBytes), wantBytes, p.ColliderCount)
		}
	}
	return nil
}

// DeformableDispatchEntry describes one compute dispatch inside a full frame.
type DeformableDispatchEntry struct {
	Substep    uint32
	Iteration  uint32
	Stage      string // "predict", "broadphase", "grad", "nedo", "dat", "update", "post"
	Entry      string
	Workgroups [3]uint32
}

// DeformableDispatchPlan captures the ordered GPU dispatches across all substeps
// and iterations of one unified deformable frame, including final post-passes
// (velocity_normal_update + strain_wrinkle when surface triangles are present).
type DeformableDispatchPlan struct {
	NumVerts         uint32
	Substeps         uint32
	Iterations       uint32
	ColliderCount    uint32
	EnableDAT        bool
	HasStrainWrinkle bool
	NeDOPlan         NeDODispatchPlan
	PostPasses       []DeformableDispatchEntry
	Dispatches       []DeformableDispatchEntry
}

// DeformableFramePlan is the canonical ordered frame dispatch plan returned by
// PlanDeformableFrame.
type DeformableFramePlan = DeformableDispatchPlan

// PlanDeformableFrame computes the exact ordered dispatch sequence for a frame,
// including the strain_wrinkle optical post-pass whenever surface triangles are
// present (PostPasses = velocity_normal_update + strain_wrinkle).
func PlanDeformableFrame(cfg nedo.Config, mesh DeformableMeshUpload, params DeformableFrameParams) (DeformableFramePlan, error) {
	return ComputeDeformableDispatchPlan(cfg, mesh, params)
}

// ComputeDeformableDispatchPlan computes the exact ordered dispatch sequence
// (physics + 8 NeDO dispatches + DAT + scale reduction + velocity/normals +
// optional strain_wrinkle post-pass) and verifies every workgroup count stays
// within WebGPU limits [1, 65535].
func ComputeDeformableDispatchPlan(cfg nedo.Config, mesh DeformableMeshUpload, params DeformableFrameParams) (DeformableDispatchPlan, error) {
	if err := mesh.Validate(); err != nil {
		return DeformableDispatchPlan{}, err
	}
	if err := params.Validate(); err != nil {
		return DeformableDispatchPlan{}, err
	}
	nedoPlan, err := ComputeNeDODispatchPlan(cfg, mesh.NumVerts)
	if err != nil {
		return DeformableDispatchPlan{}, err
	}
	substeps := params.Substeps
	if substeps <= 0 {
		substeps = 1
	}
	iterations := params.Iterations
	if iterations <= 0 {
		iterations = DefaultDeformableIterations
	}
	vertGroups64 := ceilDivU32(mesh.NumVerts, 64)
	if vertGroups64 == 0 || vertGroups64 > 65535 {
		return DeformableDispatchPlan{}, fmt.Errorf("webgpu deformable: vertex workgroup count %d out of [1, 65535]", vertGroups64)
	}
	hasTri := mesh.HasTriangleMembrane()
	hasSurfaceTris := mesh.HasSurfaceTriangles()
	hasHinge := mesh.HasHinges()
	hasTet := mesh.HasTets()
	hasContacts := mesh.MaxContacts > 0
	contactGroups := uint32(0)
	if hasContacts {
		contactGroups = ceilDivU32(mesh.MaxContacts, 64)
	}

	plan := DeformableDispatchPlan{
		NumVerts:         mesh.NumVerts,
		Substeps:         uint32(substeps),
		Iterations:       uint32(iterations),
		ColliderCount:    params.ColliderCount,
		EnableDAT:        params.EnableDAT,
		HasStrainWrinkle: hasSurfaceTris,
		NeDOPlan:         nedoPlan,
	}
	add := func(sub, iter uint32, stage, entry string, wg [3]uint32) DeformableDispatchEntry {
		e := DeformableDispatchEntry{
			Substep:    sub,
			Iteration:  iter,
			Stage:      stage,
			Entry:      entry,
			Workgroups: wg,
		}
		plan.Dispatches = append(plan.Dispatches, e)
		return e
	}

	var lastVelNormal DeformableDispatchEntry
	for s := uint32(0); s < uint32(substeps); s++ {
		add(s, 0, "predict", "inertial_predict", [3]uint32{vertGroups64, 1, 1})

		if hasContacts {
			add(s, 0, "broadphase", "spatial_hash_insert", [3]uint32{vertGroups64, 1, 1})
			add(s, 0, "broadphase", "spatial_hash_insert", [3]uint32{vertGroups64, 1, 1})
			add(s, 0, "broadphase", "spatial_hash_cell_range", [3]uint32{vertGroups64, 1, 1})
		}

		for k := uint32(0); k < uint32(iterations); k++ {
			add(s, k, "grad", "grad_inertial_external", [3]uint32{vertGroups64, 1, 1})
			if hasTri {
				add(s, k, "grad", "grad_triangle_membrane", [3]uint32{vertGroups64, 1, 1})
			}
			if hasHinge {
				add(s, k, "grad", "grad_hinge_bending_plastic", [3]uint32{vertGroups64, 1, 1})
			}
			if hasTet {
				add(s, k, "grad", "grad_tetra_neohookean", [3]uint32{vertGroups64, 1, 1})
			}
			if params.ColliderCount > 0 {
				add(s, k, "grad", "grad_analytical_contact", [3]uint32{vertGroups64, 1, 1})
			}
			if hasContacts {
				add(s, k, "grad", "grad_mesh_contact", [3]uint32{vertGroups64, 1, 1})
				add(s, k, "dat", "build_contact_planes", [3]uint32{contactGroups, 1, 1})
			}
			for _, nd := range nedoPlan.Dispatches {
				add(s, k, "nedo", nd.Entry, nd.Workgroups)
			}
			add(s, k, "dat", "dat_truncate_and_update", [3]uint32{vertGroups64, 1, 1})
			add(s, k, "dat", "scale_state_reduce", [3]uint32{1, 1, 1})
		}

		if hasHinge {
			add(s, uint32(iterations), "update", "grad_hinge_bending_plastic", [3]uint32{vertGroups64, 1, 1})
		}
		lastVelNormal = add(s, uint32(iterations), "update", "velocity_normal_update", [3]uint32{vertGroups64, 1, 1})
	}
	plan.PostPasses = append(plan.PostPasses, lastVelNormal)
	if hasSurfaceTris {
		sw := add(uint32(substeps-1), uint32(iterations), "post", "strain_wrinkle", [3]uint32{vertGroups64, 1, 1})
		plan.PostPasses = append(plan.PostPasses, sw)
	}
	return plan, nil
}

// --- Zero-Allocation Elio Deformable Uniform Packing ---

// DeformableFrameUniforms bundles the packed uniform byte arrays for every
// Elio deformable kernel for a single frame (all 16-byte aligned, matching the
// verbatim WGSL structs in deformable_wgsl.go).
type DeformableFrameUniforms struct {
	InertialPredict   [InertialPredictUniformBytes]byte
	GradInertial      [GradInertialUniformBytes]byte
	TriMembrane       [TriMembraneUniformBytes]byte
	HingeGrad         [HingeBendingUniformBytes]byte
	HingeCommit       [HingeBendingUniformBytes]byte
	TetNeoHookean     [TetNeoHookeanUniformBytes]byte
	AnalyticalContact [AnalyticalContactUniformBytes]byte
	SpatialHashCount  [SpatialHashUniformBytes]byte
	SpatialHashScat   [SpatialHashUniformBytes]byte
	SpatialHashRange  [SpatialHashRangeUniformBytes]byte
	MeshContact       [MeshContactUniformBytes]byte
	ContactPlane      [ContactPlaneUniformBytes]byte
	DAT               [DATUniformBytes]byte
	ScaleReduce       [ScaleReduceUniformBytes]byte
	VelNormal         [VelNormalUniformBytes]byte
	StrainWrinkle     [StrainWrinkleUniformBytes]byte
}

// PackStrainWrinkleUniforms encodes StrainWrinkleParams (32 bytes, 16-byte
// aligned) into dst with zero heap allocations:
//
//	[0] vertCount (u32), [1..3] pad (0u),
//	[4] wrinkleGain (f32), [5] stretchGain (f32), [6] aoStrength (f32), [7] invDt (f32).
func PackStrainWrinkleUniforms(dst []byte, vertCount uint32, wrinkleGain, stretchGain, aoStrength, invDt float32) error {
	if len(dst) < StrainWrinkleUniformBytes {
		return fmt.Errorf("webgpu deformable: strain_wrinkle uniform dst len %d < %d", len(dst), StrainWrinkleUniformBytes)
	}
	putU32LE(dst, 0, vertCount)
	putU32LE(dst, 1, 0)
	putU32LE(dst, 2, 0)
	putU32LE(dst, 3, 0)
	putF32LE(dst, 4, wrinkleGain)
	putF32LE(dst, 5, stretchGain)
	putF32LE(dst, 6, aoStrength)
	putF32LE(dst, 7, invDt)
	return nil
}

// PackDeformableFrameUniforms encodes all 14 Elio deformable WGSL uniform
// structs into dst with zero heap allocations.
func PackDeformableFrameUniforms(dst *DeformableFrameUniforms, cfg nedo.Config, mesh DeformableMeshUpload, params DeformableFrameParams) {
	dt := params.DT
	if dt <= 0 {
		dt = 1.0 / 60.0
	}
	substeps := params.Substeps
	if substeps <= 0 {
		substeps = 1
	}
	h := dt / float32(substeps)
	invH := float32(1.0) / h
	invH2 := invH * invH

	mat := mesh.Material
	thick := mat.Thickness
	if thick <= 0 {
		thick = 1.0
	}
	gamma := mat.DATRelaxation
	if gamma <= 0 || gamma >= 1.0 {
		gamma = 0.85
	}
	fricEps := mat.FrictionSmoothVel
	if fricEps <= 0 {
		fricEps = 0.01
	}
	sMin, sMax := cfg.EffectiveScaleBounds()

	useAdaptive := uint32(0)
	if mat.UseAdaptiveGrav {
		useAdaptive = 1
	}
	hasTargets := uint32(0)
	if mesh.HasTargets() {
		hasTargets = 1
	}
	useAnchor := uint32(0)
	if params.EnableDAT && mat.QueryRadius > 0 {
		useAnchor = 1
	}

	// 1. InertialPredictParams (48 B)
	putU32LE(dst.InertialPredict[:], 0, mesh.NumVerts)
	putU32LE(dst.InertialPredict[:], 1, useAdaptive)
	putU32LE(dst.InertialPredict[:], 2, 1) // initPosToY = 1
	putU32LE(dst.InertialPredict[:], 3, hasTargets)
	putF32LE(dst.InertialPredict[:], 4, h)
	putF32LE(dst.InertialPredict[:], 5, mat.Damping)
	putF32LE(dst.InertialPredict[:], 6, params.Gravity[0])
	putF32LE(dst.InertialPredict[:], 7, params.Gravity[1])
	putF32LE(dst.InertialPredict[:], 8, params.Gravity[2])
	putF32LE(dst.InertialPredict[:], 9, 0)
	putF32LE(dst.InertialPredict[:], 10, 0)
	putF32LE(dst.InertialPredict[:], 11, 0)

	// 2. GradInertialParams (48 B)
	putU32LE(dst.GradInertial[:], 0, mesh.NumVerts)
	putU32LE(dst.GradInertial[:], 1, 0)
	putU32LE(dst.GradInertial[:], 2, 0)
	putU32LE(dst.GradInertial[:], 3, 0)
	putF32LE(dst.GradInertial[:], 4, invH2)
	putF32LE(dst.GradInertial[:], 5, invH)
	putF32LE(dst.GradInertial[:], 6, mat.DragCoeff)
	putF32LE(dst.GradInertial[:], 7, mat.LiftCoeff)
	putF32LE(dst.GradInertial[:], 8, params.Wind[0])
	putF32LE(dst.GradInertial[:], 9, params.Wind[1])
	putF32LE(dst.GradInertial[:], 10, params.Wind[2])
	putF32LE(dst.GradInertial[:], 11, mesh.TargetStiffness)

	// 3. TriMembraneParams (32 B)
	putU32LE(dst.TriMembrane[:], 0, mesh.NumVerts)
	putU32LE(dst.TriMembrane[:], 1, 0)
	putU32LE(dst.TriMembrane[:], 2, 0)
	putU32LE(dst.TriMembrane[:], 3, 0)
	putF32LE(dst.TriMembrane[:], 4, mat.Mu)
	putF32LE(dst.TriMembrane[:], 5, mat.Lambda)
	putF32LE(dst.TriMembrane[:], 6, thick)
	putF32LE(dst.TriMembrane[:], 7, 0)

	// 4. HingeBendingParams (32 B): grad mode (commitMode=0) and commit mode (commitMode=1)
	packHinge := func(b []byte, commit uint32) {
		putU32LE(b, 0, mesh.NumVerts)
		putU32LE(b, 1, commit)
		putU32LE(b, 2, 0)
		putU32LE(b, 3, 0)
		putF32LE(b, 4, mat.BendingStiffness)
		putF32LE(b, 5, mat.PlasticYieldAngle)
		putF32LE(b, 6, mat.PlasticHardening)
		putF32LE(b, 7, 0)
	}
	packHinge(dst.HingeGrad[:], 0)
	packHinge(dst.HingeCommit[:], 1)

	// 5. TetNeoHookeanParams (32 B)
	putU32LE(dst.TetNeoHookean[:], 0, mesh.NumVerts)
	putU32LE(dst.TetNeoHookean[:], 1, 0)
	putU32LE(dst.TetNeoHookean[:], 2, 0)
	putU32LE(dst.TetNeoHookean[:], 3, 0)
	putF32LE(dst.TetNeoHookean[:], 4, mat.Mu)
	putF32LE(dst.TetNeoHookean[:], 5, mat.Lambda)
	putF32LE(dst.TetNeoHookean[:], 6, 0)
	putF32LE(dst.TetNeoHookean[:], 7, 0)

	// 6. AnalyticalContactParams (32 B)
	putU32LE(dst.AnalyticalContact[:], 0, mesh.NumVerts)
	putU32LE(dst.AnalyticalContact[:], 1, params.ColliderCount)
	putU32LE(dst.AnalyticalContact[:], 2, 0)
	putU32LE(dst.AnalyticalContact[:], 3, 0)
	putF32LE(dst.AnalyticalContact[:], 4, fricEps)
	putF32LE(dst.AnalyticalContact[:], 5, 0)
	putF32LE(dst.AnalyticalContact[:], 6, 0)
	putF32LE(dst.AnalyticalContact[:], 7, 0)

	// 7. SpatialHashParams (32 B): phase 0 (count) and phase 1 (scatter)
	tableSz := mesh.EffectiveSpatialHashTableSize()
	cellSz := mat.QueryRadius * 2.0
	if cellSz < 0.05 {
		cellSz = 0.05
	}
	invCell := float32(1.0) / cellSz
	packHash := func(b []byte, phase uint32) {
		putU32LE(b, 0, mesh.NumVerts)
		putU32LE(b, 1, tableSz)
		putU32LE(b, 2, 0) // primKind = 0 (vertices)
		putU32LE(b, 3, phase)
		putF32LE(b, 4, invCell)
		putF32LE(b, 5, mat.QueryRadius)
		putU32LE(b, 6, 4) // maxCellsPerAxis
		putU32LE(b, 7, 0)
	}
	packHash(dst.SpatialHashCount[:], 0)
	packHash(dst.SpatialHashScat[:], 1)

	// 8. SpatialHashRangeParams (16 B)
	putU32LE(dst.SpatialHashRange[:], 0, mesh.NumVerts)
	putU32LE(dst.SpatialHashRange[:], 1, tableSz)
	putU32LE(dst.SpatialHashRange[:], 2, 0)
	putU32LE(dst.SpatialHashRange[:], 3, 0)

	// 9. MeshContactParams (32 B)
	putU32LE(dst.MeshContact[:], 0, mesh.NumVerts)
	putU32LE(dst.MeshContact[:], 1, 0)
	putU32LE(dst.MeshContact[:], 2, 0)
	putU32LE(dst.MeshContact[:], 3, 0)
	putF32LE(dst.MeshContact[:], 4, mat.ContactStiffness)
	putF32LE(dst.MeshContact[:], 5, mat.Friction)
	putF32LE(dst.MeshContact[:], 6, mat.ContactRadius)
	putF32LE(dst.MeshContact[:], 7, fricEps)

	// 10. ContactPlaneParams (32 B)
	putU32LE(dst.ContactPlane[:], 0, mesh.MaxContacts)
	putU32LE(dst.ContactPlane[:], 1, 0)
	putU32LE(dst.ContactPlane[:], 2, 0)
	putU32LE(dst.ContactPlane[:], 3, 0)
	putF32LE(dst.ContactPlane[:], 4, mat.QueryRadius)
	putF32LE(dst.ContactPlane[:], 5, 0)
	putF32LE(dst.ContactPlane[:], 6, 0)
	putF32LE(dst.ContactPlane[:], 7, 0)

	// 11. DATParams (32 B)
	putU32LE(dst.DAT[:], 0, mesh.NumVerts)
	putU32LE(dst.DAT[:], 1, useAnchor)
	putU32LE(dst.DAT[:], 2, 0)
	putU32LE(dst.DAT[:], 3, 0)
	putF32LE(dst.DAT[:], 4, gamma)
	putF32LE(dst.DAT[:], 5, mat.QueryRadius)
	putF32LE(dst.DAT[:], 6, 1.0) // stepScale = 1.0 (NeDO apply_scale already scales dx_pred)
	putF32LE(dst.DAT[:], 7, 0)

	// 12. ScaleReduceParams (32 B)
	putU32LE(dst.ScaleReduce[:], 0, mesh.NumVerts)
	putU32LE(dst.ScaleReduce[:], 1, 0) // resetScale = 0 (EMA blend preserves NeDO scale)
	putU32LE(dst.ScaleReduce[:], 2, 0)
	putU32LE(dst.ScaleReduce[:], 3, 0)
	putF32LE(dst.ScaleReduce[:], 4, sMin)
	putF32LE(dst.ScaleReduce[:], 5, sMax)
	putF32LE(dst.ScaleReduce[:], 6, 0.0) // emaBeta = 0 keeps NeDO scale_state[0] authoritative while updating [1..3]
	putF32LE(dst.ScaleReduce[:], 7, 0)

	// 13. VelNormalParams (32 B)
	putU32LE(dst.VelNormal[:], 0, mesh.NumVerts)
	putU32LE(dst.VelNormal[:], 1, 0)
	putU32LE(dst.VelNormal[:], 2, 0)
	putU32LE(dst.VelNormal[:], 3, 0)
	putF32LE(dst.VelNormal[:], 4, invH)
	putF32LE(dst.VelNormal[:], 5, 0)
	putF32LE(dst.VelNormal[:], 6, 0)
	putF32LE(dst.VelNormal[:], 7, 0)

	// 14. StrainWrinkleParams (32 B)
	wrinkleGain := params.WrinkleGain
	if wrinkleGain <= 0 {
		wrinkleGain = DefaultWrinkleGain
	}
	stretchGain := params.StretchGain
	if stretchGain <= 0 {
		stretchGain = DefaultStretchGain
	}
	aoStrength := params.AOStrength
	if aoStrength <= 0 {
		aoStrength = DefaultAOStrength
	}
	_ = PackStrainWrinkleUniforms(dst.StrainWrinkle[:], mesh.NumVerts, wrinkleGain, stretchGain, aoStrength, invH)
}

func putU32LE(dst []byte, slot int, v uint32) {
	binary.LittleEndian.PutUint32(dst[slot*4:], v)
}

func putF32LE(dst []byte, slot int, v float32) {
	binary.LittleEndian.PutUint32(dst[slot*4:], math.Float32bits(v))
}

// DeformableGPUMemoryLayout reports persistent GPU memory bytes allocated by
// DeformableGPUSolver (including its embedded NeDOResidentSession).
type DeformableGPUMemoryLayout struct {
	NeDOBytes      uint64
	VertexBytes     uint64 // pos, normals, vel, vel_prev, pos_prev, pos_y, pos_anchor, grad, dx_pred, target_pos, inv_mass, target_weight, strain_ao
	HistoryBytes    uint64 // grad_hist, dx_hist, scale_state, vert_metrics
	CSRBytes        uint64 // 1-ring + triangle + hinge + tet CSR and rest geometry
	ColliderBytes   uint64 // analytical collider buffer
	BroadphaseBytes uint64 // spatial hash + contact plane buffers
	UniformBytes    uint64 // all 16 Elio uniform buffers
}

// TotalBytes returns the total GPU memory footprint in bytes.
func (l DeformableGPUMemoryLayout) TotalBytes() uint64 {
	return l.NeDOBytes + l.VertexBytes + l.HistoryBytes + l.CSRBytes +
		l.ColliderBytes + l.BroadphaseBytes + l.UniformBytes
}

// ComputeDeformableGPUMemoryLayout computes exact persistent GPU buffer bytes.
func ComputeDeformableGPUMemoryLayout(cfg nedo.Config, mesh DeformableMeshUpload) (DeformableGPUMemoryLayout, error) {
	if err := mesh.Validate(); err != nil {
		return DeformableGPUMemoryLayout{}, err
	}
	nedoLayout, err := ComputeNeDOScratchLayout(cfg, mesh.NumVerts)
	if err != nil {
		return DeformableGPUMemoryLayout{}, err
	}
	n := uint64(mesh.NumVerts)
	kHis := uint64(cfg.KHis)
	if kHis < 3 {
		kHis = 3
	}
	// 10 vec3<f32> buffers (pos, normals, vel, vel_prev, pos_prev, pos_y, pos_anchor, grad, dx_pred, target_pos)
	// + 2 f32 buffers (inv_mass, target_weight) + 1 vec4<f32> optical buffer (strain_ao).
	vertBytes := (10*3*n + 2*n + 4*n) * 4
	histBytes := (2*kHis*3*n + 4 + 4*n) * 4

	var csrBytes uint64
	triDmInvLen := maxU32Int(len(mesh.TriDmInv), (len(mesh.Triangles)/3)*4)
	csrBytes += uint64(len(mesh.CSRRowPtr)+maxU32Int(len(mesh.CSRColIdx), 1)) * 4
	csrBytes += uint64(maxU32Int(len(mesh.TriRowPtr), 1)+maxU32Int(len(mesh.TriIncIdx), 1)+
		maxU32Int(len(mesh.TriLocalSlot), 1)+maxU32Int(len(mesh.Triangles), 1)+
		maxU32Int(triDmInvLen, 1)+maxU32Int(len(mesh.TriArea), 1)) * 4
	csrBytes += uint64(maxU32Int(len(mesh.HingeRowPtr), 1)+maxU32Int(len(mesh.HingeIncIdx), 1)+
		maxU32Int(len(mesh.HingeLocalSlot), 1)+maxU32Int(len(mesh.HingeVerts), 1)+
		maxU32Int(len(mesh.HingeWeight), 1)+maxU32Int(len(mesh.HingeState), 4)) * 4
	csrBytes += uint64(maxU32Int(len(mesh.TetRowPtr), 1)+maxU32Int(len(mesh.TetIncIdx), 1)+
		maxU32Int(len(mesh.TetLocalSlot), 1)+maxU32Int(len(mesh.Tets), 1)+
		maxU32Int(len(mesh.TetDmInv), 1)+maxU32Int(len(mesh.TetVol), 1)) * 4

	colBytes := uint64(mesh.EffectiveMaxColliders()) * nedo.ColliderRecordBytes
	tableSz := uint64(mesh.EffectiveSpatialHashTableSize())
	maxContacts := uint64(mesh.MaxContacts)
	if maxContacts == 0 {
		maxContacts = 1
	}
	// spatial hash (counts, offsets, start, end = 4*tableSz; entries, keys, item_hash = 3*n)
	// + contact CSR + planes (2*maxContacts vec4).
	bpBytes := (4*tableSz+3*n)*4 + (n+1+12*maxContacts+maxContacts)*4 + (2*maxContacts)*16

	uBytes := uint64(InertialPredictUniformBytes + GradInertialUniformBytes + TriMembraneUniformBytes +
		2*HingeBendingUniformBytes + TetNeoHookeanUniformBytes + AnalyticalContactUniformBytes +
		2*SpatialHashUniformBytes + SpatialHashRangeUniformBytes + MeshContactUniformBytes +
		ContactPlaneUniformBytes + DATUniformBytes + ScaleReduceUniformBytes + VelNormalUniformBytes +
		StrainWrinkleUniformBytes)

	return DeformableGPUMemoryLayout{
		NeDOBytes:       nedoLayout.TotalBytes(),
		VertexBytes:     vertBytes,
		HistoryBytes:    histBytes,
		CSRBytes:        csrBytes,
		ColliderBytes:   colBytes,
		BroadphaseBytes: bpBytes,
		UniformBytes:    uBytes,
	}, nil
}

func maxU32Int(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// DeformableGPUSolver is the unified Eos WebGPU deformable solver combining
// NeDOResidentSession (8 NeDO v1 WGSL kernels) and all 14 Elio deformable
// physics, collision, DAT, and optical strain_wrinkle WGSL kernels (up to 22
// pipelines total) onto one shared GPUDevice with zero CPU readback.
type DeformableGPUSolver struct {
	mu           sync.RWMutex
	cfg          nedo.Config
	solverCfg    DeformableSolverConfig
	mesh         DeformableMeshUpload
	nedo         *NeDOResidentSession
	iterations   int
	memoryLayout DeformableGPUMemoryLayout
	closed       bool
	gpu          deformableGPUResources
}

// NewDeformableGPUSolver creates a unified DeformableGPUSolver on Backend,
// adopting Backend's shared external GPUDevice (via SetExternalDevice) on js/wasm.
func (b *Backend) NewDeformableGPUSolver(ctx context.Context, weights *nedo.Weights, mesh DeformableMeshUpload) (*DeformableGPUSolver, error) {
	return b.NewDeformableGPUSolverWithConfig(ctx, weights, mesh, DefaultDeformableSolverConfig())
}

// NewDeformableGPUSolverWithConfig creates a unified DeformableGPUSolver on
// Backend with explicit DeformableSolverConfig options.
func (b *Backend) NewDeformableGPUSolverWithConfig(ctx context.Context, weights *nedo.Weights, mesh DeformableMeshUpload, solverCfg DeformableSolverConfig) (*DeformableGPUSolver, error) {
	if b == nil {
		return nil, fmt.Errorf("webgpu deformable: nil backend")
	}
	b.mu.Lock()
	ext := b.externalDevice
	b.mu.Unlock()
	return NewDeformableGPUSolverWithConfig(ctx, ext, weights, mesh, solverCfg)
}

// NewDeformableGPUSolver compiles up to 22 WGSL pipelines (8 NeDO + 14 Elio
// physics/DAT/strain_wrinkle), uploads mesh/CSR/material/weight buffers once,
// and creates persistent STORAGE|VERTEX position, prev-position, normal, and
// strain_ao buffers directly bindable as GoSX RoleVertex streams.
func NewDeformableGPUSolver(ctx context.Context, externalDevice any, weights *nedo.Weights, mesh DeformableMeshUpload) (*DeformableGPUSolver, error) {
	return NewDeformableGPUSolverWithConfig(ctx, externalDevice, weights, mesh, DefaultDeformableSolverConfig())
}

// NewDeformableGPUSolverWithConfig constructs a DeformableGPUSolver with
// explicit solverCfg (unset fields <= 0 default to canonical values).
func NewDeformableGPUSolverWithConfig(ctx context.Context, externalDevice any, weights *nedo.Weights, mesh DeformableMeshUpload, solverCfg DeformableSolverConfig) (*DeformableGPUSolver, error) {
	if weights == nil {
		return nil, fmt.Errorf("webgpu deformable: nil weights")
	}
	if err := mesh.Validate(); err != nil {
		return nil, err
	}
	solverCfg = solverCfg.WithDefaults()
	memLayout, err := ComputeDeformableGPUMemoryLayout(weights.Config, mesh)
	if err != nil {
		return nil, err
	}
	nedoSess, err := NewNeDOResidentSession(ctx, externalDevice, weights, mesh.NumVerts)
	if err != nil {
		return nil, err
	}
	s := &DeformableGPUSolver{
		cfg:          weights.Config,
		solverCfg:    solverCfg,
		mesh:         mesh,
		nedo:         nedoSess,
		iterations:   solverCfg.Iterations,
		memoryLayout: memLayout,
	}
	if err := s.initGPU(ctx, externalDevice); err != nil {
		nedoSess.Close()
		return nil, err
	}
	return s, nil
}

// SolverConfig returns the active DeformableSolverConfig.
func (s *DeformableGPUSolver) SolverConfig() DeformableSolverConfig {
	if s == nil {
		return DefaultDeformableSolverConfig()
	}
	s.mu.RLock()
	cfg := s.solverCfg
	cfg.Iterations = s.iterations
	s.mu.RUnlock()
	return cfg
}

// SetSolverConfig updates the optical strain_wrinkle gains and iteration count.
// Fields <= 0 inherit canonical defaults (WrinkleGain=1.5, StretchGain=1.2, AOStrength=0.85).
func (s *DeformableGPUSolver) SetSolverConfig(cfg DeformableSolverConfig) {
	if s == nil {
		return
	}
	norm := cfg.WithDefaults()
	s.mu.Lock()
	s.solverCfg = norm
	if cfg.Iterations > 0 {
		s.iterations = norm.Iterations
	}
	s.mu.Unlock()
}

// SetIterations updates the active per-substep optimization iteration count K
// at runtime (for GoSX QualityLadder promotion/demotion). Negative values clamp to 0.
func (s *DeformableGPUSolver) SetIterations(k int) {
	if s == nil {
		return
	}
	if k < 0 {
		k = 0
	}
	s.mu.Lock()
	s.iterations = k
	s.solverCfg.Iterations = k
	s.mu.Unlock()
}

// Iterations returns the active per-substep iteration count K.
func (s *DeformableGPUSolver) Iterations() int {
	if s == nil {
		return 0
	}
	s.mu.RLock()
	k := s.iterations
	s.mu.RUnlock()
	return k
}

// NumVerts returns the vertex count bound to this solver.
func (s *DeformableGPUSolver) NumVerts() uint32 {
	if s == nil {
		return 0
	}
	return s.mesh.NumVerts
}

// Config returns the NeDO v1 configuration bound to this solver.
func (s *DeformableGPUSolver) Config() nedo.Config {
	if s == nil {
		return nedo.Config{}
	}
	return s.cfg
}

// NeDOSession returns the embedded 8-kernel NeDOResidentSession.
func (s *DeformableGPUSolver) NeDOSession() *NeDOResidentSession {
	if s == nil {
		return nil
	}
	return s.nedo
}

// MemoryLayout returns the persistent GPU buffer byte breakdown.
func (s *DeformableGPUSolver) MemoryLayout() DeformableGPUMemoryLayout {
	if s == nil {
		return DeformableGPUMemoryLayout{}
	}
	return s.memoryLayout
}

// DispatchPlan returns the ordered compute dispatch plan for params using the
// solver's active QualityLadder iteration count when params.Iterations <= 0.
func (s *DeformableGPUSolver) DispatchPlan(params DeformableFrameParams) (DeformableDispatchPlan, error) {
	if s == nil {
		return DeformableDispatchPlan{}, fmt.Errorf("webgpu deformable: nil solver")
	}
	s.mu.RLock()
	closed := s.closed
	activeIter := s.iterations
	s.mu.RUnlock()
	if closed {
		return DeformableDispatchPlan{}, fmt.Errorf("webgpu deformable: solver is closed")
	}
	if params.Iterations == 0 {
		params.Iterations = activeIter
	}
	if params.Iterations == 0 {
		// Allow explicit 0-iteration quality tier cleanly.
		return s.zeroIterDispatchPlan(params)
	}
	return ComputeDeformableDispatchPlan(s.cfg, s.mesh, params)
}

// PlanFrame returns the ordered DeformableFramePlan for params using the
// solver's active QualityLadder iteration count when params.Iterations <= 0.
func (s *DeformableGPUSolver) PlanFrame(params DeformableFrameParams) (DeformableFramePlan, error) {
	return s.DispatchPlan(params)
}

func (s *DeformableGPUSolver) zeroIterDispatchPlan(params DeformableFrameParams) (DeformableDispatchPlan, error) {
	if err := params.Validate(); err != nil {
		return DeformableDispatchPlan{}, err
	}
	nedoPlan, err := ComputeNeDODispatchPlan(s.cfg, s.mesh.NumVerts)
	if err != nil {
		return DeformableDispatchPlan{}, err
	}
	substeps := params.Substeps
	if substeps <= 0 {
		substeps = 1
	}
	vg := ceilDivU32(s.mesh.NumVerts, 64)
	hasSurfaceTris := s.mesh.HasSurfaceTriangles()
	plan := DeformableDispatchPlan{
		NumVerts:         s.mesh.NumVerts,
		Substeps:         uint32(substeps),
		Iterations:       0,
		ColliderCount:    params.ColliderCount,
		EnableDAT:        params.EnableDAT,
		HasStrainWrinkle: hasSurfaceTris,
		NeDOPlan:         nedoPlan,
	}
	var lastVelNormal DeformableDispatchEntry
	for sub := uint32(0); sub < uint32(substeps); sub++ {
		lastVelNormal = DeformableDispatchEntry{Substep: sub, Iteration: 0, Stage: "update", Entry: "velocity_normal_update", Workgroups: [3]uint32{vg, 1, 1}}
		plan.Dispatches = append(plan.Dispatches,
			DeformableDispatchEntry{Substep: sub, Iteration: 0, Stage: "predict", Entry: "inertial_predict", Workgroups: [3]uint32{vg, 1, 1}},
			lastVelNormal,
		)
	}
	plan.PostPasses = append(plan.PostPasses, lastVelNormal)
	if hasSurfaceTris {
		sw := DeformableDispatchEntry{Substep: uint32(substeps - 1), Iteration: 0, Stage: "post", Entry: "strain_wrinkle", Workgroups: [3]uint32{vg, 1, 1}}
		plan.Dispatches = append(plan.Dispatches, sw)
		plan.PostPasses = append(plan.PostPasses, sw)
	}
	return plan, nil
}
