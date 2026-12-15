package nedo

import (
	"encoding/binary"
	"fmt"
	"math"
	"sort"
)

// ColliderKind identifies an analytical collider primitive in ColliderRecord.
// Numeric values match GoSX physics.GPUColliderKind and Elio's grad_analytical_contact.
type ColliderKind uint32

const (
	ColliderPlane   ColliderKind = 0
	ColliderSphere  ColliderKind = 1
	ColliderCapsule ColliderKind = 2
	ColliderBox     ColliderKind = 3

	// ColliderRecordBytes is the exact packed byte size of one ColliderRecord
	// (3 x vec4<f32> = 12 x float32 = 48 bytes).
	ColliderRecordBytes = 48
)

// ColliderRecord is the 48-byte (3 x vec4<f32>) analytical collider record
// matching GoSX physics.GPUColliderRecord and Elio's grad_analytical_contact:
//
//   - A: xyz = center (sphere/box) / capsule p0 / plane normal, w = float32(kind)
//   - B: xyz = capsule p1 / box halfExtents / (planeOffset, 0, 0), w = radius (sphere/capsule/box bevel)
//   - C: x = stiffness (kc), y = friction (mu_f), z = contactRadius (rc), w = flags (< -0.5 disables)
type ColliderRecord struct {
	A [4]float32
	B [4]float32
	C [4]float32
}

// Kind returns the ColliderKind encoded in r.A[3].
func (r ColliderRecord) Kind() ColliderKind {
	return ColliderKind(r.A[3] + 0.5)
}

// NewPlaneCollider constructs a half-space plane collider dot(normal, x) >= offset.
func NewPlaneCollider(normal [3]float32, offset, stiffness, friction, contactRadius float32) ColliderRecord {
	n := v3Norm(normal)
	if v3Len(n) == 0 {
		n = [3]float32{0, 1, 0}
	}
	return ColliderRecord{
		A: [4]float32{n[0], n[1], n[2], float32(ColliderPlane)},
		B: [4]float32{offset, 0, 0, 0},
		C: [4]float32{stiffness, friction, contactRadius, 0},
	}
}

// NewSphereCollider constructs an analytical sphere collider.
func NewSphereCollider(center [3]float32, radius, stiffness, friction, contactRadius float32) ColliderRecord {
	return ColliderRecord{
		A: [4]float32{center[0], center[1], center[2], float32(ColliderSphere)},
		B: [4]float32{0, 0, 0, float32(math.Abs(float64(radius)))},
		C: [4]float32{stiffness, friction, contactRadius, 0},
	}
}

// NewCapsuleCollider constructs an analytical capsule collider along segment [p0, p1].
func NewCapsuleCollider(p0, p1 [3]float32, radius, stiffness, friction, contactRadius float32) ColliderRecord {
	return ColliderRecord{
		A: [4]float32{p0[0], p0[1], p0[2], float32(ColliderCapsule)},
		B: [4]float32{p1[0], p1[1], p1[2], float32(math.Abs(float64(radius)))},
		C: [4]float32{stiffness, friction, contactRadius, 0},
	}
}

// NewBoxCollider constructs an analytical axis-aligned box collider with optional bevel radius.
func NewBoxCollider(center, halfExtents [3]float32, bevelRadius, stiffness, friction, contactRadius float32) ColliderRecord {
	return ColliderRecord{
		A: [4]float32{center[0], center[1], center[2], float32(ColliderBox)},
		B: [4]float32{
			float32(math.Abs(float64(halfExtents[0]))),
			float32(math.Abs(float64(halfExtents[1]))),
			float32(math.Abs(float64(halfExtents[2]))),
			float32(math.Abs(float64(bevelRadius))),
		},
		C: [4]float32{stiffness, friction, contactRadius, 0},
	}
}

// MarshalCollidersBytes encodes ColliderRecords into packed 48-byte little-endian GPU layout.
func MarshalCollidersBytes(records []ColliderRecord) []byte {
	if len(records) == 0 {
		return nil
	}
	out := make([]byte, len(records)*ColliderRecordBytes)
	for i, r := range records {
		base := i * ColliderRecordBytes
		putVec4LE(out[base+0:base+16], r.A)
		putVec4LE(out[base+16:base+32], r.B)
		putVec4LE(out[base+32:base+48], r.C)
	}
	return out
}

// UnmarshalCollidersBytes decodes packed 48-byte little-endian GPU collider records.
func UnmarshalCollidersBytes(data []byte) ([]ColliderRecord, error) {
	if len(data)%ColliderRecordBytes != 0 {
		return nil, fmt.Errorf("nedo: collider byte length %d not divisible by %d", len(data), ColliderRecordBytes)
	}
	n := len(data) / ColliderRecordBytes
	out := make([]ColliderRecord, n)
	for i := 0; i < n; i++ {
		base := i * ColliderRecordBytes
		out[i].A = getVec4LE(data[base+0 : base+16])
		out[i].B = getVec4LE(data[base+16 : base+32])
		out[i].C = getVec4LE(data[base+32 : base+48])
	}
	return out, nil
}

func putVec4LE(dst []byte, v [4]float32) {
	binary.LittleEndian.PutUint32(dst[0:4], math.Float32bits(v[0]))
	binary.LittleEndian.PutUint32(dst[4:8], math.Float32bits(v[1]))
	binary.LittleEndian.PutUint32(dst[8:12], math.Float32bits(v[2]))
	binary.LittleEndian.PutUint32(dst[12:16], math.Float32bits(v[3]))
}

func getVec4LE(src []byte) [4]float32 {
	return [4]float32{
		math.Float32frombits(binary.LittleEndian.Uint32(src[0:4])),
		math.Float32frombits(binary.LittleEndian.Uint32(src[4:8])),
		math.Float32frombits(binary.LittleEndian.Uint32(src[8:12])),
		math.Float32frombits(binary.LittleEndian.Uint32(src[12:16])),
	}
}

// ClothMesh holds topology, 1-ring CSR graph, rest membrane matrices, interior
// hinges, and vertex areas for a 2D deformable triangle shell.
type ClothMesh struct {
	NumVerts      int
	NumTris       int
	NumHinges     int
	RestPositions []float32 // [3*N]
	Triangles     []uint32  // [3*T]
	Pinned        []bool    // [N]

	// 1-ring vertex adjacency CSR for NeDO graph aggregation.
	CSRRowPtr []uint32 // [N+1]
	CSRColIdx []uint32

	// Vertex-centric incident triangle CSR & rest membrane geometry.
	TriRowPtr    []uint32  // [N+1]
	TriIncIdx    []uint32  // [3*T]
	TriLocalSlot []uint32  // [3*T]
	DmInv        []float32 // [4*T] row-major [b00, b01, b10, b11]
	RestAreas    []float32 // [T]
	VertexAreas  []float32 // [N]

	// Interior edge hinges for Discrete Shells bending + elastoplasticity.
	HingeRowPtr    []uint32  // [N+1]
	HingeIncIdx    []uint32  // [4*H]
	HingeLocalSlot []uint32  // [4*H]
	HingeVerts     []uint32  // [4*H] ([v0, v1, v2, v3])
	HingeWeights   []float32 // [H] 3*|e|^2 / (A1 + A2)
	RestDihedrals  []float32 // [H]
}

// NewClothMesh builds a validated ClothMesh with 1-ring CSR, exact 2D local-frame
// rest inverse matrices DmInv, rest triangle/vertex areas, and interior hinges.
func NewClothMesh(positions []float32, triangles []uint32, pinnedMask []bool) (*ClothMesh, error) {
	if len(positions) == 0 || len(positions)%3 != 0 {
		return nil, fmt.Errorf("nedo: cloth positions len %d must be a positive multiple of 3", len(positions))
	}
	numVerts := len(positions) / 3
	if len(triangles)%3 != 0 {
		return nil, fmt.Errorf("nedo: cloth triangles len %d not divisible by 3", len(triangles))
	}
	if len(pinnedMask) != 0 && len(pinnedMask) != numVerts {
		return nil, fmt.Errorf("nedo: pinnedMask len %d != numVerts %d", len(pinnedMask), numVerts)
	}
	numTris := len(triangles) / 3
	pinned := make([]bool, numVerts)
	copy(pinned, pinnedMask)

	m := &ClothMesh{
		NumVerts:      numVerts,
		NumTris:       numTris,
		RestPositions: append([]float32(nil), positions...),
		Triangles:     append([]uint32(nil), triangles...),
		Pinned:        pinned,
		TriRowPtr:     make([]uint32, numVerts+1),
		TriIncIdx:     make([]uint32, numTris*3),
		TriLocalSlot:  make([]uint32, numTris*3),
		DmInv:         make([]float32, numTris*4),
		RestAreas:     make([]float32, numTris),
		VertexAreas:   make([]float32, numVerts),
	}

	// Build triangle CSR incidence + 1-ring neighbor sets + half-edges for hinges.
	adj := make([]map[uint32]struct{}, numVerts)
	for i := 0; i < numVerts; i++ {
		adj[i] = make(map[uint32]struct{}, 6)
	}
	triCounts := make([]uint32, numVerts)

	type dirEdge struct{ a, b uint32 }
	type wing struct {
		opp  uint32
		area float64
	}
	halfEdges := make(map[dirEdge]wing, len(triangles))

	for t := 0; t < numTris; t++ {
		v0, v1, v2 := triangles[t*3], triangles[t*3+1], triangles[t*3+2]
		if int(v0) >= numVerts || int(v1) >= numVerts || int(v2) >= numVerts {
			return nil, fmt.Errorf("nedo: cloth triangle %d vertex index out of range [0, %d)", t, numVerts)
		}
		triCounts[v0]++
		triCounts[v1]++
		triCounts[v2]++
		addUndirectedEdge(adj, v0, v1)
		addUndirectedEdge(adj, v1, v2)
		addUndirectedEdge(adj, v2, v0)

		x0 := v3dAt(positions, int(v0))
		x1 := v3dAt(positions, int(v1))
		x2 := v3dAt(positions, int(v2))
		e1 := v3dSub(x1, x0)
		e2 := v3dSub(x2, x0)
		l1 := v3dLen(e1)
		cr := v3dCross(e1, e2)
		crLen := v3dLen(cr)
		area := 0.5 * crLen
		if l1 > 1e-12 && crLen > 1e-12 {
			ux := v3dScale(e1, 1.0/l1)
			n0 := v3dScale(cr, 1.0/crLen)
			uy := v3dCross(n0, ux)
			m00 := l1
			m01 := v3dDot(e2, ux)
			m11 := v3dDot(e2, uy)
			det := m00 * m11
			if math.Abs(det) > 1e-12 {
				invDet := 1.0 / det
				m.DmInv[t*4+0] = float32(m11 * invDet)
				m.DmInv[t*4+1] = float32(-m01 * invDet)
				m.DmInv[t*4+2] = 0
				m.DmInv[t*4+3] = float32(m00 * invDet)
			}
			m.RestAreas[t] = float32(area)
			va := float32(area / 3.0)
			m.VertexAreas[v0] += va
			m.VertexAreas[v1] += va
			m.VertexAreas[v2] += va
		}
		halfEdges[dirEdge{v0, v1}] = wing{opp: v2, area: area}
		halfEdges[dirEdge{v1, v2}] = wing{opp: v0, area: area}
		halfEdges[dirEdge{v2, v0}] = wing{opp: v1, area: area}
	}

	// Finalize triangle CSR.
	for i := 0; i < numVerts; i++ {
		m.TriRowPtr[i+1] = m.TriRowPtr[i] + triCounts[i]
	}
	cursor := make([]uint32, numVerts)
	copy(cursor, m.TriRowPtr[:numVerts])
	for t := 0; t < numTris; t++ {
		for s := 0; s < 3; s++ {
			v := triangles[t*3+s]
			dst := cursor[v]
			cursor[v]++
			m.TriIncIdx[dst] = uint32(t)
			m.TriLocalSlot[dst] = uint32(s)
		}
	}

	// Finalize 1-ring CSR.
	m.CSRRowPtr, m.CSRColIdx = buildCSRFromAdj(adj)

	// Extract deterministic interior hinges.
	type hingeRec struct {
		v      [4]uint32
		weight float32
		angle  float32
	}
	var hinges []hingeRec
	for e, w1 := range halfEdges {
		if e.a >= e.b {
			continue
		}
		w2, ok := halfEdges[dirEdge{e.b, e.a}]
		if !ok {
			continue
		}
		x0 := v3dAt(positions, int(e.a))
		x1 := v3dAt(positions, int(e.b))
		x2 := v3dAt(positions, int(w1.opp))
		x3 := v3dAt(positions, int(w2.opp))
		edge := v3dSub(x1, x0)
		eLen2 := v3dDot(edge, edge)
		weight := 1.0
		if w1.area+w2.area > 1e-12 {
			weight = 3.0 * eLen2 / (w1.area + w2.area)
		}
		theta := dihedralAngle64(x0, x1, x2, x3)
		hinges = append(hinges, hingeRec{
			v:      [4]uint32{e.a, e.b, w1.opp, w2.opp},
			weight: float32(weight),
			angle:  float32(theta),
		})
	}
	sort.Slice(hinges, func(i, j int) bool {
		for k := 0; k < 4; k++ {
			if hinges[i].v[k] != hinges[j].v[k] {
				return hinges[i].v[k] < hinges[j].v[k]
			}
		}
		return false
	})

	hCount := len(hinges)
	m.NumHinges = hCount
	m.HingeRowPtr = make([]uint32, numVerts+1)
	m.HingeIncIdx = make([]uint32, hCount*4)
	m.HingeLocalSlot = make([]uint32, hCount*4)
	m.HingeVerts = make([]uint32, hCount*4)
	m.HingeWeights = make([]float32, hCount)
	m.RestDihedrals = make([]float32, hCount)

	hCounts := make([]uint32, numVerts)
	for h, hr := range hinges {
		m.HingeWeights[h] = hr.weight
		m.RestDihedrals[h] = hr.angle
		for s := 0; s < 4; s++ {
			m.HingeVerts[h*4+s] = hr.v[s]
			hCounts[hr.v[s]]++
		}
	}
	for i := 0; i < numVerts; i++ {
		m.HingeRowPtr[i+1] = m.HingeRowPtr[i] + hCounts[i]
	}
	hCursor := make([]uint32, numVerts)
	copy(hCursor, m.HingeRowPtr[:numVerts])
	for h, hr := range hinges {
		for s := 0; s < 4; s++ {
			v := hr.v[s]
			dst := hCursor[v]
			hCursor[v]++
			m.HingeIncIdx[dst] = uint32(h)
			m.HingeLocalSlot[dst] = uint32(s)
		}
	}
	return m, nil
}

// TetMesh holds topology, 1-ring CSR graph, 3x3 rest inverse shape matrices,
// rest volumes, vertex masses, and boundary triangles for a 3D tetrahedral mesh.
type TetMesh struct {
	NumVerts      int
	NumTets       int
	RestPositions []float32 // [3*N]
	Tets          []uint32  // [4*M]
	Pinned        []bool    // [N]

	// 1-ring vertex adjacency CSR for NeDO graph aggregation.
	CSRRowPtr []uint32 // [N+1]
	CSRColIdx []uint32

	// Vertex-centric incident tet CSR & 3D rest geometry.
	TetRowPtr     []uint32  // [N+1]
	TetIncIdx     []uint32  // [4*M]
	TetLocalSlot  []uint32  // [4*M]
	DmInv         []float32 // [9*M] row-major 3x3
	RestVolumes   []float32 // [M]
	VertexVolumes []float32 // [N]
	VertexMasses  []float32 // [N] unit-density lumped vertex masses (== VertexVolumes)

	// Outward-oriented boundary surface triangles extracted from tet faces.
	SurfaceTriangles []uint32
	SurfTriRowPtr    []uint32
	SurfTriIncIdx    []uint32
}

// NewTetMesh builds a validated TetMesh with 1-ring CSR, exact 3x3 DmInv,
// rest volumes, lumped vertex masses, and outward boundary surface triangles.
func NewTetMesh(positions []float32, tets []uint32, pinnedMask []bool) (*TetMesh, error) {
	if len(positions) == 0 || len(positions)%3 != 0 {
		return nil, fmt.Errorf("nedo: tet positions len %d must be a positive multiple of 3", len(positions))
	}
	numVerts := len(positions) / 3
	if len(tets)%4 != 0 {
		return nil, fmt.Errorf("nedo: tets len %d not divisible by 4", len(tets))
	}
	if len(pinnedMask) != 0 && len(pinnedMask) != numVerts {
		return nil, fmt.Errorf("nedo: pinnedMask len %d != numVerts %d", len(pinnedMask), numVerts)
	}
	numTets := len(tets) / 4
	pinned := make([]bool, numVerts)
	copy(pinned, pinnedMask)

	m := &TetMesh{
		NumVerts:      numVerts,
		NumTets:       numTets,
		RestPositions: append([]float32(nil), positions...),
		Tets:          append([]uint32(nil), tets...),
		Pinned:        pinned,
		TetRowPtr:     make([]uint32, numVerts+1),
		TetIncIdx:     make([]uint32, numTets*4),
		TetLocalSlot:  make([]uint32, numTets*4),
		DmInv:         make([]float32, numTets*9),
		RestVolumes:   make([]float32, numTets),
		VertexVolumes: make([]float32, numVerts),
		VertexMasses:  make([]float32, numVerts),
	}

	adj := make([]map[uint32]struct{}, numVerts)
	for i := 0; i < numVerts; i++ {
		adj[i] = make(map[uint32]struct{}, 12)
	}
	tetCounts := make([]uint32, numVerts)

	type faceKey [3]uint32
	type faceRec struct {
		tri   [3]uint32
		count int
	}
	faces := make(map[faceKey]*faceRec, numTets*2)
	canonicalFace := func(a, b, c uint32) faceKey {
		k := faceKey{a, b, c}
		if k[0] > k[1] {
			k[0], k[1] = k[1], k[0]
		}
		if k[1] > k[2] {
			k[1], k[2] = k[2], k[1]
		}
		if k[0] > k[1] {
			k[0], k[1] = k[1], k[0]
		}
		return k
	}

	for t := 0; t < numTets; t++ {
		v0, v1, v2, v3 := tets[t*4], tets[t*4+1], tets[t*4+2], tets[t*4+3]
		if int(v0) >= numVerts || int(v1) >= numVerts || int(v2) >= numVerts || int(v3) >= numVerts {
			return nil, fmt.Errorf("nedo: tet %d vertex index out of range [0, %d)", t, numVerts)
		}
		tetCounts[v0]++
		tetCounts[v1]++
		tetCounts[v2]++
		tetCounts[v3]++
		addUndirectedEdge(adj, v0, v1)
		addUndirectedEdge(adj, v0, v2)
		addUndirectedEdge(adj, v0, v3)
		addUndirectedEdge(adj, v1, v2)
		addUndirectedEdge(adj, v1, v3)
		addUndirectedEdge(adj, v2, v3)

		x0 := v3dAt(positions, int(v0))
		x1 := v3dAt(positions, int(v1))
		x2 := v3dAt(positions, int(v2))
		x3 := v3dAt(positions, int(v3))
		c0 := v3dSub(x1, x0)
		c1 := v3dSub(x2, x0)
		c2 := v3dSub(x3, x0)
		r0 := v3dCross(c1, c2)
		r1 := v3dCross(c2, c0)
		r2 := v3dCross(c0, c1)
		det := v3dDot(c0, r0)
		if math.Abs(det) > 1e-12 {
			invDet := 1.0 / det
			b := t * 9
			m.DmInv[b+0] = float32(r0[0] * invDet)
			m.DmInv[b+1] = float32(r0[1] * invDet)
			m.DmInv[b+2] = float32(r0[2] * invDet)
			m.DmInv[b+3] = float32(r1[0] * invDet)
			m.DmInv[b+4] = float32(r1[1] * invDet)
			m.DmInv[b+5] = float32(r1[2] * invDet)
			m.DmInv[b+6] = float32(r2[0] * invDet)
			m.DmInv[b+7] = float32(r2[1] * invDet)
			m.DmInv[b+8] = float32(r2[2] * invDet)
			vol := float32(math.Abs(det) / 6.0)
			m.RestVolumes[t] = vol
			vv := vol * 0.25
			m.VertexVolumes[v0] += vv
			m.VertexVolumes[v1] += vv
			m.VertexVolumes[v2] += vv
			m.VertexVolumes[v3] += vv
		}

		// Record the 4 outward-oriented faces of tet (v0, v1, v2, v3).
		tetFaces := [4][4]uint32{
			{v0, v2, v1, v3},
			{v0, v1, v3, v2},
			{v0, v3, v2, v1},
			{v1, v2, v3, v0},
		}
		for _, f := range tetFaces {
			a, b, c, opp := f[0], f[1], f[2], f[3]
			pa, pb, pc, po := v3dAt(positions, int(a)), v3dAt(positions, int(b)), v3dAt(positions, int(c)), v3dAt(positions, int(opp))
			n := v3dCross(v3dSub(pb, pa), v3dSub(pc, pa))
			if v3dDot(n, v3dSub(po, pa)) > 0 {
				b, c = c, b
			}
			key := canonicalFace(a, b, c)
			if existing, ok := faces[key]; ok {
				existing.count++
			} else {
				faces[key] = &faceRec{tri: [3]uint32{a, b, c}, count: 1}
			}
		}
	}
	copy(m.VertexMasses, m.VertexVolumes)

	for i := 0; i < numVerts; i++ {
		m.TetRowPtr[i+1] = m.TetRowPtr[i] + tetCounts[i]
	}
	cursor := make([]uint32, numVerts)
	copy(cursor, m.TetRowPtr[:numVerts])
	for t := 0; t < numTets; t++ {
		for s := 0; s < 4; s++ {
			v := tets[t*4+s]
			dst := cursor[v]
			cursor[v]++
			m.TetIncIdx[dst] = uint32(t)
			m.TetLocalSlot[dst] = uint32(s)
		}
	}
	m.CSRRowPtr, m.CSRColIdx = buildCSRFromAdj(adj)

	// Extract deterministic boundary surface triangles for smooth normal calculation.
	var boundary [][3]uint32
	for _, rec := range faces {
		if rec.count == 1 {
			boundary = append(boundary, rec.tri)
		}
	}
	sort.Slice(boundary, func(i, j int) bool {
		for k := 0; k < 3; k++ {
			if boundary[i][k] != boundary[j][k] {
				return boundary[i][k] < boundary[j][k]
			}
		}
		return false
	})
	m.SurfaceTriangles = make([]uint32, len(boundary)*3)
	sCounts := make([]uint32, numVerts)
	for i, tri := range boundary {
		m.SurfaceTriangles[i*3+0] = tri[0]
		m.SurfaceTriangles[i*3+1] = tri[1]
		m.SurfaceTriangles[i*3+2] = tri[2]
		sCounts[tri[0]]++
		sCounts[tri[1]]++
		sCounts[tri[2]]++
	}
	m.SurfTriRowPtr = make([]uint32, numVerts+1)
	for i := 0; i < numVerts; i++ {
		m.SurfTriRowPtr[i+1] = m.SurfTriRowPtr[i] + sCounts[i]
	}
	m.SurfTriIncIdx = make([]uint32, len(boundary)*3)
	sCursor := make([]uint32, numVerts)
	copy(sCursor, m.SurfTriRowPtr[:numVerts])
	for i, tri := range boundary {
		for s := 0; s < 3; s++ {
			v := tri[s]
			dst := sCursor[v]
			sCursor[v]++
			m.SurfTriIncIdx[dst] = uint32(i)
		}
	}

	return m, nil
}

// SimMaterial holds physical, contact, plasticity, wind, and DAT parameters
// for DeformableSim.
type SimMaterial struct {
	Density           float32
	Thickness         float32
	Mu                float32
	Lambda            float32
	BendingStiffness  float32
	Friction          float32
	ContactStiffness  float32
	ContactRadius     float32
	QueryRadius       float32
	DATRelaxation     float32
	PlasticYieldAngle float32
	PlasticHardening  float32
	FrictionSmoothVel float32
	Wind              [3]float32

	DragCoeff         float32
	LiftCoeff         float32
	Damping           float32
	Gravity           [3]float32
	GDStepSize        float32
	EnableSelfContact bool
	// SelfContactRadius enables swept cloth contact between disjoint triangles
	// at this distance. Zero preserves the existing solver behavior.
	SelfContactRadius float32
	UseAdaptiveGrav   bool
}

// DefaultClothMaterial returns a well-conditioned cloth SimMaterial.
func DefaultClothMaterial() SimMaterial {
	return SimMaterial{
		Density:           0.25,
		Thickness:         1.0,
		Mu:                60.0,
		Lambda:            60.0,
		BendingStiffness:  0.15,
		Friction:          0.4,
		ContactStiffness:  1000.0,
		ContactRadius:     0.015,
		QueryRadius:       0.12,
		DATRelaxation:     0.85,
		PlasticYieldAngle: 0,
		PlasticHardening:  0,
		FrictionSmoothVel: 0.01,
		DragCoeff:         0.02,
		LiftCoeff:         0.005,
		Damping:           0.5,
		Gravity:           [3]float32{0, -9.81, 0},
		UseAdaptiveGrav:   true,
	}
}

// DefaultTetMaterial returns a well-conditioned 3D volumetric tetrahedral SimMaterial.
func DefaultTetMaterial() SimMaterial {
	return SimMaterial{
		Density:           100.0,
		Thickness:         1.0,
		Mu:                200.0,
		Lambda:            400.0,
		BendingStiffness:  0,
		Friction:          0.4,
		ContactStiffness:  2000.0,
		ContactRadius:     0.015,
		QueryRadius:       0.15,
		DATRelaxation:     0.85,
		FrictionSmoothVel: 0.01,
		Damping:           1.0,
		Gravity:           [3]float32{0, -9.81, 0},
		UseAdaptiveGrav:   true,
	}
}

// StepStats summarizes convergence and collision safety metrics for a Step call.
type StepStats struct {
	MaxPenetration float32
	MaxResidual    float32
	FinalScale     float32
	Intersections  int
	Substeps       int
	Iterations     int
}

// DeformableSim implements Algorithm 1 with a CPU or accelerated NeDO update
// (inertial prediction -> K iterations of exact elastic/plastic/contact
// gradients -> NeDO or preconditioned GD -> DAT planar truncation + anchor
// ball clamp + history/scale update -> velocity & smooth normal update).
type DeformableSim struct {
	Cloth *ClothMesh
	Tet   *TetMesh

	Material SimMaterial
	Weights  *Weights // Optional: if nil, falls back to curvature-preconditioned damped GD.

	NumVerts        int
	Positions       []float32 // [3*N]
	Velocities      []float32 // [3*N]
	PrevVelocities  []float32 // [3*N]
	PrevPositions   []float32 // [3*N]
	InertialTarget  []float32 // [3*N]
	AnchorPositions []float32 // [3*N]
	Normals         []float32 // [3*N]
	Grad            []float32 // [3*N]
	Masses          []float32 // [N]
	InvMasses       []float32 // [N] (0 = pinned)
	Pinned          []bool    // [N]
	CSRRowPtr       []uint32  // [N+1]
	CSRColIdx       []uint32

	// Hinge elastoplastic state [4*H]: [pOld, alphaOld, pNext, alphaNext].
	HingeState []float32

	History   *HistoryState
	StepCount int

	// Reusable scratch buffers to keep per-step allocations minimal.
	diagH    []float32
	dxPred   []float32
	dxActual []float32
	// neDOws is this sim's private reusable NeDO inference scratch. It is
	// never shared with other sims and never stored on Weights.
	neDOws       CPUWorkspace
	contact      selfContactWorkspace
	clothContact clothContactScratch
}

// NewClothSim constructs a DeformableSim for a 2D ClothMesh.
// weights may be nil to use the built-in damped gradient descent fallback.
func NewClothSim(mesh *ClothMesh, mat SimMaterial, weights *Weights) (*DeformableSim, error) {
	if mesh == nil {
		return nil, fmt.Errorf("nedo: nil ClothMesh")
	}
	return newDeformableSim(mesh, nil, mat, weights)
}

// NewTetSim constructs a DeformableSim for a 3D TetMesh.
// weights may be nil to use the built-in damped gradient descent fallback.
func NewTetSim(mesh *TetMesh, mat SimMaterial, weights *Weights) (*DeformableSim, error) {
	if mesh == nil {
		return nil, fmt.Errorf("nedo: nil TetMesh")
	}
	return newDeformableSim(nil, mesh, mat, weights)
}

func newDeformableSim(cloth *ClothMesh, tet *TetMesh, mat SimMaterial, weights *Weights) (*DeformableSim, error) {
	if cloth == nil && tet == nil {
		return nil, fmt.Errorf("nedo: at least one of cloth or tet mesh is required")
	}
	if weights != nil {
		if err := weights.Validate(); err != nil {
			return nil, err
		}
	}
	if mat.Density <= 0 {
		mat.Density = 1.0
	}
	if mat.Thickness <= 0 {
		mat.Thickness = 1.0
	}
	if mat.DATRelaxation <= 0 || mat.DATRelaxation >= 1.0 {
		mat.DATRelaxation = 0.85
	}
	if mat.FrictionSmoothVel <= 0 {
		mat.FrictionSmoothVel = 0.01
	}

	var numVerts int
	var restPos []float32
	var pinned []bool
	var csrRowPtr, csrColIdx []uint32

	if cloth != nil {
		numVerts = cloth.NumVerts
		restPos = cloth.RestPositions
		pinned = cloth.Pinned
		csrRowPtr = cloth.CSRRowPtr
		csrColIdx = cloth.CSRColIdx
	} else {
		numVerts = tet.NumVerts
		restPos = tet.RestPositions
		pinned = tet.Pinned
		csrRowPtr = tet.CSRRowPtr
		csrColIdx = tet.CSRColIdx
	}

	cfg := DefaultConfig(CompactLatentDim)
	if weights != nil {
		cfg = weights.Config
	}
	hist, err := NewHistoryState(numVerts, cfg)
	if err != nil {
		return nil, err
	}

	masses := make([]float32, numVerts)
	invMasses := make([]float32, numVerts)
	for i := 0; i < numVerts; i++ {
		var geomMeasure float32
		if cloth != nil {
			geomMeasure += cloth.VertexAreas[i]
		}
		if tet != nil {
			geomMeasure += tet.VertexVolumes[i]
		}
		if geomMeasure <= 1e-9 {
			geomMeasure = 1e-4
		}
		m := mat.Density * geomMeasure
		masses[i] = m
		if !pinned[i] {
			invMasses[i] = 1.0 / m
		}
	}

	sim := &DeformableSim{
		Cloth:           cloth,
		Tet:             tet,
		Material:        mat,
		Weights:         weights,
		NumVerts:        numVerts,
		Positions:       append([]float32(nil), restPos...),
		Velocities:      make([]float32, 3*numVerts),
		PrevVelocities:  make([]float32, 3*numVerts),
		PrevPositions:   append([]float32(nil), restPos...),
		InertialTarget:  append([]float32(nil), restPos...),
		AnchorPositions: append([]float32(nil), restPos...),
		Normals:         make([]float32, 3*numVerts),
		Grad:            make([]float32, 3*numVerts),
		Masses:          masses,
		InvMasses:       invMasses,
		Pinned:          append([]bool(nil), pinned...),
		CSRRowPtr:       append([]uint32(nil), csrRowPtr...),
		CSRColIdx:       append([]uint32(nil), csrColIdx...),
		History:         hist,
		diagH:           make([]float32, numVerts),
		dxPred:          make([]float32, 3*numVerts),
		dxActual:        make([]float32, 3*numVerts),
	}
	if cloth != nil && cloth.NumHinges > 0 {
		sim.HingeState = make([]float32, cloth.NumHinges*4)
		for h := 0; h < cloth.NumHinges; h++ {
			a := cloth.RestDihedrals[h]
			sim.HingeState[h*4+0] = a
			sim.HingeState[h*4+2] = a
		}
	}
	sim.RecomputeNormals()
	return sim, nil
}

// SetWeights attaches or replaces the NeDO neural optimizer weights (nil reverts
// to the preconditioned damped GD fallback).
func (s *DeformableSim) SetWeights(w *Weights) error {
	if w != nil {
		if err := w.Validate(); err != nil {
			return err
		}
		if s.History == nil || s.History.KHis != w.Config.KHis {
			hist, err := NewHistoryState(s.NumVerts, w.Config)
			if err != nil {
				return err
			}
			s.History = hist
		}
	}
	s.Weights = w
	return nil
}

// SetPinned updates whether vertex idx is pinned (immobile) or free.
func (s *DeformableSim) SetPinned(idx int, pinned bool) {
	if idx < 0 || idx >= s.NumVerts {
		return
	}
	s.Pinned[idx] = pinned
	if pinned {
		s.InvMasses[idx] = 0
		s.Velocities[idx*3+0] = 0
		s.Velocities[idx*3+1] = 0
		s.Velocities[idx*3+2] = 0
	} else if s.Masses[idx] > 0 {
		s.InvMasses[idx] = 1.0 / s.Masses[idx]
	}
}

// Step advances the deformable simulation by dt seconds using Algorithm 1:
// substeps x (VBD inertial prediction -> iterations x [exact gradients -> NeDO/GD
// -> DAT planar truncation & anchor clamp -> history/scale update] -> plastic
// commit, velocity update, smooth unit normal recompute).
func (s *DeformableSim) Step(dt float32, substeps, iterations int, colliders []ColliderRecord) StepStats {
	return s.StepWithColliderMotion(dt, substeps, iterations, nil, colliders)
}

// StepWithColliderMotion applies paired sphere/capsule sweeps before the first
// substep, then holds the current poses for the rest of the step.
func (s *DeformableSim) StepWithColliderMotion(dt float32, substeps, iterations int, previous, colliders []ColliderRecord) StepStats {
	stats, _ := s.step(dt, substeps, iterations, previous, colliders, nil)
	return stats
}

// Predictor owns a fixed network and mesh topology. Predict reads the
// current gradient and history, writes the displacement into dst, and
// returns the new scale. The solver owns history and applies DAT afterward.
type Predictor interface {
	Check(w *Weights, rowPtr, colIdx []uint32) error
	Predict(dst, grad []float32, state *HistoryState) (float32, error)
}

// ElasticPredictor additionally offloads the membrane, bending and tet
// gradients. AddElasticGradients accumulates into the inertial gradient
// and updates pending hinge plasticity. No GD diagonal is needed because a
// failed prediction always stops an accelerated step.
type ElasticPredictor interface {
	Predictor
	AddElasticGradients(s *DeformableSim) error
}

// ContactFreePredictor can run a whole group of iterations after inertial
// prediction. It must produce the final residual, gradients, positions,
// anchors, hinge state and corrected history, including the DAT limit.
type ContactFreePredictor interface {
	ElasticPredictor
	SolveContactFree(s *DeformableSim, invH, invH2, gamma float32, iterations int) (float32, error)
}

// AnalyticalPredictor may handle a complete iteration group with external
// colliders. Returning handled=false with no error is permitted only before
// mutation. Any error aborts the step without replaying the iteration.
type AnalyticalPredictor interface {
	ElasticPredictor
	SolveAnalytical(s *DeformableSim, invH, invH2, gamma float32, iterations int, colliders []ColliderRecord) (residual float32, handled bool, err error)
}

// MeshContactPredictor may handle a complete iteration group with external
// colliders and self-contact. Returning handled=false with no error is
// permitted only before mutation, in which case the step proceeds with the
// ordinary host loop. Any error aborts the step without replaying the iteration.
type MeshContactPredictor interface {
	ElasticPredictor
	SolveMeshContacts(s *DeformableSim, invH, invH2, gamma float32, iterations int, colliders []ColliderRecord) (residual float32, handled bool, err error)
}

// StepWithPredictor executes the same physics as Step, using p for every
// learned update. A mismatched model or topology fails before the step.
// A prediction error stops the step immediately, possibly mid-iteration.
// Restore the last checkpoint before retrying such a step.
func (s *DeformableSim) StepWithPredictor(dt float32, substeps, iterations int, colliders []ColliderRecord, p Predictor) (StepStats, error) {
	if p == nil || s == nil || s.Weights == nil || s.History == nil {
		return StepStats{}, fmt.Errorf("nedo: accelerated step requires weights and a predictor")
	}
	if err := p.Check(s.Weights, s.CSRRowPtr, s.CSRColIdx); err != nil {
		return StepStats{}, err
	}
	return s.step(dt, substeps, iterations, nil, colliders, p)
}

func (s *DeformableSim) step(dt float32, substeps, iterations int, previous, colliders []ColliderRecord, p Predictor) (StepStats, error) {
	motion := PrepareContactMotion(previous, colliders)
	if dt <= 0 {
		dt = 1.0 / 60.0
	}
	if substeps <= 0 {
		substeps = 1
	}
	if iterations <= 0 {
		iterations = 4
	}
	h := dt / float32(substeps)
	invH := float32(1.0) / h
	invH2 := invH * invH
	gamma := clampF32(s.Material.DATRelaxation, 0.01, 0.999)
	n := s.NumVerts

	stats := StepStats{
		Substeps:   substeps,
		Iterations: iterations,
	}

	for sub := 0; sub < substeps; sub++ {
		copy(s.PrevPositions, s.Positions)
		copy(s.AnchorPositions, s.Positions)

		// Per NeDO Sec. 3.1.1: carry over history and step scale across timesteps,
		// clamping scale into a safe initial range so a converged quiet step cannot
		// strand the next timestep at scale_min (1e-8).
		isV4 := s.Weights != nil && (s.Weights.Config.CurvaturePrecond || s.Weights.Config.EdgeWeightAgg || s.Weights.Config.ResidualSkip)
		if s.History != nil {
			scaleMax := float32(1.0)
			if isV4 && s.Weights.Config.ScaleMax > 0 {
				_, scaleMax = s.Weights.Config.EffectiveScaleBounds()
			}
			s.History.Scale = clampF32(s.History.Scale, 1e-6, scaleMax)
		}

		// 1. VBD adaptive gravity inertial prediction:
		//    InertialTarget Y = X^t + h*v_damp + h^2*g (exact optimization target).
		//    Warm-start X^(0) recovers overlap with the current analytical
		//    colliders before applying the truncated adaptive prediction.
		s.inertialPredict(h, gamma, motion)
		motion.sweeps = nil

		// 2. K optimization iterations.
		hostIterations := iterations
		if !isV4 {
			if mp, ok := p.(MeshContactPredictor); ok && s.Material.EnableSelfContact && s.Cloth != nil && s.Cloth.NumTris > 1 {
				residual, handled, err := mp.SolveMeshContacts(s, invH, invH2, gamma, iterations, colliders)
				if err != nil {
					return stats, fmt.Errorf("nedo: substep %d: %w", sub, err)
				}
				if handled {
					stats.MaxResidual = residual
					hostIterations = 0
				}
			} else if ap, ok := p.(AnalyticalPredictor); ok && len(colliders) > 0 && !s.Material.EnableSelfContact {
				residual, handled, err := ap.SolveAnalytical(s, invH, invH2, gamma, iterations, colliders)
				if err != nil {
					return stats, fmt.Errorf("nedo: substep %d: %w", sub, err)
				}
				if handled {
					stats.MaxResidual = residual
					hostIterations = 0
				}
			} else if resident, ok := p.(ContactFreePredictor); ok && len(colliders) == 0 && !s.Material.EnableSelfContact {
				residual, err := resident.SolveContactFree(s, invH, invH2, gamma, iterations)
				if err != nil {
					return stats, fmt.Errorf("nedo: substep %d: %w", sub, err)
				}
				stats.MaxResidual = residual
				hostIterations = 0
			}
		}
		for iter := range hostIterations {
			clear(s.Grad)
			clear(s.diagH)

			// 2a. Inertial + aerodynamic wind gradient.
			s.evalGradInertialAndWind(invH, invH2)

			if elastic, ok := p.(ElasticPredictor); ok && !isV4 {
				if err := elastic.AddElasticGradients(s); err != nil {
					return stats, fmt.Errorf("nedo: substep %d iteration %d: %w", sub, iter, err)
				}
			} else {
				// 2b. 2D Stable Neo-Hookean triangle membrane gradient.
				if s.Cloth != nil {
					s.evalGradTriangleMembrane()
				}

				// 2c. Dihedral hinge bending + Eq. 16 elastoplastic return mapping.
				if s.Cloth != nil && s.Cloth.NumHinges > 0 && s.Material.BendingStiffness > 0 {
					s.evalGradHingeBendingPlastic()
				}

				// 2d. 3D Volumetric tetrahedral Stable Neo-Hookean gradient.
				if s.Tet != nil {
					s.evalGradTetraNeoHookean()
				}
			}

			// 2e. Tier 1 analytical collider cubic contact + smoothed Coulomb friction.
			if len(colliders) > 0 {
				s.evalGradAnalyticalContact(colliders)
			}

			// 2f. Tier 2 vertex-triangle self/mesh contact + separating planes.
			var meshPlanes [][]plane4
			if s.Material.EnableSelfContact && s.Cloth != nil && s.Cloth.NumTris > 1 {
				meshPlanes = s.evalGradMeshSelfContact()
			}

			// Zero gradient on pinned vertices & measure max residual.
			var iterMaxRes float32
			for i := 0; i < n; i++ {
				b := i * 3
				if s.InvMasses[i] <= 0 {
					s.Grad[b] = 0
					s.Grad[b+1] = 0
					s.Grad[b+2] = 0
					continue
				}
				r := float32(math.Sqrt(float64(s.Grad[b]*s.Grad[b] + s.Grad[b+1]*s.Grad[b+1] + s.Grad[b+2]*s.Grad[b+2])))
				if r > iterMaxRes {
					iterMaxRes = r
				}
			}
			stats.MaxResidual = iterMaxRes

			// 2g. Candidate displacement dxPred via NeDO (if weights provided) or
			//     curvature-preconditioned damped gradient descent fallback.
			if s.Weights != nil {
				if len(s.dxPred) != 3*n {
					s.dxPred = make([]float32, 3*n)
				}
				if s.History != nil {
					s.History.DiagH = s.diagH
				}
				if p != nil {
					scale, err := p.Predict(s.dxPred, s.Grad, s.History)
					if err != nil {
						return stats, fmt.Errorf("nedo: substep %d iteration %d: %w", sub, iter, err)
					}
					if !isFinitePositive(scale) {
						return stats, fmt.Errorf("nedo: predictor returned invalid scale %v", scale)
					}
					for _, d := range s.dxPred {
						if !(d >= -math.MaxFloat32 && d <= math.MaxFloat32) {
							return stats, fmt.Errorf("nedo: non-finite predictor displacement")
						}
					}
					s.History.Scale = scale
				} else if err := s.Weights.StepCPUInto(s.dxPred, &s.neDOws, s.History, s.Grad, s.CSRRowPtr, s.CSRColIdx); err != nil {
					s.fallbackGDStep()
				}
			} else {
				s.fallbackGDStep()
			}

			// 2h. DAT planar truncation against active analytical & mesh separating
			//     planes + anchor allowance ball clamp + pin preservation.
			maxAnchorDisp := s.applyDATAndUpdate(gamma, colliders, meshPlanes)

			// 2i. Update HistoryState with post-DAT actual displacement & scale correction Pi_s.
			if s.History != nil {
				_ = s.History.UpdateAfterTruncation(s.Grad, s.dxPred, s.dxActual)
			}

			// Refresh anchor positions if any vertex approached the DAT anchor allowance.
			if s.Material.QueryRadius > 0 && maxAnchorDisp >= 0.45*gamma*s.Material.QueryRadius {
				copy(s.AnchorPositions, s.Positions)
			}
		}

		s.projectClothSelfContact(s.Material.SelfContactRadius, colliders...)

		// 3. Commit elastoplastic hinge state for this substep.
		if s.Cloth != nil && len(s.HingeState) == s.Cloth.NumHinges*4 {
			for hIdx := 0; hIdx < s.Cloth.NumHinges; hIdx++ {
				sb := hIdx * 4
				s.HingeState[sb+0] = s.HingeState[sb+2]
				s.HingeState[sb+1] = s.HingeState[sb+3]
			}
		}

		// 4. Velocity update (X^{t+1} - X^t) / h and smooth unit vertex normals.
		copy(s.PrevVelocities, s.Velocities)
		for i := 0; i < n; i++ {
			b := i * 3
			if s.InvMasses[i] <= 0 {
				s.Velocities[b] = 0
				s.Velocities[b+1] = 0
				s.Velocities[b+2] = 0
				continue
			}
			s.Velocities[b+0] = (s.Positions[b+0] - s.PrevPositions[b+0]) * invH
			s.Velocities[b+1] = (s.Positions[b+1] - s.PrevPositions[b+1]) * invH
			s.Velocities[b+2] = (s.Positions[b+2] - s.PrevPositions[b+2]) * invH
		}
		s.RecomputeNormals()
		s.StepCount++

		// 5. Measure penetration diagnostics against active colliders.
		pen, hits := s.measurePenetration(colliders)
		if pen > stats.MaxPenetration {
			stats.MaxPenetration = pen
		}
		if hits > stats.Intersections {
			stats.Intersections = hits
		}
	}

	if s.History != nil {
		stats.FinalScale = s.History.Scale
	}
	return stats, nil
}

type plane4 struct {
	n   [3]float32
	off float32
}

func (s *DeformableSim) inertialPredict(h, gamma float32, motion ContactMotion) {
	dampScale := float32(math.Max(float64(1.0-s.Material.Damping*h), 0.0))
	g := s.Material.Gravity
	gLen := v3Len(g)
	h2 := h * h

	for i := 0; i < s.NumVerts; i++ {
		b := i * 3
		px, py, pz := s.Positions[b], s.Positions[b+1], s.Positions[b+2]
		if s.InvMasses[i] <= 0 {
			s.InertialTarget[b] = px
			s.InertialTarget[b+1] = py
			s.InertialTarget[b+2] = pz
			continue
		}
		vx, vy, vz := s.Velocities[b], s.Velocities[b+1], s.Velocities[b+2]
		vdx, vdy, vdz := vx*dampScale, vy*dampScale, vz*dampScale

		// Full-gravity inertial target Y = X^t + h*v_damp + h^2*g.
		s.InertialTarget[b+0] = px + h*vdx + h2*g[0]
		s.InertialTarget[b+1] = py + h*vdy + h2*g[1]
		s.InertialTarget[b+2] = pz + h*vdz + h2*g[2]

		// VBD adaptive gravity scaling for warm-start initial guess X^(0).
		sGrav := float32(1.0)
		if s.Material.UseAdaptiveGrav && s.StepCount > 0 && gLen > 1e-6 && h > 1e-6 {
			aEst := [3]float32{
				(vx - s.PrevVelocities[b+0]) / h,
				(vy - s.PrevVelocities[b+1]) / h,
				(vz - s.PrevVelocities[b+2]) / h,
			}
			aProj := v3Dot(aEst, g) / gLen
			sGrav = clampF32(aProj/gLen, 0, 1)
		}
		dxWarm := [3]float32{
			h*vdx + h2*sGrav*g[0],
			h*vdy + h2*sGrav*g[1],
			h*vdz + h2*sGrav*g[2],
		}
		carried := [3]float32{px, py, pz}
		start, anchor := motion.WarmStart(carried, dxWarm, gamma)
		copy(s.AnchorPositions[b:b+3], anchor[:])
		copy(s.Positions[b:b+3], start[:])
	}
}

func (s *DeformableSim) evalGradInertialAndWind(invH, invH2 float32) {
	drag := s.Material.DragCoeff
	lift := s.Material.LiftCoeff
	wind := s.Material.Wind
	hasWind := wind[0] != 0 || wind[1] != 0 || wind[2] != 0
	if hasWind && drag <= 0 && lift <= 0 {
		drag = 0.05
	}
	for i := 0; i < s.NumVerts; i++ {
		if s.InvMasses[i] <= 0 {
			continue
		}
		b := i * 3
		mInvH2 := s.Masses[i] * invH2
		s.diagH[i] += mInvH2

		x := [3]float32{s.Positions[b], s.Positions[b+1], s.Positions[b+2]}
		y := [3]float32{s.InertialTarget[b], s.InertialTarget[b+1], s.InertialTarget[b+2]}
		gx := mInvH2 * (x[0] - y[0])
		gy := mInvH2 * (x[1] - y[1])
		gz := mInvH2 * (x[2] - y[2])

		if drag > 0 || lift > 0 {
			xPrev := [3]float32{s.PrevPositions[b], s.PrevPositions[b+1], s.PrevPositions[b+2]}
			nrm := [3]float32{s.Normals[b], s.Normals[b+1], s.Normals[b+2]}
			vCurr := [3]float32{(x[0] - xPrev[0]) * invH, (x[1] - xPrev[1]) * invH, (x[2] - xPrev[2]) * invH}
			vRel := [3]float32{wind[0] - vCurr[0], wind[1] - vCurr[1], wind[2] - vCurr[2]}
			vnDot := v3Dot(vRel, nrm)
			vn := v3Scale(nrm, vnDot)
			vt := v3Sub(vRel, vn)
			gx -= drag*vn[0] + lift*vt[0]
			gy -= drag*vn[1] + lift*vt[1]
			gz -= drag*vn[2] + lift*vt[2]
		}
		s.Grad[b+0] += gx
		s.Grad[b+1] += gy
		s.Grad[b+2] += gz
	}
}

func (s *DeformableSim) evalGradTriangleMembrane() {
	c := s.Cloth
	mu := s.Material.Mu
	lam := s.Material.Lambda
	thick := s.Material.Thickness
	if mu == 0 && lam == 0 {
		return
	}
	for t := 0; t < c.NumTris; t++ {
		v0, v1, v2 := c.Triangles[t*3], c.Triangles[t*3+1], c.Triangles[t*3+2]
		x0 := v3At(s.Positions, int(v0))
		x1 := v3At(s.Positions, int(v1))
		x2 := v3At(s.Positions, int(v2))
		e1 := v3Sub(x1, x0)
		e2 := v3Sub(x2, x0)

		db := t * 4
		b00, b01, b10, b11 := c.DmInv[db], c.DmInv[db+1], c.DmInv[db+2], c.DmInv[db+3]
		f0 := v3Add(v3Scale(e1, b00), v3Scale(e2, b10))
		f1 := v3Add(v3Scale(e1, b01), v3Scale(e2, b11))

		cr := v3Cross(f0, f1)
		jVal := float32(math.Sqrt(float64(v3Dot(cr, cr)) + 1e-12))
		nHat := v3Scale(cr, 1.0/jVal)
		dPsiDJ := lam*(jVal-1.0) - mu
		p0 := v3Add(v3Scale(f0, mu), v3Scale(v3Cross(f1, nHat), dPsiDJ))
		p1 := v3Add(v3Scale(f1, mu), v3Scale(v3Cross(nHat, f0), dPsiDJ))

		vol := c.RestAreas[t] * thick
		g1 := v3Scale(v3Add(v3Scale(p0, b00), v3Scale(p1, b01)), vol)
		g2 := v3Scale(v3Add(v3Scale(p0, b10), v3Scale(p1, b11)), vol)
		g0 := v3Sub(v3Neg(g1), g2)

		addGrad3(s.Grad, int(v0), g0)
		addGrad3(s.Grad, int(v1), g1)
		addGrad3(s.Grad, int(v2), g2)

		// Local Hessian diagonal bound for stable preconditioned GD fallback.
		stiff := vol * (mu + lam)
		h1 := stiff * (b00*b00 + b01*b01)
		h2 := stiff * (b10*b10 + b11*b11)
		s00 := b00 + b10
		s01 := b01 + b11
		h0 := stiff * (s00*s00 + s01*s01)
		s.diagH[v0] += h0
		s.diagH[v1] += h1
		s.diagH[v2] += h2
	}
}

func (s *DeformableSim) evalGradHingeBendingPlastic() {
	c := s.Cloth
	kb := s.Material.BendingStiffness
	thetaY := s.Material.PlasticYieldAngle
	hard := s.Material.PlasticHardening
	if hard < 0 {
		hard = 0
	}

	for h := 0; h < c.NumHinges; h++ {
		hb := h * 4
		v0, v1, v2, v3 := c.HingeVerts[hb], c.HingeVerts[hb+1], c.HingeVerts[hb+2], c.HingeVerts[hb+3]
		x0 := v3At(s.Positions, int(v0))
		x1 := v3At(s.Positions, int(v1))
		x2 := v3At(s.Positions, int(v2))
		x3 := v3At(s.Positions, int(v3))

		e := v3Sub(x1, x0)
		e1 := v3Sub(x2, x0)
		e2 := v3Sub(x3, x0)
		eLen2 := v3Dot(e, e)
		n1 := v3Cross(e, e1)
		n2 := v3Cross(e2, e)
		n1Len2 := v3Dot(n1, n1)
		n2Len2 := v3Dot(n2, n2)
		if eLen2 <= 1e-10 || n1Len2 <= 1e-10 || n2Len2 <= 1e-10 {
			continue
		}
		eLen := float32(math.Sqrt(float64(eLen2)))
		n1Len := float32(math.Sqrt(float64(n1Len2)))
		n2Len := float32(math.Sqrt(float64(n2Len2)))
		eHat := v3Scale(e, 1.0/eLen)
		n1Hat := v3Scale(n1, 1.0/n1Len)
		n2Hat := v3Scale(n2, 1.0/n2Len)

		cosT := clampF32(v3Dot(n1Hat, n2Hat), -1.0, 1.0)
		sinT := v3Dot(v3Cross(n1Hat, n2Hat), eHat)
		theta := float32(math.Atan2(float64(sinT), float64(cosT)))

		// NeDO Eq. 16 elastoplastic return mapping.
		pOld := s.HingeState[hb+0]
		alphaOld := s.HingeState[hb+1]
		trial := theta - pOld
		pNew := pOld
		alphaNew := alphaOld
		if thetaY > 0 {
			absTrial := float32(math.Abs(float64(trial)))
			crit := thetaY + hard*alphaOld
			if absTrial > crit {
				dGamma := (absTrial - crit) / (1.0 + hard)
				dir := float32(1.0)
				if trial < 0 {
					dir = -1.0
				}
				pNew = pOld + dir*dGamma
				alphaNew = alphaOld + dGamma
			}
		}
		s.HingeState[hb+2] = pNew
		s.HingeState[hb+3] = alphaNew

		dTheta := theta - pNew
		kw := kb * c.HingeWeights[h]
		scale := kw * dTheta

		// Exact Bridson dihedral angle gradients matching Elio grad_hinge_bending_plastic.
		g2 := v3Scale(n1, -eLen/n1Len2)
		g3 := v3Scale(n2, -eLen/n2Len2)
		w1 := v3Dot(e1, e) / eLen2
		w2 := v3Dot(e2, e) / eLen2
		g1 := v3Sub(v3Scale(g2, -w1), v3Scale(g3, w2))
		g0 := v3Sub(v3Sub(v3Neg(g1), g2), g3)

		addGrad3(s.Grad, int(v0), v3Scale(g0, scale))
		addGrad3(s.Grad, int(v1), v3Scale(g1, scale))
		addGrad3(s.Grad, int(v2), v3Scale(g2, scale))
		addGrad3(s.Grad, int(v3), v3Scale(g3, scale))

		s.diagH[v0] += kw * v3Dot(g0, g0)
		s.diagH[v1] += kw * v3Dot(g1, g1)
		s.diagH[v2] += kw * v3Dot(g2, g2)
		s.diagH[v3] += kw * v3Dot(g3, g3)
	}
}

func (s *DeformableSim) evalGradTetraNeoHookean() {
	tm := s.Tet
	mu := s.Material.Mu
	lam := s.Material.Lambda
	if mu == 0 && lam == 0 {
		return
	}
	for t := 0; t < tm.NumTets; t++ {
		tb := t * 4
		v0, v1, v2, v3 := tm.Tets[tb], tm.Tets[tb+1], tm.Tets[tb+2], tm.Tets[tb+3]
		x0 := v3At(s.Positions, int(v0))
		x1 := v3At(s.Positions, int(v1))
		x2 := v3At(s.Positions, int(v2))
		x3 := v3At(s.Positions, int(v3))
		e1 := v3Sub(x1, x0)
		e2 := v3Sub(x2, x0)
		e3 := v3Sub(x3, x0)

		db := t * 9
		b00, b01, b02 := tm.DmInv[db+0], tm.DmInv[db+1], tm.DmInv[db+2]
		b10, b11, b12 := tm.DmInv[db+3], tm.DmInv[db+4], tm.DmInv[db+5]
		b20, b21, b22 := tm.DmInv[db+6], tm.DmInv[db+7], tm.DmInv[db+8]

		f0 := v3Add(v3Add(v3Scale(e1, b00), v3Scale(e2, b10)), v3Scale(e3, b20))
		f1 := v3Add(v3Add(v3Scale(e1, b01), v3Scale(e2, b11)), v3Scale(e3, b21))
		f2 := v3Add(v3Add(v3Scale(e1, b02), v3Scale(e2, b12)), v3Scale(e3, b22))

		c0 := v3Cross(f1, f2)
		c1 := v3Cross(f2, f0)
		c2 := v3Cross(f0, f1)
		jVal := v3Dot(f0, c0)
		dPsiDJ := lam*(jVal-1.0) - mu

		p0 := v3Add(v3Scale(f0, mu), v3Scale(c0, dPsiDJ))
		p1 := v3Add(v3Scale(f1, mu), v3Scale(c1, dPsiDJ))
		p2 := v3Add(v3Scale(f2, mu), v3Scale(c2, dPsiDJ))

		vol := tm.RestVolumes[t]
		g1 := v3Scale(v3Add(v3Add(v3Scale(p0, b00), v3Scale(p1, b01)), v3Scale(p2, b02)), vol)
		g2 := v3Scale(v3Add(v3Add(v3Scale(p0, b10), v3Scale(p1, b11)), v3Scale(p2, b12)), vol)
		g3 := v3Scale(v3Add(v3Add(v3Scale(p0, b20), v3Scale(p1, b21)), v3Scale(p2, b22)), vol)
		g0 := v3Sub(v3Sub(v3Neg(g1), g2), g3)

		addGrad3(s.Grad, int(v0), g0)
		addGrad3(s.Grad, int(v1), g1)
		addGrad3(s.Grad, int(v2), g2)
		addGrad3(s.Grad, int(v3), g3)

		stiff := vol * (mu + lam)
		s0 := b00 + b10 + b20
		s1 := b01 + b11 + b21
		s2 := b02 + b12 + b22
		s.diagH[v0] += stiff * (s0*s0 + s1*s1 + s2*s2)
		s.diagH[v1] += stiff * (b00*b00 + b01*b01 + b02*b02)
		s.diagH[v2] += stiff * (b10*b10 + b11*b11 + b12*b12)
		s.diagH[v3] += stiff * (b20*b20 + b21*b21 + b22*b22)
	}
}

func (s *DeformableSim) evalGradAnalyticalContact(colliders []ColliderRecord) {
	eps := s.Material.FrictionSmoothVel
	if eps < 1e-8 {
		eps = 1e-8
	}
	for i := 0; i < s.NumVerts; i++ {
		if s.InvMasses[i] <= 0 {
			continue
		}
		x := v3At(s.Positions, i)
		xPrev := v3At(s.PrevPositions, i)
		dxStep := v3Sub(x, xPrev)

		for _, col := range colliders {
			kc := col.C[0]
			if kc <= 0 || col.C[3] < -0.5 {
				continue
			}
			muF := col.C[1]
			rc := col.C[2]
			if rc <= 0 {
				rc = s.Material.ContactRadius
			}
			dist, nrm := evalAnalyticalSDF(col, x)
			if dist < rc {
				gap := rc - dist
				normalMag := 3.0 * kc * gap * gap
				addGrad3(s.Grad, i, v3Scale(nrm, -normalMag))
				s.diagH[i] += 6.0 * kc * gap

				if muF > 0 {
					uTan := v3Sub(dxStep, v3Scale(nrm, v3Dot(dxStep, nrm)))
					slip := v3Len(uTan)
					var fScale float32
					if slip < eps {
						fScale = (2.0 - slip/eps) / eps
					} else {
						fScale = 1.0 / slip
					}
					addGrad3(s.Grad, i, v3Scale(uTan, muF*normalMag*fScale))
					s.diagH[i] += muF * normalMag * fScale
				}
			}
		}
	}
}

func (s *DeformableSim) evalGradMeshSelfContact() [][]plane4 {
	c := s.Cloth
	rc := s.Material.ContactRadius
	rq := s.Material.QueryRadius
	if rq < rc {
		rq = rc
	}
	kc := s.Material.ContactStiffness
	if kc <= 0 || rq <= 0 {
		return nil
	}
	muF := s.Material.Friction
	eps := s.Material.FrictionSmoothVel
	if eps < 1e-8 {
		eps = 1e-8
	}

	w := &s.contact
	w.rebuild(c, s.Positions, rq)
	planes := w.planes
	for v := 0; v < s.NumVerts; v++ {
		xv := v3At(s.Positions, v)
		for _, t := range w.candidates(v) {
			if !w.bounds[t].contains(xv) {
				continue
			}
			t0, t1, t2 := int(c.Triangles[t*3]), int(c.Triangles[t*3+1]), int(c.Triangles[t*3+2])
			if v == t0 || v == t1 || v == t2 {
				continue
			}
			a := v3At(s.Positions, t0)
			b := v3At(s.Positions, t1)
			d := v3At(s.Positions, t2)
			q, wa, wb, wc := closestPointTriangle(xv, a, b, d)
			rVec := v3Sub(xv, q)
			dist := v3Len(rVec)
			if dist >= rq {
				continue
			}
			var nrm [3]float32
			if dist > 1e-8 {
				nrm = v3Scale(rVec, 1.0/dist)
			} else {
				fn := v3Cross(v3Sub(b, a), v3Sub(d, a))
				nrm = v3Norm(fn)
				if v3Len(nrm) == 0 {
					nrm = [3]float32{0, 1, 0}
				}
			}

			if dist < rc {
				gap := rc - dist
				normalMag := 3.0 * kc * gap * gap
				weights := [4]float32{1.0, -wa, -wb, -wc}
				verts := [4]int{v, t0, t1, t2}
				for slot := 0; slot < 4; slot++ {
					addGrad3(s.Grad, verts[slot], v3Scale(nrm, -normalMag*weights[slot]))
					s.diagH[verts[slot]] += 6.0 * kc * gap * weights[slot] * weights[slot]
				}
				if muF > 0 {
					dx0 := v3Sub(xv, v3At(s.PrevPositions, v))
					dx1 := v3Sub(a, v3At(s.PrevPositions, t0))
					dx2 := v3Sub(b, v3At(s.PrevPositions, t1))
					dx3 := v3Sub(d, v3At(s.PrevPositions, t2))
					dxRel := v3Add(v3Add(v3Scale(dx0, weights[0]), v3Scale(dx1, weights[1])), v3Add(v3Scale(dx2, weights[2]), v3Scale(dx3, weights[3])))
					uTan := v3Sub(dxRel, v3Scale(nrm, v3Dot(dxRel, nrm)))
					slip := v3Len(uTan)
					var fScale float32
					if slip < eps {
						fScale = (2.0 - slip/eps) / eps
					} else {
						fScale = 1.0 / slip
					}
					for slot := 0; slot < 4; slot++ {
						addGrad3(s.Grad, verts[slot], v3Scale(uTan, muF*normalMag*fScale*weights[slot]))
					}
				}
			}

			// Divide midpoint separating plane for DAT.
			if dist > 1e-8 {
				mid := v3Scale(v3Add(xv, q), 0.5)
				offA := v3Dot(nrm, mid)
				negN := v3Neg(nrm)
				offB := -offA
				planes[v] = append(planes[v], plane4{n: nrm, off: offA})
				planes[t0] = append(planes[t0], plane4{n: negN, off: offB})
				planes[t1] = append(planes[t1], plane4{n: negN, off: offB})
				planes[t2] = append(planes[t2], plane4{n: negN, off: offB})
			}
		}
	}
	return planes
}

func (s *DeformableSim) fallbackGDStep() {
	explicitStep := s.Material.GDStepSize
	const omega float32 = 0.65
	for i := 0; i < s.NumVerts; i++ {
		b := i * 3
		if s.InvMasses[i] <= 0 {
			s.dxPred[b] = 0
			s.dxPred[b+1] = 0
			s.dxPred[b+2] = 0
			continue
		}
		var step float32
		if explicitStep > 0 {
			step = explicitStep
		} else {
			hDiag := s.diagH[i]
			if hDiag < 1e-6 {
				hDiag = 1e-6
			}
			step = omega / hDiag
		}
		s.dxPred[b+0] = -step * s.Grad[b+0]
		s.dxPred[b+1] = -step * s.Grad[b+1]
		s.dxPred[b+2] = -step * s.Grad[b+2]
	}
}

// The contact-free path stays scalar. Only collisions and a breached
// anchor allowance need the full geometric calculation.
func (s *DeformableSim) applyDATAndUpdate(gamma float32, colliders []ColliderRecord, meshPlanes [][]plane4) float32 {
	n := s.NumVerts
	pos, pred, actual := s.Positions[:3*n], s.dxPred[:3*n], s.dxActual[:3*n]
	anchor := s.AnchorPositions[:3*n]
	rq := s.Material.QueryRadius
	rAllow := 0.5 * gamma * rq
	rAllow2 := rAllow * rAllow
	var maxDisp2 float32
	for i, inv := range s.InvMasses[:n] {
		b := 3 * i
		if inv <= 0 {
			pred[b], pred[b+1], pred[b+2] = 0, 0, 0
			actual[b], actual[b+1], actual[b+2] = 0, 0, 0
			continue
		}
		x0, x1, x2 := pos[b], pos[b+1], pos[b+2]
		dx0, dx1, dx2 := pred[b], pred[b+1], pred[b+2]
		alpha := float32(1)
		if len(colliders) != 0 || meshPlanes != nil {
			x, dxCand := [3]float32{x0, x1, x2}, [3]float32{dx0, dx1, dx2}
			// 1. Analytical collider supporting hyperplane DAT truncation.
			for _, col := range colliders {
				if col.C[0] <= 0 || col.C[3] < -0.5 {
					continue
				}
				alpha = min(alpha, col.TruncationFraction(x, dxCand, gamma))
			}

			// 2. Mesh-mesh Tier 2 separating plane DAT truncation.
			if meshPlanes != nil && len(meshPlanes[i]) > 0 {
				for _, pl := range meshPlanes[i] {
					if v3Dot(pl.n, pl.n) <= 1e-12 {
						continue
					}
					vn := v3Dot(pl.n, dxCand)
					if vn < -1e-10 {
						d0 := v3Dot(pl.n, x) - pl.off
						if d0 <= 0 {
							alpha = 0
						} else {
							aPlane := (gamma * d0) / (-vn)
							if aPlane < alpha {
								alpha = aPlane
							}
						}
					}
				}
			}
		}
		if rq > 0 {
			a0, a1, a2 := x0-anchor[b], x1-anchor[b+1], x2-anchor[b+2]
			c0, c1, c2 := a0+dx0*alpha, a1+dx1*alpha, a2+dx2*alpha
			if c0*c0+c1*c1+c2*c2 > rAllow2 {
				alpha = datAnchorLimit(alpha, [3]float32{a0, a1, a2}, [3]float32{dx0, dx1, dx2}, rAllow2)
			}
		}
		alpha = clampF32(alpha, 0, 1)
		dx0, dx1, dx2 = dx0*alpha, dx1*alpha, dx2*alpha
		x0, x1, x2 = x0+dx0, x1+dx1, x2+dx2
		actual[b], actual[b+1], actual[b+2] = dx0, dx1, dx2
		pos[b], pos[b+1], pos[b+2] = x0, x1, x2
		if rq > 0 {
			e0, e1, e2 := x0-anchor[b], x1-anchor[b+1], x2-anchor[b+2]
			if disp2 := e0*e0 + e1*e1 + e2*e2; disp2 > maxDisp2 {
				maxDisp2 = disp2
			}
		}
	}
	// Taking the root after the maximum preserves the rounded result.
	return float32(math.Sqrt(float64(maxDisp2)))
}

// Limit ||dA + alpha*dxCand|| to the allowance ball. From outside the
// ball, permit only motion towards its closest point along the step.
func datAnchorLimit(alpha float32, dA, dxCand [3]float32, rAllow2 float32) float32 {
	qa := v3Dot(dxCand, dxCand)
	if qa > 1e-12 {
		qb := v3Dot(dA, dxCand)
		qc := v3Dot(dA, dA) - rAllow2
		if qc <= 0 {
			disc := float32(math.Max(float64(qb*qb-qa*qc), 0))
			tBall := (-qb + float32(math.Sqrt(float64(disc)))) / qa
			if tBall < 0 {
				tBall = 0
			}
			if tBall < alpha {
				alpha = tBall
			}
		} else if qb < 0 {
			tIn := -qb / qa
			if tIn < 0 {
				tIn = 0
			}
			if tIn < alpha {
				alpha = tIn
			}
		} else {
			alpha = 0
		}
	}
	return alpha
}

// RecomputeNormals updates s.Normals with area-weighted unit smooth vertex normals.
func (s *DeformableSim) RecomputeNormals() {
	clear(s.Normals)
	var tris []uint32
	if s.Cloth != nil {
		tris = s.Cloth.Triangles
	} else if s.Tet != nil {
		tris = s.Tet.SurfaceTriangles
	}
	triCount := len(tris) / 3
	for t := 0; t < triCount; t++ {
		i0, i1, i2 := int(tris[t*3]), int(tris[t*3+1]), int(tris[t*3+2])
		x0 := v3At(s.Positions, i0)
		x1 := v3At(s.Positions, i1)
		x2 := v3At(s.Positions, i2)
		fn := v3Cross(v3Sub(x1, x0), v3Sub(x2, x0))
		addGrad3(s.Normals, i0, fn)
		addGrad3(s.Normals, i1, fn)
		addGrad3(s.Normals, i2, fn)
	}
	for i := 0; i < s.NumVerts; i++ {
		b := i * 3
		n := [3]float32{s.Normals[b], s.Normals[b+1], s.Normals[b+2]}
		l := v3Len(n)
		if l > 1e-8 {
			inv := 1.0 / l
			s.Normals[b] = n[0] * inv
			s.Normals[b+1] = n[1] * inv
			s.Normals[b+2] = n[2] * inv
		} else {
			s.Normals[b] = 0
			s.Normals[b+1] = 1
			s.Normals[b+2] = 0
		}
	}
}

// ElasticEnergy returns the total internal elastic potential energy (2D membrane
// + dihedral hinge bending relative to current plastic angle + 3D tet SNH).
func (s *DeformableSim) ElasticEnergy() float32 {
	var total float64
	if s.Cloth != nil {
		c := s.Cloth
		mu := float64(s.Material.Mu)
		lam := float64(s.Material.Lambda)
		thick := float64(s.Material.Thickness)
		for t := 0; t < c.NumTris; t++ {
			x0 := v3dAt(s.Positions, int(c.Triangles[t*3]))
			x1 := v3dAt(s.Positions, int(c.Triangles[t*3+1]))
			x2 := v3dAt(s.Positions, int(c.Triangles[t*3+2]))
			e1, e2 := v3dSub(x1, x0), v3dSub(x2, x0)
			db := t * 4
			b00, b01, b10, b11 := float64(c.DmInv[db]), float64(c.DmInv[db+1]), float64(c.DmInv[db+2]), float64(c.DmInv[db+3])
			f0 := [3]float64{b00*e1[0] + b10*e2[0], b00*e1[1] + b10*e2[1], b00*e1[2] + b10*e2[2]}
			f1 := [3]float64{b01*e1[0] + b11*e2[0], b01*e1[1] + b11*e2[1], b01*e1[2] + b11*e2[2]}
			ic := v3dDot(f0, f0) + v3dDot(f1, f1)
			cr := v3dCross(f0, f1)
			j := math.Sqrt(v3dDot(cr, cr) + 1e-12)
			psi := 0.5*mu*(ic-2.0) - mu*(j-1.0) + 0.5*lam*(j-1.0)*(j-1.0)
			total += float64(c.RestAreas[t]) * thick * psi
		}
		if s.Material.BendingStiffness > 0 && c.NumHinges > 0 {
			kb := float64(s.Material.BendingStiffness)
			for h := 0; h < c.NumHinges; h++ {
				hb := h * 4
				x0 := v3dAt(s.Positions, int(c.HingeVerts[hb]))
				x1 := v3dAt(s.Positions, int(c.HingeVerts[hb+1]))
				x2 := v3dAt(s.Positions, int(c.HingeVerts[hb+2]))
				x3 := v3dAt(s.Positions, int(c.HingeVerts[hb+3]))
				theta := dihedralAngle64(x0, x1, x2, x3)
				dt := theta - float64(s.HingeState[hb+0])
				total += 0.5 * kb * float64(c.HingeWeights[h]) * dt * dt
			}
		}
	}
	if s.Tet != nil {
		tm := s.Tet
		mu := float64(s.Material.Mu)
		lam := float64(s.Material.Lambda)
		for t := 0; t < tm.NumTets; t++ {
			tb := t * 4
			x0 := v3dAt(s.Positions, int(tm.Tets[tb]))
			x1 := v3dAt(s.Positions, int(tm.Tets[tb+1]))
			x2 := v3dAt(s.Positions, int(tm.Tets[tb+2]))
			x3 := v3dAt(s.Positions, int(tm.Tets[tb+3]))
			e1, e2, e3 := v3dSub(x1, x0), v3dSub(x2, x0), v3dSub(x3, x0)
			db := t * 9
			col := func(c int) [3]float64 {
				b0 := float64(tm.DmInv[db+0*3+c])
				b1 := float64(tm.DmInv[db+1*3+c])
				b2 := float64(tm.DmInv[db+2*3+c])
				return [3]float64{
					b0*e1[0] + b1*e2[0] + b2*e3[0],
					b0*e1[1] + b1*e2[1] + b2*e3[1],
					b0*e1[2] + b1*e2[2] + b2*e3[2],
				}
			}
			f0, f1, f2 := col(0), col(1), col(2)
			ic := v3dDot(f0, f0) + v3dDot(f1, f1) + v3dDot(f2, f2)
			j := v3dDot(f0, v3dCross(f1, f2))
			psi := 0.5*mu*(ic-3.0) - mu*(j-1.0) + 0.5*lam*(j-1.0)*(j-1.0)
			total += float64(tm.RestVolumes[t]) * psi
		}
	}
	return float32(total)
}

// HingeAngles returns the current dihedral angle (radians) of every interior hinge.
func (s *DeformableSim) HingeAngles() []float32 {
	if s.Cloth == nil || s.Cloth.NumHinges == 0 {
		return nil
	}
	out := make([]float32, s.Cloth.NumHinges)
	for h := 0; h < s.Cloth.NumHinges; h++ {
		hb := h * 4
		x0 := v3dAt(s.Positions, int(s.Cloth.HingeVerts[hb]))
		x1 := v3dAt(s.Positions, int(s.Cloth.HingeVerts[hb+1]))
		x2 := v3dAt(s.Positions, int(s.Cloth.HingeVerts[hb+2]))
		x3 := v3dAt(s.Positions, int(s.Cloth.HingeVerts[hb+3]))
		out[h] = float32(dihedralAngle64(x0, x1, x2, x3))
	}
	return out
}

// HingePlasticAngles returns the committed permanent plastic rest angle p_n (radians)
// of every interior hinge.
func (s *DeformableSim) HingePlasticAngles() []float32 {
	if s.Cloth == nil || s.Cloth.NumHinges == 0 {
		return nil
	}
	out := make([]float32, s.Cloth.NumHinges)
	for h := 0; h < s.Cloth.NumHinges; h++ {
		out[h] = s.HingeState[h*4+0]
	}
	return out
}

func (s *DeformableSim) measurePenetration(colliders []ColliderRecord) (maxPen float32, hits int) {
	if len(colliders) == 0 {
		return 0, 0
	}
	for i := 0; i < s.NumVerts; i++ {
		x := v3At(s.Positions, i)
		penetrated := false
		for _, col := range colliders {
			if col.C[0] <= 0 || col.C[3] < -0.5 {
				continue
			}
			d, _ := evalAnalyticalSDF(col, x)
			if d < 0 {
				pen := -d
				if pen > maxPen {
					maxPen = pen
				}
				penetrated = true
			}
		}
		if penetrated {
			hits++
		}
	}
	return maxPen, hits
}

// TruncationFraction returns how much of a proposed displacement the collider's
// supporting plane permits. The relaxation is in (0, 1]. It leaves a margin
// for exterior vertices and blocks inward motion from inside the collider.
func (col ColliderRecord) TruncationFraction(position, displacement [3]float32, relaxation float32) float32 {
	distance, normal := evalAnalyticalSDF(col, position)
	inward := -v3Dot(normal, displacement)
	if !(inward > 1e-10) {
		return 1
	}
	return min(1, relaxation*max(distance, 0)/inward)
}

// evalAnalyticalSDF evaluates the signed distance and outward unit normal for
// any analytical ColliderRecord (exact match to Elio grad_analytical_contact).
func evalAnalyticalSDF(col ColliderRecord, x [3]float32) (dist float32, nrm [3]float32) {
	dist = 1e6
	nrm = [3]float32{0, 1, 0}
	switch col.Kind() {
	case ColliderPlane:
		nRaw := [3]float32{col.A[0], col.A[1], col.A[2]}
		nLen := v3Len(nRaw)
		if nLen > 1e-8 {
			nrm = v3Scale(nRaw, 1.0/nLen)
			dist = v3Dot(nrm, x) - col.B[0]
		}
	case ColliderSphere:
		diff := [3]float32{x[0] - col.A[0], x[1] - col.A[1], x[2] - col.A[2]}
		dLen := v3Len(diff)
		if dLen > 1e-8 {
			nrm = v3Scale(diff, 1.0/dLen)
			dist = dLen - col.B[3]
		} else {
			nrm = [3]float32{0, 1, 0}
			dist = -col.B[3]
		}
	case ColliderCapsule:
		p0 := [3]float32{col.A[0], col.A[1], col.A[2]}
		p1 := [3]float32{col.B[0], col.B[1], col.B[2]}
		ab := v3Sub(p1, p0)
		ab2 := v3Dot(ab, ab)
		var tSeg float32
		if ab2 > 1e-12 {
			tSeg = clampF32(v3Dot(v3Sub(x, p0), ab)/ab2, 0, 1)
		}
		closest := v3Add(p0, v3Scale(ab, tSeg))
		diff := v3Sub(x, closest)
		dLen := v3Len(diff)
		if dLen > 1e-8 {
			nrm = v3Scale(diff, 1.0/dLen)
			dist = dLen - col.B[3]
		} else {
			nrm = [3]float32{0, 1, 0}
			dist = -col.B[3]
		}
	case ColliderBox:
		rel := [3]float32{x[0] - col.A[0], x[1] - col.A[1], x[2] - col.A[2]}
		qx := float32(math.Abs(float64(rel[0]))) - col.B[0]
		qy := float32(math.Abs(float64(rel[1]))) - col.B[1]
		qz := float32(math.Abs(float64(rel[2]))) - col.B[2]
		ox, oy, oz := maxF32(qx, 0), maxF32(qy, 0), maxF32(qz, 0)
		outLen := float32(math.Sqrt(float64(ox*ox + oy*oy + oz*oz)))
		sx, sy, sz := signF32(rel[0]), signF32(rel[1]), signF32(rel[2])
		if outLen > 1e-8 {
			dist = outLen - col.B[3]
			nrm = [3]float32{sx * ox / outLen, sy * oy / outLen, sz * oz / outLen}
		} else {
			bestQ := qx
			bx, by, bz := sx, float32(0), float32(0)
			if qy > bestQ {
				bestQ = qy
				bx, by, bz = 0, sy, 0
			}
			if qz > bestQ {
				bestQ = qz
				bx, by, bz = 0, 0, sz
			}
			dist = bestQ - col.B[3]
			nrm = [3]float32{bx, by, bz}
		}
	}
	return dist, nrm
}

// closestPointTriangle computes the closest point q on triangle (a, b, c) to p
// and its barycentric weights (wa, wb, wc), matching Ericson / Elio grad_mesh_contact.
func closestPointTriangle(p, a, b, c [3]float32) (q [3]float32, wa, wb, wc float32) {
	ab := v3Sub(b, a)
	ac := v3Sub(c, a)
	ap := v3Sub(p, a)
	d1 := v3Dot(ab, ap)
	d2 := v3Dot(ac, ap)
	if d1 <= 0 && d2 <= 0 {
		return a, 1, 0, 0
	}
	bp := v3Sub(p, b)
	d3 := v3Dot(ab, bp)
	d4 := v3Dot(ac, bp)
	if d3 >= 0 && d4 <= d3 {
		return b, 0, 1, 0
	}
	vc := d1*d4 - d3*d2
	if vc <= 0 && d1 >= 0 && d3 <= 0 {
		v := d1 / maxF32(d1-d3, 1e-12)
		wa, wb = 1-v, v
		return v3Add(v3Scale(a, wa), v3Scale(b, wb)), wa, wb, 0
	}
	cp := v3Sub(p, c)
	d5 := v3Dot(ab, cp)
	d6 := v3Dot(ac, cp)
	if d6 >= 0 && d5 <= d6 {
		return c, 0, 0, 1
	}
	vb := d5*d2 - d1*d6
	if vb <= 0 && d2 >= 0 && d6 <= 0 {
		w := d2 / maxF32(d2-d6, 1e-12)
		wa, wc = 1-w, w
		return v3Add(v3Scale(a, wa), v3Scale(c, wc)), wa, 0, wc
	}
	va := d3*d6 - d5*d4
	if va <= 0 && (d4-d3) >= 0 && (d5-d6) >= 0 {
		w := (d4 - d3) / maxF32((d4-d3)+(d5-d6), 1e-12)
		wb, wc = 1-w, w
		return v3Add(v3Scale(b, wb), v3Scale(c, wc)), 0, wb, wc
	}
	denom := 1.0 / maxF32(va+vb+vc, 1e-12)
	wb = vb * denom
	wc = vc * denom
	wa = 1.0 - wb - wc
	q = v3Add(v3Add(v3Scale(a, wa), v3Scale(b, wb)), v3Scale(c, wc))
	return q, wa, wb, wc
}

// --- Geometry & math helpers ---

func addUndirectedEdge(adj []map[uint32]struct{}, a, b uint32) {
	if a == b {
		return
	}
	adj[a][b] = struct{}{}
	adj[b][a] = struct{}{}
}

func buildCSRFromAdj(adj []map[uint32]struct{}) (rowPtr, colIdx []uint32) {
	n := len(adj)
	rowPtr = make([]uint32, n+1)
	total := 0
	for i := 0; i < n; i++ {
		total += len(adj[i])
		rowPtr[i+1] = uint32(total)
	}
	colIdx = make([]uint32, 0, total)
	scratch := make([]uint32, 0, 16)
	for i := 0; i < n; i++ {
		scratch = scratch[:0]
		for nb := range adj[i] {
			scratch = append(scratch, nb)
		}
		sort.Slice(scratch, func(a, b int) bool { return scratch[a] < scratch[b] })
		colIdx = append(colIdx, scratch...)
	}
	return rowPtr, colIdx
}

func v3At(buf []float32, i int) [3]float32 {
	b := i * 3
	return [3]float32{buf[b], buf[b+1], buf[b+2]}
}

func addGrad3(dst []float32, i int, v [3]float32) {
	b := i * 3
	dst[b+0] += v[0]
	dst[b+1] += v[1]
	dst[b+2] += v[2]
}

func v3Add(a, b [3]float32) [3]float32 { return [3]float32{a[0] + b[0], a[1] + b[1], a[2] + b[2]} }
func v3Sub(a, b [3]float32) [3]float32 { return [3]float32{a[0] - b[0], a[1] - b[1], a[2] - b[2]} }
func v3Neg(a [3]float32) [3]float32    { return [3]float32{-a[0], -a[1], -a[2]} }
func v3Scale(a [3]float32, s float32) [3]float32 {
	return [3]float32{a[0] * s, a[1] * s, a[2] * s}
}
func v3Dot(a, b [3]float32) float32 { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] }
func v3Len(a [3]float32) float32    { return float32(math.Sqrt(float64(v3Dot(a, a)))) }
func v3Norm(a [3]float32) [3]float32 {
	l := v3Len(a)
	if l <= 1e-12 {
		return [3]float32{}
	}
	return v3Scale(a, 1.0/l)
}
func v3Cross(a, b [3]float32) [3]float32 {
	return [3]float32{
		a[1]*b[2] - a[2]*b[1],
		a[2]*b[0] - a[0]*b[2],
		a[0]*b[1] - a[1]*b[0],
	}
}

func v3dAt(buf []float32, i int) [3]float64 {
	b := i * 3
	return [3]float64{float64(buf[b]), float64(buf[b+1]), float64(buf[b+2])}
}
func v3dSub(a, b [3]float64) [3]float64 { return [3]float64{a[0] - b[0], a[1] - b[1], a[2] - b[2]} }
func v3dDot(a, b [3]float64) float64    { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] }
func v3dLen(a [3]float64) float64       { return math.Sqrt(v3dDot(a, a)) }
func v3dScale(a [3]float64, s float64) [3]float64 {
	return [3]float64{a[0] * s, a[1] * s, a[2] * s}
}
func v3dCross(a, b [3]float64) [3]float64 {
	return [3]float64{
		a[1]*b[2] - a[2]*b[1],
		a[2]*b[0] - a[0]*b[2],
		a[0]*b[1] - a[1]*b[0],
	}
}

func dihedralAngle64(x0, x1, x2, x3 [3]float64) float64 {
	e := v3dSub(x1, x0)
	eLen := v3dLen(e)
	n1 := v3dCross(e, v3dSub(x2, x0))
	n2 := v3dCross(v3dSub(x3, x0), e)
	n1Len, n2Len := v3dLen(n1), v3dLen(n2)
	if eLen <= 1e-12 || n1Len <= 1e-12 || n2Len <= 1e-12 {
		return 0
	}
	eHat := v3dScale(e, 1.0/eLen)
	n1Hat := v3dScale(n1, 1.0/n1Len)
	n2Hat := v3dScale(n2, 1.0/n2Len)
	c := math.Max(-1.0, math.Min(1.0, v3dDot(n1Hat, n2Hat)))
	s := v3dDot(v3dCross(n1Hat, n2Hat), eHat)
	return math.Atan2(s, c)
}

func maxF32(a, b float32) float32 {
	if a > b {
		return a
	}
	return b
}
func signF32(x float32) float32 {
	if x < 0 {
		return -1
	}
	return 1
}
func min3(a, b, c float32) float32 {
	m := a
	if b < m {
		m = b
	}
	if c < m {
		m = c
	}
	return m
}
func max3(a, b, c float32) float32 {
	m := a
	if b > m {
		m = b
	}
	if c > m {
		m = c
	}
	return m
}
