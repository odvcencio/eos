// Package nedotrain trains NeDO v1 weights in pure Go.
//
// It is a port of scripts/colab/train_nedo.py. The network math runs in
// float32 on the Eos SIMD kernels (backend.DotF32, backend.MatVecF32); the
// cloth physics runs in float64. The training loss is the one-step surrogate
// <dG/dX(X + dX), dX(theta)>, so the trainer needs the analytic energy gradient
// and a hand-written backward pass for the network, and no autograd.
package nedotrain

import (
	"fmt"
	"math"
	"sort"
)

// Pin modes for the fixed vertices of a Mesh.
const (
	PinWorld  = "world"  // fixed vertices stay at their rest position
	PinCollar = "collar" // fixed vertices follow the character's collar frame
	PinWaist  = "waist"  // fixed vertices follow the character's pelvis frame
	PinNone   = "none"
)

// Mesh is a triangular cloth mesh with the rest-state data the incremental
// potential needs. Vector fields are flat: vertex i owns [3i, 3i+3).
type Mesh struct {
	Name string
	N    int       // vertex count
	Rest []float64 // [3N] rest positions
	Tris []int32   // [3T] triangle vertex indices

	// Rest shape inverse B_m = [[Bm00, Bm01], [0, Bm11]] per triangle.
	Bm00, Bm01, Bm11 []float64
	TriArea          []float64 // [T] rest areas
	VertexArea       []float64 // [N] one third of the adjacent triangle areas

	Hinges      []int32   // [4E] interior hinges (v0, v1, v2, v3) sharing edge v0-v1
	HingeWeight []float64 // [E] 3 * l_e^2 / (A1 + A2), capped at 1e3
	HingeRest   []float64 // [E] rest dihedral angles

	RowPtr, ColIdx []uint32 // sorted undirected 1-ring CSR graph

	Fixed          []bool // [N] pinned vertices
	HasFixed       bool
	PinMode        string
	PinLocalOffset []float64 // [3N] rest position minus the pin origin
}

// BuildCSR builds the sorted, deduplicated, undirected 1-ring graph of a
// simplicial mesh. simplices holds k vertex indices per simplex (3 for
// triangles, 4 for tetrahedra).
func BuildCSR(n int, simplices []int32, k int) (rowPtr, colIdx []uint32) {
	adj := make([]map[int32]struct{}, n)
	for s := 0; s+k <= len(simplices); s += k {
		for a := 0; a < k; a++ {
			va := simplices[s+a]
			for b := a + 1; b < k; b++ {
				vb := simplices[s+b]
				if va == vb {
					continue
				}
				if adj[va] == nil {
					adj[va] = make(map[int32]struct{})
				}
				if adj[vb] == nil {
					adj[vb] = make(map[int32]struct{})
				}
				adj[va][vb] = struct{}{}
				adj[vb][va] = struct{}{}
			}
		}
	}
	rowPtr = make([]uint32, n+1)
	for i := 0; i < n; i++ {
		nbrs := make([]int, 0, len(adj[i]))
		for v := range adj[i] {
			nbrs = append(nbrs, int(v))
		}
		sort.Ints(nbrs)
		for _, v := range nbrs {
			colIdx = append(colIdx, uint32(v))
		}
		rowPtr[i+1] = uint32(len(colIdx))
	}
	return rowPtr, colIdx
}

// extractInteriorHinges returns (v0, v1, v2, v3) for every edge shared by
// exactly two triangles, in the order the edges first appear.
func extractInteriorHinges(tris []int32) []int32 {
	type entry struct{ u, v, opp int32 }
	type key struct{ a, b int32 }
	edges := make(map[key][]entry)
	var order []key
	for t := 0; t+3 <= len(tris); t += 3 {
		a, b, c := tris[t], tris[t+1], tris[t+2]
		for _, e := range [3]entry{{a, b, c}, {b, c, a}, {c, a, b}} {
			k := key{e.u, e.v}
			if e.u > e.v {
				k = key{e.v, e.u}
			}
			if _, ok := edges[k]; !ok {
				order = append(order, k)
			}
			edges[k] = append(edges[k], e)
		}
	}
	var hinges []int32
	for _, k := range order {
		es := edges[k]
		if len(es) != 2 {
			continue
		}
		hinges = append(hinges, es[0].u, es[0].v, es[0].opp, es[1].opp)
	}
	return hinges
}

// dihedral returns the signed dihedral angle in [-pi, pi] of hinge
// (x0, x1, x2, x3), where triangles (x0, x1, x2) and (x1, x0, x3) share edge
// x0-x1. The angle is 0 for a flat hinge.
func dihedral(x0, x1, x2, x3 [3]float64) float64 {
	const eps = 1e-8
	e := sub3(x1, x0)
	eLen := math.Sqrt(dot3(e, e) + eps*eps)
	eHat := scale3(e, 1/eLen)
	n1 := cross3(e, sub3(x2, x0))
	n2 := cross3(sub3(x3, x0), e)
	n1Hat := scale3(n1, 1/math.Sqrt(dot3(n1, n1)+eps*eps))
	n2Hat := scale3(n2, 1/math.Sqrt(dot3(n2, n2)+eps*eps))
	sinT := dot3(cross3(n1Hat, n2Hat), eHat)
	cosT := dot3(n1Hat, n2Hat)
	if sinT*sinT+cosT*cosT < 1e-12 {
		cosT = 1
	}
	return math.Atan2(sinT, cosT)
}

// DihedralAngles returns the dihedral angle of every hinge at positions x.
func DihedralAngles(x []float64, hinges []int32) []float64 {
	out := make([]float64, len(hinges)/4)
	for e := range out {
		out[e] = dihedral(vec3(x, hinges[4*e]), vec3(x, hinges[4*e+1]), vec3(x, hinges[4*e+2]), vec3(x, hinges[4*e+3]))
	}
	return out
}

// NewMesh precomputes rest shape inverses, areas, hinges, and the 1-ring graph
// of a triangle mesh. With flatRestBend the rest dihedral angles are zero;
// otherwise they are measured on the rest positions.
func NewMesh(name string, rest []float64, tris []int32, fixed []bool, pinMode string, pinOrigin [3]float64, flatRestBend bool) (*Mesh, error) {
	if len(rest) == 0 || len(rest)%3 != 0 {
		return nil, fmt.Errorf("nedotrain: rest length %d must be a positive multiple of 3", len(rest))
	}
	n := len(rest) / 3
	if len(tris) == 0 || len(tris)%3 != 0 {
		return nil, fmt.Errorf("nedotrain: tris length %d must be a positive multiple of 3", len(tris))
	}
	if len(fixed) != n {
		return nil, fmt.Errorf("nedotrain: fixed length %d != vertex count %d", len(fixed), n)
	}
	for i, v := range tris {
		if v < 0 || int(v) >= n {
			return nil, fmt.Errorf("nedotrain: tris[%d] = %d out of range [0, %d)", i, v, n)
		}
	}
	t := len(tris) / 3
	m := &Mesh{
		Name:           name,
		N:              n,
		Rest:           append([]float64(nil), rest...),
		Tris:           append([]int32(nil), tris...),
		Bm00:           make([]float64, t),
		Bm01:           make([]float64, t),
		Bm11:           make([]float64, t),
		TriArea:        make([]float64, t),
		VertexArea:     make([]float64, n),
		Fixed:          append([]bool(nil), fixed...),
		PinMode:        pinMode,
		PinLocalOffset: make([]float64, 3*n),
	}
	for k := 0; k < t; k++ {
		x0 := vec3(rest, tris[3*k])
		e1 := sub3(vec3(rest, tris[3*k+1]), x0)
		e2 := sub3(vec3(rest, tris[3*k+2]), x0)
		l1 := math.Max(math.Sqrt(dot3(e1, e1)), 1e-8)
		u1 := scale3(e1, 1/l1)
		cn := cross3(u1, e2)
		nHat := scale3(cn, 1/math.Max(math.Sqrt(dot3(cn, cn)), 1e-8))
		u2 := cross3(nHat, u1)
		dm00 := dot3(e1, u1)
		dm01 := dot3(e2, u1)
		dm11 := math.Max(dot3(e2, u2), 1e-8)
		inv00 := 1 / math.Max(dm00, 1e-8)
		inv11 := 1 / dm11
		m.Bm00[k] = inv00
		m.Bm01[k] = -dm01 * inv00 * inv11
		m.Bm11[k] = inv11
		area := math.Max(0.5*math.Abs(dm00*dm11), 1e-10)
		m.TriArea[k] = area
		for c := 0; c < 3; c++ {
			m.VertexArea[tris[3*k+c]] += area / 3
		}
	}
	for i := range m.VertexArea {
		m.VertexArea[i] = math.Max(m.VertexArea[i], 1e-8)
	}

	m.Hinges = extractInteriorHinges(tris)
	e := len(m.Hinges) / 4
	m.HingeWeight = make([]float64, e)
	m.HingeRest = make([]float64, e)
	for k := 0; k < e; k++ {
		x0 := vec3(rest, m.Hinges[4*k])
		x1 := vec3(rest, m.Hinges[4*k+1])
		x2 := vec3(rest, m.Hinges[4*k+2])
		x3 := vec3(rest, m.Hinges[4*k+3])
		he := sub3(x1, x0)
		c1 := cross3(he, sub3(x2, x0))
		c2 := cross3(sub3(x3, x0), he)
		a1 := 0.5 * math.Sqrt(dot3(c1, c1))
		a2 := 0.5 * math.Sqrt(dot3(c2, c2))
		m.HingeWeight[k] = math.Min(3*dot3(he, he)/math.Max(a1+a2, 1e-8), 1e3)
		if !flatRestBend {
			m.HingeRest[k] = dihedral(x0, x1, x2, x3)
		}
	}

	m.RowPtr, m.ColIdx = BuildCSR(n, tris, 3)
	for i := 0; i < n; i++ {
		if fixed[i] {
			m.HasFixed = true
		}
		for c := 0; c < 3; c++ {
			m.PinLocalOffset[3*i+c] = rest[3*i+c] - pinOrigin[c]
		}
	}
	return m, nil
}

func vec3(x []float64, i int32) [3]float64 {
	b := 3 * int(i)
	return [3]float64{x[b], x[b+1], x[b+2]}
}

func add3(a, b [3]float64) [3]float64 { return [3]float64{a[0] + b[0], a[1] + b[1], a[2] + b[2]} }
func sub3(a, b [3]float64) [3]float64 { return [3]float64{a[0] - b[0], a[1] - b[1], a[2] - b[2]} }
func scale3(a [3]float64, s float64) [3]float64 {
	return [3]float64{a[0] * s, a[1] * s, a[2] * s}
}
func dot3(a, b [3]float64) float64 { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] }
func cross3(a, b [3]float64) [3]float64 {
	return [3]float64{a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]}
}

func addTo(g []float64, i int32, v [3]float64) {
	b := 3 * int(i)
	g[b] += v[0]
	g[b+1] += v[1]
	g[b+2] += v[2]
}

// TriangulateGrid triangulates a (nu, nv) quad grid whose vertex (iu, iv) has
// index iv*nu + iu. With wrapU the grid closes in the u direction. With
// irregular each quad's diagonal is chosen at random (rng must not be nil);
// otherwise the diagonals alternate in a checkerboard.
func TriangulateGrid(nu, nv int, wrapU bool, rng *RNG, irregular bool) []int32 {
	uCells := nu - 1
	if wrapU {
		uCells = nu
	}
	tris := make([]int32, 0, 6*uCells*(nv-1))
	for iv := 0; iv < nv-1; iv++ {
		for iu := 0; iu < uCells; iu++ {
			iuNext := iu + 1
			if wrapU {
				iuNext = (iu + 1) % nu
			}
			v00 := int32(iv*nu + iu)
			v10 := int32(iv*nu + iuNext)
			v01 := int32((iv+1)*nu + iu)
			v11 := int32((iv+1)*nu + iuNext)
			flip := (iu+iv)%2 == 1
			if irregular {
				flip = rng.Bool()
			}
			if flip {
				tris = append(tris, v00, v10, v11, v00, v11, v01)
			} else {
				tris = append(tris, v00, v10, v01, v10, v11, v01)
			}
		}
	}
	return tris
}
