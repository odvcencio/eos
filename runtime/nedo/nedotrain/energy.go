package nedotrain

import (
	"fmt"
	"math"
	"sort"
)

// Material holds the cloth and contact parameters of the incremental potential.
type Material struct {
	Rho   float64 // areal density [kg/m^2]
	Mu    float64 // shear Lame parameter [N/m]
	Lam   float64 // bulk Lame parameter [N/m]
	KB    float64 // dihedral bending stiffness [N*m]
	MuF   float64 // Coulomb friction coefficient
	KC    float64 // cubic contact penalty stiffness
	RC    float64 // contact thickness [m]
	EpsV  float64 // friction mollifier velocity threshold [m/s]
	KSelf float64 // self-contact cubic stiffness
	RSelf float64 // self-contact thickness [m]
}

// DefaultMaterial returns the default parameters of the Python MaterialParams.
func DefaultMaterial() Material {
	return Material{Rho: 0.5, Mu: 15, Lam: 30, KB: 1e-4, MuF: 0.5, KC: 2e5, RC: 0.008, EpsV: 0.01, KSelf: 5e4, RSelf: 0.006}
}

// Contact holds the collider, lagged friction, and self-contact data that stay
// fixed during the solver iterations of one timestep.
type Contact struct {
	CapA, CapB []float64 // [3M] capsule segment ends at t+1
	CapR       []float64 // [M] capsule radii
	FloorY     float64   // ground plane height

	FricV      []int32   // [C] vertices with an active lagged contact
	FricNormal []float64 // [3C] unit contact normals
	FricN      []float64 // [C] lagged normal force 3 * k_c * delta^2
	FricRef    []float64 // [3C] reference position; relative slip is x - FricRef

	SelfPairs []int32 // [2S] candidate self-contact vertex pairs
}

// capsuleDistance returns the signed distance from p to the capsule (a, b, r),
// the unit normal pointing from the capsule axis to p, and the closest axis point.
func capsuleDistance(p, a, b [3]float64, r float64) (d float64, normal, q [3]float64) {
	ab := sub3(b, a)
	t := dot3(sub3(p, a), ab) / (dot3(ab, ab) + 1e-12)
	t = math.Min(math.Max(t, 0), 1)
	q = add3(a, scale3(ab, t))
	diff := sub3(p, q)
	dist := math.Sqrt(dot3(diff, diff) + 1e-12)
	return dist - r, scale3(diff, 1/dist), q
}

// BuildContact precomputes the lagged friction contacts of a timestep and,
// with selfContact, a bounded sample of self-contact candidate pairs. xPrev is
// the state at t, xInit the initial iterate at t+1. rng is used only for the
// self-contact sample and may be nil when selfContact is false.
func BuildContact(xPrev, xInit []float64, capAPrev, capBPrev, capANext, capBNext, capR []float64, floorY float64, mat Material, mesh *Mesh, selfContact bool, rng *RNG) *Contact {
	const maxSelfPairs = 256
	ctx := &Contact{CapA: capANext, CapB: capBNext, CapR: capR, FloorY: floorY}
	n := len(xInit) / 3
	m := len(capR)

	// 1. Body capsule contacts at xInit against the next capsules. The collider
	// motion is the closest axis point on the next capsule minus the closest
	// axis point on the previous capsule (measured from xPrev).
	for i := 0; i < n; i++ {
		pInit := vec3(xInit, int32(i))
		pPrev := vec3(xPrev, int32(i))
		for c := 0; c < m; c++ {
			aN, bN := vec3(capANext, int32(c)), vec3(capBNext, int32(c))
			d, normal, qNext := capsuleDistance(pInit, aN, bN, capR[c])
			delta := mat.RC - d
			if delta <= 0 {
				continue
			}
			aP, bP := vec3(capAPrev, int32(c)), vec3(capBPrev, int32(c))
			_, _, qPrev := capsuleDistance(pPrev, aP, bP, capR[c])
			ref := add3(pPrev, sub3(qNext, qPrev))
			ctx.FricV = append(ctx.FricV, int32(i))
			ctx.FricNormal = append(ctx.FricNormal, normal[0], normal[1], normal[2])
			ctx.FricN = append(ctx.FricN, 3*mat.KC*delta*delta)
			ctx.FricRef = append(ctx.FricRef, ref[0], ref[1], ref[2])
		}
	}

	// 2. Ground plane contacts (y = floorY).
	for i := 0; i < n; i++ {
		delta := mat.RC - (xInit[3*i+1] - floorY)
		if delta <= 0 {
			continue
		}
		ctx.FricV = append(ctx.FricV, int32(i))
		ctx.FricNormal = append(ctx.FricNormal, 0, 1, 0)
		ctx.FricN = append(ctx.FricN, 3*mat.KC*delta*delta)
		ctx.FricRef = append(ctx.FricRef, xPrev[3*i], xPrev[3*i+1], xPrev[3*i+2])
	}

	// 3. Optional self-contact broadphase: non-adjacent vertices closer than
	// 2 * r_self, on a sample of at most 384 vertices.
	if selfContact && n >= 16 && rng != nil {
		sub := make([]int, n)
		for i := range sub {
			sub[i] = i
		}
		if n > 384 {
			sub = rng.Perm(n)[:384]
		}
		thresh := 2 * mat.RSelf
		var pairs []int32
		for a := 0; a < len(sub); a++ {
			pa := vec3(xInit, int32(sub[a]))
			for b := a + 1; b < len(sub); b++ {
				diff := sub3(pa, vec3(xInit, int32(sub[b])))
				if math.Sqrt(dot3(diff, diff)) >= thresh {
					continue
				}
				gi, gj := sub[a], sub[b]
				if mesh != nil && isNeighbor(mesh, gi, gj) {
					continue
				}
				pairs = append(pairs, int32(gi), int32(gj))
			}
		}
		if count := len(pairs) / 2; count > maxSelfPairs {
			keep := rng.Perm(count)[:maxSelfPairs]
			picked := make([]int32, 0, 2*maxSelfPairs)
			for _, k := range keep {
				picked = append(picked, pairs[2*k], pairs[2*k+1])
			}
			pairs = picked
		}
		ctx.SelfPairs = pairs
	}
	return ctx
}

func isNeighbor(mesh *Mesh, i, j int) bool {
	row := mesh.ColIdx[mesh.RowPtr[i]:mesh.RowPtr[i+1]]
	k := sort.Search(len(row), func(k int) bool { return row[k] >= uint32(j) })
	return k < len(row) && row[k] == uint32(j)
}

// ClothEnergyGrad returns the incremental potential
//
//	G(X) = E_inertia + E_membrane + E_bend + E_contact + E_friction
//
// of a triangular cloth mesh at positions x, and writes dG/dX into grad when
// grad is not nil. Gradient entries of fixed vertices are zero. ctx may be nil
// (no colliders, no floor, no friction). It mirrors cloth_energy_and_grad in
// scripts/colab/train_nedo.py.
func ClothEnergyGrad(grad, x, yTarget, masses []float64, mesh *Mesh, mat Material, h float64, ctx *Contact) float64 {
	const eps = 1e-8
	n := mesh.N
	g := grad
	if g != nil {
		clear(g)
	}
	invH2 := 1 / (h * h)

	// 1. Inertia: (1 / 2h^2) * sum_i m_i |x_i - y_i|^2.
	var total float64
	for i := 0; i < n; i++ {
		var sq float64
		for c := 0; c < 3; c++ {
			d := x[3*i+c] - yTarget[3*i+c]
			sq += d * d
			if g != nil {
				g[3*i+c] = invH2 * masses[i] * d
			}
		}
		total += 0.5 * invH2 * masses[i] * sq
	}

	// 2. Stable Neo-Hookean triangle membrane (without the log term):
	// Psi = (mu/2)(I2 - 2) - mu (J - 1) + (lam/2)(J - 1)^2.
	for k := 0; k < len(mesh.Tris)/3; k++ {
		t0, t1, t2 := mesh.Tris[3*k], mesh.Tris[3*k+1], mesh.Tris[3*k+2]
		x0 := vec3(x, t0)
		ds0 := sub3(vec3(x, t1), x0)
		ds1 := sub3(vec3(x, t2), x0)
		b00, b01, b11 := mesh.Bm00[k], mesh.Bm01[k], mesh.Bm11[k]
		f1 := scale3(ds0, b00)
		f2 := add3(scale3(ds0, b01), scale3(ds1, b11))
		i2 := dot3(f1, f1) + dot3(f2, f2)
		cf := cross3(f1, f2)
		j := math.Sqrt(dot3(cf, cf) + 1e-12)
		jm1 := j - 1
		area := mesh.TriArea[k]
		total += area * (0.5*mat.Mu*(i2-2) - mat.Mu*jm1 + 0.5*mat.Lam*jm1*jm1)
		if g == nil {
			continue
		}
		dcf := scale3(cf, (-mat.Mu+mat.Lam*jm1)*area/j)
		wMu := mat.Mu * area
		p1 := add3(scale3(f1, wMu), cross3(f2, dcf))
		p2 := add3(scale3(f2, wMu), cross3(dcf, f1))
		gds0 := add3(scale3(p1, b00), scale3(p2, b01))
		gds1 := scale3(p2, b11)
		addTo(g, t1, gds0)
		addTo(g, t2, gds1)
		addTo(g, t0, scale3(add3(gds0, gds1), -1))
	}

	// 3. Dihedral hinge bending: k_b * w * (theta - theta_rest)^2.
	if mat.KB > 0 {
		for k := 0; k < len(mesh.Hinges)/4; k++ {
			h0, h1, h2, h3 := mesh.Hinges[4*k], mesh.Hinges[4*k+1], mesh.Hinges[4*k+2], mesh.Hinges[4*k+3]
			x0, x1, x2, x3 := vec3(x, h0), vec3(x, h1), vec3(x, h2), vec3(x, h3)
			e := sub3(x1, x0)
			eLen := math.Sqrt(dot3(e, e) + eps*eps)
			eHat := scale3(e, 1/eLen)
			n1 := cross3(e, sub3(x2, x0))
			n2 := cross3(sub3(x3, x0), e)
			n1Sq := dot3(n1, n1) + eps*eps
			n2Sq := dot3(n2, n2) + eps*eps
			n1Hat := scale3(n1, 1/math.Sqrt(n1Sq))
			n2Hat := scale3(n2, 1/math.Sqrt(n2Sq))
			sinT := dot3(cross3(n1Hat, n2Hat), eHat)
			cosT := dot3(n1Hat, n2Hat)
			if sinT*sinT+cosT*cosT < 1e-12 {
				cosT = 1
			}
			dTheta := math.Atan2(sinT, cosT) - mesh.HingeRest[k]
			w := mesh.HingeWeight[k]
			total += mat.KB * w * dTheta * dTheta
			if g == nil {
				continue
			}
			coeff := 2 * mat.KB * w * dTheta
			g2 := scale3(n1, -eLen/n1Sq)
			g3 := scale3(n2, -eLen/n2Sq)
			a01 := dot3(sub3(x1, x2), e) / (eLen * n1Sq)
			a02 := dot3(sub3(x1, x3), e) / (eLen * n2Sq)
			g0 := add3(scale3(n1, a01), scale3(n2, a02))
			g1 := scale3(add3(add3(g0, g2), g3), -1)
			addTo(g, h0, scale3(g0, coeff))
			addTo(g, h1, scale3(g1, coeff))
			addTo(g, h2, scale3(g2, coeff))
			addTo(g, h3, scale3(g3, coeff))
		}
	}

	// 4. Cubic contact penalties and smoothed Coulomb friction.
	if ctx != nil {
		// 4a. Body capsules: k_c * max(r_c - d, 0)^3.
		if m := len(ctx.CapR); m > 0 {
			for i := 0; i < n; i++ {
				p := vec3(x, int32(i))
				for c := 0; c < m; c++ {
					d, normal, _ := capsuleDistance(p, vec3(ctx.CapA, int32(c)), vec3(ctx.CapB, int32(c)), ctx.CapR[c])
					pen := mat.RC - d
					if pen <= 0 {
						continue
					}
					total += mat.KC * pen * pen * pen
					if g != nil {
						addTo(g, int32(i), scale3(normal, -3*mat.KC*pen*pen))
					}
				}
			}
		}

		// 4b. Ground plane.
		for i := 0; i < n; i++ {
			pen := mat.RC - (x[3*i+1] - ctx.FloorY)
			if pen <= 0 {
				continue
			}
			total += mat.KC * pen * pen * pen
			if g != nil {
				g[3*i+1] -= 3 * mat.KC * pen * pen
			}
		}

		// 4c. Self-contact pairs.
		for k := 0; k < len(ctx.SelfPairs)/2; k++ {
			pi, pj := ctx.SelfPairs[2*k], ctx.SelfPairs[2*k+1]
			diff := sub3(vec3(x, pi), vec3(x, pj))
			d := math.Sqrt(dot3(diff, diff) + 1e-12)
			pen := mat.RSelf - d
			if pen <= 0 {
				continue
			}
			total += mat.KSelf * pen * pen * pen
			if g != nil {
				gs := scale3(diff, -3*mat.KSelf*pen*pen/d)
				addTo(g, pi, gs)
				addTo(g, pj, scale3(gs, -1))
			}
		}

		// 4d. Smoothed Coulomb friction: mu_f * N * psi(|u_tangent|).
		if mat.MuF > 0 {
			epsU := math.Max(mat.EpsV*h, 1e-7)
			for k, vi := range ctx.FricV {
				nrm := vec3(ctx.FricNormal, int32(k))
				rel := sub3(vec3(x, vi), vec3(ctx.FricRef, int32(k)))
				uTan := sub3(rel, scale3(nrm, dot3(rel, nrm)))
				uSq := dot3(uTan, uTan)
				uNorm := math.Sqrt(uSq + 1e-20)
				var psi, slope float64
				if uNorm < epsU {
					psi = uSq/epsU - uSq*uNorm/(3*epsU*epsU)
					slope = 2/epsU - uNorm/(epsU*epsU)
				} else {
					psi = uNorm - epsU/3
					slope = 1 / uNorm
				}
				total += mat.MuF * ctx.FricN[k] * psi
				if g != nil {
					addTo(g, vi, scale3(uTan, mat.MuF*ctx.FricN[k]*slope))
				}
			}
		}
	}

	if g != nil && mesh.HasFixed {
		for i := 0; i < n; i++ {
			if mesh.Fixed[i] {
				g[3*i], g[3*i+1], g[3*i+2] = 0, 0, 0
			}
		}
	}
	return total
}

// Returns analytical curvature diagonal bounds.
func ComputeDiagH(x []float64, mesh *Mesh, mat Material, masses []float64, h float64, ctx *Contact, dst []float32) []float32 {
	if mesh == nil {
		n := len(x) / 3
		dst = grow(dst, n)
		invH2 := 0.0
		if h > 0 {
			invH2 = 1 / (h * h)
		}
		for i := 0; i < n; i++ {
			v := 1e-6
			if i < len(masses) {
				v = math.Max(masses[i]*invH2, 1e-6)
			}
			dst[i] = float32(v)
		}
		return dst
	}
	n := mesh.N
	if cap(dst) >= n {
		dst = dst[:n]
	} else {
		dst = make([]float32, n)
	}
	invH2 := 0.0
	if h > 0 {
		invH2 = 1 / (h * h)
	}
	for i := 0; i < n; i++ {
		if i < len(masses) {
			dst[i] = float32(masses[i] * invH2)
		} else {
			dst[i] = 0
		}
	}
	if mat.Mu != 0 || mat.Lam != 0 {
		stiffFactor := mat.Mu + mat.Lam
		for k := 0; k < len(mesh.Tris)/3; k++ {
			t0, t1, t2 := int(mesh.Tris[3*k]), int(mesh.Tris[3*k+1]), int(mesh.Tris[3*k+2])
			area := 0.0
			if k < len(mesh.TriArea) {
				area = mesh.TriArea[k]
			}
			stiff := area * stiffFactor
			var b00, b01, b11 float64
			if k < len(mesh.Bm00) {
				b00 = mesh.Bm00[k]
			}
			if k < len(mesh.Bm01) {
				b01 = mesh.Bm01[k]
			}
			if k < len(mesh.Bm11) {
				b11 = mesh.Bm11[k]
			}
			dst[t1] += float32(stiff * (b00*b00 + b01*b01))
			dst[t2] += float32(stiff * (b11 * b11))
			s0 := b00
			s1 := b01 + b11
			dst[t0] += float32(stiff * (s0*s0 + s1*s1))
		}
	}
	if mat.KB > 0 {
		const eps = 1e-8
		for k := 0; k < len(mesh.Hinges)/4; k++ {
			h0, h1, h2, h3 := mesh.Hinges[4*k], mesh.Hinges[4*k+1], mesh.Hinges[4*k+2], mesh.Hinges[4*k+3]
			x0, x1, x2, x3 := vec3(x, h0), vec3(x, h1), vec3(x, h2), vec3(x, h3)
			e := sub3(x1, x0)
			eLen := math.Sqrt(dot3(e, e) + eps*eps)
			n1 := cross3(e, sub3(x2, x0))
			n2 := cross3(sub3(x3, x0), e)
			n1Sq := dot3(n1, n1) + eps*eps
			n2Sq := dot3(n2, n2) + eps*eps
			g2 := scale3(n1, -eLen/n1Sq)
			g3 := scale3(n2, -eLen/n2Sq)
			a01 := dot3(sub3(x1, x2), e) / (eLen * n1Sq)
			a02 := dot3(sub3(x1, x3), e) / (eLen * n2Sq)
			g0 := add3(scale3(n1, a01), scale3(n2, a02))
			g1 := scale3(add3(add3(g0, g2), g3), -1)
			kw := 0.0
			if k < len(mesh.HingeWeight) {
				kw = mat.KB * mesh.HingeWeight[k]
			}
			dst[h0] += float32(kw * dot3(g0, g0))
			dst[h1] += float32(kw * dot3(g1, g1))
			dst[h2] += float32(kw * dot3(g2, g2))
			dst[h3] += float32(kw * dot3(g3, g3))
		}
	}
	if ctx != nil {
		if mat.KC > 0 {
			for i := 0; i < n && 3*i+2 < len(x); i++ {
				p := vec3(x, int32(i))
				for c := 0; c < len(ctx.CapR); c++ {
					d, _, _ := capsuleDistance(p, vec3(ctx.CapA, int32(c)), vec3(ctx.CapB, int32(c)), ctx.CapR[c])
					if gap := mat.RC - d; gap > 0 {
						dst[i] += float32(6 * mat.KC * gap)
					}
				}
				if pen := mat.RC - (x[3*i+1] - ctx.FloorY); pen > 0 {
					dst[i] += float32(6 * mat.KC * pen)
				}
			}
			if mat.MuF > 0 {
				epsU := math.Max(mat.EpsV*h, 1e-7)
				for k, vi := range ctx.FricV {
					if int(vi) < 0 || int(vi) >= n || k >= len(ctx.FricN) {
						continue
					}
					nrm := vec3(ctx.FricNormal, int32(k))
					rel := sub3(vec3(x, vi), vec3(ctx.FricRef, int32(k)))
					uTan := sub3(rel, scale3(nrm, dot3(rel, nrm)))
					uNorm := math.Sqrt(dot3(uTan, uTan) + 1e-20)
					var slope float64
					if uNorm < epsU {
						slope = 2/epsU - uNorm/(epsU*epsU)
					} else {
						slope = 1 / uNorm
					}
					if slope > 0 && isFinite(slope) {
						dst[vi] += float32(mat.MuF * ctx.FricN[k] * slope)
					}
				}
			}
		}
		if mat.KSelf > 0 {
			for k := 0; k < len(ctx.SelfPairs)/2; k++ {
				pi, pj := ctx.SelfPairs[2*k], ctx.SelfPairs[2*k+1]
				if int(pi) < 0 || int(pi) >= n || int(pj) < 0 || int(pj) >= n {
					continue
				}
				diff := sub3(vec3(x, pi), vec3(x, pj))
				d := math.Sqrt(dot3(diff, diff) + 1e-12)
				if pen := mat.RSelf - d; pen > 0 {
					b := float32(6 * mat.KSelf * pen)
					dst[pi] += b
					dst[pj] += b
				}
			}
		}
	}
	for i := 0; i < n; i++ {
		if mesh.HasFixed && i < len(mesh.Fixed) && mesh.Fixed[i] {
			dst[i] = 1.0
			continue
		}
		v := float64(dst[i])
		if math.IsNaN(v) || v < 1e-6 {
			dst[i] = 1e-6
		} else if math.IsInf(v, 1) {
			dst[i] = float32(math.MaxFloat32)
		}
	}
	return dst
}

// Returns tet curvature diagonal bounds.
func ComputeTetDiagH(x []float64, m *TetMesh, mu, lam, h float64, fixed []bool, dst []float32) []float32 {
	if m == nil {
		return dst
	}
	n := m.N
	if cap(dst) >= n {
		dst = dst[:n]
	} else {
		dst = make([]float32, n)
	}
	invH2 := 0.0
	if h > 0 {
		invH2 = 1 / (h * h)
	}
	for i := 0; i < n; i++ {
		if i < len(m.Mass) {
			dst[i] = float32(m.Mass[i] * invH2)
		} else {
			dst[i] = 0
		}
	}
	if mu != 0 || lam != 0 {
		for k := 0; k < len(m.Tets)/4; k++ {
			v0, v1, v2, v3 := int(m.Tets[4*k]), int(m.Tets[4*k+1]), int(m.Tets[4*k+2]), int(m.Tets[4*k+3])
			vol := 0.0
			if k < len(m.Vol) {
				vol = m.Vol[k]
			}
			stiff := vol * (mu + lam)
			var b [9]float64
			if 9*k+9 <= len(m.BmInv) {
				copy(b[:], m.BmInv[9*k:9*k+9])
			}
			dst[v1] += float32(stiff * (b[0]*b[0] + b[1]*b[1] + b[2]*b[2]))
			dst[v2] += float32(stiff * (b[3]*b[3] + b[4]*b[4] + b[5]*b[5]))
			dst[v3] += float32(stiff * (b[6]*b[6] + b[7]*b[7] + b[8]*b[8]))
			s0 := b[0] + b[3] + b[6]
			s1 := b[1] + b[4] + b[7]
			s2 := b[2] + b[5] + b[8]
			dst[v0] += float32(stiff * (s0*s0 + s1*s1 + s2*s2))
		}
	}
	for i := 0; i < n; i++ {
		if i < len(fixed) && fixed[i] {
			dst[i] = 1.0
			continue
		}
		v := float64(dst[i])
		if math.IsNaN(v) || v < 1e-6 {
			dst[i] = 1e-6
		} else if math.IsInf(v, 1) {
			dst[i] = float32(math.MaxFloat32)
		}
	}
	return dst
}

func instanceDiagH(inst *SimInstance, x []float64, dst []float32) []float32 {
	if inst == nil {
		return dst
	}
	if inst.Tet != nil {
		var fixed []bool
		if inst.Mesh != nil {
			fixed = inst.Mesh.Fixed
		}
		return ComputeTetDiagH(x, inst.Tet, inst.TetMu, inst.TetLam, inst.H, fixed, dst)
	}
	return ComputeDiagH(x, inst.Mesh, inst.Mat, inst.Masses, inst.H, inst.Ctx, dst)
}

// TetMesh is a tetrahedral mesh with the rest data of the volumetric
// Neo-Hookean potential. It is used only by the zero-shot tet benchmark.
type TetMesh struct {
	N              int
	Rest           []float64 // [3N]
	Tets           []int32   // [4T]
	BmInv          []float64 // [9T] row-major inverse of the rest edge matrix
	Vol            []float64 // [T] rest volumes
	Mass           []float64 // [N] lumped vertex masses
	RowPtr, ColIdx []uint32
}

// NewTetMesh precomputes rest inverses, volumes, lumped masses (density rho),
// and the 1-ring graph of a tetrahedral mesh.
func NewTetMesh(rest []float64, tets []int32, rho float64) (*TetMesh, error) {
	if len(rest) == 0 || len(rest)%3 != 0 || len(tets) == 0 || len(tets)%4 != 0 {
		return nil, fmt.Errorf("nedotrain: invalid tet mesh sizes (rest %d, tets %d)", len(rest), len(tets))
	}
	n := len(rest) / 3
	t := len(tets) / 4
	m := &TetMesh{
		N:     n,
		Rest:  append([]float64(nil), rest...),
		Tets:  append([]int32(nil), tets...),
		BmInv: make([]float64, 9*t),
		Vol:   make([]float64, t),
		Mass:  make([]float64, n),
	}
	for k := 0; k < t; k++ {
		x0 := vec3(rest, tets[4*k])
		dm := mat3FromCols(sub3(vec3(rest, tets[4*k+1]), x0), sub3(vec3(rest, tets[4*k+2]), x0), sub3(vec3(rest, tets[4*k+3]), x0))
		det := det3(dm)
		if math.Abs(det) < 1e-18 {
			return nil, fmt.Errorf("nedotrain: tet %d is degenerate", k)
		}
		vol := math.Max(math.Abs(det)/6, 1e-10)
		m.Vol[k] = vol
		inv := inv3(dm, det)
		copy(m.BmInv[9*k:9*k+9], inv[:])
		for c := 0; c < 4; c++ {
			m.Mass[tets[4*k+c]] += 0.25 * rho * vol
		}
	}
	m.RowPtr, m.ColIdx = BuildCSR(n, tets, 4)
	return m, nil
}

// TetEnergyGrad returns the volumetric incremental potential (inertia plus
// Stable Neo-Hookean without the log term) and writes its gradient into grad
// when grad is not nil. Gradient entries of fixed vertices are zero.
func TetEnergyGrad(grad, x, yTarget []float64, m *TetMesh, mu, lam, h float64, fixed []bool) float64 {
	g := grad
	if g != nil {
		clear(g)
	}
	invH2 := 1 / (h * h)
	var total float64
	for i := 0; i < m.N; i++ {
		var sq float64
		for c := 0; c < 3; c++ {
			d := x[3*i+c] - yTarget[3*i+c]
			sq += d * d
			if g != nil {
				g[3*i+c] = invH2 * m.Mass[i] * d
			}
		}
		total += 0.5 * invH2 * m.Mass[i] * sq
	}
	for k := 0; k < len(m.Tets)/4; k++ {
		v0, v1, v2, v3 := m.Tets[4*k], m.Tets[4*k+1], m.Tets[4*k+2], m.Tets[4*k+3]
		x0 := vec3(x, v0)
		ds := mat3FromCols(sub3(vec3(x, v1), x0), sub3(vec3(x, v2), x0), sub3(vec3(x, v3), x0))
		var bm [9]float64
		copy(bm[:], m.BmInv[9*k:9*k+9])
		f := mul3(ds, bm)
		var i2 float64
		for _, v := range f {
			i2 += v * v
		}
		j := det3(f)
		jm1 := j - 1
		vol := m.Vol[k]
		total += vol * (0.5*mu*(i2-3) - mu*jm1 + 0.5*lam*jm1*jm1)
		if g == nil {
			continue
		}
		// P = mu F + (-mu + lam (J - 1)) dJ/dF, with dJ/dF the cofactor matrix.
		cof := cofactor3(f)
		s := -mu + lam*jm1
		var p [9]float64
		for a := range p {
			p[a] = mu*f[a] + s*cof[a]
		}
		// dPsi/dDs = P B_m^T; column c is the force on vertex c + 1.
		hm := mul3(p, transpose3(bm))
		var sum [3]float64
		for c, v := range [3]int32{v1, v2, v3} {
			col := [3]float64{vol * hm[c], vol * hm[3+c], vol * hm[6+c]}
			addTo(g, v, col)
			sum = add3(sum, col)
		}
		addTo(g, v0, scale3(sum, -1))
	}
	if g != nil && fixed != nil {
		for i := 0; i < m.N; i++ {
			if fixed[i] {
				g[3*i], g[3*i+1], g[3*i+2] = 0, 0, 0
			}
		}
	}
	return total
}

// 3x3 matrices are row-major [9]float64.

func mat3FromCols(c0, c1, c2 [3]float64) [9]float64 {
	return [9]float64{c0[0], c1[0], c2[0], c0[1], c1[1], c2[1], c0[2], c1[2], c2[2]}
}

func det3(a [9]float64) float64 {
	return a[0]*(a[4]*a[8]-a[5]*a[7]) - a[1]*(a[3]*a[8]-a[5]*a[6]) + a[2]*(a[3]*a[7]-a[4]*a[6])
}

// cofactor3 returns the cofactor matrix C with C[i][j] = dDet/dA[i][j].
func cofactor3(a [9]float64) [9]float64 {
	return [9]float64{
		a[4]*a[8] - a[5]*a[7], a[5]*a[6] - a[3]*a[8], a[3]*a[7] - a[4]*a[6],
		a[2]*a[7] - a[1]*a[8], a[0]*a[8] - a[2]*a[6], a[1]*a[6] - a[0]*a[7],
		a[1]*a[5] - a[2]*a[4], a[2]*a[3] - a[0]*a[5], a[0]*a[4] - a[1]*a[3],
	}
}

func transpose3(a [9]float64) [9]float64 {
	return [9]float64{a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]}
}

// inv3 returns the inverse of a given its determinant det.
func inv3(a [9]float64, det float64) [9]float64 {
	c := transpose3(cofactor3(a))
	for i := range c {
		c[i] /= det
	}
	return c
}

func mul3(a, b [9]float64) [9]float64 {
	var out [9]float64
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			out[3*i+j] = a[3*i]*b[j] + a[3*i+1]*b[3+j] + a[3*i+2]*b[6+j]
		}
	}
	return out
}
