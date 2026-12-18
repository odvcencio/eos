package viaalign

import "math"

// Fit holds a rigid-body transform x' = R*x + t aligning target coordinates onto query.
type Fit struct {
	Rotation [3][3]float64
	Shift    Vec3
	RMSD     float64
	Pairs    int
}

// Apply transforms a coordinate by the rigid-body fit.
func (f Fit) Apply(v Vec3) Vec3 {
	return Vec3{
		X: f.Rotation[0][0]*v.X + f.Rotation[0][1]*v.Y + f.Rotation[0][2]*v.Z + f.Shift.X,
		Y: f.Rotation[1][0]*v.X + f.Rotation[1][1]*v.Y + f.Rotation[1][2]*v.Z + f.Shift.Y,
		Z: f.Rotation[2][0]*v.X + f.Rotation[2][1]*v.Y + f.Rotation[2][2]*v.Z + f.Shift.Z,
	}
}

func dist(a, b Vec3) float64 {
	dx, dy, dz := a.X-b.X, a.Y-b.Y, a.Z-b.Z
	return math.Sqrt(dx*dx + dy*dy + dz*dz)
}

// Superpose computes the optimal proper rigid rotation R and shift t minimizing
// sum_k ||R*target[k] + t - query[k]||^2 via Horn's (1987) closed-form unit quaternion
// method solved with symmetric 4x4 Jacobi eigendecomposition.
func Superpose(query, target []Vec3) Fit {
	n := len(query)
	if n == 0 || n != len(target) {
		return Fit{Rotation: [3][3]float64{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}}
	}
	if n == 1 {
		return Fit{
			Rotation: [3][3]float64{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
			Shift:    Vec3{X: query[0].X - target[0].X, Y: query[0].Y - target[0].Y, Z: query[0].Z - target[0].Z},
			Pairs:    1,
		}
	}

	var cq, ct Vec3
	for i := 0; i < n; i++ {
		cq.X += query[i].X
		cq.Y += query[i].Y
		cq.Z += query[i].Z
		ct.X += target[i].X
		ct.Y += target[i].Y
		ct.Z += target[i].Z
	}
	inv := 1.0 / float64(n)
	cq.X, cq.Y, cq.Z = cq.X*inv, cq.Y*inv, cq.Z*inv
	ct.X, ct.Y, ct.Z = ct.X*inv, ct.Y*inv, ct.Z*inv

	// Cross-covariance M = sum (target_i - ct) * (query_i - cq)^T.
	var sxx, sxy, sxz, syx, syy, syz, szx, szy, szz float64
	for i := 0; i < n; i++ {
		tx, ty, tz := target[i].X-ct.X, target[i].Y-ct.Y, target[i].Z-ct.Z
		qx, qy, qz := query[i].X-cq.X, query[i].Y-cq.Y, query[i].Z-cq.Z
		sxx += tx * qx
		sxy += tx * qy
		sxz += tx * qz
		syx += ty * qx
		syy += ty * qy
		syz += ty * qz
		szx += tz * qx
		szy += tz * qy
		szz += tz * qz
	}

	// Horn's symmetric 4x4 quaternion matrix N.
	var m [4][4]float64
	m[0][0] = sxx + syy + szz
	m[0][1] = syz - szy
	m[0][2] = szx - sxz
	m[0][3] = sxy - syx
	m[1][0] = m[0][1]
	m[1][1] = sxx - syy - szz
	m[1][2] = sxy + syx
	m[1][3] = szx + sxz
	m[2][0] = m[0][2]
	m[2][1] = m[1][2]
	m[2][2] = -sxx + syy - szz
	m[2][3] = syz + szy
	m[3][0] = m[0][3]
	m[3][1] = m[1][3]
	m[3][2] = m[2][3]
	m[3][3] = -sxx - syy + szz

	q := maxEigenvec4(m)
	w, x, y, z := q[0], q[1], q[2], q[3]
	rot := [3][3]float64{
		{1 - 2*(y*y+z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)},
		{2 * (x*y + w*z), 1 - 2*(x*x+z*z), 2 * (y*z - w*x)},
		{2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2*(x*x+y*y)},
	}
	shift := Vec3{
		X: cq.X - (rot[0][0]*ct.X + rot[0][1]*ct.Y + rot[0][2]*ct.Z),
		Y: cq.Y - (rot[1][0]*ct.X + rot[1][1]*ct.Y + rot[1][2]*ct.Z),
		Z: cq.Z - (rot[2][0]*ct.X + rot[2][1]*ct.Y + rot[2][2]*ct.Z),
	}
	fit := Fit{Rotation: rot, Shift: shift, Pairs: n}
	var sumSq float64
	for i := 0; i < n; i++ {
		p := fit.Apply(target[i])
		dx, dy, dz := p.X-query[i].X, p.Y-query[i].Y, p.Z-query[i].Z
		sumSq += dx*dx + dy*dy + dz*dz
	}
	fit.RMSD = math.Sqrt(sumSq * inv)
	return fit
}

// maxEigenvec4 returns the unit eigenvector corresponding to the largest
// eigenvalue of a real symmetric 4x4 matrix via cyclic Jacobi rotations.
func maxEigenvec4(a [4][4]float64) [4]float64 {
	v := [4][4]float64{
		{1, 0, 0, 0},
		{0, 1, 0, 0},
		{0, 0, 1, 0},
		{0, 0, 0, 1},
	}
	for iter := 0; iter < 50; iter++ {
		maxOff := 0.0
		p, q := 0, 1
		for i := 0; i < 4; i++ {
			for j := i + 1; j < 4; j++ {
				if math.Abs(a[i][j]) > maxOff {
					maxOff = math.Abs(a[i][j])
					p, q = i, j
				}
			}
		}
		if maxOff < 1e-15 {
			break
		}
		diff := a[q][q] - a[p][p]
		var t float64
		if math.Abs(a[p][q]) < math.Abs(diff)*1e-16 {
			t = a[p][q] / diff
		} else {
			phi := diff / (2 * a[p][q])
			t = 1.0 / (math.Abs(phi) + math.Sqrt(phi*phi+1))
			if phi < 0 {
				t = -t
			}
		}
		c := 1.0 / math.Sqrt(1+t*t)
		s := t * c
		tau := s / (1 + c)
		h := t * a[p][q]
		a[p][p] -= h
		a[q][q] += h
		a[p][q], a[q][p] = 0, 0

		for r := 0; r < 4; r++ {
			if r == p || r == q {
				continue
			}
			arp, arq := a[r][p], a[r][q]
			a[r][p] = arp - s*(arq+tau*arp)
			a[p][r] = a[r][p]
			a[r][q] = arq + s*(arp-tau*arq)
			a[q][r] = a[r][q]
		}
		for r := 0; r < 4; r++ {
			vrp, vrq := v[r][p], v[r][q]
			v[r][p] = vrp - s*(vrq+tau*vrp)
			v[r][q] = vrq + s*(vrp-tau*vrq)
		}
	}

	best := 0
	for i := 1; i < 4; i++ {
		if a[i][i] > a[best][best] {
			best = i
		}
	}
	return [4]float64{v[0][best], v[1][best], v[2][best], v[3][best]}
}

// RigidCoreFit mirrors via-align's --superpose rigid-core fit: starts from
// sliding windows across the aligned pairs and iteratively keeps the largest
// subset within cutoff Angstroms (default 4.0 A), falling back to all pairs.
func RigidCoreFit(query, target []Vec3, cutoff float64) Fit {
	n := len(query)
	if n < 4 || n != len(target) {
		return Superpose(query, target)
	}
	if cutoff <= 0 {
		cutoff = 4.0
	}
	best := Superpose(query, target)
	bestCount := 0
	bestRMSD := math.Inf(1)

	subQ := make([]Vec3, 0, n)
	subT := make([]Vec3, 0, n)
	winSizes := []int{n, max(4, n/2), max(4, n/4), 8}
	for _, w := range winSizes {
		if w > n {
			continue
		}
		step := max(1, w/2)
		for start := 0; start+w <= n; start += step {
			fit := Superpose(query[start:start+w], target[start:start+w])
			for round := 0; round < 10; round++ {
				subQ, subT = subQ[:0], subT[:0]
				for i := 0; i < n; i++ {
					if dist(fit.Apply(target[i]), query[i]) <= cutoff {
						subQ = append(subQ, query[i])
						subT = append(subT, target[i])
					}
				}
				if len(subQ) < 4 {
					break
				}
				next := Superpose(subQ, subT)
				if len(subQ) > bestCount || (len(subQ) == bestCount && next.RMSD < bestRMSD) {
					best = next
					bestCount = len(subQ)
					bestRMSD = next.RMSD
				}
				if math.Abs(next.RMSD-fit.RMSD) < 1e-4 && len(subQ) == fit.Pairs {
					break
				}
				fit = next
			}
		}
	}
	return best
}
