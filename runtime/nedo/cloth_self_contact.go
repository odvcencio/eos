package nedo

import "slices"

type contactTriangle [3][3]float32

type contactBounds struct {
	low, high [3]float32
	index     int
}

type clothContactScratch struct {
	bounds []contactBounds
	delta  [][3]float32
	count  []int
}

func (s *DeformableSim) projectClothSelfContact(radius float32, colliders ...ColliderRecord) {
	mesh := s.Cloth
	if mesh == nil || mesh.NumTris < 2 || !(radius > 0) {
		return
	}
	w := &s.clothContact
	if len(w.bounds) != mesh.NumTris {
		w.bounds = make([]contactBounds, mesh.NumTris)
		w.delta = make([][3]float32, s.NumVerts)
		w.count = make([]int, s.NumVerts)
	}
	for pass := 0; pass < 4; pass++ {
		for t := range mesh.NumTris {
			v := mesh.Triangles[3*t : 3*t+3]
			lo := v3At(s.Positions, int(v[0]))
			hi := lo
			for _, i := range v {
				a, b := v3At(s.PrevPositions, int(i)), v3At(s.Positions, int(i))
				for axis := range lo {
					lo[axis] = min(lo[axis], a[axis], b[axis])
					hi[axis] = max(hi[axis], a[axis], b[axis])
				}
			}
			w.bounds[t] = contactBounds{lo, hi, t}
		}
		slices.SortFunc(w.bounds, func(a, b contactBounds) int {
			if a.low[0] < b.low[0] {
				return -1
			}
			if a.low[0] > b.low[0] {
				return 1
			}
			return a.index - b.index
		})
		for i, a := range w.bounds {
			for _, b := range w.bounds[i+1:] {
				if b.low[0] > a.high[0]+radius {
					break
				}
				if a.low[1]-radius <= b.high[1] && a.high[1]+radius >= b.low[1] &&
					a.low[2]-radius <= b.high[2] && a.high[2]+radius >= b.low[2] {
					then, other := min(a.index, b.index), max(a.index, b.index)
					s.projectClothPair(mesh.Triangles[3*then:3*then+3], mesh.Triangles[3*other:3*other+3], radius)
				}
			}
		}
		corrected := false
		for i, count := range w.count {
			if count > 0 {
				corrected = true
				p := v3At(s.Positions, i)
				correction := v3Scale(w.delta[i], 1/float32(count))
				// This pass follows DAT. Keep corrections on the feasible
				// side of every active rigid collider.
				fraction := float32(1)
				for _, collider := range colliders {
					if collider.C[0] > 0 && collider.C[3] >= -.5 {
						fraction = min(fraction, collider.TruncationFraction(p, correction, .999))
					}
				}
				p = v3Add(p, v3Scale(correction, fraction))
				copy(s.Positions[3*i:3*i+3], p[:])
			}
		}
		// With no corrections the next pass would see identical sweeps.
		// addClothCorrection always updates delta and count together.
		if !corrected {
			return
		}
		clear(w.delta)
		clear(w.count)
	}
}

func contactBlend(a contactTriangle, w [3]float32) [3]float32 {
	return v3Add(v3Add(v3Scale(a[0], w[0]), v3Scale(a[1], w[1])), v3Scale(a[2], w[2]))
}

func contactFaceWeights(p [3]float32, tri contactTriangle) [3]float32 {
	u, v := v3Sub(tri[1], tri[0]), v3Sub(tri[2], tri[0])
	n := v3Cross(u, v)
	if area2 := v3Dot(n, n); area2 > 1e-20 {
		d := v3Sub(p, tri[0])
		s, t := v3Dot(v3Cross(d, v), n)/area2, v3Dot(v3Cross(u, d), n)/area2
		if s >= 0 && t >= 0 && s+t <= 1 {
			return [3]float32{1 - s - t, s, t}
		}
	}
	best := [3]float32{1, 0, 0}
	distance2 := float32(1e30)
	for i, a := range tri {
		j := (i + 1) % 3
		e := v3Sub(tri[j], a)
		t := clampF32(v3Dot(v3Sub(p, a), e)/max(v3Dot(e, e), 1e-20), 0, 1)
		d := v3Sub(p, v3Add(a, v3Scale(e, t)))
		if distance := v3Dot(d, d); distance < distance2 {
			best = [3]float32{}
			best[i], best[j] = 1-t, t
			distance2 = distance
		}
	}
	return best
}

func contactEdgeFractions(a, b, u, v [3]float32) (s, t float32) {
	r := v3Sub(a, b)
	uu, vv, uv := v3Dot(u, u), v3Dot(v, v), v3Dot(u, v)
	ur, vr := v3Dot(u, r), v3Dot(v, r)
	cross := v3Cross(u, v)
	denom := v3Dot(cross, cross)
	s = clampF32((uv*vr-ur*vv)/max(denom, 1e-20), 0, 1)
	t = (uv*s + vr) / max(vv, 1e-20)
	if t <= 0 || t >= 1 {
		t = clampF32(t, 0, 1)
		s = clampF32((uv*t-ur)/max(uu, 1e-20), 0, 1)
	}
	return s, clampF32(t, 0, 1)
}

func contactFeature(a, b contactTriangle, feature int) (u, v [3]float32) {
	switch {
	case feature < 3:
		u[feature] = 1
		v = contactFaceWeights(a[feature], b)
	case feature < 6:
		v[feature-3] = 1
		u = contactFaceWeights(b[feature-3], a)
	default:
		i, j := (feature-6)/3, (feature-6)%3
		p, q := (i+1)%3, (j+1)%3
		s, t := contactEdgeFractions(a[i], b[j], v3Sub(a[p], a[i]), v3Sub(b[q], b[j]))
		u[i], u[p] = 1-s, s
		v[j], v[q] = 1-t, t
	}
	return
}

func (s *DeformableSim) projectClothPair(ia, ib []uint32, radius float32) {
	for _, i := range ia {
		if slices.Contains(ib, i) {
			return // Adjacent triangles share material and must bend freely.
		}
	}
	var a, b, da, db contactTriangle
	var ma, mb [3]float32
	for k := range a {
		i, j := int(ia[k]), int(ib[k])
		a[k], b[k] = v3At(s.PrevPositions, i), v3At(s.PrevPositions, j)
		da[k], db[k] = v3Sub(v3At(s.Positions, i), a[k]), v3Sub(v3At(s.Positions, j), b[k])
		ma[k], mb[k] = s.InvMasses[i], s.InvMasses[j]
	}
	if ma == ([3]float32{}) && mb == ([3]float32{}) {
		return
	}
	var speed float32
	for _, u := range da {
		for _, v := range db {
			speed = max(speed, v3Len(v3Sub(u, v)))
		}
	}
	tolerance := max(1e-6, radius*.0001)
	for feature := range 15 {
		for i, t := 0, float32(0); i < 32 && t <= 1; i++ {
			var at, bt contactTriangle
			for k := range at {
				at[k], bt[k] = v3Add(a[k], v3Scale(da[k], t)), v3Add(b[k], v3Scale(db[k], t))
			}
			u, v := contactFeature(at, bt, feature)
			n := v3Sub(contactBlend(at, u), contactBlend(bt, v))
			distance := v3Len(n)
			gap := distance - radius
			if gap > tolerance {
				if speed <= 1e-8 {
					break
				}
				t += gap / speed
				continue
			}
			rel := v3Sub(contactBlend(da, u), contactBlend(db, v))
			if distance <= 1e-8 {
				n = v3Cross(v3Sub(bt[1], bt[0]), v3Sub(bt[2], bt[0]))
				if v3Dot(n, n) <= 1e-20 {
					n = v3Neg(rel)
				}
				if v3Dot(n, n) <= 1e-20 {
					break
				}
				if v3Dot(n, rel) > 0 {
					n = v3Neg(n)
				}
			}
			n = v3Norm(n)
			depth := radius + tolerance - distance - (1-t)*v3Dot(rel, n)
			var denominator float32
			for k := range u {
				denominator += ma[k]*u[k]*u[k] + mb[k]*v[k]*v[k]
			}
			if depth > tolerance*.5 && denominator > 1e-20 {
				for k := range u {
					s.addClothCorrection(int(ia[k]), n, min(8*radius, depth*ma[k]*u[k]/denominator))
					s.addClothCorrection(int(ib[k]), v3Neg(n), min(8*radius, depth*mb[k]*v[k]/denominator))
				}
				break
			}
			if speed <= 1e-8 {
				break
			}
			t += max(tolerance/speed, 1e-4)
		}
	}
}

func (s *DeformableSim) addClothCorrection(i int, n [3]float32, amount float32) {
	if amount > 1e-8 {
		w := &s.clothContact
		w.delta[i] = v3Add(w.delta[i], v3Scale(n, amount))
		w.count[i]++
	}
}
