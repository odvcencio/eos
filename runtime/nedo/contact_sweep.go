package nedo

import "math"

type colliderSweep struct {
	previous, current                    ColliderRecord
	center, centerDelta                  [3]float32
	axis, tangent                        [3]float32
	angle, oldHalf, newHalf, radiusDelta float32
}

// colliderSweeps accepts paired poses in stable caller order. An absent previous
// pose, disabled shape, or primitive change establishes a new static collider.
func colliderSweeps(previous, current []ColliderRecord) []colliderSweep {
	var sweeps []colliderSweep
	for i, old := range previous[:min(len(previous), len(current))] {
		next := current[i]
		kind := next.Kind()
		if (kind != ColliderCapsule && kind != ColliderSphere) || old.Kind() != kind ||
			old.C[0] <= 0 || next.C[0] <= 0 || old.C[3] < -.5 || next.C[3] < -.5 ||
			(old.A == next.A && old.B == next.B) || (kind == ColliderSphere && old.B[3] != next.B[3]) {
			continue
		}
		s := colliderSweep{previous: old, current: next, center: xyz(old.A), centerDelta: v3Sub(xyz(next.A), xyz(old.A))}
		a := v3Sub(xyz(old.B), xyz(old.A))
		b := v3Sub(xyz(next.B), xyz(next.A))
		if kind == ColliderCapsule && (v3Len(v3Sub(b, a)) > 1e-6 || old.B[3] != next.B[3]) {
			s.oldHalf, s.newHalf = .5*v3Len(a), .5*v3Len(b)
			if max(s.oldHalf, s.newHalf) <= 5e-9 {
				continue
			}
			s.axis = v3Norm(a)
			end := v3Norm(b)
			if s.oldHalf <= 1e-8 {
				s.axis = end
			}
			if s.newHalf <= 1e-8 {
				end = s.axis
			}
			cosine := clampF32(v3Dot(s.axis, end), -1, 1)
			side := v3Sub(end, v3Scale(s.axis, cosine))
			sideLen := v3Len(side)
			ref := [3]float32{1, 0, 0}
			if s.axis[0]*s.axis[0] > s.axis[1]*s.axis[1] {
				ref = [3]float32{0, 1, 0}
			}
			s.tangent = v3Norm(v3Cross(s.axis, ref))
			if sideLen > 1e-7 {
				s.tangent = v3Scale(side, 1/sideLen)
			}
			s.angle = float32(math.Atan2(float64(sideLen), float64(cosine)))
			s.center = v3Scale(v3Add(xyz(old.A), xyz(old.B)), .5)
			s.centerDelta = v3Sub(v3Scale(v3Add(xyz(next.A), xyz(next.B)), .5), s.center)
			s.radiusDelta = next.B[3] - old.B[3]
		}
		sweeps = append(sweeps, s)
	}
	return sweeps
}

func xyz(v [4]float32) [3]float32 { return [3]float32{v[0], v[1], v[2]} }

func sweepRoot(offset, delta [3]float32, radius float32) float32 {
	a, b := v3Dot(delta, delta), v3Dot(offset, delta)
	c := v3Dot(offset, offset) - radius*radius
	discriminant := b*b - a*c
	if a < 1e-16 || b >= 0 || discriminant < 0 || c < -1e-7 {
		return 1
	}
	return clampF32(max(c, 0)/(-b+float32(math.Sqrt(float64(discriminant)))), 0, 1)
}

func (s colliderSweep) translationContact(p, delta [3]float32) (float32, [3]float32) {
	c := s.previous
	relative := v3Sub(delta, s.centerDelta)
	m := v3Sub(p, xyz(c.A))
	hit := sweepRoot(m, relative, c.B[3])
	if axis := v3Sub(xyz(c.B), xyz(c.A)); c.Kind() == ColliderCapsule && v3Len(axis) > 1e-8 {
		length := v3Len(axis)
		axis = v3Scale(axis, 1/length)
		hit = min(hit, sweepRoot(v3Sub(p, xyz(c.B)), relative, c.B[3]))
		along, speed := v3Dot(m, axis), v3Dot(relative, axis)
		band := sweepRoot(v3Sub(m, v3Scale(axis, along)), v3Sub(relative, v3Scale(axis, speed)), c.B[3])
		if y := along + band*speed; y >= 0 && y <= length {
			hit = min(hit, band)
		}
	}
	if hit < 1 {
		_, n := evalAnalyticalSDF(c, v3Add(p, v3Scale(relative, hit)))
		if inward := -v3Dot(relative, n); inward > 0 {
			return hit, v3Scale(n, (1-hit)*inward+1e-5)
		}
	}
	return 1, [3]float32{}
}

func (s colliderSweep) contact(p, delta [3]float32) (float32, [3]float32) {
	if s.oldHalf == 0 && s.newHalf == 0 {
		return s.translationContact(p, delta)
	}
	relative := v3Sub(delta, s.centerDelta)
	halfDelta := s.newHalf - s.oldHalf
	speed := v3Len(relative) + s.angle*max(s.oldHalf, s.newHalf) + sweepAbs(halfDelta) + sweepAbs(s.radiusDelta)
	offset := v3Sub(p, s.center)
	nearestT := clampF32(-v3Dot(offset, relative)/max(v3Dot(relative, relative), 1e-20), 0, 1)
	if speed <= 1e-8 || v3Len(v3Add(offset, v3Scale(relative, nearestT))) > max(s.oldHalf, s.newHalf)+max(s.previous.B[3], s.current.B[3])+1e-5 {
		return 1, [3]float32{}
	}
	axisAt := func(t float32) (axis, derivative [3]float32) {
		sin, cos := math.Sincos(float64(s.angle * t))
		axis = v3Add(v3Scale(s.axis, float32(cos)), v3Scale(s.tangent, float32(sin)))
		derivative = v3Scale(v3Add(v3Scale(s.axis, -float32(sin)), v3Scale(s.tangent, float32(cos))), s.angle)
		return
	}
	for i, t := 0, float32(0); i < 48 && t < 1; i++ {
		axis, derivative := axisAt(t)
		half := s.oldHalf + t*halfDelta
		q := v3Add(offset, v3Scale(relative, t))
		along := clampF32(v3Dot(q, axis), -half, half)
		radial := v3Sub(q, v3Scale(axis, along))
		d := v3Len(radial)
		gap := d - (s.previous.B[3] + t*s.radiusDelta)
		if t == 0 && gap < -1e-5 {
			break
		}
		if gap > 1e-5 || d <= 1e-8 {
			t += max(gap, 0) / speed
			continue
		}
		n := v3Scale(radial, 1/d)
		u := along / max(half, 1e-8)
		surfaceSpeed := v3Add(s.centerDelta, v3Add(v3Scale(v3Add(v3Scale(derivative, half), v3Scale(axis, halfDelta)), u), v3Scale(n, s.radiusDelta)))
		if v3Dot(v3Sub(surfaceSpeed, delta), n) > 1e-8 {
			end, _ := axisAt(1)
			motion := v3Sub(v3Add(v3Scale(s.centerDelta, 1-t), v3Scale(end, u*s.newHalf)), v3Scale(axis, along))
			carry := v3Dot(v3Sub(motion, v3Scale(v3Sub(delta, v3Scale(n, s.radiusDelta)), 1-t)), n)
			return t, v3Scale(n, max(carry, 0)+1e-5)
		}
		t += 1e-4
	}
	return 1, [3]float32{}
}

func sweepAbs(v float32) float32 { return max(v, -v) }

// ContactMotion holds the current collider poses and prepared sphere/capsule
// motion for a timestep. Treat both input slices as immutable while using it.
type ContactMotion struct {
	current []ColliderRecord
	sweeps  []colliderSweep
}

// PrepareContactMotion pairs previous and current collider poses by index.
// New or reordered colliders need matching previous poses or a static reset.
// A capsule's directed axis follows the shortest arc between poses.
func PrepareContactMotion(previous, current []ColliderRecord) ContactMotion {
	return ContactMotion{current: current, sweeps: colliderSweeps(previous, current)}
}

// WarmStart recovers a vertex against moving colliders and truncates the
// inertial displacement from the recovered anchor.
func (m ContactMotion) WarmStart(carried, displacement [3]float32, relaxation float32) (start, anchor [3]float32) {
	return contactWarmStart(carried, displacement, m.current, m.sweeps, relaxation)
}
