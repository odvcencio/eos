package nedo

// ContactWarmStart recovers the carried position against the current analytical
// colliders and clips the inertial displacement from that recovered anchor.
// Both values are solver positions. The caller keeps its original previous
// position and inertial target for velocity and energy evaluation.
func ContactWarmStart(carried, displacement [3]float32, colliders []ColliderRecord, relaxation float32) (start, anchor [3]float32) {
	return contactWarmStart(carried, displacement, colliders, nil, relaxation)
}

func contactWarmStart(carried, displacement [3]float32, colliders []ColliderRecord, sweeps []colliderSweep, relaxation float32) (start, anchor [3]float32) {
	const maxPasses = 12
	const clearance float32 = 1e-5
	anchor = carried
	first := float32(1)
	for _, sweep := range sweeps {
		if t, correction := sweep.contact(carried, displacement); t < first {
			first = t
			anchor = v3Add(carried, correction)
		}
	}
	for pass := 0; pass < maxPasses; pass++ {
		var depth float32
		var direction [3]float32
		for _, collider := range colliders {
			if collider.C[0] <= 0 || collider.C[3] < -0.5 {
				continue
			}
			distance, normal := evalAnalyticalSDF(collider, anchor)
			if -distance > depth {
				depth, direction = -distance, normal
				if collider.Kind() == ColliderCapsule && distance <= -collider.B[3]+1e-8 {
					axis := [3]float32{collider.B[0] - collider.A[0], collider.B[1] - collider.A[1], collider.B[2] - collider.A[2]}
					// At the capsule axis, a radial direction exits the
					// surface even when the capsule is aligned with +Y.
					side := [3]float32{1, 0, 0}
					if axis[0]*axis[0] > axis[1]*axis[1] {
						side = [3]float32{0, 1, 0}
					}
					if radial := v3Norm(v3Cross(axis, side)); v3Dot(radial, radial) > 0 {
						direction = radial
					}
				}
			}
		}
		if depth == 0 {
			break
		}
		anchor = v3Add(anchor, v3Scale(direction, depth+clearance))
	}
	fraction := float32(1)
	for _, collider := range colliders {
		if collider.C[0] > 0 && collider.C[3] >= -0.5 {
			fraction = min(fraction, collider.TruncationFraction(anchor, displacement, relaxation))
		}
	}
	return v3Add(anchor, v3Scale(displacement, fraction)), anchor
}
