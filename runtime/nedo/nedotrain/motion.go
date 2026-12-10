package nedotrain

import "math"

// MotionKinds lists the motion types in the Python order.
var MotionKinds = []string{"walk", "run", "spin", "jump", "crouch", "kick", "sudden_stop"}

// Motion parameterizes one articulated character motion.
type Motion struct {
	Kind                                 string
	Speed, Phase, Amp, YawRate, DirAngle float64
}

// SampleMotion draws a motion in the same order as CharacterMotion.sample.
func SampleMotion(rng *RNG) Motion {
	kind := MotionKinds[rng.Intn(len(MotionKinds))]
	speed := rng.Uniform(0.8, 1.8)
	phase := rng.Uniform(0.0, 2.0*math.Pi)
	amp := rng.Uniform(0.75, 1.25)
	yaw := rng.Uniform(2.5, 5.5)
	if rng.Intn(2) == 0 {
		yaw = -yaw
	}
	dir := rng.Uniform(0.0, 2.0*math.Pi)
	return Motion{Kind: kind, Speed: speed, Phase: phase, Amp: amp, YawRate: yaw, DirAngle: dir}
}

// Pose is the character at one time: 12 body capsules plus the pin frames.
type Pose struct {
	CapA, CapB []float64 // [36] capsule segment ends, capsule c owns [3c, 3c+3)
	CapR       []float64 // [12]
	Pelvis     [3]float64
	Collar     [3]float64
	RotY       [9]float64 // row-major 3x3 yaw rotation
}

// limbChain returns origin, mid, end of a two-segment limb.
func limbChain(origin [3]float64, pitch1, abduct, len1, pitch2, len2, side float64) (o, mid, end [3]float64) {
	d1 := [3]float64{
		side * math.Sin(abduct),
		-math.Cos(pitch1) * math.Cos(abduct),
		math.Sin(pitch1) * math.Cos(abduct),
	}
	mid = add3(origin, scale3(d1, len1))
	p2 := pitch1 - pitch2
	d2 := [3]float64{side * math.Sin(abduct*0.5), -math.Cos(p2), math.Sin(p2)}
	end = add3(mid, scale3(d2, len2))
	return origin, mid, end
}

// Evaluate returns the 12 articulated body capsules and the collar and pelvis
// frames at time t. It ports CharacterMotion.evaluate.
func (m Motion) Evaluate(t float64) Pose {
	w := 2.0 * math.Pi * m.Speed
	p := w*t + m.Phase
	amp := m.Amp

	rootX, rootZ := 0.0, 0.0
	pelvisY := 0.94
	yaw := 0.0
	torsoPitch := 0.0

	var hipL, hipR, kneeL, kneeR, shL, shR float64
	shAbduct := 0.42
	elbL, elbR := 0.25, 0.25

	switch m.Kind {
	case "walk":
		v := 1.2 * m.Speed
		rootZ = v * t
		pelvisY = 0.94 + 0.03*math.Abs(math.Sin(p))
		hipL = 0.45 * amp * math.Sin(p)
		hipR = -0.45 * amp * math.Sin(p)
		kneeL = math.Max(0.0, 0.65*amp*math.Sin(p-0.8))
		kneeR = math.Max(0.0, -0.65*amp*math.Sin(p-0.8))
		shL = -0.38 * amp * math.Sin(p)
		shR = 0.38 * amp * math.Sin(p)
	case "run":
		v := 3.0 * m.Speed
		rootZ = v * t
		pelvisY = 0.92 + 0.07*math.Abs(math.Sin(1.4*p))
		torsoPitch = 0.16 * amp
		hipL = 0.85 * amp * math.Sin(1.4*p)
		hipR = -0.85 * amp * math.Sin(1.4*p)
		kneeL = math.Max(0.0, 1.15*amp*math.Sin(1.4*p-0.7))
		kneeR = math.Max(0.0, -1.15*amp*math.Sin(1.4*p-0.7))
		shL = -0.75 * amp * math.Sin(1.4*p)
		shR = 0.75 * amp * math.Sin(1.4*p)
		elbL, elbR = 0.95, 0.95
	case "spin":
		yaw = m.YawRate * t
		pelvisY = 0.94 + 0.02*math.Sin(2.0*p)
		shAbduct = 0.85 + 0.25*math.Sin(p)
		hipL = 0.18 * math.Sin(p)
		hipR = -0.18 * math.Sin(p)
	case "jump":
		cycle := math.Mod(t*m.Speed*1.1, 1.0)
		switch {
		case cycle < 0.25:
			c := math.Sin(cycle / 0.25 * math.Pi)
			pelvisY = 0.94 - 0.26*amp*c
			hipL = 0.75 * amp * c
			hipR = hipL
			kneeL = 1.2 * amp * c
			kneeR = kneeL
			torsoPitch = 0.25 * c
		case cycle < 0.75:
			u := (cycle - 0.25) / 0.5
			pelvisY = 0.94 + 0.55*amp*(4.0*u*(1.0-u))
			hipL = -0.15 * math.Sin(u*math.Pi)
			hipR = hipL
			kneeL = 0.45 * math.Sin(u*math.Pi)
			kneeR = kneeL
			shL = -0.9 * math.Sin(u*math.Pi)
			shR = shL
		default:
			c := math.Sin((cycle - 0.75) / 0.25 * math.Pi)
			pelvisY = 0.94 - 0.20*amp*c
			hipL = 0.55 * c
			hipR = hipL
			kneeL = 0.95 * c
			kneeR = kneeL
		}
	case "crouch":
		c := 0.5 * (1.0 - math.Cos(p))
		pelvisY = 0.94 - 0.34*amp*c
		hipL = 1.05 * amp * c
		hipR = hipL
		kneeL = 1.45 * amp * c
		kneeR = kneeL
		torsoPitch = 0.30 * c
		shL = 0.45 * c
		shR = shL
	case "kick":
		s := math.Max(0.0, math.Sin(1.2*p))
		k := s * s
		pelvisY = 0.92 - 0.05*k
		torsoPitch = -0.22 * amp * k
		hipR = 1.45 * amp * k
		kneeR = 0.35 * (1.0 - k)
		hipL = -0.10 * k
		shL = -0.6 * k
		shR = 0.6 * k
		shAbduct = 0.35 + 0.3*k
	case "sudden_stop":
		const tStop = 0.25
		v0 := 3.8 * m.Speed
		if t < tStop {
			rootZ = v0 * t
			hipL = 0.75 * math.Sin(1.8*p)
			hipR = -0.75 * math.Sin(1.8*p)
			kneeL = math.Max(0.0, 1.0*math.Sin(1.8*p-0.6))
			kneeR = math.Max(0.0, -1.0*math.Sin(1.8*p-0.6))
			torsoPitch = 0.18
		} else {
			dt := t - tStop
			decay := math.Exp(-10.0 * dt)
			rootZ = v0*tStop + (v0/10.0)*(1.0-decay)
			torsoPitch = -0.20 * decay
			hipL = 0.35 * decay
			hipR = -0.25 * decay
			kneeL = 0.4 * decay
			kneeR = kneeL
		}
	}

	cd, sd := math.Cos(m.DirAngle), math.Sin(m.DirAngle)
	wx := rootX*cd + rootZ*sd
	wz := -rootX*sd + rootZ*cd

	cy, sy := math.Cos(yaw), math.Sin(yaw)
	rot := [9]float64{cy, 0, sy, 0, 1, 0, -sy, 0, cy}
	toWorld := func(q [3]float64) [3]float64 {
		return [3]float64{
			rot[0]*q[0] + rot[1]*q[1] + rot[2]*q[2] + wx,
			rot[3]*q[0] + rot[4]*q[1] + rot[5]*q[2],
			rot[6]*q[0] + rot[7]*q[1] + rot[8]*q[2] + wz,
		}
	}

	pelvis := [3]float64{0, pelvisY, 0}
	sp, cp := math.Sin(torsoPitch), math.Cos(torsoPitch)
	torsoDir := [3]float64{0, cp, sp}
	chest := add3(pelvis, scale3(torsoDir, 0.46))
	collar := add3(pelvis, scale3(torsoDir, 0.50))
	headA := add3(collar, scale3(torsoDir, 0.08))
	headB := add3(collar, scale3(torsoDir, 0.18))

	hipOffL := add3(pelvis, [3]float64{-0.10, -0.04, 0.0})
	hipOffR := add3(pelvis, [3]float64{0.10, -0.04, 0.0})
	hl0, hl1, hl2 := limbChain(hipOffL, hipL, 0.04, 0.42, kneeL, 0.42, -1.0)
	hr0, hr1, hr2 := limbChain(hipOffR, hipR, 0.04, 0.42, kneeR, 0.42, 1.0)

	shOffL := add3(chest, [3]float64{-0.22, 0.02, 0.0})
	shOffR := add3(chest, [3]float64{0.22, 0.02, 0.0})
	al0, al1, al2 := limbChain(shOffL, shL, shAbduct, 0.28, -elbL, 0.26, -1.0)
	ar0, ar1, ar2 := limbChain(shOffR, shR, shAbduct, 0.28, -elbR, 0.26, 1.0)

	caps := [12]struct {
		a, b [3]float64
		r    float64
	}{
		{add3(pelvis, [3]float64{-0.07, 0, 0}), add3(pelvis, [3]float64{0.07, 0, 0}), 0.12},
		{add3(pelvis, [3]float64{0, 0.06, 0}), chest, 0.13},
		{headA, headB, 0.10},
		{hl0, hl1, 0.078},
		{hl1, hl2, 0.058},
		{hr0, hr1, 0.078},
		{hr1, hr2, 0.058},
		{al0, al1, 0.048},
		{al1, al2, 0.042},
		{ar0, ar1, 0.048},
		{ar1, ar2, 0.042},
		{add3(pelvis, [3]float64{0, 0.24, 0}), add3(chest, [3]float64{0, 0.04, 0}), 0.135},
	}

	out := Pose{
		CapA:   make([]float64, 36),
		CapB:   make([]float64, 36),
		CapR:   make([]float64, 12),
		Pelvis: toWorld(pelvis),
		Collar: toWorld(collar),
		RotY:   rot,
	}
	for c, cp := range caps {
		a, b := toWorld(cp.a), toWorld(cp.b)
		copy(out.CapA[3*c:], a[:])
		copy(out.CapB[3*c:], b[:])
		out.CapR[c] = cp.r
	}
	return out
}
