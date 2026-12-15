package nedotrain

import (
	"fmt"
	"math"

	"m31labs.dev/eos/runtime/nedo"
)

// Gravity is the acceleration of every simulation instance.
var Gravity = [3]float64{0, -9.81, 0}

// SimInstance is one cloth simulation of the training pool: a garment on a
// moving character, part-way through the optimization of one timestep.
type SimInstance struct {
	contactTruncation bool
	legacyWarmStart   bool
	contactPenalty    float64
	Mesh              *Mesh
	Tet               *TetMesh
	TetMu             float64
	TetLam            float64
	Motion            Motion
	Mat               Material
	Masses            []float64
	H                 float64 // timestep
	KBudget           int     // optimizer iterations per timestep
	Horizon           int     // timesteps before the instance respawns
	TStep             int
	T0                float64 // motion time at spawn
	KIter             int

	XPrev, VPrev, APrev []float64 // [3N] state at the previous timestep
	XCurr, YTarget      []float64 // [3N] current iterate and inertial target
	ECurr               float64   // G(XCurr)
	GCurr               []float64 // [3N] dG/dX(XCurr), reused by the next iteration
	GHist, DXHist       []float32 // [K*3N] slot 0 (most recent) first
	SPrev               float32
	DiagH               []float32 // [N] curvature diagonal for v4, filled before forward

	Ctx              *Contact
	CapACur, CapBCur []float64 // capsules at the end of the current timestep
	CapR             []float64
	FloorY           float64
}

// evalInstanceEnergyGrad dispatches by instance kind.
func evalInstanceEnergyGrad(inst *SimInstance, grad, x []float64) float64 {
	if inst.Tet != nil {
		return TetEnergyGrad(grad, x, inst.YTarget, inst.Tet, inst.TetMu, inst.TetLam, inst.H, inst.Mesh.Fixed)
	}
	return ClothEnergyGrad(grad, x, inst.YTarget, inst.Masses, inst.Mesh, inst.Mat, inst.H, inst.Ctx)
}

// vbdGravityInit is the VBD adaptive gravity initialization. It returns the
// start iterate xInit and the implicit-Euler inertial target yTarget.
func vbdGravityInit(xPrev, vPrev, aPrev []float64, h float64, g [3]float64) (xInit, yTarget []float64) {
	n := len(xPrev) / 3
	xInit = make([]float64, 3*n)
	yTarget = make([]float64, 3*n)
	gNorm := math.Max(math.Sqrt(dot3(g, g)), 1e-8)
	gHat := scale3(g, 1/gNorm)
	for i := 0; i < n; i++ {
		aProj := (aPrev[3*i]*gHat[0] + aPrev[3*i+1]*gHat[1] + aPrev[3*i+2]*gHat[2]) / gNorm
		aTilde := math.Min(math.Max(aProj, 0), 1)
		for c := 0; c < 3; c++ {
			base := xPrev[3*i+c] + h*vPrev[3*i+c]
			yTarget[3*i+c] = base + h*h*g[c]
			xInit[3*i+c] = base + aTilde*h*h*g[c]
		}
	}
	return xInit, yTarget
}

// pushOutOfCapsules returns a copy of x with the free vertices moved out of
// the capsules and above the floor by at least margin.
func pushOutOfCapsules(x []float64, fixed []bool, capA, capB, capR []float64, floorY, margin float64, passes int) []float64 {
	out := append([]float64(nil), x...)
	n := len(x) / 3
	anyFree := false
	for i := 0; i < n; i++ {
		if !fixed[i] {
			anyFree = true
			break
		}
	}
	if !anyFree {
		return out
	}
	m := len(capR)
	for pass := 0; pass < passes; pass++ {
		for i := 0; i < n; i++ {
			if fixed[i] {
				continue
			}
			p := vec3(out, int32(i))
			var maxPen float64
			var maxNormal [3]float64
			for c := 0; c < m; c++ {
				d, normal, _ := capsuleDistance(p, vec3(capA, int32(c)), vec3(capB, int32(c)), capR[c])
				if pen := margin - d; pen > maxPen {
					maxPen, maxNormal = pen, normal
				}
			}
			if maxPen > 0 {
				p = add3(p, scale3(maxNormal, maxPen))
			}
			if floorPen := margin - (p[1] - floorY); floorPen > 0 {
				p[1] += floorPen
			}
			out[3*i], out[3*i+1], out[3*i+2] = p[0], p[1], p[2]
		}
	}
	return out
}

// applyPins writes the pinned positions of the fixed vertices into x in place.
func applyPins(x []float64, mesh *Mesh, pose *Pose) {
	if !mesh.HasFixed || mesh.PinMode == PinNone {
		return
	}
	if mesh.PinMode == PinWorld {
		for i, f := range mesh.Fixed {
			if f {
				copy(x[3*i:3*i+3], mesh.Rest[3*i:3*i+3])
			}
		}
		return
	}
	anchor := pose.Pelvis
	if mesh.PinMode == PinCollar {
		anchor = pose.Collar
	}
	r := pose.RotY
	for i, f := range mesh.Fixed {
		if !f {
			continue
		}
		l := mesh.PinLocalOffset[3*i : 3*i+3]
		x[3*i] = r[0]*l[0] + r[1]*l[1] + r[2]*l[2] + anchor[0]
		x[3*i+1] = r[3]*l[0] + r[4]*l[1] + r[5]*l[2] + anchor[1]
		x[3*i+2] = r[6]*l[0] + r[7]*l[1] + r[8]*l[2] + anchor[2]
	}
}

func usesBody(mesh *Mesh) bool { return mesh.PinMode == PinCollar || mesh.PinMode == PinWaist }

// noBodyPose is the pose of garments that are not attached to the character.
func noBodyPose() Pose {
	return Pose{RotY: [9]float64{1, 0, 0, 0, 1, 0, 0, 0, 1}}
}

// SpawnOptions are the settings shared by every spawned instance.
type SpawnOptions struct {
	H                 float64 // base timestep (70% of instances; the rest use 1/120 or 1/60)
	ScaleInit         float64
	Horizons          []int // horizons to choose from
	Library           []*Mesh
	SelfContact       bool
	ContactTruncation bool
	legacyWarmStart   bool
	ContactPenalty    float64
	StiffnessScaleMax float64
	MassGradientMax   float64
	AnisoRatioMax     float64 // <=1 disables anisotropy randomization
	DtScaleMax        float64 // <=1 disables timestep randomization
	TetFraction       float64
	KHis              int // history slots; <=0 means nedo.DefaultKHis
}

// anisoScale returns a log-uniform anisotropy factor in [1, maxRatio].
func anisoScale(rng *RNG, maxRatio float64) float64 {
	if maxRatio <= 1.0 {
		return 1
	}
	return math.Pow(maxRatio, rng.Float64())
}

// randomizedDT returns base scaled log-uniformly within dtScaleMax, or fallback.
func randomizedDT(rng *RNG, base, fallback, dtScaleMax float64) float64 {
	if dtScaleMax <= 1.0 {
		return fallback
	}
	if !(base > 0) {
		base = fallback
	}
	if !(base > 0) {
		return fallback
	}
	logMax := math.Log(dtScaleMax)
	return base * math.Exp(rng.Uniform(-logMax, logMax))
}

// sampleSpawnScale returns a bracketed spawn scale.
func sampleSpawnScale(rng *RNG, scaleInit float64) float64 {
	if rng.Float64() >= 0.7 {
		return scaleInit
	}
	if scaleInit <= 1e-3 {
		return math.Pow(10, rng.Uniform(-5.0, -2.7))
	}
	return scaleInit * math.Pow(10, rng.Uniform(-1.0, 0.5))
}

// SpawnSim draws a new simulation instance: a garment from the library, a
// character motion, and randomized material and solver settings (the ranges
// of the Python spawn_sim_instance).
func SpawnSim(rng *RNG, opt SpawnOptions) (*SimInstance, error) {
	if opt.KHis <= 0 {
		opt.KHis = nedo.DefaultKHis
	}
	if len(opt.Library) == 0 {
		return nil, fmt.Errorf("nedotrain: SpawnSim needs a mesh library")
	}
	if len(opt.Horizons) == 0 {
		return nil, fmt.Errorf("nedotrain: SpawnSim needs at least one horizon")
	}
	if opt.TetFraction > 0 && rng.Float64() < opt.TetFraction {
		return spawnTetSim(rng, opt)
	}
	mesh := opt.Library[rng.Intn(len(opt.Library))]
	motion := SampleMotion(rng)

	mat := Material{
		Rho: rng.Uniform(0.1, 1.0),
		Mu:  rng.Uniform(5.0, 25.0),
		Lam: rng.Uniform(10.0, 50.0),
		KB:  math.Pow(10, rng.Uniform(-6.0, math.Log10(0.005))),
		MuF: rng.Uniform(0.1, 1.5),
		KC:  2e3, RC: 0.005, EpsV: 0.01, KSelf: 1e3, RSelf: 0.004,
	}
	kBudget := []int{10, 20, 30}[rng.Intn(3)]
	horizon := opt.Horizons[rng.Intn(len(opt.Horizons))]
	h := opt.H
	if opt.StiffnessScaleMax > 1.0 {
		if r := rng.Float64(); r >= 0.90 {
			h = 1.0 / 30.0
		} else if r >= 0.80 {
			h = 1.0 / 60.0
		} else if r >= 0.65 {
			h = 1.0 / 120.0
		}
	} else if r := rng.Float64(); r >= 0.85 {
		h = 1.0 / 60.0
	} else if r >= 0.70 {
		h = 1.0 / 120.0
	}
	h = randomizedDT(rng, opt.H, h, opt.DtScaleMax)

	n := mesh.N
	masses := make([]float64, n)
	for i := range masses {
		masses[i] = math.Max(mat.Rho*mesh.VertexArea[i], 1e-6)
	}
	if opt.StiffnessScaleMax > 1.0 {
		scale := math.Pow(opt.StiffnessScaleMax, rng.Float64())
		mat.Mu *= scale
		mat.Lam *= scale
		mat.KB *= math.Sqrt(scale)
	}
	mat.Lam *= anisoScale(rng, opt.AnisoRatioMax)
	if opt.MassGradientMax > 1.0 {
		yMin, yMax := math.Inf(1), math.Inf(-1)
		for i := 0; i < n; i++ {
			y := mesh.Rest[3*i+1]
			if y < yMin {
				yMin = y
			}
			if y > yMax {
				yMax = y
			}
		}
		ratio := math.Pow(opt.MassGradientMax, rng.Float64())
		flip := rng.Intn(2) == 1
		factors := make([]float64, n)
		var sumF float64
		for i := 0; i < n; i++ {
			t := 0.0
			if yMax > yMin {
				t = (mesh.Rest[3*i+1] - yMin) / (yMax - yMin)
			}
			if flip {
				t = 1 - t
			}
			factors[i] = 1.0 + (ratio-1.0)*t
			sumF += factors[i]
		}
		meanF := 1.0
		if n > 0 {
			meanF = sumF / float64(n)
		}
		if meanF != 0 {
			for i := range masses {
				masses[i] *= factors[i] / meanF
			}
		}
	}

	// Start the motion at a random time so garments meet a moving body.
	t0 := rng.Uniform(0.0, 2.0)
	body := usesBody(mesh)
	pose0, pose1 := noBodyPose(), noBodyPose()
	if body {
		pose0 = motion.Evaluate(t0)
		pose1 = motion.Evaluate(t0 + h)
	}

	xPrev := make([]float64, 3*n)
	vPrev := make([]float64, 3*n)
	if body {
		anchor0, anchor1 := pose0.Pelvis, pose1.Pelvis
		if mesh.PinMode == PinCollar {
			anchor0, anchor1 = pose0.Collar, pose1.Collar
		}
		r := pose0.RotY
		vel := scale3(sub3(anchor1, anchor0), 1/math.Max(h, 1e-6))
		for i := 0; i < n; i++ {
			l := mesh.PinLocalOffset[3*i : 3*i+3]
			xPrev[3*i] = r[0]*l[0] + r[1]*l[1] + r[2]*l[2] + anchor0[0]
			xPrev[3*i+1] = r[3]*l[0] + r[4]*l[1] + r[5]*l[2] + anchor0[1]
			xPrev[3*i+2] = r[6]*l[0] + r[7]*l[1] + r[8]*l[2] + anchor0[2]
			vPrev[3*i], vPrev[3*i+1], vPrev[3*i+2] = vel[0], vel[1], vel[2]
		}
	} else {
		copy(xPrev, mesh.Rest)
	}

	// Smooth low-frequency drape perturbation (1 mm to 3.5 cm) on free vertices.
	pertAmp := math.Pow(10, rng.Uniform(-3.0, -1.45))
	var freq, phase, dir [3]float64
	for c := range freq {
		freq[c] = rng.Uniform(1.5, 5.0)
	}
	for c := range phase {
		phase[c] = rng.Uniform(0.0, 2*math.Pi)
	}
	for c := range dir {
		dir[c] = rng.Normal()
	}
	dir = scale3(dir, 1/(math.Sqrt(dot3(dir, dir))+1e-8))
	for i := 0; i < n; i++ {
		if mesh.Fixed[i] {
			continue
		}
		var arg float64
		for c := 0; c < 3; c++ {
			arg += xPrev[3*i+c]*freq[c] + phase[c]
		}
		wave := pertAmp * math.Sin(arg)
		for c := 0; c < 3; c++ {
			xPrev[3*i+c] += wave * dir[c]
		}
	}
	xPrev = pushOutOfCapsules(xPrev, mesh.Fixed, pose0.CapA, pose0.CapB, pose0.CapR, 0, mat.RC+0.004, 3)

	aPrev := make([]float64, 3*n)
	xInit, yTarget := vbdGravityInit(xPrev, vPrev, aPrev, h, Gravity)
	applyPins(xInit, mesh, &pose1)
	applyPins(yTarget, mesh, &pose1)
	if opt.ContactTruncation && !opt.legacyWarmStart {
		recoverWarmStart(xPrev, xInit, mesh.Fixed, pose0.CapA, pose0.CapB, pose1.CapA, pose1.CapB, pose1.CapR, 0)
	}

	ctx := BuildContact(xPrev, xInit, pose0.CapA, pose0.CapB, pose1.CapA, pose1.CapB, pose0.CapR, 0, mat, mesh, opt.SelfContact, rng)
	gInit := make([]float64, 3*n)

	// Randomize the start scale so the scale head learns to grow and to shrink.
	sSpawn := sampleSpawnScale(rng, opt.ScaleInit)

	inst := &SimInstance{
		contactTruncation: opt.ContactTruncation,
		legacyWarmStart:   opt.legacyWarmStart,
		contactPenalty:    opt.ContactPenalty,
		Mesh:              mesh, Motion: motion, Mat: mat, Masses: masses,
		H: h, KBudget: kBudget, Horizon: horizon, T0: t0,
		XPrev: xPrev, VPrev: vPrev, APrev: aPrev,
		XCurr: xInit, YTarget: yTarget, GCurr: gInit,
		GHist:  make([]float32, opt.KHis*3*n),
		DXHist: make([]float32, opt.KHis*3*n),
		SPrev:  float32(sSpawn),
		Ctx:    ctx, CapACur: pose1.CapA, CapBCur: pose1.CapB, CapR: pose0.CapR,
	}
	inst.ECurr = evalInstanceEnergyGrad(inst, gInit, xInit)
	return inst, nil
}

// Advance moves the instance from timestep t to t+1: it derives the new
// velocity and acceleration, takes the VBD gravity start iterate, re-pins the
// garment to the moving character, and rebuilds the lagged contact context.
// History and step scale carry over.
func (s *SimInstance) Advance(selfContact bool, rng *RNG) {
	n := s.Mesh.N
	vNew := make([]float64, 3*n)
	aNew := make([]float64, 3*n)
	for i := range vNew {
		v := (s.XCurr[i] - s.XPrev[i]) / s.H
		v = math.Min(math.Max(v, -25), 25) // mild cap against exploding pool states
		vNew[i] = v
		aNew[i] = (v - s.VPrev[i]) / s.H
	}
	s.XPrev, s.VPrev, s.APrev = s.XCurr, vNew, aNew
	s.TStep++
	s.KIter = 0

	tNext := s.T0 + float64(s.TStep+1)*s.H
	pose := noBodyPose()
	capAPrev, capBPrev := s.CapACur, s.CapBCur
	if usesBody(s.Mesh) {
		pose = s.Motion.Evaluate(tNext)
		s.CapACur, s.CapBCur = pose.CapA, pose.CapB
	}

	xInit, yTarget := vbdGravityInit(s.XPrev, s.VPrev, s.APrev, s.H, Gravity)
	applyPins(xInit, s.Mesh, &pose)
	applyPins(yTarget, s.Mesh, &pose)
	if s.Tet == nil && s.contactTruncation && !s.legacyWarmStart {
		recoverWarmStart(s.XPrev, xInit, s.Mesh.Fixed, capAPrev, capBPrev, s.CapACur, s.CapBCur, s.CapR, s.FloorY)
	}
	s.XCurr, s.YTarget = xInit, yTarget
	s.SPrev = min(max(s.SPrev, 1e-6), 1.0)
	if s.Tet != nil {
		s.Ctx = nil
	} else {
		s.Ctx = BuildContact(s.XPrev, s.XCurr, capAPrev, capBPrev, s.CapACur, s.CapBCur, s.CapR, s.FloorY, s.Mat, s.Mesh, selfContact, rng)
	}
	s.GCurr = make([]float64, 3*n)
	s.ECurr = evalInstanceEnergyGrad(s, s.GCurr, s.XCurr)
}

// spawnTetSim draws a volumetric instance.
func spawnTetSim(rng *RNG, opt SpawnOptions) (*SimInstance, error) {
	if opt.KHis <= 0 {
		opt.KHis = nedo.DefaultKHis
	}
	nx := 3 + rng.Intn(2)
	ny := 3 + rng.Intn(2)
	nz := 5 + rng.Intn(4)
	tet, err := buildTetBar(nx, ny, nz)
	if err != nil {
		return nil, err
	}
	fixed := make([]bool, tet.N)
	for i := range fixed {
		if tet.Rest[3*i+2] <= 1e-9 {
			fixed[i] = true
		}
	}
	mesh := &Mesh{Name: "tet:bar", N: tet.N, Rest: tet.Rest, RowPtr: tet.RowPtr, ColIdx: tet.ColIdx, Fixed: fixed, HasFixed: true, PinMode: PinWorld}
	mu := math.Pow(10, rng.Uniform(3.0, 5.0))
	if opt.StiffnessScaleMax > 1.0 {
		mu *= math.Pow(opt.StiffnessScaleMax, rng.Float64())
	}
	lam := rng.Uniform(2.0, 4.0) * mu
	lam *= anisoScale(rng, opt.AnisoRatioMax)
	kBudget := []int{10, 20, 30}[rng.Intn(3)]
	horizon := opt.Horizons[rng.Intn(len(opt.Horizons))]
	h := opt.H
	if opt.StiffnessScaleMax > 1.0 {
		if r := rng.Float64(); r >= 0.90 {
			h = 1.0 / 30.0
		} else if r >= 0.80 {
			h = 1.0 / 60.0
		} else if r >= 0.65 {
			h = 1.0 / 120.0
		}
	} else if r := rng.Float64(); r >= 0.85 {
		h = 1.0 / 60.0
	} else if r >= 0.70 {
		h = 1.0 / 120.0
	}
	h = randomizedDT(rng, opt.H, h, opt.DtScaleMax)
	twist := rng.Uniform(-math.Pi/2, math.Pi/2)
	waveAmp := rng.Uniform(0.005, 0.02)
	xPrev := append([]float64(nil), tet.Rest...)
	for i := 0; i < tet.N; i++ {
		if fixed[i] {
			continue
		}
		z := tet.Rest[3*i+2]
		angle := twist * z
		cosA, sinA := math.Cos(angle), math.Sin(angle)
		x, y := tet.Rest[3*i], tet.Rest[3*i+1]
		xPrev[3*i] = x*cosA - y*sinA + waveAmp*math.Sin(2*math.Pi*z)
		xPrev[3*i+1] = x*sinA + y*cosA + 0.5*waveAmp*math.Cos(2*math.Pi*z)
		xPrev[3*i+2] = z
	}
	vPrev := make([]float64, 3*tet.N)
	aPrev := make([]float64, 3*tet.N)
	xInit, yTarget := vbdGravityInit(xPrev, vPrev, aPrev, h, Gravity)
	pose := noBodyPose()
	applyPins(xInit, mesh, &pose)
	applyPins(yTarget, mesh, &pose)
	gInit := make([]float64, 3*tet.N)
	eInit := TetEnergyGrad(gInit, xInit, yTarget, tet, mu, lam, h, fixed)
	sSpawn := sampleSpawnScale(rng, opt.ScaleInit)
	return &SimInstance{
		contactTruncation: false,
		legacyWarmStart:   opt.legacyWarmStart,
		contactPenalty:    opt.ContactPenalty,
		Mesh:              mesh, Tet: tet, TetMu: mu, TetLam: lam,
		Mat:    Material{Rho: 1000.0, Mu: mu, Lam: lam},
		Masses: append([]float64(nil), tet.Mass...),
		H: h, KBudget: kBudget, Horizon: horizon,
		XPrev: xPrev, VPrev: vPrev, APrev: aPrev,
		XCurr: xInit, YTarget: yTarget, ECurr: eInit, GCurr: gInit,
		GHist:  make([]float32, opt.KHis*3*tet.N),
		DXHist: make([]float32, opt.KHis*3*tet.N),
		SPrev:  float32(sSpawn),
	}, nil
}
