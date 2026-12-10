package nedotrain

import (
	"bufio"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// Procedural garment generators. This file ports section 4 of
// scripts/colab/train_nedo.py with the same constants, formulas, and order of
// random draws. The Python computes in float32; this port uses float64.

// linspace returns n evenly spaced values from a to b. With endpoint false the
// last value b is excluded, as in numpy.
func linspace(a, b float64, n int, endpoint bool) []float64 {
	out := make([]float64, n)
	div := float64(n)
	if endpoint {
		div = float64(n - 1)
	}
	if n == 1 {
		out[0] = a
		return out
	}
	step := (b - a) / div
	for i := range out {
		out[i] = a + step*float64(i)
	}
	if endpoint {
		out[n-1] = b
	}
	return out
}

// meshgrid2 returns two [nv*nu] arrays aa[iv*nu+iu] = us[iu], ss[iv*nu+iu] = vs[iv].
func meshgrid2(us, vs []float64) (aa, ss []float64) {
	nu, nv := len(us), len(vs)
	aa = make([]float64, nu*nv)
	ss = make([]float64, nu*nv)
	for iv := 0; iv < nv; iv++ {
		for iu := 0; iu < nu; iu++ {
			aa[iv*nu+iu] = us[iu]
			ss[iv*nu+iu] = vs[iv]
		}
	}
	return aa, ss
}

// jitterInterior adds uniform(-amp, amp) noise to arr[1:nv-1, c0:nu-c0] in
// row-major draw order. c0 is 1 to skip the first and last column, 0 to keep all.
func jitterInterior(rng *RNG, arr []float64, nu, nv, c0 int, amp float64) {
	for iv := 1; iv < nv-1; iv++ {
		for iu := c0; iu < nu-c0; iu++ {
			arr[iv*nu+iu] += rng.Uniform(-amp, amp)
		}
	}
}

func chooseGridDims(rng *RNG, minVerts, maxVerts int, aspect float64) (nu, nv int) {
	target := rng.IntRange(minVerts, maxVerts+1)
	nu = int(math.RoundToEven(math.Sqrt(float64(target) * aspect)))
	if nu < 8 {
		nu = 8
	}
	d := nu
	if d < 1 {
		d = 1
	}
	nv = int(math.RoundToEven(float64(target) / float64(d)))
	if nv < 8 {
		nv = 8
	}
	for nu*nv > maxVerts && max(nu, nv) > 8 {
		if nu >= nv {
			nu--
		} else {
			nv--
		}
	}
	return nu, nv
}

func packXYZ(x, y, z []float64) []float64 {
	out := make([]float64, 3*len(x))
	for i := range x {
		out[3*i], out[3*i+1], out[3*i+2] = x[i], y[i], z[i]
	}
	return out
}

// GenerateSheetOrBanner builds a hanging sheet, or a banner when banner is set.
func GenerateSheetOrBanner(rng *RNG, minVerts, maxVerts int, irregular, banner bool) (*Mesh, error) {
	var aspect float64
	if banner {
		aspect = rng.Uniform(0.55, 0.85)
	} else {
		aspect = rng.Uniform(0.8, 1.3)
	}
	nu, nv := chooseGridDims(rng, minVerts, maxVerts, aspect)
	width := rng.Uniform(0.6, 1.3)
	height := width / aspect

	us := linspace(-0.5*width, 0.5*width, nu, true)
	vs := linspace(0, height, nv, true)
	uu, vv := meshgrid2(us, vs)

	if irregular {
		du := width / float64(max(nu-1, 1))
		dv := height / float64(max(nv-1, 1))
		ju := make([]float64, nu*nv)
		jv := make([]float64, nu*nv)
		for i := range ju {
			ju[i] = rng.Uniform(-0.22*du, 0.22*du)
		}
		for i := range jv {
			jv[i] = rng.Uniform(-0.22*dv, 0.22*dv)
		}
		for iv := 0; iv < nv; iv++ {
			ju[iv*nu] = 0
			ju[iv*nu+nu-1] = 0
		}
		for iu := 0; iu < nu; iu++ {
			jv[iu] = 0
			jv[(nv-1)*nu+iu] = 0
		}
		for i := range uu {
			uu[i] += ju[i]
			vv[i] += jv[i]
		}
	}

	vsLast := vs[nv-1]
	height = math.Min(height, 1.55)
	baseY := math.Max(height+0.15, rng.Uniform(1.3, 1.8))
	n := nu * nv
	x := make([]float64, n)
	y := make([]float64, n)
	z := make([]float64, n)
	scale := height / math.Max(vsLast, 1e-6)
	for i := 0; i < n; i++ {
		x[i] = uu[i]
		y[i] = baseY - vv[i]*scale
	}
	for i := 0; i < n; i++ {
		z[i] = 0.015*math.Sin(3.0*uu[i]/math.Max(width, 0.1)) + rng.Uniform(-0.003, 0.003)
	}
	tris := TriangulateGrid(nu, nv, false, rng, irregular)

	fixed := make([]bool, n)
	if banner {
		for i := 0; i < nu; i++ {
			fixed[i] = true
		}
	} else {
		fixed[0] = true
		fixed[nu-1] = true
		if rng.Float64() < 0.35 {
			fixed[nu/2] = true
		}
	}
	name := "sheet"
	if banner {
		name = "banner"
	}
	return NewMesh(name, packXYZ(x, y, z), tris, fixed, PinWorld, [3]float64{0, baseY, 0}, true)
}

func pinTopRow(nu, nv int) []bool {
	fixed := make([]bool, nu*nv)
	for i := 0; i < nu; i++ {
		fixed[i] = true
	}
	return fixed
}

// GenerateCape builds a cape hanging behind the character from the collar.
func GenerateCape(rng *RNG, minVerts, maxVerts int) (*Mesh, error) {
	nu, nv := chooseGridDims(rng, minVerts, maxVerts, 0.85)
	length := rng.Uniform(0.75, 1.15)
	topRadius := rng.Uniform(0.22, 0.27)
	botRadius := topRadius + rng.Uniform(0.18, 0.35)
	arcHalf := rng.Uniform(0.55*math.Pi, 0.72*math.Pi)

	sVals := linspace(0, 1, nv, true)
	aVals := linspace(-arcHalf, arcHalf, nu, true)
	aa, ss := meshgrid2(aVals, sVals)

	da := (2.0 * arcHalf) / float64(max(nu-1, 1))
	ds := 1.0 / float64(max(nv-1, 1))
	jitterInterior(rng, aa, nu, nv, 1, 0.2*da)
	jitterInterior(rng, ss, nu, nv, 1, 0.2*ds)

	const collarY = 1.44
	n := nu * nv
	x := make([]float64, n)
	y := make([]float64, n)
	z := make([]float64, n)
	for i := 0; i < n; i++ {
		r := topRadius + (botRadius-topRadius)*ss[i]
		x[i] = r * math.Sin(aa[i])
		y[i] = collarY - length*ss[i]
		z[i] = -r*math.Cos(aa[i]) - 0.04
	}
	tris := TriangulateGrid(nu, nv, false, rng, true)
	return NewMesh("cape", packXYZ(x, y, z), tris, pinTopRow(nu, nv), PinCollar, [3]float64{0, collarY, 0}, true)
}

// ringGrid builds the angle and parameter grids of a closed tube, with the
// interior rows jittered (0.18 of a cell) in the same draw order as Python.
func ringGrid(rng *RNG, nu, nv int) (aa, ss []float64) {
	angles := linspace(0, 2.0*math.Pi, nu, false)
	sVals := linspace(0, 1, nv, true)
	aa, ss = meshgrid2(angles, sVals)
	da := (2.0 * math.Pi) / float64(max(nu, 1))
	ds := 1.0 / float64(max(nv-1, 1))
	jitterInterior(rng, aa, nu, nv, 0, 0.18*da)
	jitterInterior(rng, ss, nu, nv, 0, 0.18*ds)
	return aa, ss
}

// GenerateSkirt builds a pleated skirt pinned to the pelvis.
func GenerateSkirt(rng *RNG, minVerts, maxVerts int) (*Mesh, error) {
	nu, nv := chooseGridDims(rng, minVerts, maxVerts, 1.6)
	length := rng.Uniform(0.45, 0.85)
	waistR := rng.Uniform(0.22, 0.26)
	hemR := waistR + rng.Uniform(0.14, 0.34)
	const waistY = 0.96

	aa, ss := ringGrid(rng, nu, nv)
	pleatFreq := float64(rng.IntRange(4, 10))
	pleatAmp := rng.Uniform(0.0, 0.025)
	n := nu * nv
	x := make([]float64, n)
	y := make([]float64, n)
	z := make([]float64, n)
	for i := 0; i < n; i++ {
		r := waistR + (hemR-waistR)*ss[i] + pleatAmp*ss[i]*math.Sin(pleatFreq*aa[i])
		x[i] = r * math.Cos(aa[i])
		y[i] = waistY - length*ss[i]
		z[i] = r * math.Sin(aa[i])
	}
	tris := TriangulateGrid(nu, nv, true, rng, true)
	return NewMesh("skirt", packXYZ(x, y, z), tris, pinTopRow(nu, nv), PinWaist, [3]float64{0, waistY, 0}, true)
}

// GenerateDressOrTunic builds a dress (long) or tunic (short) pinned at the collar.
func GenerateDressOrTunic(rng *RNG, minVerts, maxVerts int, dress bool) (*Mesh, error) {
	nu, nv := chooseGridDims(rng, minVerts, maxVerts, 1.2)
	var length float64
	if dress {
		length = rng.Uniform(0.90, 1.18)
	} else {
		length = rng.Uniform(0.58, 0.80)
	}
	const shoulderY = 1.42
	topR := rng.Uniform(0.165, 0.195)
	waistR := rng.Uniform(0.165, 0.195)
	var hemR float64
	if dress {
		hemR = topR + rng.Uniform(0.16, 0.34)
	} else {
		hemR = topR + rng.Uniform(0.06, 0.15)
	}

	aa, ss := ringGrid(rng, nu, nv)
	const waistS = 0.42
	n := nu * nv
	x := make([]float64, n)
	y := make([]float64, n)
	z := make([]float64, n)
	for i := 0; i < n; i++ {
		var r float64
		if ss[i] < waistS {
			r = topR + (waistR-topR)*(ss[i]/waistS)
		} else {
			r = waistR + (hemR-waistR)*((ss[i]-waistS)/(1.0-waistS))
		}
		x[i] = r * 1.05 * math.Cos(aa[i])
		y[i] = shoulderY - length*ss[i]
		z[i] = r * 0.95 * math.Sin(aa[i])
	}
	tris := TriangulateGrid(nu, nv, true, rng, true)
	name := "tunic"
	if dress {
		name = "dress"
	}
	return NewMesh(name, packXYZ(x, y, z), tris, pinTopRow(nu, nv), PinCollar, [3]float64{0, shoulderY, 0}, true)
}

// GeneratePoncho builds a draped cone pinned at the collar.
func GeneratePoncho(rng *RNG, minVerts, maxVerts int) (*Mesh, error) {
	nu, nv := chooseGridDims(rng, minVerts, maxVerts, 1.5)
	neckR := rng.Uniform(0.16, 0.19)
	outerR := rng.Uniform(0.62, 0.85)
	const collarY = 1.50
	dropH := rng.Uniform(0.40, 0.56)

	aa, ss := ringGrid(rng, nu, nv)
	n := nu * nv
	x := make([]float64, n)
	y := make([]float64, n)
	z := make([]float64, n)
	for i := 0; i < n; i++ {
		r := neckR + (outerR-neckR)*ss[i]
		x[i] = r * math.Cos(aa[i])
		y[i] = collarY - dropH*math.Pow(ss[i], 1.75)
		z[i] = r * math.Sin(aa[i])
	}
	tris := TriangulateGrid(nu, nv, true, rng, true)
	return NewMesh("poncho", packXYZ(x, y, z), tris, pinTopRow(nu, nv), PinCollar, [3]float64{0, collarY, 0}, true)
}

// LoadOBJGarment loads a Wavefront .obj triangle or quad garment. It returns an
// error when the file cannot be read, a vertex or face is malformed, or the
// mesh has fewer than 16 vertices or 16 triangles.
func LoadOBJGarment(path string) (*Mesh, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var verts []float64
	var tris []int32
	nVerts := 0
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<26)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		switch {
		case strings.HasPrefix(line, "v "):
			parts := strings.Fields(line)
			if len(parts) >= 4 {
				for c := 1; c <= 3; c++ {
					v, err := strconv.ParseFloat(parts[c], 64)
					if err != nil {
						return nil, fmt.Errorf("nedotrain: %s: bad vertex %q: %w", path, line, err)
					}
					verts = append(verts, v)
				}
				nVerts++
			}
		case strings.HasPrefix(line, "f "):
			parts := strings.Fields(line)[1:]
			idxs := make([]int32, 0, len(parts))
			for _, p := range parts {
				head, _, _ := strings.Cut(p, "/")
				raw, err := strconv.Atoi(head)
				if err != nil {
					return nil, fmt.Errorf("nedotrain: %s: bad face index %q: %w", path, p, err)
				}
				if raw > 0 {
					idxs = append(idxs, int32(raw-1))
				} else {
					idxs = append(idxs, int32(nVerts+raw))
				}
			}
			for k := 1; k+1 < len(idxs); k++ {
				tris = append(tris, idxs[0], idxs[k], idxs[k+1])
			}
		}
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if nVerts < 16 || len(tris)/3 < 16 {
		return nil, fmt.Errorf("nedotrain: %s: need at least 16 vertices and 16 triangles, got %d and %d", path, nVerts, len(tris)/3)
	}

	// Normalize the bounding box to 0.9 m, centered.
	vmin := [3]float64{math.Inf(1), math.Inf(1), math.Inf(1)}
	vmax := [3]float64{math.Inf(-1), math.Inf(-1), math.Inf(-1)}
	for i := 0; i < nVerts; i++ {
		for c := 0; c < 3; c++ {
			vmin[c] = math.Min(vmin[c], verts[3*i+c])
			vmax[c] = math.Max(vmax[c], verts[3*i+c])
		}
	}
	span := math.Max(vmax[0]-vmin[0], math.Max(vmax[1]-vmin[1], vmax[2]-vmin[2]))
	if span > 1e-6 {
		for i := 0; i < nVerts; i++ {
			for c := 0; c < 3; c++ {
				verts[3*i+c] = (verts[3*i+c] - 0.5*(vmin[c]+vmax[c])) * (0.9 / span)
			}
		}
	}
	yMax := math.Inf(-1)
	for i := 0; i < nVerts; i++ {
		yMax = math.Max(yMax, verts[3*i+1])
	}
	shift := 1.05 - (yMax - 1.44)
	yMax, yMin := math.Inf(-1), math.Inf(1)
	for i := 0; i < nVerts; i++ {
		verts[3*i+1] += shift
		yMax = math.Max(yMax, verts[3*i+1])
		yMin = math.Min(yMin, verts[3*i+1])
	}
	thresh := yMax - 0.03*math.Max(yMax-yMin, 1e-3)
	fixed := make([]bool, nVerts)
	for i := range fixed {
		fixed[i] = verts[3*i+1] >= thresh
	}
	stem := strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
	return NewMesh("obj:"+stem, verts, tris, fixed, PinCollar, [3]float64{0, yMax, 0}, false)
}

// SampleGarment draws one garment: with probability 0.25 a custom OBJ when any
// exist, otherwise a procedural kind chosen uniformly.
func SampleGarment(rng *RNG, minVerts, maxVerts int, customObjs []*Mesh) (*Mesh, error) {
	if len(customObjs) > 0 && rng.Float64() < 0.25 {
		return customObjs[rng.Intn(len(customObjs))], nil
	}
	switch rng.Intn(7) {
	case 0:
		return GenerateCape(rng, minVerts, maxVerts)
	case 1:
		return GeneratePoncho(rng, minVerts, maxVerts)
	case 2:
		return GenerateSkirt(rng, minVerts, maxVerts)
	case 3:
		return GenerateDressOrTunic(rng, minVerts, maxVerts, true)
	case 4:
		return GenerateDressOrTunic(rng, minVerts, maxVerts, false)
	case 5:
		return GenerateSheetOrBanner(rng, minVerts, maxVerts, true, true)
	default:
		return GenerateSheetOrBanner(rng, minVerts, maxVerts, true, false)
	}
}
