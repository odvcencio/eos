package nedotrain

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// The fixtures in testdata/ are written by scripts/colab/nedo_parity_oracle.py
// from the PyTorch reference scripts/colab/train_nedo.py.

func parLoad(t *testing.T, name string, v any) {
	t.Helper()
	path := filepath.Join("testdata", name)
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("fixture %s missing: %v (run scripts/colab/nedo_parity_oracle.py)", path, err)
	}
	if err := json.Unmarshal(data, v); err != nil {
		t.Fatalf("decode %s: %v", path, err)
	}
}

func parI32(xs []int) []int32 {
	out := make([]int32, len(xs))
	for i, v := range xs {
		out[i] = int32(v)
	}
	return out
}

func parBool(xs []int) []bool {
	out := make([]bool, len(xs))
	for i, v := range xs {
		out[i] = v != 0
	}
	return out
}

// parRelErr returns |got-want| / max(|want|, floor).
func parRelErr(got, want, floor float64) float64 {
	return math.Abs(got-want) / math.Max(math.Abs(want), floor)
}

// parCompare checks a vs b element-wise with relative tolerance tol (floor
// guards values near zero) and returns the largest observed error.
func parCompare(t *testing.T, what string, got, want []float64, tol, floor float64) float64 {
	t.Helper()
	if len(got) != len(want) {
		t.Errorf("%s: length %d, want %d", what, len(got), len(want))
		return math.Inf(1)
	}
	var worst float64
	worstAt := -1
	for i := range got {
		e := parRelErr(got[i], want[i], floor)
		if e > worst || math.IsNaN(e) {
			worst, worstAt = e, i
		}
	}
	if worst > tol || math.IsNaN(worst) {
		t.Errorf("%s: worst relative error %.3e at [%d] (got %.12g, want %.12g), tolerance %.1e",
			what, worst, worstAt, got[worstAt], want[worstAt], tol)
	}
	return worst
}

// parCompareGrad checks max|a-b| <= tol * max(1, max|b|).
func parCompareGrad(t *testing.T, what string, got, want []float64, tol float64) float64 {
	t.Helper()
	if len(got) != len(want) {
		t.Errorf("%s: length %d, want %d", what, len(got), len(want))
		return math.Inf(1)
	}
	scale := 1.0
	for _, v := range want {
		scale = math.Max(scale, math.Abs(v))
	}
	var worst float64
	worstAt := -1
	for i := range got {
		d := math.Abs(got[i] - want[i])
		if d > worst || math.IsNaN(d) {
			worst, worstAt = d, i
		}
	}
	if worst > tol*scale || math.IsNaN(worst) {
		t.Errorf("%s: max abs diff %.3e at [%d] (got %.12g, want %.12g), allowed %.3e",
			what, worst, worstAt, got[worstAt], want[worstAt], tol*scale)
	}
	return worst / scale
}

type parMeshFixture struct {
	Name           string    `json:"name"`
	Rest           []float64 `json:"rest"`
	Tris           []int     `json:"tris"`
	Fixed          []int     `json:"fixed"`
	PinMode        string    `json:"pin_mode"`
	PinOrigin      []float64 `json:"pin_origin"`
	Bm00           []float64 `json:"bm00"`
	Bm01           []float64 `json:"bm01"`
	Bm11           []float64 `json:"bm11"`
	TriAreas       []float64 `json:"tri_areas"`
	VertexArea     []float64 `json:"vertex_area"`
	Hinges         []int     `json:"hinges"`
	HingeWeight    []float64 `json:"hinge_weight"`
	HingeRestAngle []float64 `json:"hinge_rest_angle"`
	RowPtr         []int     `json:"row_ptr"`
	ColIdx         []int     `json:"col_idx"`
}

func (f *parMeshFixture) build(flatRest bool) (*Mesh, error) {
	var origin [3]float64
	copy(origin[:], f.PinOrigin)
	return NewMesh(f.Name, f.Rest, parI32(f.Tris), parBool(f.Fixed), f.PinMode, origin, flatRest)
}

func TestMeshPrecomputeParity(t *testing.T) {
	var fixtures []parMeshFixture
	parLoad(t, "mesh_precompute.json", &fixtures)
	if len(fixtures) != 3 {
		t.Fatalf("got %d meshes, want 3", len(fixtures))
	}
	// Python precomputes in float32, Go in float64.
	const tol = 2e-5
	for idx, f := range fixtures {
		t.Run(f.Name, func(t *testing.T) {
			m, err := f.build(idx != 2)
			if err != nil {
				t.Fatal(err)
			}
			var worst float64
			upd := func(e float64) { worst = math.Max(worst, e) }
			upd(parCompare(t, "Bm00", m.Bm00, f.Bm00, tol, 1e-12))
			upd(parCompare(t, "Bm01", m.Bm01, f.Bm01, tol, 1e-12))
			upd(parCompare(t, "Bm11", m.Bm11, f.Bm11, tol, 1e-12))
			upd(parCompare(t, "TriArea", m.TriArea, f.TriAreas, tol, 1e-12))
			upd(parCompare(t, "VertexArea", m.VertexArea, f.VertexArea, tol, 1e-12))
			upd(parCompare(t, "HingeWeight", m.HingeWeight, f.HingeWeight, tol, 1e-12))
			// Angles near zero have no meaningful relative error: use 1 rad as the floor.
			upd(parCompare(t, "HingeRest", m.HingeRest, f.HingeRestAngle, tol, 1))

			if idx == 2 {
				var maxAngle float64
				for _, a := range m.HingeRest {
					maxAngle = math.Max(maxAngle, math.Abs(a))
				}
				if maxAngle < 1e-3 {
					t.Errorf("non-flat mesh has max |rest angle| %.3e, expected a bent rest shape", maxAngle)
				}
			}

			if len(m.RowPtr) != len(f.RowPtr) || len(m.ColIdx) != len(f.ColIdx) {
				t.Fatalf("CSR sizes: row_ptr %d/%d, col_idx %d/%d", len(m.RowPtr), len(f.RowPtr), len(m.ColIdx), len(f.ColIdx))
			}
			for i := range f.RowPtr {
				if int(m.RowPtr[i]) != f.RowPtr[i] {
					t.Fatalf("RowPtr[%d] = %d, want %d", i, m.RowPtr[i], f.RowPtr[i])
				}
			}
			for i := range f.ColIdx {
				if int(m.ColIdx[i]) != f.ColIdx[i] {
					t.Fatalf("ColIdx[%d] = %d, want %d", i, m.ColIdx[i], f.ColIdx[i])
				}
			}

			parCheckHinges(t, m.Hinges, f.Hinges)
			t.Logf("%s: N=%d T=%d hinges=%d worst relative error %.3e", f.Name, m.N, len(m.Tris)/3, len(m.Hinges)/4, worst)
		})
	}
}

// parCheckHinges requires the exact hinge list. When only the order differs it
// says so, because every per-hinge array then differs by the same permutation.
func parCheckHinges(t *testing.T, got []int32, want []int) {
	t.Helper()
	if len(got) != len(want) {
		t.Errorf("Hinges: %d entries, want %d", len(got), len(want))
		return
	}
	first := -1
	for i := range want {
		if int(got[i]) != want[i] {
			first = i
			break
		}
	}
	if first < 0 {
		return
	}
	set := make(map[[4]int]int)
	for k := 0; k+4 <= len(want); k += 4 {
		set[[4]int{want[k], want[k+1], want[k+2], want[k+3]}]++
	}
	for k := 0; k+4 <= len(got); k += 4 {
		set[[4]int{int(got[k]), int(got[k+1]), int(got[k+2]), int(got[k+3])}]--
	}
	same := true
	for _, c := range set {
		if c != 0 {
			same = false
		}
	}
	if same {
		t.Errorf("Hinges: same set of hinges but a different ORDER (first difference at entry %d, hinge %d)", first, first/4)
	} else {
		t.Errorf("Hinges: different hinge set (first difference at entry %d, hinge %d)", first, first/4)
	}
}

type parMaterial struct {
	Rho   float64 `json:"rho"`
	Mu    float64 `json:"mu"`
	Lam   float64 `json:"lam"`
	KB    float64 `json:"k_b"`
	MuF   float64 `json:"mu_f"`
	KC    float64 `json:"k_c"`
	RC    float64 `json:"r_c"`
	EpsV  float64 `json:"eps_v"`
	KSelf float64 `json:"k_self"`
	RSelf float64 `json:"r_self"`
}

func (m parMaterial) material() Material {
	return Material{Rho: m.Rho, Mu: m.Mu, Lam: m.Lam, KB: m.KB, MuF: m.MuF, KC: m.KC, RC: m.RC, EpsV: m.EpsV, KSelf: m.KSelf, RSelf: m.RSelf}
}

type parClothCase struct {
	Kind        string      `json:"kind"`
	MeshIdx     int         `json:"mesh"`
	H           float64     `json:"h"`
	Material    parMaterial `json:"material"`
	Masses      []float64   `json:"masses"`
	X           []float64   `json:"x"`
	YTarget     []float64   `json:"y_target"`
	CapA        []float64   `json:"cap_a"`
	CapB        []float64   `json:"cap_b"`
	CapR        []float64   `json:"cap_r"`
	FloorY      float64     `json:"floor_y"`
	FricVIdx    []int       `json:"fric_v_idx"`
	FricNormal  []float64   `json:"fric_normal"`
	FricN       []float64   `json:"fric_N"`
	FricRefDisp []float64   `json:"fric_ref_disp"`
	SelfPairs   []int       `json:"self_pairs"`
	Energy      float64     `json:"energy"`
	Grad        []float64   `json:"grad"`
	EnergyAuto  float64     `json:"energy_autograd"`
	GradAuto    []float64   `json:"grad_autograd"`
	EnergyNoCtx float64     `json:"energy_no_ctx"`
	GradNoCtx   []float64   `json:"grad_no_ctx"`
}

type parClothFile struct {
	Cases []parClothCase `json:"cases"`
}

// parClothMesh builds the Go mesh of fixture mesh idx and overwrites the
// float32-derived precompute with the Python values, so a comparison isolates
// the energy code from the precompute code.
func parClothMesh(t *testing.T, meshes []parMeshFixture, idx int) *Mesh {
	t.Helper()
	f := &meshes[idx]
	m, err := f.build(idx != 2)
	if err != nil {
		t.Fatal(err)
	}
	m.Bm00, m.Bm01, m.Bm11 = f.Bm00, f.Bm01, f.Bm11
	m.TriArea, m.VertexArea = f.TriAreas, f.VertexArea
	m.HingeWeight, m.HingeRest = f.HingeWeight, f.HingeRestAngle
	m.Hinges = parI32(f.Hinges)
	return m
}

func (c *parClothCase) contact() *Contact {
	return &Contact{
		CapA: c.CapA, CapB: c.CapB, CapR: c.CapR, FloorY: c.FloorY,
		FricV: parI32(c.FricVIdx), FricNormal: c.FricNormal, FricN: c.FricN, FricRef: c.FricRefDisp,
		SelfPairs: parI32(c.SelfPairs),
	}
}

func TestClothEnergyGradParity(t *testing.T) {
	var meshes []parMeshFixture
	var file parClothFile
	parLoad(t, "mesh_precompute.json", &meshes)
	parLoad(t, "cloth_energy.json", &file)
	if len(file.Cases) != 3 {
		t.Fatalf("got %d cases, want 3", len(file.Cases))
	}
	for ci := range file.Cases {
		c := &file.Cases[ci]
		t.Run(fmt.Sprintf("%d_%s", ci, c.Kind), func(t *testing.T) {
			mesh := parClothMesh(t, meshes, c.MeshIdx)
			mat := c.Material.material()
			ctx := c.contact()
			n := mesh.N
			if len(c.X) != 3*n || len(c.Masses) != n {
				t.Fatalf("fixture size mismatch: x %d, masses %d, N %d", len(c.X), len(c.Masses), n)
			}

			grad := make([]float64, 3*n)
			e := ClothEnergyGrad(grad, c.X, c.YTarget, c.Masses, mesh, mat, c.H, ctx)
			eErr := parRelErr(e, c.Energy, 1e-300)
			if eErr > 1e-9 {
				t.Errorf("energy %.15g, want %.15g (relative error %.3e)", e, c.Energy, eErr)
			}
			gErr := parCompareGrad(t, "grad", grad, c.Grad, 1e-8)

			// The Python autograd reference must agree with its own analytic gradient.
			aErr := parRelErr(e, c.EnergyAuto, 1e-300)
			if aErr > 1e-8 {
				t.Errorf("energy vs Python autograd energy: relative error %.3e", aErr)
			}
			parCompareGrad(t, "grad vs Python autograd", grad, c.GradAuto, 1e-6)

			if e2 := ClothEnergyGrad(nil, c.X, c.YTarget, c.Masses, mesh, mat, c.H, ctx); e2 != e {
				t.Errorf("nil grad changed the energy: %.17g vs %.17g", e2, e)
			}

			// Fixed vertices carry zero gradient.
			for i := 0; i < n; i++ {
				if mesh.Fixed[i] && (grad[3*i] != 0 || grad[3*i+1] != 0 || grad[3*i+2] != 0) {
					t.Fatalf("fixed vertex %d has non-zero gradient", i)
				}
			}

			// ctx == nil.
			grad0 := make([]float64, 3*n)
			e0 := ClothEnergyGrad(grad0, c.X, c.YTarget, c.Masses, mesh, mat, c.H, nil)
			e0Err := parRelErr(e0, c.EnergyNoCtx, 1e-300)
			if e0Err > 1e-9 {
				t.Errorf("no-ctx energy %.15g, want %.15g (relative error %.3e)", e0, c.EnergyNoCtx, e0Err)
			}
			g0Err := parCompareGrad(t, "no-ctx grad", grad0, c.GradNoCtx, 1e-8)
			if e02 := ClothEnergyGrad(nil, c.X, c.YTarget, c.Masses, mesh, mat, c.H, nil); e02 != e0 {
				t.Errorf("no-ctx nil grad changed the energy: %.17g vs %.17g", e02, e0)
			}
			t.Logf("N=%d fric=%d self=%d: energy rel err %.3e, grad err %.3e; no-ctx energy rel err %.3e, grad err %.3e",
				n, len(c.FricVIdx), len(c.SelfPairs)/2, eErr, gErr, e0Err, g0Err)
		})
	}
}

type parContactCase struct {
	MeshIdx     int         `json:"mesh"`
	H           float64     `json:"h"`
	Material    parMaterial `json:"material"`
	XPrev       []float64   `json:"x_prev"`
	XInit       []float64   `json:"x_init"`
	CapAPrev    []float64   `json:"cap_a_prev"`
	CapBPrev    []float64   `json:"cap_b_prev"`
	CapANext    []float64   `json:"cap_a_next"`
	CapBNext    []float64   `json:"cap_b_next"`
	CapR        []float64   `json:"cap_r"`
	FloorY      float64     `json:"floor_y"`
	FricVIdx    []int       `json:"fric_v_idx"`
	FricNormal  []float64   `json:"fric_normal"`
	FricN       []float64   `json:"fric_N"`
	FricRefDisp []float64   `json:"fric_ref_disp"`
}

func TestBuildContactParity(t *testing.T) {
	var meshes []parMeshFixture
	var file struct {
		Cases []parContactCase `json:"cases"`
	}
	parLoad(t, "mesh_precompute.json", &meshes)
	parLoad(t, "contact_context.json", &file)
	if len(file.Cases) != 3 {
		t.Fatalf("got %d cases, want 3", len(file.Cases))
	}
	for ci := range file.Cases {
		c := &file.Cases[ci]
		t.Run(fmt.Sprintf("case%d", ci), func(t *testing.T) {
			mesh := parClothMesh(t, meshes, c.MeshIdx)
			ctx := BuildContact(c.XPrev, c.XInit, c.CapAPrev, c.CapBPrev, c.CapANext, c.CapBNext, c.CapR, c.FloorY, c.Material.material(), mesh, false, nil)
			if len(ctx.FricV) != len(c.FricVIdx) {
				t.Fatalf("%d friction contacts, want %d", len(ctx.FricV), len(c.FricVIdx))
			}
			for k, v := range c.FricVIdx {
				if int(ctx.FricV[k]) != v {
					t.Fatalf("FricV[%d] = %d, want %d (order differs from Python)", k, ctx.FricV[k], v)
				}
			}
			a := parCompare(t, "FricNormal", ctx.FricNormal, c.FricNormal, 1e-9, 1e-12)
			b := parCompare(t, "FricN", ctx.FricN, c.FricN, 1e-9, 1e-12)
			r := parCompare(t, "FricRef", ctx.FricRef, c.FricRefDisp, 1e-9, 1)
			if len(ctx.SelfPairs) != 0 {
				t.Errorf("self-contact is off but got %d pairs", len(ctx.SelfPairs)/2)
			}
			t.Logf("%d contacts: worst relative error normal %.3e, N %.3e, ref %.3e", len(ctx.FricV), a, b, r)
		})
	}
}

func TestTetEnergyGradParity(t *testing.T) {
	var f struct {
		Rest    []float64 `json:"rest"`
		Tets    []int     `json:"tets"`
		Masses  []float64 `json:"masses"`
		Vols    []float64 `json:"vols"`
		Bm      []float64 `json:"bm"`
		X       []float64 `json:"x"`
		YTarget []float64 `json:"y_target"`
		Mu      float64   `json:"mu"`
		Lam     float64   `json:"lam"`
		H       float64   `json:"h"`
		Rho     float64   `json:"rho"`
		Energy  float64   `json:"energy"`
		Grad    []float64 `json:"grad"`
	}
	parLoad(t, "tet_energy.json", &f)
	m, err := NewTetMesh(f.Rest, parI32(f.Tets), 1000.0)
	if err != nil {
		t.Fatal(err)
	}
	vErr := parCompare(t, "Vol", m.Vol, f.Vols, 2e-5, 1e-12)
	mErr := parCompare(t, "Mass", m.Mass, f.Masses, 2e-5, 1e-12)
	bErr := parCompare(t, "BmInv", m.BmInv, f.Bm, 2e-5, 1e-3)
	t.Logf("precompute worst relative error: vol %.3e, mass %.3e, bm %.3e", vErr, mErr, bErr)

	// Isolate the energy code from the float32 precompute.
	m.Vol, m.Mass, m.BmInv = f.Vols, f.Masses, f.Bm
	grad := make([]float64, len(f.X))
	e := TetEnergyGrad(grad, f.X, f.YTarget, m, f.Mu, f.Lam, f.H, nil)
	eErr := parRelErr(e, f.Energy, 1e-300)
	if eErr > 1e-9 {
		t.Errorf("energy %.15g, want %.15g (relative error %.3e)", e, f.Energy, eErr)
	}
	gErr := parCompareGrad(t, "grad", grad, f.Grad, 1e-8)
	if e2 := TetEnergyGrad(nil, f.X, f.YTarget, m, f.Mu, f.Lam, f.H, nil); e2 != e {
		t.Errorf("nil grad changed the energy: %.17g vs %.17g", e2, e)
	}
	t.Logf("energy relative error %.3e, grad error %.3e (scaled)", eErr, gErr)
}

// TestClothEnergyGradFiniteDifference needs no Python values: it checks the
// analytic gradient against central differences of the energy.
func TestClothEnergyGradFiniteDifference(t *testing.T) {
	var meshes []parMeshFixture
	var file parClothFile
	parLoad(t, "mesh_precompute.json", &meshes)
	parLoad(t, "cloth_energy.json", &file)
	c := &file.Cases[0]
	mesh := parClothMesh(t, meshes, c.MeshIdx)
	mat := c.Material.material()
	ctx := c.contact()
	n := mesh.N
	x := append([]float64(nil), c.X...)
	grad := make([]float64, 3*n)
	ClothEnergyGrad(grad, x, c.YTarget, c.Masses, mesh, mat, c.H, ctx)

	var free []int
	for i := 0; i < n; i++ {
		if mesh.Fixed[i] {
			continue
		}
		for k := 0; k < 3; k++ {
			free = append(free, 3*i+k)
		}
	}
	rng := NewRNG(99)
	perm := rng.Perm(len(free))
	const step = 1e-6
	var worst float64
	for _, pi := range perm[:40] {
		j := free[pi]
		orig := x[j]
		x[j] = orig + step
		ep := ClothEnergyGrad(nil, x, c.YTarget, c.Masses, mesh, mat, c.H, ctx)
		x[j] = orig - step
		em := ClothEnergyGrad(nil, x, c.YTarget, c.Masses, mesh, mat, c.H, ctx)
		x[j] = orig
		fd := (ep - em) / (2 * step)
		// The error is relative to the gradient scale: single components can be
		// tiny while their neighbors are large.
		e := math.Abs(fd-grad[j]) / math.Max(math.Abs(grad[j]), 1e-2)
		worst = math.Max(worst, e)
		if e > 1e-4 {
			t.Errorf("coordinate %d (vertex %d): finite difference %.10g, analytic %.10g, relative error %.3e", j, j/3, fd, grad[j], e)
		}
	}
	t.Logf("40 coordinates, worst relative error %.3e", worst)
}
