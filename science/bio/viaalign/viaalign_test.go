package viaalign

import (
	"math"
	"strings"
	"testing"
)

func TestMeanScoreTableAndPairPhi(t *testing.T) {
	if got := MeanScore(20); math.Abs(got-22.2) > 1e-6 {
		t.Fatalf("MeanScore(20) = %v, want 22.2", got)
	}
	if got := MeanScore(100); math.Abs(got-79.5) > 1e-6 {
		t.Fatalf("MeanScore(100) = %v, want 79.5", got)
	}
	if got := MeanScore(400); math.Abs(got-212.0) > 1e-6 {
		t.Fatalf("MeanScore(400) = %v, want 212.0", got)
	}
	if got := MeanScore(450); math.Abs(got-262.0) > 1e-6 {
		t.Fatalf("MeanScore(450) = %v, want 262.0", got)
	}
	if got := PairPhi(0, 0); math.Abs(got-0.2) > 1e-12 {
		t.Fatalf("PairPhi(0,0) = %v, want 0.2", got)
	}
	if got := PairPhi(10, 10); math.Abs(got-0.2*math.Exp(-0.25)) > 1e-12 {
		t.Fatalf("PairPhi(10,10) = %v, unexpected", got)
	}
	if got := PairPhi(10, 15); got >= 0 {
		t.Fatalf("PairPhi(10,15) = %v, want negative penalty", got)
	}
}

func TestSuperposeExactRigidTransform(t *testing.T) {
	// 3x3 proper rotation (90 deg around Z, tilted slightly around X) + shift.
	theta := 0.73
	ct, st := math.Cos(theta), math.Sin(theta)
	rTrue := [3][3]float64{
		{ct, -st, 0},
		{st, ct, 0},
		{0, 0, 1},
	}
	tTrue := Vec3{X: 12.5, Y: -7.25, Z: 4.0}
	src := make([]Vec3, 30)
	dst := make([]Vec3, 30)
	for i := range src {
		a := float64(i) * 0.65
		p := Vec3{X: 2.3 * math.Cos(a), Y: 2.3 * math.Sin(a), Z: 1.5 * float64(i)}
		src[i] = p
		dst[i] = Vec3{
			X: rTrue[0][0]*p.X + rTrue[0][1]*p.Y + rTrue[0][2]*p.Z + tTrue.X,
			Y: rTrue[1][0]*p.X + rTrue[1][1]*p.Y + rTrue[1][2]*p.Z + tTrue.Y,
			Z: rTrue[2][0]*p.X + rTrue[2][1]*p.Y + rTrue[2][2]*p.Z + tTrue.Z,
		}
	}
	fit := Superpose(dst, src)
	if fit.RMSD > 1e-9 {
		t.Fatalf("Superpose RMSD = %g, want ~0", fit.RMSD)
	}
	core := RigidCoreFit(dst, src, 4.0)
	if core.RMSD > 1e-9 || core.Pairs != len(src) {
		t.Fatalf("RigidCoreFit = (%g, %d), want (0, %d)", core.RMSD, core.Pairs, len(src))
	}
}

func makeHelixChain(name string, n int, rot float64, shift Vec3, insertAt int) *Chain {
	ch := &Chain{Name: name, ChainID: "A"}
	c, s := math.Cos(rot), math.Sin(rot)
	seq := "ACDEFGHIKLMNPQRSTVWY"
	for i := 0; i < n; i++ {
		if insertAt > 0 && i == insertAt {
			// Insert a 4-residue flexible loop bulge.
			for k := 0; k < 4; k++ {
				ch.Residues = append(ch.Residues, Residue{
					Name: "GLY", Code: 'G', AuthID: len(ch.Residues) + 1,
					CA: Vec3{X: 18 + float64(k)*2.1 + shift.X, Y: 10 + shift.Y, Z: 1.5*float64(i) + shift.Z},
				})
			}
		}
		a := float64(i) * (100.0 * math.Pi / 180.0)
		x := 2.3 * math.Cos(a)
		y := 2.3 * math.Sin(a)
		z := 1.5 * float64(i)
		// Gently curve chain into a 3D helix-turn-helix so internal distances are distinctive.
		if i > n/2 {
			x += 6.0 * math.Sin(float64(i-n/2)*0.12)
			z = 1.5*float64(n/2) - 1.5*float64(i-n/2)
		}
		rx := c*x - s*y + shift.X
		ry := s*x + c*y + shift.Y
		rz := z + shift.Z
		code := seq[i%len(seq)]
		if insertAt > 0 {
			code = seq[(i+5)%len(seq)] // 0% sequence identity!
		}
		ch.Residues = append(ch.Residues, Residue{
			Name: "ALA", Code: code, AuthID: len(ch.Residues) + 1,
			CA: Vec3{X: rx, Y: ry, Z: rz},
		})
	}
	return ch
}

func TestAlignSyntheticHelicalHomologAndSearch(t *testing.T) {
	q := makeHelixChain("helix_q", 60, 0, Vec3{}, 0)
	t1 := makeHelixChain("helix_homolog", 60, 1.3, Vec3{X: 25, Y: -14, Z: 9}, 28)
	t2 := makeHelixChain("helix_short", 20, 0.2, Vec3{X: -3, Y: 4, Z: 1}, 0)

	res := Align(q, t1)
	if res.Aligned < 45 {
		t.Fatalf("expected >=45 aligned residues on synthetic homolog, got %d (Z=%.2f, RMSD=%.2f)", res.Aligned, res.Z, res.RMSD)
	}
	if res.RMSD > 0.5 {
		t.Fatalf("expected RMSD <= 0.5 on rigid homolog with loop insert, got %.3f", res.RMSD)
	}
	if res.Z < 5.0 {
		t.Fatalf("expected Z >= 5.0, got %.2f", res.Z)
	}
	hits := Search(q, []*Chain{t2, t1}, Options{MinZ: 2.0, Exhaustive: true, Workers: 2})
	if len(hits) == 0 || hits[0].Target != "helix_homolog" {
		t.Fatalf("Search unexpected hits: %+v", hits)
	}
}

func TestParsePDBAndCIF(t *testing.T) {
	pdb := `TITLE     ALPHAFOLD MONOMER TEST
ATOM      1  N   ALA A   1       1.000   2.000   3.000  1.00 90.00           N
ATOM      2  CA  ALA A   1       1.500   2.500   3.500  1.00 91.50           C
ATOM      3  CA  GLY A   2       4.500   4.500   3.500  1.00 88.00           C
END
`
	chains, err := ParsePDB(strings.NewReader(pdb), "test")
	if err != nil || len(chains) != 1 || chains[0].Len() != 2 || !chains[0].Predicted {
		t.Fatalf("ParsePDB failed: err=%v chains=%+v", err, chains)
	}

	cif := `data_test
_struct.title 'MYOGLOBIN TEST'
_exptl.method 'X-RAY DIFFRACTION'
loop_
_atom_site.group_PDB
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM CA . MET A 1 10.1 20.2 30.3 15.0 1
ATOM CA B MET A 1 99.9 99.9 99.9 15.0 1
ATOM CA . VAL A 2 13.9 20.2 30.3 16.0 1
`
	cc, err := ParseCIF(strings.NewReader(cif), "ciftest")
	if err != nil || len(cc) != 1 || cc[0].Len() != 2 || cc[0].Predicted {
		t.Fatalf("ParseCIF failed: err=%v chains=%+v", err, cc)
	}
	if cc[0].Residues[0].Code != 'M' || cc[0].Residues[1].Code != 'V' {
		t.Fatalf("ParseCIF residue codes = %c %c, want M V", cc[0].Residues[0].Code, cc[0].Residues[1].Code)
	}
}

func TestFastExpNegAccuracy(t *testing.T) {
	if got := fastExpNeg(0); got != 1 {
		t.Fatalf("fastExpNeg(0) = %v, want 1", got)
	}
	if got := fastExpNeg(16); got != 0 {
		t.Fatalf("fastExpNeg(16) = %v, want 0", got)
	}
	if got := fastExpNeg(25); got != 0 {
		t.Fatalf("fastExpNeg(25) = %v, want 0", got)
	}
	if got := fastExpNeg(-1); got != 1 {
		t.Fatalf("fastExpNeg(-1) = %v, want 1", got)
	}
	const steps = 16000
	maxErr := 0.0
	for i := 0; i <= steps; i++ {
		x := 16.0 * float64(i) / steps
		want := math.Exp(-x)
		got := fastExpNeg(x)
		err := math.Abs(got - want)
		if err > maxErr {
			maxErr = err
		}
		if err > 1e-4 {
			t.Fatalf("fastExpNeg(%g) = %g, want %g (err %g > 1e-4)", x, got, want, err)
		}
	}
	if maxErr > 1e-4 {
		t.Fatalf("max error %g > 1e-4", maxErr)
	}
}

func TestAlignFastPathMatchesExactS(t *testing.T) {
	if got := pairPhiFast32(0, 0); math.Abs(float64(got)-0.2) > 1e-6 {
		t.Fatalf("pairPhiFast32(0,0) = %v, want 0.2", got)
	}
	if got := pairPhiFast32(60, 60); got != 0 {
		t.Fatalf("pairPhiFast32(60,60) = %v, want 0 above cutoff", got)
	}
	for _, tc := range [][2]float32{{5, 5}, {10, 12}, {15, 25}, {30, 32}, {54, 54}} {
		want := PairPhi(float64(tc[0]), float64(tc[1]))
		got := float64(pairPhiFast32(tc[0], tc[1]))
		if math.Abs(got-want) > 2e-4 {
			t.Fatalf("pairPhiFast32(%v,%v) = %g, want %g", tc[0], tc[1], got, want)
		}
	}

	q := makeHelixChain("helix_q", 120, 0, Vec3{}, 0)
	tgt := makeHelixChain("helix_homolog", 120, 1.3, Vec3{X: 25, Y: -14, Z: 9}, 55)
	res := Align(q, tgt)

	exactS := ComputeS(q, tgt, res.Pairs)
	exactZ := ComputeZ(exactS, q.Len(), tgt.Len())
	if math.Abs(res.S-exactS) > 1e-9 {
		t.Fatalf("res.S = %.12f, want exact ComputeS = %.12f", res.S, exactS)
	}
	if math.Abs(res.Z-exactZ) > 1e-9 {
		t.Fatalf("res.Z = %.12f, want exact ComputeZ = %.12f", res.Z, exactZ)
	}
	if res.Z < 17.0 {
		t.Fatalf("expected Z >= 17.0 on synthetic homolog, got %.2f (Aligned=%d, RMSD=%.3f)", res.Z, res.Aligned, res.RMSD)
	}
	if res.RMSD > 2.1 {
		t.Fatalf("expected RMSD <= 2.1 on synthetic homolog, got %.3f (Aligned=%d, Z=%.2f)", res.RMSD, res.Aligned, res.Z)
	}
	t.Logf("Aligned=%d S=%.4f Z=%.2f RMSD=%.4f", res.Aligned, res.S, res.Z, res.RMSD)
}

func BenchmarkAlignSynthetic(b *testing.B) {
	q := makeHelixChain("helix_q", 120, 0, Vec3{}, 0)
	tgt := makeHelixChain("helix_homolog", 120, 1.3, Vec3{X: 25, Y: -14, Z: 9}, 55)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		res := Align(q, tgt)
		if res.Aligned == 0 {
			b.Fatal("unexpected empty alignment")
		}
	}
}
