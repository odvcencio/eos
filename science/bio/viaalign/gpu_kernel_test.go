package viaalign

import (
	"math"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func rotateTranslateChain(src *Chain, name string, rx, ry, rz float64, shift Vec3) *Chain {
	cx, sx := math.Cos(rx), math.Sin(rx)
	cy, sy := math.Cos(ry), math.Sin(ry)
	cz, sz := math.Cos(rz), math.Sin(rz)

	out := &Chain{
		Name:     name,
		ChainID:  src.ChainID,
		Residues: make([]Residue, len(src.Residues)),
	}
	for i, res := range src.Residues {
		p := res.CA
		// Rotate X, then Y, then Z, then translate.
		y1 := cx*p.Y - sx*p.Z
		z1 := sx*p.Y + cx*p.Z
		x2 := cy*p.X + sy*z1
		z2 := -sy*p.X + cy*z1
		x3 := cz*x2 - sz*y1 + shift.X
		y3 := sz*x2 + cz*y1 + shift.Y
		z3 := z2 + shift.Z
		res.CA = Vec3{X: x3, Y: y3, Z: z3}
		out.Residues[i] = res
	}
	return out
}

func makeRandomChain(name string, n int, rng *rand.Rand) *Chain {
	ch := &Chain{Name: name, ChainID: "A", Residues: make([]Residue, n)}
	for i := 0; i < n; i++ {
		ch.Residues[i] = Residue{
			Name:   "ALA",
			Code:   'A',
			AuthID: i + 1,
			CA: Vec3{
				X: (rng.Float64() - 0.5) * 40.0,
				Y: (rng.Float64() - 0.5) * 40.0,
				Z: (rng.Float64() - 0.5) * 40.0,
			},
		}
	}
	return ch
}

func fullMatrixPairPhiSum(q, tgt *Chain, length int) float64 {
	var sum float64
	for i := 0; i < length; i++ {
		qi := q.Residues[i].CA
		ti := tgt.Residues[i].CA
		for j := 0; j < length; j++ {
			a := dist(qi, q.Residues[j].CA)
			b := dist(ti, tgt.Residues[j].CA)
			sum += PairPhi(a, b)
		}
	}
	return sum
}

func TestBatchDALIScoreMatchesPairPhi(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	const chainLen = 28
	const prefixLen = 24

	query := makeHelixChain("query", chainLen, 0.0, Vec3{}, 0)
	identical := makeHelixChain("identical", chainLen, 0.0, Vec3{}, 0)
	rigidCopy := rotateTranslateChain(query, "rigid", 0.61, -0.43, 1.17, Vec3{X: 15.2, Y: -9.8, Z: 22.4})
	randA := makeRandomChain("randA", chainLen, rng)
	randB := makeRandomChain("randB", prefixLen, rng)

	// Overlapping points exercise the mean == 0 -> 0.2 branch in PairPhi.
	collapsed := &Chain{Name: "collapsed", ChainID: "A", Residues: make([]Residue, prefixLen)}

	targets := []*Chain{identical, rigidCopy, randA, randB, collapsed}
	got, err := BatchDALIScoreCPU(query, targets, prefixLen)
	if err != nil {
		t.Fatalf("BatchDALIScoreCPU failed: %v", err)
	}
	if len(got) != len(targets) {
		t.Fatalf("len(got) = %d, want %d", len(got), len(targets))
	}

	pairs := make([]Pair, prefixLen)
	for i := 0; i < prefixLen; i++ {
		pairs[i] = Pair{Q: i, T: i}
	}

	for idx, tgt := range targets {
		wantFull := fullMatrixPairPhiSum(query, tgt, prefixLen)
		if math.Abs(got[idx]-wantFull) > 1e-11 {
			t.Errorf("target %s: got %.15g, want full PairPhi sum %.15g", tgt.Name, got[idx], wantFull)
		}
		wantS := ComputeS(query, tgt, pairs)
		if math.Abs(got[idx]-wantS) > 1e-11 {
			t.Errorf("target %s: got %.15g, want ComputeS %.15g", tgt.Name, got[idx], wantS)
		}
	}

	// Rigid transform must preserve exact DALI score.
	if math.Abs(got[0]-got[1]) > 1e-9 {
		t.Errorf("rigid invariance violated: identical=%.15g rigid=%.15g diff=%.3e", got[0], got[1], math.Abs(got[0]-got[1]))
	}
	// Identical chain must score higher than random shapes.
	if got[0] <= got[2] || got[0] <= got[3] {
		t.Errorf("expected identical score (%.4f) > random scores (%.4f, %.4f)", got[0], got[2], got[3])
	}

	// Collapsed-vs-collapsed verifies every (i,j) pair hits mean==0 -> 0.2.
	collapsedScores, err := BatchDALIScoreCPU(collapsed, []*Chain{collapsed}, prefixLen)
	if err != nil {
		t.Fatalf("collapsed BatchDALIScoreCPU failed: %v", err)
	}
	wantCollapsed := 0.2 * float64(prefixLen*prefixLen)
	if math.Abs(collapsedScores[0]-wantCollapsed) > 1e-11 {
		t.Errorf("collapsed score = %.15g, want %.15g", collapsedScores[0], wantCollapsed)
	}

	// Edge cases: zero length and empty targets.
	zeroScores, err := BatchDALIScoreCPU(query, targets, 0)
	if err != nil {
		t.Fatalf("length=0 failed: %v", err)
	}
	for i, s := range zeroScores {
		if s != 0 {
			t.Errorf("length=0 score[%d] = %v, want 0", i, s)
		}
	}
	emptyScores, err := BatchDALIScoreCPU(query, nil, prefixLen)
	if err != nil {
		t.Fatalf("empty targets failed: %v", err)
	}
	if len(emptyScores) != 0 {
		t.Errorf("len(emptyScores) = %d, want 0", len(emptyScores))
	}

	// Validation error cases.
	short := makeRandomChain("short", prefixLen-1, rng)
	invalidCases := []struct {
		name    string
		q       *Chain
		targets []*Chain
		length  int
	}{
		{"nil query", nil, targets, prefixLen},
		{"negative length", query, targets, -1},
		{"short query", short, targets, prefixLen},
		{"nil target", query, []*Chain{identical, nil}, prefixLen},
		{"short target", query, []*Chain{identical, short}, prefixLen},
	}
	for _, tc := range invalidCases {
		if _, err := BatchDALIScoreCPU(tc.q, tc.targets, tc.length); err == nil {
			t.Errorf("case %q: expected error, got nil", tc.name)
		}
	}
}

func TestGPUKernelSourcesWellFormed(t *testing.T) {
	if strings.TrimSpace(WGSLBatchDALIKernelSource) == "" {
		t.Fatal("WGSLBatchDALIKernelSource is empty")
	}
	for _, token := range []string{
		"@compute @workgroup_size(64)",
		"fn pair_phi(",
		"fn main(",
		"query_coords",
		"target_coords",
		"scores",
		"params",
		"0.2",
		"400.0",
		"exp(",
		"abs(",
	} {
		if !strings.Contains(WGSLBatchDALIKernelSource, token) {
			t.Errorf("WGSLBatchDALIKernelSource missing required token %q", token)
		}
	}
	if strings.Count(WGSLBatchDALIKernelSource, "{") != strings.Count(WGSLBatchDALIKernelSource, "}") {
		t.Errorf("WGSLBatchDALIKernelSource has unbalanced braces")
	}
	if strings.Count(WGSLBatchDALIKernelSource, "(") != strings.Count(WGSLBatchDALIKernelSource, ")") {
		t.Errorf("WGSLBatchDALIKernelSource has unbalanced parentheses")
	}

	if nagaPath, err := exec.LookPath("naga"); err == nil {
		wgslFile := filepath.Join(t.TempDir(), "batch_dali.wgsl")
		if err := os.WriteFile(wgslFile, []byte(WGSLBatchDALIKernelSource), 0o600); err != nil {
			t.Fatalf("write temp wgsl: %v", err)
		}
		if out, err := exec.Command(nagaPath, wgslFile).CombinedOutput(); err != nil {
			t.Fatalf("naga validation failed: %v\n%s", err, out)
		}
	} else {
		t.Log("naga not found on PATH; skipping WGSL compiler validation")
	}

	if strings.TrimSpace(CUDABatchDALIKernelSource) == "" {
		t.Fatal("CUDABatchDALIKernelSource is empty")
	}
	for _, token := range []string{
		"__global__",
		"viaalign_batch_dali_score",
		"viaalign_pair_phi",
		"query_coords",
		"target_coords",
		"scores",
		"batch_size",
		"length",
		"0.2f",
		"400.0f",
		"expf(",
		"fabsf(",
		"sqrtf(",
	} {
		if !strings.Contains(CUDABatchDALIKernelSource, token) {
			t.Errorf("CUDABatchDALIKernelSource missing required token %q", token)
		}
	}
	if strings.Count(CUDABatchDALIKernelSource, "{") != strings.Count(CUDABatchDALIKernelSource, "}") {
		t.Errorf("CUDABatchDALIKernelSource has unbalanced braces")
	}
	if strings.Count(CUDABatchDALIKernelSource, "(") != strings.Count(CUDABatchDALIKernelSource, ")") {
		t.Errorf("CUDABatchDALIKernelSource has unbalanced parentheses")
	}
}
