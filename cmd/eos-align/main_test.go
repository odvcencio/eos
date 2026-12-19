package main

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"m31labs.dev/eos/science/bio/viaalign"
)

func writeSyntheticPDB(t *testing.T, path string, n int, rot float64, shift [3]float64, insertAt int, gz bool) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", path, err)
	}
	var buf strings.Builder
	c, s := math.Cos(rot), math.Sin(rot)
	resNames := []string{"ALA", "VAL", "LEU", "ILE", "PHE", "TYR", "TRP", "GLY", "SER", "THR"}
	atomIdx := 1
	resIdx := 1
	writeCA := func(resName string, x, y, z float64) {
		fmt.Fprintf(&buf, "ATOM  %5d  CA  %3s A%4d    %8.3f%8.3f%8.3f  1.00 90.00           C\n",
			atomIdx, resName, resIdx, x, y, z)
		atomIdx++
		resIdx++
	}
	for i := 0; i < n; i++ {
		if insertAt > 0 && i == insertAt {
			for k := 0; k < 4; k++ {
				writeCA("GLY", 18+float64(k)*2.1+shift[0], 10+shift[1], 1.5*float64(i)+shift[2])
			}
		}
		a := float64(i) * (100.0 * math.Pi / 180.0)
		x := 2.3 * math.Cos(a)
		y := 2.3 * math.Sin(a)
		z := 1.5 * float64(i)
		if i > n/2 {
			x += 6.0 * math.Sin(float64(i-n/2)*0.12)
			z = 1.5*float64(n/2) - 1.5*float64(i-n/2)
		}
		rx := c*x - s*y + shift[0]
		ry := s*x + c*y + shift[1]
		rz := z + shift[2]
		writeCA(resNames[i%len(resNames)], rx, ry, rz)
	}
	buf.WriteString("END\n")

	if !gz {
		if err := os.WriteFile(path, []byte(buf.String()), 0o644); err != nil {
			t.Fatalf("write %s: %v", path, err)
		}
		return
	}
	var zbuf bytes.Buffer
	gw := gzip.NewWriter(&zbuf)
	if _, err := gw.Write([]byte(buf.String())); err != nil {
		t.Fatalf("gzip write %s: %v", path, err)
	}
	if err := gw.Close(); err != nil {
		t.Fatalf("gzip close %s: %v", path, err)
	}
	if err := os.WriteFile(path, zbuf.Bytes(), 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func TestCLIAlign(t *testing.T) {
	dir := t.TempDir()
	qPath := filepath.Join(dir, "query.pdb")
	tPath := filepath.Join(dir, "target.pdb")
	writeSyntheticPDB(t, qPath, 60, 0, [3]float64{0, 0, 0}, 0, false)
	writeSyntheticPDB(t, tPath, 60, 1.1, [3]float64{15, -8, 4}, 25, false)

	var out, errBuf bytes.Buffer
	if code := run([]string{"align", qPath, tPath, "--json"}, &out, &errBuf); code != 0 {
		t.Fatalf("align --json exited %d: %s", code, errBuf.String())
	}
	var res alignOutput
	if err := json.Unmarshal(out.Bytes(), &res); err != nil {
		t.Fatalf("decode align JSON: %v\n%s", err, out.String())
	}
	if res.Z < 5.0 || res.Aligned < 45 || res.RMSD > 0.5 || res.CorePairs < 45 {
		t.Fatalf("unexpected align result: %+v", res)
	}

	out.Reset()
	errBuf.Reset()
	if code := run([]string{"align", qPath, tPath}, &out, &errBuf); code != 0 {
		t.Fatalf("align text exited %d: %s", code, errBuf.String())
	}
	if !strings.Contains(out.String(), "query") || !strings.Contains(out.String(), "target") || !strings.Contains(out.String(), "core=") {
		t.Fatalf("unexpected align text output: %q", out.String())
	}
}

func TestCLIReverseCheck(t *testing.T) {
	dir := t.TempDir()
	qPath := filepath.Join(dir, "query.pdb")
	tPath := filepath.Join(dir, "target.pdb")
	writeSyntheticPDB(t, qPath, 60, 0, [3]float64{0, 0, 0}, 0, false)
	writeSyntheticPDB(t, tPath, 60, 0.8, [3]float64{10, 5, -3}, 0, false)

	var out, errBuf bytes.Buffer
	if code := run([]string{"reverse-check", qPath, tPath, "--json"}, &out, &errBuf); code != 0 {
		t.Fatalf("reverse-check --json exited %d: %s", code, errBuf.String())
	}
	var rc reverseCheckOutput
	if err := json.Unmarshal(out.Bytes(), &rc); err != nil {
		t.Fatalf("decode reverse-check JSON: %v\n%s", err, out.String())
	}
	if rc.Forward.Z <= rc.Reversed.Z {
		t.Fatalf("expected forward Z (%.2f) > reversed Z (%.2f)", rc.Forward.Z, rc.Reversed.Z)
	}
	if rc.Forward.CorePairs < 50 || rc.Forward.RMSD > 1e-2 {
		t.Fatalf("unexpected forward fit: %+v", rc.Forward)
	}
	if math.Abs(rc.DeltaZ-(rc.Forward.Z-rc.Reversed.Z)) > 1e-9 {
		t.Fatalf("delta_z mismatch: got %v, want %v", rc.DeltaZ, rc.Forward.Z-rc.Reversed.Z)
	}

	out.Reset()
	errBuf.Reset()
	if code := run([]string{"reverse-check", qPath, tPath}, &out, &errBuf); code != 0 {
		t.Fatalf("reverse-check text exited %d: %s", code, errBuf.String())
	}
	text := out.String()
	if !strings.Contains(text, "forward\t") || !strings.Contains(text, "reversed\t") || !strings.Contains(text, "delta_z=") {
		t.Fatalf("unexpected reverse-check text output: %q", text)
	}
}

func TestCLISearchRecursiveAndSkipsBadFiles(t *testing.T) {
	dir := t.TempDir()
	dbDir := filepath.Join(dir, "db")
	qPath := filepath.Join(dir, "query.pdb")
	writeSyntheticPDB(t, qPath, 50, 0, [3]float64{0, 0, 0}, 0, false)
	writeSyntheticPDB(t, filepath.Join(dbDir, "nested", "homolog.pdb.gz"), 50, 1.2, [3]float64{20, -10, 5}, 20, true)
	writeSyntheticPDB(t, filepath.Join(dbDir, "exact.ent"), 50, 0.3, [3]float64{-5, 2, 1}, 0, false)
	writeSyntheticPDB(t, filepath.Join(dbDir, "short.pdb"), 16, 0.1, [3]float64{0, 0, 0}, 0, false)

	// Corrupt gzipped structure file should be skipped with a stderr note.
	badPath := filepath.Join(dbDir, "nested", "corrupt.pdb.gz")
	if err := os.WriteFile(badPath, []byte("not a gzip file"), 0o644); err != nil {
		t.Fatalf("write corrupt file: %v", err)
	}
	// Non-structure file should be silently ignored.
	if err := os.WriteFile(filepath.Join(dbDir, "README.txt"), []byte("ignore me"), 0o644); err != nil {
		t.Fatalf("write README: %v", err)
	}

	var out, errBuf bytes.Buffer
	args := []string{"search", qPath, dbDir, "--min-z", "2.0", "--max-hits", "2", "--exhaustive", "--json"}
	if code := run(args, &out, &errBuf); code != 0 {
		t.Fatalf("search --json exited %d: %s", code, errBuf.String())
	}
	if !strings.Contains(errBuf.String(), "corrupt.pdb.gz") {
		t.Fatalf("expected stderr skip note for corrupt.pdb.gz, got %q", errBuf.String())
	}
	var hits []alignOutput
	if err := json.Unmarshal(out.Bytes(), &hits); err != nil {
		t.Fatalf("decode search JSON: %v\n%s", err, out.String())
	}
	if len(hits) == 0 || len(hits) > 2 {
		t.Fatalf("expected 1..2 hits, got %d: %+v", len(hits), hits)
	}
	if hits[0].Target != "exact_A" {
		t.Fatalf("expected exact_A as top hit, got %+v", hits[0])
	}
	foundHomolog := false
	for _, h := range hits {
		if h.Target == "homolog_A" {
			foundHomolog = true
		}
	}
	if !foundHomolog {
		t.Fatalf("expected gzipped nested homolog in hits, got %+v", hits)
	}
}

func TestCLIAlignSuperposeAndMatrix(t *testing.T) {
	dir := t.TempDir()
	qPath := filepath.Join(dir, "query.pdb")
	tPath := filepath.Join(dir, "target.pdb")
	supPath := filepath.Join(dir, "superposed.pdb")
	writeSyntheticPDB(t, qPath, 60, 0, [3]float64{0, 0, 0}, 0, false)
	writeSyntheticPDB(t, tPath, 60, 0.9, [3]float64{12, -7, 5}, 0, false)

	var out, errBuf bytes.Buffer
	if code := run([]string{"align", qPath, tPath, "--superpose", supPath, "--matrix", "--json"}, &out, &errBuf); code != 0 {
		t.Fatalf("align --superpose --matrix --json exited %d: %s", code, errBuf.String())
	}
	var res alignOutput
	if err := json.Unmarshal(out.Bytes(), &res); err != nil {
		t.Fatalf("decode align JSON: %v\n%s", err, out.String())
	}
	if res.Rotation == nil || res.Shift == nil {
		t.Fatalf("expected rotation and shift in JSON output, got %+v", res)
	}
	if res.CorePairs < 50 || res.CoreRMSD > 0.05 {
		t.Fatalf("unexpected core fit metrics: pairs=%d rmsd=%.4f", res.CorePairs, res.CoreRMSD)
	}

	// Verify superposed PDB round-trips and chain B aligns onto chain A.
	chains, err := viaalign.ParseFile(supPath)
	if err != nil {
		t.Fatalf("ParseFile(%s): %v", supPath, err)
	}
	if len(chains) != 2 || chains[0].ChainID != "A" || chains[1].ChainID != "B" {
		t.Fatalf("expected chains A and B in superposed PDB, got %d chains", len(chains))
	}
	if chains[0].Len() != 60 || chains[1].Len() != 60 {
		t.Fatalf("expected 60 residues per chain, got %d and %d", chains[0].Len(), chains[1].Len())
	}
	for i := 0; i < 60; i++ {
		qa, qb := chains[0].Residues[i].CA, chains[1].Residues[i].CA
		dx, dy, dz := qa.X-qb.X, qa.Y-qb.Y, qa.Z-qb.Z
		if d := math.Sqrt(dx*dx + dy*dy + dz*dz); d > 0.05 {
			t.Fatalf("residue %d superposed distance %.4f > 0.05", i, d)
		}
	}

	// Verify text mode prints rotation, shift, core_pairs, and core_rmsd.
	out.Reset()
	errBuf.Reset()
	if code := run([]string{"align", "--matrix", qPath, tPath}, &out, &errBuf); code != 0 {
		t.Fatalf("align --matrix text exited %d: %s", code, errBuf.String())
	}
	text := out.String()
	for _, want := range []string{"rotation:", "shift:", "core_pairs=", "core_rmsd="} {
		if !strings.Contains(text, want) {
			t.Fatalf("align --matrix text missing %q:\n%s", want, text)
		}
	}
}

func TestCLIReverseCheckSuperposeAndMatrix(t *testing.T) {
	dir := t.TempDir()
	qPath := filepath.Join(dir, "query.pdb")
	tPath := filepath.Join(dir, "target.pdb")
	supPath := filepath.Join(dir, "rev_superposed.pdb")
	writeSyntheticPDB(t, qPath, 60, 0, [3]float64{0, 0, 0}, 0, false)
	writeSyntheticPDB(t, tPath, 60, 0.7, [3]float64{8, 4, -6}, 0, false)

	var out, errBuf bytes.Buffer
	if code := run([]string{"reverse-check", "--superpose", supPath, "--matrix", "--json", qPath, tPath}, &out, &errBuf); code != 0 {
		t.Fatalf("reverse-check --superpose --matrix --json exited %d: %s", code, errBuf.String())
	}
	var rc reverseCheckOutput
	if err := json.Unmarshal(out.Bytes(), &rc); err != nil {
		t.Fatalf("decode reverse-check JSON: %v\n%s", err, out.String())
	}
	if rc.Forward.Rotation == nil || rc.Forward.Shift == nil {
		t.Fatalf("expected forward rotation and shift in JSON output, got %+v", rc.Forward)
	}
	if rc.Reversed.Rotation == nil || rc.Reversed.Shift == nil {
		t.Fatalf("expected reversed rotation and shift in JSON output, got %+v", rc.Reversed)
	}
	if rc.Forward.CorePairs < 50 || rc.Forward.CoreRMSD > 0.05 {
		t.Fatalf("unexpected forward core fit: pairs=%d rmsd=%.4f", rc.Forward.CorePairs, rc.Forward.CoreRMSD)
	}

	raw, err := os.ReadFile(supPath)
	if err != nil {
		t.Fatalf("read superposed PDB: %v", err)
	}
	if !strings.Contains(string(raw), "REMARK") || !strings.Contains(string(raw), "TER") || !strings.Contains(string(raw), "END") {
		t.Fatalf("superposed PDB missing expected records:\n%s", string(raw))
	}

	out.Reset()
	errBuf.Reset()
	if code := run([]string{"reverse-check", qPath, tPath, "--matrix"}, &out, &errBuf); code != 0 {
		t.Fatalf("reverse-check --matrix text exited %d: %s", code, errBuf.String())
	}
	text := out.String()
	for _, want := range []string{"forward\t", "reversed\t", "rotation:", "shift:", "core_pairs=", "core_rmsd="} {
		if !strings.Contains(text, want) {
			t.Fatalf("reverse-check --matrix text missing %q:\n%s", want, text)
		}
	}
}

func TestCLIGpuScan(t *testing.T) {
	dir := t.TempDir()
	qPath := filepath.Join(dir, "query.pdb")
	dbDir := filepath.Join(dir, "db")
	writeSyntheticPDB(t, qPath, 24, 0, [3]float64{0, 0, 0}, 0, false)
	writeSyntheticPDB(t, filepath.Join(dbDir, "target.pdb"), 24, 0.5, [3]float64{2, 3, 1}, 0, false)

	for _, tc := range []struct {
		name    string
		opts    []string
		backend string
	}{
		{"cpu", []string{"--device", "cpu", "--repeat", "2", "--verify", "--json"}, "cpu"},
		{"auto", []string{"--device", "auto", "--verify", "--json"}, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var out, errBuf bytes.Buffer
			args := append([]string{"gpu-scan", qPath, dbDir}, tc.opts...)
			if code := run(args, &out, &errBuf); code != 0 {
				t.Fatalf("gpu-scan exited %d: %s", code, errBuf.String())
			}
			var result gpuScanOutput
			if err := json.Unmarshal(out.Bytes(), &result); err != nil {
				t.Fatalf("decode JSON: %v\\n%s", err, out.String())
			}
			if result.UniqueTargets != 1 || result.BatchSize != result.Repeat || len(result.Hits) != 1 || !result.Verified {
				t.Fatalf("unexpected result: %+v", result)
			}
			if tc.backend != "" && result.Backend != tc.backend {
				t.Fatalf("backend = %q, want %q", result.Backend, tc.backend)
			}
		})
	}
	for _, args := range [][]string{{"gpu-scan", qPath, dbDir, "--device", "bogus"}, {"gpu-scan", qPath, dbDir, "--repeat", "0"}} {
		var out, errBuf bytes.Buffer
		if code := run(args, &out, &errBuf); code != 2 {
			t.Fatalf("run(%v) = %d, want 2; stderr=%s", args, code, errBuf.String())
		}
	}
	empty := filepath.Join(dir, "empty")
	if err := os.Mkdir(empty, 0o755); err != nil {
		t.Fatal(err)
	}
	var out, errBuf bytes.Buffer
	if code := run([]string{"gpu-scan", qPath, empty, "--device", "cpu", "--verify", "--json"}, &out, &errBuf); code != 0 {
		t.Fatalf("empty gpu-scan exited %d: %s", code, errBuf.String())
	}
	var result gpuScanOutput
	if err := json.Unmarshal(out.Bytes(), &result); err != nil {
		t.Fatalf("decode empty JSON: %v\\n%s", err, out.String())
	}
	if result.UniqueTargets != 0 || result.BatchSize != 0 || len(result.Hits) != 0 || !result.Verified {
		t.Fatalf("unexpected empty result: %+v", result)
	}
}

func TestGpuScanTwoStageAndWindows(t *testing.T) {
	dir := t.TempDir()
	qPath := filepath.Join(dir, "query.pdb")
	dbDir := filepath.Join(dir, "db")
	writeSyntheticPDB(t, qPath, 24, 0, [3]float64{0, 0, 0}, 0, false)
	writeSyntheticPDB(t, filepath.Join(dbDir, "target.pdb"), 36, 0.4, [3]float64{2, 1, 3}, 0, false)
	var out, errBuf bytes.Buffer
	args := []string{"gpu-scan", qPath, dbDir, "--device", "cpu", "--window-step", "5", "--align-top", "2", "--reverse-check", "--json"}
	if code := run(args, &out, &errBuf); code != 0 {
		t.Fatalf("gpu-scan exited %d: %s", code, errBuf.String())
	}
	var result gpuScanOutput
	if err := json.Unmarshal(out.Bytes(), &result); err != nil {
		t.Fatalf("decode JSON: %v\n%s", err, out.String())
	}
	if len(result.Hits) != 1 || len(result.RefinedAlignments) != 1 {
		t.Fatalf("unexpected result: %+v", result)
	}
}

func TestCLIBatchScore(t *testing.T) {
	dir := t.TempDir()
	dbDir := filepath.Join(dir, "db")
	qPath := filepath.Join(dir, "query.pdb")
	writeSyntheticPDB(t, qPath, 40, 0, [3]float64{0, 0, 0}, 0, false)
	exactPath := filepath.Join(dbDir, "exact.pdb")
	writeSyntheticPDB(t, exactPath, 40, 0.5, [3]float64{10, -4, 3}, 0, false)
	longerPath := filepath.Join(dbDir, "longer.pdb.gz")
	writeSyntheticPDB(t, longerPath, 55, 0.9, [3]float64{-6, 2, 1}, 0, true)
	shortPath := filepath.Join(dbDir, "short.pdb")
	writeSyntheticPDB(t, shortPath, 20, 0.0, [3]float64{0, 0, 0}, 0, false)

	// Reference scores from BatchDALIScoreCPU over eligible chains.
	qChains, err := viaalign.ParseFile(qPath)
	if err != nil {
		t.Fatalf("parse query: %v", err)
	}
	exactChains, err := viaalign.ParseFile(exactPath)
	if err != nil {
		t.Fatalf("parse exact: %v", err)
	}
	wantScores, err := viaalign.BatchDALIScoreCPU(qChains[0], exactChains, 30)
	if err != nil {
		t.Fatalf("BatchDALIScoreCPU: %v", err)
	}

	var out, errBuf bytes.Buffer
	if code := run([]string{"batch-score", qPath, dbDir, "--length", "30", "--json"}, &out, &errBuf); code != 0 {
		t.Fatalf("batch-score --json exited %d: %s", code, errBuf.String())
	}
	var results []batchScoreOutput
	if err := json.Unmarshal(out.Bytes(), &results); err != nil {
		t.Fatalf("decode batch-score JSON: %v\n%s", err, out.String())
	}
	if len(results) != 2 {
		t.Fatalf("expected 2 eligible targets (short.pdb skipped), got %d: %+v", len(results), results)
	}
	foundExact := false
	for _, r := range results {
		if r.Length != 30 {
			t.Fatalf("expected length 30, got %+v", r)
		}
		if r.Target == "short_A" {
			t.Fatalf("short_A should have been filtered out: %+v", results)
		}
		if r.Target == "exact_A" {
			foundExact = true
			if math.Abs(r.Score-wantScores[0]) > 1e-6 {
				t.Fatalf("exact_A score = %.6f, want %.6f", r.Score, wantScores[0])
			}
		}
	}
	if !foundExact {
		t.Fatalf("exact_A missing from batch-score output: %+v", results)
	}

	out.Reset()
	errBuf.Reset()
	if code := run([]string{"batch-score", qPath, dbDir, "--length", "30"}, &out, &errBuf); code != 0 {
		t.Fatalf("batch-score text exited %d: %s", code, errBuf.String())
	}
	text := out.String()
	if !strings.Contains(text, "exact_A\tlen=30\tscore=") || !strings.Contains(text, "longer_A\tlen=30\tscore=") {
		t.Fatalf("unexpected batch-score text output: %q", text)
	}
}
