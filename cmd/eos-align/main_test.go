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
