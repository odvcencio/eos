package viaalign

import (
	"bytes"
	"math"
	"strings"
	"testing"
)

func TestWriteSuperposedPDBFormattingAndRoundTrip(t *testing.T) {
	query := &Chain{
		Name:    "qry",
		ChainID: "A",
		Residues: []Residue{
			{Name: "ALA", Code: 'A', AuthID: 10, CA: Vec3{X: 1.234, Y: -2.345, Z: 3.456}, BFact: 85.5},
			{Name: "GLY", Code: 'G', AuthID: 11, CA: Vec3{X: 4.567, Y: 0.125, Z: -1.875}, BFact: 92.25},
			{Name: "LEU", Code: 'L', AuthID: 12, CA: Vec3{X: -3.210, Y: 5.432, Z: 0.654}, BFact: 78.0},
			{Name: "val", Code: 'V', AuthID: 13, CA: Vec3{X: 0.500, Y: 2.000, Z: 4.000}, BFact: 60.12},
		},
	}

	// Build a proper 90-degree rotation around Z plus a translation.
	fit := Fit{
		Rotation: [3][3]float64{
			{0, -1, 0},
			{1, 0, 0},
			{0, 0, 1},
		},
		Shift: Vec3{X: 10.25, Y: -4.5, Z: 2.75},
		RMSD:  0.4321,
		Pairs: 4,
	}

	target := &Chain{
		Name:    "tgt",
		ChainID: "C",
		Residues: []Residue{
			{Name: "SER", Code: 'S', AuthID: 1, CA: Vec3{X: 2.0, Y: 3.0, Z: -1.0}, BFact: 50.0},
			{Name: "THR", Code: 'T', AuthID: 0, CA: Vec3{X: -1.5, Y: 4.2, Z: 0.8}, BFact: 65.5},
			{Name: "PHE", Code: 'F', AuthID: 0, CA: Vec3{X: 0.7, Y: -2.3, Z: 5.1}, BFact: 71.2},
			{Name: "TYR", Code: 'Y', AuthID: 1, CA: Vec3{X: 3.1, Y: 1.9, Z: -3.4}, BFact: 88.9},
		},
	}

	var buf bytes.Buffer
	if err := WriteSuperposedPDB(&buf, query, target, fit); err != nil {
		t.Fatalf("WriteSuperposedPDB failed: %v", err)
	}

	lines := strings.Split(strings.TrimSuffix(buf.String(), "\n"), "\n")
	var remarks, atoms, ters []string
	for _, line := range lines {
		switch {
		case strings.HasPrefix(line, "REMARK"):
			remarks = append(remarks, line)
		case strings.HasPrefix(line, "ATOM  "):
			atoms = append(atoms, line)
			if len(line) != 78 {
				t.Fatalf("ATOM line length = %d, want 78: %q", len(line), line)
			}
			if line[12:16] != " CA " {
				t.Fatalf("atom name slice [12:16] = %q, want %q", line[12:16], " CA ")
			}
			if ch := line[21]; ch != 'A' && ch != 'B' {
				t.Fatalf("chain ID column [21] = %q, want A or B", ch)
			}
			if line[54:60] != "  1.00" {
				t.Fatalf("occupancy slice [54:60] = %q, want %q", line[54:60], "  1.00")
			}
			if line[76:78] != " C" {
				t.Fatalf("element slice [76:78] = %q, want %q", line[76:78], " C")
			}
		case strings.HasPrefix(line, "TER   "):
			ters = append(ters, line)
		}
	}

	if len(remarks) < 2 {
		t.Fatalf("expected REMARK lines with RMSD and pairs, got %v", remarks)
	}
	joinedRemarks := strings.Join(remarks, "\n")
	if !strings.Contains(joinedRemarks, "0.4321") {
		t.Fatalf("REMARK lines missing RMSD: %q", joinedRemarks)
	}
	if !strings.Contains(joinedRemarks, "4") {
		t.Fatalf("REMARK lines missing pair count: %q", joinedRemarks)
	}
	if len(atoms) != len(query.Residues)+len(target.Residues) {
		t.Fatalf("got %d ATOM lines, want %d", len(atoms), len(query.Residues)+len(target.Residues))
	}
	if len(ters) != 2 {
		t.Fatalf("got %d TER lines, want 2: %v", len(ters), ters)
	}
	if lines[len(lines)-1] != "END" {
		t.Fatalf("last line = %q, want END", lines[len(lines)-1])
	}

	chains, err := ParsePDB(bytes.NewReader(buf.Bytes()), "superposed")
	if err != nil {
		t.Fatalf("ParsePDB round-trip failed: %v", err)
	}
	if len(chains) != 2 {
		t.Fatalf("got %d chains from ParsePDB, want 2", len(chains))
	}
	if chains[0].ChainID != "A" || chains[1].ChainID != "B" {
		t.Fatalf("got chain IDs %q and %q, want A and B", chains[0].ChainID, chains[1].ChainID)
	}
	if len(chains[0].Residues) != len(query.Residues) {
		t.Fatalf("chain A residue count = %d, want %d", len(chains[0].Residues), len(query.Residues))
	}
	if len(chains[1].Residues) != len(target.Residues) {
		t.Fatalf("chain B residue count = %d, want %d", len(chains[1].Residues), len(target.Residues))
	}

	for i, want := range query.Residues {
		got := chains[0].Residues[i]
		if got.Name != strings.ToUpper(want.Name) {
			t.Fatalf("chain A residue %d name = %q, want %q", i, got.Name, strings.ToUpper(want.Name))
		}
		if got.AuthID != want.AuthID {
			t.Fatalf("chain A residue %d AuthID = %d, want %d", i, got.AuthID, want.AuthID)
		}
		if d := dist(got.CA, want.CA); d > 0.01 {
			t.Fatalf("chain A residue %d coord mismatch: got %+v, want %+v (dist=%.4f)", i, got.CA, want.CA, d)
		}
	}

	for i, want := range target.Residues {
		got := chains[1].Residues[i]
		if got.Name != strings.ToUpper(want.Name) {
			t.Fatalf("chain B residue %d name = %q, want %q", i, got.Name, strings.ToUpper(want.Name))
		}
		wantPos := fit.Apply(want.CA)
		if d := dist(got.CA, wantPos); d > 0.01 {
			t.Fatalf("chain B residue %d coord mismatch: got %+v, want %+v (dist=%.4f)", i, got.CA, wantPos, d)
		}
	}
}

func TestWriteSuperposedPDBErrors(t *testing.T) {
	c := &Chain{Name: "c", Residues: []Residue{{Name: "ALA", AuthID: 1, CA: Vec3{1, 2, 3}}}}
	var buf bytes.Buffer
	if err := WriteSuperposedPDB(nil, c, c, Fit{}); err == nil {
		t.Fatal("expected error for nil writer")
	}
	if err := WriteSuperposedPDB(&buf, nil, c, Fit{}); err == nil {
		t.Fatal("expected error for nil query")
	}
	if err := WriteSuperposedPDB(&buf, c, nil, Fit{}); err == nil {
		t.Fatal("expected error for nil target")
	}
	if err := WriteSuperposedPDB(&buf, c, c, Fit{RMSD: math.NaN()}); err == nil {
		t.Fatal("expected error for NaN RMSD")
	}
}
