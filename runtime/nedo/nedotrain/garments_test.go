package nedotrain

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type garmentCase struct {
	name string
	pin  string
	gen  func(rng *RNG, lo, hi int) (*Mesh, error)
}

func garmentCases() []garmentCase {
	return []garmentCase{
		{"sheet", PinWorld, func(r *RNG, lo, hi int) (*Mesh, error) { return GenerateSheetOrBanner(r, lo, hi, true, false) }},
		{"sheet", PinWorld, func(r *RNG, lo, hi int) (*Mesh, error) { return GenerateSheetOrBanner(r, lo, hi, false, false) }},
		{"banner", PinWorld, func(r *RNG, lo, hi int) (*Mesh, error) { return GenerateSheetOrBanner(r, lo, hi, true, true) }},
		{"cape", PinCollar, GenerateCape},
		{"skirt", PinWaist, GenerateSkirt},
		{"dress", PinCollar, func(r *RNG, lo, hi int) (*Mesh, error) { return GenerateDressOrTunic(r, lo, hi, true) }},
		{"tunic", PinCollar, func(r *RNG, lo, hi int) (*Mesh, error) { return GenerateDressOrTunic(r, lo, hi, false) }},
		{"poncho", PinCollar, GeneratePoncho},
	}
}

func TestGarmentGenerators(t *testing.T) {
	for _, rg := range [][2]int{{80, 160}, {400, 1600}} {
		for _, gc := range garmentCases() {
			for seed := uint64(1); seed <= 20; seed++ {
				name := fmt.Sprintf("%s/%d-%d/seed%d", gc.name, rg[0], rg[1], seed)
				m, err := gc.gen(NewRNG(seed), rg[0], rg[1])
				if err != nil {
					t.Fatalf("%s: %v", name, err)
				}
				if m.Name != gc.name {
					t.Errorf("%s: name %q", name, m.Name)
				}
				if m.PinMode != gc.pin {
					t.Errorf("%s: pin mode %q, want %q", name, m.PinMode, gc.pin)
				}
				if m.N < 64 || (m.N > rg[1] && m.N != 64) {
					t.Errorf("%s: vertex count %d outside [64, %d]", name, m.N, rg[1])
				}
				for i, v := range m.Tris {
					if v < 0 || int(v) >= m.N {
						t.Fatalf("%s: tri index %d = %d out of range", name, i, v)
					}
				}
				for k, a := range m.TriArea {
					if !(a > 1e-9) {
						t.Fatalf("%s: tri %d area %g", name, k, a)
					}
				}
				if !m.HasFixed {
					t.Errorf("%s: no fixed vertex", name)
				}
				if len(m.Hinges) == 0 {
					t.Errorf("%s: no hinges", name)
				}
				if len(m.RowPtr) != m.N+1 {
					t.Errorf("%s: CSR rows %d, want %d", name, len(m.RowPtr), m.N+1)
				}
				if gc.name == "sheet" || gc.name == "banner" {
					for i := 0; i < m.N; i++ {
						if y := m.Rest[3*i+1]; y < 0.1 {
							t.Errorf("%s: vertex %d y=%g < 0.1", name, i, y)
							break
						}
					}
				}
			}
		}
	}
}

func TestGarmentGridDimsBounds(t *testing.T) {
	rng := NewRNG(7)
	for i := 0; i < 200; i++ {
		nu, nv := chooseGridDims(rng, 80, 160, 1.6)
		if nu < 8 || nv < 8 || (nu*nv > 160 && !(nu == 8 || nv == 8)) {
			t.Fatalf("bad dims %d x %d", nu, nv)
		}
	}
}

const objGrid = 5

func writeGridOBJ(t *testing.T, dir string) string {
	t.Helper()
	var sb strings.Builder
	sb.WriteString("# grid\n")
	for j := 0; j < objGrid; j++ {
		for i := 0; i < objGrid; i++ {
			fmt.Fprintf(&sb, "v %d %d 0\n", i, j)
		}
	}
	for j := 0; j < objGrid-1; j++ {
		for i := 0; i < objGrid-1; i++ {
			a := j*objGrid + i + 1
			fmt.Fprintf(&sb, "f %d//1 %d//1 %d//1 %d//1\n", a, a+1, a+objGrid+1, a+objGrid)
		}
	}
	p := filepath.Join(dir, "tester.obj")
	if err := os.WriteFile(p, []byte(sb.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestLoadOBJGarment(t *testing.T) {
	m, err := LoadOBJGarment(writeGridOBJ(t, t.TempDir()))
	if err != nil {
		t.Fatal(err)
	}
	if got := len(m.Tris) / 3; got != 32 {
		t.Errorf("triangles = %d, want 32", got)
	}
	if m.N != 25 || m.Name != "obj:tester" || m.PinMode != PinCollar {
		t.Errorf("N=%d name=%q pin=%q", m.N, m.Name, m.PinMode)
	}
	nf := 0
	for _, f := range m.Fixed {
		if f {
			nf++
		}
	}
	if !m.HasFixed || nf != objGrid {
		t.Errorf("fixed count = %d, want %d", nf, objGrid)
	}
}

func TestLoadOBJGarmentErrors(t *testing.T) {
	dir := t.TempDir()
	small := filepath.Join(dir, "small.obj")
	if err := os.WriteFile(small, []byte("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if m, err := LoadOBJGarment(small); err == nil || m != nil {
		t.Errorf("3-vertex OBJ: got (%v, %v), want error", m, err)
	}
	if m, err := LoadOBJGarment(filepath.Join(dir, "missing.obj")); err == nil || m != nil {
		t.Errorf("missing file: got (%v, %v), want error", m, err)
	}
}

func TestSampleGarmentKinds(t *testing.T) {
	rng := NewRNG(3)
	seen := map[string]int{}
	for i := 0; i < 200; i++ {
		m, err := SampleGarment(rng, 80, 160, nil)
		if err != nil {
			t.Fatal(err)
		}
		seen[m.Name]++
	}
	for _, k := range []string{"cape", "poncho", "skirt", "dress", "tunic", "banner", "sheet"} {
		if seen[k] == 0 {
			t.Errorf("kind %q never sampled: %v", k, seen)
		}
	}
	if len(seen) != 7 {
		t.Errorf("saw %d kinds, want 7: %v", len(seen), seen)
	}
}

func TestSampleGarmentCustomObj(t *testing.T) {
	obj, err := LoadOBJGarment(writeGridOBJ(t, t.TempDir()))
	if err != nil {
		t.Fatal(err)
	}
	rng := NewRNG(5)
	hits := 0
	for i := 0; i < 200; i++ {
		m, err := SampleGarment(rng, 80, 160, []*Mesh{obj})
		if err != nil {
			t.Fatal(err)
		}
		if m == obj {
			hits++
		}
	}
	if hits < 20 || hits > 90 {
		t.Errorf("custom OBJ drawn %d/200 times, want about 25%%", hits)
	}
}
