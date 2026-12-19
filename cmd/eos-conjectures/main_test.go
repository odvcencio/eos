package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeSyntheticOraiPDB(t *testing.T, dir, name string, radius float64) string {
	t.Helper()
	var b strings.Builder
	gateIDs := []int{170, 171, 178}
	atomIdx := 1
	for ci := 0; ci < 12; ci++ {
		chainID := byte('A' + ci)
		angle := float64(ci%6) * (2.0 * math.Pi / 6.0)
		if ci >= 6 {
			radius += 0
		} // second hexamer shares the geometry
		x := radius * math.Cos(angle)
		y := radius * math.Sin(angle)
		for ri, resID := range gateIDs {
			z := float64(ri) * 1.5
			fmt.Fprintf(&b, "ATOM  %5d  CA  GLU %c%4d    %8.3f%8.3f%8.3f  1.00 20.00           C\n", atomIdx, chainID, resID, x, y, z)
			atomIdx++
		}
	}
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte(b.String()), 0o644); err != nil {
		t.Fatalf("write %s: %v", p, err)
	}
	return p
}

func writeSyntheticCleftPDB(t *testing.T, dir, name string) string {
	t.Helper()
	records := []struct {
		resName string
		resID   int
		x, y, z float64
	}{
		{"ASP", 1, 0, 0, 0},
		{"GLU", 2, 5, 0, 0},
		{"LYS", 3, -5, 0, 0},
		{"ARG", 4, 0, 5, 0},
		{"HIS", 5, 0, -5, 0},
		{"ALA", 6, 0, 0, 20},
	}
	var b strings.Builder
	for i, rec := range records {
		fmt.Fprintf(&b, "ATOM  %5d  CA  %3s A%4d    %8.3f%8.3f%8.3f  1.00 20.00           C\n",
			i+1, rec.resName, rec.resID, rec.x, rec.y, rec.z)
	}
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte(b.String()), 0o644); err != nil {
		t.Fatalf("write %s: %v", p, err)
	}
	return p
}

func TestCLIAllJSONAndStructures(t *testing.T) {
	dir := t.TempDir()
	closedPath := writeSyntheticOraiPDB(t, dir, "closed.pdb", 3.5)
	openPath := writeSyntheticOraiPDB(t, dir, "open.pdb", 6.0)
	cleftPath := writeSyntheticCleftPDB(t, dir, "cleft.pdb")

	var stdout, stderr bytes.Buffer
	code := run([]string{
		"all", "--json",
		"--orai-closed", closedPath,
		"--orai-open", openPath,
		"--cleft-pdb", cleftPath,
	}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("run exited %d, stderr=%s", code, stderr.String())
	}

	var rep cliReport
	if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
		t.Fatalf("invalid json: %v\n%s", err, stdout.String())
	}
	if rep.Orai == nil || rep.MRI == nil || rep.Hydrogenase == nil {
		t.Fatalf("expected all three sections, got %+v", rep)
	}
	if len(rep.Orai.Regimes) != 3 {
		t.Fatalf("orai regimes = %d, want 3", len(rep.Orai.Regimes))
	}
	if !rep.Orai.PNP.Converged || rep.Orai.PNP.FixedCharge != -0.5 {
		t.Fatalf("unexpected PNP result: %+v", rep.Orai.PNP)
	}
	if rep.Orai.ClosedGeometry == nil || rep.Orai.OpenGeometry == nil {
		t.Fatalf("expected both closed and open Orai geometries")
	}
	if math.Abs(rep.Orai.ClosedGeometry.MeanRadiusA-3.5) > 1e-2 {
		t.Fatalf("closed mean radius = %g, want 3.5", rep.Orai.ClosedGeometry.MeanRadiusA)
	}
	if math.Abs(rep.Orai.OpenGeometry.MeanRadiusA-6.0) > 1e-2 {
		t.Fatalf("open mean radius = %g, want 6.0", rep.Orai.OpenGeometry.MeanRadiusA)
	}
	if rep.Orai.ClosedProfile == nil || rep.Orai.OpenProfile == nil || len(rep.Orai.OpenHexamers) != 2 {
		t.Fatalf("expected profiles and two open hexamers: profile closed=%v open=%v hexamers=%d", rep.Orai.ClosedProfile != nil, rep.Orai.OpenProfile != nil, len(rep.Orai.OpenHexamers))
	}
	if len(rep.MRI.Feasibility) == 0 || len(rep.Hydrogenase.EnvSweep) == 0 {
		t.Fatalf("expected MRI feasibility and hydrogenase environment sweep")
	}
	if rep.MRI.PhaseSNR.Trials != 200 || rep.MRI.PhaseSNR.TESeconds != 0.030 || rep.MRI.PhaseSNR.PhaseNoiseRad != 0.05 {
		t.Fatalf("unexpected MRI PhaseSNR params: %+v", rep.MRI.PhaseSNR)
	}
	if len(rep.Hydrogenase.ExchangeSweep) != 6 {
		t.Fatalf("hydrogenase sweep = %d, want 6", len(rep.Hydrogenase.ExchangeSweep))
	}
	if len(rep.Hydrogenase.SyntrophicShift) != 7 {
		t.Fatalf("syntrophic shift = %d, want 7", len(rep.Hydrogenase.SyntrophicShift))
	}
	cleft := rep.Hydrogenase.BindingCleft
	if cleft == nil {
		t.Fatalf("expected binding cleft report")
	}
	if cleft.NumResidues != 6 || cleft.AcidicCount != 2 || cleft.BasicCount != 2 || cleft.HistidineCount != 1 || cleft.NetChargeEstimate != 0 {
		t.Fatalf("unexpected binding cleft report: %+v", cleft)
	}
}

func TestCLISubcommandsAndErrors(t *testing.T) {
	// Default mode runs all sections in text format.
	var stdout, stderr bytes.Buffer
	if code := run(nil, &stdout, &stderr); code != 0 {
		t.Fatalf("default run exited %d: %s", code, stderr.String())
	}
	for _, want := range []string{"Conjecture #208", "Conjecture #233", "Conjecture #13", "Feasibility 3.0T", "Env sweep pH="} {
		if !strings.Contains(stdout.String(), want) {
			t.Fatalf("text output missing %q:\n%s", want, stdout.String())
		}
	}

	// Individual subcommands populate only their own section in JSON mode.
	for _, tc := range []struct {
		mode string
		want string
	}{
		{"orai", "orai"},
		{"mri", "mri"},
		{"hydrogenase", "hydrogenase"},
	} {
		t.Run(tc.mode, func(t *testing.T) {
			var out, errBuf bytes.Buffer
			if code := run([]string{"--json", tc.mode}, &out, &errBuf); code != 0 {
				t.Fatalf("run %s exited %d: %s", tc.mode, code, errBuf.String())
			}
			var raw map[string]json.RawMessage
			if err := json.Unmarshal(out.Bytes(), &raw); err != nil {
				t.Fatalf("invalid json: %v", err)
			}
			if len(raw) != 1 || raw[tc.want] == nil {
				t.Fatalf("expected only %q key, got %v", tc.want, raw)
			}
		})
	}

	// Chain filters can select one hexamer or override the shared fallback.
	filterPath := writeSyntheticOraiPDB(t, t.TempDir(), "two-hexamers.pdb", 3.5)
	for _, tc := range []struct {
		flags []string
		want  []string
	}{
		{[]string{"--chains", "A-F"}, []string{"A", "B", "C", "D", "E", "F"}},
		{[]string{"--chains", "A-F", "--orai-closed-chains", "G-L"}, []string{"G", "H", "I", "J", "K", "L"}},
		{[]string{"--chains", "G-L", "--orai-open-chains", "A-F"}, []string{"A", "B", "C", "D", "E", "F"}},
	} {
		args := append([]string{"orai", "--json", "--orai-closed", filterPath, "--orai-open", filterPath}, tc.flags...)
		var out, errBuf bytes.Buffer
		if code := run(args, &out, &errBuf); code != 0 {
			t.Fatalf("filter run exit %d: %s", code, errBuf.String())
		}
		var rep cliReport
		if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
			t.Fatal(err)
		}
		if len(rep.Orai.ClosedGeometry.ChainIDs) != 6 || len(rep.Orai.OpenGeometry.ChainIDs) != 6 || math.Abs(rep.Orai.ClosedGeometry.MeanRadiusA-3.5) > 1e-2 || math.Abs(rep.Orai.OpenGeometry.MeanRadiusA-3.5) > 1e-2 {
			t.Fatalf("geometries closed=%+v open=%+v", rep.Orai.ClosedGeometry, rep.Orai.OpenGeometry)
		}
	}
	var badOut, badErr bytes.Buffer
	if code := run([]string{"orai", "--orai-closed", filterPath, "--chains", "!bad"}, &badOut, &badErr); code != 1 {
		t.Fatalf("malformed filter exit %d", code)
	}

	stdout.Reset()
	stderr.Reset()
	if code := run([]string{"bogus"}, &stdout, &stderr); code != 2 {
		t.Fatalf("bogus mode exited %d, want 2", code)
	}

	// Missing PDB file exits 1.
	stdout.Reset()
	stderr.Reset()
	if code := run([]string{"hydrogenase", "--cleft-pdb", filepath.Join(t.TempDir(), "missing.pdb")}, &stdout, &stderr); code != 1 {
		t.Fatalf("missing cleft pdb exited %d, want 1", code)
	}
}
