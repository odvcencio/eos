package viaalign

import (
	"fmt"
	"io"
	"math"
	"strings"
)

// WriteSuperposedPDB writes query residues as chain A and rigidly transformed
// target residues (fit.Apply(target.CA)) as chain B in PDB C-alpha ATOM format.
// It includes REMARK lines recording the fit RMSD and pair count, TER separators
// after each chain, and a trailing END record.
func WriteSuperposedPDB(w io.Writer, query, target *Chain, fit Fit) error {
	if w == nil {
		return fmt.Errorf("viaalign: nil writer")
	}
	if query == nil {
		return fmt.Errorf("viaalign: nil query chain")
	}
	if target == nil {
		return fmt.Errorf("viaalign: nil target chain")
	}
	if math.IsNaN(fit.RMSD) || math.IsInf(fit.RMSD, 0) {
		return fmt.Errorf("viaalign: non-finite fit RMSD %v", fit.RMSD)
	}

	if _, err := fmt.Fprintf(w, "REMARK   1 VIAALIGN SUPERPOSITION: A=%s B=%s\n",
		sanitizeRemark(query.Name), sanitizeRemark(target.Name)); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "REMARK   2 FIT RMSD: %.4f ANGSTROMS\n", fit.RMSD); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "REMARK   3 FIT PAIRS: %d\n", fit.Pairs); err != nil {
		return err
	}

	serial := 1
	var err error
	serial, err = writeChainCA(w, query, 'A', serial, func(v Vec3) Vec3 { return v })
	if err != nil {
		return err
	}
	_, err = writeChainCA(w, target, 'B', serial, fit.Apply)
	if err != nil {
		return err
	}
	_, err = io.WriteString(w, "END\n")
	return err
}

func writeChainCA(w io.Writer, c *Chain, chainID byte, serial int, xform func(Vec3) Vec3) (int, error) {
	if len(c.Residues) == 0 {
		return serial, nil
	}
	usedSeq := make(map[int]bool, len(c.Residues))
	nextSeq := 1
	var lastResName string
	var lastSeq int

	for _, res := range c.Residues {
		pos := xform(res.CA)
		if !isFiniteVec3(pos) {
			return serial, fmt.Errorf("viaalign: non-finite coordinate in chain %q", c.Name)
		}
		if pos.X < -999.999 || pos.X > 9999.999 ||
			pos.Y < -999.999 || pos.Y > 9999.999 ||
			pos.Z < -999.999 || pos.Z > 9999.999 {
			return serial, fmt.Errorf("viaalign: coordinate out of PDB range in chain %q: (%.3f, %.3f, %.3f)",
				c.Name, pos.X, pos.Y, pos.Z)
		}
		resName := formatResName(res.Name)
		seq := res.AuthID
		if seq < -999 || seq > 9999 || seq == 0 || usedSeq[seq] {
			for usedSeq[nextSeq] {
				nextSeq++
			}
			seq = nextSeq
			if seq > 9999 {
				seq = ((seq - 1) % 9999) + 1
			}
			nextSeq++
		}
		usedSeq[seq] = true

		bf := res.BFact
		if math.IsNaN(bf) || math.IsInf(bf, 0) {
			bf = 0
		} else if bf < -99.99 {
			bf = -99.99
		} else if bf > 999.99 {
			bf = 999.99
		}

		atomSerial := ((serial - 1) % 99999) + 1
		if _, err := fmt.Fprintf(w, "ATOM  %5d  CA  %3s %c%4d    %8.3f%8.3f%8.3f  1.00%6.2f           C\n",
			atomSerial, resName, chainID, seq, pos.X, pos.Y, pos.Z, bf); err != nil {
			return serial, err
		}
		serial++
		lastResName = resName
		lastSeq = seq
	}

	terSerial := ((serial - 1) % 99999) + 1
	if _, err := fmt.Fprintf(w, "TER   %5d      %3s %c%4d\n", terSerial, lastResName, chainID, lastSeq); err != nil {
		return serial, err
	}
	serial++
	return serial, nil
}

func formatResName(name string) string {
	s := strings.ToUpper(strings.TrimSpace(name))
	if s == "" {
		return "UNK"
	}
	if len(s) > 3 {
		return s[:3]
	}
	return s
}

func sanitizeRemark(s string) string {
	s = strings.ReplaceAll(s, "\r", " ")
	s = strings.ReplaceAll(s, "\n", " ")
	return strings.TrimSpace(s)
}

func isFiniteVec3(v Vec3) bool {
	return !math.IsNaN(v.X) && !math.IsInf(v.X, 0) &&
		!math.IsNaN(v.Y) && !math.IsInf(v.Y, 0) &&
		!math.IsNaN(v.Z) && !math.IsInf(v.Z, 0)
}
