package viaalign

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// Vec3 holds 3D atomic coordinates in Angstroms.
type Vec3 struct {
	X, Y, Z float64
}

// Residue holds a single protein residue's C-alpha record.
type Residue struct {
	Name   string  // 3-letter residue code (e.g. "ALA")
	Code   byte    // 1-letter amino acid code (e.g. 'A', 'X' if unknown)
	AuthID int     // Author sequence number
	CA     Vec3    // C-alpha coordinates in Angstroms
	BFact  float64 // B-factor or pLDDT
}

// Chain holds an ordered slice of residues with C-alpha atoms from one chain.
type Chain struct {
	Name      string
	ChainID   string
	Title     string
	Residues  []Residue
	Predicted bool
}

// Len returns the number of C-alpha residues in the chain.
func (c *Chain) Len() int {
	if c == nil {
		return 0
	}
	return len(c.Residues)
}

var threeToOne = map[string]byte{
	"ALA": 'A', "ARG": 'R', "ASN": 'N', "ASP": 'D', "CYS": 'C',
	"GLN": 'Q', "GLU": 'E', "GLY": 'G', "HIS": 'H', "ILE": 'I',
	"LEU": 'L', "LYS": 'K', "MET": 'M', "PHE": 'F', "PRO": 'P',
	"SER": 'S', "THR": 'T', "TRP": 'W', "TYR": 'Y', "VAL": 'V',
	// Common modified residues mapped to parent amino acid.
	"MSE": 'M', "SEC": 'U', "PYL": 'O', "HSD": 'H', "HSE": 'H',
	"HSP": 'H', "HID": 'H', "HIE": 'H', "HIP": 'H', "CYX": 'C',
	"SEP": 'S', "TPO": 'T', "PTR": 'Y', "CSO": 'C', "CSD": 'C',
	"MLY": 'K', "KCX": 'K', "PCA": 'Q',
}

func residueOneLetter(resName string) byte {
	if b, ok := threeToOne[strings.ToUpper(strings.TrimSpace(resName))]; ok {
		return b
	}
	return 'X'
}

// ParseFile reads a PDB or mmCIF file (plain or .gz) and returns protein chains
// from the first model. Memory-safe pure-Go implementation (no mkdssp/zlib/CGo).
func ParseFile(path string) ([]*Chain, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var r io.Reader = f
	if strings.HasSuffix(strings.ToLower(path), ".gz") {
		gz, err := gzip.NewReader(f)
		if err != nil {
			return nil, fmt.Errorf("viaalign: gzip open %s: %w", path, err)
		}
		defer gz.Close()
		r = gz
	}
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, fmt.Errorf("viaalign: read %s: %w", path, err)
	}

	base := filepath.Base(path)
	low := strings.ToLower(base)
	for _, ext := range []string{".gz", ".cif", ".mmcif", ".pdb", ".ent"} {
		if strings.HasSuffix(low, ext) {
			base = base[:len(base)-len(ext)]
			low = low[:len(low)-len(ext)]
		}
	}

	if strings.Contains(strings.ToLower(path), ".cif") || bytes.Contains(data[:min(len(data), 4096)], []byte("_atom_site.")) {
		return ParseCIF(bytes.NewReader(data), base)
	}
	return ParsePDB(bytes.NewReader(data), base)
}

// ParsePDB parses C-alpha atoms from the first model of a PDB stream.
func ParsePDB(r io.Reader, name string) ([]*Chain, error) {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)

	var title string
	predicted := false
	chainsByID := map[string]*Chain{}
	var order []string
	seenRes := map[string]bool{}
	inModel := false

	for sc.Scan() {
		line := sc.Text()
		if len(line) < 4 {
			continue
		}
		if strings.HasPrefix(line, "TITLE") && title == "" && len(line) > 10 {
			title = strings.TrimSpace(line[10:])
			up := strings.ToUpper(title)
			if strings.Contains(up, "ALPHAFOLD") || strings.Contains(up, "ESMFOLD") {
				predicted = true
			}
			continue
		}
		if strings.HasPrefix(line, "MODEL") {
			if inModel {
				break
			}
			inModel = true
			continue
		}
		if strings.HasPrefix(line, "ENDMDL") {
			break
		}
		if !strings.HasPrefix(line, "ATOM  ") && !strings.HasPrefix(line, "HETATM") {
			continue
		}
		if len(line) < 54 {
			continue
		}
		atomName := strings.TrimSpace(line[12:16])
		if atomName != "CA" {
			continue
		}
		altLoc := line[16]
		if altLoc != ' ' && altLoc != 'A' && altLoc != '1' {
			continue
		}
		resName := strings.TrimSpace(line[17:20])
		if strings.HasPrefix(line, "HETATM") {
			if _, ok := threeToOne[strings.ToUpper(resName)]; !ok {
				continue
			}
		}
		chainID := strings.TrimSpace(line[21:22])
		if chainID == "" {
			chainID = "A"
		}
		seqStr := strings.TrimSpace(line[22:26])
		iCode := ""
		if len(line) > 26 {
			iCode = strings.TrimSpace(line[26:27])
		}
		resKey := chainID + ":" + seqStr + ":" + iCode
		if seenRes[resKey] {
			continue
		}
		x, err1 := strconv.ParseFloat(strings.TrimSpace(line[30:38]), 64)
		y, err2 := strconv.ParseFloat(strings.TrimSpace(line[38:46]), 64)
		z, err3 := strconv.ParseFloat(strings.TrimSpace(line[46:54]), 64)
		if err1 != nil || err2 != nil || err3 != nil {
			continue
		}
		bf := 0.0
		if len(line) >= 66 {
			if v, err := strconv.ParseFloat(strings.TrimSpace(line[60:66]), 64); err == nil {
				bf = v
			}
		}
		authID, _ := strconv.Atoi(seqStr)
		seenRes[resKey] = true

		ch := chainsByID[chainID]
		if ch == nil {
			ch = &Chain{Name: name + "_" + chainID, ChainID: chainID, Title: title, Predicted: predicted}
			chainsByID[chainID] = ch
			order = append(order, chainID)
		}
		ch.Residues = append(ch.Residues, Residue{
			Name:   resName,
			Code:   residueOneLetter(resName),
			AuthID: authID,
			CA:     Vec3{X: x, Y: y, Z: z},
			BFact:  bf,
		})
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	return finalizeChains(chainsByID, order), nil
}

// ParseCIF parses C-alpha atoms from the first model of an mmCIF stream.
func ParseCIF(r io.Reader, name string) ([]*Chain, error) {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)

	var title string
	hasExpMethod := false
	hasPLDDT := false

	inLoop := false
	inAtomSite := false
	var cols []string
	colIdx := map[string]int{}
	chainsByID := map[string]*Chain{}
	var order []string
	seenRes := map[string]bool{}
	firstModel := ""

	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			if inAtomSite && len(order) > 0 {
				inAtomSite = false
				inLoop = false
				cols = nil
			}
			continue
		}
		if strings.HasPrefix(line, "_struct.title") && title == "" {
			fields := splitCIFRow(line)
			if len(fields) >= 2 {
				title = strings.TrimSpace(fields[1])
			}
			continue
		}
		if strings.HasPrefix(line, "_exptl.method") {
			hasExpMethod = true
			continue
		}
		if strings.Contains(line, "_ma_qa_metric_local.") {
			hasPLDDT = true
			continue
		}
		if line == "loop_" {
			inLoop = true
			inAtomSite = false
			cols = nil
			colIdx = map[string]int{}
			continue
		}
		if inLoop && strings.HasPrefix(line, "_") {
			if strings.HasPrefix(line, "_atom_site.") {
				inAtomSite = true
			}
			colIdx[line] = len(cols)
			cols = append(cols, line)
			continue
		}
		if !inAtomSite {
			continue
		}
		fields := splitCIFRow(line)
		if len(fields) < len(cols) {
			inAtomSite = false
			continue
		}
		get := func(key string) string {
			if idx, ok := colIdx[key]; ok && idx < len(fields) {
				return fields[idx]
			}
			return ""
		}

		groupPDB := get("_atom_site.group_PDB")
		if groupPDB != "ATOM" && groupPDB != "HETATM" {
			continue
		}
		atomID := get("_atom_site.label_atom_id")
		if atomID == "" {
			atomID = get("_atom_site.auth_atom_id")
		}
		if atomID != "CA" {
			continue
		}
		altID := get("_atom_site.label_alt_id")
		if altID != "" && altID != "." && altID != "?" && altID != "A" && altID != "1" {
			continue
		}
		modelNum := get("_atom_site.pdbx_PDB_model_num")
		if modelNum != "" && modelNum != "." {
			if firstModel == "" {
				firstModel = modelNum
			} else if modelNum != firstModel {
				continue
			}
		}

		resName := get("_atom_site.auth_comp_id")
		if resName == "" || resName == "." || resName == "?" {
			resName = get("_atom_site.label_comp_id")
		}
		if groupPDB == "HETATM" {
			if _, ok := threeToOne[strings.ToUpper(resName)]; !ok {
				continue
			}
		}
		chainID := get("_atom_site.auth_asym_id")
		if chainID == "" || chainID == "." || chainID == "?" {
			chainID = get("_atom_site.label_asym_id")
		}
		if chainID == "" || chainID == "." {
			chainID = "A"
		}
		seqStr := get("_atom_site.auth_seq_id")
		if seqStr == "" || seqStr == "." || seqStr == "?" {
			seqStr = get("_atom_site.label_seq_id")
		}
		insCode := get("_atom_site.pdbx_PDB_ins_code")
		if insCode == "." || insCode == "?" {
			insCode = ""
		}
		resKey := chainID + ":" + seqStr + ":" + insCode
		if seenRes[resKey] {
			continue
		}

		x, err1 := strconv.ParseFloat(get("_atom_site.Cartn_x"), 64)
		y, err2 := strconv.ParseFloat(get("_atom_site.Cartn_y"), 64)
		z, err3 := strconv.ParseFloat(get("_atom_site.Cartn_z"), 64)
		if err1 != nil || err2 != nil || err3 != nil {
			continue
		}
		bf, _ := strconv.ParseFloat(get("_atom_site.B_iso_or_equiv"), 64)
		authID, _ := strconv.Atoi(seqStr)
		seenRes[resKey] = true

		ch := chainsByID[chainID]
		if ch == nil {
			ch = &Chain{
				Name:      name + "_" + chainID,
				ChainID:   chainID,
				Title:     title,
				Predicted: hasPLDDT && !hasExpMethod,
			}
			chainsByID[chainID] = ch
			order = append(order, chainID)
		}
		ch.Residues = append(ch.Residues, Residue{
			Name:   resName,
			Code:   residueOneLetter(resName),
			AuthID: authID,
			CA:     Vec3{X: x, Y: y, Z: z},
			BFact:  bf,
		})
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	// Backfill title & predicted flags if _struct.title / _exptl.method appeared after _atom_site.
	pred := hasPLDDT && !hasExpMethod
	for _, id := range order {
		if ch := chainsByID[id]; ch != nil {
			if ch.Title == "" {
				ch.Title = title
			}
			ch.Predicted = pred
		}
	}
	return finalizeChains(chainsByID, order), nil
}

func finalizeChains(byID map[string]*Chain, order []string) []*Chain {
	out := make([]*Chain, 0, len(order))
	for _, id := range order {
		ch := byID[id]
		if ch != nil && len(ch.Residues) > 0 {
			out = append(out, ch)
		}
	}
	return out
}

func splitCIFRow(line string) []string {
	var fields []string
	i := 0
	n := len(line)
	for i < n {
		for i < n && (line[i] == ' ' || line[i] == '\t') {
			i++
		}
		if i >= n {
			break
		}
		if line[i] == '\'' || line[i] == '"' {
			q := line[i]
			i++
			start := i
			for i < n {
				if line[i] == q && (i+1 == n || line[i+1] == ' ' || line[i+1] == '\t') {
					break
				}
				i++
			}
			fields = append(fields, line[start:i])
			if i < n {
				i++
			}
		} else {
			start := i
			for i < n && line[i] != ' ' && line[i] != '\t' {
				i++
			}
			fields = append(fields, line[start:i])
		}
	}
	return fields
}
