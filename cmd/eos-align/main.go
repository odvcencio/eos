package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"m31labs.dev/eos/science/bio/viaalign"
)

type alignOutput struct {
	Query       string  `json:"query"`
	Target      string  `json:"target"`
	Z           float64 `json:"z"`
	S           float64 `json:"s"`
	Aligned     int     `json:"aligned"`
	RMSD        float64 `json:"rmsd"`
	CoreRMSD    float64 `json:"core_rmsd"`
	CorePairs   int     `json:"core_pairs"`
	Identity    float64 `json:"identity"`
	QueryLen    int     `json:"query_len"`
	TargetLen   int     `json:"target_len"`
	QueryStart  int     `json:"query_start"`
	QueryEnd    int     `json:"query_end"`
	TargetStart int     `json:"target_start"`
	TargetEnd   int     `json:"target_end"`
	Cover       float64 `json:"cover"`
	Blocks      string  `json:"blocks"`
	QueryAln    string  `json:"query_aln,omitempty"`
	TargetAln   string  `json:"target_aln,omitempty"`
}

func toAlignOutput(r viaalign.Result, includeAln bool) alignOutput {
	out := alignOutput{
		Query:       r.Query,
		Target:      r.Target,
		Z:           r.Z,
		S:           r.S,
		Aligned:     r.Aligned,
		RMSD:        r.RMSD,
		CoreRMSD:    r.CoreFit.RMSD,
		CorePairs:   r.CoreFit.Pairs,
		Identity:    r.Identity,
		QueryLen:    r.QueryLen,
		TargetLen:   r.TargetLen,
		QueryStart:  r.QueryStart,
		QueryEnd:    r.QueryEnd,
		TargetStart: r.TargetStart,
		TargetEnd:   r.TargetEnd,
		Cover:       r.Cover,
		Blocks:      r.Blocks,
	}
	if includeAln {
		out.QueryAln = r.QueryAln
		out.TargetAln = r.TargetAln
	}
	return out
}

type reverseCheckOutput struct {
	Forward           alignOutput `json:"forward"`
	Reversed          alignOutput `json:"reversed"`
	DeltaZ            float64     `json:"delta_z"`
	FalsePositiveRisk bool        `json:"false_positive_risk"`
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		printUsage(stderr)
		return 2
	}
	switch args[0] {
	case "align":
		return cmdAlign(args[1:], stdout, stderr)
	case "reverse-check":
		return cmdReverseCheck(args[1:], stdout, stderr)
	case "search":
		return cmdSearch(args[1:], stdout, stderr)
	case "-h", "--help", "help":
		printUsage(stdout)
		return 0
	default:
		fmt.Fprintf(stderr, "eos-align: unknown subcommand %q\n", args[0])
		printUsage(stderr)
		return 2
	}
}

func printUsage(w io.Writer) {
	fmt.Fprintln(w, "usage:")
	fmt.Fprintln(w, "  eos-align align <query.cif|pdb> <target.cif|pdb> [--json]")
	fmt.Fprintln(w, "  eos-align reverse-check <query.cif|pdb> <target.cif|pdb> [--json]")
	fmt.Fprintln(w, "  eos-align search <query.cif|pdb> <dir> [--min-z 2.0] [--max-hits 50] [--exhaustive] [--json]")
}

func cmdAlign(args []string, stdout, stderr io.Writer) int {
	flags := flag.NewFlagSet("align", flag.ContinueOnError)
	flags.SetOutput(stderr)
	asJSON := flags.Bool("json", false, "output JSON")
	if err := flags.Parse(reorderArgs(args, nil)); err != nil {
		return 2
	}
	if flags.NArg() != 2 {
		fmt.Fprintln(stderr, "usage: eos-align align <query.cif|pdb> <target.cif|pdb> [--json]")
		return 2
	}
	query, err := loadFirstChain(flags.Arg(0))
	if err != nil {
		fmt.Fprintf(stderr, "eos-align: %v\n", err)
		return 1
	}
	target, err := loadFirstChain(flags.Arg(1))
	if err != nil {
		fmt.Fprintf(stderr, "eos-align: %v\n", err)
		return 1
	}

	res := viaalign.Align(query, target)
	if *asJSON {
		return writeJSON(stdout, stderr, toAlignOutput(res, true))
	}
	fmt.Fprintf(stdout, "%s\tcore=%.2f(%d)\n", res.FormatTSV(), res.CoreFit.RMSD, res.CoreFit.Pairs)
	return 0
}

func cmdReverseCheck(args []string, stdout, stderr io.Writer) int {
	flags := flag.NewFlagSet("reverse-check", flag.ContinueOnError)
	flags.SetOutput(stderr)
	asJSON := flags.Bool("json", false, "output JSON")
	if err := flags.Parse(reorderArgs(args, nil)); err != nil {
		return 2
	}
	if flags.NArg() != 2 {
		fmt.Fprintln(stderr, "usage: eos-align reverse-check <query.cif|pdb> <target.cif|pdb> [--json]")
		return 2
	}
	query, err := loadFirstChain(flags.Arg(0))
	if err != nil {
		fmt.Fprintf(stderr, "eos-align: %v\n", err)
		return 1
	}
	target, err := loadFirstChain(flags.Arg(1))
	if err != nil {
		fmt.Fprintf(stderr, "eos-align: %v\n", err)
		return 1
	}

	fwd := viaalign.Align(query, target)
	rev := viaalign.Align(query, reverseChain(target))
	deltaZ := fwd.Z - rev.Z
	fpRisk := fwd.Z >= 2.0 && rev.Z >= 2.0 && deltaZ < 1.5

	out := reverseCheckOutput{
		Forward:           toAlignOutput(fwd, false),
		Reversed:          toAlignOutput(rev, false),
		DeltaZ:            deltaZ,
		FalsePositiveRisk: fpRisk,
	}
	if *asJSON {
		return writeJSON(stdout, stderr, out)
	}
	fmt.Fprintf(stdout, "forward\t%s\tZ=%.2f\tRMSD=%.2f\tcore=%.2f(%d)\taligned=%d\n",
		fwd.Target, fwd.Z, fwd.RMSD, fwd.CoreFit.RMSD, fwd.CoreFit.Pairs, fwd.Aligned)
	fmt.Fprintf(stdout, "reversed\t%s\tZ=%.2f\tRMSD=%.2f\tcore=%.2f(%d)\taligned=%d\n",
		rev.Target, rev.Z, rev.RMSD, rev.CoreFit.RMSD, rev.CoreFit.Pairs, rev.Aligned)
	fmt.Fprintf(stdout, "delta_z=%.2f\tfalse_positive_risk=%t\n", deltaZ, fpRisk)
	return 0
}

func cmdSearch(args []string, stdout, stderr io.Writer) int {
	flags := flag.NewFlagSet("search", flag.ContinueOnError)
	flags.SetOutput(stderr)
	minZ := flags.Float64("min-z", 2.0, "minimum Z-score")
	maxHits := flags.Int("max-hits", 50, "maximum number of hits")
	exhaustive := flags.Bool("exhaustive", false, "skip heuristic filtering")
	asJSON := flags.Bool("json", false, "output JSON")
	valueFlags := map[string]bool{"min-z": true, "max-hits": true}
	if err := flags.Parse(reorderArgs(args, valueFlags)); err != nil {
		return 2
	}
	if flags.NArg() != 2 {
		fmt.Fprintln(stderr, "usage: eos-align search <query.cif|pdb> <dir> [--min-z 2.0] [--max-hits 50] [--exhaustive] [--json]")
		return 2
	}

	query, err := loadFirstChain(flags.Arg(0))
	if err != nil {
		fmt.Fprintf(stderr, "eos-align: %v\n", err)
		return 1
	}

	dir := flags.Arg(1)
	info, err := os.Stat(dir)
	if err != nil {
		fmt.Fprintf(stderr, "eos-align: %v\n", err)
		return 1
	}
	if !info.IsDir() {
		fmt.Fprintf(stderr, "eos-align: %s is not a directory\n", dir)
		return 1
	}

	var targets []*viaalign.Chain
	walkErr := filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			fmt.Fprintf(stderr, "eos-align: skip %s: %v\n", path, err)
			return nil
		}
		if d.IsDir() {
			return nil
		}
		if !isStructureFile(d.Name()) {
			return nil
		}
		chains, err := viaalign.ParseFile(path)
		if err != nil {
			fmt.Fprintf(stderr, "eos-align: skip %s: %v\n", path, err)
			return nil
		}
		if len(chains) == 0 {
			fmt.Fprintf(stderr, "eos-align: skip %s: no protein chains\n", path)
			return nil
		}
		targets = append(targets, chains...)
		return nil
	})
	if walkErr != nil {
		fmt.Fprintf(stderr, "eos-align: walk %s: %v\n", dir, walkErr)
		return 1
	}

	hits := viaalign.Search(query, targets, viaalign.Options{
		MinZ:       *minZ,
		MaxHits:    *maxHits,
		Exhaustive: *exhaustive,
	})
	if *asJSON {
		out := make([]alignOutput, 0, len(hits))
		for _, h := range hits {
			out = append(out, toAlignOutput(h, false))
		}
		return writeJSON(stdout, stderr, out)
	}
	for _, h := range hits {
		fmt.Fprintln(stdout, h.FormatTSV())
	}
	return 0
}

func loadFirstChain(path string) (*viaalign.Chain, error) {
	chains, err := viaalign.ParseFile(path)
	if err != nil {
		return nil, err
	}
	if len(chains) == 0 {
		return nil, fmt.Errorf("%s: no protein chains", path)
	}
	return chains[0], nil
}

func reverseChain(c *viaalign.Chain) *viaalign.Chain {
	n := len(c.Residues)
	rev := make([]viaalign.Residue, n)
	for i := 0; i < n; i++ {
		rev[i] = c.Residues[n-1-i]
	}
	return &viaalign.Chain{
		Name:      c.Name + "_rev",
		ChainID:   c.ChainID,
		Title:     c.Title,
		Residues:  rev,
		Predicted: c.Predicted,
	}
}

func isStructureFile(name string) bool {
	low := strings.ToLower(name)
	if strings.HasSuffix(low, ".gz") {
		low = strings.TrimSuffix(low, ".gz")
	}
	for _, ext := range []string{".pdb", ".cif", ".mmcif", ".ent"} {
		if strings.HasSuffix(low, ext) {
			return true
		}
	}
	return false
}

func reorderArgs(args []string, valueFlags map[string]bool) []string {
	var flags, pos []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			pos = append(pos, args[i+1:]...)
			break
		}
		if strings.HasPrefix(a, "-") && a != "-" {
			flags = append(flags, a)
			name := strings.TrimLeft(a, "-")
			if !strings.Contains(name, "=") && valueFlags[name] && i+1 < len(args) {
				i++
				flags = append(flags, args[i])
			}
			continue
		}
		pos = append(pos, a)
	}
	return append(flags, pos...)
}

func writeJSON(stdout, stderr io.Writer, v any) int {
	enc := json.NewEncoder(stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(v); err != nil {
		fmt.Fprintf(stderr, "eos-align: json encode: %v\n", err)
		return 1
	}
	return 0
}
