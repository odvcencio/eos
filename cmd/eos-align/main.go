package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"m31labs.dev/eos/science/bio/viaalign"
)

type alignOutput struct {
	Query       string         `json:"query"`
	Target      string         `json:"target"`
	Z           float64        `json:"z"`
	S           float64        `json:"s"`
	Aligned     int            `json:"aligned"`
	RMSD        float64        `json:"rmsd"`
	CoreRMSD    float64        `json:"core_rmsd"`
	CorePairs   int            `json:"core_pairs"`
	Identity    float64        `json:"identity"`
	QueryLen    int            `json:"query_len"`
	TargetLen   int            `json:"target_len"`
	QueryStart  int            `json:"query_start"`
	QueryEnd    int            `json:"query_end"`
	TargetStart int            `json:"target_start"`
	TargetEnd   int            `json:"target_end"`
	Cover       float64        `json:"cover"`
	Blocks      string         `json:"blocks"`
	QueryAln    string         `json:"query_aln,omitempty"`
	TargetAln   string         `json:"target_aln,omitempty"`
	Rotation    *[3][3]float64 `json:"rotation,omitempty"`
	Shift       *[3]float64    `json:"shift,omitempty"`
}

func selectFit(r viaalign.Result) viaalign.Fit {
	if r.CoreFit.Pairs >= 4 {
		return r.CoreFit
	}
	return r.Fit
}

func toAlignOutput(r viaalign.Result, includeAln, includeMatrix bool) alignOutput {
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
	if includeMatrix {
		fit := selectFit(r)
		rot := fit.Rotation
		shift := [3]float64{fit.Shift.X, fit.Shift.Y, fit.Shift.Z}
		out.Rotation = &rot
		out.Shift = &shift
	}
	return out
}

type batchScoreOutput struct {
	Target     string  `json:"target"`
	Length     int     `json:"length"`
	Score      float64 `json:"score"`
	BestOffset int     `json:"best_offset,omitempty"`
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
	case "batch-score":
		return cmdBatchScore(args[1:], stdout, stderr)
	case "gpu-scan":
		return cmdGpuScan(args[1:], stdout, stderr)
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
	fmt.Fprintln(w, "  eos-align align <query.cif|pdb> <target.cif|pdb> [--superpose <path>] [--matrix] [--json]")
	fmt.Fprintln(w, "  eos-align reverse-check <query.cif|pdb> <target.cif|pdb> [--superpose <path>] [--matrix] [--json]")
	fmt.Fprintln(w, "  eos-align search <query.cif|pdb> <dir> [--min-z 2.0] [--max-hits 50] [--exhaustive] [--json]")
	fmt.Fprintln(w, "  eos-align batch-score <query.cif|pdb> <dir> [--length N] [--json]")
	fmt.Fprintln(w, "  eos-align gpu-scan <query.cif|pdb> <dir> [--length N] [--device auto|cuda|cpu] [--repeat R] [--max-hits K] [--window-step S] [--align-top K] [--reverse-check] [--verify] [--json]")
}

func cmdAlign(args []string, stdout, stderr io.Writer) int {
	flags := flag.NewFlagSet("align", flag.ContinueOnError)
	flags.SetOutput(stderr)
	asJSON := flags.Bool("json", false, "output JSON")
	superposePath := flags.String("superpose", "", "write superposed PDB to path")
	showMatrix := flags.Bool("matrix", false, "include rotation matrix, shift, core_pairs, and core_rmsd")
	valueFlags := map[string]bool{"superpose": true}
	if err := flags.Parse(reorderArgs(args, valueFlags)); err != nil {
		return 2
	}
	if flags.NArg() != 2 {
		fmt.Fprintln(stderr, "usage: eos-align align <query.cif|pdb> <target.cif|pdb> [--superpose <path>] [--matrix] [--json]")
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
	if *superposePath != "" {
		if err := writeSuperposedFile(*superposePath, query, target, selectFit(res)); err != nil {
			fmt.Fprintf(stderr, "eos-align: %v\n", err)
			return 1
		}
	}
	if *asJSON {
		return writeJSON(stdout, stderr, toAlignOutput(res, true, *showMatrix))
	}
	fmt.Fprintf(stdout, "%s\tcore=%.2f(%d)\n", res.FormatTSV(), res.CoreFit.RMSD, res.CoreFit.Pairs)
	if *showMatrix {
		writeMatrixText(stdout, res)
	}
	return 0
}

func cmdReverseCheck(args []string, stdout, stderr io.Writer) int {
	flags := flag.NewFlagSet("reverse-check", flag.ContinueOnError)
	flags.SetOutput(stderr)
	asJSON := flags.Bool("json", false, "output JSON")
	superposePath := flags.String("superpose", "", "write superposed PDB to path")
	showMatrix := flags.Bool("matrix", false, "include rotation matrix, shift, core_pairs, and core_rmsd")
	valueFlags := map[string]bool{"superpose": true}
	if err := flags.Parse(reorderArgs(args, valueFlags)); err != nil {
		return 2
	}
	if flags.NArg() != 2 {
		fmt.Fprintln(stderr, "usage: eos-align reverse-check <query.cif|pdb> <target.cif|pdb> [--superpose <path>] [--matrix] [--json]")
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

	if *superposePath != "" {
		if err := writeSuperposedFile(*superposePath, query, target, selectFit(fwd)); err != nil {
			fmt.Fprintf(stderr, "eos-align: %v\n", err)
			return 1
		}
	}

	out := reverseCheckOutput{
		Forward:           toAlignOutput(fwd, false, *showMatrix),
		Reversed:          toAlignOutput(rev, false, *showMatrix),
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
	if *showMatrix {
		writeMatrixText(stdout, fwd)
	}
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

	targets, err := collectChains(flags.Arg(1), stderr)
	if err != nil {
		fmt.Fprintf(stderr, "eos-align: %v\n", err)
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
			out = append(out, toAlignOutput(h, false, false))
		}
		return writeJSON(stdout, stderr, out)
	}
	for _, h := range hits {
		fmt.Fprintln(stdout, h.FormatTSV())
	}
	return 0
}

func cmdBatchScore(args []string, stdout, stderr io.Writer) int {
	flags := flag.NewFlagSet("batch-score", flag.ContinueOnError)
	flags.SetOutput(stderr)
	lengthFlag := flags.Int("length", 0, "prefix length for batch scoring (0 uses query length)")
	asJSON := flags.Bool("json", false, "output JSON")
	valueFlags := map[string]bool{"length": true}
	if err := flags.Parse(reorderArgs(args, valueFlags)); err != nil {
		return 2
	}
	if flags.NArg() != 2 {
		fmt.Fprintln(stderr, "usage: eos-align batch-score <query.cif|pdb> <dir> [--length N] [--json]")
		return 2
	}
	if *lengthFlag < 0 {
		fmt.Fprintf(stderr, "eos-align: invalid --length %d\n", *lengthFlag)
		return 2
	}

	query, err := loadFirstChain(flags.Arg(0))
	if err != nil {
		fmt.Fprintf(stderr, "eos-align: %v\n", err)
		return 1
	}
	length := *lengthFlag
	if length == 0 {
		length = query.Len()
	}
	if query.Len() < length {
		fmt.Fprintf(stderr, "eos-align: query chain %q has %d residues, need at least %d\n", query.Name, query.Len(), length)
		return 1
	}

	allTargets, err := collectChains(flags.Arg(1), stderr)
	if err != nil {
		fmt.Fprintf(stderr, "eos-align: %v\n", err)
		return 1
	}
	eligible := make([]*viaalign.Chain, 0, len(allTargets))
	for _, c := range allTargets {
		if c.Len() >= length {
			eligible = append(eligible, c)
		}
	}

	scores, err := viaalign.BatchDALIScoreCPU(query, eligible, length)
	if err != nil {
		fmt.Fprintf(stderr, "eos-align: %v\n", err)
		return 1
	}

	out := make([]batchScoreOutput, len(eligible))
	for i, c := range eligible {
		out[i] = batchScoreOutput{
			Target: c.Name,
			Length: length,
			Score:  scores[i],
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Score != out[j].Score {
			return out[i].Score > out[j].Score
		}
		return out[i].Target < out[j].Target
	})

	if *asJSON {
		return writeJSON(stdout, stderr, out)
	}
	for _, r := range out {
		fmt.Fprintf(stdout, "%s\tlen=%d\tscore=%.4f\n", r.Target, r.Length, r.Score)
	}
	return 0
}

type refinedAlignmentOutput struct {
	alignOutput
	DeltaZ            float64 `json:"delta_z,omitempty"`
	FalsePositiveRisk bool    `json:"false_positive_risk,omitempty"`
}

type gpuScanOutput struct {
	Backend           string                   `json:"backend"`
	Device            string                   `json:"device"`
	UniqueTargets     int                      `json:"unique_targets"`
	BatchSize         int                      `json:"batch_size"`
	Length            int                      `json:"length"`
	Repeat            int                      `json:"repeat"`
	ElapsedMS         float64                  `json:"elapsed_ms"`
	PairsPerSec       float64                  `json:"pairs_per_sec"`
	Verified          bool                     `json:"verified,omitempty"`
	MaxAbsErr         float64                  `json:"max_abs_err,omitempty"`
	Hits              []batchScoreOutput       `json:"hits"`
	RefinedAlignments []refinedAlignmentOutput `json:"refined_alignments,omitempty"`
}

func cmdGpuScan(args []string, stdout, stderr io.Writer) int {
	flags := flag.NewFlagSet("gpu-scan", flag.ContinueOnError)
	flags.SetOutput(stderr)
	lengthFlag := flags.Int("length", 0, "prefix length (0 uses query length)")
	device := flags.String("device", "auto", "backend: auto, cuda, or cpu")
	repeat := flags.Int("repeat", 1, "repeat target batch")
	maxHits := flags.Int("max-hits", 20, "maximum hits (0 means all)")
	windowStep := flags.Int("window-step", 0, "sliding window step (0 disables windows)")
	alignTop := flags.Int("align-top", 0, "refine top hits with structural alignment")
	reverseCheck := flags.Bool("reverse-check", false, "compare refined hits against reversed targets")
	verify := flags.Bool("verify", false, "verify against CPU")
	asJSON := flags.Bool("json", false, "output JSON")
	valueFlags := map[string]bool{"length": true, "device": true, "repeat": true, "max-hits": true, "window-step": true, "align-top": true}
	if err := flags.Parse(reorderArgs(args, valueFlags)); err != nil {
		return 2
	}
	usage := "usage: eos-align gpu-scan <query.cif|pdb> <dir> [--length N] [--device auto|cuda|cpu] [--repeat R] [--max-hits K] [--window-step S] [--align-top K] [--reverse-check] [--verify] [--json]"
	if flags.NArg() != 2 {
		fmt.Fprintln(stderr, usage)
		return 2
	}
	if *lengthFlag < 0 {
		fmt.Fprintf(stderr, "eos-align: invalid --length %d\n", *lengthFlag)
		return 2
	}
	if *repeat < 1 {
		fmt.Fprintf(stderr, "eos-align: invalid --repeat %d\n", *repeat)
		return 2
	}
	if *windowStep < 0 {
		fmt.Fprintf(stderr, "eos-align: invalid --window-step %d\n", *windowStep)
		return 2
	}
	if *alignTop < 0 {
		fmt.Fprintf(stderr, "eos-align: invalid --align-top %d\n", *alignTop)
		return 2
	}
	if *device != "auto" && *device != "cuda" && *device != "cpu" {
		fmt.Fprintf(stderr, "eos-align: invalid --device %q\n", *device)
		return 2
	}
	query, err := loadFirstChain(flags.Arg(0))
	if err != nil {
		fmt.Fprintf(stderr, "eos-align: %v\n", err)
		return 1
	}
	length := *lengthFlag
	if length == 0 {
		length = query.Len()
	}
	if query.Len() < length {
		fmt.Fprintf(stderr, "eos-align: query chain %q has %d residues, need at least %d\n", query.Name, query.Len(), length)
		return 1
	}
	all, err := collectChains(flags.Arg(1), stderr)
	if err != nil {
		fmt.Fprintf(stderr, "eos-align: %v\n", err)
		return 1
	}
	eligible := make([]*viaalign.Chain, 0, len(all))
	for _, c := range all {
		if c.Len() >= length {
			eligible = append(eligible, c)
		}
	}
	qcoords, err := viaalign.PackChainCoords([]*viaalign.Chain{query}, length)
	if err != nil {
		fmt.Fprintf(stderr, "eos-align: %v\n", err)
		return 1
	}
	var tcoords []float32
	var owners []viaalign.WindowOwner
	numWindows := len(eligible)
	if *windowStep > 0 {
		tcoords, owners, err = viaalign.PackChainWindows(eligible, length, *windowStep)
	} else {
		tcoords, err = viaalign.PackChainCoords(eligible, length)
	}
	if err != nil {
		fmt.Fprintf(stderr, "eos-align: %v\n", err)
		return 1
	}
	if *windowStep > 0 {
		numWindows = len(owners)
	}
	batchSize := numWindows * *repeat
	batchTargets := make([]float32, len(tcoords)**repeat)
	for i := 0; i < *repeat; i++ {
		copy(batchTargets[i*len(tcoords):], tcoords)
	}
	out := gpuScanOutput{UniqueTargets: len(eligible), BatchSize: batchSize, Length: length, Repeat: *repeat, Hits: make([]batchScoreOutput, 0, len(eligible))}
	var scores []float32
	var elapsed time.Duration
	var scoreErr error
	if *device != "cpu" {
		scorer, e := viaalign.NewCUDABatchScorer(0)
		if e == nil {
			defer scorer.Close()
			out.Backend = "cuda"
			out.Device = scorer.DeviceName()
			start := time.Now()
			scores, scoreErr = scorer.ScorePacked(qcoords, batchTargets, batchSize, length)
			elapsed = time.Since(start)
		} else if *device == "cuda" {
			fmt.Fprintf(stderr, "eos-align: %v\n", e)
			return 1
		}
	}
	if out.Backend == "" {
		out.Backend = "cpu"
		out.Device = "cpu"
		start := time.Now()
		scores, scoreErr = viaalign.BatchDALIScorePackedCPU(qcoords, batchTargets, batchSize, length)
		elapsed = time.Since(start)
	}
	if scoreErr != nil {
		fmt.Fprintf(stderr, "eos-align: %v\n", scoreErr)
		return 1
	}
	out.ElapsedMS = float64(elapsed) / float64(time.Millisecond)
	if elapsed > 0 {
		out.PairsPerSec = float64(batchSize) / elapsed.Seconds()
	}
	if *verify {
		out.Verified = true
		if *windowStep == 0 {
			want, e := viaalign.BatchDALIScoreCPU(query, eligible, length)
			if e != nil {
				fmt.Fprintf(stderr, "eos-align: %v\n", e)
				return 1
			}
			for i, w := range want {
				d := math.Abs(float64(scores[i]) - w)
				if d > out.MaxAbsErr {
					out.MaxAbsErr = d
				}
				if d > math.Max(0.05, 1e-3*math.Abs(w)) {
					out.Verified = false
				}
			}
		} else {
			want, e := viaalign.BatchDALIScorePackedCPU(qcoords, tcoords, numWindows, length)
			if e != nil {
				fmt.Fprintf(stderr, "eos-align: %v\n", e)
				return 1
			}
			for i, w := range want {
				d := math.Abs(float64(scores[i]) - float64(w))
				if d > out.MaxAbsErr {
					out.MaxAbsErr = d
				}
				if d > math.Max(0.05, 1e-3*math.Abs(float64(w))) {
					out.Verified = false
				}
			}
		}
	}
	bestScores := make([]float64, len(eligible))
	bestOffsets := make([]int, len(eligible))
	seen := make([]bool, len(eligible))
	for i := 0; i < numWindows; i++ {
		owner := i
		offset := 0
		if *windowStep > 0 {
			owner = owners[i].ChainIndex
			offset = owners[i].Offset
		}
		score := float64(scores[i])
		if !seen[owner] || score > bestScores[owner] {
			bestScores[owner], bestOffsets[owner], seen[owner] = score, offset, true
		}
	}
	for i, c := range eligible {
		out.Hits = append(out.Hits, batchScoreOutput{Target: c.Name, Length: length, Score: bestScores[i], BestOffset: bestOffsets[i]})
	}
	sort.Slice(out.Hits, func(i, j int) bool {
		if out.Hits[i].Score != out.Hits[j].Score {
			return out.Hits[i].Score > out.Hits[j].Score
		}
		return out.Hits[i].Target < out.Hits[j].Target
	})
	refineN := *alignTop
	if refineN > len(out.Hits) {
		refineN = len(out.Hits)
	}
	for i := 0; i < refineN; i++ {
		hit := out.Hits[i]
		var target *viaalign.Chain
		for _, c := range eligible {
			if c.Name == hit.Target {
				target = c
				break
			}
		}
		if target == nil {
			continue
		}
		fwd := viaalign.Align(query, target)
		refined := refinedAlignmentOutput{alignOutput: toAlignOutput(fwd, false, false)}
		if *reverseCheck {
			rev := viaalign.Align(query, reverseChain(target))
			refined.DeltaZ = fwd.Z - rev.Z
			refined.FalsePositiveRisk = refined.DeltaZ < 1.0
		}
		out.RefinedAlignments = append(out.RefinedAlignments, refined)
	}
	displayHits := out.Hits
	if *maxHits > 0 && len(out.Hits) > *maxHits {
		out.Hits = out.Hits[:*maxHits]
	}
	code := 0
	if *asJSON {
		code = writeJSON(stdout, stderr, out)
	} else {
		fmt.Fprintf(stdout, "backend=%s device=%s targets=%d batch_size=%d length=%d repeat=%d elapsed_ms=%.3f pairs_per_sec=%.1f verified=%t max_abs_err=%.6g\n", out.Backend, out.Device, out.UniqueTargets, out.BatchSize, out.Length, out.Repeat, out.ElapsedMS, out.PairsPerSec, out.Verified, out.MaxAbsErr)
		for _, h := range displayHits {
			if *maxHits <= 0 || h == displayHits[0] || len(displayHits) <= *maxHits {
				fmt.Fprintf(stdout, "%s\tlen=%d\tscore=%.4f\n", h.Target, h.Length, h.Score)
			}
		}
		for _, r := range out.RefinedAlignments {
			fmt.Fprintf(stdout, "refined\t%s\tZ=%.2f\tRMSD=%.2f\tdelta_z=%.2f\tfalse_positive_risk=%t\n", r.Target, r.Z, r.RMSD, r.DeltaZ, r.FalsePositiveRisk)
		}
	}
	if code != 0 {
		return code
	}
	if *verify && !out.Verified {
		return 1
	}
	return 0
}

func collectChains(dir string, stderr io.Writer) ([]*viaalign.Chain, error) {
	info, err := os.Stat(dir)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() {
		return nil, fmt.Errorf("%s is not a directory", dir)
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
		return nil, fmt.Errorf("walk %s: %w", dir, walkErr)
	}
	return targets, nil
}

func writeSuperposedFile(path string, query, target *viaalign.Chain, fit viaalign.Fit) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := viaalign.WriteSuperposedPDB(f, query, target, fit); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

func writeMatrixText(w io.Writer, r viaalign.Result) {
	fit := selectFit(r)
	fmt.Fprintln(w, "rotation:")
	for i := 0; i < 3; i++ {
		fmt.Fprintf(w, "  %.6f %.6f %.6f\n", fit.Rotation[i][0], fit.Rotation[i][1], fit.Rotation[i][2])
	}
	fmt.Fprintf(w, "shift: %.6f %.6f %.6f\n", fit.Shift.X, fit.Shift.Y, fit.Shift.Z)
	fmt.Fprintf(w, "core_pairs=%d core_rmsd=%.4f\n", r.CoreFit.Pairs, r.CoreFit.RMSD)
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
