// Command eos-nedo trains NeDO v1 on the Eos CPU kernels, imports NeDO v1
// safetensors checkpoints into sealed Eos .mll weight containers, and verifies
// CPU numerical parity against golden fixtures.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"m31labs.dev/eos/runtime/nedo"
	"m31labs.dev/eos/runtime/nedo/nedotrain"
)

type importReport struct {
	Command      string             `json:"command"`
	Source       string             `json:"source"`
	ConfigPath   string             `json:"config_path,omitempty"`
	Output       string             `json:"output"`
	DType        string             `json:"dtype"`
	Config       nedo.Config        `json:"config"`
	ParamCount   int                `json:"param_count"`
	OutputBytes  int                `json:"output_bytes"`
	SourceGolden *nedo.GoldenReport `json:"source_golden,omitempty"`
	MLLGolden    *nedo.GoldenReport `json:"mll_golden,omitempty"`
}

type verifyReport struct {
	Command    string            `json:"command"`
	Model      string            `json:"model"`
	GoldenPath string            `json:"golden_path"`
	Config     nedo.Config       `json:"config"`
	ParamCount int               `json:"param_count"`
	Report     nedo.GoldenReport `json:"report"`
}

type inspectReport struct {
	Command    string            `json:"command"`
	Model      string            `json:"model"`
	Format     string            `json:"format"`
	Config     nedo.Config       `json:"config"`
	ParamCount int               `json:"param_count"`
	ByteSize   int               `json:"byte_size"`
	DTypes     map[string]string `json:"storage_dtypes,omitempty"`
}

func main() {
	if err := run(os.Args[1:], os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(args []string, stdout, stderr io.Writer) error {
	if len(args) == 0 {
		printUsage(stderr)
		return fmt.Errorf("eos-nedo: missing subcommand or flags (try 'train', 'eval', 'simulate', 'import', 'verify', or 'inspect')")
	}
	sub := args[0]
	rest := args[1:]
	if strings.HasPrefix(sub, "-") {
		if sub == "-h" || sub == "--help" || sub == "-help" {
			printUsage(stdout)
			return nil
		}
		// Default to import when invoked with top-level flags (e.g. eos-nedo --safetensors ...).
		sub = "import"
		rest = args
	}

	switch sub {
	case "train":
		return runTrain(rest, stdout, stderr)
	case "eval":
		return runEval(rest, stdout, stderr)
	case "simulate":
		return runSimulate(rest, stdout, stderr)
	case "import":
		return runImport(rest, stdout, stderr)
	case "verify":
		return runVerify(rest, stdout, stderr)
	case "inspect":
		return runInspect(rest, stdout, stderr)
	case "help":
		printUsage(stdout)
		return nil
	default:
		printUsage(stderr)
		return fmt.Errorf("eos-nedo: unknown subcommand %q (want train, eval, simulate, import, verify, or inspect)", sub)
	}
}

func printUsage(w io.Writer) {
	fmt.Fprintln(w, "Usage:")
	fmt.Fprintln(w, "  eos-nedo train   [--latent-dim 96|32] [--steps N] [--output-dir <dir>] [--resume | --resume-from <checkpoint.gob> | --init-model <weights>] [--smoke] (run 'eos-nedo train -h' for all flags)")
	fmt.Fprintln(w, "  eos-nedo eval    --model <model.mll|model.safetensors> [--device cpu|cuda] [--config <config.json>] [--smoke] [--contact-rollouts] [--frontier-stress] (writes benchmark JSON)")
	fmt.Fprintln(w, "  eos-nedo simulate --model <weights> [--device cpu|cuda] [--mesh mesh.json | --side 32] [--colliders file.json] [--steps 10] [--iterations 4] [--positions]")
	fmt.Fprintln(w, "  eos-nedo import  --safetensors <in.safetensors> [--config <config.json>] --out <out.mll> [--dtype fp32|fp16|q8] [--golden <golden.json>] [--tol <f32>] [--json]")
	fmt.Fprintln(w, "  eos-nedo verify  --model <model.mll|model.safetensors> [--config <config.json>] --golden <golden.json> [--tol 1e-4] [--json]")
	fmt.Fprintln(w, "  eos-nedo inspect --model <model.mll|model.safetensors> [--config <config.json>] [--json]")
}

func runImport(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("import", flag.ContinueOnError)
	fs.SetOutput(stderr)
	stPath := fs.String("safetensors", "", "path to input NeDO .safetensors checkpoint")
	cfgPath := fs.String("config", "", "optional path to NeDO config.json")
	outPath := fs.String("out", "", "path to output sealed .mll weight file")
	dtype := fs.String("dtype", "fp32", "target MLL weight storage dtype: fp32, fp16, or q8")
	goldenPath := fs.String("golden", "", "optional golden JSON fixture to verify parity against")
	tol := fs.Float64("tol", 0, "optional golden verification tolerance (0 = automatic per dtype)")
	asJSON := fs.Bool("json", false, "emit JSON report to stdout")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*stPath) == "" {
		return fmt.Errorf("eos-nedo import: --safetensors is required")
	}
	if strings.TrimSpace(*outPath) == "" {
		return fmt.Errorf("eos-nedo import: --out is required")
	}
	canonDType, err := nedo.CanonicalDType(*dtype)
	if err != nil {
		return err
	}

	var cfgPtr *nedo.Config
	if strings.TrimSpace(*cfgPath) != "" {
		cfg, err := nedo.LoadConfigJSON(*cfgPath)
		if err != nil {
			return err
		}
		cfgPtr = &cfg
	}

	weights, err := nedo.LoadSafetensors(*stPath, cfgPtr)
	if err != nil {
		return err
	}

	var golden nedo.GoldenVector
	var srcGoldenRep *nedo.GoldenReport
	if strings.TrimSpace(*goldenPath) != "" {
		golden, err = nedo.LoadGoldenVector(*goldenPath)
		if err != nil {
			return err
		}
		srcTol := float32(*tol)
		if srcTol <= 0 {
			srcTol = 1e-4
		}
		rep, err := weights.VerifyGoldenVector(golden, srcTol)
		if err != nil {
			return fmt.Errorf("source safetensors failed golden parity: %w", err)
		}
		srcGoldenRep = &rep
	}

	if dir := filepath.Dir(*outPath); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("create output dir %s: %w", dir, err)
		}
	}
	if err := weights.SaveMLL(*outPath, canonDType); err != nil {
		return err
	}
	rawMLL, err := os.ReadFile(*outPath)
	if err != nil {
		return err
	}
	reloaded, err := nedo.LoadMLLBytes(rawMLL)
	if err != nil {
		return fmt.Errorf("verify written MLL %s: %w", *outPath, err)
	}

	var mllGoldenRep *nedo.GoldenReport
	if strings.TrimSpace(*goldenPath) != "" {
		mllTol := float32(*tol)
		if mllTol <= 0 {
			mllTol = defaultTolForDType(canonDType)
		}
		rep, err := reloaded.VerifyGoldenVector(golden, mllTol)
		if err != nil {
			return fmt.Errorf("reloaded MLL (%s) failed golden parity: %w", canonDType, err)
		}
		mllGoldenRep = &rep
	}

	rep := importReport{
		Command:      "import",
		Source:       *stPath,
		ConfigPath:   *cfgPath,
		Output:       *outPath,
		DType:        canonDType,
		Config:       reloaded.Config,
		ParamCount:   reloaded.Config.ParamCount(),
		OutputBytes:  len(rawMLL),
		SourceGolden: srcGoldenRep,
		MLLGolden:    mllGoldenRep,
	}
	if *asJSON {
		return writeJSON(stdout, rep)
	}
	fmt.Fprintf(stdout, "imported %s -> %s (arch=%s H=%d params=%d dtype=%s bytes=%d)\n",
		rep.Source, rep.Output, rep.Config.Arch, rep.Config.LatentDim, rep.ParamCount, rep.DType, rep.OutputBytes)
	if mllGoldenRep != nil {
		fmt.Fprintf(stdout, "golden verified: max_abs_dx=%g scale_diff=%g tol=%g\n",
			mllGoldenRep.MaxAbsDiffDX, mllGoldenRep.ScaleDiff, mllGoldenRep.Tolerance)
	}
	return nil
}

// runEval measures the deployed weights with the same solver cases used at train time.
func runEval(args []string, stdout, stderr io.Writer) (retErr error) {
	fs := flag.NewFlagSet("eval", flag.ContinueOnError)
	fs.SetOutput(stderr)
	model := fs.String("model", "", "sealed .mll or .safetensors weights")
	config := fs.String("config", "", "optional config.json for safetensors")
	smoke := fs.Bool("smoke", false, "use the small benchmark cases")
	device := fs.String("device", "cpu", "backend for the learned proposal (cpu or cuda)")
	contact := fs.Bool("contact-rollouts", false, "evaluate fixed held-out cloth rollouts with analytical contact truncation")
	frontierStress := fs.Bool("frontier-stress", false, "also run the frontier stress evaluation (1000x stiffness, anisotropic 20x, 1/30s timestep, 192-vertex tet bar, hard contact rollouts)")
	legacy := fs.Bool("legacy-contact-warm-start", false, "skip overlap recovery in contact rollouts for a baseline comparison")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *device != "cpu" && *device != "cuda" {
		return fmt.Errorf("eval: invalid --device %q (want cpu or cuda)", *device)
	}
	if *model == "" || fs.NArg() != 0 {
		return fmt.Errorf("usage: eos-nedo eval --model <path> [--device cpu|cuda] [--config <path>] [--smoke] [--contact-rollouts] [--frontier-stress]")
	}
	weights, err := loadModelAuto(*model, *config)
	if err != nil {
		return err
	}
	step := (*nedo.Weights).StepCPU
	var accelerator string
	if *device == "cuda" {
		gpu := &cudaEvalStepper{}
		defer func() { retErr = errors.Join(retErr, gpu.close()) }()
		step, accelerator = gpu.step, *device
	}
	bench, err := nedotrain.RunBenchmarksWithStep(weights, *smoke, step)
	if err != nil {
		return err
	}
	var rollouts []nedotrain.ContactRollout
	if *contact {
		rollouts, err = nedotrain.RunContactRolloutsWithStep(weights, *smoke, *legacy, step)
		if err != nil {
			return err
		}
	}
	var frontier *nedotrain.FrontierStress
	if *frontierStress {
		frontier, err = nedotrain.RunFrontierStressWithStep(weights, *smoke, step)
		if err != nil {
			return err
		}
	}
	return writeJSON(stdout, struct {
		Model                  string                     `json:"model"`
		Smoke                  bool                       `json:"smoke"`
		Benchmarks             *nedotrain.Benchmarks      `json:"benchmarks"`
		ContactRollouts        []nedotrain.ContactRollout `json:"contact_rollouts,omitempty"`
		LegacyContactWarmStart bool                       `json:"legacy_contact_warm_start,omitempty"`
		FrontierStress         *nedotrain.FrontierStress  `json:"frontier_stress,omitempty"`
		Device                 string                     `json:"device,omitempty"`
	}{Model: *model, Smoke: *smoke, Benchmarks: bench, ContactRollouts: rollouts, LegacyContactWarmStart: *legacy, FrontierStress: frontier, Device: accelerator})
}

func runVerify(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("verify", flag.ContinueOnError)
	fs.SetOutput(stderr)
	modelPath := fs.String("model", "", "path to NeDO .mll or .safetensors checkpoint")
	cfgPath := fs.String("config", "", "optional config.json (used for .safetensors)")
	goldenPath := fs.String("golden", "", "path to golden JSON fixture")
	tol := fs.Float64("tol", 1e-4, "maximum allowed absolute error on dx_pred, scale, and rms")
	asJSON := fs.Bool("json", false, "emit JSON report to stdout")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*modelPath) == "" {
		return fmt.Errorf("eos-nedo verify: --model is required")
	}
	if strings.TrimSpace(*goldenPath) == "" {
		return fmt.Errorf("eos-nedo verify: --golden is required")
	}
	weights, err := loadModelAuto(*modelPath, *cfgPath)
	if err != nil {
		return err
	}
	golden, err := nedo.LoadGoldenVector(*goldenPath)
	if err != nil {
		return err
	}
	rep, err := weights.VerifyGoldenVector(golden, float32(*tol))
	if err != nil {
		return err
	}
	out := verifyReport{
		Command:    "verify",
		Model:      *modelPath,
		GoldenPath: *goldenPath,
		Config:     weights.Config,
		ParamCount: weights.Config.ParamCount(),
		Report:     rep,
	}
	if *asJSON {
		return writeJSON(stdout, out)
	}
	fmt.Fprintf(stdout, "verified %s (H=%d params=%d): max_abs_dx=%g scale_diff=%g rms_diff=%g tol=%g\n",
		*modelPath, weights.Config.LatentDim, weights.Config.ParamCount(),
		rep.MaxAbsDiffDX, rep.ScaleDiff, rep.RMSDiff, rep.Tolerance)
	return nil
}

func runInspect(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("inspect", flag.ContinueOnError)
	fs.SetOutput(stderr)
	modelPath := fs.String("model", "", "path to NeDO .mll or .safetensors checkpoint")
	cfgPath := fs.String("config", "", "optional config.json (used for .safetensors)")
	asJSON := fs.Bool("json", false, "emit JSON report to stdout")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*modelPath) == "" {
		return fmt.Errorf("eos-nedo inspect: --model is required")
	}
	raw, err := os.ReadFile(*modelPath)
	if err != nil {
		return err
	}
	if strings.HasSuffix(strings.ToLower(*modelPath), ".mll") {
		info, err := nedo.InspectMLLBytes(raw)
		if err != nil {
			return err
		}
		rep := inspectReport{
			Command:    "inspect",
			Model:      *modelPath,
			Format:     "mll",
			Config:     info.Config,
			ParamCount: info.ParamCount,
			ByteSize:   info.ByteSize,
			DTypes:     info.StorageDType,
		}
		if *asJSON {
			return writeJSON(stdout, rep)
		}
		fmt.Fprintf(stdout, "%s: mll arch=%s H=%d k_his=%d params=%d bytes=%d\n",
			*modelPath, info.Config.Arch, info.Config.LatentDim, info.Config.KHis, info.ParamCount, info.ByteSize)
		return nil
	}
	weights, err := loadModelAuto(*modelPath, *cfgPath)
	if err != nil {
		return err
	}
	rep := inspectReport{
		Command:    "inspect",
		Model:      *modelPath,
		Format:     "safetensors",
		Config:     weights.Config,
		ParamCount: weights.Config.ParamCount(),
		ByteSize:   len(raw),
	}
	if *asJSON {
		return writeJSON(stdout, rep)
	}
	fmt.Fprintf(stdout, "%s: safetensors arch=%s H=%d k_his=%d params=%d bytes=%d\n",
		*modelPath, weights.Config.Arch, weights.Config.LatentDim, weights.Config.KHis, rep.ParamCount, rep.ByteSize)
	return nil
}

func loadModelAuto(modelPath, cfgPath string) (*nedo.Weights, error) {
	if strings.HasSuffix(strings.ToLower(modelPath), ".mll") {
		return nedo.LoadMLL(modelPath)
	}
	var cfgPtr *nedo.Config
	if strings.TrimSpace(cfgPath) != "" {
		cfg, err := nedo.LoadConfigJSON(cfgPath)
		if err != nil {
			return nil, err
		}
		cfgPtr = &cfg
	}
	return nedo.LoadSafetensors(modelPath, cfgPtr)
}

func defaultTolForDType(canonDType string) float32 {
	switch canonDType {
	case "fp16":
		return 1e-3
	case "q8":
		return 5e-3
	default:
		return 1e-5
	}
}

func writeJSON(w io.Writer, v any) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(v)
}
