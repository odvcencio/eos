//go:build !notrain && !wasm

package main

import (
	"errors"
	"flag"
	"fmt"
	"io"

	"m31labs.dev/eos/runtime/nedo"
	"m31labs.dev/eos/runtime/nedo/nedotrain"
)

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
	}{*model, *smoke, bench, rollouts, *legacy, frontier, accelerator})
}
