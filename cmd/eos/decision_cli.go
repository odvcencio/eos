package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strings"

	eosruntime "m31labs.dev/eos/runtime"
)

type stringSliceFlag []string

func (s *stringSliceFlag) String() string { return strings.Join(*s, ",") }
func (s *stringSliceFlag) Set(v string) error {
	*s = append(*s, v)
	return nil
}

func runTrainDecisionModel(args []string) error {
	fs := flag.NewFlagSet("train-decision-model", flag.ContinueOnError)
	trainPath := fs.String("train", "", "Training decision dataset JSONL path")
	valPath := fs.String("val", "", "Optional validation decision dataset JSONL path")
	embedderPath := fs.String("embedder", "", "Backbone Eos embedder .mll path")
	var loraPaths csvStringFlag
	fs.Var(&loraPaths, "lora", "Optional .needle LoRA adapter path for decoder embedder (repeatable or comma-separated)")
	policyPath := fs.String("policy", "", "Optional Arbiter .arb policy file (defaults to built-in Eos decision policy)")
	modelName := fs.String("model-name", "M31-Labs/eos-arbiter-decision-v1", "Decision model name")
	bundleID := fs.String("bundle-id", "eos.decision", "Arbiter bundle ID for live overrides")
	outPath := fs.String("out", "", "Output sealed decision model path (.mll)")
	structFeats := fs.String("features", "", "Comma-separated context feature names (empty = auto-discover)")
	hiddenDim := fs.Int("hidden-dim", 128, "MLP hidden dimension")
	epochs := fs.Int("epochs", 25, "Training epochs")
	batchSize := fs.Int("batch-size", 32, "Mini-batch size")
	lr := fs.Float64("lr", 3e-3, "Peak learning rate")
	weightDecay := fs.Float64("weight-decay", 1e-4, "AdamW weight decay")
	klWeight := fs.Float64("teacher-kl-weight", 0.25, "Optional teacher-logit KL weight")
	conceptWeight := fs.Float64("concept-weight", 0.5, "Auxiliary concept BCE loss weight")
	seed := fs.Int64("seed", 42, "Deterministic PRNG seed")
	hostOnly := fs.Bool("host-only", false, "Force pure Go CPU inference for embedder")
	jsonOut := fs.Bool("json", false, "Emit JSON evaluation report")
	if err := fs.Parse(args); err != nil {
		return err
	}
	var feats []string
	if strings.TrimSpace(*structFeats) != "" {
		for _, p := range strings.Split(*structFeats, ",") {
			if tr := strings.TrimSpace(p); tr != "" {
				feats = append(feats, tr)
			}
		}
	}
	art, rep, err := eosruntime.TrainArbiterDecisionModel(context.Background(), eosruntime.ArbiterDecisionTrainConfig{
		TrainPath:          *trainPath,
		ValPath:            *valPath,
		EmbedderPath:       *embedderPath,
		LoRAPaths:          append([]string(nil), loraPaths...),
		PolicyPath:         *policyPath,
		ModelName:          *modelName,
		BundleID:           *bundleID,
		OutputPath:         *outPath,
		StructuredFeatures: feats,
		HiddenDim:          *hiddenDim,
		Epochs:             *epochs,
		BatchSize:          *batchSize,
		LR:                 *lr,
		WeightDecay:        *weightDecay,
		TeacherKLWeight:    *klWeight,
		ConceptLossWeight:  *conceptWeight,
		Seed:               *seed,
		HostOnly:           *hostOnly,
	})
	if err != nil {
		return err
	}
	if *jsonOut {
		return writeJSON(os.Stdout, map[string]any{
			"artifact": *outPath,
			"model":    art.ModelName,
			"actions":  art.Actions,
			"concepts": art.Concepts,
			"eval":     rep,
		})
	}
	fmt.Printf("Decision model sealed: path=%s actions=%v concepts=%v val_raw_acc=%.3f val_arbiter_acc=%.3f concept_f1=%.3f ece=%.4f safety_raw=%.3f safety_governed=%.3f\n",
		*outPath, art.Actions, art.Concepts, rep.RawNeuralAccuracy, rep.GovernedArbiterAccuracy, rep.ConceptF1, rep.CalibrationECE, rep.SafetyViolationRateRaw, rep.SafetyViolationRateGoverned)
	return nil
}

func runEvalDecisionModel(args []string) error {
	fs := flag.NewFlagSet("eval-decision-model", flag.ContinueOnError)
	modelPath := fs.String("model", "", "Sealed decision model .mll path")
	evalPath := fs.String("eval", "", "Evaluation decision dataset JSONL path")
	embedderPath := fs.String("embedder", "", "Optional backbone embedder .mll override")
	var loraPaths csvStringFlag
	fs.Var(&loraPaths, "lora", "Optional .needle LoRA adapter override for decoder embedder (repeatable or comma-separated)")
	policyPath := fs.String("policy", "", "Optional Arbiter .arb policy override")
	hostOnly := fs.Bool("host-only", false, "Force pure Go CPU inference for embedder")
	jsonOut := fs.Bool("json", false, "Emit JSON report")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *modelPath == "" || *evalPath == "" {
		return fmt.Errorf("usage: eos eval-decision-model --model <decision.mll> --eval <eval.jsonl> [--embedder emb.mll] [--lora a.needle] [--policy policy.arb] [--host-only] [--json]")
	}
	var extraOpts []eosruntime.ArbiterDecisionRuntimeOption
	if len(loraPaths) > 0 {
		extraOpts = append(extraOpts, eosruntime.WithDecisionLoRAAdapters(loraPaths...))
	}
	rep, err := eosruntime.EvaluateArbiterDecisionModelWithOptions(context.Background(), *modelPath, *evalPath, *embedderPath, *policyPath, *hostOnly, extraOpts...)
	if err != nil {
		return err
	}
	if *jsonOut {
		return writeJSON(os.Stdout, rep)
	}
	fmt.Printf("Eval(%d): raw_acc=%.3f arbiter_acc=%.3f concept_f1=%.3f ece=%.4f safety_raw=%.3f safety_gov=%.3f head_us=%.1f arbiter_us=%.1f\n",
		rep.Examples, rep.RawNeuralAccuracy, rep.GovernedArbiterAccuracy, rep.ConceptF1, rep.CalibrationECE, rep.SafetyViolationRateRaw, rep.SafetyViolationRateGoverned, rep.AvgHeadMicros, rep.AvgArbiterMicros)
	return nil
}

func runDecide(args []string) error {
	fs := flag.NewFlagSet("decide", flag.ContinueOnError)
	modelPath := fs.String("model", "", "Sealed decision model .mll path")
	embedderPath := fs.String("embedder", "", "Optional backbone embedder .mll override")
	var loraPaths csvStringFlag
	fs.Var(&loraPaths, "lora", "Optional .needle LoRA adapter override for decoder embedder (repeatable or comma-separated)")
	policyPath := fs.String("policy", "", "Optional Arbiter .arb policy override")
	text := fs.String("text", "", "Input task or query text")
	role := fs.String("role", "", "Optional embedder prompt role (e.g. query)")
	contextJSON := fs.String("context", "{}", "JSON object of structured decision context fields")
	var killSwitches stringSliceFlag
	fs.Var(&killSwitches, "kill-switch", "Rule kill switch override RuleName=on|off (repeatable)")
	hostOnly := fs.Bool("host-only", false, "Force pure Go CPU inference for embedder")
	jsonOut := fs.Bool("json", false, "Emit JSON output")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *modelPath == "" || (*text == "" && fs.NArg() == 0) {
		return fmt.Errorf("usage: eos decide --model <decision.mll> [--embedder emb.mll] [--context '{...}'] [--kill-switch Rule=on|off] [--host-only] [--json] --text <text>")
	}
	inputText := *text
	if inputText == "" {
		inputText = strings.Join(fs.Args(), " ")
	}
	ctxMap := map[string]any{}
	if strings.TrimSpace(*contextJSON) != "" {
		if err := json.Unmarshal([]byte(*contextJSON), &ctxMap); err != nil {
			return fmt.Errorf("parse --context JSON: %w", err)
		}
	}
	ksMap := map[string]bool{}
	for _, spec := range killSwitches {
		parts := strings.SplitN(spec, "=", 2)
		if len(parts) != 2 {
			return fmt.Errorf("invalid --kill-switch %q; want RuleName=on|off", spec)
		}
		rule := strings.TrimSpace(parts[0])
		val := strings.ToLower(strings.TrimSpace(parts[1]))
		switch val {
		case "on", "true", "1":
			ksMap[rule] = true
		case "off", "false", "0":
			ksMap[rule] = false
		default:
			return fmt.Errorf("invalid --kill-switch value %q; want on or off", val)
		}
	}

	var opts []eosruntime.ArbiterDecisionRuntimeOption
	if strings.TrimSpace(*embedderPath) != "" {
		opts = append(opts, eosruntime.WithDecisionEmbedder(*embedderPath))
	}
	if len(loraPaths) > 0 {
		opts = append(opts, eosruntime.WithDecisionLoRAAdapters(loraPaths...))
	}
	if strings.TrimSpace(*policyPath) != "" {
		b, err := os.ReadFile(*policyPath)
		if err != nil {
			return fmt.Errorf("read --policy %q: %w", *policyPath, err)
		}
		opts = append(opts, eosruntime.WithDecisionPolicyOverride(string(b)))
	}
	if *hostOnly {
		opts = append(opts, eosruntime.WithDecisionHostOnly())
	}
	if len(ksMap) > 0 {
		opts = append(opts, eosruntime.WithDecisionKillSwitches(ksMap))
	}

	ctx := context.Background()
	rt, err := eosruntime.OpenArbiterDecisionRuntime(ctx, *modelPath, opts...)
	if err != nil {
		return err
	}
	defer rt.Close()

	out, err := rt.Decide(ctx, eosruntime.DecisionInput{
		Text:    inputText,
		Role:    *role,
		Context: ctxMap,
	})
	if err != nil {
		return err
	}
	if *jsonOut {
		return writeJSON(os.Stdout, out)
	}
	fmt.Printf("Action=%s (rule=%s strategy=%s reason=%s overrode_neural=%v neural=%s conf=%.3f margin=%.3f embed_us=%d head_us=%d arbiter_us=%d)\n",
		out.Action, out.WinningRule, out.StrategyBranch, out.Reason, out.PolicyOverrodeNeural, out.NeuralTopAction, out.NeuralConfidence, out.NeuralMargin, out.EmbedMicros, out.HeadMicros, out.ArbiterMicros)
	return nil
}
