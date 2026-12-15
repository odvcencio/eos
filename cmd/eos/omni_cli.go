package main

import (
	"archive/zip"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"strings"

	"m31labs.dev/eos/runtime/omni"
)

const omniCLIUsage = "usage: eos omni <inspect|embed|distill|eval> [options]"

func printOmniUsage() {
	fmt.Println("usage:")
	fmt.Println("  eos omni inspect [--json] <model.omni>")
	fmt.Println("  eos omni embed [--pooling default|short|interactions] [--alpha-whole F] [--alpha-pairs F] [--json] <model.omni> <text...>")
	fmt.Println("  eos omni distill --data-dir <dir> --base <focus.omni> --out-dir <dir> [--epochs 4] [--batch-size 128] [--seed 143] [--short-pooling] [--retention 2] [--lr 0.002] [--student-temp 0.05] [--teacher-temp 0.04] [--ste-rounds 1] [--json]")
	fmt.Println("  eos omni eval --base <focus.omni> --retdistill <retdistill.omni> --retbinary <retbinary.omni> [--interactions <retdistill-interactions.json>] [--beir-dir <dir>] [--nano-dir <dir>] [--download-beir] --out-dir <dir> [--json]")
	fmt.Println("omni inspects and embeds with compact WordPiece .omni models and runs distillation and evaluation.")
}

func runOmniCLI(args []string) error {
	if len(args) == 0 || strings.TrimSpace(args[0]) == "" {
		return fmt.Errorf("%s\n  eos omni inspect [--json] <model.omni>\n  eos omni embed [--pooling default|short|interactions] [--alpha-whole F] [--alpha-pairs F] [--json] <model.omni> <text...>\n  eos omni distill --data-dir <dir> --base <focus.omni> --out-dir <dir> [--epochs 4] [--batch-size 128] [--seed 143] [--short-pooling] [--retention 2] [--lr 0.002] [--student-temp 0.05] [--teacher-temp 0.04] [--ste-rounds 1] [--json]\n  eos omni eval --base <focus.omni> --retdistill <retdistill.omni> --retbinary <retbinary.omni> [--interactions <retdistill-interactions.json>] [--beir-dir <dir>] [--nano-dir <dir>] [--download-beir] --out-dir <dir> [--json]", omniCLIUsage)
	}
	switch strings.ToLower(strings.TrimSpace(args[0])) {
	case "inspect":
		return runOmniInspect(args[1:])
	case "embed":
		return runOmniEmbed(args[1:])
	case "distill":
		return runOmniDistill(args[1:])
	case "eval":
		return runOmniEval(args[1:])
	case "help", "-h", "--help":
		printOmniUsage()
		return nil
	default:
		return fmt.Errorf("unknown omni subcommand %q: %s", args[0], omniCLIUsage)
	}
}

type omniInspectResult struct {
	Schema      string `json:"schema"`
	Path        string `json:"path"`
	Vocab       int    `json:"vocab"`
	VocabSize   int    `json:"vocab_size"`
	Dim         int    `json:"dim"`
	Dimensions  int    `json:"dimensions"`
	Bits        int    `json:"bits"`
	Pooling     string `json:"pooling"`
	Bytes       int64  `json:"bytes"`
	BudgetBytes int    `json:"budget_bytes"`
	SHA256      string `json:"sha256"`
	Editable    bool   `json:"editable"`
}

func omniArchiveSchema(data []byte) (string, error) {
	r, err := zip.NewReader(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		return "", err
	}
	for _, f := range r.File {
		if f.Name != "meta.json" {
			continue
		}
		rc, err := f.Open()
		if err != nil {
			return "", err
		}
		content, err := io.ReadAll(io.LimitReader(rc, 4096))
		closeErr := rc.Close()
		if err != nil {
			return "", err
		}
		if closeErr != nil {
			return "", closeErr
		}
		var meta struct {
			Schema string `json:"schema"`
		}
		if err := json.Unmarshal(content, &meta); err != nil {
			return "", fmt.Errorf("parse omni meta.json: %w", err)
		}
		schema := strings.TrimSpace(meta.Schema)
		if schema == "" {
			return "", fmt.Errorf("omni meta.json missing schema")
		}
		return schema, nil
	}
	return "", fmt.Errorf("omni archive missing meta.json")
}

func runOmniInspect(args []string) error {
	fs := flag.NewFlagSet("omni inspect", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	jsonOut := fs.Bool("json", false, "write inspect report as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 1 || strings.TrimSpace(fs.Arg(0)) == "" {
		return fmt.Errorf("usage: eos omni inspect [--json] <model.omni>")
	}
	path := fs.Arg(0)

	model, err := omni.Load(path)
	if err != nil {
		return err
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	_, editableErr := omni.ExtractEditable(data)
	editable := editableErr == nil
	schema, err := omniArchiveSchema(data)
	if err != nil {
		return err
	}
	sum := sha256.Sum256(data)
	res := omniInspectResult{
		Schema:      schema,
		Path:        path,
		Vocab:       model.VocabSize(),
		VocabSize:   model.VocabSize(),
		Dim:         model.Dim(),
		Dimensions:  model.Dim(),
		Bits:        model.Bits(),
		Pooling:     model.Pooling(),
		Bytes:       int64(len(data)),
		BudgetBytes: omni.MaxBudgetBytes,
		SHA256:      hex.EncodeToString(sum[:]),
		Editable:    editable,
	}
	if *jsonOut {
		return writeJSON(os.Stdout, res)
	}
	fmt.Printf("omni model: schema=%s vocab=%d dim=%d bits=%d pooling=%s editable=%t\n",
		res.Schema, res.Vocab, res.Dim, res.Bits, res.Pooling, res.Editable)
	fmt.Printf("file: %s (%d bytes, budget_bytes=%d, sha256=%s)\n",
		res.Path, res.Bytes, res.BudgetBytes, res.SHA256)
	return nil
}

type omniEmbedResult struct {
	Schema     string    `json:"schema"`
	Path       string    `json:"path"`
	Pooling    string    `json:"pooling"`
	AlphaWhole float64   `json:"alpha_whole,omitempty"`
	AlphaPairs float64   `json:"alpha_pairs,omitempty"`
	Dim        int       `json:"dim"`
	Dimensions int       `json:"dimensions"`
	Tokens     int       `json:"tokens"`
	Text       string    `json:"text"`
	Embedding  []float32 `json:"embedding"`
}

func runOmniEmbed(args []string) error {
	fs := flag.NewFlagSet("omni embed", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	pooling := fs.String("pooling", "default", "pooling mode (default|short|interactions)")
	alphaWhole := fs.Float64("alpha-whole", 0, "whole-text interaction weight (interactions pooling only)")
	alphaPairs := fs.Float64("alpha-pairs", 0, "word-pair interaction weight (interactions pooling only)")
	jsonOut := fs.Bool("json", false, "write embedding and metadata as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	poolingMode := strings.ToLower(strings.TrimSpace(*pooling))
	switch poolingMode {
	case "", "default", "short", "interactions":
		if poolingMode == "" {
			poolingMode = "default"
		}
	default:
		return fmt.Errorf("invalid --pooling %q: want default, short, or interactions", *pooling)
	}
	if math.IsNaN(*alphaWhole) || math.IsInf(*alphaWhole, 0) {
		return fmt.Errorf("--alpha-whole must be finite")
	}
	if math.IsNaN(*alphaPairs) || math.IsInf(*alphaPairs, 0) {
		return fmt.Errorf("--alpha-pairs must be finite")
	}
	if poolingMode != "interactions" && (*alphaWhole != 0 || *alphaPairs != 0) {
		return fmt.Errorf("--alpha-whole and --alpha-pairs require --pooling interactions")
	}
	if fs.NArg() < 2 || strings.TrimSpace(fs.Arg(0)) == "" {
		return fmt.Errorf("usage: eos omni embed [--pooling default|short|interactions] [--alpha-whole F] [--alpha-pairs F] [--json] <model.omni> <text...>")
	}
	path := fs.Arg(0)
	text := strings.Join(fs.Args()[1:], " ")
	if strings.TrimSpace(text) == "" {
		return fmt.Errorf("usage: eos omni embed [--pooling default|short|interactions] [--alpha-whole F] [--alpha-pairs F] [--json] <model.omni> <text...>")
	}

	model, err := omni.Load(path)
	if err != nil {
		return err
	}
	tokens := model.Tokenize(text)
	var vec []float32
	switch poolingMode {
	case "short":
		vec = model.EmbedShort(text)
	case "interactions":
		vec = model.EmbedInteractions(text, *alphaWhole, *alphaPairs)
	default:
		vec = model.Embed(text)
	}
	if vec == nil {
		vec = []float32{}
	}
	res := omniEmbedResult{
		Schema:     "eos.omni.embedding.v1",
		Path:       path,
		Pooling:    poolingMode,
		Dim:        len(vec),
		Dimensions: len(vec),
		Tokens:     len(tokens),
		Text:       text,
		Embedding:  vec,
	}
	if poolingMode == "interactions" {
		res.AlphaWhole = *alphaWhole
		res.AlphaPairs = *alphaPairs
	}
	if *jsonOut {
		return writeJSON(os.Stdout, res)
	}
	rows := [][]float32{vec}
	if poolingMode == "interactions" {
		fmt.Printf("omni embed: pooling=%s alpha_whole=%g alpha_pairs=%g dim=%d tokens=%d\n",
			poolingMode, *alphaWhole, *alphaPairs, len(vec), len(tokens))
	} else {
		fmt.Printf("omni embed: pooling=%s dim=%d tokens=%d\n", poolingMode, len(vec), len(tokens))
	}
	fmt.Printf("embedding: f32[%d] norm=%.6f sample=%s\n", len(vec), embeddingNorm(rows), embeddingSample(rows, 6))
	return nil
}

func runOmniDistill(args []string) error {
	fs := flag.NewFlagSet("omni distill", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	dataDir := fs.String("data-dir", "", "distillation data directory")
	base := fs.String("base", "", "base focus .omni model")
	outDir := fs.String("out-dir", "", "output directory")
	epochs := fs.Int("epochs", 4, "training epochs")
	batchSize := fs.Int("batch-size", 128, "batch size")
	seed := fs.Int64("seed", 143, "random seed")
	shortPooling := fs.Bool("short-pooling", false, "blend 48-token segment embeddings (EmbedShort) into distillation")
	retention := fs.Float64("retention", 2.0, "retention weight for base embeddings/scores")
	lr := fs.Float64("lr", 2e-3, "peak Adam learning rate")
	studentTemp := fs.Float64("student-temp", 0.05, "student softmax temperature")
	teacherTemp := fs.Float64("teacher-temp", 0.04, "teacher softmax temperature")
	steRounds := fs.Int("ste-rounds", 1, "sign-flip STE rounds in Arm 2")
	jsonOut := fs.Bool("json", false, "write distillation report as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*dataDir) == "" || strings.TrimSpace(*base) == "" || strings.TrimSpace(*outDir) == "" || fs.NArg() != 0 {
		return fmt.Errorf("usage: eos omni distill --data-dir <dir> --base <focus.omni> --out-dir <dir> [--epochs 4] [--batch-size 128] [--seed 143] [--short-pooling] [--retention 2] [--lr 0.002] [--student-temp 0.05] [--teacher-temp 0.04] [--ste-rounds 1] [--json]")
	}
	if *epochs <= 0 {
		return fmt.Errorf("--epochs must be positive")
	}
	if *batchSize <= 0 {
		return fmt.Errorf("--batch-size must be positive")
	}
	if *retention < 0 || *lr < 0 || *studentTemp < 0 || *teacherTemp < 0 || *steRounds < 0 {
		return fmt.Errorf("--retention, --lr, --student-temp, --teacher-temp and --ste-rounds must be non-negative")
	}

	report, err := omni.Distill(context.Background(), omni.DistillConfig{
		DataDir:         *dataDir,
		BasePath:        *base,
		OutDir:          *outDir,
		Epochs:          *epochs,
		BatchSize:       *batchSize,
		Seed:            *seed,
		ShortPooling:    *shortPooling,
		RetentionWeight: *retention,
		LR:              *lr,
		TempStudent:     *studentTemp,
		TempTeacher:     *teacherTemp,
		STERounds:       *steRounds,
	})
	if err != nil {
		return err
	}
	if *jsonOut {
		return writeJSON(os.Stdout, report)
	}
	fmt.Printf("omni distill: base=%s retdistill=%s retbinary=%s interactions=%s dev_report=%s\n",
		report.BasePath, report.RetDistillPath, report.RetBinaryPath, report.InteractionsPath, report.DevReportPath)
	fmt.Printf("bytes: retdistill=%d retbinary=%d\n", report.RetDistillBytes, report.RetBinaryBytes)
	fmt.Printf("triples: train=%d dev=%d best_epoch=%d best_flip_bps=%d\n",
		report.TrainTriples, report.DevTriples, report.BestEpoch, report.BestFlipBps)
	fmt.Printf("distill opts: short_pooling=%v retention=%g teacher_dim=%d\n", report.ShortPooling, report.RetentionWeight, report.TeacherDim)
	fmt.Printf("dev mrr@10: baseline=%.6f distill=%.6f binary=%.6f\n",
		report.BaselineDevMRR10, report.DistillDevMRR10, report.BinaryDevMRR10)
	fmt.Printf("interactions: alpha_whole=%g alpha_pairs=%g dev_mrr10=%.6f\n",
		report.Interactions.AlphaWhole, report.Interactions.AlphaPairs, report.Interactions.DevMRR10)
	return nil
}

func runOmniEval(args []string) error {
	fs := flag.NewFlagSet("omni eval", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	base := fs.String("base", "", "base focus .omni model")
	retDistill := fs.String("retdistill", "", "retrieval-distilled .omni model")
	retBinary := fs.String("retbinary", "", "retrieval-binary .omni model")
	interactions := fs.String("interactions", "", "retdistill interactions JSON")
	beirDir := fs.String("beir-dir", "", "BEIR datasets directory")
	nanoDir := fs.String("nano-dir", "", "nano datasets directory")
	downloadBEIR := fs.Bool("download-beir", false, "download BEIR datasets if needed")
	outDir := fs.String("out-dir", "", "output directory")
	jsonOut := fs.Bool("json", false, "write evaluation report as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*base) == "" || strings.TrimSpace(*retDistill) == "" || strings.TrimSpace(*retBinary) == "" || strings.TrimSpace(*outDir) == "" || fs.NArg() != 0 {
		return fmt.Errorf("usage: eos omni eval --base <focus.omni> --retdistill <retdistill.omni> --retbinary <retbinary.omni> [--interactions <retdistill-interactions.json>] [--beir-dir <dir>] [--nano-dir <dir>] [--download-beir] --out-dir <dir> [--json]")
	}

	report, err := omni.EvalSuite(context.Background(), omni.EvalConfig{
		BasePath:         *base,
		RetDistillPath:   *retDistill,
		RetBinaryPath:    *retBinary,
		InteractionsPath: *interactions,
		BEIRDir:          *beirDir,
		NanoDir:          *nanoDir,
		OutDir:           *outDir,
		DownloadBEIR:     *downloadBEIR,
	})
	if err != nil {
		return err
	}
	if *jsonOut {
		return writeJSON(os.Stdout, report)
	}
	fmt.Printf("omni eval: beir_datasets=%d nano_datasets=%d hybrid_arms=%d paired=%d out_dir=%s\n",
		len(report.BEIR), len(report.Nano), len(report.Hybrid), len(report.Paired), *outDir)
	printOmniScores("beir", report.BEIR)
	printOmniScores("nano", report.Nano)
	printOmniScores("hybrid", report.Hybrid)
	for _, name := range omniSortedKeys(report.Paired) {
		delta := report.Paired[name]
		fmt.Printf("paired %s: macro=%.6f delta=%+.6f ci95=[%.6f %.6f]\n", name, delta.Macro, delta.Delta, delta.CI95[0], delta.CI95[1])
	}
	return nil
}

func omniSortedKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	return keys
}

func printOmniScores(label string, scores map[string]map[string]float64) {
	for _, name := range omniSortedKeys(scores) {
		metrics := scores[name]
		parts := make([]string, 0, len(metrics))
		for _, metric := range omniSortedKeys(metrics) {
			parts = append(parts, fmt.Sprintf("%s=%.6f", metric, metrics[metric]))
		}
		fmt.Printf("%s %s: %s\n", label, name, strings.Join(parts, " "))
	}
}
