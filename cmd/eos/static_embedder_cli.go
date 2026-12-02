package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	eosruntime "m31labs.dev/eos/runtime"
)

const staticEmbedCLIResultSchema = "manta.static_embedder_embedding.v1"

type staticEmbedCLIResult struct {
	Schema           string      `json:"schema"`
	Path             string      `json:"path"`
	ModelName        string      `json:"model_name,omitempty"`
	WeightDType      string      `json:"weight_dtype,omitempty"`
	Pooling          string      `json:"pooling,omitempty"`
	DisableNormalize bool        `json:"disable_normalize,omitempty"`
	Dimensions       int         `json:"dimensions"`
	Tokens           int         `json:"tokens"`
	Text             string      `json:"text"`
	Embedding        []float32   `json:"embedding"`
	Embeddings       [][]float32 `json:"embeddings,omitempty"`
}

func runImportStaticEmbedder(args []string) error {
	fs := flag.NewFlagSet("import-static-embedder", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	source := fs.String("source", "", "source directory (Model2Vec or Eos Colab Foundry static export)")
	out := fs.String("out", "", "output sealed .mll path")
	modelName := fs.String("model-name", "", "model identifier to embed in the sealed .mll")
	weightDType := fs.String("weight-dtype", "f32", "weight storage dtype (f32|q8|q4)")
	outputDim := fs.Int("output-dim", 0, "optional Matryoshka output dimension prefix")
	pooling := fs.String("pooling", "", "pooling mode (mean|sum)")
	jsonOut := fs.Bool("json", false, "write import report as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*source) == "" || strings.TrimSpace(*out) == "" || fs.NArg() != 0 {
		return fmt.Errorf("usage: eos import-static-embedder --source <dir> --out <static.mll> [--model-name name] [--weight-dtype f32|q8|q4] [--output-dim N] [--pooling mean|sum] [--json]")
	}
	switch strings.ToLower(strings.TrimSpace(*weightDType)) {
	case "", "f32", "q8", "q4":
	default:
		return fmt.Errorf("invalid --weight-dtype %q: want f32, q8, or q4", *weightDType)
	}

	report, err := eosruntime.ImportStaticEmbedderFromDir(eosruntime.StaticEmbedderImportOptions{
		SourceDir:   *source,
		OutPath:     *out,
		ModelName:   *modelName,
		WeightDType: *weightDType,
		OutputDim:   *outputDim,
		Pooling:     *pooling,
	})
	if err != nil {
		return err
	}
	if *jsonOut {
		return writeJSON(os.Stdout, report)
	}
	fmt.Printf("imported static embedder: format=%s model=%s vocab=%d token_dim=%d output_dim=%d weight_dtype=%s pooling=%s\n",
		report.Format, displayOptionalString(report.ModelName), report.VocabSize, report.TokenDim, report.OutputDim, report.WeightDType, report.Pooling)
	fmt.Printf("output: %s (%d bytes, sha256=%s)\n", report.OutputPath, report.PackageBytes, report.PackageSHA256)
	return nil
}

func runEmbedStatic(args []string) error {
	fs := flag.NewFlagSet("embed-static", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	dim := fs.Int("dim", 0, "Matryoshka output prefix dimension (0 uses package default)")
	jsonOut := fs.Bool("json", false, "write embedding and metadata as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *dim < 0 {
		return fmt.Errorf("--dim must be non-negative")
	}
	if fs.NArg() < 2 || strings.TrimSpace(fs.Arg(0)) == "" {
		return fmt.Errorf("usage: eos embed-static [--dim N] [--json] <static.mll> <text...>")
	}
	path := fs.Arg(0)
	text := strings.Join(fs.Args()[1:], " ")

	se, err := eosruntime.LoadStaticEmbedder(path)
	if err != nil {
		return err
	}
	if *dim > 0 {
		se, err = se.WithOutputDim(*dim)
		if err != nil {
			return err
		}
	}
	tokens := se.Tokenize(text)
	vec, err := se.EmbedText(text)
	if err != nil {
		return err
	}
	cfg := se.Config()
	res := staticEmbedCLIResult{
		Schema:           staticEmbedCLIResultSchema,
		Path:             path,
		ModelName:        cfg.ModelName,
		WeightDType:      cfg.WeightDType,
		Pooling:          cfg.Pooling,
		DisableNormalize: cfg.DisableNormalize,
		Dimensions:       len(vec),
		Tokens:           len(tokens),
		Text:             text,
		Embedding:        vec,
	}
	if *jsonOut {
		return writeJSON(os.Stdout, res)
	}
	rows := [][]float32{vec}
	fmt.Printf("static embedder: model=%s weight_dtype=%s pooling=%s dim=%d tokens=%d\n",
		displayOptionalString(cfg.ModelName), cfg.WeightDType, cfg.Pooling, len(vec), len(tokens))
	fmt.Printf("embedding: f32[%d] norm=%.6f sample=%s\n", len(vec), embeddingNorm(rows), embeddingSample(rows, 6))
	return nil
}

func runEvalRetrievalStatic(args []string) error {
	fs := flag.NewFlagSet("eval-retrieval-static", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	dim := fs.Int("dim", 0, "Matryoshka output prefix dimension (0 uses package default)")
	split := fs.String("split", "test", "qrels split under <beir-dataset-dir>/qrels")
	topK := fs.Int("top-k", 100, "retrieval depth for scoring")
	turboquantBits := fs.Int("turboquant-bits", 0, "optional TurboQuant IP bit width (0|4|5|8)")
	hybrid := fs.Bool("hybrid", false, "also evaluate BM25 minmax hybrid fusion")
	hybridAlpha := fs.Float64("hybrid-alpha", 0.5, "BM25 weight for minmax hybrid blending")
	maxDocs := fs.Int("max-docs", 0, "limit corpus documents for smoke checks")
	maxQueries := fs.Int("max-queries", 0, "limit qrels queries for smoke checks")
	batchSize := fs.Int("batch-size", 256, "embedding batch size")
	jsonOut := fs.Bool("json", false, "write evaluation report as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 2 || strings.TrimSpace(fs.Arg(0)) == "" || strings.TrimSpace(fs.Arg(1)) == "" {
		return fmt.Errorf("usage: eos eval-retrieval-static [--dim N] [--split test] [--top-k 100] [--turboquant-bits 0|4|5|8] [--hybrid] [--hybrid-alpha 0.5] [--max-docs N] [--max-queries N] [--batch-size 256] [--json] <static.mll> <beir-dataset-dir>")
	}
	switch *turboquantBits {
	case 0, 4, 5, 8:
	default:
		return fmt.Errorf("invalid --turboquant-bits %d: want 0, 4, 5, or 8", *turboquantBits)
	}
	if *dim < 0 {
		return fmt.Errorf("--dim must be non-negative")
	}
	if *batchSize <= 0 {
		return fmt.Errorf("--batch-size must be positive")
	}

	artifactPath := fs.Arg(0)
	datasetDir := fs.Arg(1)

	se, err := eosruntime.LoadStaticEmbedder(artifactPath)
	if err != nil {
		return err
	}

	report, err := eosruntime.EvaluateStaticEmbedderRetrieval(context.Background(), se, eosruntime.StaticRetrievalEvalConfig{
		DatasetName:    filepath.Base(filepath.Clean(datasetDir)),
		DatasetDir:     datasetDir,
		Split:          *split,
		OutputDim:      *dim,
		BatchSize:      *batchSize,
		TopK:           *topK,
		MaxDocs:        *maxDocs,
		MaxQueries:     *maxQueries,
		TurboQuantBits: *turboquantBits,
		Hybrid:         *hybrid,
		HybridAlpha:    *hybridAlpha,
	})
	if err != nil {
		return err
	}
	if *jsonOut {
		return writeJSON(os.Stdout, report)
	}

	fmt.Printf("static retrieval eval: dataset=%s model=%s weight_dtype=%s dim=%d docs=%d queries=%d relevant_pairs=%d\n",
		report.Dataset, displayOptionalString(report.ModelName), report.WeightDType, report.OutputDim, report.Documents, report.Queries, report.RelevantPairs)
	fmt.Printf("dense: ndcg@10=%.6f mrr@10=%.6f recall@100=%.6f\n",
		report.Dense.NDCGAt10, report.Dense.MRRAt10, report.Dense.RecallAt100)
	fmt.Printf("throughput: ingest=%.2f docs/s (%.3fs) query_embed=%.3f ms/query (%.2f q/s) score_latency_ms: mean=%.3f p50=%.3f p95=%.3f\n",
		report.IngestDocsPerSecond, report.IngestSeconds, report.QueryEmbedMeanMS, report.QueriesPerSecond,
		report.DenseScoreLatencyMS.MeanMS, report.DenseScoreLatencyMS.P50MS, report.DenseScoreLatencyMS.P95MS)
	if report.TurboQuant != nil {
		fmt.Printf("turboquant_ip_b%d: ndcg@10=%.6f (delta=%+.6f) mrr@10=%.6f recall@100=%.6f (delta=%+.6f) compression=%.2fx score_latency_ms: mean=%.3f p95=%.3f\n",
			report.TurboQuant.Bits, report.TurboQuant.Quality.NDCGAt10, report.TurboQuant.NDCGAt10Delta,
			report.TurboQuant.Quality.MRRAt10, report.TurboQuant.Quality.RecallAt100, report.TurboQuant.RecallAt100Delta,
			report.TurboQuant.CompressionRatio, report.TurboQuant.QueryLatency.MeanMS, report.TurboQuant.QueryLatency.P95MS)
	}
	if report.Hybrid != nil && report.HybridConfig != nil {
		fmt.Printf("hybrid(%s, alpha=%.2f): ndcg@10=%.6f mrr@10=%.6f recall@100=%.6f (score=%.3fs)\n",
			report.HybridConfig.Method, report.HybridConfig.Alpha,
			report.Hybrid.NDCGAt10, report.Hybrid.MRRAt10, report.Hybrid.RecallAt100, report.HybridScoreSeconds)
	}
	return nil
}
