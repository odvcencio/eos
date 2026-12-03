package main

import (
	"bufio"
	"flag"
	"fmt"
	"os"
	"strings"

	eosruntime "m31labs.dev/eos/runtime"
)

const (
	importRerankerUsage = "eos import-reranker --source <hf-dir> --out <path.mll> [--weight-dtype f32|q8|q4] [--json]"
	rerankUsage         = "eos rerank --model <path.mll> --query <text> [--top-k N] [--json] (--stdin | <doc>...)"
)

func runImportReranker(args []string) error {
	fs := flag.NewFlagSet("import-reranker", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	source := fs.String("source", "", "local Hugging Face BertForSequenceClassification directory")
	out := fs.String("out", "", "output path for the sealed .mll package")
	weightDType := fs.String("weight-dtype", "f32", "weight storage format (f32, q8, or q4)")
	jsonOut := fs.Bool("json", false, "write the import report as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*source) == "" || strings.TrimSpace(*out) == "" || fs.NArg() != 0 {
		return fmt.Errorf("usage: %s", importRerankerUsage)
	}

	dtype := strings.ToLower(strings.TrimSpace(*weightDType))
	if dtype == "" {
		dtype = string(eosruntime.PretrainedBERTWeightDTypeF32)
	}
	if err := eosruntime.ExportPretrainedBERTRerankerPackageFromDir(*source, *out, dtype); err != nil {
		return fmt.Errorf("import BERT reranker: %w", err)
	}
	if *jsonOut {
		return writeJSON(os.Stdout, map[string]string{
			"schema":       "eos.import_reranker.v1",
			"source":       *source,
			"output_path":  *out,
			"weight_dtype": dtype,
		})
	}
	_, err := fmt.Fprintf(os.Stdout, "wrote reranker package %s (%s)\n", *out, dtype)
	return err
}

func runRerank(args []string) error {
	fs := flag.NewFlagSet("rerank", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	model := fs.String("model", "", "path to a sealed reranker .mll package")
	query := fs.String("query", "", "query text to score against each document")
	topK := fs.Int("top-k", 0, "maximum number of results (0 returns all results)")
	readStdin := fs.Bool("stdin", false, "read one document per line from stdin")
	jsonOut := fs.Bool("json", false, "write ranked results as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*model) == "" || strings.TrimSpace(*query) == "" {
		return fmt.Errorf("usage: %s", rerankUsage)
	}
	if *topK < 0 {
		return fmt.Errorf("--top-k must be non-negative")
	}

	docs := fs.Args()
	if *readStdin {
		if len(docs) > 0 {
			return fmt.Errorf("choose either --stdin or document arguments")
		}
		scanner := bufio.NewScanner(os.Stdin)
		scanner.Buffer(make([]byte, 0, 64*1024), 16*1024*1024)
		for scanner.Scan() {
			docs = append(docs, scanner.Text())
		}
		if err := scanner.Err(); err != nil {
			return fmt.Errorf("read documents from stdin: %w", err)
		}
		if len(docs) == 0 {
			return fmt.Errorf("stdin contained no documents")
		}
	}
	if len(docs) == 0 {
		return fmt.Errorf("provide document arguments or use --stdin")
	}

	reranker, err := eosruntime.LoadPretrainedBERTRerankerPackage(*model)
	if err != nil {
		return fmt.Errorf("load BERT reranker %q: %w", *model, err)
	}
	results, err := reranker.Rerank(*query, docs)
	if err != nil {
		return err
	}
	if *topK > 0 && *topK < len(results) {
		results = results[:*topK]
	}

	if *jsonOut {
		type rankedDocument struct {
			Index       int     `json:"index"`
			Document    string  `json:"document"`
			Score       float64 `json:"score"`
			Probability float64 `json:"probability"`
		}
		rows := make([]rankedDocument, len(results))
		for i, result := range results {
			rows[i] = rankedDocument(result)
		}
		return writeJSON(os.Stdout, map[string]any{
			"schema":  "eos.rerank.v1",
			"model":   *model,
			"query":   *query,
			"results": rows,
		})
	}
	for i, result := range results {
		if _, err := fmt.Fprintf(os.Stdout, "%d\t%.6f\t%q\n", i+1, result.Score, result.Document); err != nil {
			return err
		}
	}
	return nil
}
