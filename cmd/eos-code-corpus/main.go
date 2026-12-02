package main

import (
	"bufio"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
)

func main() {
	if err := runCLI(os.Args[1:]); err != nil {
		fmt.Fprintf(os.Stderr, "eos-code-corpus: %v\n", err)
		os.Exit(1)
	}
}

func runCLI(args []string) error {
	var subMode string
	if len(args) > 0 && !strings.HasPrefix(args[0], "-") {
		switch args[0] {
		case "embed-pairs", "repo-pack", "ast-fim", "ast-mlm", "git-edits":
			subMode = args[0]
			args = args[1:]
		case "help":
			printUsage()
			return nil
		}
	}

	fs := flag.NewFlagSet("eos-code-corpus", flag.ContinueOnError)
	mode := fs.String("mode", subMode, "extraction mode: embed-pairs, repo-pack, ast-fim, ast-mlm, or git-edits")
	roots := fs.String("roots", "", "comma-separated repository root paths")
	outPath := fs.String("out", "-", "output JSONL path ('-' for stdout)")
	workers := fs.Int("workers", runtime.GOMAXPROCS(0), "number of concurrent parsing workers")
	maxCommits := fs.Int("max-commits", 200, "maximum commits per repo for git-edits")
	langs := fs.String("langs", "", "optional comma-separated language filter (e.g. go,python,typescript)")
	minASTNodes := fs.Int("min-ast-nodes", 6, "minimum AST nodes required to accept a parsed file")
	maxFileBytes := fs.Int64("max-file-bytes", 512*1024, "maximum source file size in bytes")
	maxFIMPerFile := fs.Int("max-fim-per-file", 8, "maximum AST-FIM records emitted per file")
	dedup := fs.Bool("dedup", true, "deduplicate identical pair/skeleton records")
	fs.Usage = printUsage

	if err := fs.Parse(args); err != nil {
		return err
	}
	if subMode != "" && *mode == "" {
		*mode = subMode
	}
	if *mode == "" {
		printUsage()
		return fmt.Errorf("--mode is required (embed-pairs, repo-pack, ast-fim, ast-mlm, git-edits)")
	}
	if strings.TrimSpace(*roots) == "" {
		return fmt.Errorf("--roots is required")
	}

	rootList := splitCSV(*roots)
	if len(rootList) == 0 {
		return fmt.Errorf("--roots must contain at least one repository path")
	}
	langSet := map[string]bool{}
	for _, l := range splitCSV(*langs) {
		langSet[normalizeLangName(l)] = true
		langSet[strings.ToLower(l)] = true
	}

	cfg := ExtractConfig{
		Roots:         rootList,
		Langs:         langSet,
		Workers:       *workers,
		MinASTNodes:   *minASTNodes,
		MaxFileBytes:  *maxFileBytes,
		MaxFIMPerFile: *maxFIMPerFile,
		DedupPairs:    *dedup,
	}

	ctx := context.Background()
	var count int
	switch *mode {
	case "embed-pairs":
		records, err := ExtractEmbedPairs(ctx, cfg)
		if err != nil {
			return err
		}
		count = len(records)
		if err := writeJSONL(*outPath, records); err != nil {
			return err
		}
	case "repo-pack":
		records, err := BuildRepoPacks(ctx, cfg)
		if err != nil {
			return err
		}
		count = len(records)
		if err := writeJSONL(*outPath, records); err != nil {
			return err
		}
	case "ast-fim":
		records, err := BuildASTFIM(ctx, cfg)
		if err != nil {
			return err
		}
		count = len(records)
		if err := writeJSONL(*outPath, records); err != nil {
			return err
		}
	case "ast-mlm":
		records, err := BuildASTMLM(ctx, cfg)
		if err != nil {
			return err
		}
		count = len(records)
		if err := writeJSONL(*outPath, records); err != nil {
			return err
		}
	case "git-edits":
		records, err := ExtractGitEdits(ctx, cfg, *maxCommits)
		if err != nil {
			return err
		}
		count = len(records)
		if err := writeJSONL(*outPath, records); err != nil {
			return err
		}
	default:
		return fmt.Errorf("unknown mode %q (expected embed-pairs, repo-pack, ast-fim, ast-mlm, or git-edits)", *mode)
	}

	fmt.Fprintf(os.Stderr, "eos-code-corpus mode=%s records=%d out=%s\n", *mode, count, *outPath)
	return nil
}

func splitCSV(raw string) []string {
	var out []string
	for _, part := range strings.Split(raw, ",") {
		p := strings.TrimSpace(part)
		if p != "" {
			out = append(out, p)
		}
	}
	return out
}

func writeJSONL[T any](outPath string, records []T) error {
	var w io.Writer
	if outPath == "" || outPath == "-" {
		w = os.Stdout
	} else {
		if dir := filepath.Dir(outPath); dir != "" && dir != "." {
			if err := os.MkdirAll(dir, 0o755); err != nil {
				return fmt.Errorf("create output directory: %w", err)
			}
		}
		f, err := os.Create(outPath)
		if err != nil {
			return fmt.Errorf("create output file: %w", err)
		}
		defer f.Close()
		w = f
	}

	bw := bufio.NewWriterSize(w, 64*1024)
	enc := json.NewEncoder(bw)
	enc.SetEscapeHTML(false)
	for _, rec := range records {
		if err := enc.Encode(rec); err != nil {
			return err
		}
	}
	return bw.Flush()
}

func printUsage() {
	fmt.Fprintln(os.Stderr, "usage: eos-code-corpus [--mode embed-pairs|repo-pack|ast-fim|ast-mlm|git-edits] --roots <r1,r2,...> [flags]")
	fmt.Fprintln(os.Stderr, "  or:  eos-code-corpus <embed-pairs|repo-pack|ast-fim|ast-mlm|git-edits> --roots <r1,r2,...> [flags]")
	fmt.Fprintln(os.Stderr, "")
	fmt.Fprintln(os.Stderr, "flags:")
	fmt.Fprintln(os.Stderr, "  --mode string           extraction mode: embed-pairs, repo-pack, ast-fim, ast-mlm, git-edits")
	fmt.Fprintln(os.Stderr, "  --roots string          comma-separated repository paths")
	fmt.Fprintln(os.Stderr, "  --out string            output JSONL path ('-' for stdout, default '-')")
	fmt.Fprintln(os.Stderr, "  --workers int           concurrent worker goroutines")
	fmt.Fprintln(os.Stderr, "  --max-commits int       max commits per repo for git-edits (default 200)")
	fmt.Fprintln(os.Stderr, "  --langs string          optional comma-separated language filter")
	fmt.Fprintln(os.Stderr, "  --min-ast-nodes int     minimum AST nodes to keep a file (default 6)")
	fmt.Fprintln(os.Stderr, "  --max-file-bytes int    maximum file size in bytes (default 524288)")
	fmt.Fprintln(os.Stderr, "  --max-fim-per-file int  maximum AST-FIM samples per file (default 8)")
	fmt.Fprintln(os.Stderr, "  --dedup                 deduplicate canonical clones/records (default true)")
}
