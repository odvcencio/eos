package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"strings"

	eosruntime "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/codeindex"
)

func runSearchCode(args []string) error {
	fs := flag.NewFlagSet("search-code", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	modelRef := fs.String("model", "arctic-xs-q8", "model alias (e.g. eos-embed-static-256-q8, eos-embed-mini-3l-q8, arctic-xs-q8) or path to .mll embedder")
	modelsDir := fs.String("models-dir", "", "local models directory override")
	head := fs.String("projection-head", "", "sealed .mll projection head for both documents and queries")
	dir := fs.String("dir", ".", "repository directory to index and search")
	topK := fs.Int("top-k", 10, "number of top matches to return")
	dim := fs.Int("dim", 0, "optional Matryoshka output dimension truncation (e.g. 64, 128, 256; 0 = model native)")
	mode := fs.String("mode", "hybrid", "search mode: hybrid, dense, or bm25")
	tqBits := fs.Int("tq", 5, "TurboQuant bit-width for stored code vectors (0|4|5|8)")
	langFilter := fs.String("lang", "", "optional language filter (e.g. go, python, typescript)")
	pathPrefix := fs.String("path-prefix", "", "optional relative path prefix filter")
	rebuild := fs.Bool("rebuild", false, "force rebuild of code index instead of incremental update")
	hostOnly := fs.Bool("host-only", false, "force CPU host execution")
	jsonOut := fs.Bool("json", false, "write search results as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() == 0 {
		return fmt.Errorf("usage: eos search-code [--model eos-embed-static-256-q8|eos-embed-mini-3l-q8|arctic-xs-q8] [--dir .] [--dim N] [--top-k 10] [--mode hybrid|dense|bm25] [--tq 5|4|8|0] [--lang go] [--host-only] [--json] <query>")
	}
	query := strings.TrimSpace(strings.Join(fs.Args(), " "))
	if query == "" {
		return fmt.Errorf("search query must not be empty")
	}

	normMode := strings.ToLower(strings.TrimSpace(*mode))
	if normMode == "bm25" && *head != "" {
		return fmt.Errorf("--projection-head requires dense or hybrid search")
	}
	ctx := context.Background()

	var emb eosruntime.Embedder
	var err error
	if normMode != "bm25" {
		resolvedPath, resErr := eosruntime.ResolveModelPath(*modelRef, *modelsDir)
		if resErr != nil {
			return resErr
		}
		opts := []eosruntime.OpenEmbedderOption{eosruntime.WithBatchSize(64), eosruntime.WithProjectionHead(*head)}
		if *dim > 0 {
			opts = append(opts, eosruntime.WithOutputDim(*dim))
		}
		if *hostOnly {
			opts = append(opts, eosruntime.WithHostOnly())
		}
		emb, err = eosruntime.OpenEmbedder(ctx, resolvedPath, opts...)
		if err != nil {
			return err
		}
		defer emb.Close()
	}

	var langsMap map[string]bool
	if strings.TrimSpace(*langFilter) != "" {
		langsMap = map[string]bool{codeindex.NormalizeLangName(*langFilter): true}
	}

	var idx *codeindex.Index
	var stats codeindex.BuildStats
	if normMode == "bm25" && emb == nil {
		// Lightweight in-memory BM25 index without needing an embedder model.
		candidates, werr := codeindex.WalkRepoFiles(ctx, []string{*dir}, 512*1024, codeindex.DefaultSearchSkipDirs())
		if werr != nil {
			return werr
		}
		idx = &codeindex.Index{Files: map[string]codeindex.IndexedFile{}}
		for _, c := range candidates {
			src, rerr := os.ReadFile(c.AbsPath)
			if rerr != nil || len(src) == 0 || codeindex.IsGeneratedSource(c.AbsPath, src) {
				continue
			}
			entry := codeindex.DetectLanguage(c.AbsPath, src)
			if entry == nil {
				continue
			}
			ln := codeindex.NormalizeLangName(entry.Name)
			if len(langsMap) > 0 && !langsMap[ln] {
				continue
			}
			chunks := codeindex.ExtractFileCodeChunks(c.RelPath, ln, entry, src)
			if len(chunks) > 0 {
				idx.Files[c.RelPath] = codeindex.IndexedFile{Chunks: chunks}
				stats.FilesScanned++
				stats.ChunksTotal += len(chunks)
			}
		}
	} else {
		idx, stats, err = codeindex.BuildOrLoadIndex(ctx, emb, codeindex.BuildOptions{
			Dir:          *dir,
			TQBits:       *tqBits,
			ForceRebuild: *rebuild,
			Langs:        langsMap,
		})
		if err != nil {
			return err
		}
	}

	results, err := idx.Search(ctx, emb, query, codeindex.SearchOptions{
		TopK:       *topK,
		Mode:       normMode,
		Language:   *langFilter,
		PathPrefix: *pathPrefix,
	})
	if err != nil {
		return err
	}

	if *jsonOut {
		return writeJSON(os.Stdout, map[string]any{
			"schema":  "eos.search_code.v1",
			"query":   query,
			"mode":    normMode,
			"tq_bits": *tqBits,
			"stats":   stats,
			"results": results,
		})
	}

	fmt.Printf("search-code: mode=%s tq=%d-bit files=%d (reused=%d reindexed=%d) chunks=%d (embedded=%d) time=%.2fs\n",
		normMode, *tqBits, stats.FilesScanned, stats.FilesReused, stats.FilesReindexed, stats.ChunksTotal, stats.ChunksEmbedded, stats.ElapsedSeconds)
	for _, r := range results {
		fmt.Printf("[%d] %s:%d-%d  %s (%s, %s) score=%.4f (dense=%.4f bm25=%.2f)\n",
			r.Rank, r.File, r.StartLine, r.EndLine, r.Symbol, r.Language, r.Kind, r.Score, r.DenseScore, r.BM25Score)
		if r.Signature != "" {
			sig := strings.ReplaceAll(r.Signature, "\n", " ")
			if len(sig) > 140 {
				sig = sig[:140] + "..."
			}
			fmt.Printf("    %s\n", sig)
		}
	}
	return nil
}
