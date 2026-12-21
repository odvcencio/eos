package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"strings"

	eosruntime "m31labs.dev/eos/runtime"
)

func runPull(args []string) error {
	fs := flag.NewFlagSet("pull", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	modelsDir := fs.String("models-dir", "", "local models directory (default $EOS_MODELS_DIR or ~/.eos/models)")
	includeVision := fs.Bool("include-vision", false, "include vision_tower shards when pulling hf:// repos")
	force := fs.Bool("force", false, "re-download and re-seal even if already installed")
	jsonOut := fs.Bool("json", false, "write pull result as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 1 || strings.TrimSpace(fs.Arg(0)) == "" {
		return fmt.Errorf("usage: eos pull [--models-dir dir] [--include-vision] [--force] [--json] <alias | hf://owner/repo[@rev]>")
	}
	target := fs.Arg(0)
	var logW *os.File
	if !*jsonOut {
		logW = os.Stderr
	}
	if eosruntime.IsHFRef(target) {
		res, err := eosruntime.PullHFRepo(context.Background(), target, eosruntime.HFPullOptions{
			ModelsDir:     *modelsDir,
			IncludeVision: *includeVision,
			Force:         *force,
			LogWriter:     logW,
		})
		if err != nil {
			return err
		}
		if *jsonOut {
			return writeJSON(os.Stdout, res)
		}
		fmt.Printf("pulled: %s@%s -> %s (downloaded=%d cached=%d skipped_vision_shards=%d)\n",
			res.RepoID, res.Revision, res.Dir, len(res.DownloadedFiles), len(res.CachedFiles), len(res.SkippedShards))
		return nil
	}
	res, err := eosruntime.PullCatalogModel(context.Background(), target, eosruntime.PullCatalogOptions{
		ModelsDir: *modelsDir,
		Force:     *force,
		LogWriter: logW,
	})
	if err != nil {
		return err
	}
	if *jsonOut {
		return writeJSON(os.Stdout, res)
	}
	status := "pulled & sealed"
	if res.AlreadyExists {
		status = "already installed"
	}
	fmt.Printf("%s: %s (%s) kind=%s weight_dtype=%s dim=%d bytes=%d (%.2f MB)\n",
		status, res.Alias, res.RepoID, res.Kind, res.WeightDType, res.Dim, res.Bytes, float64(res.Bytes)/(1024.0*1024.0))
	fmt.Printf("path: %s (sha256=%s)\n", res.OutputPath, res.PackageSHA256)
	return nil
}

func runModels(args []string) error {
	fs := flag.NewFlagSet("models", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	modelsDir := fs.String("models-dir", "", "local models directory (default $EOS_MODELS_DIR or ~/.eos/models)")
	showCatalog := fs.Bool("catalog", false, "list available catalog models for `eos pull`")
	jsonOut := fs.Bool("json", false, "write models list as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("usage: eos models [--models-dir dir] [--catalog] [--json]")
	}
	dir := *modelsDir
	if dir == "" {
		dir = eosruntime.DefaultModelsDir()
	}
	installed, err := eosruntime.ListInstalledModels(context.Background(), dir)
	if err != nil {
		return err
	}
	catalog := eosruntime.EmbedderCatalog()
	if *jsonOut {
		return writeJSON(os.Stdout, map[string]any{
			"models_dir": dir,
			"installed":  installed,
			"catalog":    catalog,
		})
	}
	fmt.Printf("models directory: %s\n", dir)
	if len(installed) == 0 {
		fmt.Println("installed models: (none)")
	} else {
		fmt.Printf("installed models (%d):\n", len(installed))
		for _, m := range installed {
			fmt.Printf("  %-18s %-18s dim=%-4d %6.2f MB  space=%s  %s\n",
				m.Alias, m.Kind, m.Dim, float64(m.Bytes)/(1024.0*1024.0), m.EmbeddingSpaceID[:12], m.ModelName)
		}
	}
	if *showCatalog || len(installed) == 0 {
		installedSet := map[string]bool{}
		for _, m := range installed {
			installedSet[m.Alias] = true
		}
		fmt.Printf("\navailable catalog models (`eos pull <alias>`):\n")
		for _, c := range catalog {
			mark := " "
			if installedSet[c.Alias] {
				mark = "*"
			}
			fmt.Printf(" %s %-14s %-6s %-3s dim=%-4d ~%3d MB  %-10s %s (%s)\n",
				mark, c.Alias, c.Kind, c.WeightDType, c.Dim, c.ApproxMB, c.License, c.RepoID, c.Description)
		}
	}
	return nil
}
