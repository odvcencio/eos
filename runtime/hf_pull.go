package eosruntime

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// HFPullOptions configures downloading a raw Hugging Face repository via hf://owner/repo[@rev].
type HFPullOptions struct {
	ModelsDir     string
	BaseURL       string
	HFToken       string
	HTTPClient    *http.Client
	IncludeVision bool
	Force         bool
	LogWriter     io.Writer
}

// HFPullResult describes the local directory produced by PullHFRepo.
type HFPullResult struct {
	RepoID          string   `json:"repo_id"`
	Revision        string   `json:"revision"`
	Dir             string   `json:"dir"`
	DownloadedFiles []string `json:"downloaded_files,omitempty"`
	CachedFiles     []string `json:"cached_files,omitempty"`
	SkippedShards   []string `json:"skipped_shards,omitempty"`
}

// IsHFRef reports whether ref uses the hf:// scheme.
func IsHFRef(ref string) bool {
	return strings.HasPrefix(strings.TrimSpace(ref), "hf://")
}

// ParseHFRef parses hf://owner/repo[@rev] into repoID and revision (defaulting to "main").
func ParseHFRef(ref string) (repoID, revision string, ok bool) {
	trimmed := strings.TrimSpace(ref)
	if !strings.HasPrefix(trimmed, "hf://") {
		return "", "", false
	}
	rest := strings.TrimPrefix(trimmed, "hf://")
	rest = strings.Trim(rest, "/")
	if rest == "" {
		return "", "", false
	}
	repoID = rest
	revision = "main"
	if at := strings.LastIndexByte(rest, '@'); at > 0 {
		repoID = strings.TrimSpace(rest[:at])
		revision = strings.TrimSpace(rest[at+1:])
		if revision == "" {
			return "", "", false
		}
	}
	parts := strings.Split(repoID, "/")
	if len(parts) != 2 || parts[0] == "" || parts[1] == "" {
		return "", "", false
	}
	if strings.Contains(repoID, "..") || strings.Contains(revision, "..") || strings.ContainsAny(revision, "/\\") {
		return "", "", false
	}
	return repoID, revision, true
}

func isVisionTensorKey(name string) bool {
	for _, prefix := range []string{
		"model.vision_tower.",
		"vision_tower.",
		"model.multi_modal_projector.",
		"multi_modal_projector.",
		"visual.",
	} {
		if strings.HasPrefix(name, prefix) {
			return true
		}
	}
	return false
}

// partitionIndexShards parses model.safetensors.index.json and returns
// shards to download and vision-only shards to skip when !includeVision.
func partitionIndexShards(path string, includeVision bool) (keep, skipped []string, err error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, err
	}
	var raw struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, nil, fmt.Errorf("parse %s: %w", path, err)
	}
	hasText := map[string]bool{}
	seen := map[string]bool{}
	for tensorName, shard := range raw.WeightMap {
		clean := filepath.ToSlash(filepath.Clean(shard))
		if strings.HasPrefix(clean, "../") || filepath.IsAbs(shard) {
			return nil, nil, fmt.Errorf("invalid shard path %q in %s", shard, path)
		}
		seen[clean] = true
		if !isVisionTensorKey(tensorName) {
			hasText[clean] = true
		}
	}
	if len(seen) == 0 {
		return nil, nil, fmt.Errorf("no shards found in %s", path)
	}
	for shard := range seen {
		if includeVision || hasText[shard] {
			keep = append(keep, shard)
		} else {
			skipped = append(skipped, shard)
		}
	}
	sort.Strings(keep)
	sort.Strings(skipped)
	return keep, skipped, nil
}

// PullHFRepo downloads a Hugging Face checkpoint directory for direct Eos serving.
// Vision-only safetensors shards are skipped unless opts.IncludeVision is true.
func PullHFRepo(ctx context.Context, ref string, opts HFPullOptions) (HFPullResult, error) {
	repoID, revision, ok := ParseHFRef(ref)
	if !ok {
		return HFPullResult{}, fmt.Errorf("invalid hf:// reference %q (expected hf://owner/repo[@rev])", ref)
	}
	modelsDir := strings.TrimSpace(opts.ModelsDir)
	if modelsDir == "" {
		modelsDir = DefaultModelsDir()
	}
	dirName := strings.ReplaceAll(repoID, "/", "__")
	if revision != "main" {
		dirName += "@" + revision
	}
	targetDir := filepath.Join(modelsDir, "hf", dirName)
	if err := os.MkdirAll(targetDir, 0o755); err != nil {
		return HFPullResult{}, fmt.Errorf("create HF cache dir %s: %w", targetDir, err)
	}

	baseURL := strings.TrimRight(strings.TrimSpace(opts.BaseURL), "/")
	if baseURL == "" {
		if env := strings.TrimRight(strings.TrimSpace(os.Getenv("HF_ENDPOINT")), "/"); env != "" {
			baseURL = env
		} else {
			baseURL = defaultHFBaseURL
		}
	}
	client := opts.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: 30 * time.Minute}
	}
	token := strings.TrimSpace(opts.HFToken)
	if token == "" {
		token = strings.TrimSpace(os.Getenv("HF_TOKEN"))
	}
	if token == "" {
		token = strings.TrimSpace(os.Getenv("HUGGING_FACE_HUB_TOKEN"))
	}

	res := HFPullResult{RepoID: repoID, Revision: revision, Dir: targetDir}
	downloadFile := func(rel string, required bool) (bool, error) {
		clean := filepath.ToSlash(filepath.Clean(rel))
		if strings.HasPrefix(clean, "../") || filepath.IsAbs(rel) {
			return false, fmt.Errorf("invalid file path %q", rel)
		}
		dst := filepath.Join(targetDir, filepath.FromSlash(clean))
		if !opts.Force {
			if info, err := os.Stat(dst); err == nil && !info.IsDir() && info.Size() > 0 {
				res.CachedFiles = append(res.CachedFiles, clean)
				return true, nil
			}
		}
		if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
			return false, err
		}
		url := fmt.Sprintf("%s/%s/resolve/%s/%s", baseURL, repoID, revision, clean)
		if opts.LogWriter != nil {
			fmt.Fprintf(opts.LogWriter, "downloading %s -> %s\n", url, dst)
		}
		err := fetchURLToFile(ctx, client, url, token, dst)
		if err != nil {
			var nf httpStatusError
			if !required && errors.As(err, &nf) && (nf.StatusCode == http.StatusNotFound || nf.StatusCode == http.StatusGone) {
				return false, nil
			}
			return false, err
		}
		res.DownloadedFiles = append(res.DownloadedFiles, clean)
		return true, nil
	}

	for _, rel := range []string{"config.json", "tokenizer.json"} {
		if _, err := downloadFile(rel, true); err != nil {
			return res, fmt.Errorf("fetch %s/%s: %w", repoID, rel, err)
		}
	}
	for _, rel := range []string{"tokenizer_config.json", "chat_template.jinja", "generation_config.json"} {
		if _, err := downloadFile(rel, false); err != nil {
			return res, fmt.Errorf("fetch %s/%s: %w", repoID, rel, err)
		}
	}

	// Prefer single model.safetensors; fall back to sharded index.
	gotSingle, err := downloadFile("model.safetensors", false)
	if err != nil {
		return res, fmt.Errorf("fetch %s/model.safetensors: %w", repoID, err)
	}
	if !gotSingle {
		if _, err := downloadFile("model.safetensors.index.json", true); err != nil {
			return res, fmt.Errorf("fetch %s weights (model.safetensors and index missing): %w", repoID, err)
		}
		keep, skipped, err := partitionIndexShards(filepath.Join(targetDir, "model.safetensors.index.json"), opts.IncludeVision)
		if err != nil {
			return res, err
		}
		res.SkippedShards = skipped
		for _, shard := range keep {
			if _, err := downloadFile(shard, true); err != nil {
				return res, fmt.Errorf("fetch %s shard %s: %w", repoID, shard, err)
			}
		}
	}
	return res, nil
}
