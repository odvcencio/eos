package main

import (
	"bytes"
	"context"
	"fmt"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

// GitEditRecord is a minimal AST-scoped function edit example mined from git history.
type GitEditRecord struct {
	Repo     string `json:"repo"`
	Commit   string `json:"commit"`
	File     string `json:"file"`
	Language string `json:"language"`
	Symbol   string `json:"symbol"`
	Task     string `json:"task"`
	RepoCtx  string `json:"repo_ctx"`
	Before   string `json:"before"`
	Edit     string `json:"edit"`
	Text     string `json:"text"`
	SHA256   string `json:"sha256"`
}

// ExtractGitEdits walks git commit history up to maxCommits per root and diffs
// before/after gotreesitter ASTs to emit minimal AST-scoped function edits.
func ExtractGitEdits(ctx context.Context, cfg ExtractConfig, maxCommits int) ([]GitEditRecord, error) {
	if maxCommits <= 0 {
		maxCommits = 200
	}
	if cfg.MaxFileBytes <= 0 {
		cfg.MaxFileBytes = 512 * 1024
	}
	if cfg.MinASTNodes <= 0 {
		cfg.MinASTNodes = 6
	}

	var records []GitEditRecord
	seenSHA := map[string]bool{}

	for _, rawRoot := range cfg.Roots {
		root := strings.TrimSpace(rawRoot)
		if root == "" {
			continue
		}
		absRoot, err := filepath.Abs(root)
		if err != nil {
			return nil, fmt.Errorf("resolve root %q: %w", root, err)
		}
		repoName := filepath.Base(absRoot)

		commits, err := listGitCommits(ctx, absRoot, maxCommits)
		if err != nil {
			return nil, fmt.Errorf("list git commits in %q: %w", absRoot, err)
		}

		for _, c := range commits {
			if ctx.Err() != nil {
				return records, ctx.Err()
			}
			// Skip root commits that have no parent.
			if !hasGitParent(ctx, absRoot, c.hash) {
				continue
			}
			changedFiles, err := listModifiedFiles(ctx, absRoot, c.hash)
			if err != nil {
				continue
			}
			for _, relPath := range changedFiles {
				recs := extractFileCommitEdits(ctx, absRoot, repoName, c.hash, c.subject, relPath, cfg)
				for _, r := range recs {
					if seenSHA[r.SHA256] {
						continue
					}
					seenSHA[r.SHA256] = true
					records = append(records, r)
				}
			}
		}
	}

	return records, nil
}

type gitCommitInfo struct {
	hash    string
	subject string
}

func listGitCommits(ctx context.Context, repoDir string, maxCommits int) ([]gitCommitInfo, error) {
	cmd := exec.CommandContext(ctx, "git", "-C", repoDir, "log", "--no-merges", "-n", strconv.Itoa(maxCommits), "--pretty=format:%H\t%s")
	out, err := cmd.Output()
	if err != nil {
		return nil, err
	}
	var commits []gitCommitInfo
	for _, line := range strings.Split(string(out), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		parts := strings.SplitN(line, "\t", 2)
		hash := strings.TrimSpace(parts[0])
		subj := ""
		if len(parts) > 1 {
			subj = strings.TrimSpace(parts[1])
		}
		if hash != "" {
			commits = append(commits, gitCommitInfo{hash: hash, subject: subj})
		}
	}
	return commits, nil
}

func hasGitParent(ctx context.Context, repoDir, commitHash string) bool {
	cmd := exec.CommandContext(ctx, "git", "-C", repoDir, "rev-parse", "--verify", commitHash+"^")
	return cmd.Run() == nil
}

func listModifiedFiles(ctx context.Context, repoDir, commitHash string) ([]string, error) {
	cmd := exec.CommandContext(ctx, "git", "-C", repoDir, "diff-tree", "--no-commit-id", "--name-status", "-r", commitHash)
	out, err := cmd.Output()
	if err != nil {
		return nil, err
	}
	var files []string
	for _, line := range strings.Split(string(out), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) >= 2 && fields[0] == "M" {
			files = append(files, filepath.ToSlash(fields[1]))
		}
	}
	sort.Strings(files)
	return files, nil
}

func gitShowBytes(ctx context.Context, repoDir, revSpec string) ([]byte, error) {
	cmd := exec.CommandContext(ctx, "git", "-C", repoDir, "show", revSpec)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return nil, err
	}
	return stdout.Bytes(), nil
}

func extractFileCommitEdits(ctx context.Context, repoDir, repoName, commitHash, subject, relPath string, cfg ExtractConfig) []GitEditRecord {
	beforeSrc, err := gitShowBytes(ctx, repoDir, commitHash+"^:"+relPath)
	if err != nil || len(beforeSrc) == 0 || int64(len(beforeSrc)) > cfg.MaxFileBytes {
		return nil
	}
	afterSrc, err := gitShowBytes(ctx, repoDir, commitHash+":"+relPath)
	if err != nil || len(afterSrc) == 0 || int64(len(afterSrc)) > cfg.MaxFileBytes {
		return nil
	}
	if bytes.Equal(beforeSrc, afterSrc) {
		return nil
	}
	if isGeneratedSource(relPath, beforeSrc) || isGeneratedSource(relPath, afterSrc) {
		return nil
	}

	entry := detectLanguage(relPath, afterSrc)
	if entry == nil {
		return nil
	}
	langName := normalizeLangName(entry.Name)
	if len(cfg.Langs) > 0 && !cfg.Langs[langName] && !cfg.Langs[entry.Name] {
		return nil
	}

	beforeBT, err := parseWithEntry(beforeSrc, entry)
	if err != nil || beforeBT == nil {
		return nil
	}
	defer beforeBT.Release()

	afterBT, err := parseWithEntry(afterSrc, entry)
	if err != nil || afterBT == nil {
		return nil
	}
	defer afterBT.Release()

	if hasSyntaxError(beforeBT.RootNode()) || hasSyntaxError(afterBT.RootNode()) {
		return nil
	}
	if countASTNodes(afterBT.RootNode()) < cfg.MinASTNodes {
		return nil
	}

	beforeSyms := extractFileSymbols(repoName, relPath, langName, beforeBT)
	afterSyms := extractFileSymbols(repoName, relPath, langName, afterBT)

	beforeByName := map[string]FunctionInfo{}
	for _, fn := range beforeSyms.Functions {
		if _, exists := beforeByName[fn.Name]; !exists {
			beforeByName[fn.Name] = fn
		}
	}

	var out []GitEditRecord
	for _, afterFn := range afterSyms.Functions {
		beforeFn, ok := beforeByName[afterFn.Name]
		if !ok {
			continue
		}
		if normalizeEditWhitespace(beforeFn.FullText) == normalizeEditWhitespace(afterFn.FullText) {
			continue
		}
		repoCtx := buildEditRepoContext(afterSyms, afterFn.Name)
		task := subject
		if task == "" {
			task = fmt.Sprintf("Update %s in %s", afterFn.Name, relPath)
		}
		text := fmt.Sprintf("<|repo_ctx|>%s\n<|file|>%s\n<|before|>%s\n<|task|>%s\n<|edit|>%s",
			repoCtx, relPath, beforeFn.FullText, task, afterFn.FullText)

		out = append(out, GitEditRecord{
			Repo:     repoName,
			Commit:   commitHash,
			File:     relPath,
			Language: langName,
			Symbol:   afterFn.Name,
			Task:     task,
			RepoCtx:  repoCtx,
			Before:   beforeFn.FullText,
			Edit:     afterFn.FullText,
			Text:     text,
			SHA256:   sha256Hex(commitHash, relPath, afterFn.Name, beforeFn.FullText, afterFn.FullText),
		})
	}
	return out
}

func normalizeEditWhitespace(s string) string {
	return strings.Join(strings.Fields(s), " ")
}

func buildEditRepoContext(syms FileSymbols, targetFn string) string {
	var lines []string
	if syms.PackageName != "" {
		lines = append(lines, fmt.Sprintf("// package: %s", syms.PackageName))
	}
	for _, imp := range syms.Imports {
		lines = append(lines, fmt.Sprintf("// import: %s", imp))
		if len(lines) >= 8 {
			break
		}
	}
	for _, t := range syms.Types {
		lines = append(lines, t.Signature)
		if len(lines) >= 14 {
			break
		}
	}
	for _, fn := range syms.Functions {
		if fn.Name == targetFn {
			continue
		}
		lines = append(lines, fn.Signature)
		if len(lines) >= 18 {
			break
		}
	}
	return strings.Join(lines, "\n")
}
