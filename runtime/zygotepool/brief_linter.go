package zygotepool

import (
	"fmt"
	"strings"
)

// MaxBriefLines is the hard line cap enforced on compiled harness BRIEF.md prompts.
const MaxBriefLines = 90

// HarnessState represents structured run state compiled into a bounded BRIEF.md.
type HarnessState struct {
	Title       string
	Objective   string
	ActiveWave  string
	CommitSHA   string
	Metrics     []string
	Constraints []string
	NextActions []string
}

// CompileBrief renders HarnessState into a hard-capped <= 90-line BRIEF.md.
func CompileBrief(s HarnessState) (string, error) {
	var lines []string
	lines = append(lines, "# "+strings.TrimSpace(s.Title))
	if s.ActiveWave != "" || s.CommitSHA != "" {
		lines = append(lines, fmt.Sprintf("Wave: %s | Head: %s", s.ActiveWave, s.CommitSHA))
	}
	if s.Objective != "" {
		lines = append(lines, "", "## Objective", strings.TrimSpace(s.Objective))
	}
	if len(s.Metrics) > 0 {
		lines = append(lines, "", "## Metrics")
		for _, m := range s.Metrics {
			lines = append(lines, "- "+strings.TrimSpace(m))
		}
	}
	if len(s.Constraints) > 0 {
		lines = append(lines, "", "## Constraints")
		for _, c := range s.Constraints {
			lines = append(lines, "- "+strings.TrimSpace(c))
		}
	}
	if len(s.NextActions) > 0 {
		lines = append(lines, "", "## Next Actions")
		for _, a := range s.NextActions {
			lines = append(lines, "- "+strings.TrimSpace(a))
		}
	}
	if len(lines) > MaxBriefLines {
		return "", fmt.Errorf("brief exceeds hard cap: %d > %d lines", len(lines), MaxBriefLines)
	}
	return strings.Join(lines, "\n") + "\n", nil
}

// LintBrief returns violations for line-cap overflows and forbidden stale directives.
func LintBrief(text string, forbidden []string) []string {
	var errs []string
	trimmed := strings.TrimRight(text, "\n")
	lines := strings.Split(trimmed, "\n")
	if len(lines) > MaxBriefLines {
		errs = append(errs, fmt.Sprintf("line cap exceeded: %d > %d", len(lines), MaxBriefLines))
	}
	lower := strings.ToLower(text)
	for _, f := range forbidden {
		if f != "" && strings.Contains(lower, strings.ToLower(f)) {
			errs = append(errs, fmt.Sprintf("forbidden stale directive found: %q", f))
		}
	}
	return errs
}
