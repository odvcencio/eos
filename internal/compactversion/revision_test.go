package compactversion

import (
	"runtime/debug"
	"testing"
)

func TestRevision(t *testing.T) {
	for _, tc := range []struct {
		rev, dirty, fallback, want string
	}{
		{"abcd", "true", "fallback", "abcd+dirty"},
		{"abcd", "false", "fallback", "abcd"},
		{"", "", "abc+dirty", "abc+dirty"},
		{"", "true", "", "unknown"},
	} {
		info := &debug.BuildInfo{Settings: []debug.BuildSetting{
			{Key: "vcs.revision", Value: tc.rev},
			{Key: "vcs.modified", Value: tc.dirty},
		}}
		if got := revision(info, tc.fallback); got != tc.want {
			t.Errorf("got %q, want %q", got, tc.want)
		}
	}
}
