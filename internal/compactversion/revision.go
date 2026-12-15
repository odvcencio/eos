// Package compactversion reports the source revision for the portable model tools.
package compactversion

import "runtime/debug"

// Snapshot can be set by a build host whose Go toolchain omits VCS metadata.
// Supply the full Git revision with +dirty appended for modified checkouts.
var Snapshot string

func Revision() string {
	info, _ := debug.ReadBuildInfo()
	return revision(info, Snapshot)
}

func revision(info *debug.BuildInfo, fallback string) string {
	var rev string
	dirty := false
	if info != nil {
		for _, setting := range info.Settings {
			switch setting.Key {
			case "vcs.revision":
				rev = setting.Value
			case "vcs.modified":
				dirty = setting.Value == "true"
			}
		}
	}
	if rev == "" {
		if fallback == "" {
			return "unknown"
		}
		return fallback
	}
	if dirty {
		return rev + "+dirty"
	}
	return rev
}
