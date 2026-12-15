package main

import (
	"fmt"
	"os"
	"path/filepath"

	"m31labs.dev/eos/internal/moecheckpoint"
)

// The original qwen4 CLI pinned these revisions and treated --cache as
// their parent directory. Keep that convention isolated from generic MoE.
func legacyQwenCheckpoint(name string) (moecheckpoint.Checkpoint, error) {
	switch name {
	case "", "stock":
		return moecheckpoint.Checkpoint{Model: "Qwen/Qwen4-35B-A3B", Revision: "c06f0c19d9411aba77f8d5948f69ae825c7161cb", Alias: "qwen4-35b-a3b"}, nil
	case "obliterated":
		return moecheckpoint.Checkpoint{Model: "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED", Revision: "94ee70b716ad6a2182673a5f880bd251ef1c1392", Alias: "qwen4-35b-a3b-obliterated"}, nil
	default:
		return moecheckpoint.Checkpoint{}, fmt.Errorf("unknown Qwen4 checkpoint %q (expected stock or obliterated)", name)
	}
}

func legacyQwenDir(root, revision string) string {
	if _, err := os.Stat(filepath.Join(root, "config.json")); err == nil {
		return root
	}
	return filepath.Join(root, revision)
}
