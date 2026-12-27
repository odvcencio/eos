//go:build ignore

// Regenerate the embedded Kuda kernels and update their PTX manifest entry.
// Run from runtime/backends/cuda with go generate -run 'kuda/generate.go'.
package main

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"os/exec"
	"path/filepath"
)

const (
	compiler = "github.com/odvcencio/kuda/cmd/kuda@v0.10.3-0.20261227124937-3fc2f5aff502"
	source   = "kuda/looped.kd"
	artifact = "kuda_looped.ptx.gz"
	manifest = "ptx_manifest.json"
)

func main() {
	if err := generate(); err != nil {
		log.Fatal(err)
	}
}

func generate() error {
	tmp, err := os.MkdirTemp("", "eos-kuda-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	path := filepath.Join(tmp, "looped.ptx")
	cmd := exec.Command("go", "run", compiler, "build", "--target=ptx", "--march=sm_75", "--ptx-groups=5", "-o", path, source)
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
	cmd.Env = append(os.Environ(), "GOWORK=off", "CGO_ENABLED=0")
	if err := cmd.Run(); err != nil {
		return err
	}
	ptx, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	src, err := os.ReadFile(source)
	if err != nil {
		return err
	}
	var packed bytes.Buffer
	z := gzip.NewWriter(&packed)
	if _, err := z.Write(ptx); err != nil {
		return err
	}
	if err := z.Close(); err != nil {
		return err
	}
	data, err := os.ReadFile(manifest)
	if err != nil {
		return err
	}
	var entries map[string]json.RawMessage
	if err := json.Unmarshal(data, &entries); err != nil {
		return err
	}
	digest := func(b []byte) string { return fmt.Sprintf("%x", sha256.Sum256(b)) }
	entries[artifact], err = json.Marshal(struct {
		Packed       string   `json:"ptx_gz_sha256"`
		PTX          string   `json:"ptx_sha256"`
		Source       string   `json:"source"`
		SourceDigest string   `json:"source_sha256"`
		Headers      struct{} `json:"headers"`
	}{digest(packed.Bytes()), digest(ptx), source, digest(src), struct{}{}})
	if err != nil {
		return err
	}
	data, err = json.MarshalIndent(entries, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(artifact, packed.Bytes(), 0644); err != nil {
		return err
	}
	return os.WriteFile(manifest, append(data, '\n'), 0644)
}
