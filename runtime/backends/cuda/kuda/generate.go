//go:build ignore

// Regenerate the embedded Kuda kernels and update their PTX manifest entry.
// Run from runtime/backends/cuda with go generate -run 'kuda/generate.go'.
package main

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"os/exec"
	"path/filepath"
)

const (
	compiler = "github.com/odvcencio/kuda/cmd/kuda@v0.10.3-0.20261227154637-e327b9e77fb9"
	source   = "kuda/looped.kd"
	artifact = "kuda_looped.ptx.gz"
	manifest = "ptx_manifest.json"
)

func main() {
	check := flag.Bool("check", false, "run the pure Go tests and verify the embedded PTX without rewriting files")
	flag.Parse()
	if flag.NArg() != 0 {
		log.Fatal("unexpected arguments")
	}
	if err := generate(*check); err != nil {
		log.Fatal(err)
	}
}

func runGo(dir string, args ...string) error {
	cmd := exec.Command("go", args...)
	cmd.Dir = dir
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
	cmd.Env = append(os.Environ(), "GOWORK=off", "CGO_ENABLED=0")
	if args[0] == "test" {
		// A user or go env -w filter could otherwise skip all examples.
		cmd.Env = append(cmd.Env, "GOFLAGS=", "GOENV=off")
	}
	return cmd.Run()
}

// The same source must pass the numerical examples on a CPU before
// the generator replaces either checked-in CUDA file.
func checkGo(tmp, input string) error {
	dir := filepath.Join(tmp, "looped")
	if err := runGo("", "run", compiler, "build", "--target=gopkg", "--purego", "-o", dir, input); err != nil {
		return err
	}
	tests, err := os.ReadFile("kuda/testdata/looped_test.go")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dir, "looped_test.go"), tests, 0600); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module m31labs.dev/eos/loopedcheck\n\ngo 1.26\n"), 0600); err != nil {
		return err
	}
	return runGo(dir, "test", "-count=1", ".")
}

func generate(check bool) error {
	tmp, err := os.MkdirTemp("", "eos-kuda-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	// Compile both targets and compute the digest from one source revision.
	src, err := os.ReadFile(source)
	if err != nil {
		return err
	}
	input := filepath.Join(tmp, filepath.Base(source))
	if err := os.WriteFile(input, src, 0600); err != nil {
		return err
	}
	path := filepath.Join(tmp, "looped.ptx")
	if err := checkGo(tmp, input); err != nil {
		return fmt.Errorf("Kuda CPU check: %w", err)
	}
	if err := runGo("", "run", compiler, "build", "--target=ptx", "--march=sm_75", "--ptx-groups=5", "--ptx-rows", "--ptx-block-rows", "-o", path, input); err != nil {
		return err
	}
	ptx, err := os.ReadFile(path)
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
	data = append(data, '\n')
	current, err := os.ReadFile(source)
	if err != nil {
		return err
	}
	if !bytes.Equal(src, current) {
		return fmt.Errorf("%s changed during generation", source)
	}
	if check {
		for _, file := range []struct {
			name string
			want []byte
		}{{artifact, packed.Bytes()}, {manifest, data}} {
			got, err := os.ReadFile(file.name)
			if err != nil {
				return err
			}
			if !bytes.Equal(got, file.want) {
				return fmt.Errorf("%s is stale. Run go generate -run 'kuda/generate.go' .", file.name)
			}
		}
		return nil
	}
	if err := os.WriteFile(artifact, packed.Bytes(), 0644); err != nil {
		return err
	}
	return os.WriteFile(manifest, data, 0644)
}
