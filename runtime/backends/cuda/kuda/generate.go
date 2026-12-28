//go:build ignore

// Regenerate the embedded Kuda kernels and update their PTX manifest entries.
// Run from runtime/backends/cuda with go generate -run 'kuda/generate.go'.
package main

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"os/exec"
	"path/filepath"
)

const (
	// The standalone generators continue to ship after the Go CLI was retired.
	kudaVersion     = "v0.15.2-0.20261228223448-66f9bd3c0915"
	compilerVersion = "v0.15.2-0.20261228111156-69635112a556"
	compiler        = "github.com/odvcencio/kuda/cmd/kuda@" + compilerVersion
	manifest        = "ptx_manifest.json"
)

var nativeKuda = flag.String("native-kuda", "", "use this self-hosted Kuda compiler for standalone PTX generators")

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
// the generator replaces any checked-in CUDA files.
func checkGo(tmp, name, input string) error {
	dir := filepath.Join(tmp, name)
	if err := runGo("", "run", compiler, "build", "--target=gopkg", "--purego", "-o", dir, input); err != nil {
		return err
	}
	tests, err := os.ReadFile("kuda/testdata/" + name + "_test.go")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dir, "kernel_test.go"), tests, 0600); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module m31labs.dev/eos/"+name+"check\n\ngo 1.26\n"), 0600); err != nil {
		return err
	}
	return runGo(dir, "test", "-count=1", ".")
}

type module struct {
	name  string
	flags []string
}

type generatedFile struct {
	name string
	data []byte
}

func digest(b []byte) string { return fmt.Sprintf("%x", sha256.Sum256(b)) }

// Go releases can encode the same PTX differently. Retain the committed
// gzip only when its digest and its complete decoded contents both match.
func packPTX(path string, ptx []byte, previous json.RawMessage) ([]byte, error) {
	var old struct {
		Packed string `json:"ptx_gz_sha256"`
	}
	if json.Unmarshal(previous, &old) == nil {
		if data, err := os.ReadFile(path); err == nil && digest(data) == old.Packed {
			if z, err := gzip.NewReader(bytes.NewReader(data)); err == nil {
				raw, err := io.ReadAll(io.LimitReader(z, int64(len(ptx))+1))
				if closeErr := z.Close(); err == nil && closeErr == nil && bytes.Equal(raw, ptx) {
					return data, nil
				}
			}
		}
	}
	var packed bytes.Buffer
	z := gzip.NewWriter(&packed)
	if _, err := z.Write(ptx); err != nil {
		return nil, err
	}
	if err := z.Close(); err != nil {
		return nil, err
	}
	return packed.Bytes(), nil
}

func (m module) build(tmp string, input generatedFile, entries map[string]json.RawMessage) (generatedFile, error) {
	src := filepath.Join(tmp, filepath.Base(input.name))
	if err := os.WriteFile(src, input.data, 0600); err != nil {
		return generatedFile{}, err
	}
	if err := checkGo(tmp, m.name, src); err != nil {
		return generatedFile{}, fmt.Errorf("Kuda %s CPU check: %w", m.name, err)
	}
	path := filepath.Join(tmp, m.name+".ptx")
	args := []string{"run", compiler, "build", "--target=ptx", "--march=sm_75"}
	args = append(args, m.flags...)
	if err := runGo("", append(args, "-o", path, src)...); err != nil {
		return generatedFile{}, err
	}
	ptx, err := os.ReadFile(path)
	if err != nil {
		return generatedFile{}, err
	}
	return packModule(m.name, input, ptx, entries)
}

// Only regeneration downloads Kuda. Check the digest of each standalone
// program before compiling it and embed only the resulting PTX.
func kudaSourceDir() (string, error) {
	const module = "github.com/odvcencio/kuda@" + kudaVersion
	cmd := exec.Command("go", "mod", "download", "-json", module)
	cmd.Env = append(os.Environ(), "GOWORK=off")
	cmd.Stderr = os.Stderr
	info, err := cmd.Output()
	if err != nil {
		return "", fmt.Errorf("download %s: %w", module, err)
	}
	var mod struct{ Dir string }
	if err := json.Unmarshal(info, &mod); err != nil {
		return "", err
	}
	return mod.Dir, nil
}

// Several module variants share a generator. Compile each checked
// source once per run. The native compiler requires a fresh output path.
type generators struct {
	tmp, dir string
	bins     map[string]string
}

func (g generators) buildAttention() ([]byte, error) {
	decode, err := g.emitPTX("decode", "08eda108ccbe9a675947b39ca7496dc31c387930636cc3cbe05b920e265b4b65", "both")
	if err != nil {
		return nil, err
	}
	prefill, err := g.emitPTX("prefill", "eb7ab3ba2595037977486df9b707b3bedb6d2de588a08c12e59cce1d4bb974bd")
	if err != nil {
		return nil, err
	}
	// Both programs can also emit standalone modules. Keep a single
	// header and load all entries together before graph capture.
	header := []byte(".version 6.4\n.target sm_75\n.address_size 64\n")
	body, ok := bytes.CutPrefix(prefill, header)
	if !ok || !bytes.HasPrefix(decode, header) {
		return nil, fmt.Errorf("unexpected Kuda attention PTX header")
	}
	return append(decode, body...), nil
}

func (g generators) emitPTX(name, expected string, args ...string) ([]byte, error) {
	script := "ptx_" + name + ".kd"
	data, err := os.ReadFile(filepath.Join(g.dir, "scripts", script))
	if err != nil {
		return nil, err
	}
	if digest(data) != expected {
		return nil, fmt.Errorf("unexpected Kuda %s generator digest %s", name, digest(data))
	}
	bin, ok := g.bins[expected]
	if !ok {
		input := filepath.Join(g.tmp, script)
		if err := os.WriteFile(input, data, 0600); err != nil {
			return nil, err
		}
		bin = filepath.Join(g.tmp, "emit-"+name)
		if *nativeKuda != "" {
			cmd := exec.Command(*nativeKuda, "build", "--target=native", "-o", bin, input)
			cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
			if err := cmd.Run(); err != nil {
				return nil, err
			}
		} else if err := runGo("", "run", compiler, "build", "--target=native", "-o", bin, input); err != nil {
			return nil, err
		}
		g.bins[expected] = bin
	}
	emit := exec.Command(bin, args...)
	emit.Stderr = os.Stderr
	return emit.Output()
}

func packModule(name string, input generatedFile, ptx []byte, entries map[string]json.RawMessage) (generatedFile, error) {
	artifact := "kuda_" + name + ".ptx.gz"
	packed, err := packPTX(artifact, ptx, entries[artifact])
	if err != nil {
		return generatedFile{}, err
	}
	entries[artifact], err = json.Marshal(struct {
		Packed       string   `json:"ptx_gz_sha256"`
		PTX          string   `json:"ptx_sha256"`
		Source       string   `json:"source"`
		SourceDigest string   `json:"source_sha256"`
		Headers      struct{} `json:"headers"`
	}{digest(packed), digest(ptx), input.name, digest(input.data), struct{}{}})
	if err != nil {
		return generatedFile{}, err
	}
	return generatedFile{artifact, packed}, nil
}

func generate(check bool) error {
	tmp, err := os.MkdirTemp("", "eos-kuda-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	data, err := os.ReadFile(manifest)
	if err != nil {
		return err
	}
	var entries map[string]json.RawMessage
	if err := json.Unmarshal(data, &entries); err != nil {
		return err
	}
	if entries == nil {
		return fmt.Errorf("missing entries in %s", manifest)
	}

	// Native PTX generators update the same manifest. Detect an edit
	// during compilation before replacing the artifacts or their hashes.
	inputs := []generatedFile{{manifest, data}}
	var outputs []generatedFile
	// Test every launch layout before replacing any checked-in artifact.
	for _, m := range []module{
		{"looped", []string{"--ptx-groups=5", "--ptx-rows", "--ptx-block-rows", "--ptx-batch-rows=4", "--ptx-indexed-rows"}},
		{"selection", []string{"--ptx-split-rows"}},
		{"routes", nil},
		{"transpose", []string{"--ptx-split-rows"}},
	} {
		path := "kuda/" + m.name + ".kd"
		src, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		in := generatedFile{path, src}
		out, err := m.build(tmp, in, entries)
		if err != nil {
			return err
		}
		inputs = append(inputs, in)
		outputs = append(outputs, out)
	}
	// The source pin, its checksum and the requested kernel set are here.
	const recipe = "kuda/generate.go"
	code, err := os.ReadFile(recipe)
	if err != nil {
		return err
	}
	in := generatedFile{recipe, code}
	inputs = append(inputs, in)
	dir, err := kudaSourceDir()
	if err != nil {
		return err
	}
	g := generators{tmp: tmp, dir: dir, bins: make(map[string]string)}
	ptx, err := g.buildAttention()
	if err != nil {
		return fmt.Errorf("generate Kuda attention: %w", err)
	}
	out, err := packModule("attention", in, ptx, entries)
	if err != nil {
		return err
	}
	outputs = append(outputs, out)
	// Tensor Core instructions need SM 8.0. Keep them separate so older
	// devices can still load the SM 7.5 attention and Q8 modules.
	const quant = "ce1230d4a685afeca9d1dcc2b68e7151faa1cc37a0d9492b811b517315502c18"
	const tq3 = "40c64e8317d646e28fce5ca43c627e21ecbca9336abbcba9148fec5b208da403"
	const turboQuant = "0fa4d9fe4d3c0ebb9b33a88363f6a9db9d15eaf3a7466b4dafc4411a0cc9d31f"
	for _, gen := range []struct {
		name, script, digest string
		args                 []string
	}{
		{"projection", "projection", "95a97d5639da2db98e9de1cc13bb688fd26e5ff7cbbd4c98cc353740c3285adc", nil},
		{"q8", "q8", quant, nil},
		{"q4", "q8", quant, []string{"q4"}},
		{"nedo", "nedo", "5be94ca41384a0defb06f71038d524e635b596e4ecd4f7dffc518b84afd811bb", nil},
		{"readout", "readout", "191a2d9a3e8bd6fb09c7e1630873b10e5fffa82c879c6321dec5f7f82ca68ff8", nil},
		{"tq3", "tq3", tq3, nil},
		{"tq3_tensor", "tq3", tq3, []string{"tensor"}},
		{"rows", "rows", "d7275a19d5153a53279d53d376414e0d10d44b0955556b4c6e56ac363568bf54", nil},
		{"turboquant", "turboquant", turboQuant, nil},
		{"turboquant_mse", "turboquant", turboQuant, []string{"mse"}},
		{"turboquant_mixed4", "turboquant", turboQuant, []string{"recent4"}},
	} {
		ptx, err := g.emitPTX(gen.script, gen.digest, gen.args...)
		if err != nil {
			return fmt.Errorf("generate Kuda %s: %w", gen.name, err)
		}
		out, err := packModule(gen.name, in, ptx, entries)
		if err != nil {
			return err
		}
		outputs = append(outputs, out)
	}
	data, err = json.MarshalIndent(entries, "", "  ")
	if err != nil {
		return err
	}
	outputs = append(outputs, generatedFile{manifest, append(data, '\n')})
	for _, in := range inputs {
		current, err := os.ReadFile(in.name)
		if err != nil {
			return err
		}
		if !bytes.Equal(in.data, current) {
			return fmt.Errorf("%s changed during generation", in.name)
		}
	}
	for _, out := range outputs {
		if !check {
			if err := os.WriteFile(out.name, out.data, 0644); err != nil {
				return err
			}
			continue
		}
		got, err := os.ReadFile(out.name)
		if err != nil {
			return err
		}
		if !bytes.Equal(got, out.data) {
			return fmt.Errorf("%s is stale. Run go generate -run 'kuda/generate.go' .", out.name)
		}
	}
	return nil
}
