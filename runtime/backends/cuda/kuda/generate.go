//go:build ignore

// Regenerate embedded Kuda PTX and Metal kernels and update the PTX manifest.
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
	kudaVersion = "v0.16.1-0.20261229014704-ab252bb0b837"
	// Pin decode and rows separately. Updating the readout generator would also
	// change the expert projection images, which have their own tests.
	decodeVersion   = "v0.20.1-0.20261229225015-9cfa1a5d6eae"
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
func kudaSourceDir(version string) (string, error) {
	module := "github.com/odvcencio/kuda@" + version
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

func (g generators) buildAttention(decodeGen generators) ([]byte, error) {
	decode, err := decodeGen.emitShader("decode", "84bfd9fd931f2798c94f7708287985646137b5f181baefe09cb317de8efc075f", "both")
	if err != nil {
		return nil, err
	}
	prefill, err := g.emitShader("prefill", "76ad1488aef94cd94fe5fb75bdb9178ae589443dd7434c1b568865fa0015aff6")
	if err != nil {
		return nil, err
	}
	// Both programs can also emit standalone modules. Keep a single
	// header and load all entries together before graph capture.
	return joinSM75(decode, prefill)
}

func joinSM75(first, second []byte) ([]byte, error) {
	header := []byte(".version 6.4\n.target sm_75\n.address_size 64\n")
	body, ok := bytes.CutPrefix(second, header)
	if !ok || !bytes.HasPrefix(first, header) {
		return nil, fmt.Errorf("unexpected Kuda SM75 PTX header")
	}
	return append(first, body...), nil
}

// These emitters ship independently. Pin both the module and the script
// digest so either compiler can reproduce the combined readout module.
func (g generators) extendReadout(readout []byte) ([]byte, error) {
	for _, part := range []struct {
		version, script, digest string
		args                    []string
	}{
		{"v0.16.1-0.20261229023713-15008bb23a2a", "readout", "60a9f3958c788a36dd313d28eb0b41b2ef5bd1c5ea14e6efdbd93515f2db99d4", []string{"segmented"}},
		{"v0.16.1-0.20261229044126-be601390257a", "paging", "0fce5a53be7aeeda06a2d4e2a14b2312a0b11dd4918dff693f2b466197ca30ae", nil},
	} {
		dir, err := kudaSourceDir(part.version)
		if err != nil {
			return nil, err
		}
		g.dir = dir
		body, err := g.emitShader(part.script, part.digest, part.args...)
		if err != nil {
			return nil, err
		}
		readout, err = joinSM75(readout, body)
		if err != nil {
			return nil, err
		}
	}
	return readout, nil
}

func (g generators) emitShader(name, expected string, args ...string) ([]byte, error) {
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
		input := filepath.Join(g.tmp, expected+"-"+script)
		if err := os.WriteFile(input, data, 0600); err != nil {
			return nil, err
		}
		bin = filepath.Join(g.tmp, "emit-"+name+"-"+expected)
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
	dir, err := kudaSourceDir(kudaVersion)
	if err != nil {
		return err
	}
	g := generators{tmp: tmp, dir: dir, bins: make(map[string]string)}
	decodeGen := g
	decodeGen.dir, err = kudaSourceDir(decodeVersion)
	if err != nil {
		return err
	}
	ptx, err := g.buildAttention(decodeGen)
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
	const rows = "2d30ad1f7a91f09330a7896dd5d9b062c34d20b5bb24c84df4b2ba766309730e"
	metal, err := decodeGen.emitShader("rows", rows, "metal")
	if err != nil {
		return fmt.Errorf("generate Kuda Metal projections: %w", err)
	}
	outputs = append(outputs, generatedFile{"../metal/kuda_rows.metal", metal})
	decoder, err := decodeGen.emitShader("rows", rows, "metal-decoder")
	if err != nil {
		return fmt.Errorf("generate Kuda Metal decoder: %w", err)
	}
	outputs = append(outputs, generatedFile{"../metal/kuda_decoder.metal", decoder})
	glimmer, err := decodeGen.emitShader("rows", rows, "metal-glimmer")
	if err != nil {
		return fmt.Errorf("generate Kuda Glimmer kernels: %w", err)
	}
	outputs = append(outputs, generatedFile{"../metal/kuda_glimmer.metal", glimmer})
	const readout = "53042c06c2f4627e7d05fbadd46734a3a66caaa6a2f3aaca60495c03d083cef3"
	const quant = "981ea5ce3b1c012e2336dc911c9a29f78b776a41b0d477a035b3dd2de877ebee"
	const tq3 = "ccc6890260376fbb47513f2b7114067a75d9c77a59a63b2ba18d39b004a04996"
	const turboQuant = "ec4a177fb38a0fa98ce050fd364fcffe9b946eb19a91dd25eb77ef8ba70ce69f"
	for _, gen := range []struct {
		name, script, digest string
		args                 []string
	}{
		{"projection", "projection", "be94bd3d50ef2b231c4b6ddb57663a28e8806f3837c83f47f696a49b286c2baf", nil},
		{"q8", "q8", quant, nil},
		{"q4", "q8", quant, []string{"q4"}},
		{"nedo", "nedo", "b9851c2f39db1b8dddd579981bf74620d88caab59783be3c2cd8b5a67803757b", nil},
		{"readout", "readout", readout, nil},
		{"router", "readout", readout, []string{"router"}},
		{"tq3", "tq3", tq3, nil},
		{"tq3_tensor", "tq3", tq3, []string{"tensor"}},
		{"rows", "rows", rows, nil},
		{"turboquant", "turboquant", turboQuant, nil},
		{"turboquant_mse", "turboquant", turboQuant, []string{"mse"}},
		{"turboquant_mixed4", "turboquant", turboQuant, []string{"recent4"}},
	} {
		source := g
		if gen.script == "rows" {
			source = decodeGen
		}
		ptx, err := source.emitShader(gen.script, gen.digest, gen.args...)
		if err != nil {
			return fmt.Errorf("generate Kuda %s: %w", gen.name, err)
		}
		if gen.name == "readout" {
			ptx, err = g.extendReadout(ptx)
			if err != nil {
				return fmt.Errorf("generate Kuda Q4 paging extensions: %w", err)
			}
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
