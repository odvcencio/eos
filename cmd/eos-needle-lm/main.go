// Command eos-needle-lm packages or runs a causal language model with optional
// self-contained task needles. No Python, network, or vector index at inference.
package main

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"m31labs.dev/eos/internal/compactversion"
	eos "m31labs.dev/eos/runtime"
)

func main() {
	if err := run(os.Args[1:], os.Stdin, os.Stdout); err != nil {
		if err == flag.ErrHelp {
			return
		}
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(args []string, in io.Reader, out io.Writer) error {
	if len(args) == 0 {
		return fmt.Errorf("usage: eos-needle-lm pack|ask [options]")
	}
	switch args[0] {
	case "--version", "version":
		_, err := fmt.Fprintln(out, "eos-needle-lm", compactversion.Revision())
		return err
	case "-h", "--help", "help":
		_, err := fmt.Fprintln(out, "usage: eos-needle-lm pack|ask|version [options]\nUse ask --help for queries or pack --help for checkpoint conversion.")
		return err
	case "pack":
		return pack(args[1:], out)
	case "ask":
		return ask(args[1:], in, out)
	default:
		return fmt.Errorf("unknown command %q (expected pack or ask)", args[0])
	}
}

// Bind a PEFT source to the original single-file HF checkpoint before
// replacing it with the identity of this exact native quantization.
func sourceID(dir string) (string, error) {
	sum := sha256.New()
	for _, name := range []string{"config.json", "tokenizer.json", "model.safetensors"} {
		f, err := os.Open(filepath.Join(dir, name))
		if err != nil {
			return "", err
		}
		h := sha256.New()
		_, err = io.Copy(h, f)
		f.Close()
		if err != nil {
			return "", err
		}
		sum.Write(h.Sum(nil))
	}
	return fmt.Sprintf("sha256:%x", sum.Sum(nil)), nil
}

// Each --adapters root contributes one or more independently trained PEFT
// folders. Keep them separate on disk so a plug-in never modifies its parent.
func adapterDirs(roots []string) ([]string, error) {
	var dirs []string
	seen := make(map[string]bool)
	for _, root := range roots {
		if strings.TrimSpace(root) == "" {
			return nil, fmt.Errorf("empty --adapters path")
		}
		path, err := filepath.Abs(root)
		if err != nil {
			return nil, err
		}
		if seen[path] {
			return nil, fmt.Errorf("duplicate adapter root %s", root)
		}
		seen[path] = true
		entries, err := os.ReadDir(path)
		if err != nil {
			return nil, err
		}
		start := len(dirs)
		for _, entry := range entries {
			if entry.IsDir() {
				dirs = append(dirs, filepath.Join(path, entry.Name()))
			}
		}
		if start == len(dirs) {
			return nil, fmt.Errorf("no adapter directories in %s", root)
		}
	}
	return dirs, nil
}

func pack(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("pack", flag.ContinueOnError)
	src := fs.String("source", "", "single-file HF checkpoint directory")
	var roots []string
	fs.Func("adapters", "parent of PEFT directories containing needle_spec.json (repeatable)", func(path string) error {
		roots = append(roots, path)
		return nil
	})
	dest := fs.String("out", "", "new output directory")
	q := fs.String("quant", "q4", "base precision: q4, q8, f32")
	aq := fs.String("adapter-quant", "q8", "needle precision: q4, q8, f32")
	group := fs.Int("group-size", 64, "base quantization group size")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *src == "" || *dest == "" || *group < 1 || *group > 4096 || fs.NArg() != 0 {
		return fmt.Errorf("usage: eos-needle-lm pack --source HF [--adapters DIR]... --out DIR")
	}
	dirs, err := adapterDirs(roots)
	if err != nil {
		return err
	}
	*dest = filepath.Clean(*dest)
	format, err := eos.ParseWeightQuantFormat(*q)
	if err != nil {
		return err
	}
	adapterFormat, err := eos.ParseWeightQuantFormat(*aq)
	if err != nil {
		return err
	}
	if _, err := os.Lstat(*dest); !os.IsNotExist(err) {
		return fmt.Errorf("output must be a new directory: %s", *dest)
	}
	id, err := sourceID(*src)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(*dest), 0755); err != nil {
		return err
	}
	tmp, err := os.MkdirTemp(filepath.Dir(*dest), ".eos-pack-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	path := filepath.Join(tmp, "base.mll")
	report, err := eos.ImportPretrainedLMFromDir(eos.PretrainedLMImportOptions{
		SourceDir: *src, OutPath: path, ModelName: "eos-needle-lm", WeightFormat: format, GroupSize: *group,
	})
	if err != nil {
		return err
	}
	base, err := eos.LoadPretrainedLMPackage(path)
	if err != nil {
		return err
	}
	lm, err := eos.NewNeedleLM(base)
	if err != nil {
		return err
	}
	sizes := map[string]int64{}
	for _, dir := range dirs {
		adapter, err := eos.ImportNeedleFromPEFT(dir, adapterFormat)
		if err != nil {
			return err
		}
		if adapter.Spec.BaseModel != id {
			return fmt.Errorf("adapter %q was trained on a different base", dir)
		}
		adapter.Spec.BaseModel = "sha256:" + base.IdentitySHA256
		adapter.Spec.BaseGeometryHash = eos.DecoderConfigGeometryHash(base.Config)
		if err := lm.Install(adapter); err != nil {
			return err
		}
		file := adapter.Spec.ID + ".needle"
		if err := eos.SaveNeedleFile(filepath.Join(tmp, file), adapter); err != nil {
			return err
		}
		sizes[file] = adapter.FileBytes
	}
	if err := os.Rename(tmp, *dest); err != nil {
		return err
	}
	return json.NewEncoder(out).Encode(map[string]any{
		"base_bytes": report.PackageBytes, "identity_sha256": base.IdentitySHA256,
		"source": id, "needles_bytes": sizes, "quant": format, "adapter_quant": adapterFormat,
	})
}

func openBundle(dir string) (*eos.NeedleLM, error) {
	base, err := eos.LoadPretrainedLMPackage(filepath.Join(dir, "base.mll"))
	if err != nil {
		return nil, err
	}
	lm, err := eos.NewNeedleLM(base)
	if err != nil {
		return nil, err
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	for _, entry := range entries {
		if !strings.HasSuffix(entry.Name(), ".needle") {
			continue
		}
		if !entry.Type().IsRegular() {
			return nil, fmt.Errorf("expected a regular file for %s", entry.Name())
		}
		pkg, err := eos.LoadNeedleFile(filepath.Join(dir, entry.Name()))
		if err != nil {
			return nil, err
		}
		if err := lm.Install(pkg); err != nil {
			return nil, err
		}
	}
	return lm, nil
}

type result struct {
	eos.NeedleLMResponse
	ElapsedMS float64 `json:"elapsed_ms"`
	NoteIDs   []int   `json:"note_ids,omitempty"`
	Choice    string  `json:"choice,omitempty"`
}

func ask(args []string, in io.Reader, out io.Writer) error {
	fs := flag.NewFlagSet("ask", flag.ContinueOnError)
	bundle := fs.String("bundle", "", "directory with base.mll and optional .needle files")
	noteDir := fs.String("notes", "", "open-book mode with notes.jsonl.gz and facts, choose or verify readers")
	batch := fs.Bool("jsonl", false, "read a stream of requests from stdin")
	asJSON := fs.Bool("json", false, "print the selection, answer and statistics")
	var req eos.NeedleLMRequest
	fs.StringVar(&req.Question, "question", "", "question to answer")
	fs.StringVar(&req.Context, "context", "", "passage for reading or document classification")
	fs.StringVar(&req.Use, "use", "auto", "auto, base, id, or id:weight,id:weight")
	fs.IntVar(&req.MaxTokens, "max-tokens", 0, "maximum generated tokens (default 32, or 64 for structured completions)")
	fs.BoolVar(&req.RouteOnly, "route-only", false, "score installed needles without generating")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *bundle == "" || *batch == (req.Question != "") || fs.NArg() != 0 {
		return fmt.Errorf("usage: eos-needle-lm ask --bundle DIR (--question TEXT | --jsonl)")
	}
	lm, err := openBundle(*bundle)
	if err != nil {
		return err
	}
	var book *notes
	if *noteDir != "" {
		for _, name := range []string{"facts", "choose", "verify"} {
			path := filepath.Join(*noteDir, name+".needle")
			if _, err := os.Lstat(path); os.IsNotExist(err) {
				continue
			}
			plugin, err := eos.LoadNeedleFile(path)
			if err != nil {
				return err
			}
			if plugin.Spec.ID != name {
				return fmt.Errorf("expected the %s needle", name)
			}
			if err := lm.Install(plugin); err != nil {
				return err
			}
		}
		book, err = openNotes(filepath.Join(*noteDir, "notes.jsonl.gz"))
		if err != nil {
			return err
		}
	}
	encoder := json.NewEncoder(out)
	answer := func(input eos.NeedleLMRequest) error {
		start := time.Now()
		var ids []int
		if book != nil {
			var err error
			ids, err = book.augment(&input)
			if err != nil {
				return err
			}
		}
		res, err := lm.Answer(input)
		if err != nil {
			return err
		}
		response := result{NeedleLMResponse: res, ElapsedMS: float64(time.Since(start)) / float64(time.Millisecond), NoteIDs: ids}
		if book != nil && (input.Use == "choose" || input.Use == "verify") && !input.RouteOnly {
			book.extract(&response, input.Use)
		}
		if *batch || *asJSON || input.RouteOnly {
			return encoder.Encode(response)
		}
		if response.StopReason == "abstained" {
			_, err = fmt.Fprintln(out, "unknown")
			return err
		}
		_, err = fmt.Fprintln(out, response.Answer)
		return err
	}
	if !*batch {
		return answer(req)
	}
	scanner := bufio.NewScanner(in)
	scanner.Buffer(make([]byte, 4096), 1<<20)
	for line := 1; scanner.Scan(); line++ {
		input := req
		decoder := json.NewDecoder(bytes.NewReader(scanner.Bytes()))
		decoder.DisallowUnknownFields()
		if err := decoder.Decode(&input); err != nil {
			return fmt.Errorf("line %d: %w", line, err)
		}
		if decoder.Decode(new(any)) != io.EOF {
			return fmt.Errorf("line %d: trailing data", line)
		}
		if err := answer(input); err != nil {
			return fmt.Errorf("line %d: %w", line, err)
		}
	}
	return scanner.Err()
}
