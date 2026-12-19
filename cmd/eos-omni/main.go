// Command eos-omni embeds English text using a packed EOS model on the CPU.
package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"iter"
	"os"
	"path/filepath"

	"m31labs.dev/eos/internal/compactversion"
	"m31labs.dev/eos/runtime/omni"
)

func main() {
	if err := run(os.Args[1:], os.Stdin, os.Stdout, os.Stderr); err != nil {
		if err == flag.ErrHelp {
			return
		}
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(args []string, in io.Reader, out, diagnostics io.Writer) error {
	fs := flag.NewFlagSet("eos-omni", flag.ContinueOnError)
	fs.SetOutput(diagnostics)
	version := fs.Bool("version", false, "print the source revision")
	path := fs.String("model", "", "path to a compact .omni or .pyz encoder")
	tokens := fs.Bool("tokens", false, "return token IDs instead of embeddings")
	hybrid := fs.Bool("hybrid", false, "write a 256-byte Q3 plus word fingerprint index for Focus-family models")
	writePath := fs.String("write-index", "", "save one row per input to a new index (default Q4)")
	searchPath := fs.String("search-index", "", "look up inputs in a matching Q4 or hybrid file")
	exact := fs.Bool("exact", false, "rank all hybrid rows by cosine plus word matches (default reranks 100 rows)")
	top := fs.Int("top", 5, "maximum hits per query with --search-index")
	fs.Usage = func() {
		fmt.Fprintln(diagnostics, "Usage: eos-omni --model FILE [--tokens | --write-index FILE [--hybrid] | --search-index FILE [--top K] [--exact]] [TEXT ...]")
		fmt.Fprintln(diagnostics, "One text per argument or stdin line. Search returns zero-based rows and cosine scores. Hybrid adds up to 0.20 for word matches in the best 100 rows.")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *version {
		_, err := fmt.Fprintln(out, "eos-omni", compactversion.Revision())
		return err
	}
	if *path == "" {
		return fmt.Errorf("--model is required")
	}
	var invalid bool
	fs.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "top", "exact":
			invalid = invalid || *searchPath == ""
		case "write-index", "search-index":
			invalid = invalid || f.Value.String() == ""
		}
	})
	if invalid || *hybrid && *writePath == "" || *top < 1 || *writePath != "" && *searchPath != "" || *tokens && (*writePath != "" || *searchPath != "") {
		return fmt.Errorf("choose one mode and use --hybrid only with --write-index and --exact or a positive --top only with --search-index")
	}
	model, err := omni.Load(*path)
	if err != nil {
		return err
	}
	lines := inputs(fs.Args(), in)
	if *writePath != "" {
		writer := model.WriteIndex
		if *hybrid {
			writer = model.WriteHybridIndex
		}
		return writeIndex(writer, *writePath, lines, diagnostics)
	}
	var index *omni.Index
	if *searchPath != "" {
		f, err := os.Open(*searchPath)
		if err != nil {
			return err
		}
		defer f.Close()
		stat, err := f.Stat()
		if err != nil {
			return err
		}
		index, err = model.OpenIndex(f, stat.Size())
		if err != nil {
			return err
		}
	}
	enc := json.NewEncoder(out)
	for text, err := range lines {
		if err != nil {
			return err
		}
		var result any
		switch {
		case *tokens:
			result = model.Tokenize(text)
		case index != nil:
			search := index.Search
			if *exact {
				search = index.SearchExact
			}
			hits, err := search(text, *top)
			if err != nil {
				return err
			}
			result = hits
		default:
			result = model.Embed(text)
		}
		if err := enc.Encode(result); err != nil {
			return err
		}
	}
	return nil
}

func inputs(args []string, in io.Reader) iter.Seq2[string, error] {
	return func(yield func(string, error) bool) {
		if len(args) > 0 {
			for _, s := range args {
				if !yield(s, nil) {
					return
				}
			}
			return
		}
		sc := bufio.NewScanner(in)
		sc.Buffer(make([]byte, 64<<10), 4<<20)
		for sc.Scan() {
			if !yield(sc.Text(), nil) {
				return
			}
		}
		if err := sc.Err(); err != nil {
			yield("", err)
		}
	}
}

// Publish a complete index without replacing an existing file.
func writeIndex(write func(io.Writer, iter.Seq2[string, error]) (int64, error), path string, docs iter.Seq2[string, error], diagnostics io.Writer) error {
	if _, err := os.Lstat(path); err == nil {
		return fmt.Errorf("index destination already exists %q", path)
	} else if !os.IsNotExist(err) {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".eos-omni-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	count, err := write(tmp, docs)
	if err == nil {
		err = tmp.Sync()
	}
	closeErr := tmp.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	if err = os.Link(tmp.Name(), path); err != nil {
		return err
	}
	fmt.Fprintf(diagnostics, "wrote %d rows to %s\n", count, path)
	return nil
}
