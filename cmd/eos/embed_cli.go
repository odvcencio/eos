package main

import (
	"bufio"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	eosruntime "m31labs.dev/eos/runtime"
)

func runEmbed(args []string) error {
	fs := flag.NewFlagSet("embed", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	modelRef := fs.String("model", "", "model alias (in ~/.eos/models) or path to .mll")
	modelsDir := fs.String("models-dir", "", "local models directory override")
	head := fs.String("projection-head", "", "sealed .mll projection head bound to the model (sets output dimension)")
	var loraPaths csvStringFlag
	fs.Var(&loraPaths, "lora", "optional .needle LoRA adapter path for decoder embedders (repeatable or comma-separated)")
	role := fs.String("role", "", "embedding role (raw|query|document; default query for single text or document for batch/stdin)")
	dim := fs.Int("dim", 0, "optional Matryoshka output prefix dimension")
	maxLength := fs.Int("max-length", 0, "optional max sequence length override")
	batchSize := fs.Int("batch-size", 64, "embedding batch size")
	hostOnly := fs.Bool("host-only", false, "force CPU host execution instead of GPU auto-acceleration")
	readStdin := fs.Bool("stdin", false, "read one input text per line from stdin")
	readJSONL := fs.Bool("jsonl", false, "read JSONL records with {\"id\":...,\"text\":...} from stdin and write {\"id\":...,\"embedding\":...}")
	jsonOut := fs.Bool("json", false, "write embeddings and metadata as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*modelRef) == "" {
		return fmt.Errorf("usage: eos embed --model <alias|path.mll> [--role raw|query|document] [--dim N] [--stdin|--jsonl] [--json] [text...]")
	}
	if *readStdin && *readJSONL {
		return fmt.Errorf("--stdin and --jsonl are mutually exclusive")
	}

	resolvedPath, err := eosruntime.ResolveModelPath(*modelRef, *modelsDir)
	if err != nil {
		return err
	}
	opts := []eosruntime.OpenEmbedderOption{
		eosruntime.WithProjectionHead(*head),
		eosruntime.WithOutputDim(*dim),
		eosruntime.WithMaxLength(*maxLength),
		eosruntime.WithBatchSize(*batchSize),
	}
	if *hostOnly {
		opts = append(opts, eosruntime.WithHostOnly())
	}
	if len(loraPaths) > 0 {
		opts = append(opts, eosruntime.WithLoRAAdapters(loraPaths...))
	}
	ctx := context.Background()
	emb, err := eosruntime.OpenEmbedder(ctx, resolvedPath, opts...)
	if err != nil {
		return err
	}
	defer emb.Close()

	id := emb.Identity()

	if *readJSONL {
		normRole := strings.TrimSpace(*role)
		if normRole == "" {
			normRole = eosruntime.EmbeddingRoleRaw
		}
		type jsonlIn struct {
			ID    string `json:"id"`
			Text  string `json:"text"`
			Title string `json:"title,omitempty"`
		}
		var rows []jsonlIn
		scanner := bufio.NewScanner(os.Stdin)
		scanner.Buffer(make([]byte, 0, 64*1024), 16*1024*1024)
		for scanner.Scan() {
			line := strings.TrimSpace(scanner.Text())
			if line == "" {
				continue
			}
			var r jsonlIn
			if err := json.Unmarshal([]byte(line), &r); err != nil {
				return fmt.Errorf("parse JSONL input: %w", err)
			}
			if r.Title != "" && r.Text != "" {
				r.Text = r.Title + " " + r.Text
			} else if r.Title != "" {
				r.Text = r.Title
			}
			rows = append(rows, r)
		}
		if err := scanner.Err(); err != nil && err != io.EOF {
			return err
		}
		texts := make([]string, len(rows))
		for i := range rows {
			texts[i] = rows[i].Text
		}
		vecs, err := emb.EmbedBatch(ctx, normRole, texts)
		if err != nil {
			return err
		}
		bw := bufio.NewWriter(os.Stdout)
		for i, r := range rows {
			rec := map[string]any{
				"id":                 r.ID,
				"embedding":          vecs[i],
				"dim":                len(vecs[i]),
				"embedding_space_id": id.EmbeddingSpaceID,
			}
			if id.ProjectionSHA256 != "" {
				rec["projection_sha256"] = id.ProjectionSHA256
			}
			lineBytes, err := json.Marshal(rec)
			if err != nil {
				return err
			}
			_, _ = bw.Write(lineBytes)
			_ = bw.WriteByte('\n')
		}
		return bw.Flush()
	}

	var texts []string
	if *readStdin {
		scanner := bufio.NewScanner(os.Stdin)
		scanner.Buffer(make([]byte, 0, 64*1024), 16*1024*1024)
		for scanner.Scan() {
			line := strings.TrimSpace(scanner.Text())
			if line != "" {
				texts = append(texts, line)
			}
		}
		if err := scanner.Err(); err != nil {
			return err
		}
		if len(texts) == 0 {
			return fmt.Errorf("no non-empty input lines provided on stdin")
		}
	} else {
		if fs.NArg() == 0 {
			return fmt.Errorf("provide input text arguments or use --stdin / --jsonl")
		}
		if fs.NArg() == 1 {
			texts = []string{fs.Arg(0)}
		} else {
			texts = fs.Args()
		}
	}

	effectiveRole := strings.TrimSpace(*role)
	if effectiveRole == "" {
		effectiveRole = eosruntime.EmbeddingRoleRaw
	}

	start := time.Now()
	vecs, err := emb.EmbedBatch(ctx, effectiveRole, texts)
	if err != nil {
		return err
	}
	elapsedMS := float64(time.Since(start).Microseconds()) / 1000.0
	rtInfo := eosruntime.EmbedderRuntimeInfo{ActiveBackend: "cpu_host"}
	if prov, ok := emb.(eosruntime.EmbedderRuntimeInfoProvider); ok {
		rtInfo = prov.RuntimeInfo()
	}

	if *jsonOut {
		payload := map[string]any{
			"schema":             "eos.embed.v1",
			"model":              *modelRef,
			"path":               resolvedPath,
			"kind":               id.Kind,
			"model_name":         id.ModelName,
			"role":               effectiveRole,
			"dim":                id.Dim,
			"embedding_space_id": id.EmbeddingSpaceID,
			"active_backend":     rtInfo.ActiveBackend,
			"execution_mode":     rtInfo.ExecutionMode,
			"elapsed_ms":         elapsedMS,
			"embeddings":         vecs,
		}
		if id.ProjectionSHA256 != "" {
			payload["projection_sha256"] = id.ProjectionSHA256
		}
		if rtInfo.BERTMemory != nil {
			payload["bert_memory"] = rtInfo.BERTMemory
		}
		if len(vecs) == 1 {
			payload["embedding"] = vecs[0]
		}
		return writeJSON(os.Stdout, payload)
	}

	fmt.Printf("model=%s kind=%s backend=%s dim=%d count=%d elapsed=%.2fms space=%s\n",
		*modelRef, id.Kind, rtInfo.ActiveBackend, id.Dim, len(vecs), elapsedMS, id.EmbeddingSpaceID[:16])
	for i, vec := range vecs {
		fmt.Printf("[%d] norm=%.6f sample=%s\n", i, embeddingNorm([][]float32{vec}), embeddingSample([][]float32{vec}, 6))
	}
	return nil
}
