package main

import (
	"context"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"strings"

	eosruntime "m31labs.dev/eos/runtime"
)

func run(args []string) error {
	fs := flag.NewFlagSet("eos-serve", flag.ContinueOnError)
	listen := fs.String("listen", "127.0.0.1:8080", "TCP listen address")
	unix := fs.String("unix", "", "Unix socket path")
	model := fs.String("model", "", "embedder model alias or path")
	lm := fs.String("lm", "", "causal LM alias or path")
	upstream := fs.String("lm-upstream", "", "upstream alias=http://127.0.0.1:port")
	defaultModel := fs.String("default-model", "", "default model alias")
	modelsDir := fs.String("models-dir", "", "model directory")
	bundle := fs.String("bundle", "", "consumer bundle directory")
	batch := fs.Int("batch-size", 64, "maximum microbatch size")
	hostOnly := fs.Bool("host-only", false, "force CPU host execution")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("usage: eos-serve [--listen address] [--unix path] [--model alias|path] [--lm alias|path] [--lm-upstream alias=url] [--default-model alias] [--models-dir dir] [--bundle dir] [--batch-size n] [--host-only]")
	}
	if strings.TrimSpace(*listen) == "" && strings.TrimSpace(*unix) == "" {
		return fmt.Errorf("at least one of --listen or --unix must be non-empty")
	}
	if *batch < 1 {
		return fmt.Errorf("--batch-size must be positive")
	}
	if *model != "" || *lm != "" || *bundle != "" {
		return fmt.Errorf("local model loading is unavailable in eos-serve; use eos serve")
	}
	if strings.TrimSpace(*upstream) == "" {
		return fmt.Errorf("--lm-upstream is required")
	}
	alias, address, ok := strings.Cut(*upstream, "=")
	if !ok || strings.TrimSpace(alias) == "" || strings.TrimSpace(address) == "" {
		return fmt.Errorf("--lm-upstream must be alias=http://127.0.0.1:port")
	}
	if *defaultModel != "" && *defaultModel != alias {
		return fmt.Errorf("--default-model must match configured model %q", alias)
	}
	_ = modelsDir
	_ = hostOnly
	srv, err := eosruntime.NewEmbedServer(context.Background(), eosruntime.EmbedServerConfig{UpstreamLMs: map[string]string{alias: address}, DefaultModel: *defaultModel, MaxBatchSize: *batch})
	if err != nil {
		return err
	}
	defer srv.Close()
	handler := srv.Handler()
	if *listen != "" {
		go func() { _ = http.ListenAndServe(*listen, handler) }()
	}
	if *unix != "" {
		_ = os.Remove(*unix)
		ln, err := net.Listen("unix", *unix)
		if err != nil {
			return err
		}
		defer ln.Close()
		defer os.Remove(*unix)
		return http.Serve(ln, handler)
	}
	return http.ListenAndServe(*listen, handler)
}

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
}

var _ http.Handler
