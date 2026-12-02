package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"sort"
	"strings"
	"syscall"
	"time"

	eosruntime "m31labs.dev/eos/runtime"
)

type repeatableStringFlag []string

func (f *repeatableStringFlag) String() string {
	return strings.Join(*f, ",")
}

func (f *repeatableStringFlag) Set(val string) error {
	trimmed := strings.TrimSpace(val)
	if trimmed != "" {
		*f = append(*f, trimmed)
	}
	return nil
}

func parseServeModelSpec(spec, modelsDir string) (string, string, error) {
	alias := ""
	ref := spec
	if idx := strings.IndexByte(spec, '='); idx > 0 {
		alias = strings.TrimSpace(spec[:idx])
		ref = strings.TrimSpace(spec[idx+1:])
	}
	path, err := eosruntime.ResolveModelPath(ref, modelsDir)
	if err != nil {
		return "", "", err
	}
	if alias == "" {
		if !strings.ContainsRune(ref, os.PathSeparator) && !strings.HasSuffix(strings.ToLower(ref), ".mll") {
			alias = ref
		} else {
			alias = strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
		}
	}
	return alias, path, nil
}

func runServe(args []string) error {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	var modelSpecs repeatableStringFlag
	var lmSpecs repeatableStringFlag
	fs.Var(&modelSpecs, "model", "embedder model spec: <alias|path.mll> or <name=alias|path.mll> (repeatable)")
	fs.Var(&lmSpecs, "lm", "causal LM spec: <alias|path.mll> or <name=alias|path.mll> (repeatable)")
	modelsDir := fs.String("models-dir", "", "optional directory of .mll models to auto-load when --model and --lm are omitted")
	defaultModel := fs.String("default-model", "", "default model alias when request omits model")
	listenAddr := fs.String("listen", "127.0.0.1:8080", "TCP HTTP listen address (empty to disable TCP when --unix is set)")
	unixSock := fs.String("unix", "", "optional Unix domain socket path")
	batchSize := fs.Int("batch-size", 64, "maximum microbatch size per forward pass")
	maxBatchWait := fs.Duration("max-batch-wait", 0, "optional coalescing wait window after an idle arrival before dispatching")
	maxLength := fs.Int("max-length", 0, "optional max sequence length override")
	needleIndexPath := fs.String("needle-index", "", "optional needle.idx path to enable POST /v1/delegate and GET /v1/needles")
	hostOnly := fs.Bool("host-only", false, "force CPU host execution")
	warmup := fs.Bool("warmup", true, "warm up models before accepting HTTP requests")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("usage: eos serve [--model alias|name=path.mll]... [--lm alias|name=path.mll]... [--models-dir dir] [--default-model alias] [--listen 127.0.0.1:8080] [--unix /tmp/eos.sock]")
	}
	if strings.TrimSpace(*listenAddr) == "" && strings.TrimSpace(*unixSock) == "" {
		return fmt.Errorf("at least one of --listen or --unix must be non-empty")
	}

	dir := *modelsDir
	if dir == "" {
		dir = eosruntime.DefaultModelsDir()
	}

	ctx := context.Background()
	resolvedModels := map[string]string{}
	resolvedLMs := map[string]string{}
	if len(modelSpecs) == 0 && len(lmSpecs) == 0 {
		installed, err := eosruntime.ListInstalledModels(ctx, dir)
		if err != nil {
			return err
		}
		if len(installed) == 0 {
			return fmt.Errorf("no --model or --lm specified and no installed models found in %s (run `eos pull arctic-xs-q8` first)", dir)
		}
		for _, m := range installed {
			if m.Kind == eosruntime.ModelKindPretrainedLM {
				resolvedLMs[m.Alias] = m.Path
			} else {
				resolvedModels[m.Alias] = m.Path
			}
		}
	} else {
		for _, spec := range modelSpecs {
			alias, path, err := parseServeModelSpec(spec, dir)
			if err != nil {
				return err
			}
			resolvedModels[alias] = path
		}
		for _, spec := range lmSpecs {
			alias, path, err := parseServeModelSpec(spec, dir)
			if err != nil {
				return err
			}
			if _, dup := resolvedModels[alias]; dup {
				return fmt.Errorf("duplicate model alias %q across --model and --lm", alias)
			}
			resolvedLMs[alias] = path
		}
	}

	opened := make(map[string]eosruntime.Embedder, len(resolvedModels))
	openedLMs := make(map[string]*eosruntime.PretrainedLMPackage, len(resolvedLMs))
	closeOpened := func() {
		for _, emb := range opened {
			_ = emb.Close()
		}
		for _, pkg := range openedLMs {
			if pkg != nil && pkg.Model != nil {
				pkg.Model.Close()
			}
		}
	}
	openOpts := []eosruntime.OpenEmbedderOption{
		eosruntime.WithMaxLength(*maxLength),
		eosruntime.WithBatchSize(*batchSize),
	}
	if *hostOnly {
		openOpts = append(openOpts, eosruntime.WithHostOnly())
	}
	for alias, path := range resolvedModels {
		emb, err := eosruntime.OpenEmbedder(ctx, path, openOpts...)
		if err != nil {
			closeOpened()
			return fmt.Errorf("open model %q (%s): %w", alias, path, err)
		}
		opened[alias] = emb
	}
	for alias, path := range resolvedLMs {
		pkg, err := eosruntime.LoadPretrainedLMPackage(path)
		if err != nil {
			closeOpened()
			return fmt.Errorf("open lm %q (%s): %w", alias, path, err)
		}
		if !*hostOnly {
			_ = pkg.Model.TryEnableCUDA()
		}
		openedLMs[alias] = pkg
	}

	var delegateEng *eosruntime.DelegateEngine
	if idxPath := strings.TrimSpace(*needleIndexPath); idxPath != "" {
		reg, err := eosruntime.LoadNeedleIndex(idxPath)
		if err != nil {
			closeOpened()
			return fmt.Errorf("load needle index %q: %w", idxPath, err)
		}
		var basePkg *eosruntime.PretrainedLMPackage
		if *defaultModel != "" {
			if p, ok := openedLMs[*defaultModel]; ok {
				basePkg = p
			}
		}
		if basePkg == nil && len(openedLMs) > 0 {
			aliases := make([]string, 0, len(openedLMs))
			for a := range openedLMs {
				aliases = append(aliases, a)
			}
			sort.Strings(aliases)
			basePkg = openedLMs[aliases[0]]
		}
		if basePkg == nil {
			closeOpened()
			return fmt.Errorf("--needle-index requires at least one --lm model to run surgical delegation")
		}
		var routeEmb eosruntime.Embedder
		if *defaultModel != "" {
			if emb, ok := opened[*defaultModel]; ok {
				routeEmb = emb
			}
		}
		if routeEmb == nil && len(opened) > 0 {
			aliases := make([]string, 0, len(opened))
			for a := range opened {
				aliases = append(aliases, a)
			}
			sort.Strings(aliases)
			routeEmb = opened[aliases[0]]
		}
		delegateEng, err = eosruntime.NewDelegateEngine(eosruntime.DelegateEngineConfig{
			Model:     basePkg.Model,
			Tokenizer: basePkg.Tokenizer,
			Registry:  reg,
			Embedder:  routeEmb,
			UseCUDA:   !*hostOnly,
		})
		if err != nil {
			closeOpened()
			return fmt.Errorf("init delegate engine: %w", err)
		}
		defer delegateEng.Close()
	}

	embedSrv, err := eosruntime.NewEmbedServer(ctx, eosruntime.EmbedServerConfig{
		Models:       opened,
		LMs:          openedLMs,
		Delegate:     delegateEng,
		DefaultModel: *defaultModel,
		MaxBatchSize: *batchSize,
		MaxBatchWait: *maxBatchWait,
		Warmup:       *warmup,
	})
	if err != nil {
		closeOpened()
		return err
	}
	defer embedSrv.Close()

	modelAliases := make([]string, 0, len(opened))
	for alias := range opened {
		modelAliases = append(modelAliases, alias)
	}
	sort.Strings(modelAliases)
	lmSummary := make([]string, 0, len(openedLMs))
	for alias, pkg := range openedLMs {
		lmSummary = append(lmSummary, fmt.Sprintf("%s(%s)", alias, pkg.Model.BackendName()))
	}
	sort.Strings(lmSummary)

	httpSrv := &http.Server{
		Handler:           embedSrv.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
	}

	var listeners []net.Listener
	if addr := strings.TrimSpace(*listenAddr); addr != "" {
		ln, err := net.Listen("tcp", addr)
		if err != nil {
			return fmt.Errorf("listen %s: %w", addr, err)
		}
		listeners = append(listeners, ln)
		fmt.Fprintf(os.Stderr, "eos serve HTTP listening on http://%s (models=%d %v lms=%d %v default=%s)\n",
			ln.Addr().String(), len(opened), modelAliases, len(openedLMs), lmSummary, *defaultModel)
	}
	if sock := strings.TrimSpace(*unixSock); sock != "" {
		_ = os.Remove(sock)
		if err := os.MkdirAll(filepath.Dir(sock), 0o755); err != nil {
			return fmt.Errorf("unix socket dir: %w", err)
		}
		ln, err := net.Listen("unix", sock)
		if err != nil {
			return fmt.Errorf("listen unix %s: %w", sock, err)
		}
		defer os.Remove(sock)
		listeners = append(listeners, ln)
		fmt.Fprintf(os.Stderr, "eos serve unix listening on %s\n", sock)
	}

	errCh := make(chan error, len(listeners))
	for _, ln := range listeners {
		l := ln
		go func() {
			if err := httpSrv.Serve(l); err != nil && !errors.Is(err, http.ErrServerClosed) {
				errCh <- err
			} else {
				errCh <- nil
			}
		}()
	}

	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	select {
	case <-sigCh:
		fmt.Fprintln(os.Stderr, "eos serve shutting down...")
	case serveErr := <-errCh:
		if serveErr != nil {
			return serveErr
		}
	}

	shutCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	return httpSrv.Shutdown(shutCtx)
}
