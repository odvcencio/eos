package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"
)

func run(args []string) error {
	fs := flag.NewFlagSet("eos-serve", flag.ContinueOnError)
	listen := fs.String("listen", "127.0.0.1:8080", "TCP listen address")
	unix := fs.String("unix", "", "Unix socket path")
	model := fs.String("model", "", "embedder model alias or path")
	lm := fs.String("lm", "", "causal LM alias or path")
	upstream := fs.String("lm-upstream", "", "upstream alias=http://127.0.0.1:port")
	defaultModel := fs.String("default-model", "", "default model alias")
	bundle := fs.String("bundle", "", "consumer bundle directory")
	batch := fs.Int("batch-size", 64, "maximum microbatch size")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("usage: eos-serve [--listen address] [--unix path] [--lm-upstream alias=url] [--default-model alias] [--batch-size n]")
	}
	if strings.TrimSpace(*listen) == "" && strings.TrimSpace(*unix) == "" {
		return fmt.Errorf("at least one of --listen or --unix must be non-empty")
	}
	if *batch <= 0 {
		return fmt.Errorf("--batch-size must be positive")
	}
	if *model != "" || *lm != "" || *bundle != "" {
		return fmt.Errorf("local model loading is unavailable in eos-serve; use eos serve")
	}
	alias, address, err := parseUpstream(*upstream)
	if err != nil {
		return err
	}
	if *defaultModel != "" && *defaultModel != alias {
		return fmt.Errorf("--default-model must match configured model %q", alias)
	}
	handler := newProxyHandler(alias, address, *batch)
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	type endpoint struct {
		ln     net.Listener
		server *http.Server
	}
	var servers []endpoint
	if *listen != "" {
		ln, e := net.Listen("tcp", *listen)
		if e != nil {
			return e
		}
		servers = append(servers, endpoint{ln, &http.Server{Handler: handler}})
	}
	if *unix != "" {
		_ = os.Remove(*unix)
		ln, e := net.Listen("unix", *unix)
		if e != nil {
			for _, s := range servers {
				s.ln.Close()
			}
			return e
		}
		servers = append(servers, endpoint{ln, &http.Server{Handler: handler}})
		defer os.Remove(*unix)
	}
	errs := make(chan error, len(servers))
	for _, s := range servers {
		go func(s endpoint) {
			e := s.server.Serve(s.ln)
			if e == http.ErrServerClosed {
				e = nil
			}
			errs <- e
		}(s)
	}
	select {
	case <-ctx.Done():
	case err := <-errs:
		if err != nil {
			stop()
		}
		for _, s := range servers {
			_ = s.server.Close()
		}
		return err
	}
	shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	var result error
	for _, s := range servers {
		if e := s.server.Shutdown(shutdownCtx); e != nil && result == nil {
			result = e
		}
	}
	return result
}

func parseUpstream(value string) (string, *url.URL, error) {
	alias, raw, ok := strings.Cut(value, "=")
	if !ok || strings.TrimSpace(alias) == "" || strings.TrimSpace(raw) == "" {
		return "", nil, fmt.Errorf("--lm-upstream must be alias=http://127.0.0.1:port")
	}
	target, err := url.Parse(raw)
	if err != nil || (target.Scheme != "http" && target.Scheme != "https") || target.Host == "" {
		return "", nil, fmt.Errorf("--lm-upstream must be alias=http://127.0.0.1:port")
	}
	return alias, target, nil
}

func newProxyHandler(alias string, target *url.URL, batch int) http.Handler {
	proxy := httputil.NewSingleHostReverseProxy(target)
	proxy.FlushInterval = -1
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/healthz":
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{"status": "ok", "models": []string{alias}})
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{"object": "list", "data": []map[string]any{{"id": alias, "object": "model", "owned_by": "eos"}}})
		case "/v1/completions", "/v1/chat/completions", "/v1/embeddings", "/api/embed":
			r.Header.Set("X-Eos-Max-Batch-Size", fmt.Sprint(batch))
			proxy.ServeHTTP(w, r)
		default:
			http.NotFound(w, r)
		}
	})
}

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
}
