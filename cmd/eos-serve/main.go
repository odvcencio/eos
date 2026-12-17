package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/signal"
	"sort"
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
	upstreams := upstreamFlags{}
	fs.Var(&upstreams, "lm-upstream", "upstream alias=http://127.0.0.1:port (repeatable)")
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
	configured := make(map[string]*httputil.ReverseProxy)
	for _, value := range upstreams {
		alias, address, err := parseUpstream(value)
		if err != nil {
			return err
		}
		if _, exists := configured[alias]; exists {
			return fmt.Errorf("duplicate --lm-upstream alias %q", alias)
		}
		proxy := httputil.NewSingleHostReverseProxy(address)
		proxy.FlushInterval = -1
		configured[alias] = proxy
	}
	if *defaultModel != "" {
		if _, ok := configured[*defaultModel]; !ok {
			return fmt.Errorf("--default-model must match a configured model")
		}
	}
	handler := newMultiProxyHandler(configured, *defaultModel, *batch)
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
		servers = append(servers, endpoint{ln, &http.Server{Handler: handler, ReadHeaderTimeout: 10 * time.Second, IdleTimeout: 120 * time.Second}})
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
		servers = append(servers, endpoint{ln, &http.Server{Handler: handler, ReadHeaderTimeout: 10 * time.Second, IdleTimeout: 120 * time.Second}})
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

type upstreamFlags []string

func (u *upstreamFlags) String() string         { return strings.Join(*u, ",") }
func (u *upstreamFlags) Set(value string) error { *u = append(*u, value); return nil }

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
	return newMultiProxyHandler(map[string]*httputil.ReverseProxy{alias: proxy}, "", batch)
}

func newMultiProxyHandler(proxies map[string]*httputil.ReverseProxy, defaultModel string, batch int) http.Handler {
	aliases := make([]string, 0, len(proxies))
	for alias := range proxies {
		aliases = append(aliases, alias)
	}
	sort.Strings(aliases)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/healthz":
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{"status": "ok", "models": aliases})
		case "/v1/models":
			data := make([]map[string]any, 0, len(aliases))
			for _, alias := range aliases {
				data = append(data, map[string]any{"id": alias, "object": "model", "owned_by": "eos"})
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{"object": "list", "data": data})
		case "/v1/completions", "/v1/chat/completions", "/v1/embeddings", "/api/embed":
			body, err := io.ReadAll(io.LimitReader(r.Body, (32<<20)+1))
			if err != nil || len(body) > 32<<20 {
				http.Error(w, `{"error":{"message":"request body too large","type":"invalid_request_error"}}`, http.StatusRequestEntityTooLarge)
				return
			}
			r.Body = io.NopCloser(bytes.NewReader(body))
			r.ContentLength = int64(len(body))
			var request struct {
				Model string `json:"model"`
			}
			_ = json.Unmarshal(body, &request)
			alias := request.Model
			if alias == "" {
				alias = defaultModel
			}
			if alias == "" && len(aliases) == 1 {
				alias = aliases[0]
			}
			proxy := proxies[alias]
			if proxy == nil {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusNotFound)
				_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]string{"message": "unknown model", "type": "invalid_request_error"}})
				return
			}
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
