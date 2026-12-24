package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"sync/atomic"
	"syscall"

	"m31labs.dev/eos/internal/eosserve"
	eosruntime "m31labs.dev/eos/runtime"
)

type mistralRunner interface {
	ModelID() string
	Generate(prompt string, maxTokens int, temp float64, onToken func(string)) (string, int, int, error)
	Stats() map[string]any
	Close() error
}

type serveAPI struct {
	runner mistralRunner
	requests atomic.Uint64
}

func newMistralServeMux(runner mistralRunner) http.Handler {
	a := &serveAPI{runner: runner}
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/models", a.models)
	mux.HandleFunc("/v1/stats", a.stats)
	mux.HandleFunc("/v1/completions", a.completions)
	mux.HandleFunc("/v1/chat/completions", a.chatCompletions)
	return mux
}

func (a *serveAPI) models(w http.ResponseWriter, r *http.Request) {
	if !method(w, r, http.MethodGet) { return }
	writeJSON(w, http.StatusOK, map[string]any{"object":"list", "data": []any{map[string]any{"id":a.runner.ModelID(), "object":"model", "owned_by":"eos"}}})
}
func (a *serveAPI) stats(w http.ResponseWriter, r *http.Request) {
	if !method(w, r, http.MethodGet) { return }
	stats := map[string]any{}
	for k,v := range a.runner.Stats() { stats[k] = v }
	stats["requests"] = a.requests.Load()
	writeJSON(w,http.StatusOK,stats)
}
func (a *serveAPI) completions(w http.ResponseWriter, r *http.Request) { a.complete(w,r,false) }
func (a *serveAPI) chatCompletions(w http.ResponseWriter, r *http.Request) { a.complete(w,r,true) }
func (a *serveAPI) complete(w http.ResponseWriter,r *http.Request,chat bool) {
	if !method(w,r,http.MethodPost) { return }
	var req struct { Model string `json:"model"`; Prompt any `json:"prompt"`; Messages []struct {Role string `json:"role"`; Content string `json:"content"`} `json:"messages"`; MaxTokens int `json:"max_tokens"`; Temperature float64 `json:"temperature"`; Stream bool `json:"stream"` }
	dec:=json.NewDecoder(io.LimitReader(r.Body,4<<20)); if err:=dec.Decode(&req); err!=nil { apiError(w,400,"invalid JSON request"); return }
	var prompt string
	if chat { for _,m:=range req.Messages { prompt += m.Role+": "+m.Content+"\n" } } else { switch p:=req.Prompt.(type) {case string: prompt=p; case []any: for _,v:=range p { if s,ok:=v.(string); ok {prompt+=s} }; default: } }
	if strings.TrimSpace(prompt)=="" { apiError(w,400,"prompt must not be empty"); return }
	if req.MaxTokens<=0 { req.MaxTokens=16 }
	a.requests.Add(1)
	if req.Stream {
		w.Header().Set("Content-Type","text/event-stream"); w.Header().Set("Cache-Control","no-cache"); w.WriteHeader(200)
		flusher,_:=w.(http.Flusher)
		var generated string
		_,_,_,err:=a.runner.Generate(prompt,req.MaxTokens,req.Temperature,func(t string){ generated+=t; obj:=map[string]any{"choices":[]any{map[string]any{"text":t,"delta":map[string]string{"content":t},"index":0,"finish_reason":nil}}}; b,_:=json.Marshal(obj); fmt.Fprintf(w,"data: %s\n\n",b); if flusher!=nil {flusher.Flush()} })
		if err!=nil { return }; fmt.Fprint(w,"data: [DONE]\n\n"); if flusher!=nil {flusher.Flush()}; return
	}
	text,_,_,err:=a.runner.Generate(prompt,req.MaxTokens,req.Temperature,nil); if err!=nil { apiError(w,500,err.Error()); return }
	if chat { writeJSON(w,200,map[string]any{"id":"chatcmpl-eos","object":"chat.completion","model":a.runner.ModelID(),"choices":[]any{map[string]any{"index":0,"message":map[string]string{"role":"assistant","content":text},"finish_reason":"stop"}}}) } else { writeJSON(w,200,map[string]any{"id":"cmpl-eos","object":"text_completion","model":a.runner.ModelID(),"choices":[]any{map[string]any{"index":0,"text":text,"finish_reason":"stop"}}}) }
}
func method(w http.ResponseWriter,r *http.Request,want string) bool { if r.Method!=want { w.Header().Set("Allow",want); apiError(w,405,"method not allowed"); return false }; return true }
func writeJSON(w http.ResponseWriter,status int,v any) { w.Header().Set("Content-Type","application/json"); w.WriteHeader(status); _=json.NewEncoder(w).Encode(v) }
func apiError(w http.ResponseWriter,status int,msg string) { writeJSON(w,status,map[string]any{"error":map[string]string{"message":msg,"type":"invalid_request_error"}}) }

func cmdServe(args []string) error {
	fs:=flag.NewFlagSet("serve",flag.ContinueOnError)
	model:=fs.String("model","","local checkpoint directory")
	addr:=fs.String("addr","127.0.0.1:8080","HTTP listen address")
	backend:=fs.String("backend","cpu","backend: cpu, cuda, or metal")
	expert:=fs.Uint64("expert-cache-mib",0,"expert cache budget in MiB")
	dense:=fs.Uint64("dense-cache-mib",8192,"dense cache budget in MiB")
	maxCtx:=fs.Uint64("context",4096,"context token limit")
	if err:=fs.Parse(args); err!=nil { return err }
	if fs.NArg()!=0 { return fmt.Errorf("unexpected positional arguments") }
	if *addr=="" { return fmt.Errorf("-addr must not be empty") }
	if *backend!="cpu" && *backend!="cuda" && *backend!="metal" { return fmt.Errorf("invalid backend %q",*backend) }
	if *maxCtx==0 { return fmt.Errorf("-context must be positive") }
	if *expert > ^uint64(0)>>20 || *dense > ^uint64(0)>>20 { return fmt.Errorf("cache budget overflow") }
	if *model=="" { return errors.New("provide -model with a local checkpoint") }
	info, err := eosruntime.DetectCheckpoint(*model)
	if err != nil {
		return err
	}
	opts := eosserve.ServeOptions{
		ListenAddr: *addr,
		Backend:    *backend,
		MaxCtx:     int(*maxCtx),
	}
	hw := eosserve.DetectHardware(0)
	plan := eosserve.PlanConsumerServing(info, hw, opts)
	plan.Backend = *backend
	eng, err := eosserve.OpenMistralEngine(*model, "", plan)
	if err != nil {
		return err
	}
	defer eng.Close()
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	return eosserve.Serve(ctx, *addr, eng, os.Stderr)
}

func serveWithSignals(s *http.Server) error {
	ch:=make(chan os.Signal,1); signal.Notify(ch,os.Interrupt,syscall.SIGTERM); defer signal.Stop(ch)
	go func(){ <-ch; _=s.Shutdown(nil) }()
	return s.ListenAndServe()
}
