package main

import (
	"errors"
	"flag"
	"net/http/httptest"
	"strings"
	"testing"
)

type testRunner struct{}
func (testRunner) ModelID() string { return "test-model" }
func (testRunner) Generate(prompt string, n int, temp float64, cb func(string)) (string,int,int,error) { if cb!=nil { cb("hello") }; return "hello",1,1,nil }
func (testRunner) Stats() map[string]any { return map[string]any{"tokens":3} }
func (testRunner) Close() error { return nil }

func request(t *testing.T, method,path,body string) *httptest.ResponseRecorder {
	t.Helper(); w:=httptest.NewRecorder(); r:=httptest.NewRequest(method,path,strings.NewReader(body)); newMistralServeMux(testRunner{}).ServeHTTP(w,r); return w
}
func TestMistralServeModelsStats(t *testing.T) {
	if w:=request(t,"GET","/v1/models",""); w.Code!=200 || !strings.Contains(w.Body.String(),"test-model") { t.Fatalf("models: %d %s",w.Code,w.Body.String()) }
	if w:=request(t,"GET","/v1/stats",""); w.Code!=200 || !strings.Contains(w.Body.String(),`"tokens":3`) || !strings.Contains(w.Body.String(),`"requests":0`) { t.Fatalf("stats: %d %s",w.Code,w.Body.String()) }
}
func TestMistralServeCompletions(t *testing.T) {
	for _,tc:=range []struct{body,contains string}{{`{"prompt":"hi"}`,`"text":"hello"`},{`{"prompt":"hi","stream":true}`,"data: [DONE]"}} { w:=request(t,"POST","/v1/completions",tc.body); if w.Code!=200 || !strings.Contains(w.Body.String(),tc.contains) {t.Fatalf("completion: %d %s",w.Code,w.Body.String())} }
}
func TestMistralServeChat(t *testing.T) {
	for _,tc:=range []struct{body,contains string}{{`{"messages":[{"role":"user","content":"hi"}]}`,`"content":"hello"`},{`{"messages":[{"role":"user","content":"hi"}],"stream":true}`,"data: [DONE]"}} { w:=request(t,"POST","/v1/chat/completions",tc.body); if w.Code!=200 || !strings.Contains(w.Body.String(),tc.contains) {t.Fatalf("chat: %d %s",w.Code,w.Body.String())} }
}
func TestMistralServeErrors(t *testing.T) {
	for _,tc:=range []struct{method,path,body string; code int}{{"POST","/v1/models","",405},{"POST","/v1/completions","{",400},{"POST","/v1/completions",`{"prompt":" "}`,400},{"GET","/v1/completions","",405}} {w:=request(t,tc.method,tc.path,tc.body); if w.Code!=tc.code || !strings.Contains(w.Body.String(),`"error"`) {t.Fatalf("error: %d %s",w.Code,w.Body.String())} }
}
func TestMistralServeFlagValidation(t *testing.T) {
	cases:=[][]string{{"--unknown"},{"--backend","invalid"},{"--context","0"},{"--model","x"}}
	for _,args:=range cases {if err:=cmdServe(args); err==nil {t.Errorf("cmdServe(%v) expected error",args)}}
	if err:=cmdServe([]string{"--help"}); !errors.Is(err, flag.ErrHelp) { t.Fatalf("help error = %v",err) }
}
