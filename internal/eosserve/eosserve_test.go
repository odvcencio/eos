package eosserve

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	eosruntime "m31labs.dev/eos/runtime"
)

func TestPlanConsumerServing(t *testing.T) {
	// Apple Silicon 48 GB unified memory + Glimmer + companion DFlash-2
	glInfo := eosruntime.CheckpointInfo{
		Kind:               eosruntime.CheckpointMuseGlimmer,
		WeightBytes:        16 * giB,
		CompanionDFlashDir: "/models/glimmer-dflash2",
	}
	mbp := HardwareProfile{OS: "darwin", Arch: "arm64", TotalRAMBytes: 48 * giB, UnifiedMemory: true, PreferredBackend: "metal"}
	p := PlanConsumerServing(glInfo, mbp, ServeOptions{})
	if p.Backend != "metal" || p.ResidencyMode != "resident" || p.KVBits != 4 || p.PrefillBatch != 128 || p.MaxCtx != 131072 || p.Speculative != "dflash" || p.DFlashMode != "gpu" || p.DFlashDir != "/models/glimmer-dflash2" || p.PrefixCacheMiB != 1024 {
		t.Fatalf("unexpected MBP Glimmer plan: %+v", p)
	}

	// Apple Silicon 48 GB + Cascade-3 (default speculative=off due to 128-expert MoE fanout)
	nhInfo := eosruntime.CheckpointInfo{Kind: eosruntime.CheckpointNemotronH, WeightBytes: 17 * giB, QuantMode: "affine"}
	p = PlanConsumerServing(nhInfo, mbp, ServeOptions{})
	if p.Backend != "metal" || p.ResidencyMode != "resident" || p.ExpertQuant != "mlx4" || p.PrefillBatch != 128 || p.MaxCtx != 32768 || p.Speculative != "off" {
		t.Fatalf("unexpected MBP NemotronH plan: %+v", p)
	}

	// Discrete 16 GB GPU + Cascade-3 -> TQ3 resident fits (~12.75 GiB <= 14.5 GiB)
	linux16 := HardwareProfile{OS: "linux", Arch: "amd64", GPUVRAMBytes: 16 * giB, PreferredBackend: "cuda"}
	p = PlanConsumerServing(nhInfo, linux16, ServeOptions{})
	if p.Backend != "cuda" || p.ResidencyMode != "resident" || p.ExpertQuant != "tq3" || p.PrefillBatch != 128 {
		t.Fatalf("unexpected 16GB NemotronH plan: %+v", p)
	}

	// Discrete 12 GB GPU + Cascade-3 -> disk-lru exact 4-bit
	linux12 := HardwareProfile{OS: "linux", Arch: "amd64", GPUVRAMBytes: 12 * giB, PreferredBackend: "cuda"}
	p = PlanConsumerServing(nhInfo, linux12, ServeOptions{})
	if p.ResidencyMode != "disk-lru" || p.ExpertQuant != "mlx4" || p.HostRAMCapGiB != 4.0 || p.PrefillBatch != 64 || p.MaxCtx != 16384 {
		t.Fatalf("unexpected 12GB NemotronH plan: %+v", p)
	}

	// Discrete 8 GB GPU + Glimmer -> async-spill + smaller prefill batch + staged DFlash
	linux8 := HardwareProfile{OS: "linux", Arch: "amd64", GPUVRAMBytes: 8 * giB, PreferredBackend: "cuda"}
	p = PlanConsumerServing(glInfo, linux8, ServeOptions{})
	if p.ResidencyMode != "async-spill" || p.PinSpillMiB != 3000 || p.PrefillBatch != 32 || p.DFlashMode != "staged" {
		t.Fatalf("unexpected 8GB Glimmer plan: %+v", p)
	}

	// Explicit overrides win
	p = PlanConsumerServing(nhInfo, linux12, ServeOptions{ExpertQuant: "tq3", KVBits: 16, MaxCtx: 65536, PrefixCacheMiB: -1, Speculative: "off"})
	if p.ExpertQuant != "tq3" || p.KVBits != 16 || p.MaxCtx != 65536 || p.PrefixCacheMiB != 0 || p.Speculative != "off" {
		t.Fatalf("overrides did not win: %+v", p)
	}
}

func TestPromptLookupDraft(t *testing.T) {
	hist := []int{10, 20, 30, 40, 50, 60, 70, 99, 20, 30, 40}
	got := PromptLookupDraft(hist, 3)
	want := []int{50, 60, 70}
	if len(got) != len(want) {
		t.Fatalf("got %v want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("got %v want %v", got, want)
		}
	}
	// Prefers newest match
	hist2 := []int{1, 2, 3, 100, 1, 2, 3, 200, 1, 2, 3}
	got2 := PromptLookupDraft(hist2, 1)
	if len(got2) != 1 || got2[0] != 200 {
		t.Fatalf("expected newest tie 200, got %v", got2)
	}
	// No match returns nil
	if d := PromptLookupDraft([]int{1, 2, 3, 4, 5}, 4); d != nil {
		t.Fatalf("expected nil, got %v", d)
	}
}

func TestPrefixCacheLRUAndLongestMatch(t *testing.T) {
	c := NewPrefixCache[string](200)
	c.Put([]int{1, 2, 3}, "short", 100)
	c.Put([]int{1, 2, 3, 4, 5}, "long", 100)

	n, v, ok := c.MatchLongest([]int{1, 2, 3, 4, 5, 6})
	if !ok || n != 5 || v != "long" {
		t.Fatalf("want longest match 5/long got %v/%v/%v", ok, n, v)
	}
	// Exact full match must NOT fire (needs >=1 fresh token for logits)
	n, v, ok = c.MatchLongest([]int{1, 2, 3, 4, 5})
	if !ok || n != 3 || v != "short" {
		t.Fatalf("want strict prefix 3/short got %v/%v/%v", ok, n, v)
	}
	// Trigger LRU eviction: short was just accessed, so long is LRU and evicted
	c.Put([]int{9, 9}, "new", 100)
	st := c.Stats()
	if st.Entries != 2 || st.Bytes != 200 || st.Evictions != 1 {
		t.Fatalf("unexpected stats: %+v", st)
	}
	if _, v, ok := c.MatchLongest([]int{1, 2, 3, 4, 5, 6}); !ok || v != "short" {
		t.Fatalf("expected 'long' evicted and fallback to 'short', got %v/%v", ok, v)
	}
}

func TestThinkStreamSplitter(t *testing.T) {
	sp := NewThinkStreamSplitter(true)
	chunks := []string{"plan ", "step </thi", "nk>Final ", "answer <thi", "nk>more</think> done"}
	var rAll, cAll strings.Builder
	for _, ch := range chunks {
		r, c := sp.Push(ch)
		rAll.WriteString(r)
		cAll.WriteString(c)
	}
	r, c := sp.Flush()
	rAll.WriteString(r)
	cAll.WriteString(c)
	if rAll.String() != "plan step more" {
		t.Fatalf("reasoning mismatch: %q", rAll.String())
	}
	if cAll.String() != "Final answer  done" {
		t.Fatalf("content mismatch: %q", cAll.String())
	}
}

type fakeEngine struct {
	info EngineInfo
}

func (f *fakeEngine) Info() EngineInfo { return f.info }
func (f *fakeEngine) Close() error     { return nil }
func (f *fakeEngine) Generate(_ context.Context, req GenerateRequest, onDelta func(StreamDelta)) (GenerateResult, error) {
	if onDelta != nil {
		onDelta(StreamDelta{Reasoning: "thinking"})
		onDelta(StreamDelta{Content: "hello"})
	}
	return GenerateResult{
		Reasoning:    "thinking",
		Content:      "hello",
		FinishReason: "stop",
		Stats: GenerationStats{
			PromptTokens:       5,
			PrefixCachedTokens: 3,
			GeneratedTokens:    1,
			PrefillMS:          10,
			DecodeMS:           5,
			DecodeTPS:          200,
			Backend:            "test",
		},
	}, nil
}

func TestUnifiedHTTPHandler(t *testing.T) {
	eng := &fakeEngine{info: EngineInfo{ModelID: "demo", Family: "test", Backend: "metal", Residency: "resident", MaxCtx: 4096, KVBits: 4}}
	srv := httptest.NewServer(NewHandler(eng))
	defer srv.Close()

	// /healthz
	resp, err := http.Get(srv.URL + "/healthz")
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("healthz: %v %v", resp, err)
	}
	var hz map[string]any
	_ = json.NewDecoder(resp.Body).Decode(&hz)
	resp.Body.Close()
	if hz["ok"] != true || hz["model"] != "demo" {
		t.Fatalf("bad healthz: %+v", hz)
	}

	// /v1/models
	resp, err = http.Get(srv.URL + "/v1/models")
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("models: %v %v", resp, err)
	}
	resp.Body.Close()

	// non-streaming chat completion
	body := `{"model":"demo","messages":[{"role":"user","content":"hi"}],"max_tokens":8}`
	resp, err = http.Post(srv.URL+"/v1/chat/completions", "application/json", bytes.NewBufferString(body))
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("chat: %v %v", resp, err)
	}
	var out struct {
		Choices []struct {
			Message map[string]string `json:"message"`
		} `json:"choices"`
		EOSStats GenerationStats `json:"eos_stats"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&out)
	resp.Body.Close()
	if len(out.Choices) != 1 || out.Choices[0].Message["content"] != "hello" || out.Choices[0].Message["reasoning_content"] != "thinking" || out.EOSStats.PrefixCachedTokens != 3 {
		t.Fatalf("bad chat response: %+v", out)
	}

	// streaming SSE chat completion
	sBody := `{"model":"demo","messages":[{"role":"user","content":"hi"}],"stream":true}`
	resp, err = http.Post(srv.URL+"/v1/chat/completions", "application/json", bytes.NewBufferString(sBody))
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("stream: %v %v", resp, err)
	}
	defer resp.Body.Close()
	var seenReasoning, seenContent, seenDone bool
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		line := sc.Text()
		if strings.Contains(line, `"reasoning_content":"thinking"`) {
			seenReasoning = true
		}
		if strings.Contains(line, `"content":"hello"`) {
			seenContent = true
		}
		if line == "data: [DONE]" {
			seenDone = true
		}
	}
	if !seenReasoning || !seenContent || !seenDone {
		t.Fatalf("stream missing events: reasoning=%v content=%v done=%v", seenReasoning, seenContent, seenDone)
	}
}
