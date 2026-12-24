package main

import (
	"context"
	"encoding/binary"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestResolveUnifiedServeTarget(t *testing.T) {
	dir := t.TempDir()

	// Glimmer dir
	gDir := filepath.Join(dir, "glimmer")
	_ = os.MkdirAll(gDir, 0o755)
	_ = os.WriteFile(filepath.Join(gDir, "config.json"), []byte(`{"model_type":"muse_glimmer","architectures":["MuseGlimmerForConditionalGeneration"]}`), 0o644)
	route, info, err := resolveUnifiedServeTarget(context.Background(), gDir, "", false, nil)
	if err != nil || route != serveRouteGlimmer || info.Path != gDir {
		t.Fatalf("glimmer route=%v info=%+v err=%v", route, info, err)
	}

	// NemotronH / Cascade-3 dir
	nDir := filepath.Join(dir, "cascade3")
	_ = os.MkdirAll(nDir, 0o755)
	_ = os.WriteFile(filepath.Join(nDir, "config.json"), []byte(`{"model_type":"nemotron_h","architectures":["NemotronHForCausalLM"]}`), 0o644)
	route, info, err = resolveUnifiedServeTarget(context.Background(), nDir, "", false, nil)
	if err != nil || route != serveRouteNemotronH || info.Path != nDir {
		t.Fatalf("nemotron_h route=%v info=%+v err=%v", route, info, err)
	}

	// Mistral dir (params.json)
	msDir := filepath.Join(dir, "mistral")
	_ = os.MkdirAll(msDir, 0o755)
	_ = os.WriteFile(filepath.Join(msDir, "params.json"), []byte(`{"dim":4096}`), 0o644)
	route, info, err = resolveUnifiedServeTarget(context.Background(), msDir, "", false, nil)
	if err != nil || route != serveRouteMistral || info.Path != msDir {
		t.Fatalf("mistral route=%v info=%+v err=%v", route, info, err)
	}

	// LoopedMoE dir
	lDir := filepath.Join(dir, "looped")
	_ = os.MkdirAll(lDir, 0o755)
	_ = os.WriteFile(filepath.Join(lDir, "config.json"), []byte(`{"loop_num_passes":3,"n_layers_per_attn_res_block":6}`), 0o644)
	route, _, err = resolveUnifiedServeTarget(context.Background(), lDir, "", false, nil)
	if err != nil || route != serveRouteLoopedMoE {
		t.Fatalf("looped route=%v err=%v", route, err)
	}

	// RecurrentMoE dir
	rDir := filepath.Join(dir, "recurrent")
	_ = os.MkdirAll(rDir, 0o755)
	_ = os.WriteFile(filepath.Join(rDir, "config.json"), []byte(`{"linear_num_key_heads":16,"shared_expert_intermediate_size":512}`), 0o644)
	route, _, err = resolveUnifiedServeTarget(context.Background(), rDir, "", false, nil)
	if err != nil || route != serveRouteRecurrentMoE {
		t.Fatalf("recurrent route=%v err=%v", route, err)
	}

	// MLL LM vs embedder
	mllLM := filepath.Join(dir, "lm.mll")
	_ = os.WriteFile(mllLM, []byte("MLL1....XPLM...."), 0o644)
	if route, _, err := resolveUnifiedServeTarget(context.Background(), mllLM, "", false, nil); err != nil || route != serveRouteMLLLM {
		t.Fatalf("mll lm route=%v err=%v", route, err)
	}
	mllEmb := filepath.Join(dir, "emb.mll")
	_ = os.WriteFile(mllEmb, []byte("MLL1....XEMB...."), 0o644)
	if route, _, err := resolveUnifiedServeTarget(context.Background(), mllEmb, "", false, nil); err != nil || route != serveRouteMLLEmbed {
		t.Fatalf("mll emb route=%v err=%v", route, err)
	}

	// GGUF produces informative diagnostic
	gguf := filepath.Join(dir, "model.gguf")
	hdr := make([]byte, 24)
	copy(hdr[0:4], "GGUF")
	binary.LittleEndian.PutUint32(hdr[4:8], 3)
	binary.LittleEndian.PutUint64(hdr[8:16], 77)
	binary.LittleEndian.PutUint64(hdr[16:24], 12)
	_ = os.WriteFile(gguf, hdr, 0o644)
	if _, _, err := resolveUnifiedServeTarget(context.Background(), gguf, "", false, nil); err == nil || !strings.Contains(err.Error(), "GGUF v3") || !strings.Contains(err.Error(), "77 tensors") {
		t.Fatalf("gguf error unexpected: %v", err)
	}

	// hf:// auto-pull + detect
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/org/g/resolve/main/config.json":
			_, _ = w.Write([]byte(`{"model_type":"muse_glimmer"}`))
		case "/org/g/resolve/main/tokenizer.json":
			_, _ = w.Write([]byte(`{"version":"1.0"}`))
		case "/org/g/resolve/main/model.safetensors":
			_, _ = w.Write([]byte("OK"))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	t.Setenv("HF_ENDPOINT", srv.URL)
	route, info, err = resolveUnifiedServeTarget(context.Background(), "hf://org/g", filepath.Join(dir, "models"), false, nil)
	if err != nil || route != serveRouteGlimmer || !strings.Contains(info.Path, "org__g") {
		t.Fatalf("hf:// route=%v info=%+v err=%v", route, info, err)
	}
}
