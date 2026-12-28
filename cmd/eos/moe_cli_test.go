package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"testing"

	eos "m31labs.dev/eos/runtime"
)

// Holds one test tensor payload.
type moeTestTensor struct {
	dtype string
	shape []int64
	data  []byte
}

// Encodes floats as little endian bytes.
func moeTestF32(values []float32) []byte {
	out := make([]byte, len(values)*4)
	for i, v := range values {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
	}
	return out
}

// Builds a tiny local checkpoint directory.
func buildMoETestCheckpoint(t *testing.T) string {
	t.Helper()
	return buildMoEConvCheckpoint(t, 1, true)
}

func buildMoEConvCheckpoint(t testing.TB, taps int, biasToken bool) string {
	t.Helper()
	const hidden = 128
	const width = 128
	const vocab = 32
	const experts = 2
	dir := t.TempDir()
	tensors := map[string]moeTestTensor{}
	rng := rand.New(rand.NewSource(42))
	randVec := func(n int, scale float32) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64()) * scale
		}
		return v
	}
	normVec := func(n int) []float32 {
		v := randVec(n, 0.1)
		for i := range v {
			v[i] += 1
		}
		return v
	}
	storeVec := func(name string, vals []float32) {
		tensors[name] = moeTestTensor{dtype: "F32", shape: []int64{int64(len(vals))}, data: moeTestF32(vals)}
	}
	storeMat := func(name string, rows, cols int, vals []float32) {
		tensors[name] = moeTestTensor{dtype: "F32", shape: []int64{int64(rows), int64(cols)}, data: moeTestF32(vals)}
	}

	storeMat("model.llm.embed.weight", vocab, hidden, randVec(vocab*hidden, 0.5))
	storeVec("model.llm.embed_norm.weight", normVec(hidden))
	storeVec("model.llm.norm.weight", normVec(hidden))
	unembed := randVec(vocab*hidden, 0.08)
	for i := range hidden {
		if biasToken {
			unembed[4*hidden+i] = 1
		}
		unembed[31*hidden+i] = 0
	}
	storeMat("model.llm.unembed.weight", vocab, hidden, unembed)
	storeMat("model.llm.attn_res.attn_queries.0", 3, hidden, randVec(3*hidden, 0.4))
	storeVec("model.llm.attn_res.output_query", randVec(hidden, 0.4))
	for l := range 2 {
		storeVec("model.llm.attn_res.mlp_queries."+string(rune('0'+l)), randVec(hidden, 0.4))
	}

	for l := range 2 {
		p := "model.llm.layers." + string(rune('0'+l))
		storeMat(p+".attn.wq_du.weight", 128, hidden, randVec(128*hidden, 0.08))
		storeMat(p+".attn.wk_dv.weight", 64, hidden, randVec(64*hidden, 0.08))
		storeMat(p+".attn.wv_dv.weight", 64, hidden, randVec(64*hidden, 0.08))
		storeMat(p+".attn.wr_du.weight", 16, hidden, randVec(16*hidden, 0.08))
		storeMat(p+".attn.gate_attn.weight", 128, hidden, randVec(128*hidden, 0.08))
		storeMat(p+".attn.wo_ud.weight", hidden, 128, randVec(hidden*128, 0.08))
		storeVec(p+".q_input_norm.weight", normVec(hidden))
		storeVec(p+".k_input_norm.weight", normVec(hidden))
		storeVec(p+".v_input_norm.weight", normVec(hidden))
		storeVec(p+".attn.k_sconv.static_w", randVec(64, 0.12))
		storeVec(p+".attn.v_sconv.static_w", randVec(64, 0.12))
		storeMat(p+".attn.k_sconv.weight_proj", 1, hidden, randVec(hidden, 0.05))
		storeMat(p+".attn.v_sconv.weight_proj", 1, hidden, randVec(hidden, 0.05))
		storeVec(p+".attn.q_l2_clip.scale", normVec(128))
		storeVec(p+".attn.rel_l2_clip.scale", normVec(16))
		storeVec(p+".attn.rel_logits_proj.proj", randVec(64, 0.12))
		storeMat(p+".attn.attn_sink_proj.weight", 2, hidden, randVec(2*hidden, 0.06))
		storeVec(p+".attn_sconv.weight", randVec(taps*hidden, 0.12))
		storeVec(p+".mlp_norm.weight", normVec(hidden))
		storeMat(p+".mlp.gate.weight", experts, hidden, randVec(experts*hidden, 0.06))
		storeVec(p+".mlp.gate.bias", randVec(experts, 0.3))
		storeVec(p+".mlp_sconv.weight", randVec(taps*hidden, 0.12))
	}

	amax := moeTestF32([]float32{448})
	denom := moeTestF32([]float32{2688})
	nvfp4 := func(rows, packedCols int) ([]byte, []byte) {
		pattern := []byte{0x11, 0x21, 0x87, 0x3C}
		var codes, scales []byte
		for e := range experts {
			for row := range rows {
				for bc := range packedCols {
					codes = append(codes, pattern[(row+2*bc+e)%len(pattern)])
				}
			}
			scaleByte := byte(0x30)
			if e == 1 {
				scaleByte = 0x34
			}
			for i := range rows * (packedCols * 2 / 16) {
				_ = i
				scales = append(scales, scaleByte)
			}
		}
		return codes, scales
	}
	mxfp8 := func(rows, cols int) ([]byte, []byte) {
		pattern := []byte{0x38, 0x3C, 0xB8, 0x00, 0x40}
		var weights, scales []byte
		for e := range experts {
			for row := range rows {
				for col := range cols {
					weights = append(weights, pattern[(row+2*col+e)%len(pattern)])
				}
			}
			for range rows * (cols / 32) {
				scales = append(scales, byte(127+e))
			}
		}
		return weights, scales
	}

	{
		base := "model.llm.layers.0.mlp.experts."
		gateCodes, gateScales := nvfp4(2*width, hidden/2)
		downCodes, downScales := nvfp4(hidden, width/2)
		tensors[base+"w13_weight"] = moeTestTensor{dtype: "U8", shape: []int64{experts, 2 * width, hidden / 2}, data: gateCodes}
		tensors[base+"w13_weight_scale"] = moeTestTensor{dtype: "F8_E4M3", shape: []int64{experts, 2 * width, hidden / 16}, data: gateScales}
		tensors[base+"w13_weight_amax"] = moeTestTensor{dtype: "F32", shape: []int64{}, data: amax}
		tensors[base+"w13_weight_outer_scale_denominator"] = moeTestTensor{dtype: "F32", shape: []int64{1}, data: denom}
		tensors[base+"w2_weight"] = moeTestTensor{dtype: "U8", shape: []int64{experts, hidden, width / 2}, data: downCodes}
		tensors[base+"w2_weight_scale"] = moeTestTensor{dtype: "F8_E4M3", shape: []int64{experts, hidden, width / 16}, data: downScales}
		tensors[base+"w2_weight_amax"] = moeTestTensor{dtype: "F32", shape: []int64{}, data: amax}
		tensors[base+"w2_weight_outer_scale_denominator"] = moeTestTensor{dtype: "F32", shape: []int64{1}, data: denom}
	}
	{
		base := "model.llm.layers.1.mlp.experts."
		gateWeights, gateScales := mxfp8(2*width, hidden)
		downWeights, downScales := mxfp8(hidden, width)
		tensors[base+"w13_weight"] = moeTestTensor{dtype: "F8_E4M3", shape: []int64{experts, 2 * width, hidden}, data: gateWeights}
		tensors[base+"w13_weight_scale"] = moeTestTensor{dtype: "U8", shape: []int64{experts, 2 * width, hidden / 32}, data: gateScales}
		tensors[base+"w13_weight_outer_scale_denominator"] = moeTestTensor{dtype: "F32", shape: []int64{1}, data: denom}
		tensors[base+"w2_weight"] = moeTestTensor{dtype: "U8", shape: []int64{experts, hidden, width}, data: downWeights}
		tensors[base+"w2_weight_scale"] = moeTestTensor{dtype: "U8", shape: []int64{experts, hidden, width / 32}, data: downScales}
		tensors[base+"w2_weight_outer_scale_denominator"] = moeTestTensor{dtype: "F32", shape: []int64{1}, data: denom}
	}

	type headerEntry struct {
		DType       string   `json:"dtype"`
		Shape       []int64  `json:"shape"`
		DataOffsets [2]int64 `json:"data_offsets"`
	}
	names := make([]string, 0, len(tensors))
	for name := range tensors {
		names = append(names, name)
	}
	slices.Sort(names)
	header := map[string]headerEntry{}
	var payload bytes.Buffer
	var offset int64
	for _, name := range names {
		tt := tensors[name]
		shape := tt.shape
		if shape == nil {
			shape = []int64{}
		}
		header[name] = headerEntry{DType: tt.dtype, Shape: shape, DataOffsets: [2]int64{offset, offset + int64(len(tt.data))}}
		payload.Write(tt.data)
		offset += int64(len(tt.data))
	}
	headerBytes, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	var file bytes.Buffer
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(headerBytes)))
	file.Write(lenBuf[:])
	file.Write(headerBytes)
	file.Write(payload.Bytes())
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), file.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}

	config := fmt.Sprintf(`{"model_type":"looped_moe_text","vocab_size":32,"hidden_size":128,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"d_rel":8,"rel_extent":8,"rms_norm_eps":0.000001,"qk_l2_clip_threshold":4,"rel_l2_clip_threshold":3,"log_scaling_n_floor":4,"log_scaling_alpha":0.25,"sconv_kernel_size":1,"conv_kernel_size":%d,"n_layers_per_attn_res_block":2,"n_routed_experts":2,"num_experts_per_tok":1,"moe_intermediate_size":128,"intermediate_size":128,"expert_intermediate_size":128,"route_scale":1,"scoring_func":"sigmoid","eos_token_id":31,"pad_token_id":0,"layer_types":["full_attention","full_attention"]}`, taps)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(config), 0o644); err != nil {
		t.Fatal(err)
	}

	vocabTok := map[string]int{}
	for i := 0; i < 26; i++ {
		vocabTok[string(rune('a'+i))] = i
	}
	for i := 0; i < 6; i++ {
		vocabTok[string(rune('A'+i))] = 26 + i
	}
	tokJSON, err := json.Marshal(map[string]any{
		"version": "1.0",
		"model":   map[string]any{"type": "BPE", "vocab": vocabTok, "merges": []string{}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), tokJSON, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// Runs CLI capturing standard output.
func runMoECLICaptured(t testing.TB, args ...string) string {
	t.Helper()
	old := os.Stdout
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdout = w
	runErr := runMoECLI(args)
	_ = w.Close()
	os.Stdout = old
	var buf bytes.Buffer
	if _, err := io.Copy(&buf, r); err != nil {
		t.Fatal(err)
	}
	_ = r.Close()
	if runErr != nil {
		t.Fatalf("runMoECLI %v: %v\noutput:\n%s", args, runErr, buf.String())
	}
	return buf.String()
}

// Exercises generic plan prepare generate flow.
func TestMoECLIPlanPrepareGenerateCPU(t *testing.T) {
	dir := buildMoETestCheckpoint(t)

	human := runMoECLICaptured(t, "plan", "--local", "--dir", dir, "--expert-formats", "tq3,q4")
	for _, want := range []string{"download_bytes:", "retained_bytes:", "peak_staging_bytes:", "estimated_vram_bytes:"} {
		if !bytes.Contains([]byte(human), []byte(want)) {
			t.Fatalf("human plan missing %q in:\n%s", want, human)
		}
	}

	planOut := runMoECLICaptured(t, "plan", "--local", "--dir", dir, "--expert-formats", "tq3,q4", "--json")
	var plan struct {
		Dir              string   `json:"dir"`
		DownloadBytes    int64    `json:"download_bytes"`
		RetainedBytes    int64    `json:"retained_bytes"`
		PeakStagingBytes int64    `json:"peak_staging_bytes"`
		EstimatedVRAM    int64    `json:"estimated_vram_bytes"`
		RemainingRanges  int      `json:"remaining_ranges"`
		ExpertFormats    []string `json:"expert_formats"`
	}
	if err := json.Unmarshal([]byte(planOut), &plan); err != nil {
		t.Fatalf("plan JSON: %v\n%s", err, planOut)
	}
	if plan.Dir != dir || plan.RetainedBytes <= 0 || plan.PeakStagingBytes <= 0 || plan.EstimatedVRAM <= 0 || plan.RemainingRanges <= 0 {
		t.Fatalf("unexpected plan %+v", plan)
	}
	if len(plan.ExpertFormats) != 2 {
		t.Fatalf("plan expert_formats = %v, want 2 entries", plan.ExpertFormats)
	}

	prepOut := runMoECLICaptured(t, "prepare", "--local", "--dir", dir, "--expert-formats", "tq3", "--stream-ranges=true", "--json")
	var prep struct {
		Dir             string   `json:"dir"`
		DownloadedBytes int64    `json:"downloaded_bytes"`
		ExpertFormats   []string `json:"expert_formats"`
	}
	if err := json.Unmarshal([]byte(prepOut), &prep); err != nil {
		t.Fatalf("prepare JSON: %v\n%s", err, prepOut)
	}
	if prep.Dir != dir || len(prep.ExpertFormats) != 1 {
		t.Fatalf("unexpected prepare summary %+v", prep)
	}

	genOut := runMoECLICaptured(t, "generate", "--local", "--dir", dir, "--backend", "cpu", "--expert-format", "tq3", "--tokens", "1,2,3", "--max-tokens", "2", "--json")
	assertMoEGenerateReport(t, genOut, 3, 2)

	promptOut := runMoECLICaptured(t, "generate", "--local", "--dir", dir, "--backend", "cpu", "--expert-format", "tq3", "--prompt", "ab", "--max-tokens", "1", "--json")
	assertMoEGenerateReport(t, promptOut, 2, 1)
}

func TestMoEBenchMatchesGenerate(t *testing.T) {
	dir := buildMoETestCheckpoint(t)
	runMoECLICaptured(t, "prepare", "--local", "--dir", dir, "--expert-formats", "tq3", "--stream-ranges=true", "--json")
	for _, mode := range []string{"off", "prompt", "auto"} {
		args := []string{"--local", "--dir", dir, "--backend", "cpu", "--tokens", "1,2,3,4", "--max-tokens", "5", "--speculative", mode, "--json"}
		var gen struct {
			IDs     []int   `json:"generated_token_ids"`
			Prefill float64 `json:"prefill_ms"`
		}
		var bench struct {
			Runs []struct {
				IDs     []int   `json:"generated_token_ids"`
				Prefill float64 `json:"prefill_ms"`
				Decode  float64 `json:"decode_ms"`
				Rate    float64 `json:"decode_tok_s"`
			} `json:"per_run"`
		}
		generate := runMoECLICaptured(t, append([]string{"generate"}, args...)...)
		benchmark := runMoECLICaptured(t, append([]string{"bench", "--runs", "2"}, args...)...)
		if err := json.Unmarshal([]byte(generate), &gen); err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal([]byte(benchmark), &bench); err != nil {
			t.Fatal(err)
		}
		if gen.Prefill <= 0 || len(bench.Runs) != 2 || len(gen.IDs) == 0 {
			t.Fatalf("%s missing timings or tokens: %+v %+v", mode, gen, bench)
		}
		for _, run := range bench.Runs {
			if run.Prefill <= 0 || !slices.Equal(run.IDs, gen.IDs) {
				t.Fatalf("%s generate %+v, bench %+v", mode, gen, run)
			}
			if math.Abs(run.Decode*run.Rate/1000-float64(len(run.IDs)-1)) > 1e-6 {
				t.Fatalf("%s decode includes the first prediction: %+v", mode, run)
			}
		}
	}
}

// Checks one generate JSON report.
func assertMoEGenerateReport(t *testing.T, out string, promptTokens, maxGenerated int) {
	t.Helper()
	var raw map[string]json.RawMessage
	if err := json.Unmarshal([]byte(out), &raw); err != nil {
		t.Fatalf("generate JSON: %v\n%s", err, out)
	}
	if _, ok := raw["vram_stats"]; ok {
		t.Fatalf("CPU generate report must omit vram_stats:\n%s", out)
	}
	var rep struct {
		Backend           string  `json:"backend"`
		ExpertFormat      string  `json:"expert_format"`
		PromptTokens      int     `json:"prompt_tokens"`
		GeneratedTokens   int     `json:"generated_tokens"`
		PromptTokenIDs    []int   `json:"prompt_token_ids"`
		GeneratedTokenIDs []int   `json:"generated_token_ids"`
		Text              string  `json:"text"`
		LoadMS            float64 `json:"load_ms"`
		PrefillMS         float64 `json:"prefill_ms"`
		DecodeMS          float64 `json:"decode_ms"`
		TokensPerSec      float64 `json:"tokens_per_sec"`
	}
	if err := json.Unmarshal([]byte(out), &rep); err != nil {
		t.Fatalf("generate report: %v\n%s", err, out)
	}
	if rep.Backend != "cpu" || rep.ExpertFormat == "" {
		t.Fatalf("unexpected backend fields %+v", rep)
	}
	if rep.PromptTokens != promptTokens || len(rep.PromptTokenIDs) != promptTokens {
		t.Fatalf("prompt fields = %+v, want %d tokens", rep, promptTokens)
	}
	if rep.GeneratedTokens != len(rep.GeneratedTokenIDs) || rep.GeneratedTokens < 1 || rep.GeneratedTokens > maxGenerated {
		t.Fatalf("generated fields = %+v", rep)
	}
	for _, id := range rep.GeneratedTokenIDs {
		if id < 0 || id >= 32 || id == 31 {
			t.Fatalf("generated token %d out of expected range", id)
		}
	}
	if rep.LoadMS < 0 || rep.PrefillMS < 0 || rep.DecodeMS < 0 || rep.TokensPerSec < 0 {
		t.Fatalf("negative timing fields %+v", rep)
	}
}

func moeKudaFixture(t testing.TB) (string, string) {
	if os.Getenv("EOS_TEST_LOOPED_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_LOOPED_MOE_CUDA=1 on a CUDA device")
	}
	dir := buildMoEConvCheckpoint(t, 4, false)
	runMoECLICaptured(t, "prepare", "--local", "--dir", dir, "--expert-formats", "q4", "--stream-ranges=true", "--json")
	corpus := filepath.Join(dir, "train.jsonl")
	if err := os.WriteFile(corpus, []byte(`{"prompt":"aaa","completion":"xyz"}
{"prompt":"cafe","completion":"abc"}
`), 0600); err != nil {
		t.Fatal(err)
	}
	return dir, corpus
}

func trainMoEKudaFixture(t testing.TB, dir, corpus, out, ckpt, steps, resume string, wantPacks int) float64 {
	t.Helper()
	raw := runMoECLICaptured(t, "train-lora", "--local", "--dir", dir, "--backend", "cuda",
		"--expert-format", "q4", "--targets", "attn_q,attn_k,attn_v,attn_out,mlp_parallel,router_bias", "--layers", "0,1",
		"--steps", steps, "--resume", resume, "--seed", "42", "--batch-size", "1", "--grad-accum", "1",
		"--seq-len", "16", "--lambda-kl", "0", "--corpus", corpus, "--out", out,
		"--id", "kuda-test", "--ckpt", ckpt, "--json")
	var report struct {
		Elapsed     float64 `json:"elapsed_seconds"`
		Backend     string  `json:"backend"`
		Kuda        bool    `json:"kuda_adamw"`
		Transpose   bool    `json:"kuda_q4_transpose"`
		Router      bool    `json:"kuda_router"`
		RouterBias  bool    `json:"kuda_router_bias"`
		LoRA        bool    `json:"kuda_lora"`
		GroupedLoRA bool    `json:"kuda_grouped_lora"`
		Packs       int     `json:"kuda_adamw_packs"`
		LoRAPacks   int     `json:"kuda_lora_packs"`
	}
	if err := json.Unmarshal([]byte(raw), &report); err != nil {
		t.Fatal(err)
	}
	wantKuda := wantPacks > 0
	wantSingle := os.Getenv("EOS_KUDA") == "all"
	if report.Backend != "cuda" || report.Kuda != wantKuda || report.Transpose != wantKuda || report.RouterBias != wantKuda || report.Router != wantSingle ||
		report.GroupedLoRA != wantKuda || report.LoRA != wantSingle ||
		report.Packs != wantPacks || (report.LoRAPacks > 0) != wantKuda {
		t.Fatalf("expected %d packed updates, transpose=%t, standalone LoRA=%t: %s", wantPacks, wantKuda, wantSingle, raw)
	}
	return report.Elapsed
}

// Include CLI model loading, training, evaluation and both file writes.
// Report the trainer's own elapsed time separately from the entire command.
func BenchmarkMoEKudaTrainingCUDA(b *testing.B) {
	dir, corpus := moeKudaFixture(b)
	for _, mode := range []string{"0", "1"} {
		b.Run("kuda="+mode, func(b *testing.B) {
			b.Setenv("EOS_KUDA", mode)
			out := filepath.Join(dir, "bench.eosn")
			ckpt := filepath.Join(dir, "bench.eosckpt")
			want := 0
			if mode == "1" {
				want = 20
			}
			var seconds float64
			b.ResetTimer()
			for range b.N {
				seconds += trainMoEKudaFixture(b, dir, corpus, out, ckpt, "20", "", want)
			}
			b.StopTimer()
			b.ReportMetric(1e3*seconds/float64(b.N), "ms/trainer")
		})
	}
}

// Test the public CLI with a nontrivial checkpoint. Require actual Kuda
// submissions so a CPU or legacy kernel fallback cannot pass as parity.
func TestMoEKudaCUDA(t *testing.T) {
	dir, corpus := moeKudaFixture(t)
	var tokens []int
	var adapter, checkpoint []byte
	for _, mode := range []string{"0", "1", "all"} {
		t.Setenv("EOS_KUDA", mode)
		wantKuda := mode != "0"
		raw := runMoECLICaptured(t, "bench", "--local", "--dir", dir, "--backend", "cuda",
			"--expert-format", "q4", "--kv-format", "q4", "--runs", "1",
			"--tokens", "1,2,3,4,5,6", "--max-tokens", "16", "--json")
		var bench struct {
			Backend string `json:"backend"`
			Runs    []struct {
				IDs []int `json:"generated_token_ids"`
			} `json:"per_run"`
			VRAM struct {
				Stats struct {
					Kuda       bool `json:"kuda_sconv"`
					Grouped    bool `json:"kuda_grouped_q4"`
					GroupedRMS bool `json:"kuda_grouped_rms"`
					GroupedF32 bool `json:"kuda_grouped_f32"`
					KV         bool `json:"kuda_kv_conv_norm"`
					Mix        bool `json:"kuda_expert_mix"`
					Advance    bool `json:"kuda_advance"`
					Router     bool `json:"kuda_router"`
					ExpertGate bool `json:"kuda_expert_gate"`
					ExpertDown bool `json:"kuda_expert_down"`
					RMS        bool `json:"kuda_rms"`
					Q4         bool `json:"kuda_q4_matvec"`
					F32        bool `json:"kuda_f32_matvec"`
				} `json:"stats"`
			} `json:"vram_stats"`
		}
		if err := json.Unmarshal([]byte(raw), &bench); err != nil || bench.Backend != "cuda" || len(bench.Runs) != 1 || len(bench.Runs[0].IDs) == 0 {
			t.Fatalf("Kuda=%s bench: %v %s", mode, err, raw)
		}
		stats := bench.VRAM.Stats
		all := mode == "all"
		if stats.Kuda != wantKuda || stats.Grouped != wantKuda || stats.Q4 != all || stats.F32 != all ||
			stats.GroupedRMS != wantKuda || stats.GroupedF32 != wantKuda || stats.KV != wantKuda ||
			stats.Advance != wantKuda || stats.RMS != all ||
			stats.ExpertGate != wantKuda || stats.ExpertDown != all || stats.Router != all {
			t.Fatalf("Kuda=%s, submitted kernels %+v", mode, stats)
		}
		// The default can mix direct launches with captured graphs. Only
		// the direct path and all mode require a fused expert mix.
		if !wantKuda || all || os.Getenv("EOS_LOOPED_NO_GRAPH") == "1" {
			if stats.Mix != wantKuda {
				t.Fatalf("Kuda=%s, expert mix=%t, want %t", mode, stats.Mix, wantKuda)
			}
		}
		out := filepath.Join(dir, "model"+mode+".eosn")
		ckpt := filepath.Join(dir, "step"+mode+".eosckpt")
		train := func(steps, resume string, wantPacks int) {
			t.Helper()
			trainMoEKudaFixture(t, dir, corpus, out, ckpt, steps, resume, wantPacks)
		}
		switch mode {
		case "0":
			train("3", "", 0)
		case "1":
			train("3", "", 3)
		case "all":
			// Read a conventional checkpoint and continue with a packed update.
			t.Setenv("EOS_KUDA", "0")
			train("2", "", 0)
			t.Setenv("EOS_KUDA", mode)
			train("3", ckpt, 1)
		}
		read := func(name string) []byte {
			t.Helper()
			data, err := os.ReadFile(name)
			if err != nil || len(data) == 0 {
				t.Fatalf("%s: %v", name, err)
			}
			return data
		}
		a, c := read(out), read(ckpt)
		if !wantKuda {
			tokens, adapter, checkpoint = bench.Runs[0].IDs, a, c
			continue
		}
		if !slices.Equal(bench.Runs[0].IDs, tokens) {
			t.Fatalf("tokens changed from %v to %v", tokens, bench.Runs[0].IDs)
		}
		if !bytes.Equal(a, adapter) || !bytes.Equal(c, checkpoint) {
			t.Fatal("Kuda changed the adapter or optimizer checkpoint")
		}
	}
}

// Reload the trained BF16 adapter from disk, then serve the same prompt
// twice. This exercises inference with converted weights and graph reuse.
func TestMoEKudaCUDATrainedAdapter(t *testing.T) {
	dir, corpus := moeKudaFixture(t)
	out := filepath.Join(dir, "trained.eosn")
	t.Setenv("EOS_KUDA", "1")
	trainMoEKudaFixture(t, dir, corpus, out, filepath.Join(dir, "trained.ckpt"), "3", "", 3)
	needle, err := loadMoENeedle(out)
	if err != nil || needle == nil || needle.Spec.QuantFormat != "bf16" {
		t.Fatalf("expected BF16 adapter: %v", err)
	}
	checkMoEKudaAdapter(t, dir, out, false)
	q4, err := eos.QuantizeMoENeedleToQ4(needle)
	if err != nil {
		t.Fatal(err)
	}
	packed := filepath.Join(dir, "packed.eosn")
	if err := eos.SaveMoENeedleV3(packed, q4); err != nil {
		t.Fatal(err)
	}
	checkMoEKudaAdapter(t, dir, packed, true)
}

func checkMoEKudaAdapter(t *testing.T, dir, out string, packed bool) {
	t.Helper()
	var tokens []int
	for _, mode := range []string{"0", "1", "all"} {
		t.Setenv("EOS_KUDA", mode)
		raw := runMoECLICaptured(t, "bench", "--local", "--dir", dir, "--backend", "cuda",
			"--expert-format", "q4", "--kv-format", "q4", "--runs", "2", "--needle", out,
			"--tokens", "1,2,3,4,5,6", "--max-tokens", "16", "--json")
		var bench struct {
			Runs []struct {
				IDs []int `json:"generated_token_ids"`
			} `json:"per_run"`
			VRAM struct {
				Stats struct {
					Grouped bool `json:"kuda_grouped_lora"`
					Single  bool `json:"kuda_lora"`
					Packed  bool `json:"kuda_q4_lora"`
				} `json:"stats"`
			} `json:"vram_stats"`
		}
		if err := json.Unmarshal([]byte(raw), &bench); err != nil || len(bench.Runs) != 2 {
			t.Fatalf("Kuda=%s adapter bench: %v %s", mode, err, raw)
		}
		stats := bench.VRAM.Stats
		if stats.Grouped != (mode != "0") || stats.Single != (mode == "all" || packed && mode == "1") || stats.Packed != (packed && mode != "0") {
			t.Fatalf("Kuda=%s, submitted adapter kernels %+v", mode, stats)
		}
		for i, run := range bench.Runs {
			if tokens == nil {
				tokens = run.IDs
			}
			if len(run.IDs) == 0 || !slices.Equal(run.IDs, tokens) {
				t.Fatalf("Kuda=%s run %d: tokens %v, want %v", mode, i, run.IDs, tokens)
			}
		}
	}
}
