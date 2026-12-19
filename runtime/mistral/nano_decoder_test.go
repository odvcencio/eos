package mistral

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"strings"
	"testing"
)

// nanoFixture keeps the native Nano tensor names and dtypes. In M-*E the
// shortcut experts share layer 2 with attention. Each MXFP4 row spans one
// complete 32-column block, with only the first two channels active.
func nanoFixture(t *testing.T) (Config, *Weights) {
	t.Helper()
	c, err := ReadConfig(strings.NewReader(`{
		"dim":2,"n_layers":4,"hybrid_layer_pattern":"M-*E","hidden_dim":4,
		"n_heads":2,"n_kv_heads":1,"head_dim":2,"nope":"nope",
		"max_position_embeddings":8,"vocab_size":3,"norm_eps":1e-5,"rope_theta":10000,
		"layer_naming_convention":"megatron","ffn_type":"squared_relu","squared_relu_tanh_clamp_scale":16,
		"gdp":{"n_qk_heads":1,"n_v_heads":1,"qk_head_dim":2,"v_head_dim":2,
			"conv_kernel_size":2,"num_householder":2,"output_gate":"mamba2","decay":{"activation":"softplus"}},
		"dsa":{"topk":2,"n_heads":1,"head_dim":2,"match_nope":true,"norm_eps":1e-6,
			"sharing":"off,off,full,off","fp8_indexer":true,"fp8_kv_cache":true},
		"residual":{"wide_residual":{"num_residuals":3,"wide_embedding":false,"retention":{"max_forget":0.1}}},
		"moe":{"num_experts":2,"num_experts_per_tok":1,"num_shared_experts":1,"routed_scale":1.5,
			"num_expert_groups":1,"num_expert_groups_per_tok":1,"expert_hidden_dim":32,"expert_latent_dim":32,
			"expert_latent_rms_norm":true,"shortcut_moe_pos1":true,"experts_fake_quant":"mxfp4",
			"renorm_strategy":"NORMALIZED_SIGMOID","use_load_balancing_bias":true,"router_bias_space":"score"},
		"quantization":{"qscheme_weight":"BLOCK","qformat_weight":"fp8_e4m3"},
		"converted":{"PackMxfp4RoutedExperts":true}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	header := map[string]any{}
	var data []byte
	add := func(name, dtype string, shape []int, raw []byte) {
		header[name] = map[string]any{"dtype": dtype, "shape": shape, "data_offsets": [2]int{len(data), len(data) + len(raw)}}
		data = append(data, raw...)
	}
	bf16 := func(name string, shape []int, values []float32) {
		var raw []byte
		for _, v := range values {
			raw = binary.LittleEndian.AppendUint16(raw, uint16(math.Float32bits(v)>>16))
		}
		add(name, "BF16", shape, raw)
	}
	vec := func(name string, v ...float32) { bf16(name, []int{len(v)}, v) }
	mat := func(name string, cols int, v ...float32) {
		bf16(name+".weight", []int{len(v) / cols, cols}, v)
	}
	mat("tok_embeddings", 2, 1, .25, .5, 1, -.75, 1)
	vec("wide_residual_readout.read_logit", .75, -.5, .125)
	vec("norm.weight", 1, 1)
	mat("output", 2, 1, 0, 0, 1, .25, -.5)
	for _, p := range []string{"layers.0.attention", "layers.1.ffn", "layers.2.attention", "layers.2.ffn"} {
		vec(p+"_norm.weight", 1, 1)
		vec(p+"_connection.reader.read_logit", .5, -1, .25)
		vec(p+"_connection.writer.write_logit", 1, -.5, 0)
		vec(p+"_connection.writer.discount.retention_logit", -.5, 0, 1)
	}

	const g = "layers.0.attention."
	mat(g+"wq", 2, 1, 0, 0, 1)
	mat(g+"wk", 2, 1, 0, 0, 1, 0, 1, 1, 0)
	mat(g+"wv", 2, 0, 1, 1, 0, 1, 0, 0, 1)
	mat(g+"q_conv1d", 2, .25, 1, .25, 1)
	for _, p := range []string{"k_conv1d", "v_conv1d"} {
		mat(g+p, 2, .25, 1, .25, 1, .25, 1, .25, 1)
	}
	mat(g+"w_beta", 2, .5, 0, 0, .5)
	mat(g+"w_decay", 2, .25, 0)
	vec(g+"decay.A_log", .25)
	vec(g+"decay.dt_bias", -.5)
	mat(g+"wo_gate", 2, 1, 0, 0, 1)
	vec(g+"o_norm.weight", 1, 1)
	mat(g+"wo", 2, .25, 0, 0, .25)
	mat("layers.1.ffn.ffn.w1", 2, 1, 0, 0, 1, -1, 0, 0, -1)
	mat("layers.1.ffn.ffn.w2", 4, 0, .125, 0, .125, .125, 0, .125, 0)

	const a = "layers.2.attention."
	mat(a+"wq", 2, 1, 0, 0, 1, 0, 1, 1, 0)
	mat(a+"wk", 2, 1, 0, 0, 1)
	mat(a+"wv", 2, 0, 1, 1, 0)
	mat(a+"wo", 4, .25, 0, .125, 0, 0, .25, 0, .125)
	for _, p := range []string{"q_input_norm", "k_norm"} {
		vec(a+"indexer."+p+".weight", 1, 1)
		vec(a+"indexer."+p+".bias", 0, 0)
	}
	mat(a+"indexer.wq_b", 2, 1, 0, 0, 1)
	mat(a+"indexer.wk", 2, 1, 0, 0, 1)
	mat(a+"indexer.weights_proj", 2, 0, 1)

	const m = "layers.2."
	vec(m+"shortcut_moe_pre_norm.weight", 1, 1)
	vec(m+"shortcut_moe_reader.read_logit", -.5, 0, .75)
	mat(m+"gate", 2, 1, 0, 0, 1)
	bias := make([]byte, 8)
	binary.LittleEndian.PutUint32(bias, math.Float32bits(-.0625))
	add(m+"router_biases", "F32", []int{2}, bias)
	expand, reduce, shared := make([]float32, 64), make([]float32, 64), make([]float32, 64)
	expand[0], expand[3] = 1, 1
	reduce[0], reduce[33] = .125, .125
	shared[1], shared[32] = .25, .25
	mat(m+"shared_experts.w1", 2, expand...)
	mat(m+"shared_experts.w2", 32, shared...)
	mat(m+"routed_expert_down_proj", 2, expand...)
	latentNorm := make([]float32, 32)
	latentNorm[0], latentNorm[1] = 1, 1
	vec(m+"routed_expert_norm.weight", latentNorm...)
	mat(m+"routed_expert_up_proj", 32, reduce...)
	packed := func(name string, x, y byte) {
		codes := make([]byte, 32*16)
		codes[0], codes[16] = x, y
		add(name+".weight", "U8", []int{32, 16}, codes)
		add(name+".weight_scale", "U8", []int{32, 1}, bytes.Repeat([]byte{126}, 32))
	}
	// Code 4 with scale 126 decodes to 1. Expert 1 mixes the two channels.
	packed(m+"experts.0.w1", 0x04, 0x40)
	packed(m+"experts.0.w2", 0x04, 0x40)
	packed(m+"experts.1.w1", 0x04, 0x40)
	packed(m+"experts.1.w2", 0x2a, 0x42)
	raw, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	putWeightFile(t, dir, "consolidated.safetensors", string(raw), data)
	return c, openTestWeights(t, dir)
}

func TestDecoderNanoIncremental(t *testing.T) {
	c, w := nanoFixture(t)
	d, err := NewDecoder(c, w, 3)
	if err != nil {
		t.Fatal(err)
	}
	// Independent float64 reference for tokens [0,1,2]. The router selects
	// experts [0,1,1]. The third query attends only to positions 1 and 2.
	want := [][3]float64{
		{1.17545972, .78631581, -.09929298},
		{.78248613, 1.17801264, -.39338479},
		{.39551453, 1.35777791, -.58001032},
	}
	step := func(token int) {
		t.Helper()
		got, err := d.Step(token)
		if err != nil {
			t.Fatal(err)
		}
		if d.Len() != token+1 || len(got) != len(want[token]) {
			t.Fatalf("token %d: length %d, logits %v", token, d.Len(), got)
		}
		for i, v := range got {
			if !(math.Abs(float64(v)-want[token][i]) < 2e-5) {
				t.Fatalf("token %d: logits %v, want %v", token, got, want[token])
			}
		}
	}
	step(0)
	if _, err := d.Step(int(c.VocabSize)); err == nil || d.Len() != 1 {
		t.Fatal("invalid token must fail without advancing the decoder")
	}
	step(1)
	if err := d.Truncate(1); err == nil || d.Len() != 2 {
		t.Fatal("partial truncation must fail and preserve GDP state")
	}
	step(2)
	if _, err := d.Step(0); err == nil || d.Len() != 3 {
		t.Fatal("capacity check failed")
	}
	d.Reset()
	for token := range want {
		step(token)
	}
	if err := d.Truncate(0); err != nil {
		t.Fatal(err)
	}
	step(0)
}
