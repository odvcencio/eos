package mistral

import (
	"math"
	"strings"
	"testing"
)

// Reduced fixtures retain the dimensions from the published params.json files.
// https://huggingface.co/mistralai/Mistral-Small-4-119B-2603-NVFP4/blob/a469fba86fd20adcc7d024b7d5ba21d23c44a3f1/params.json
const smallParams = `{
 "dim":4096,"head_dim":128,"kv_lora_rank":256,"qk_nope_head_dim":64,
 "qk_rope_head_dim":64,"v_head_dim":128,"max_position_embeddings":1048576,
 "n_heads":32,"n_kv_heads":32,"n_layers":36,
 "quantization_config":{"quant_method":"compressed-tensors","format":"nvfp4-pack-quantized"},
 "moe":{"num_experts":128,"num_experts_per_tok":4,"num_shared_experts":1}
}`

// https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/9cd610c/params.json
const nanoParams = `{
 "dim":3072,"head_dim":256,"max_position_embeddings":1048576,
 "n_heads":16,"n_kv_heads":1,"n_layers":72,
 "hybrid_layer_pattern":"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
 "gdp":{"n_qk_heads":24,"qk_head_dim":128,"v_head_dim":64},
 "dsa":{"topk":2048,"n_heads":4,"head_dim":128,"fp8_kv_cache":true,"fp8_indexer":true},
 "quantization":{"qformat_weight":"fp8_e4m3","qscheme_weight":"BLOCK"},
 "converted":{"PackMxfp4RoutedExperts":true},
 "moe":{"num_experts":512,"num_experts_per_tok":10,"num_shared_experts":1,"experts_fake_quant":"mxfp4"}
}`

func TestPublishedLayouts(t *testing.T) {
	for _, tc := range []struct {
		name, params            string
		layers, elements, bytes uint64
	}{
		{"small", smallParams, 36, 320, 36 * 320 * 4096 * 2},
		{"nano", nanoParams, 8, 512, 8 * 512 * 4096 * 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c, err := ReadConfig(strings.NewReader(tc.params))
			if err != nil {
				t.Fatal(err)
			}
			e, err := c.EstimateCache(4096, 1, 2)
			if err != nil {
				t.Fatal(err)
			}
			if e.AttentionLayers != tc.layers || e.ElementsPerLayer != tc.elements || e.CacheBytes != tc.bytes {
				t.Fatalf("unexpected estimate: %+v", e)
			}
			e, err = c.EstimateCache(4096, 3, 1)
			if err != nil || e.CacheBytes != tc.bytes*3/2 {
				t.Fatalf("scaled estimate: %+v, %v", e, err)
			}
		})
	}
}

func TestInvalidMetadataAndEstimates(t *testing.T) {
	for _, raw := range []string{
		`{}`, `{}{}`, `{"dim":-1}`,
		strings.Replace(nanoParams, "M-M-M*", "M-M-X*", 1),
		strings.Replace(nanoParams, `"n_layers":72`, `"n_layers":71`, 1),
		strings.Replace(smallParams, `"qk_rope_head_dim":64`, `"qk_rope_head_dim":32`, 1),
		strings.Replace(smallParams, `"num_experts_per_tok":4`, `"num_experts_per_tok":129`, 1),
		strings.Repeat(" ", maxMetadataBytes+1),
	} {
		if _, err := ReadConfig(strings.NewReader(raw)); err == nil {
			t.Fatal("expected invalid metadata")
		}
	}
	c, err := ReadConfig(strings.NewReader(smallParams))
	if err != nil {
		t.Fatal(err)
	}
	for _, args := range [][3]uint64{{0, 1, 2}, {1048577, 1, 2}, {1, 0, 2}, {1, 1, 3}, {1, math.MaxUint64, 2}} {
		if _, err := c.EstimateCache(args[0], args[1], args[2]); err == nil {
			t.Fatalf("accepted invalid arguments %v", args)
		}
	}
}

func TestWeightIndex(t *testing.T) {
	n, err := ReadWeightBytes(strings.NewReader(`{"metadata":{"total_size":1234},"weight_map":{"a":"part.safetensors"}}`))
	if err != nil || n != 1234 {
		t.Fatalf("%d, %v", n, err)
	}
	for _, raw := range []string{`{}`, `{"metadata":{"total_size":5},"weight_map":{"a":""}}`} {
		if _, err := ReadWeightBytes(strings.NewReader(raw)); err == nil {
			t.Fatal("expected invalid index")
		}
	}
}
