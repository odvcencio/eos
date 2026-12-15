package eosruntime

import (
	"fmt"
	"strings"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

func moeClassExpectedExpertBytes(packing backend.ExpertPacking, layers, experts, hidden, width int) int64 {
	perMatrix := func(rows, cols int) int64 {
		b := int64(packing.MatrixBytes(rows, cols))
		if gs := packing.GroupSize(); gs > 0 {
			b -= int64(rows*(cols/gs)) * 3
		}
		return b
	}
	perExpert := 2 * perMatrix(width, hidden)
	perExpert += perMatrix(hidden, width)
	return int64(layers) * int64(experts) * perExpert
}

func moeClassLoopedLayerTypesJSON() string {
	parts := make([]string, 0, 24)
	for i := 0; i < 24; i++ {
		if i%2 == 0 {
			parts = append(parts, "\"sliding_attention\"")
		} else {
			parts = append(parts, "\"full_attention\"")
		}
	}
	return strings.Join(parts, ",")
}

func TestMoEClassDetectRecurrentSparse(t *testing.T) {
	cfg := []byte(`{"model_type":"generic_text","hidden_size":1024,"num_hidden_layers":40,"hc_count":4,"linear_num_key_heads":16,"shared_expert_intermediate_size":1024,"layer_types":["linear_attention","indexed_attention"]}`)
	got, err := DetectMoEInferenceClass(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if got != InferenceClassRecurrentSparseMoE {
		t.Fatalf("class = %q, want %q", got, InferenceClassRecurrentSparseMoE)
	}
	wrapped := []byte("{\"text_config\":" + string(cfg) + "}")
	got, err = DetectMoEInferenceClass(wrapped)
	if err != nil {
		t.Fatal(err)
	}
	if got != InferenceClassRecurrentSparseMoE {
		t.Fatalf("wrapped class = %q, want %q", got, InferenceClassRecurrentSparseMoE)
	}
}

func TestMoEClassDetectLoopedHybrid(t *testing.T) {
	cfg := []byte(`{"model_type":"generic_text","hidden_size":1024,"num_hidden_layers":24,"loop_config":{"core_start":2,"core_end":10,"num_passes":3},"loop_layer_index_start":2,"loop_num_passes":3,"n_layers_per_attn_res_block":4,"sconv_kernel_size":4,"swa_num_attention_heads":8,"layer_types":["sliding_attention","full_attention"]}`)
	got, err := DetectMoEInferenceClass(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if got != InferenceClassLoopedHybridMoE {
		t.Fatalf("class = %q, want %q", got, InferenceClassLoopedHybridMoE)
	}
}

func TestMoEClassDetectUnknown(t *testing.T) {
	cfg := []byte(`{"model_type":"generic_text","hidden_size":1024,"num_hidden_layers":12}`)
	if _, err := DetectMoEInferenceClass(cfg); err == nil {
		t.Fatal("expected error for config without architectural markers")
	}
	if _, err := DetectMoEInferenceClass([]byte(`{}`)); err == nil {
		t.Fatal("expected error for empty config")
	}
}

func TestMoEClassPlanRecurrentSparse(t *testing.T) {
	cfg := []byte(`{"hidden_size":1024,"num_hidden_layers":40,"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"hc_count":4,"linear_num_key_heads":8,"vocab_size":32768,"num_key_value_heads":8,"head_dim":128,"layer_types":["linear_attention","indexed_attention"]}`)
	packing := backend.ExpertPacking("tq3")
	adapter := int64(1048576)
	budget, err := PlanMoEClassBudget(cfg, packing, 1, "q8", 4096, adapter)
	if err != nil {
		t.Fatal(err)
	}
	if budget.Class != InferenceClassRecurrentSparseMoE {
		t.Fatalf("class = %q, want %q", budget.Class, InferenceClassRecurrentSparseMoE)
	}
	if budget.PhysicalLayers != 40 || budget.LogicalLayers != 40 {
		t.Fatalf("layers = %d physical, %d logical, want 40 and 40", budget.PhysicalLayers, budget.LogicalLayers)
	}
	if budget.NumExperts != 256 || budget.ExpertsPerToken != 8 {
		t.Fatalf("experts = %d total, %d per token, want 256 and 8", budget.NumExperts, budget.ExpertsPerToken)
	}
	wantExpert := moeClassExpectedExpertBytes(packing, 40, 256, 1024, 512)
	if budget.ExpertBytes != wantExpert {
		t.Fatalf("expert bytes = %d, want %d", budget.ExpertBytes, wantExpert)
	}
	wantKV := int64(40) * int64(4096) * int64(2) * int64(8) * int64(128)
	if budget.KVCacheBytes != wantKV {
		t.Fatalf("kv bytes = %d, want %d", budget.KVCacheBytes, wantKV)
	}
	wantDense := int64(40) * (int64(4)*int64(1024)*int64(1024) + int64(3)*int64(1024)*int64(512)) * 9 / 16
	if budget.DenseQ4Bytes != wantDense {
		t.Fatalf("dense bytes = %d, want %d", budget.DenseQ4Bytes, wantDense)
	}
	wantVocab := int64(32768) * int64(1024) * 9 / 16
	if budget.VocabHeadQ4Bytes != wantVocab {
		t.Fatalf("vocab head bytes = %d, want %d", budget.VocabHeadQ4Bytes, wantVocab)
	}
	wantTotal := wantExpert + wantDense + wantVocab + wantKV + adapter
	if budget.TotalVRAMBytes != wantTotal {
		t.Fatalf("total bytes = %d, want %d", budget.TotalVRAMBytes, wantTotal)
	}
	if budget.AdapterBudgetBytes != adapter {
		t.Fatalf("adapter bytes = %d, want %d", budget.AdapterBudgetBytes, adapter)
	}
	if budget.RecommendedGPUClass != "12GB" {
		t.Fatalf("gpu class = %q, want 12GB for total %d", budget.RecommendedGPUClass, budget.TotalVRAMBytes)
	}
}

func TestMoEClassPlanLoopedHybrid(t *testing.T) {
	cfgText := fmt.Sprintf(`{"hidden_size":1024,"num_hidden_layers":24,"n_routed_experts":128,"num_experts_per_tok":6,"moe_intermediate_size":512,"vocab_size":32768,"unpadded_vocab_size":32000,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,"swa_num_attention_heads":8,"swa_num_key_value_heads":8,"swa_head_dim":128,"sliding_window_size":1024,"n_layers_per_attn_res_block":4,"sconv_kernel_size":4,"loop_layer_index_start":0,"loop_layer_index_end":24,"loop_num_passes":3,"loop_config":{"core_start":0,"core_end":24,"num_passes":3},"layer_types":[%s]}`, moeClassLoopedLayerTypesJSON())
	packing := backend.ExpertPacking("tq3")
	budget, err := PlanMoEClassBudget([]byte(cfgText), packing, 1, "q4", 4096, 0)
	if err != nil {
		t.Fatal(err)
	}
	if budget.Class != InferenceClassLoopedHybridMoE {
		t.Fatalf("class = %q, want %q", budget.Class, InferenceClassLoopedHybridMoE)
	}
	if budget.PhysicalLayers != 24 || budget.LogicalLayers != 72 {
		t.Fatalf("layers = %d physical, %d logical, want 24 and 72", budget.PhysicalLayers, budget.LogicalLayers)
	}
	if budget.NumExperts != 128 || budget.ExpertsPerToken != 6 {
		t.Fatalf("experts = %d total, %d per token, want 128 and 6", budget.NumExperts, budget.ExpertsPerToken)
	}
	wantExpert := moeClassExpectedExpertBytes(packing, 24, 128, 1024, 512)
	if budget.ExpertBytes != wantExpert {
		t.Fatalf("expert bytes = %d, want %d", budget.ExpertBytes, wantExpert)
	}
	wantKV := (int64(12)*int64(4096) + int64(12)*int64(1024)*int64(3)) * int64(2) * int64(8) * int64(128) * 9 / 16
	if budget.KVCacheBytes != wantKV {
		t.Fatalf("kv bytes = %d, want %d", budget.KVCacheBytes, wantKV)
	}
	wantTotal := budget.ExpertBytes + budget.DenseQ4Bytes + budget.VocabHeadQ4Bytes + budget.KVCacheBytes
	if budget.TotalVRAMBytes != wantTotal {
		t.Fatalf("total bytes = %d, want component sum %d", budget.TotalVRAMBytes, wantTotal)
	}
	limit := int64(23) * int64(1<<29)
	if budget.TotalVRAMBytes > limit {
		t.Fatalf("total bytes = %d, want at most %d for 12GB class", budget.TotalVRAMBytes, limit)
	}
	if budget.RecommendedGPUClass != "12GB" {
		t.Fatalf("gpu class = %q, want 12GB for total %d", budget.RecommendedGPUClass, budget.TotalVRAMBytes)
	}
}
