package grapheval_test

import (
	"encoding/json"
	"maps"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"m31labs.dev/eos/compiler/model"
	"m31labs.dev/eos/runtime/nemotronh"
	"m31labs.dev/eos/syntax"
)

const nemotronSource = "../../models/nemotron_h.eos"

func parseNemotron(t *testing.T) *syntax.File {
	t.Helper()
	src, err := os.ReadFile(nemotronSource)
	if err != nil {
		t.Fatal(err)
	}
	file, diags := syntax.Parse("nemotron_h", src)
	if len(diags) > 0 {
		t.Fatalf("%s:\n%s", nemotronSource, syntax.DebugString(diags))
	}
	return file
}

func TestNemotronSourceParses(t *testing.T) {
	parseNemotron(t)
}

// fullNemotronConfig sets every key the model reads to a value that differs
// from its default, so a field bound to the wrong key is noticed. Removing any
// one key must still leave a config the reference accepts, so the layer count
// stays at the default 52; topk_group 0 stands for "every group".
func fullNemotronConfig() map[string]any {
	return map[string]any{
		"hidden_size":                         128,
		"vocab_size":                          100,
		"num_hidden_layers":                   52,
		"hybrid_override_pattern":             strings.Repeat("ME*M", 13),
		"layer_norm_epsilon":                  1e-6,
		"norm_eps":                            1e-7,
		"mamba_num_heads":                     16,
		"mamba_head_dim":                      32,
		"ssm_state_size":                      8,
		"n_groups":                            4,
		"conv_kernel":                         3,
		"use_conv_bias":                       false,
		"time_step_limit":                     []any{0.5, 20},
		"n_routed_experts":                    16,
		"num_experts_per_tok":                 4,
		"moe_intermediate_size":               64,
		"moe_shared_expert_intermediate_size": 96,
		"n_group":                             4,
		"topk_group":                          0,
		"norm_topk_prob":                      false,
		"routed_scaling_factor":               1.5,
		"num_attention_heads":                 8,
		"num_key_value_heads":                 4,
		"head_dim":                            24,
	}
}

// checkNemotronBinding binds config with the model's config declaration and
// compares every field with what the Go reference reads from the same JSON.
func checkNemotronBinding(t *testing.T, decl *syntax.ConfigDecl, config map[string]any) {
	t.Helper()
	raw, err := json.Marshal(config)
	if err != nil {
		t.Fatal(err)
	}
	ref, err := nemotronh.ParseConfigJSON(raw)
	if err != nil {
		t.Fatalf("reference rejects %s: %v", raw, err)
	}
	got, diags := model.BindConfig(decl, raw)
	if len(diags) > 0 {
		t.Fatalf("BindConfig:\n%s", syntax.DebugString(diags))
	}

	ints := map[string]int{
		"H": ref.HiddenSize, "V": ref.VocabSize, "layers": ref.NumHiddenLayers,
		"heads": ref.MambaNumHeads, "head_dim": ref.MambaHeadDim, "S": ref.SSMStateSize,
		"groups": ref.NGroups, "K": ref.ConvKernel,
		"n_experts": ref.NRoutedExperts, "top_k": ref.NumExpertsPerTok,
		"expert_dim": ref.MoeIntermediateSize, "shared_dim": ref.MoeSharedExpertIntermediateSize,
		"n_group_raw": ref.NGroup, "topk_group": ref.TopkGroup,
		"q_heads": ref.NumAttentionHeads, "kv_heads": ref.NumKeyValueHeads, "attn_dim_raw": ref.HeadDim,
	}
	bools := map[string]bool{"conv_bias": ref.UseConvBias, "norm_topk_prob": ref.NormTopkProb}
	lo, hi := ref.EffectiveTimeStepLimit()
	letters := map[nemotronh.LayerType]string{
		nemotronh.LayerMamba: "M", nemotronh.LayerMoE: "E", nemotronh.LayerAttention: "A",
	}

	for _, field := range decl.Fields {
		v, ok := got[field.Name]
		if !ok {
			t.Errorf("%s: not bound", field.Name)
			continue
		}
		if want, ok := ints[field.Name]; ok {
			have := v.Int
			// The model's topk_groups constant and the reference both read a
			// value that is not positive as every group.
			if field.Name == "topk_group" && have <= 0 {
				have = got["n_group_raw"].Int
			}
			if v.Kind != model.Int || have != int64(want) {
				t.Errorf("%s = %+v, reference has %d", field.Name, v, want)
			}
			continue
		}
		if want, ok := bools[field.Name]; ok {
			if v.Kind != model.Bool || v.Bool != want {
				t.Errorf("%s = %+v, reference has %t", field.Name, v, want)
			}
			continue
		}
		switch field.Name {
		case "ln_eps":
			if v.Kind != model.Float || v.Float != ref.LayerNormEpsilon {
				t.Errorf("ln_eps = %+v, reference has %g", v, ref.LayerNormEpsilon)
			}
		case "norm_eps":
			if v.Kind != model.Float || v.Float != ref.NormEps {
				t.Errorf("norm_eps = %+v, reference has %g", v, ref.NormEps)
			}
		case "routed_scale":
			if v.Kind != model.Float || v.Float != ref.RoutedScalingFactor {
				t.Errorf("routed_scale = %+v, reference has %g", v, ref.RoutedScalingFactor)
			}
		case "dt":
			if v.Kind != model.List || len(v.List) != 2 {
				t.Errorf("dt = %+v", v)
				continue
			}
			// As the model's dt_hi constant does.
			upper := v.List[1].Float
			if upper <= 0 {
				upper = math.Inf(1)
			}
			if float32(v.List[0].Float) != lo || float32(upper) != hi {
				t.Errorf("dt = [%g, %g], reference has [%g, %g]", v.List[0].Float, upper, lo, hi)
			}
		case "kinds":
			var have, want []string
			for _, k := range v.List {
				have = append(have, k.Str)
			}
			for _, k := range ref.LayersBlockType {
				want = append(want, letters[k])
			}
			if v.Kind != model.Pattern || !slices.Equal(have, want) {
				t.Errorf("kinds = %v, reference has %v", have, want)
			}
		default:
			t.Errorf("config field %q is not checked against the reference", field.Name)
		}
	}
}

func nemotronConfigDecl(t *testing.T) *syntax.ConfigDecl {
	t.Helper()
	for _, d := range parseNemotron(t).Decls {
		if c, ok := d.(*syntax.ConfigDecl); ok {
			return c
		}
	}
	t.Fatal("no config declaration")
	return nil
}

// Zero and negative values select a fallback in the model's constants, so
// binding must hand them over unchanged rather than apply the default.
func TestNemotronConfigKeepsFallbackValues(t *testing.T) {
	decl := nemotronConfigDecl(t)
	for _, value := range []int{0, -1} {
		raw, err := json.Marshal(map[string]any{
			"layer_norm_epsilon": value,
			"norm_eps":           value,
			"head_dim":           value,
			"n_group":            value,
		})
		if err != nil {
			t.Fatal(err)
		}
		got, diags := model.BindConfig(decl, raw)
		if len(diags) > 0 {
			t.Fatalf("BindConfig:\n%s", syntax.DebugString(diags))
		}
		for _, name := range []string{"ln_eps", "norm_eps"} {
			if v, ok := got[name]; !ok || v.Kind != model.Float || v.Float != float64(value) {
				t.Errorf("%s = %+v, JSON has %d", name, v, value)
			}
		}
		for _, name := range []string{"attn_dim_raw", "n_group_raw"} {
			if v, ok := got[name]; !ok || v.Kind != model.Int || v.Int != int64(value) {
				t.Errorf("%s = %+v, JSON has %d", name, v, value)
			}
		}
	}
}

func TestNemotronConfigDefaultsMatchReference(t *testing.T) {
	decl := nemotronConfigDecl(t)
	full := fullNemotronConfig()
	var keys []string
	for _, field := range decl.Fields {
		keys = append(keys, field.Key)
		// The reference has a default for every key.
		if field.Default == nil {
			t.Errorf("%s has no default", field.Name)
		}
	}
	slices.Sort(keys)
	if want := slices.Sorted(maps.Keys(full)); !slices.Equal(keys, want) {
		t.Fatalf("config keys\n  %v\nfull test config\n  %v", keys, want)
	}

	check := func(name string, config map[string]any) {
		t.Run(name, func(t *testing.T) { checkNemotronBinding(t, decl, config) })
	}
	with := func(changes map[string]any) map[string]any {
		config := maps.Clone(full)
		maps.Copy(config, changes)
		return config
	}
	check("full", full)
	check("empty", map[string]any{})
	for _, key := range keys {
		config := maps.Clone(full)
		delete(config, key)
		check("without "+key, config)
	}
	check("three layers", with(map[string]any{"num_hidden_layers": 3, "hybrid_override_pattern": "ME*"}))
	for name, limit := range map[string]any{
		"limit null":        nil,
		"upper limit inf":   []any{0.25, "inf"},
		"upper limit null":  []any{0.25, nil},
		"upper limit zero":  []any{0.25, 0},
		"upper limit below": []any{0.25, -1},
		"both limits null":  []any{nil, nil},
	} {
		check(name, with(map[string]any{"time_step_limit": limit}))
	}
}
