package grapheval

// The proof that models/nemotron_h.eos, compiled and run here, is the model
// that runtime/nemotronh.CPUModel runs, and that the comparison can fail.
//
// This file is in package grapheval, not grapheval_test, so it can read which
// experts a step chose.

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"m31labs.dev/eos/compiler/model"
	"m31labs.dev/eos/ir/graph"
	"m31labs.dev/eos/runtime/nemotronh"
	"m31labs.dev/eos/syntax"
)

const (
	// logitLimit is the largest difference allowed on any logit at any step.
	// The two agree exactly on arm64 and amd64 as long as neither fuses a
	// multiply and an add. A difference of 1e-6 ahead of an attention layer can
	// round a cached key or value to another f16 code, and grow past the limit.
	logitLimit = 1e-4
	// breakFloor is how far a deliberately broken model must be from the
	// reference, so that the break is not mistaken for rounding.
	breakFloor = 10 * logitLimit

	proofTokens  = 40
	proofContext = 64
)

func proofSource(t *testing.T) string {
	t.Helper()
	src, err := os.ReadFile("../../models/nemotron_h.eos")
	if err != nil {
		t.Fatal(err)
	}
	return string(src)
}

func tinyCheckpoint(t *testing.T, o nemotronh.TinyOptions) (string, nemotronh.NemotronHConfig) {
	t.Helper()
	dir := t.TempDir()
	cfg, err := nemotronh.WriteTinyCheckpoint(dir, o)
	if err != nil {
		t.Fatal(err)
	}
	return dir, cfg
}

func compileProgram(t *testing.T, src string, config []byte, w WeightSource) *Program {
	t.Helper()
	g, diags := model.Compile([]byte(src), config, model.Options{Context: proofContext})
	if len(diags) > 0 {
		t.Fatalf("compile:\n%s", syntax.DebugString(diags))
	}
	p, err := New(g, w)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// open compiles src against the checkpoint in dir and opens the reference on
// the same directory.
func open(t *testing.T, src, dir string) (*nemotronh.CPUModel, *Program) {
	t.Helper()
	config, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	ref, err := nemotronh.OpenCPUModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	w, err := OpenSafetensors(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { w.Close() })
	return ref, compileProgram(t, src, config, w)
}

// variedTokens returns n tokens of a vocabulary, the same for the same seed.
func variedTokens(seed int64, n, vocab int) []int {
	rng := rand.New(rand.NewSource(seed))
	out := make([]int, n)
	for i := range out {
		out[i] = rng.Intn(vocab)
	}
	return out
}

// topToken is the token with the largest logit. Of equal largest logits the
// lowest token wins. The two models must name the same token; there is no
// allowance for near ties.
func topToken(logits []float32) int {
	best := 0
	for i, v := range logits {
		if v > logits[best] {
			best = i
		}
	}
	return best
}

func requireFinite(t *testing.T, who string, step int, logits []float32) {
	t.Helper()
	for i, v := range logits {
		if f := float64(v); math.IsNaN(f) || math.IsInf(f, 0) {
			t.Fatalf("step %d: %s logit %d is %v", step, who, i, v)
		}
	}
}

type comparison struct {
	maxDiff    float64
	maxStep    int
	overStep   int // the first step over logitLimit, or -1
	topStep    int // the first step with different top tokens, or -1
	reference  [][]float32
	experts    map[int]int // how often each expert was chosen
	expertSums int         // expert layers in the graph
	choices    int         // experts chosen, counting repeats
	excluded   int         // choices from a group the router did not keep
}

func (c comparison) distinctExperts() []int {
	var ids []int
	for id := range c.experts {
		ids = append(ids, id)
	}
	slices.Sort(ids)
	return ids
}

// compare steps the reference and the program through the same tokens.
func compare(t *testing.T, ref *nemotronh.CPUModel, p *Program, tokens []int, experts int) comparison {
	t.Helper()
	c := comparison{overStep: -1, topStep: -1, experts: map[int]int{}}
	ref.Reset()
	state := p.NewState()
	for step, token := range tokens {
		// run leaves the state alone; it is here only to see the expert ids.
		vals, err := p.run(state, token)
		if err != nil {
			t.Fatalf("step %d: %v", step, err)
		}
		c.expertSums = 0
		var keep []bool // the expert groups the latest router kept
		for id, n := range p.g.Nodes {
			if n.Op == graph.OpMaskOf {
				keep = vals[id].b
			}
			if n.Op != graph.OpExpertSum {
				continue
			}
			c.expertSums++
			ids := vals[n.In[0]].i
			size := int(p.g.Nodes[n.In[0]].Type.Shape[0].Size)
			if len(ids) != size || len(keep) == 0 {
				t.Fatalf("step %d: %d expert ids and %d groups", step, len(ids), len(keep))
			}
			for _, e := range ids {
				c.experts[int(e)]++
				c.choices++
				if !keep[int(e)/(experts/len(keep))] {
					c.excluded++
				}
			}
		}

		want, err := ref.StepToken(token)
		if err != nil {
			t.Fatalf("step %d: reference: %v", step, err)
		}
		got, err := p.Step(state, token)
		if err != nil {
			t.Fatalf("step %d: %v", step, err)
		}
		if len(got) != len(want) || len(want) == 0 {
			t.Fatalf("step %d: %d logits, reference has %d", step, len(got), len(want))
		}
		requireFinite(t, "reference", step, want)
		requireFinite(t, "program", step, got)
		for i := range want {
			d := math.Abs(float64(got[i]) - float64(want[i]))
			if d > c.maxDiff {
				c.maxDiff, c.maxStep = d, step
			}
			if d > logitLimit && c.overStep < 0 {
				c.overStep = step
			}
		}
		if topToken(got) != topToken(want) && c.topStep < 0 {
			c.topStep = step
		}
		c.reference = append(c.reference, want)
	}
	return c
}

func (c comparison) require(t *testing.T) {
	t.Helper()
	t.Logf("largest logit difference %.3g (step %d of %d)", c.maxDiff, c.maxStep, len(c.reference))
	if c.overStep >= 0 {
		t.Errorf("logits differ by more than %g from step %d; largest %.3g", logitLimit, c.overStep, c.maxDiff)
	}
	if c.topStep >= 0 {
		t.Errorf("different top token from step %d", c.topStep)
	}
}

func maxLogitDiff(a, b [][]float32) float64 {
	var m float64
	for s := range a {
		for i := range a[s] {
			m = max(m, math.Abs(float64(a[s][i])-float64(b[s][i])))
		}
	}
	return m
}

// Each layer kind alone, so a fault is placed before the whole model is tried.
func TestNemotronOneLayerMatchesReference(t *testing.T) {
	src := proofSource(t)
	for _, tc := range []struct {
		name, pattern string
		groups        int
	}{
		{"mamba2", "M", 1},
		{"experts", "E", 1},
		{"experts two groups", "E", 2},
		{"attention", "*", 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir, cfg := tinyCheckpoint(t, nemotronh.TinyOptions{Seed: 12345, Pattern: tc.pattern, Groups: tc.groups})
			ref, p := open(t, src, dir)
			// The repeated token shows whether history reaches the logits.
			tokens := append(variedTokens(1, 15, cfg.VocabSize), 0)
			tokens[len(tokens)-1] = tokens[0]
			c := compare(t, ref, p, tokens, cfg.NRoutedExperts)
			c.require(t)
			repeated := maxLogitDiff(c.reference[:1], c.reference[len(c.reference)-1:])
			if stateful := tc.pattern != "E"; stateful != (repeated > logitLimit) {
				t.Errorf("the same token first and last differs by %.3g; layer keeps history: %t", repeated, stateful)
			}
		})
	}
}

func TestNemotronMatchesReference(t *testing.T) {
	src := proofSource(t)
	for _, seed := range []int64{12345, 54321, 7} {
		for _, groups := range []int{1, 2} {
			t.Run(fmt.Sprintf("seed %d, expert groups 1 of %d", seed, groups), func(t *testing.T) {
				dir, cfg := tinyCheckpoint(t, nemotronh.TinyOptions{Seed: seed, Groups: groups, TopkGroups: 1})
				ref, p := open(t, src, dir)
				c := compare(t, ref, p, variedTokens(seed, proofTokens, cfg.VocabSize), cfg.NRoutedExperts)
				c.require(t)

				ids := c.distinctExperts()
				t.Logf("experts chosen %v, times %v", ids, c.experts)
				if c.expertSums == 0 || len(ids) < cfg.NRoutedExperts*3/4 {
					t.Errorf("only %d of %d experts chosen, in %d expert layers", len(ids), cfg.NRoutedExperts, c.expertSums)
				}
				if groups > 1 {
					if half := cfg.NRoutedExperts / groups; ids[0] >= half || ids[len(ids)-1] < half {
						t.Errorf("experts %v come from one group only", ids)
					}
					// With the writer's small biases a kept group always
					// outscores the zeros of an excluded one.
					if c.excluded > 0 {
						t.Errorf("%d choices left the one kept group", c.excluded)
					}
				}
			})
		}
	}
}

// distinct is the second set of tiny sizes, with three expert groups and each
// layer kind twice, attention not last.
func distinct(seed int64) nemotronh.TinyOptions {
	return nemotronh.TinyOptions{Seed: seed, DistinctSizes: true, Groups: 3, TopkGroups: 1, Pattern: "ME*M*E"}
}

// With the default sizes many roles have the same size, so a dimension or a
// count taken from the wrong role still fits.
func TestNemotronDistinctSizesMatchReference(t *testing.T) {
	src := proofSource(t)
	for _, seed := range []int64{12345, 54321, 7} {
		t.Run(fmt.Sprintf("seed %d", seed), func(t *testing.T) {
			dir, cfg := tinyCheckpoint(t, distinct(seed))
			if derived := cfg.HiddenSize / cfg.NumAttentionHeads; derived == cfg.HeadDim || cfg.NGroups == cfg.NumKeyValueHeads {
				t.Fatalf("sizes do not tell the roles apart: %+v", cfg)
			}
			ref, p := open(t, src, dir)
			c := compare(t, ref, p, variedTokens(seed, proofTokens, cfg.VocabSize), cfg.NRoutedExperts)
			c.require(t)
			ids := c.distinctExperts()
			t.Logf("%d of %d experts chosen", len(ids), cfg.NRoutedExperts)
			if c.expertSums != 2 || len(ids) < cfg.NRoutedExperts*3/4 {
				t.Errorf("only %d of %d experts chosen, in %d expert layers", len(ids), cfg.NRoutedExperts, c.expertSums)
			}
		})
	}
}

// Keeping two of three expert groups, or all of them, is not keeping one.
func TestNemotronKeptGroupsMatchReference(t *testing.T) {
	src := proofSource(t)
	var previous [][]float32
	for _, topk := range []int{1, 2, 0} {
		t.Run(fmt.Sprintf("topk_group %d", topk), func(t *testing.T) {
			dir, cfg := tinyCheckpoint(t, distinct(12345))
			editConfig(t, dir, map[string]any{"topk_group": topk})
			ref, p := open(t, src, dir)
			c := compare(t, ref, p, variedTokens(3, proofTokens, cfg.VocabSize), cfg.NRoutedExperts)
			c.require(t)
			if previous != nil {
				moved := maxLogitDiff(previous, c.reference)
				t.Logf("keeping differently moves the reference logits by %.3g", moved)
				if moved <= breakFloor {
					t.Errorf("reference moved by %.3g only", moved)
				}
			}
			previous = c.reference
		})
	}
}

// Gate biases far below zero make every score in a kept group negative, so the
// zeros that fill the excluded groups win.
const sinkingBias = -10

func TestNemotronExcludedExpertsCanBeChosen(t *testing.T) {
	o := distinct(12345)
	o.GateBiasShift = sinkingBias
	dir, cfg := tinyCheckpoint(t, o)
	ref, p := open(t, proofSource(t), dir)
	c := compare(t, ref, p, variedTokens(4, proofTokens, cfg.VocabSize), cfg.NRoutedExperts)
	c.require(t)
	t.Logf("%d of %d choices come from excluded groups", c.excluded, c.choices)
	if c.excluded != c.choices || c.choices == 0 {
		t.Errorf("%d of %d choices come from excluded groups, want all", c.excluded, c.choices)
	}
}

// editConfig rewrites keys of the checkpoint's config.json. Every key must be
// there already, so a misspelt one cannot silently do nothing.
func editConfig(t *testing.T, dir string, changes map[string]any) {
	t.Helper()
	path := filepath.Join(dir, "config.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var config map[string]any
	if err := json.Unmarshal(raw, &config); err != nil {
		t.Fatal(err)
	}
	for key, value := range changes {
		if _, ok := config[key]; !ok {
			t.Fatalf("config.json has no key %q", key)
		}
		config[key] = value
	}
	if raw, err = json.Marshal(config); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		t.Fatal(err)
	}
}

// Values that make the model or the reference fall back to something else, or
// turn a part off.
func TestNemotronConfigFallbacksMatchReference(t *testing.T) {
	src := proofSource(t)
	options := nemotronh.TinyOptions{Seed: 12345}
	dir, cfg := tinyCheckpoint(t, options)
	tokens := variedTokens(2, proofTokens, cfg.VocabSize)
	ref, p := open(t, src, dir)
	base := compare(t, ref, p, tokens, cfg.NRoutedExperts)
	base.require(t)

	for _, tc := range []struct {
		name    string
		changes map[string]any
		// changes the logits: without this a case could pass while the edit
		// has no effect.
		matters bool
	}{
		{"layer_norm_epsilon 0, norm_eps 0.01", map[string]any{"layer_norm_epsilon": 0, "norm_eps": 0.01}, true},
		{"layer_norm_epsilon 0.01, norm_eps 0.5", map[string]any{"layer_norm_epsilon": 0.01, "norm_eps": 0.5}, true},
		{"both epsilons 0", map[string]any{"layer_norm_epsilon": 0, "norm_eps": 0}, false},
		{"head_dim 0", map[string]any{"head_dim": 0}, false},
		{"n_group 0", map[string]any{"n_group": 0, "topk_group": 1}, false},
		{"n_group -1", map[string]any{"n_group": -1, "topk_group": 1}, false},
		{"norm_topk_prob false", map[string]any{"norm_topk_prob": false}, true},
		{"use_conv_bias false", map[string]any{"use_conv_bias": false}, true},
		{"upper time step limit 0.1", map[string]any{"time_step_limit": []any{0, 0.1}}, true},
		// An upper limit of 0 means none, so only the lower one acts.
		{"lower time step limit 0.5", map[string]any{"time_step_limit": []any{0.5, 0}}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir, _ := tinyCheckpoint(t, options)
			editConfig(t, dir, tc.changes)
			ref, p := open(t, src, dir)
			c := compare(t, ref, p, tokens, cfg.NRoutedExperts)
			c.require(t)

			changed := maxLogitDiff(base.reference, c.reference)
			t.Logf("the edit moves the reference logits by %.3g", changed)
			if tc.matters != (changed > logitLimit) {
				t.Errorf("reference moved by %.3g, want an effect: %t", changed, tc.matters)
			}

			// An epsilon of 1e-5 against none is too small to see in the
			// logits, so read it from the graph as well.
			parsed, err := nemotronh.LoadConfigFile(filepath.Join(dir, "config.json"))
			if err != nil {
				t.Fatal(err)
			}
			norms := 0
			for _, n := range p.g.Nodes {
				if n.Op != graph.OpRMSNorm {
					continue
				}
				norms++
				if want := parsed.EffectiveRMSNormEps(); n.Attr.Eps != want {
					t.Errorf("line %d: rms_norm epsilon %g, reference uses %g", n.Pos.Line, n.Attr.Eps, want)
				}
			}
			if norms == 0 {
				t.Error("no rms_norm in the graph")
			}
		})
	}
}

// replaceOnce replaces old, which must occur exactly once, so a break cannot
// stop breaking when the model file changes.
func replaceOnce(t *testing.T, src, old, new string) string {
	t.Helper()
	if n := strings.Count(src, old); n != 1 {
		t.Fatalf("%q occurs %d times in the model, want 1", old, n)
	}
	return strings.Replace(src, old, new, 1)
}

// The comparison above is worth something only if a wrong model fails it.
func TestNemotronComparisonCatchesBrokenModels(t *testing.T) {
	src := proofSource(t)

	// The tiled order is written for the tiny model's two heads per group.
	tiled := src
	for name, bounds := range map[string]string{
		"b": "inter:inter + gs",
		"c": "inter + gs:conv_dim",
	} {
		rows := "reshape(a[" + bounds + "], [cfg.groups, cfg.S])"
		tiled = replaceOnce(t, tiled,
			"let "+name+" = repeat("+rows+", per_group, axis = 0)",
			"let "+name+" = concat("+rows+", "+rows+", axis = 0)")
	}

	defaults := nemotronh.TinyOptions{Seed: 12345, TopkGroups: 1}
	twoGroups := defaults
	twoGroups.Groups = 2
	sinking := distinct(12345)
	sinking.GateBiasShift = sinkingBias
	const keptGroups = "const topk_groups = if cfg.topk_group > 0 { cfg.topk_group } else { n_group }"

	for _, tc := range []struct {
		name, source string
		options      nemotronh.TinyOptions
		config       map[string]any // edits to config.json
	}{
		{"no routed_scale", replaceOnce(t, src, "probs * cfg.routed_scale", "probs"), defaults, nil},
		{"tiled instead of repeated", tiled, defaults, nil},
		{"no group mask", replaceOnce(t, src,
			"let allowed = where(reshape(keep, [n_group, 1]), choice, 0.0)",
			"let allowed = choice"), twoGroups, nil},
		{"excluded groups -inf", replaceOnce(t, src, "choice, 0.0)", "choice, -inf)"), sinking, nil},
		{"attention scaled by H / q_heads", replaceOnce(t, src,
			"const attn_scale = 1.0 / sqrt(attn_dim)",
			"const attn_scale = 1.0 / sqrt(cfg.H * 1.0 / cfg.q_heads)"), distinct(12345), nil},
		{"one group kept, topk_group 2", replaceOnce(t, src, keptGroups, "const topk_groups = 1"),
			distinct(12345), map[string]any{"topk_group": 2}},
		{"one group kept, topk_group 0", replaceOnce(t, src, keptGroups, "const topk_groups = 1"),
			distinct(12345), map[string]any{"topk_group": 0}},
		{"norm_eps preferred", replaceOnce(t, src,
			"if cfg.ln_eps > 0 { cfg.ln_eps } else {\n    if cfg.norm_eps > 0 { cfg.norm_eps } else { 1e-5 }",
			"if cfg.norm_eps > 0 { cfg.norm_eps } else {\n    if cfg.ln_eps > 0 { cfg.ln_eps } else { 1e-5 }"),
			defaults, map[string]any{"layer_norm_epsilon": 0.01, "norm_eps": 0.5}},
		{"Mamba2 norm grouped by key heads", replaceOnce(t, src, "groups = cfg.groups", "groups = cfg.kv_heads"),
			distinct(12345), nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir, cfg := tinyCheckpoint(t, tc.options)
			if per := cfg.MambaNumHeads / cfg.NGroups; tc.source == tiled && per != 2 {
				t.Fatalf("%d heads per group; the tiled source is written for 2", per)
			}
			if tc.config != nil {
				editConfig(t, dir, tc.config)
			}
			tokens := variedTokens(12345, proofTokens, cfg.VocabSize)
			// The unbroken model passes on this checkpoint, so what follows
			// is the break's doing.
			ref, p := open(t, src, dir)
			compare(t, ref, p, tokens, cfg.NRoutedExperts).require(t)

			ref, p = open(t, tc.source, dir)
			c := compare(t, ref, p, tokens, cfg.NRoutedExperts)
			t.Logf("broken: largest logit difference %.3g; over %g from step %d; top token differs from step %d",
				c.maxDiff, logitLimit, c.overStep, c.topStep)
			if c.maxDiff <= breakFloor {
				t.Errorf("the broken model is within %.3g of the reference, want more than %g", c.maxDiff, breakFloor)
			}
		})
	}
}

// The state sizes of the full model, against the reference's estimate. The
// estimate's matching figures assume FP32 Mamba2 state (MambaSSMBytesFP32 and
// MambaConvBytesFP32) and FP16 attention keys and values (KVBytesPerTokFP16).
// Its FP16 Mamba and Q4 cache figures describe layouts this model does not
// declare. No weights are loaded: the graph alone holds the state sizes.
func TestNemotronFullSizeStateMatchesEstimate(t *testing.T) {
	cfg := nemotronh.DefaultCascade3Config()
	// +Inf does not marshal; the reference reads 0 as no upper limit.
	cfg.TimeStepLimit[1] = 0
	raw, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	parsed, err := nemotronh.ParseConfigJSON(raw)
	if err != nil {
		t.Fatal(err)
	}
	g, diags := model.Compile([]byte(proofSource(t)), raw, model.Options{Context: proofContext})
	if len(diags) > 0 {
		t.Fatalf("compile:\n%s", syntax.DebugString(diags))
	}

	layers := 0
	for _, param := range g.Params {
		var i int
		if _, err := fmt.Sscanf(param.Name, "backbone.layers.%d.", &i); err == nil && strings.HasSuffix(param.Name, ".norm.weight") && !strings.Contains(param.Name, ".mixer.") {
			layers++
		}
	}
	if layers != 52 || len(parsed.LayersBlockType) != 52 {
		t.Fatalf("%d layers in the graph and %d in the config, want 52", layers, len(parsed.LayersBlockType))
	}

	// Bytes of each state by name and layer; for an append state, per token.
	bytes := map[string]map[int]int64{}
	for _, s := range g.States {
		name, index, ok := strings.Cut(s.Name, "[")
		var layer int
		if _, err := fmt.Sscanf(index, "%d]", &layer); !ok || err != nil {
			t.Fatalf("state %q has no layer index", s.Name)
		}
		wantKind, wantType, wantAppend := nemotronh.LayerMamba, graph.F32, false
		switch name {
		case "conv", "ssm":
		case "kv_k", "kv_v":
			wantKind, wantType, wantAppend = nemotronh.LayerAttention, graph.F16, true
		default:
			t.Fatalf("unexpected state %q", s.Name)
		}
		if parsed.LayersBlockType[layer] != wantKind || s.Type.DType != wantType || s.Append != wantAppend {
			t.Fatalf("state %q: %v, append %t, on a %s layer", s.Name, s.Type, s.Append, parsed.LayersBlockType[layer])
		}
		dims := s.Type.Shape
		if s.Append {
			if dims[0].Size != proofContext || !dims[0].Bounded {
				t.Fatalf("state %q: %v, want a first axis bounded by %d", s.Name, s.Type, proofContext)
			}
			dims = dims[1:]
		}
		size := int64(4)
		if wantType == graph.F16 {
			size = 2
		}
		for _, d := range dims {
			size *= int64(d.Size)
		}
		if bytes[name] == nil {
			bytes[name] = map[int]int64{}
		}
		if _, twice := bytes[name][layer]; twice {
			t.Fatalf("state %q is declared twice", s.Name)
		}
		bytes[name][layer] = size
	}

	estimate := parsed.EstimateStateMemory()
	var total int64
	for _, row := range []struct {
		name           string
		states         []string
		layers         int
		estimatedBytes int64
	}{
		{"Mamba2 SSM, FP32", []string{"ssm"}, estimate.MambaLayers, estimate.MambaSSMBytesFP32},
		{"Mamba2 convolution, FP32", []string{"conv"}, estimate.MambaLayers, estimate.MambaConvBytesFP32},
		{"attention keys and values per token, FP16", []string{"kv_k", "kv_v"}, estimate.AttentionLayers, estimate.KVBytesPerTokFP16},
	} {
		var got int64
		for _, name := range row.states {
			if len(bytes[name]) != row.layers {
				t.Errorf("%s: %d layers hold %q, estimate has %d", row.name, len(bytes[name]), name, row.layers)
			}
			for _, b := range bytes[name] {
				got += b
			}
		}
		total += got
		t.Logf("%s: %d layers, %d bytes; estimate %d bytes", row.name, row.layers, got, row.estimatedBytes)
		if got != row.estimatedBytes || got == 0 {
			t.Errorf("%s: %d bytes, estimate has %d", row.name, got, row.estimatedBytes)
		}
	}
	if want := estimate.MambaTotalBytesFP32 + estimate.KVBytesPerTokFP16; total != want {
		t.Errorf("all state at one token: %d bytes, estimate has %d", total, want)
	}
	t.Logf("all state at one token: %d bytes", total)
}

// The evaluator's dot product must round as the reference's LinearF32 does on
// every machine. a*a rounds to 1+2^-11, so taking that from a*a leaves 0, or
// 2^-24 when arm64 fuses the multiply and the add.
func TestMatMulIsNotFused(t *testing.T) {
	a := float32(1 + 1.0/(1<<12))
	got, err := matmul(tensor{shape: []int{1, 2}, f: []float32{-1, a}},
		tensor{shape: []int{2}, f: []float32{1 + 1.0/(1<<11), a}})
	if err != nil {
		t.Fatal(err)
	}
	if got.f[0] != 0 {
		t.Errorf("matmul = %g, want 0: a multiply and an add were fused", got.f[0])
	}
}
