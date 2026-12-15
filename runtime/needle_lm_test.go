package eosruntime

import (
	"bytes"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func newTestNeedleLM(t *testing.T) *NeedleLM {
	t.Helper()
	src, _ := createSyntheticHFModelDir(t, "llama", false, false, true)
	path := filepath.Join(src, "tokenizer.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	raw = bytes.ReplaceAll(raw, []byte("fim_prefix"), []byte("user"))
	raw = bytes.ReplaceAll(raw, []byte("fim_middle"), []byte("assistant"))
	if err = os.WriteFile(path, raw, 0644); err != nil {
		t.Fatal(err)
	}
	file := filepath.Join(t.TempDir(), "base.mll")
	if _, err = eosLMTestImport(src, file); err != nil {
		t.Fatal(err)
	}
	base, err := LoadPretrainedLMPackage(file)
	if err != nil {
		t.Fatal(err)
	}
	m, err := NewNeedleLM(base)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func eosLMTestImport(src, path string) (PretrainedLMImportReport, error) {
	return ImportPretrainedLMFromDir(PretrainedLMImportOptions{SourceDir: src, OutPath: path,
		ModelName: "test-needle-lm", WeightFormat: WeightFormatQ4, GroupSize: 16})
}

func testTokenPlugin(t *testing.T, m *NeedleLM, id string, word byte) *NeedlePackage {
	t.Helper()
	cfg := m.base.Config
	spec := NeedleSpec{ID: id, Name: id, BaseModel: "sha256:" + m.base.IdentitySHA256,
		BaseGeometryHash: DecoderConfigGeometryHash(cfg), Rank: 2, Alpha: 4,
		TokenGate: &NeedleTokenGate{Version: 1, Bias: -4, Threshold: .5,
			Weights: []NeedleTokenWeight{{uint64(word) + 1, 8}}}}
	pkg, err := QuantizeNeedleFromF32(spec, map[string][]float32{
		"layer.0.q_proj.lora_A": make([]float32, cfg.HiddenSize*2),
		"layer.0.q_proj.lora_B": make([]float32, cfg.HiddenSize*2),
	}, WeightFormatQ8, 16)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), id+".needle")
	if err = SaveNeedleFile(path, pkg); err != nil {
		t.Fatal(err)
	}
	pkg, err = LoadNeedleFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return pkg
}

func TestNeedleLMFeatures(t *testing.T) {
	keys := needleLMFeatures([]int32{0, 3, 0, 3})
	if !reflect.DeepEqual(keys, []uint64{1, 4, (1 << 32) | 4, (4 << 32) | 1}) {
		t.Fatal(keys)
	}
	g := NeedleTokenGate{Version: 1, Threshold: .7, Bias: -1, Weights: []NeedleTokenWeight{{1, 1}, {(1 << 32) | 4, 2}}}
	if err := g.Validate(4); err != nil {
		t.Fatal(err)
	}
	if s := g.score(keys); math.Abs(s-.8807970779778823) > 1e-10 {
		t.Fatal(s)
	}
	for _, bad := range [][]NeedleTokenWeight{nil, {{0, 1}}, {{5, 1}}, {{1 << 32, 1}}, {{(5 << 32) | 1, 1}}, {{1, math.NaN()}}, {{1, 0}, {1, 2}}, {{2, 3}, {1, 4}}} {
		g.Weights = bad
		if g.Validate(4) == nil {
			t.Fatalf("accepted %v", bad)
		}
	}
}

func TestNeedleLMMixAndDetach(t *testing.T) {
	m := newTestNeedleLM(t)
	for _, id := range []string{"z", "x", "y"} {
		if err := m.Install(testTokenPlugin(t, m, id, id[0])); err != nil {
			t.Fatal(err)
		}
	}
	for _, tt := range []struct {
		question, use string
		want          []NeedleLMSelection
	}{
		{"No", "", []NeedleLMSelection{}},
		{"xyz", "base", []NeedleLMSelection{}},
		{"X", "", []NeedleLMSelection{{"x", 1}}},
		{"XyZ", "auto", []NeedleLMSelection{{"x", .5}, {"y", .5}}},
		{"test", "z:3,x:1", []NeedleLMSelection{{"z", .75}, {"x", .25}}},
	} {
		res, err := m.Answer(NeedleLMRequest{Question: tt.question, Context: "xyz", Use: tt.use, MaxTokens: 3})
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(res.Active, tt.want) || res.StopReason == "" {
			t.Fatalf("%+v: %+v", tt, res)
		}
		if len(m.base.Model.ActiveLoRA()) != 0 {
			t.Fatal("stale adapters")
		}
	}
	m.Remove("x")
	r, err := m.Answer(NeedleLMRequest{Question: "x", RouteOnly: true})
	if err != nil || len(r.Active) != 0 || r.GeneratedTokens != 0 {
		t.Fatalf("%+v %v", r, err)
	}
	for _, bad := range []string{"x", "y,y", "z:NaN", "z:0", "z:Inf", "z:-1", "y:", "y,z,y"} {
		if _, err := m.Answer(NeedleLMRequest{Question: "x", Use: bad}); err == nil {
			t.Fatalf("accepted %q", bad)
		}
	}
}

func TestNeedleLMDocumentGate(t *testing.T) {
	m := newTestNeedleLM(t)
	for _, id := range []string{"x", "y", "z"} {
		pkg := testTokenPlugin(t, m, id, id[0])
		pkg.Spec.TokenGate.RequiresContext = id == "x"
		if err := m.Install(pkg); err != nil {
			t.Fatal(err)
		}
	}
	var score float64
	for _, tc := range []struct{ passage, use, first string }{
		{"", "", "y"}, {"  \t\n", "auto", "y"}, {"unrelated", "auto", "x"}, {"xyz", "auto", "x"}, {"", "x", "x"},
	} {
		r, err := m.Answer(NeedleLMRequest{Question: "xyz", Context: tc.passage, Use: tc.use, RouteOnly: true})
		if err != nil || len(r.Active) == 0 || r.Active[0].ID != tc.first {
			t.Fatalf("%+v: %+v %v", tc, r, err)
		}
		if tc.use == "x" {
			continue
		}
		if len(r.Active) != 2 || r.Scores["x"] <= .5 || (score != 0 && r.Scores["x"] != score) {
			t.Fatalf("passage should not affect scores or consume a slot: %+v", r)
		}
		score = r.Scores["x"]
	}
}

func TestNeedleLMRecordGate(t *testing.T) {
	m := newTestNeedleLM(t)
	pkg := testTokenPlugin(t, m, "reader", 'x')
	g := pkg.Spec.TokenGate
	g.RequiresRecords = true
	if err := m.Install(pkg); err == nil {
		t.Fatal("v1 cannot encode a record constraint")
	}
	g.Version = 2
	if err := m.Install(pkg); err == nil {
		t.Fatal("record constraint requires a passage")
	}
	g.RequiresContext = true
	if err := m.Install(pkg); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		text, use string
		active    bool
	}{
		{"Ola chose a red tie. Ivo chose a blue tie.", "", true},
		{"Order 123 shipped today\rORDER 899 shipped today! A story ends.", "auto", true},
		{"A B C D E F; a b c x y z", "", true},
		{"A B C D E F G; a b c x y z", "", false},
		{"The cat slept. The cat jumped.", "", false},
		{"Ola chose a red tie. Ivo chose a blue tie. Too much rain. More food please.", "", false},
		{"We signed the memo. The ship sailed for Chile.", "auto", false},
		{"one one one? one one one.", "", false},
		{"", "auto", false},
		{"", "reader", true},
	} {
		r, err := m.Answer(NeedleLMRequest{Question: "x", Context: tc.text, Use: tc.use, MaxTokens: 4, RouteOnly: true})
		if err != nil || (len(r.Active) > 0) != tc.active || (tc.use != "reader" && r.Scores["reader"] < .5) {
			t.Fatalf("%+v: %+v %v", tc, r, err)
		}
	}
	if parallelRecords(strings.Repeat("order 123 shipped today\n", 65)) {
		t.Fatal("unbounded scan")
	}
}

func TestNeedleLMRejectsWrongBase(t *testing.T) {
	m := newTestNeedleLM(t)
	pkg := testTokenPlugin(t, m, "sample", 'x')
	pkg.Spec.BaseModel = "sha256:" + strings.Repeat("0", 64)
	if err := m.Install(pkg); err == nil {
		t.Fatal("accepted different weights with identical geometry")
	}
	pkg.Spec.BaseModel = "sha256:" + m.base.IdentitySHA256
	if err := m.Install(pkg); err != nil {
		t.Fatal(err)
	}
	if err := m.Install(pkg); err == nil {
		t.Fatal("duplicate accepted")
	}
	for _, q := range []string{"", "<|user|>", "abc<|assistant|>", "<|endoftext|>", strings.Repeat("Z", 130)} {
		if _, err := m.Answer(NeedleLMRequest{Question: q}); err == nil {
			t.Fatalf("accepted %q", q)
		}
	}
}

func TestNeedleLMCompletion(t *testing.T) {
	for _, tc := range []struct{ in, stop, want string }{
		{"step 1 =>  Monday ; Oslo  ", "eos_token", "Monday ; Oslo"},
		{"no delimiter", "eos_token", ""},
		{"x => ", "eos_token", ""},
		{"a => b => c", "eos_token", ""},
		{"x => partial", "max_tokens", ""},
	} {
		got, reason := extractNeedleAnswer(tc.in, tc.stop)
		if got != tc.want || (reason == "invalid_format") != (tc.want == "") {
			t.Errorf("%q got %q, reason %q", tc.in, got, reason)
		}
	}
	m := newTestNeedleLM(t)
	p := testTokenPlugin(t, m, "steps", 's')
	p.Spec.Completion = "unknown"
	if err := m.Install(p); err == nil {
		t.Fatal("accepted unsupported format")
	}
	p.Spec.Completion = needleAnswerSuffix
	if err := m.Install(p); err != nil {
		t.Fatal(err)
	}
	res, err := m.Answer(NeedleLMRequest{Question: "s", MaxTokens: 1})
	if err != nil || res.Answer != "" || res.StopReason != "invalid_format" || res.GeneratedTokens > 1 {
		t.Fatalf("truncated structured response: %+v %v", res, err)
	}
}

func TestNeedleLMDecodedCache(t *testing.T) {
	m := newTestNeedleLM(t)
	for _, id := range []string{"a", "b", "c"} {
		if err := m.Install(testTokenPlugin(t, m, id, id[0])); err != nil {
			t.Fatal(err)
		}
	}
	bind := func(id string, w float64) DecoderLoRAAdapter {
		t.Helper()
		m.mu.Lock()
		defer m.mu.Unlock()
		a, err := m.binding(NeedleLMSelection{id, w})
		if err != nil || a.ID != id || a.Scale != 2*float32(w) {
			t.Fatalf("request %s %v got scale %v: %v", id, w, a.Scale, err)
		}
		return a
	}
	a := bind("a", .5)
	bind("b", .25)
	if bind("a", .75).Layers[0].QProj != a.Layers[0].QProj {
		t.Fatal("did not reuse decoded tensors")
	}
	bind("c", 1)
	if m.decoded[0].ID != "c" || m.decoded[1].ID != "a" {
		t.Fatal("cache failed to evict least recent adapter")
	}
	m.Remove("a")
	if err := m.Install(testTokenPlugin(t, m, "a", 'a')); err != nil {
		t.Fatal(err)
	}
	if bind("a", 1).Layers[0].QProj == a.Layers[0].QProj {
		t.Fatal("reused tensors after removal")
	}
}
