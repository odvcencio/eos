package eosruntime

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	mll "m31labs.dev/mll"
)

const bertRerankerTestVocab = "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\npoor\nfair\ngood\nplay\n##ing\n"

func TestPretrainedBERTRerankerPairEncoding(t *testing.T) {
	tokenizer, err := LoadHFWordPieceTokenizerFromBytes([]byte(bertRerankerTestVocab), nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	r := PretrainedBERTReranker{config: PretrainedBERTConfig{MaxPositionEmbeddings: 7}, tokenizer: tokenizer}
	for _, tc := range []struct {
		name, query, doc string
		ids, types       []int32
	}{
		{"wordpieces", "Hello PLAYING", "good", []int32{2, 5, 9, 10, 3, 8, 3}, []int32{0, 0, 0, 0, 0, 1, 1}},
		{"long query", "hello playing fair good poor", "good", []int32{2, 5, 9, 10, 3, 8, 3}, []int32{0, 0, 0, 0, 0, 1, 1}},
		{"long document", "hello", "playing good fair poor", []int32{2, 5, 3, 9, 10, 8, 3}, []int32{0, 0, 0, 1, 1, 1, 1}},
		{"empty document", "hello playing fair good", "", []int32{2, 5, 9, 10, 7, 3, 3}, []int32{0, 0, 0, 0, 0, 0, 1}},
		{"empty pair", "", "", []int32{2, 3, 3}, []int32{0, 0, 1}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := r.encodePair(tc.query, tc.doc)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got.IDs, tc.ids) || !slices.Equal(got.TokenTypeIDs, tc.types) {
				t.Fatalf("ids %v and token types %v, want %v and %v", got.IDs, got.TokenTypeIDs, tc.ids, tc.types)
			}
			if len(got.AttentionMask) != len(tc.ids) || slices.ContainsFunc(got.AttentionMask, func(v int32) bool { return v != 1 }) {
				t.Fatalf("unexpected attention mask %v", got.AttentionMask)
			}
		})
	}
}

func TestPretrainedBERTRerankerPackageRoundTrip(t *testing.T) {
	formats := []struct {
		name      string
		dtype     mll.DType
		tolerance float64
	}{
		{"f32", mll.DTypeF32, 1e-6},
		{"q8", mll.DTypeQ8, 0.01},
		{"q4", mll.DTypeQ4, 0.08},
	}
	for _, model := range []struct {
		name      string
		labelJSON string
		labels    int
		pooler    bool
	}{
		{"one logit", `"id2label":{"0":"RELEVANT"}`, 1, true},
		{"two logits", `"num_labels":2`, 2, true},
		{"no pooler", `"num_labels":2`, 2, false},
	} {
		t.Run(model.name, func(t *testing.T) {
			dir := writeBERTRerankerFixture(t, model.labelJSON, model.labels, model.pooler)
			outDir := t.TempDir()
			for _, format := range formats {
				path := filepath.Join(outDir, format.name+".mll")
				if err := ExportPretrainedBERTRerankerPackageFromDir(dir, path, format.name); err != nil {
					t.Fatalf("export %s: %v", format.name, err)
				}
			}
			if err := os.RemoveAll(dir); err != nil {
				t.Fatal(err)
			}
			for _, format := range formats {
				t.Run(format.name, func(t *testing.T) {
					path := filepath.Join(outDir, format.name+".mll")
					assertBERTRerankerPackageStorage(t, path, format.dtype)
					r, err := LoadPretrainedBERTRerankerPackage(path)
					if err != nil {
						t.Fatal(err)
					}
					docs := []string{"fair", "good", "poor", "good"}
					results, err := r.Rerank("HELLO", docs)
					if err != nil {
						t.Fatal(err)
					}
					wantOrder := []int{1, 3, 2, 0}
					if len(results) != len(wantOrder) {
						t.Fatalf("got %d results, want %d", len(results), len(wantOrder))
					}
					for rank, i := range wantOrder {
						got := results[rank]
						if got.Index != i || got.Document != docs[i] {
							t.Fatalf("rank %d = %+v, want document %d (%q)", rank, got, i, docs[i])
						}
						wantScore, wantP := manualBERTRerankerScore(docs[i], model.labels, model.pooler)
						score, err := r.Score("HELLO", docs[i])
						if err != nil {
							t.Fatal(err)
						}
						if !(math.Abs(score-wantScore) <= format.tolerance) || got.Score != score {
							t.Fatalf("%q score %.9f, ranked %.9f, want %.9f (tolerance %g)", docs[i], score, got.Score, wantScore, format.tolerance)
						}
						if !(math.Abs(got.Probability-wantP) <= format.tolerance/4) || math.Abs(got.Probability-1/(1+math.Exp(-score))) > 1e-15 {
							t.Fatalf("%q probability %.9f, want %.9f", docs[i], got.Probability, wantP)
						}
					}
					again, err := r.Rerank("HELLO", docs)
					if err != nil || !slices.Equal(again, results) {
						t.Fatalf("repeat ranking = %v, %v; first ranking = %v", again, err, results)
					}
				})
			}
		})
	}
}

func TestPretrainedBERTRerankerRejectsUnsupportedLabelCount(t *testing.T) {
	dir := writeBERTRerankerFixture(t, `"num_labels":3`, 3, false)
	path := filepath.Join(t.TempDir(), "reranker.mll")
	err := ExportPretrainedBERTRerankerPackageFromDir(dir, path, "f32")
	if err == nil || !strings.Contains(err.Error(), "num_labels = 3") {
		t.Fatalf("export error = %v, want unsupported label count", err)
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatalf("invalid model export left an output: %v", err)
	}
}

func assertBERTRerankerPackageStorage(t *testing.T, path string, dtype mll.DType) {
	t.Helper()
	reader, err := mll.ReadFile(path, mll.WithDigestVerification())
	if err != nil {
		t.Fatal(err)
	}
	body, ok := reader.Section(mll.TagTNSR)
	if !ok {
		t.Fatal("package has no tensor section")
	}
	section, err := mll.ReadTnsrSection(body)
	if err != nil {
		t.Fatal(err)
	}
	for _, tensor := range section.Tensors {
		want := mll.DTypeF32
		if len(tensor.Shape) == 2 {
			want = dtype
		}
		if tensor.DType != want {
			t.Fatalf("tensor %d shape %v uses storage %v, want %v", tensor.NameIdx, tensor.Shape, tensor.DType, want)
		}
	}
}

func writeBERTRerankerFixture(t *testing.T, labelJSON string, labels int, pooler bool) string {
	t.Helper()
	dir := t.TempDir()
	const encoderConfig = `{
		"architectures":["BertForSequenceClassification"], "model_type":"bert",
		"vocab_size":11, "hidden_size":3, "num_hidden_layers":1, "num_attention_heads":1,
		"intermediate_size":3, "max_position_embeddings":7, "type_vocab_size":2,
		"layer_norm_eps":0.00001, "hidden_act":"gelu"`
	config := []byte(encoderConfig + "," + labelJSON + "}")
	for name, data := range map[string][]byte{
		"config.json":           config,
		"vocab.txt":             []byte(bertRerankerTestVocab),
		"tokenizer_config.json": []byte(`{"do_lower_case":true,"model_max_length":4}`),
	} {
		if err := os.WriteFile(filepath.Join(dir, name), data, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	var cfg PretrainedBERTConfig
	if err := json.Unmarshal(config, &cfg); err != nil {
		t.Fatal(err)
	}
	cfg.Architectures = []string{"BertModel"}
	plan, err := PlanPretrainedBERTImport(cfg, "")
	if err != nil {
		t.Fatal(err)
	}
	weights := make(map[string]syntheticSafeTensorEntry)
	put := func(name string, shape []int, data []float32) {
		weights[name] = syntheticSafeTensorEntry{dtype: "F32", shape: shape, data: data}
	}
	identity := []float32{1, 0, 0, 0, 1, 0, 0, 0, 1}
	for _, tensor := range plan.Tensors {
		if !tensor.Required {
			continue
		}
		elements := 1
		for _, dim := range tensor.Shape {
			elements *= dim
		}
		data := make([]float32, elements)
		switch tensor.Name {
		case "embeddings.word_embeddings.weight":
			copy(data[2*3:], []float32{1, 0, -1}) // CLS
			copy(data[5*3:], []float32{0, 1, -1, -2, 0, 1, 0, 2, -1, 2, -1, 0})
		case "embeddings.position_embeddings.weight":
			data[1] = 0.25
		case "embeddings.token_type_embeddings.weight":
			copy(data[3:], []float32{0.5, 0, -0.5})
		case "encoder.layer.0.attention.self.value.weight", "encoder.layer.0.attention.output.dense.weight":
			copy(data, identity)
		case "embeddings.LayerNorm.weight", "encoder.layer.0.attention.output.LayerNorm.weight", "encoder.layer.0.output.LayerNorm.weight":
			copy(data, []float32{1, 1, 1})
		}
		put("bert."+tensor.Name, tensor.Shape, data)
	}
	if pooler {
		put("bert.pooler.dense.weight", []int{3, 3}, []float32{0.75, -0.25, 0, 0.5, 0, -0.5, 0, 0.25, 0.75})
		put("bert.pooler.dense.bias", []int{3}, []float32{0.1, -0.2, 0.3})
	}
	classifier, bias := make([]float32, labels*3), make([]float32, labels)
	if labels == 1 {
		copy(classifier, []float32{0.9, -0.3, 0.1})
		bias[0] = -0.75
	} else {
		copy(classifier, []float32{-0.7, 0.25, 0.4, 0.9, -0.3, 0.1})
		copy(bias, []float32{-0.15, 0.2})
	}
	put("classifier.weight", []int{labels, 3}, classifier)
	put("classifier.bias", []int{labels}, bias)
	writeSyntheticSafeTensorsFile(t, filepath.Join(dir, "model.safetensors"), weights)
	return dir
}

func manualBERTRerankerScore(doc string, labels int, pooler bool) (float64, float64) {
	// These are the five pair embeddings after position and segment additions.
	document := map[string][3]float64{"poor": {-1.5, 0, 0.5}, "fair": {0.5, 2, -1.5}, "good": {2.5, -1, -0.5}}[doc]
	rows := [][3]float64{{1, 0.25, -1}, {0, 1, -1}, {}, document, {0.5, 0, -0.5}}
	norm := func(x [3]float64) [3]float64 {
		mean := (x[0] + x[1] + x[2]) / 3
		a, b, c := x[0]-mean, x[1]-mean, x[2]-mean
		std := math.Sqrt((a*a+b*b+c*c)/3 + 1e-5)
		return [3]float64{a / std, b / std, c / std}
	}
	// Zero query/key projections give uniform attention with an identity value
	// projection. The feed-forward path is zero, leaving just its residual norm.
	cls := norm(rows[0])
	for _, row := range rows {
		for i, x := range norm(row) {
			cls[i] += x / float64(len(rows))
		}
	}
	cls = norm(norm(cls))
	x, y, z := cls[0], cls[1], cls[2]
	if pooler {
		x, y, z = math.Tanh(0.75*x-0.25*y+0.1), math.Tanh(0.5*x-0.5*z-0.2), math.Tanh(0.25*y+0.75*z+0.3)
	}
	positive := 0.9*x - 0.3*y + 0.1*z
	if labels == 1 {
		logit := positive - 0.75
		return logit, 1 / (1 + math.Exp(-logit))
	}
	positive += 0.2
	negative := -0.7*x + 0.25*y + 0.4*z - 0.15
	return positive - negative, math.Exp(positive) / (math.Exp(negative) + math.Exp(positive))
}
