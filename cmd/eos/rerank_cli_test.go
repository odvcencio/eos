package main

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	eosruntime "m31labs.dev/eos/runtime"
	mll "m31labs.dev/mll"
)

func TestRerankCLI(t *testing.T) {
	for _, format := range []struct {
		name    string
		storage mll.DType
	}{
		{"f32", mll.DTypeF32},
		{"q8", mll.DTypeQ8},
		{"q4", mll.DTypeQ4},
	} {
		t.Run(format.name, func(t *testing.T) {
			source := writeRerankCLIFixture(t)
			model := filepath.Join(t.TempDir(), "reranker.mll")
			importArgs := []string{"import-reranker", "--source", source, "--out", model, "--json"}
			if format.name != "f32" {
				importArgs = append(importArgs, "--weight-dtype", format.name)
			}
			out := captureRunOutput(t, importArgs)
			var report map[string]string
			if err := json.Unmarshal([]byte(out), &report); err != nil {
				t.Fatalf("decode import report: %v\n%s", err, out)
			}
			if report["source"] != source || report["output_path"] != model || report["weight_dtype"] != format.name {
				t.Fatalf("unexpected import report: %v", report)
			}
			assertRerankCLIWeightStorage(t, model, format.storage)
			if err := os.Rename(source, source+"-moved"); err != nil {
				t.Fatal(err)
			}

			docs := []string{"poor", "good", "neutral", "good"}
			args := []string{"rerank", "--model", model, "--query", "query"}
			jsonArgs := append(args, "--json")
			out = captureRunOutput(t, append(jsonArgs, docs...))
			var ranked struct {
				Query   string `json:"query"`
				Results []struct {
					Index       int     `json:"index"`
					Document    string  `json:"document"`
					Score       float64 `json:"score"`
					Probability float64 `json:"probability"`
				} `json:"results"`
			}
			if err := json.Unmarshal([]byte(out), &ranked); err != nil {
				t.Fatalf("decode ranked results: %v\n%s", err, out)
			}
			if ranked.Query != "query" || len(ranked.Results) != len(docs) {
				t.Fatalf("unexpected ranked results: %+v", ranked)
			}
			bestScore := math.Tanh(1)
			wantOrder := []int{1, 3, 2, 0}
			wantScores := []float64{bestScore, bestScore, 0, -bestScore}
			for rank, index := range wantOrder {
				got := ranked.Results[rank]
				wantProbability := 1 / (1 + math.Exp(-got.Score))
				if got.Index != index || got.Document != docs[index] || math.Abs(got.Score-wantScores[rank]) > 0.001 ||
					math.Abs(got.Probability-wantProbability) > 1e-12 {
					t.Fatalf("rank %d = %+v, want index %d, document %q, score near %.6f and its sigmoid", rank+1, got, index, docs[index], wantScores[rank])
				}
			}

			stdinPath := filepath.Join(t.TempDir(), "documents.txt")
			if err := os.WriteFile(stdinPath, []byte("poor\r\n good "), 0o600); err != nil {
				t.Fatal(err)
			}
			stdin, err := os.Open(stdinPath)
			if err != nil {
				t.Fatal(err)
			}
			originalStdin := os.Stdin
			os.Stdin = stdin
			t.Cleanup(func() {
				os.Stdin = originalStdin
				_ = stdin.Close()
			})
			out = captureRunOutput(t, append(args, "--stdin", "--top-k", "1"))
			if !strings.HasPrefix(out, "1\t0.761") || !strings.HasSuffix(out, "\t\" good \"\n") || strings.Count(out, "\n") != 1 {
				t.Fatalf("unexpected ranked stdin output: %q", out)
			}
		})
	}
}

func TestRerankCLIInvalidArguments(t *testing.T) {
	for _, tc := range []struct {
		args []string
		want string
	}{
		{[]string{"import-reranker", "--source", "snapshot"}, "usage: eos import-reranker"},
		{[]string{"rerank", "--model", "model.mll", "doc"}, "usage: eos rerank"},
		{[]string{"rerank", "--model", "model.mll", "--query", "query"}, "provide document arguments or use --stdin"},
		{[]string{"rerank", "--model", "model.mll", "--query", "query", "--stdin", "doc"}, "choose either --stdin or document arguments"},
		{[]string{"rerank", "--model", "model.mll", "--query", "query", "--top-k", "-1", "doc"}, "--top-k must be non-negative"},
	} {
		_, err := captureRunOutputAndError(t, tc.args)
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("run %v = %v, want error containing %q", tc.args, err, tc.want)
		}
	}
}

func writeRerankCLIFixture(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	bert := eosruntime.PretrainedBERTConfig{
		Architectures:         []string{"BertModel"},
		ModelType:             "bert",
		VocabSize:             9,
		HiddenSize:            2,
		NumHiddenLayers:       1,
		NumAttentionHeads:     1,
		IntermediateSize:      2,
		MaxPositionEmbeddings: 8,
		TypeVocabSize:         2,
		HiddenAct:             "gelu",
		LayerNormEps:          1e-5,
	}
	plan, err := eosruntime.PlanPretrainedBERTImport(bert, "")
	if err != nil {
		t.Fatal(err)
	}
	bert.Architectures = []string{"BertForSequenceClassification"}
	writeJSONForTest(t, filepath.Join(dir, "config.json"), struct {
		eosruntime.PretrainedBERTConfig
		NumLabels int `json:"num_labels"`
	}{bert, 1})
	const vocab = "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nquery\npoor\nneutral\ngood\n"
	if err := os.WriteFile(filepath.Join(dir, "vocab.txt"), []byte(vocab), 0o600); err != nil {
		t.Fatal(err)
	}

	header := make(map[string]any)
	var payload []byte
	addTensor := func(name string, shape []int, values []float32) {
		start := len(payload)
		for _, value := range values {
			payload = binary.LittleEndian.AppendUint32(payload, math.Float32bits(value))
		}
		header[name] = map[string]any{
			"dtype":        "F32",
			"shape":        shape,
			"data_offsets": [2]int{start, len(payload)},
		}
	}
	identity := []float32{1, 0, 0, 1}
	for _, tensor := range plan.Tensors {
		elements := 1
		for _, dim := range tensor.Shape {
			elements *= dim
		}
		values := make([]float32, elements)
		// Uniform attention carries the only nonzero embedding, the document,
		// to CLS. Its first coordinate sets the sign of the classifier score.
		switch tensor.Name {
		case "embeddings.word_embeddings.weight":
			copy(values[6*2:], []float32{-1, 1, 0, 0, 1, -1})
		case "encoder.layer.0.attention.self.value.weight", "encoder.layer.0.attention.output.dense.weight", "pooler.dense.weight":
			copy(values, identity)
		case "embeddings.LayerNorm.weight", "encoder.layer.0.attention.output.LayerNorm.weight", "encoder.layer.0.output.LayerNorm.weight":
			copy(values, []float32{1, 1})
		}
		addTensor("bert."+tensor.Name, tensor.Shape, values)
	}
	addTensor("classifier.weight", []int{1, 2}, []float32{1, 0})
	addTensor("classifier.bias", []int{1}, []float32{0})
	if err := writeCommandSafeTensorsFixture(filepath.Join(dir, "model.safetensors"), header, payload); err != nil {
		t.Fatal(err)
	}
	return dir
}

func assertRerankCLIWeightStorage(t *testing.T, model string, want mll.DType) {
	t.Helper()
	reader, err := mll.ReadFile(model, mll.WithDigestVerification())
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
		if len(tensor.Shape) == 2 && tensor.DType != want {
			t.Fatalf("matrix %d uses storage %v, want %v", tensor.NameIdx, tensor.DType, want)
		}
	}
}
