package main

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	eosruntime "m31labs.dev/eos/runtime"
)

func TestTrainPretrainedBERTCLI(t *testing.T) {
	tmp := t.TempDir()
	srcDir := filepath.Join(tmp, "hf-src")
	if err := os.MkdirAll(srcDir, 0o755); err != nil {
		t.Fatalf("mkdir hf-src: %v", err)
	}
	cfg := `{
		"architectures": ["BertModel"],
		"model_type": "bert",
		"vocab_size": 16,
		"hidden_size": 16,
		"num_hidden_layers": 2,
		"num_attention_heads": 2,
		"intermediate_size": 32,
		"hidden_act": "gelu",
		"max_position_embeddings": 16,
		"type_vocab_size": 2,
		"layer_norm_eps": 1e-12
	}`
	if err := os.WriteFile(filepath.Join(srcDir, "config.json"), []byte(cfg), 0o644); err != nil {
		t.Fatalf("write config.json: %v", err)
	}
	vocab := "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\nworld\nalpha\nbeta\ngamma\ndelta\ntok11\ntok12\ntok13\ntok14\ntok15\n"
	if err := os.WriteFile(filepath.Join(srcDir, "vocab.txt"), []byte(vocab), 0o644); err != nil {
		t.Fatalf("write vocab.txt: %v", err)
	}
	var parsedCfg eosruntime.PretrainedBERTConfig
	if err := json.Unmarshal([]byte(cfg), &parsedCfg); err != nil {
		t.Fatalf("unmarshal cfg: %v", err)
	}
	plan, err := eosruntime.PlanPretrainedBERTImport(parsedCfg, "M31-Labs/cli-test-bert")
	if err != nil {
		t.Fatalf("PlanPretrainedBERTImport: %v", err)
	}
	header := map[string]any{}
	offset := int64(0)
	var payload []byte
	for _, tensor := range plan.Tensors {
		if !tensor.Required {
			continue
		}
		elems := int64(1)
		for _, d := range tensor.Shape {
			elems *= int64(d)
		}
		byteLen := elems * 4
		header[tensor.Name] = map[string]any{
			"dtype":        "F32",
			"shape":        tensor.Shape,
			"data_offsets": []int64{offset, offset + byteLen},
		}
		buf := make([]byte, byteLen)
		// Fill layernorm weights with 1.0 and other weights with small non-zero floats.
		vals := make([]float32, elems)
		val := float32(0.02)
		if len(tensor.Shape) == 1 && strings.Contains(tensor.Name, "LayerNorm.weight") {
			val = 1.0
		} else if len(tensor.Shape) == 1 {
			val = 0.0
		}
		for i := range vals {
			vals[i] = val + float32(i%5)*0.003
		}
		for i, v := range vals {
			bits := math.Float32bits(v)
			buf[i*4] = byte(bits)
			buf[i*4+1] = byte(bits >> 8)
			buf[i*4+2] = byte(bits >> 16)
			buf[i*4+3] = byte(bits >> 24)
		}
		payload = append(payload, buf...)
		offset += byteLen
	}
	if err := writeCommandSafeTensorsFixture(filepath.Join(srcDir, "model.safetensors"), header, payload); err != nil {
		t.Fatalf("write model.safetensors: %v", err)
	}

	shard := filepath.Join(tmp, "teacher.jsonl")
	lines := strings.Join([]string{
		`{"query":"hello world","positive":"hello alpha","negatives":["beta gamma"],"reranker_pos_logit":3.0,"reranker_neg_logits":[-2.0]}`,
		`{"query":"alpha beta","positive":"gamma delta","negatives":["hello world"],"reranker_pos_logit":2.5,"reranker_neg_logits":[-1.5]}`,
	}, "\n") + "\n"
	if err := os.WriteFile(shard, []byte(lines), 0o644); err != nil {
		t.Fatalf("write teacher.jsonl: %v", err)
	}

	outDir := filepath.Join(tmp, "out")
	oldStdout := os.Stdout
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatalf("pipe: %v", err)
	}
	os.Stdout = w
	runErr := runTrainPretrainedBERT([]string{
		"--source", srcDir,
		"--model-name", "M31-Labs/cli-test-bert",
		"--teacher-cache", shard,
		"--output-dir", outDir,
		"--weight-dtypes", "f32,q8",
		"--pooling", "cls",
		"--steps", "2",
		"--batch-size", "2",
		"--max-length", "16",
		"--lora-r", "2",
		"--dflash-conv-kernel-size", "3",
		"--dflash-conv-group-size", "4",
		"--dflash-tap-layers", "0,1",
		"--host-only",
		"--json",
	})
	_ = w.Close()
	os.Stdout = oldStdout
	if runErr != nil {
		t.Fatalf("runTrainPretrainedBERT: %v", runErr)
	}

	var report eosruntime.PretrainedBERTTrainReport
	if err := json.NewDecoder(r).Decode(&report); err != nil {
		t.Fatalf("decode json report: %v", err)
	}
	if report.StepsCompleted != 2 {
		t.Fatalf("StepsCompleted = %d, want 2", report.StepsCompleted)
	}
	for _, dt := range []string{"f32", "q8"} {
		pkgPath := report.SealedPackages[dt]
		if pkgPath == "" {
			t.Fatalf("missing sealed package for %s", dt)
		}
		if _, err := os.Stat(pkgPath); err != nil {
			t.Fatalf("missing sealed file %s: %v", pkgPath, err)
		}
	}
}
