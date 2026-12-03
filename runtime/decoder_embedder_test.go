package eosruntime

import (
	"context"
	"math"
	"path/filepath"
	"slices"
	"testing"
)

func TestDecoderEmbedder(t *testing.T) {
	tokenizer, err := LoadHFBPETokenizerFromBytes(buildTestByteLevelTokenizerJSON(t, false))
	if err != nil {
		t.Fatal(err)
	}
	cfg := DecoderConfig{
		ModelType:             "qwen3",
		VocabSize:             tokenizer.VocabSize(),
		HiddenSize:            24,
		IntermediateSize:      48,
		NumHiddenLayers:       2,
		NumAttentionHeads:     4,
		NumKeyValueHeads:      2,
		HeadDim:               8, // Q projection is wider than the hidden state.
		MaxPositionEmbeddings: 128,
		RopeTheta:             1_000_000,
		UseQKNorm:             true,
		TieWordEmbeddings:     true,
	}
	model := buildSyntheticDecoderModel(t, cfg, 2026, WeightFormatF32)
	model.Tokenizer = tokenizer
	model.LMHead = nil

	const input = "hello world"
	ids := tokenizer.Encode(input)
	tokens := make([]int, len(ids))
	for i, id := range ids {
		tokens[i] = int(id)
	}
	var cpuHidden []float32
	t.Run("hidden_without_lm_head", func(t *testing.T) {
		hidden, err := model.ForwardLastHidden(tokens)
		if err != nil {
			t.Fatal(err)
		}
		if len(hidden) != cfg.HiddenSize {
			t.Fatalf("hidden width = %d, want %d", len(hidden), cfg.HiddenSize)
		}

		// An identity projection exposes the normalized hidden state through Prefill.
		weights := make([]float32, cfg.VocabSize*cfg.HiddenSize)
		for i := range hidden {
			weights[i*cfg.HiddenSize+i] = 1
		}
		model.LMHead, err = NewLinearWeightF32(cfg.VocabSize, cfg.HiddenSize, weights)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { model.LMHead = nil }()
		cache, err := model.NewKVCache(KVCacheModeDense, 0, len(tokens))
		if err != nil {
			t.Fatal(err)
		}
		defer cache.Close()
		logits, err := model.Prefill(ids, cache)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(hidden, logits[:cfg.HiddenSize]) {
			t.Fatalf("hidden = %v, want %v", hidden, logits[:cfg.HiddenSize])
		}
		cpuHidden = hidden
	})

	const instruction = "Find relevant passages"
	embedder, err := NewDecoderEmbedder(model, instruction)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = embedder.Close() })
	ctx := context.Background()

	t.Run("cuda_hidden_without_lm_head", func(t *testing.T) {
		if model.BackendName() != "cuda" {
			if err := model.EnableCUDA(); err != nil {
				t.Skipf("CUDA unavailable: %v", err)
			}
			t.Fatal("NewDecoderEmbedder did not enable available CUDA backend")
		}
		if cpuHidden == nil {
			t.Fatal("CPU hidden state reference unavailable")
		}

		// The device retains the uploaded norm. A CPU fallback would return zeros.
		norm := model.Norm
		model.Norm = make([]float32, len(norm))
		defer func() { model.Norm = norm }()

		checkMatch := func(label string, got, want []float32) {
			t.Helper()
			if len(got) != len(want) {
				t.Fatalf("%s width = %d, want %d", label, len(got), len(want))
			}
			for i, v := range got {
				if diff := math.Abs(float64(v) - float64(want[i])); !(diff < 5e-4) {
					t.Fatalf("%s[%d] = %g, want %g (absolute difference %g)", label, i, v, want[i], diff)
				}
			}
		}
		hidden, err := model.ForwardLastHidden(tokens)
		if err != nil {
			t.Fatal(err)
		}
		checkMatch("hidden", hidden, cpuHidden)

		vec, err := embedder.Embed(ctx, EmbeddingRoleDocument, input)
		if err != nil {
			t.Fatal(err)
		}
		want := slices.Clone(cpuHidden)
		l2NormalizeInPlace(want)
		checkMatch("embedding", vec, want)
	})

	embed := func(t *testing.T, role, input string, dim int) []float32 {
		t.Helper()
		var vec []float32
		var err error
		if dim == 0 {
			vec, err = embedder.Embed(ctx, role, input)
			dim = embedder.Dim()
		} else {
			vec, err = embedder.EmbedWithDim(ctx, role, input, dim)
		}
		if err != nil {
			t.Fatal(err)
		}
		if len(vec) != dim {
			t.Fatalf("embedding width = %d, want %d", len(vec), dim)
		}
		if norm := decoderEmbeddingTestNorm(vec); !(math.Abs(norm-1) < 1e-6) {
			t.Fatalf("embedding L2 norm = %g, want 1", norm)
		}
		return vec
	}

	t.Run("matryoshka_prefix", func(t *testing.T) {
		full := embed(t, EmbeddingRoleDocument, input, 0)
		prefix := embed(t, EmbeddingRoleDocument, input, 7)
		scale := decoderEmbeddingTestNorm(full[:len(prefix)])
		for i, got := range prefix {
			want := float64(full[i]) / scale
			if !(math.Abs(float64(got)-want) < 1e-6) {
				t.Fatalf("prefix[%d] = %g, want %g", i, got, want)
			}
		}
	})

	t.Run("query_and_document_roles", func(t *testing.T) {
		query := embed(t, EmbeddingRoleQuery, input, 0)
		doc := embed(t, EmbeddingRoleDocument, input, 0)
		if maxAbsDiffF32(query, doc) < 1e-4 {
			t.Fatal("query and document embeddings should differ for the same text")
		}
		if raw := embed(t, EmbeddingRoleRaw, "Instruct: Find relevant passages\nQuery: "+input, 0); !slices.Equal(query, raw) {
			t.Fatal("query embedding differs from the explicitly formatted input")
		}
		if raw := embed(t, EmbeddingRoleRaw, input, 0); !slices.Equal(doc, raw) {
			t.Fatal("document embedding differs from the unformatted input")
		}
	})

	t.Run("deterministic_batch", func(t *testing.T) {
		first := embed(t, EmbeddingRoleDocument, input, 0)
		other := embed(t, EmbeddingRoleDocument, "different length", 0)
		rows, err := embedder.EmbedBatch(ctx, EmbeddingRoleDocument, []string{input, "different length", input})
		if err != nil {
			t.Fatal(err)
		}
		if len(rows) != 3 || !slices.Equal(first, rows[0]) || !slices.Equal(other, rows[1]) || !slices.Equal(first, rows[2]) {
			t.Fatal("batch embeddings differ from the corresponding individual calls")
		}
	})
}

func TestDecoderEmbedderOpenPackage(t *testing.T) {
	source, ref := createSyntheticHFModelDir(t, "qwen3", false, true, true)
	path := filepath.Join(t.TempDir(), "qwen3-embedding.mll")
	if _, err := ImportPretrainedLMFromDir(PretrainedLMImportOptions{
		SourceDir: source, OutPath: path, WeightFormat: WeightFormatF32,
	}); err != nil {
		t.Fatal(err)
	}
	embedder, err := OpenDecoderEmbedder(path, "")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = embedder.Close() })
	identity := embedder.Identity()
	if identity.PackageSHA256 == "" || identity.EmbeddingSpaceID == "" || identity.Dim != ref.Config.HiddenSize {
		t.Fatalf("unexpected package identity %+v", identity)
	}
	if identity.QueryPrefix != "Instruct: "+qwen3RetrievalInstruction+"\nQuery: " {
		t.Fatalf("unexpected default Qwen3 query prefix %q", identity.QueryPrefix)
	}
	vec, err := embedder.Embed(context.Background(), EmbeddingRoleQuery, "hello world")
	if err != nil {
		t.Fatal(err)
	}
	if norm := decoderEmbeddingTestNorm(vec); !(math.Abs(norm-1) < 1e-6) {
		t.Fatalf("package embedding L2 norm = %g, want 1", norm)
	}
}

func decoderEmbeddingTestNorm(vec []float32) float64 {
	var sum float64
	for _, v := range vec {
		sum += float64(v) * float64(v)
	}
	return math.Sqrt(sum)
}
