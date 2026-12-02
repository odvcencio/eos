package eosruntime

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	mll "m31labs.dev/mll"
)

func TestInferPretrainedBERTRetrievalRoleContractKnownModels(t *testing.T) {
	tests := []struct {
		modelName      string
		pooling        string
		maxLength      int
		queryPrefix    string
		documentPrefix string
	}{
		{
			modelName:      "BAAI/bge-small-en-v1.5",
			pooling:        "cls",
			maxLength:      512,
			queryPrefix:    "Represent this sentence for searching relevant passages: ",
			documentPrefix: "",
		},
		{
			modelName:      "Snowflake/snowflake-arctic-embed-xs",
			pooling:        "cls",
			maxLength:      512,
			queryPrefix:    "Represent this sentence for searching relevant passages: ",
			documentPrefix: "",
		},
		{
			modelName:      "Snowflake/snowflake-arctic-embed-s",
			pooling:        "cls",
			maxLength:      512,
			queryPrefix:    "Represent this sentence for searching relevant passages: ",
			documentPrefix: "",
		},
		{
			modelName:      "TaylorAI/bge-micro-v2",
			pooling:        "cls",
			maxLength:      512,
			queryPrefix:    "Represent this sentence for searching relevant passages: ",
			documentPrefix: "",
		},
		{
			modelName:      "intfloat/e5-small-v2",
			pooling:        "masked_mean",
			maxLength:      512,
			queryPrefix:    "query: ",
			documentPrefix: "passage: ",
		},
	}
	for _, tt := range tests {
		t.Run(tt.modelName, func(t *testing.T) {
			got := InferPretrainedBERTRetrievalRoleContract(tt.modelName, tt.pooling, tt.maxLength)
			if got == nil {
				t.Fatal("contract = nil")
			}
			if got.Schema != PretrainedBERTRetrievalRoleContractSchema {
				t.Fatalf("schema = %q", got.Schema)
			}
			if got.QueryRole != "query" || got.DocumentRole != "document" {
				t.Fatalf("roles = %q/%q", got.QueryRole, got.DocumentRole)
			}
			if got.QueryPrefix != tt.queryPrefix || got.DocumentPrefix != tt.documentPrefix {
				t.Fatalf("prefixes = %q/%q", got.QueryPrefix, got.DocumentPrefix)
			}
			if got.Pooling != tt.pooling || got.MaxLength != tt.maxLength {
				t.Fatalf("pooling/max_length = %q/%d", got.Pooling, got.MaxLength)
			}
		})
	}
	if got := InferPretrainedBERTRetrievalRoleContract("sentence-transformers/all-MiniLM-L6-v2", "masked_mean", 256); got != nil {
		t.Fatalf("unknown model contract = %+v, want nil", got)
	}
}

func TestPretrainedBERTPackageReadAllowsLegacyPackageWithoutRetrievalRoleContract(t *testing.T) {
	sourceDir, modulePath, weightsPath := writeTinyPretrainedBERTExportFixture(t)
	packagePath := writeTinyPretrainedBERTPackageFromFixture(t, sourceDir, modulePath, weightsPath)
	pkg, err := ReadPretrainedBERTPackageFile(packagePath)
	if err != nil {
		t.Fatalf("read package: %v", err)
	}
	if pkg.RetrievalRoleContract != nil {
		t.Fatalf("legacy package retrieval contract = %+v, want nil", pkg.RetrievalRoleContract)
	}
}

func TestPretrainedBERTPackageValidateRetrievalRoleContract(t *testing.T) {
	sourceDir, modulePath, weightsPath := writeTinyPretrainedBERTExportFixture(t)
	packagePath := writeTinyPretrainedBERTPackageFromFixture(t, sourceDir, modulePath, weightsPath)
	pkg, err := ReadPretrainedBERTPackageFile(packagePath)
	if err != nil {
		t.Fatalf("read package: %v", err)
	}

	tests := []struct {
		name      string
		contract  *PretrainedBERTRetrievalRoleContract
		wantError string
	}{
		{
			name: "bad schema",
			contract: &PretrainedBERTRetrievalRoleContract{
				Schema:         "wrong.schema",
				QueryRole:      "query",
				DocumentRole:   "document",
				QueryPrefix:    "query: ",
				DocumentPrefix: "passage: ",
			},
			wantError: "schema",
		},
		{
			name: "missing roles",
			contract: &PretrainedBERTRetrievalRoleContract{
				Schema:         PretrainedBERTRetrievalRoleContractSchema,
				QueryPrefix:    "query: ",
				DocumentPrefix: "passage: ",
			},
			wantError: "query_role",
		},
		{
			name: "missing prefixes",
			contract: &PretrainedBERTRetrievalRoleContract{
				Schema:       PretrainedBERTRetrievalRoleContractSchema,
				QueryRole:    "query",
				DocumentRole: "document",
			},
			wantError: "at least one role prefix",
		},
		{
			name: "pooling mismatch",
			contract: &PretrainedBERTRetrievalRoleContract{
				Schema:         PretrainedBERTRetrievalRoleContractSchema,
				QueryRole:      "query",
				DocumentRole:   "document",
				QueryPrefix:    "query: ",
				DocumentPrefix: "passage: ",
				Pooling:        "cls",
			},
			wantError: "pooling",
		},
		{
			name: "max_length mismatch",
			contract: &PretrainedBERTRetrievalRoleContract{
				Schema:         PretrainedBERTRetrievalRoleContractSchema,
				QueryRole:      "query",
				DocumentRole:   "document",
				QueryPrefix:    "query: ",
				DocumentPrefix: "passage: ",
				MaxLength:      pkg.MaxLength + 1,
			},
			wantError: "max_length",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			candidate := pkg
			candidate.RetrievalRoleContract = tt.contract
			if err := candidate.Validate(); err == nil || !strings.Contains(err.Error(), tt.wantError) {
				t.Fatalf("Validate() err = %v, want %q", err, tt.wantError)
			}
		})
	}
}

func TestPretrainedBERTPackageIdentityIncludesRetrievalRoleContract(t *testing.T) {
	sourceDir, modulePath, weightsPath := writeTinyPretrainedBERTExportFixture(t)
	packagePath := writeTinyPretrainedBERTPackageFromFixture(t, sourceDir, modulePath, weightsPath)
	pkg, err := ReadPretrainedBERTPackageFile(packagePath)
	if err != nil {
		t.Fatalf("read package: %v", err)
	}
	pkg.RetrievalRoleContract = &PretrainedBERTRetrievalRoleContract{
		Schema:         PretrainedBERTRetrievalRoleContractSchema,
		QueryRole:      "query",
		DocumentRole:   "document",
		QueryPrefix:    "query: ",
		DocumentPrefix: "passage: ",
		Pooling:        pkg.Pooling,
		MaxLength:      pkg.MaxLength,
	}
	withContract := pkg.IdentityHash()
	pkg.RetrievalRoleContract = nil
	withoutContract := pkg.IdentityHash()
	if withContract == withoutContract {
		t.Fatalf("identity did not change when retrieval contract was removed: %q", withContract)
	}
}

func TestLoadPretrainedBERTPackageRuntimeArtifactsAttachesVerifiedProvenance(t *testing.T) {
	sourceDir, modulePath, weightsPath := writeTinyPretrainedBERTExportFixture(t)
	packagePath := writeTinyPretrainedBERTPackageFromFixture(t, sourceDir, modulePath, weightsPath)
	artifacts, err := LoadPretrainedBERTPackageRuntimeArtifacts(packagePath)
	if err != nil {
		t.Fatalf("load runtime artifacts: %v", err)
	}
	data, err := os.ReadFile(packagePath)
	if err != nil {
		t.Fatalf("read package: %v", err)
	}
	sum := sha256.Sum256(data)
	wantPackageSHA := hex.EncodeToString(sum[:])
	if artifacts.PackageSHA256 != wantPackageSHA {
		t.Fatalf("package sha = %s, want %s", artifacts.PackageSHA256, wantPackageSHA)
	}
	if artifacts.WeightSetGeneration == "" {
		t.Fatal("weight generation is empty")
	}
	meta := artifacts.Module.Metadata
	if meta[PretrainedBERTPackageMetadataVerified] != true {
		t.Fatalf("verified metadata = %v, want true", meta[PretrainedBERTPackageMetadataVerified])
	}
	for _, item := range []struct {
		key  string
		want string
	}{
		{PretrainedBERTPackageMetadataProvenanceVersion, PretrainedBERTPackageRuntimeProvenanceVersion},
		{PretrainedBERTPackageMetadataSHA256, artifacts.PackageSHA256},
		{PretrainedBERTPackageMetadataIdentitySHA256, artifacts.Package.IdentitySHA256},
		{PretrainedBERTPackageMetadataModuleSHA256, artifacts.Package.ModuleSHA256},
		{PretrainedBERTPackageMetadataWeightsSHA256, artifacts.Package.WeightsSHA256},
		{PretrainedBERTPackageMetadataWeightGeneration, artifacts.WeightSetGeneration},
	} {
		if got, _ := meta[item.key].(string); got != item.want {
			t.Fatalf("%s metadata = %q, want %q", item.key, got, item.want)
		}
	}
	if _, _, err := artifacts.Package.moduleWithRuntimeProvenance("not-a-sha"); err == nil || !strings.Contains(err.Error(), "package sha256") {
		t.Fatalf("moduleWithRuntimeProvenance malformed sha err = %v, want package sha256 rejection", err)
	}
}

func TestPretrainedBERTPackageQuantizedQ8AndQ4ExportLoadAndCosine(t *testing.T) {
	sourceDir := writeSyntheticQuantizedBERTFixtureDir(t, 256, 64, 2, 4, 128, 32)
	plan, err := PlanPretrainedBERTImportFromDir(sourceDir, "synthetic/quant-bert")
	if err != nil {
		t.Fatalf("plan import: %v", err)
	}

	outDir := t.TempDir()
	f32Path := filepath.Join(outDir, "bert.f32.mll")
	q8Path := filepath.Join(outDir, "bert.q8.mll")
	q4Path := filepath.Join(outDir, "bert.q4.mll")

	f32Report, err := ExportPretrainedBERTPackageFromDir(sourceDir, plan, f32Path)
	if err != nil {
		t.Fatalf("export f32 package: %v", err)
	}
	q8Report, err := ExportPretrainedBERTPackageFromDirWithOptions(sourceDir, plan, q8Path, PretrainedBERTPackageExportOptions{WeightDType: "q8"})
	if err != nil {
		t.Fatalf("export q8 package: %v", err)
	}
	q4Report, err := ExportPretrainedBERTPackageFromDirWithOptions(sourceDir, plan, q4Path, PretrainedBERTPackageExportOptions{WeightDType: "q4"})
	if err != nil {
		t.Fatalf("export q4 package: %v", err)
	}

	// Remove source directory to prove source-free loading.
	if err := os.RemoveAll(sourceDir); err != nil {
		t.Fatalf("remove source dir: %v", err)
	}

	if q8Report.PackageBytes >= f32Report.PackageBytes/2 {
		t.Fatalf("expected q8 package (%d B) to be <50%% of f32 (%d B)", q8Report.PackageBytes, f32Report.PackageBytes)
	}
	if q4Report.PackageBytes >= q8Report.PackageBytes {
		t.Fatalf("expected q4 package (%d B) to be smaller than q8 (%d B)", q4Report.PackageBytes, q8Report.PackageBytes)
	}

	// Verify RawWeights preserves quantized dtypes for 2D matrices while keeping 1D norms/biases f32.
	q8Pkg, err := ReadPretrainedBERTPackageFile(q8Path)
	if err != nil {
		t.Fatalf("read q8 package: %v", err)
	}
	q8Raw, err := q8Pkg.RawWeights()
	if err != nil {
		t.Fatalf("q8 raw weights: %v", err)
	}
	if q8Raw.Weights["token_embeddings"].DType != "q8" || q8Raw.Weights["embedding_layernorm_weight"].DType != "f32" {
		t.Fatalf("q8 raw dtypes: token=%q norm=%q", q8Raw.Weights["token_embeddings"].DType, q8Raw.Weights["embedding_layernorm_weight"].DType)
	}

	// Load all three packages cleanly source-free and compare embeddings.
	ctx := context.Background()
	embedTexts := []string{"hello world alpha", "beta gamma delta"}
	embedPackage := func(path string) [][]float32 {
		t.Helper()
		embedder, err := LoadPretrainedBERTTextEmbedder(ctx, PretrainedBERTTextEmbedderConfig{
			PackagePath: path,
			Runtime:     New(bertEmbeddingHostBackend{}),
		})
		if err != nil {
			t.Fatalf("load package %s: %v", path, err)
		}
		vecs, err := embedder.EmbedTextBatch(ctx, embedTexts, "")
		if err != nil {
			t.Fatalf("embed %s: %v", path, err)
		}
		return vecs
	}

	f32Vecs := embedPackage(f32Path)
	q8Vecs := embedPackage(q8Path)
	q4Vecs := embedPackage(q4Path)

	for i := range embedTexts {
		q8Cos := cosineSimilarityF32(f32Vecs[i], q8Vecs[i])
		q4Cos := cosineSimilarityF32(f32Vecs[i], q4Vecs[i])
		t.Logf("row %d: q8 cosine=%.6f, q4 cosine=%.6f (sizes: f32=%d, q8=%d, q4=%d)", i, q8Cos, q4Cos, f32Report.PackageBytes, q8Report.PackageBytes, q4Report.PackageBytes)
		if q8Cos <= 0.995 {
			t.Fatalf("row %d q8 cosine = %.6f, want > 0.995", i, q8Cos)
		}
		if q4Cos <= 0.97 {
			t.Fatalf("row %d q4 cosine = %.6f, want > 0.97", i, q4Cos)
		}
	}
}

func cosineSimilarityF32(a, b []float32) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func writeSyntheticQuantizedBERTFixtureDir(t *testing.T, vocabSize, hidden, layers, heads, intermediate, maxPos int) string {
	t.Helper()
	dir := t.TempDir()
	cfg := PretrainedBERTConfig{
		Architectures:         []string{"BertModel"},
		ModelType:             "bert",
		VocabSize:             vocabSize,
		HiddenSize:            hidden,
		NumHiddenLayers:       layers,
		NumAttentionHeads:     heads,
		IntermediateSize:      intermediate,
		HiddenAct:             "gelu",
		MaxPositionEmbeddings: maxPos,
		TypeVocabSize:         2,
		LayerNormEps:          1e-12,
		PositionEmbeddingType: "absolute",
	}
	cfgBytes, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		t.Fatalf("marshal config: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfgBytes, 0o644); err != nil {
		t.Fatalf("write config: %v", err)
	}
	vocabLines := []string{"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "alpha", "beta", "gamma", "delta"}
	for len(vocabLines) < vocabSize {
		vocabLines = append(vocabLines, "tok"+string(rune('a'+(len(vocabLines)%26)))+string(rune('0'+(len(vocabLines)%10)))+"_"+hex.EncodeToString([]byte{byte(len(vocabLines))}))
	}
	if err := os.WriteFile(filepath.Join(dir, "vocab.txt"), []byte(strings.Join(vocabLines, "\n")+"\n"), 0o644); err != nil {
		t.Fatalf("write vocab: %v", err)
	}
	plan, err := PlanPretrainedBERTImport(cfg, "synthetic/quant-bert")
	if err != nil {
		t.Fatalf("plan import: %v", err)
	}
	header := safeTensorsHeaderForBERTPlan(plan)
	payloadSize := renumberSafeTensorFixtureOffsets(header)
	payload := make([]byte, payloadSize)
	for ti, tensor := range plan.Tensors {
		if !tensor.Required {
			continue
		}
		elems := 1
		for _, dim := range tensor.Shape {
			elems *= dim
		}
		vals := make([]float32, elems)
		if len(tensor.Shape) == 1 {
			base := float32(0.0)
			if strings.HasSuffix(tensor.Role, "weight") {
				base = 1.0
			}
			for i := range vals {
				vals[i] = base + 0.02*float32(math.Sin(float64(i*7+ti*13)))
			}
		} else {
			scale := float32(0.08)
			if strings.Contains(tensor.Role, "embeddings") {
				scale = 0.25
			}
			for i := range vals {
				vals[i] = scale * float32(math.Sin(float64(i*17+ti*31)))
			}
		}
		putF32Payload(t, header, payload, tensor.Name, vals)
	}
	if err := writeSafeTensorsFixture(filepath.Join(dir, "model.safetensors"), header, payload); err != nil {
		t.Fatalf("write safetensors: %v", err)
	}
	return dir
}

func TestPretrainedBERTPackageCompactBinaryXPBWAndF32ByteIdentical(t *testing.T) {
	sourceDir := writeSyntheticQuantizedBERTFixtureDir(t, 128, 32, 1, 2, 64, 32)
	plan, err := PlanPretrainedBERTImportFromDir(sourceDir, "synthetic/compact-bert")
	if err != nil {
		t.Fatalf("plan import: %v", err)
	}

	outDir := t.TempDir()
	f32LegacyPath := filepath.Join(outDir, "legacy.f32.mll")
	f32CompactPath := filepath.Join(outDir, "compact.f32.mll")
	q8Path := filepath.Join(outDir, "compact.q8.mll")

	if _, err := ExportPretrainedBERTPackageFromDir(sourceDir, plan, f32LegacyPath); err != nil {
		t.Fatalf("export legacy f32: %v", err)
	}
	if _, err := ExportPretrainedBERTPackageFromDirWithOptions(sourceDir, plan, f32CompactPath, PretrainedBERTPackageExportOptions{
		WeightDType:          "f32",
		CompactBinaryWeights: true,
	}); err != nil {
		t.Fatalf("export compact f32: %v", err)
	}
	if _, err := ExportPretrainedBERTPackageFromDirWithOptions(sourceDir, plan, q8Path, PretrainedBERTPackageExportOptions{
		WeightDType: "q8",
	}); err != nil {
		t.Fatalf("export compact q8: %v", err)
	}

	// Default f32 export must remain 100% byte-identical to legacy encodePretrainedBERTPackageMLL.
	f32Pkg, err := BuildPretrainedBERTPackageFromDir(sourceDir, plan)
	if err != nil {
		t.Fatalf("build f32 pkg: %v", err)
	}
	wantLegacyBytes, err := encodePretrainedBERTPackageMLL(f32Pkg)
	if err != nil {
		t.Fatalf("encode legacy f32: %v", err)
	}
	gotLegacyBytes, err := os.ReadFile(f32LegacyPath)
	if err != nil {
		t.Fatalf("read legacy f32: %v", err)
	}
	if !bytes.Equal(gotLegacyBytes, wantLegacyBytes) {
		t.Fatal("default f32 export bytes differ from legacy encodePretrainedBERTPackageMLL")
	}

	// Verify q8 and compact f32 packages store raw WeightsBytes in tagXPBW and clear WeightsBytes in tagXPBT.
	for _, path := range []string{f32CompactPath, q8Path} {
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("read %s: %v", path, err)
		}
		reader, err := mll.ReadBytes(raw, mll.WithDigestVerification())
		if err != nil {
			t.Fatalf("mll.ReadBytes %s: %v", path, err)
		}
		xpbtBody, ok := reader.Section(tagXPBT)
		if !ok {
			t.Fatalf("%s missing XPBT", path)
		}
		var xpbtPkg PretrainedBERTPackage
		if err := json.Unmarshal(xpbtBody, &xpbtPkg); err != nil {
			t.Fatalf("unmarshal XPBT %s: %v", path, err)
		}
		if len(xpbtPkg.WeightsBytes) != 0 {
			t.Fatalf("%s XPBT weights_bytes len = %d, want 0 (cleared for XPBW)", path, len(xpbtPkg.WeightsBytes))
		}
		xpbwBody, ok := reader.Section(tagXPBW)
		if !ok || len(xpbwBody) == 0 {
			t.Fatalf("%s missing non-empty XPBW section", path)
		}

		loadedPkg, err := ReadPretrainedBERTPackageFile(path)
		if err != nil {
			t.Fatalf("ReadPretrainedBERTPackageFile %s: %v", path, err)
		}
		if !bytes.Equal(loadedPkg.WeightsBytes, xpbwBody) {
			t.Fatalf("%s loaded WeightsBytes does not match XPBW", path)
		}
	}

	compactF32Pkg, err := ReadPretrainedBERTPackageFile(f32CompactPath)
	if err != nil {
		t.Fatalf("read compact f32: %v", err)
	}
	if compactF32Pkg.IdentitySHA256 != f32Pkg.IdentitySHA256 || compactF32Pkg.WeightsSHA256 != f32Pkg.WeightsSHA256 {
		t.Fatalf("compact f32 hashes changed: compact=(%s,%s) legacy=(%s,%s)",
			compactF32Pkg.IdentitySHA256, compactF32Pkg.WeightsSHA256, f32Pkg.IdentitySHA256, f32Pkg.WeightsSHA256)
	}
	// Compact binary encoding avoids ~33% base64 JSON inflation.
	f32CompactBytes, _ := os.ReadFile(f32CompactPath)
	if len(f32CompactBytes) >= len(gotLegacyBytes) {
		t.Fatalf("compact f32 (%d B) should be smaller than base64 JSON f32 (%d B)", len(f32CompactBytes), len(gotLegacyBytes))
	}
}

func TestBuildPretrainedBERTPackageSynthesizesRoleContractFromConfigSentenceTransformers(t *testing.T) {
	sourceDir := writeSyntheticQuantizedBERTFixtureDir(t, 64, 16, 1, 2, 32, 16)
	stPrompts := map[string]any{
		"prompts": map[string]string{
			"query":    "search_query: ",
			"document": "search_document: ",
		},
	}
	raw, err := json.Marshal(stPrompts)
	if err != nil {
		t.Fatalf("marshal config_sentence_transformers.json: %v", err)
	}
	if err := os.WriteFile(filepath.Join(sourceDir, "config_sentence_transformers.json"), raw, 0o644); err != nil {
		t.Fatalf("write config_sentence_transformers.json: %v", err)
	}
	plan, err := PlanPretrainedBERTImportFromDir(sourceDir, "custom/unknown-model")
	if err != nil {
		t.Fatalf("plan import: %v", err)
	}
	outPath := filepath.Join(t.TempDir(), "custom.mll")
	report, err := ExportPretrainedBERTPackageFromDir(sourceDir, plan, outPath)
	if err != nil {
		t.Fatalf("export package: %v", err)
	}
	if report.RetrievalRoleContract == nil {
		t.Fatal("expected synthesized RetrievalRoleContract from config_sentence_transformers.json")
	}
	if report.RetrievalRoleContract.QueryPrefix != "search_query: " || report.RetrievalRoleContract.DocumentPrefix != "search_document: " {
		t.Fatalf("synthesized prefixes = %+v", report.RetrievalRoleContract)
	}
	if report.RetrievalRoleContract.Source != "config_sentence_transformers.json" {
		t.Fatalf("synthesized source = %q", report.RetrievalRoleContract.Source)
	}
	pkg, err := ReadPretrainedBERTPackageFile(outPath)
	if err != nil {
		t.Fatalf("read exported package: %v", err)
	}
	if err := pkg.Validate(); err != nil {
		t.Fatalf("validate exported package: %v", err)
	}
}
