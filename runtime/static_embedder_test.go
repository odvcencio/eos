package eosruntime

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"testing"

	"m31labs.dev/eos/runtime/backend"
	mll "m31labs.dev/mll"
)

func buildTestStaticEmbedderFixture(t *testing.T, vocabSize, tokenDim, projDim int, weightDType string, withWeights, withProj bool) (*StaticEmbedder, []string) {
	t.Helper()
	vocab := make([]string, vocabSize)
	vocab[0] = "[PAD]"
	vocab[1] = "[UNK]"
	vocab[2] = "hello"
	vocab[3] = "world"
	vocab[4] = "quick"
	vocab[5] = "fox"
	vocab[6] = "##s"
	for i := 7; i < vocabSize; i++ {
		vocab[i] = "tok_" + string(rune('a'+(i%26))) + string(rune('0'+((i/26)%10))) + "_" + string(rune('a'+((i/260)%26)))
	}

	tableVals := make([]float32, vocabSize*tokenDim)
	for i := range tableVals {
		tableVals[i] = float32(((i*31+7)%199)-99) / 80.0
	}
	table := backend.NewTensorF32([]int{vocabSize, tokenDim}, tableVals)
	if weightDType == "q8" {
		table = backend.NewTensorQ8([]int{vocabSize, tokenDim}, tableVals)
	} else if weightDType == "q4" {
		table = backend.NewTensorQ4([]int{vocabSize, tokenDim}, tableVals)
	}

	var tokenWeights *backend.Tensor
	if withWeights {
		wVals := make([]float32, vocabSize)
		for i := range wVals {
			wVals[i] = 0.25 + float32((i%11)+1)*0.15
		}
		tokenWeights = backend.NewTensorF32([]int{vocabSize}, wVals)
	}

	var proj *backend.Tensor
	effectiveProjDim := 0
	if withProj {
		effectiveProjDim = projDim
		pVals := make([]float32, tokenDim*projDim)
		for i := range pVals {
			pVals[i] = float32(((i*17+5)%101)-50) / 120.0
		}
		proj = backend.NewTensorF32([]int{tokenDim, projDim}, pVals)
	}

	cfg := StaticEmbedderConfig{
		ModelName:   "test/static-model2vec",
		VocabSize:   vocabSize,
		TokenDim:    tokenDim,
		ProjDim:     effectiveProjDim,
		WeightDType: weightDType,
		Pooling:     "mean",
		TokenizerConfig: HFWordPieceTokenizerConfig{
			DoLowerCase:        true,
			StripAccents:       true,
			ContinuationPrefix: "##",
			UnknownToken:       "[UNK]",
			PadToken:           "[PAD]",
		},
	}
	se, err := NewStaticEmbedder(cfg, vocab, table, tokenWeights, proj)
	if err != nil {
		t.Fatalf("NewStaticEmbedder: %v", err)
	}
	return se, vocab
}

func TestStaticEmbedderSealLoadQ8PackedSizeAndExactRoundTrip(t *testing.T) {
	const (
		vocabSize = 512
		tokenDim  = 256
		projDim   = 256
	)
	f32Embedder, _ := buildTestStaticEmbedderFixture(t, vocabSize, tokenDim, projDim, "f32", true, true)
	q8Embedder, _ := buildTestStaticEmbedderFixture(t, vocabSize, tokenDim, projDim, "q8", true, true)
	q4Embedder, _ := buildTestStaticEmbedderFixture(t, vocabSize, tokenDim, projDim, "q4", true, true)

	dir := t.TempDir()
	f32Path := filepath.Join(dir, "static.f32.mll")
	q8Path := filepath.Join(dir, "static.q8.mll")
	q4Path := filepath.Join(dir, "static.q4.mll")

	if err := f32Embedder.WriteFile(f32Path); err != nil {
		t.Fatalf("write f32: %v", err)
	}
	if err := q8Embedder.WriteFile(q8Path); err != nil {
		t.Fatalf("write q8: %v", err)
	}
	if err := q4Embedder.WriteFile(q4Path); err != nil {
		t.Fatalf("write q4: %v", err)
	}

	f32Bytes, _ := os.ReadFile(f32Path)
	q8Bytes, _ := os.ReadFile(q8Path)
	q4Bytes, _ := os.ReadFile(q4Path)

	// Verify XSTE section exists and token_embeddings is packed DTypeQ8/DTypeQ4 in TNSR.
	reader, err := mll.ReadBytes(q8Bytes, mll.WithDigestVerification())
	if err != nil {
		t.Fatalf("mll.ReadBytes(q8): %v", err)
	}
	if _, ok := reader.Section(tagXSTE); !ok {
		t.Fatal("missing XSTE custom section in sealed static embedder")
	}
	strgBody, _ := reader.Section(mll.TagSTRG)
	strg, _ := mll.ReadStringTable(strgBody)
	tnsrBody, _ := reader.Section(mll.TagTNSR)
	tnsr, _ := mll.ReadTnsrSection(tnsrBody)
	var foundQ8TokenTable bool
	for _, entry := range tnsr.Tensors {
		if strg.At(entry.NameIdx) == staticEmbedderTokenTableName {
			foundQ8TokenTable = true
			if entry.DType != mll.DTypeQ8 || len(entry.Data) != vocabSize*tokenDim {
				t.Fatalf("q8 token_embeddings dtype=%v len=%d, want DTypeQ8 len=%d", entry.DType, len(entry.Data), vocabSize*tokenDim)
			}
		}
	}
	if !foundQ8TokenTable {
		t.Fatal("token_embeddings missing from TNSR")
	}

	// Token table alone is 512*256*4 = 524KB in f32 vs 131KB in q8 (projection is 256KB in both),
	// so total file size drops significantly for both q8 and q4.
	if len(q8Bytes) >= len(f32Bytes)*2/3 {
		t.Fatalf("expected q8 .mll (%d B) to be <2/3 of f32 .mll (%d B)", len(q8Bytes), len(f32Bytes))
	}
	if len(q4Bytes) >= len(q8Bytes) {
		t.Fatalf("expected q4 .mll (%d B) to be smaller than q8 .mll (%d B)", len(q4Bytes), len(q8Bytes))
	}

	// Load back and verify bit-identical outputs vs in-memory embedder.
	loadedQ8, err := LoadStaticEmbedder(q8Path)
	if err != nil {
		t.Fatalf("LoadStaticEmbedder(q8): %v", err)
	}
	loadedQ4, err := LoadStaticEmbedder(q4Path)
	if err != nil {
		t.Fatalf("LoadStaticEmbedder(q4): %v", err)
	}

	texts := []string{"Hello World!", "quick foxs", "hello"}
	inMemBatch, err := q8Embedder.EmbedBatch(texts)
	if err != nil {
		t.Fatalf("in-mem EmbedBatch: %v", err)
	}
	loadedBatch, err := loadedQ8.EmbedBatch(texts)
	if err != nil {
		t.Fatalf("loaded EmbedBatch: %v", err)
	}
	for i := range texts {
		if len(inMemBatch[i]) != projDim || len(loadedBatch[i]) != projDim {
			t.Fatalf("dim mismatch: %d vs %d", len(inMemBatch[i]), len(loadedBatch[i]))
		}
		for d := range inMemBatch[i] {
			if math.Float32bits(inMemBatch[i][d]) != math.Float32bits(loadedBatch[i][d]) {
				t.Fatalf("q8 round-trip mismatch at row %d dim %d: %v != %v", i, d, inMemBatch[i][d], loadedBatch[i][d])
			}
		}
	}

	// Also verify q4 loaded output matches q4 in-memory bit-for-bit, and correlates with f32.
	q4InMem, _ := q4Embedder.EmbedText("hello world")
	q4Loaded, _ := loadedQ4.EmbedText("hello world")
	for d := range q4InMem {
		if math.Float32bits(q4InMem[d]) != math.Float32bits(q4Loaded[d]) {
			t.Fatalf("q4 round-trip mismatch at dim %d: %v != %v", d, q4InMem[d], q4Loaded[d])
		}
	}
	f32Vec, _ := f32Embedder.EmbedText("hello world")
	q8Vec, _ := loadedQ8.EmbedText("hello world")
	if cos := cosineSimilarityF32(f32Vec, q8Vec); cos < 0.999 {
		t.Fatalf("q8 vs f32 cosine = %.6f, want >= 0.999", cos)
	}
}

func TestStaticEmbedderMatryoshkaPrefixSlicing(t *testing.T) {
	se, _ := buildTestStaticEmbedderFixture(t, 64, 128, 256, "f32", true, true)

	full, err := se.EmbedText("hello quick fox")
	if err != nil {
		t.Fatalf("full embed: %v", err)
	}
	if len(full) != 256 {
		t.Fatalf("full len = %d, want 256", len(full))
	}

	for _, dim := range []int{64, 128, 256} {
		prefix, err := se.EmbedTextWithDim("hello quick fox", dim)
		if err != nil {
			t.Fatalf("EmbedTextWithDim(%d): %v", dim, err)
		}
		if len(prefix) != dim {
			t.Fatalf("dim %d output len = %d", dim, len(prefix))
		}
		// Verify unit L2 norm.
		var normSq float64
		for _, v := range prefix {
			normSq += float64(v) * float64(v)
		}
		if math.Abs(math.Sqrt(normSq)-1.0) > 1e-5 {
			t.Fatalf("dim %d L2 norm = %v, want 1.0", dim, math.Sqrt(normSq))
		}
		// Verify prefix view matches EmbedTextWithDim bit-for-bit, and matches normalized slice of full!
		view, err := se.WithOutputDim(dim)
		if err != nil {
			t.Fatalf("WithOutputDim(%d): %v", dim, err)
		}
		viewVec, err := view.EmbedText("hello quick fox")
		if err != nil {
			t.Fatalf("view.EmbedText(%d): %v", dim, err)
		}
		for i := range prefix {
			if math.Float32bits(prefix[i]) != math.Float32bits(viewVec[i]) {
				t.Fatalf("WithOutputDim(%d)[%d] mismatch: %v vs %v", dim, i, prefix[i], viewVec[i])
			}
		}
		// Since L2 normalization is a positive scalar multiple, prefix must have cosine 1.0 with full[:dim].
		if cos := cosineSimilarityF32(prefix, full[:dim]); cos < 0.999999 {
			t.Fatalf("dim %d prefix vs full[:%d] cosine = %.8f, want ~1.0", dim, dim, cos)
		}
	}

	if _, err := se.WithOutputDim(300); err == nil {
		t.Fatal("expected error for output_dim > proj_dim")
	}
}

func TestStaticEmbedderEmptyAndOOVHandling(t *testing.T) {
	seWithUnk, _ := buildTestStaticEmbedderFixture(t, 32, 64, 0, "f32", false, false)

	// Empty string -> deterministic zero vector, no NaN/Inf.
	emptyVec, err := seWithUnk.EmbedText("")
	if err != nil {
		t.Fatalf("empty text: %v", err)
	}
	if len(emptyVec) != 64 {
		t.Fatalf("empty len = %d, want 64", len(emptyVec))
	}
	for i, v := range emptyVec {
		if v != 0 {
			t.Fatalf("empty[%d] = %v, want 0", i, v)
		}
	}

	// Empty token slice and all-out-of-range token IDs -> zero vector.
	emptyTokVec, err := seWithUnk.EmbedTokens(nil)
	if err != nil {
		t.Fatalf("empty tokens: %v", err)
	}
	oovIDsVec, err := seWithUnk.EmbedTokens([]int32{-1, 999})
	if err != nil {
		t.Fatalf("invalid token ids: %v", err)
	}
	for i := range emptyTokVec {
		if emptyTokVec[i] != 0 || oovIDsVec[i] != 0 {
			t.Fatalf("expected zeros at %d, got %v / %v", i, emptyTokVec[i], oovIDsVec[i])
		}
	}

	// OOV word maps to [UNK] (token ID 1) when [UNK] is in vocab.
	oovTextVec, err := seWithUnk.EmbedText("unseenwordxyz")
	if err != nil {
		t.Fatalf("oov text: %v", err)
	}
	unkTokVec, err := seWithUnk.EmbedTokens([]int32{1})
	if err != nil {
		t.Fatalf("unk token: %v", err)
	}
	for i := range oovTextVec {
		if math.Float32bits(oovTextVec[i]) != math.Float32bits(unkTokVec[i]) {
			t.Fatalf("OOV text did not map to [UNK] at %d: %v vs %v", i, oovTextVec[i], unkTokVec[i])
		}
	}

	// Without [UNK] in vocab, all-OOV text returns zero vector cleanly.
	vocabNoUnk := []string{"hello", "world"}
	noUnkTable := backend.NewTensorF32([]int{2, 4}, []float32{1, 0, 0, 0, 0, 1, 0, 0})
	seNoUnk, err := NewStaticEmbedder(StaticEmbedderConfig{
		VocabSize: 2,
		TokenDim:  4,
		Pooling:   "sum",
		TokenizerConfig: HFWordPieceTokenizerConfig{
			DoLowerCase:  true,
			UnknownToken: "[UNK]",
		},
	}, vocabNoUnk, noUnkTable, nil, nil)
	if err != nil {
		t.Fatalf("NewStaticEmbedder no unk: %v", err)
	}
	noUnkOOV, err := seNoUnk.EmbedText("completelyunknown")
	if err != nil {
		t.Fatalf("no-unk OOV text: %v", err)
	}
	for i, v := range noUnkOOV {
		if v != 0 {
			t.Fatalf("no-unk OOV[%d] = %v, want 0", i, v)
		}
	}
}

func TestStaticEmbedderDeterminismAndSumVsMean(t *testing.T) {
	seMean, _ := buildTestStaticEmbedderFixture(t, 64, 32, 64, "f32", true, true)
	cfgSum := seMean.Config()
	cfgSum.Pooling = "sum"
	seSum, err := NewStaticEmbedder(cfgSum, seMean.vocab, seMean.tokenEmbeddings, seMean.tokenWeights, seMean.projection)
	if err != nil {
		t.Fatalf("NewStaticEmbedder sum: %v", err)
	}

	// Repeated runs must be bit-for-bit identical.
	v1, err := seMean.EmbedText("Hello quick fox world")
	if err != nil {
		t.Fatalf("run 1: %v", err)
	}
	for iter := 0; iter < 10; iter++ {
		v2, err := seMean.EmbedText("Hello quick fox world")
		if err != nil {
			t.Fatalf("run %d: %v", iter, err)
		}
		for i := range v1 {
			if math.Float32bits(v1[i]) != math.Float32bits(v2[i]) {
				t.Fatalf("non-deterministic output on iter %d idx %d: %v != %v", iter, i, v1[i], v2[i])
			}
		}
	}

	// After L2 normalization (without projection overflow), sum and mean pooling agree closely.
	vSum, err := seSum.EmbedText("Hello quick fox world")
	if err != nil {
		t.Fatalf("sum embed: %v", err)
	}
	if cos := cosineSimilarityF32(v1, vSum); cos < 0.999999 {
		t.Fatalf("sum vs mean cosine after L2 = %.8f, want ~1.0", cos)
	}

	// Without normalization, sum == N * mean.
	cfgUnnormMean := seMean.Config()
	cfgUnnormMean.DisableNormalize = true
	cfgUnnormSum := cfgUnnormMean
	cfgUnnormSum.Pooling = "sum"
	uMean, _ := NewStaticEmbedder(cfgUnnormMean, seMean.vocab, seMean.tokenEmbeddings, seMean.tokenWeights, seMean.projection)
	uSum, _ := NewStaticEmbedder(cfgUnnormSum, seMean.vocab, seMean.tokenEmbeddings, seMean.tokenWeights, seMean.projection)
	mVec, _ := uMean.EmbedText("hello world") // 2 tokens
	sVec, _ := uSum.EmbedText("hello world")
	for i := range mVec {
		if diff := math.Abs(float64(sVec[i] - 2.0*mVec[i])); diff > 1e-5 {
			t.Fatalf("unnormalized sum[%d]=%v != 2*mean=%v", i, sVec[i], 2.0*mVec[i])
		}
	}
}

func TestStaticEmbedderByteLevelBPEAutoDetectAndTokenize(t *testing.T) {
	// Simulate a Qwen3-derived ByteLevel BPE vocabulary containing single-byte
	// fallback symbols plus 'Ġ'-prefixed whole words and subwords.
	b2u, _ := buildGPT2ByteToUnicode()
	vocab := make([]string, 0, 280)
	vocab = append(vocab, "<|endoftext|>", "[UNK]")
	for b := 0; b < 256; b++ {
		vocab = append(vocab, string(b2u[b]))
	}
	specialStart := len(vocab)
	extraTokens := []string{
		"func",
		"\u0120wrap",
		"Error",
		"\u0120error",
		"err",
		"\u0120hello",
		"\u0120world",
		"\u0120database",
		"\u0120connection",
		"pool",
		"\u0120pool",
	}
	vocab = append(vocab, extraTokens...)

	tokenIndex := make(map[string]int32, len(vocab))
	for i, tok := range vocab {
		tokenIndex[tok] = int32(i)
	}

	const dim = 16
	tableVals := make([]float32, len(vocab)*dim)
	for i := range tableVals {
		tableVals[i] = float32(((i*29+11)%97)-48) / 50.0
	}
	table := backend.NewTensorQ8([]int{len(vocab), dim}, tableVals)

	se, err := NewStaticEmbedder(StaticEmbedderConfig{
		ModelName:       "eos-embed-static-256",
		VocabSize:       len(vocab),
		TokenDim:        dim,
		WeightDType:     "q8",
		Pooling:         "mean",
		TokenizerConfig: DefaultHFWordPieceTokenizerConfig(),
	}, vocab, table, nil, nil)
	if err != nil {
		t.Fatalf("NewStaticEmbedder(BPE): %v", err)
	}
	if !se.IsByteLevelBPE() {
		t.Fatal("expected IsByteLevelBPE() == true for 'Ġ'-prefixed vocabulary")
	}

	// Verify WordPiece fixture remains IsByteLevelBPE() == false.
	wpSE, _ := buildTestStaticEmbedderFixture(t, 64, 16, 0, "f32", false, false)
	if wpSE.IsByteLevelBPE() {
		t.Fatal("expected IsByteLevelBPE() == false for WordPiece '##'-prefixed vocabulary")
	}

	// 1. Word-initial spaces and first-word 'Ġ' whole-word fallback without [UNK] or single-char fragmentation.
	gotHelloWorld := se.Tokenize("hello world")
	wantHelloWorld := []int32{tokenIndex["\u0120hello"], tokenIndex["\u0120world"]}
	if len(gotHelloWorld) != len(wantHelloWorld) || gotHelloWorld[0] != wantHelloWorld[0] || gotHelloWorld[1] != wantHelloWorld[1] {
		t.Fatalf("Tokenize(%q) = %v, want %v (specialStart=%d)", "hello world", gotHelloWorld, wantHelloWorld, specialStart)
	}

	// 2. Code signature with camelCase compound subword ("Ġwrap" + "Error") and punctuation.
	code := "func wrapError(err error) error"
	gotCode := se.Tokenize(code)
	wantCode := []int32{
		tokenIndex["func"],
		tokenIndex["\u0120wrap"],
		tokenIndex["Error"],
		tokenIndex["("],
		tokenIndex["err"],
		tokenIndex["\u0120error"],
		tokenIndex[")"],
		tokenIndex["\u0120error"],
	}
	if len(gotCode) != len(wantCode) {
		t.Fatalf("Tokenize(%q) len=%d (%v), want len=%d (%v)", code, len(gotCode), gotCode, len(wantCode), wantCode)
	}
	for i := range wantCode {
		if gotCode[i] != wantCode[i] {
			t.Fatalf("Tokenize(%q)[%d] = %d (%q), want %d (%q)",
				code, i, gotCode[i], vocab[gotCode[i]], wantCode[i], vocab[wantCode[i]])
		}
	}
	for _, id := range gotCode {
		if id == tokenIndex["[UNK]"] {
			t.Fatalf("unexpected [UNK] token in BPE tokenization: %v", gotCode)
		}
	}

	// 3. Seal to MLL and reload: auto-detection and embeddings must round-trip bit-for-bit.
	mllPath := filepath.Join(t.TempDir(), "bpe_static.q8.mll")
	if err := se.WriteFile(mllPath); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	reloaded, err := LoadStaticEmbedder(mllPath)
	if err != nil {
		t.Fatalf("LoadStaticEmbedder: %v", err)
	}
	if !reloaded.IsByteLevelBPE() {
		t.Fatal("expected reloaded StaticEmbedder IsByteLevelBPE() == true")
	}
	v1, err := se.EmbedText("database connection pool")
	if err != nil {
		t.Fatalf("EmbedText: %v", err)
	}
	v2, err := reloaded.EmbedText("database connection pool")
	if err != nil {
		t.Fatalf("reloaded EmbedText: %v", err)
	}
	for i := range v1 {
		if math.Float32bits(v1[i]) != math.Float32bits(v2[i]) {
			t.Fatalf("reloaded BPE StaticEmbedder mismatch at %d: %v != %v", i, v1[i], v2[i])
		}
	}
}

func TestSymmetricEosEmbedMiniPretrainedBERTRoles(t *testing.T) {
	// Build a custom symmetric distilled BERT directory (like eos-embed-mini-3l)
	// WITHOUT config_sentence_transformers.json prefixes.
	sourceDir := writeSyntheticQuantizedBERTFixtureDir(t, 128, 32, 2, 2, 64, 32)
	plan, err := PlanPretrainedBERTImportFromDir(sourceDir, "eos-embed-mini-3l")
	if err != nil {
		t.Fatalf("PlanPretrainedBERTImportFromDir: %v", err)
	}
	pkgPath := filepath.Join(t.TempDir(), "eos-embed-mini-3l-q8.mll")
	report, err := ExportPretrainedBERTPackageFromDirWithOptions(sourceDir, plan, pkgPath, PretrainedBERTPackageExportOptions{
		WeightDType: "q8",
	})
	if err != nil {
		t.Fatalf("ExportPretrainedBERTPackageFromDirWithOptions: %v", err)
	}
	if report.RetrievalRoleContract == nil {
		t.Fatal("expected symmetric RetrievalRoleContract on eos-embed-mini-3l export")
	}
	if report.RetrievalRoleContract.QueryPrefix != "" || report.RetrievalRoleContract.DocumentPrefix != "" {
		t.Fatalf("expected empty symmetric prefixes, got %+v", report.RetrievalRoleContract)
	}

	ctx := context.Background()
	emb, err := OpenEmbedder(ctx, pkgPath, WithHostOnly())
	if err != nil {
		t.Fatalf("OpenEmbedder: %v", err)
	}
	defer emb.Close()

	rawVec, err := emb.Embed(ctx, "raw", "hello world alpha")
	if err != nil {
		t.Fatalf("Embed(raw): %v", err)
	}
	queryVec, err := emb.Embed(ctx, "query", "hello world alpha")
	if err != nil {
		t.Fatalf("Embed(query): %v", err)
	}
	docVec, err := emb.Embed(ctx, "document", "hello world alpha")
	if err != nil {
		t.Fatalf("Embed(document): %v", err)
	}
	for i := range rawVec {
		if math.Float32bits(rawVec[i]) != math.Float32bits(queryVec[i]) || math.Float32bits(rawVec[i]) != math.Float32bits(docVec[i]) {
			t.Fatalf("symmetric role mismatch at %d: raw=%v query=%v doc=%v", i, rawVec[i], queryVec[i], docVec[i])
		}
	}

	// Also simulate an already-sealed Colab eos-embed-mini-3l package whose XPBT
	// JSON had RetrievalRoleContract == nil at seal time.
	legacyPkg, err := BuildPretrainedBERTPackageFromDir(sourceDir, plan)
	if err != nil {
		t.Fatalf("BuildPretrainedBERTPackageFromDir: %v", err)
	}
	legacyPkg.RetrievalRoleContract = nil
	legacyPkg.IdentitySHA256 = legacyPkg.IdentityHash()
	legacyBytes, err := encodePretrainedBERTPackageMLLWithOptions(legacyPkg, true)
	if err != nil {
		t.Fatalf("encodePretrainedBERTPackageMLLWithOptions: %v", err)
	}
	legacyPath := filepath.Join(t.TempDir(), "legacy-eos-embed-mini-3l-q8.mll")
	if err := os.WriteFile(legacyPath, legacyBytes, 0o644); err != nil {
		t.Fatalf("WriteFile(legacy): %v", err)
	}
	legacyEmb, err := OpenEmbedder(ctx, legacyPath, WithHostOnly())
	if err != nil {
		t.Fatalf("OpenEmbedder(legacy): %v", err)
	}
	defer legacyEmb.Close()
	for _, role := range []string{"raw", "query", "document"} {
		if _, err := legacyEmb.Embed(ctx, role, "beta gamma"); err != nil {
			t.Fatalf("legacy eos-embed-mini-3l Embed(%q): %v", role, err)
		}
	}
}
