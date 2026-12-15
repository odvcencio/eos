package omni

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// legacyDistillFixture builds the legacy-order model formerly constructed by
// the temporary self-check in distill.go, together with its tiny corpus.
func legacyDistillFixture(t *testing.T) (*Model, []string, [][3]int, []float32) {
	t.Helper()
	m, _ := syntheticOrder(t, 1)
	texts := []string{"a b", "b a", "as b", "b as a"}
	triples := [][3]int{{0, 1, 2}, {1, 0, 3}}
	teach := make([]float32, len(texts)*8)
	for i := range teach {
		teach[i] = float32(math.Sin(float64(i)*.37) + .3*math.Cos(float64(i)*1.13))
	}
	return m, texts, triples, teach
}

// syntheticFocusPacked builds a focus-family archive from the legacy fixture
// model, as the former self-check in distill.go did.
func syntheticFocusPacked(t *testing.T) []byte {
	t.Helper()
	m, _ := syntheticOrder(t, 1)
	words := make([]string, 8192)
	type addedTok struct {
		ID      int    `json:"id"`
		Content string `json:"content"`
		Special bool   `json:"special"`
	}
	var added []addedTok
	for i, w := range specials {
		words[i] = w
		added = append(added, addedTok{i, w, true})
	}
	for i := 5; i < 8192; i++ {
		words[i] = fmt.Sprintf("x%d", i)
	}
	words[5], words[6], words[7] = "a", "b", "1"
	tokObj := map[string]any{"version": "1.0", "added_tokens": added, "normalizer": map[string]any{"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "lowercase": true}, "pre_tokenizer": map[string]string{"type": "BertPreTokenizer"}, "model": map[string]any{"type": "WordPiece", "vocab": words, "prefixes": strings.Repeat("A", len(words)), "unk_token": "[UNK]", "continuing_subword_prefix": "##", "max_input_chars_per_word": 100}}
	tokJSON, err := json.Marshal(tokObj)
	if err != nil {
		t.Fatalf("tokjson: %v", err)
	}
	ed := &EditableModel{TokensJSON: tokJSON, Pool: [9]float32{.25, .5, 64, 48, .1, .125, .375, .2, 1}}
	for id := range ed.Codes {
		copy(ed.Codes[id][:], m.packed[id*64:])
	}
	for i := 5; i < 8192; i++ {
		ed.Scales[i] = 1000
		ed.IDFBins[i] = uint8(i % 8)
	}
	copy(ed.Net[:], m.order.net)
	packed, err := ed.PackOmni()
	if err != nil {
		t.Fatalf("pack base: %v", err)
	}
	return packed
}

func distillTestNorm(v []float32) float64 {
	sum := 0.
	for _, x := range v {
		sum += float64(x) * float64(x)
	}
	return math.Sqrt(sum)
}

func TestDsSelectWordPairZeroSlots(t *testing.T) {
	words := []dsWeightedHash{{hash: 1, weight: 3}, {hash: 2, weight: 2}, {hash: 3, weight: 1}}
	pairs := []dsWeightedHash{{hash: 10, weight: 3}, {hash: 11, weight: 2}, {hash: 12, weight: 1}, {hash: 13, weight: .5}}

	// The regression: with BigramSlots == 0, pairs must never be backfilled
	// into the selected slots once the word list is exhausted.
	selWords, selPairs := dsSelectWordPair(words, pairs, 0)
	if len(selPairs) != 0 {
		t.Fatalf("slots=0 selected %d pairs, want none: %v", len(selPairs), selPairs)
	}
	if len(selWords) != len(words) {
		t.Fatalf("slots=0 selected %d words, want %d", len(selWords), len(words))
	}

	// With slots > 0, backfilling pairs beyond the quota remains intended
	// when there are not enough words to fill termSlots.
	selWords, selPairs = dsSelectWordPair(words, pairs, 2)
	if len(selWords) != len(words) || len(selPairs) != len(pairs) {
		t.Fatalf("slots=2 words=%d pairs=%d, want %d/%d", len(selWords), len(selPairs), len(words), len(pairs))
	}

	manyWords := make([]dsWeightedHash, 2*termSlots)
	for i := range manyWords {
		manyWords[i] = dsWeightedHash{hash: uint16(i + 1), weight: float64(len(manyWords) - i)}
	}
	manyPairs := make([]dsWeightedHash, 2*termSlots)
	for i := range manyPairs {
		manyPairs[i] = dsWeightedHash{hash: uint16(1000 + i), weight: float64(len(manyPairs) - i)}
	}
	selWords, selPairs = dsSelectWordPair(manyWords, manyPairs, 0)
	if len(selPairs) != 0 || len(selWords) != termSlots {
		t.Fatalf("slots=0 plentiful words: words=%d pairs=%d, want %d/0", len(selWords), len(selPairs), termSlots)
	}
	selWords, selPairs = dsSelectWordPair(manyWords, manyPairs, 8)
	if len(selWords) != termSlots-8 || len(selPairs) != 8 {
		t.Fatalf("slots=8 plentiful words: words=%d pairs=%d, want %d/8", len(selWords), len(selPairs), termSlots-8)
	}
	// Negative slots clamp to zero and must behave exactly like slots=0.
	selWords, selPairs = dsSelectWordPair(manyWords, manyPairs, -3)
	if len(selPairs) != 0 || len(selWords) != termSlots {
		t.Fatalf("slots=-3: words=%d pairs=%d, want %d/0", len(selWords), len(selPairs), termSlots)
	}
}

func TestDistillForwardMatchesEmbed(t *testing.T) {
	m, texts, triples, teach := legacyDistillFixture(t)
	params, err := DistillInitialParams(m)
	if err != nil {
		t.Fatalf("initial params: %v", err)
	}
	ctx, err := dsNewDistillContext(m, nil, texts, triples, nil, teach, teach)
	if err != nil {
		t.Fatalf("ctx: %v", err)
	}
	maxFwd := 0.
	for ti := range texts {
		occ := &dsOcc{}
		emb := make([]float64, 512)
		ctx.dsForwardOcc(params, ti, false, occ, emb)
		want := m.Embed(texts[ti])
		for d := range want {
			maxFwd = max(maxFwd, math.Abs(emb[d]-float64(want[d])))
		}
	}
	t.Logf("forward maxdiff=%g", maxFwd)
	if maxFwd > 2e-6 {
		t.Fatalf("forward mismatch %g", maxFwd)
	}
}

func TestDistillStepCheckGradients(t *testing.T) {
	m, texts, triples, teach := legacyDistillFixture(t)
	params, err := DistillInitialParams(m)
	if err != nil {
		t.Fatalf("initial params: %v", err)
	}
	indices := []int{0, 1, 2, 10, 50, 112, 113, 114, 115, 116, 117, 118, 119, 120, 126, 128}
	ana, num, maxErr, err := DistillStepCheck(m, texts, triples, teach, teach, slices.Clone(params), nil, indices, 1e-6)
	if err != nil {
		t.Fatalf("stepcheck: %v", err)
	}
	if len(ana) != len(indices) || len(num) != len(indices) {
		t.Fatalf("stepcheck returned %d/%d gradients for %d indices", len(ana), len(num), len(indices))
	}
	maxAna := 0.
	for i := range ana {
		t.Logf("grad idx=%d ana=%.12g num=%.12g diff=%.3g", indices[i], ana[i], num[i], math.Abs(ana[i]-num[i]))
		maxAna = max(maxAna, math.Abs(ana[i]))
	}
	t.Logf("grad maxErr=%g maxAna=%g", maxErr, maxAna)
	if maxErr > 1e-4*(1+maxAna) {
		t.Fatalf("gradient mismatch maxErr=%g maxAna=%g", maxErr, maxAna)
	}
}

func TestDistillShortPoolingGradCheck(t *testing.T) {
	m, _, _, _ := legacyDistillFixture(t)
	texts := []string{
		strings.Repeat("a b ", 45),
		strings.Repeat("b a ", 45),
		strings.Repeat("a b as ", 30),
	}
	triples := [][3]int{{0, 1, 2}, {1, 0, 2}}
	teach := make([]float32, len(texts)*8)
	for i := range teach {
		teach[i] = float32(math.Sin(float64(i)*.37) + .3*math.Cos(float64(i)*1.13))
	}
	ctx, err := dsNewDistillContextWithTeacherDim(m, nil, texts, triples, nil, teach, teach, 8, DistillConfig{ShortPooling: true})
	if err != nil {
		t.Fatalf("ctx: %v", err)
	}
	if !ctx.shortPooling {
		t.Fatalf("shortPooling not enabled")
	}
	for i, ids := range ctx.ids {
		if len(ids) <= 64 {
			t.Fatalf("text %d has %d tokens, want >64 for short pooling", i, len(ids))
		}
	}
	params := ctx.initialParams()
	// Forward must match EmbedShort exactly (up to float32 rounding).
	for ti := range texts {
		occ := &dsOcc{}
		emb := make([]float64, 512)
		ctx.dsForwardOccAuto(params, ti, false, occ, emb)
		if !occ.short {
			t.Fatalf("text %d did not take short-pooling forward path", ti)
		}
		want := m.EmbedShort(texts[ti])
		maxFwd := 0.
		for d := range want {
			maxFwd = max(maxFwd, math.Abs(emb[d]-float64(want[d])))
		}
		t.Logf("short forward text=%d maxdiff=%g", ti, maxFwd)
		if maxFwd > 1e-5 {
			t.Fatalf("short-pooling forward mismatch text=%d maxdiff=%g", ti, maxFwd)
		}
	}
	// Indices across net, pool and mult.
	indices := []int{0, 1, 2, 10, 50, ctx.netLen - 1, ctx.poolOffset(), ctx.poolOffset() + 1, ctx.poolOffset() + 2, ctx.poolOffset() + 4, ctx.poolOffset() + 5}
	found := -1
	for _, ids := range ctx.ids {
		for _, id := range ids {
			if id >= 5 && id < ctx.vocabSize() && ctx.initScales[id] > 0 {
				found = id
				break
			}
		}
		if found >= 0 {
			break
		}
	}
	if found < 0 {
		for _, ids := range ctx.ids {
			for _, id := range ids {
				if id >= 0 && id < ctx.vocabSize() && ctx.initScales[id] > 0 {
					found = id
					break
				}
			}
			if found >= 0 {
				break
			}
		}
	}
	if found >= 0 {
		indices = append(indices, ctx.multOffset()+found)
	}
	_, grad, _, _ := ctx.dsBatchLossAndGrad(params, triples, false, true, false)
	eps := 1e-6
	maxErr := 0.
	for _, idx := range indices {
		orig := params[idx]
		params[idx] = orig + eps
		lp := dsDistillLossOnly(ctx, params, triples, false)
		params[idx] = orig - eps
		lm := dsDistillLossOnly(ctx, params, triples, false)
		params[idx] = orig
		num := (lp - lm) / (2 * eps)
		errV := math.Abs(grad[idx] - num)
		t.Logf("short grad idx=%d ana=%.12g num=%.12g diff=%.3g", idx, grad[idx], num, errV)
		maxErr = max(maxErr, errV)
	}
	t.Logf("short-pooling grad maxErr=%g", maxErr)
	if maxErr >= 1e-4 {
		t.Fatalf("short-pooling gradient mismatch maxErr=%g, want < 1e-4", maxErr)
	}
}

func TestEmbedShortAndInteractionsNorm(t *testing.T) {
	m, _, _, _ := legacyDistillFixture(t)
	longText := strings.Repeat("a b ", 80)
	short := m.EmbedShort(longText)
	if len(short) != 512 {
		t.Fatalf("EmbedShort len=%d, want 512", len(short))
	}
	if norm := distillTestNorm(short); math.Abs(norm-1) > 1e-5 {
		t.Fatalf("EmbedShort norm=%g, want 1", norm)
	}
	inter := m.EmbedInteractions("a b as b", .15, .1)
	if norm := distillTestNorm(inter); math.Abs(norm-1) > 1e-5 {
		t.Fatalf("EmbedInteractions norm=%g, want 1", norm)
	}
	zeroInter := m.EmbedInteractions("a b", 0, 0)
	shortAB := m.EmbedShort("a b")
	if len(zeroInter) != len(shortAB) {
		t.Fatalf("zero interaction len=%d, EmbedShort len=%d", len(zeroInter), len(shortAB))
	}
	for i := range zeroInter {
		if zeroInter[i] != shortAB[i] {
			t.Fatalf("zero interaction mismatch at %d: %v vs %v", i, zeroInter[i], shortAB[i])
		}
	}
}

func TestHybridInteractionIndexAndSearchWithBigrams(t *testing.T) {
	basePacked := syntheticFocusPacked(t)
	if len(basePacked) > MaxBudgetBytes {
		t.Fatalf("basepacked=%d exceeds budget=%d", len(basePacked), MaxBudgetBytes)
	}
	decodedBase, err := Decode(basePacked)
	if err != nil {
		t.Fatalf("decode base: %v", err)
	}
	texts := []string{"a b", "b a", "a 1", "1 a", "b 1", "1 b", "a b 1", "b 1 a"}
	var hbuf bytes.Buffer
	docsFn := func(yield func(string, error) bool) {
		for _, txt := range texts {
			if !yield(txt, nil) {
				return
			}
		}
	}
	nHybrid, err := decodedBase.WriteHybridInteractionIndex(&hbuf, docsFn, HybridIndexConfig{BigramSlots: 8})
	if err != nil {
		t.Fatalf("write hybrid: %v", err)
	}
	if nHybrid != int64(len(texts)) {
		t.Fatalf("hybrid n=%d, want %d", nHybrid, len(texts))
	}
	hidx, err := decodedBase.OpenIndex(bytes.NewReader(hbuf.Bytes()), int64(hbuf.Len()))
	if err != nil {
		t.Fatalf("open hybrid: %v", err)
	}
	bhits, err := hidx.SearchWithBigrams("a b", 3, HybridIndexConfig{BigramSlots: 8})
	if err != nil {
		t.Fatalf("search bigrams: %v", err)
	}
	if len(bhits) == 0 || bhits[0].Row != 0 {
		t.Fatalf("bigram search top not exact doc: %v", bhits)
	}
	// With zero bigram slots the bigram search must reduce to plain hybrid
	// search: same rows in the same order with (numerically) the same scores.
	zHits, err := hidx.SearchWithBigrams("a b", 3, HybridIndexConfig{BigramSlots: 0})
	if err != nil {
		t.Fatalf("search zero: %v", err)
	}
	sHits, err := hidx.Search("a b", 3)
	if err != nil {
		t.Fatalf("search plain: %v", err)
	}
	if len(zHits) != len(sHits) {
		t.Fatalf("zero bigram mismatch %v vs %v", zHits, sHits)
	}
	for i := range zHits {
		if zHits[i].Row != sHits[i].Row || math.Abs(zHits[i].Score-sHits[i].Score) > 1e-9 {
			t.Fatalf("zero bigram mismatch %v vs %v", zHits, sHits)
		}
	}
	// The stored row for "a b" must carry the (a,b) pair hash alongside the
	// word hashes, in sorted order.
	row0 := hbuf.Bytes()[indexHeaderSize : indexHeaderSize+256]
	var hashes []uint16
	for i := 0; i < 32; i++ {
		h := binary.LittleEndian.Uint16(row0[vectorBytes+2*i:])
		if h != 0 {
			hashes = append(hashes, h)
		}
	}
	codeA := mix32(uint32(5) ^ (1 * 0x9e3779b1))
	codeB := mix32(uint32(6) ^ (1 * 0x9e3779b1))
	pairHash := uint16(1 + mix32(codeA^mix32(codeB+4099))%65535)
	if !slices.Contains(hashes, pairHash) {
		t.Fatalf("pair hash %d missing from row hashes %v", pairHash, hashes)
	}
	if !slices.IsSorted(hashes) {
		t.Fatalf("row hashes not sorted: %v", hashes)
	}
}

func TestDistillEndToEndTiny(t *testing.T) {
	dir := t.TempDir()
	dataDir := filepath.Join(dir, "data")
	outDir := filepath.Join(dir, "out")
	if err := os.MkdirAll(dataDir, 0o755); err != nil {
		t.Fatalf("mkdir data: %v", err)
	}
	basePath := filepath.Join(dir, "base.omni")
	if err := os.WriteFile(basePath, syntheticFocusPacked(t), 0o644); err != nil {
		t.Fatalf("write base: %v", err)
	}
	texts := []string{"a b", "b a", "a 1", "1 a", "b 1", "1 b", "a b 1", "b 1 a"}
	var tb strings.Builder
	for i, txt := range texts {
		fmt.Fprintf(&tb, "{\"id\":%d,\"text\":%q}\n", i, txt)
	}
	if err := os.WriteFile(filepath.Join(dataDir, "texts.jsonl"), []byte(tb.String()), 0o644); err != nil {
		t.Fatalf("write texts: %v", err)
	}
	var train [][3]int
	cycle := [][3]int{{0, 1, 2}, {6, 7, 3}, {4, 5, 2}}
	for r := 0; r < 20; r++ {
		train = append(train, cycle...)
	}
	dev := [][3]int{{0, 1, 3}, {6, 7, 4}}
	tripleObj := struct {
		Train [][3]int `json:"train"`
		Dev   [][3]int `json:"dev"`
	}{train, dev}
	triData, err := json.Marshal(tripleObj)
	if err != nil {
		t.Fatalf("marshal triples: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dataDir, "triples.json"), triData, 0o644); err != nil {
		t.Fatalf("write triples: %v", err)
	}
	writeTeach := func(name string, off float64) {
		vals := make([]float32, len(texts)*384)
		for row := range texts {
			norm := 0.
			for d := 0; d < 384; d++ {
				v := math.Sin(float64(row*13+d)*.017+off) + .5*math.Cos(float64(row*7+d)*.031+off)
				vals[row*384+d] = float32(v)
				norm += v * v
			}
			norm = math.Sqrt(norm)
			for d := 0; d < 384; d++ {
				vals[row*384+d] = float32(float64(vals[row*384+d]) / norm)
			}
		}
		buf := make([]byte, len(vals)*4)
		for i, v := range vals {
			binary.LittleEndian.PutUint32(buf[4*i:], math.Float32bits(v))
		}
		if err := os.WriteFile(filepath.Join(dataDir, name), buf, 0o644); err != nil {
			t.Fatalf("write teacher: %v", err)
		}
	}
	writeTeach("teacher_bge.f32", .3)
	writeTeach("teacher_minilm.f32", 1.7)
	report, err := Distill(context.Background(), DistillConfig{DataDir: dataDir, BasePath: basePath, OutDir: outDir, Epochs: 1, BatchSize: 2, Seed: 1441})
	if err != nil {
		t.Fatalf("distill e2e: %v", err)
	}
	t.Logf("report=%+v", *report)
	if report.TrainTriples != len(train) || report.DevTriples != len(dev) {
		t.Fatalf("report triples train=%d dev=%d, want %d/%d", report.TrainTriples, report.DevTriples, len(train), len(dev))
	}
	if report.DistillDevMRR10 < report.BaselineDevMRR10-1e-12 || report.BinaryDevMRR10 < report.BaselineDevMRR10-1e-12 {
		t.Fatalf("dev regression: baseline=%g distill=%g binary=%g", report.BaselineDevMRR10, report.DistillDevMRR10, report.BinaryDevMRR10)
	}
	for _, p := range []string{report.RetDistillPath, report.RetBinaryPath, report.InteractionsPath, report.DevReportPath} {
		if _, err := os.Stat(p); err != nil {
			t.Fatalf("missing output %s: %v", p, err)
		}
	}
	for _, p := range []string{report.RetDistillPath, report.RetBinaryPath} {
		if _, err := Load(p); err != nil {
			t.Fatalf("load output %s: %v", p, err)
		}
	}
	if report.RetDistillBytes <= 0 || report.RetDistillBytes > MaxBudgetBytes || report.RetBinaryBytes <= 0 || report.RetBinaryBytes > MaxBudgetBytes {
		t.Fatalf("unexpected output sizes distill=%d binary=%d budget=%d", report.RetDistillBytes, report.RetBinaryBytes, MaxBudgetBytes)
	}
}

func TestPackEditableRoundTripRefined(t *testing.T) {
	data, err := os.ReadFile("../../internal/eosfind/refined.omni")
	if err != nil {
		t.Fatalf("load refined fixture: %v", err)
	}
	ed, err := ExtractEditable(data)
	if err != nil {
		t.Fatalf("ExtractEditable: %v", err)
	}
	if ed == nil {
		t.Fatal("ExtractEditable returned nil model")
	}
	// Pick a token with a non-zero scale so the scale adjustment is real.
	id := 5
	for id < len(ed.Scales) && ed.Scales[id] == 0 {
		id++
	}
	if id >= len(ed.Scales) {
		t.Fatal("refined model has no non-zero scale to adjust")
	}
	origSign := ed.Sign(id, 0)
	ed.SetSign(id, 0, origSign < 0)
	if got := ed.Sign(id, 0); got == origSign {
		t.Fatalf("SetSign did not flip sign of token %d dim 0 (still %v)", id, got)
	}
	origScale := ed.Scale(id)
	step := 4. / 8192
	candidate := origScale + step
	if candidate > 2047./8192 {
		candidate = origScale - step
	}
	ed.SetScale(id, candidate)
	if got := ed.Scale(id); got == origScale {
		t.Fatalf("SetScale did not change scale of token %d (%g -> %g)", id, origScale, got)
	}
	out, err := ed.PackOmni()
	if err != nil {
		t.Fatalf("PackOmni: %v", err)
	}
	if len(out) > MaxBudgetBytes {
		t.Fatalf("packed archive len=%d exceeds MaxBudgetBytes=%d (563301)", len(out), MaxBudgetBytes)
	}
	decoded, err := Decode(out)
	if err != nil {
		t.Fatalf("Decode packed archive: %v", err)
	}
	if decoded == nil || decoded.VocabSize() != 8192 || decoded.Dim() != 512 || decoded.Bits() != 1 {
		t.Fatalf("decoded shape vocab=%d dim=%d bits=%d, want 8192/512/1", decoded.VocabSize(), decoded.Dim(), decoded.Bits())
	}
}

func writeSyntheticBEIRFixture(t *testing.T, dir string, docIDs, docTexts, queryIDs, queryTexts []string, rel map[string]map[string]float64) {
	t.Helper()
	if err := os.MkdirAll(filepath.Join(dir, "qrels"), 0o755); err != nil {
		t.Fatalf("mkdir fixture %s: %v", dir, err)
	}
	var corpus strings.Builder
	for i, docID := range docIDs {
		line, err := json.Marshal(map[string]any{"_id": docID, "title": "", "text": docTexts[i]})
		if err != nil {
			t.Fatalf("marshal corpus: %v", err)
		}
		corpus.Write(line)
		corpus.WriteByte('\n')
	}
	if err := os.WriteFile(filepath.Join(dir, "corpus.jsonl"), []byte(corpus.String()), 0o644); err != nil {
		t.Fatalf("write corpus: %v", err)
	}
	var queries strings.Builder
	for i, queryID := range queryIDs {
		line, err := json.Marshal(map[string]any{"_id": queryID, "text": queryTexts[i]})
		if err != nil {
			t.Fatalf("marshal queries: %v", err)
		}
		queries.Write(line)
		queries.WriteByte('\n')
	}
	if err := os.WriteFile(filepath.Join(dir, "queries.jsonl"), []byte(queries.String()), 0o644); err != nil {
		t.Fatalf("write queries: %v", err)
	}
	var qrels strings.Builder
	qrels.WriteString("query-id\tdoc-id\tgrade\n")
	for _, queryID := range queryIDs {
		for _, docID := range docIDs {
			if grade, ok := rel[queryID][docID]; ok {
				fmt.Fprintf(&qrels, "%s\t%s\t%g\n", queryID, docID, grade)
			}
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "qrels", "test.tsv"), []byte(qrels.String()), 0o644); err != nil {
		t.Fatalf("write qrels: %v", err)
	}
}

func TestBEIRScorerSynthetic(t *testing.T) {
	docIDs := []string{"d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7"}
	docTexts := []string{"a b", "b a", "a 1", "1 a", "b 1", "1 b", "a b 1", "b 1 a"}

	// --- Direct nDCG@10 scoring via beirScoreHits on a built task. ---
	directTask, err := beirBuildTask("toy direct", false, docIDs, docTexts,
		map[string]string{"q0": "a b"},
		map[string]map[string]float64{"q0": {"d0": 2, "d1": 1}})
	if err != nil {
		t.Fatalf("build direct task: %v", err)
	}
	// Ranking [d0(grade2), d2(nonrelevant), d1(grade1)]: DCG@10 =
	// 2*1 + 1/log2(4); ideal = 2*1 + 1/log2(3).
	ndcg, recall, err := beirScoreHits(directTask, [][]Hit{{{Row: 0, Score: .9}, {Row: 2, Score: .8}, {Row: 1, Score: .7}}})
	if err != nil {
		t.Fatalf("score hits: %v", err)
	}
	wantNDCG := (2 + 1*(1/math.Log2(4))) / (2 + 1*(1/math.Log2(3)))
	if len(ndcg) != 1 || math.Abs(ndcg[0]-wantNDCG) > 1e-12 {
		t.Fatalf("nDCG@10=%v, want [%v]", ndcg, wantNDCG)
	}
	if len(recall) != 1 || recall[0] != 1 {
		t.Fatalf("recall@10=%v, want [1]", recall)
	}
	ndcg, recall, err = beirScoreHits(directTask, [][]Hit{{{Row: 0, Score: .9}, {Row: 1, Score: .8}}})
	if err != nil {
		t.Fatalf("score perfect hits: %v", err)
	}
	if math.Abs(ndcg[0]-1) > 1e-12 || recall[0] != 1 {
		t.Fatalf("perfect ranking nDCG@10/recall=%v/%v, want 1/1", ndcg, recall)
	}
	// A ranking with no relevant documents in the top 10 scores zero.
	ndcg, _, err = beirScoreHits(directTask, [][]Hit{{{Row: 2, Score: .9}, {Row: 3, Score: .8}}})
	if err != nil {
		t.Fatalf("score irrelevant hits: %v", err)
	}
	if ndcg[0] != 0 {
		t.Fatalf("irrelevant ranking nDCG@10=%v, want 0", ndcg)
	}

	// --- Paired bootstrap CI helpers on synthetic per-query scores. ---
	taskA, err := beirBuildTask("toy a", false, docIDs, docTexts,
		map[string]string{"qa": "a b"}, map[string]map[string]float64{"qa": {"d0": 1}})
	if err != nil {
		t.Fatalf("build task a: %v", err)
	}
	taskB, err := beirBuildTask("toy b", false, docIDs, docTexts,
		map[string]string{"qb": "b a"}, map[string]map[string]float64{"qb": {"d1": 1}})
	if err != nil {
		t.Fatalf("build task b: %v", err)
	}
	scores := map[string]*beirVariantScores{
		"focus_short": {
			ndcg: map[*beirTask][]float64{
				taskA: {.4, .5, .6, .5},
				taskB: {.3, .7, .5, .5},
			},
		},
		"focus_raw": {
			ndcg: map[*beirTask][]float64{
				taskA: {.5, .6, .7, .6},
				taskB: {.4, .8, .6, .6},
			},
		},
		"variant": {
			ndcg: map[*beirTask][]float64{
				taskA: {.6, .4, .9, .5},
				taskB: {.3, .9, .3, .9},
			},
		},
	}
	bootTasks := []*beirTask{taskA, taskB}
	cis := beirBootstrapCIs([]string{"focus_raw", "variant"}, "focus_short", bootTasks, scores)
	// focus_raw beats the reference by a constant +0.1 on every query, so
	// every bootstrap replicate of the macro delta is exactly +0.1.
	if ci, ok := cis["focus_raw"]; !ok || math.Abs(ci[0]-.1) > 1e-12 || math.Abs(ci[1]-.1) > 1e-12 {
		t.Fatalf("constant-delta bootstrap CI=%v (present=%v), want [0.1 0.1]", cis["focus_raw"], ok)
	}
	if ci, ok := cis["variant"]; !ok || ci[0] >= ci[1] || math.IsNaN(ci[0]) || math.IsNaN(ci[1]) || math.IsInf(ci[0], 0) || math.IsInf(ci[1], 0) {
		t.Fatalf("variant bootstrap CI=%v (present=%v), want a finite non-degenerate interval", cis["variant"], ok)
	}
	paired := make(map[string]PairedDelta)
	beirAddComparisons(paired, []string{"focus_short", "focus_raw", "variant"}, []string{"focus_raw", "variant"}, "focus_short", bootTasks, scores)
	rawDelta, ok := paired["focus_raw"]
	if !ok {
		t.Fatalf("paired comparisons missing focus_raw: %v", paired)
	}
	if math.Abs(rawDelta.Macro-.6) > 1e-12 || math.Abs(rawDelta.Delta-.1) > 1e-12 || math.Abs(rawDelta.CI95[0]-.1) > 1e-12 || math.Abs(rawDelta.CI95[1]-.1) > 1e-12 {
		t.Fatalf("focus_raw paired=%+v, want macro .6 delta .1 CI [.1 .1]", rawDelta)
	}
	varDelta, ok := paired["variant-vs-focus_short"]
	if !ok {
		t.Fatalf("paired comparisons missing variant-vs-focus_short: %v", paired)
	}
	if math.Abs(varDelta.Macro-.6) > 1e-12 || math.Abs(varDelta.Delta-.1) > 1e-12 || varDelta.CI95[0] > varDelta.CI95[1] || varDelta.CI95[0] > varDelta.Delta || varDelta.CI95[1] < varDelta.Delta {
		t.Fatalf("variant paired=%+v, want macro .6 delta .1 with CI containing the delta", varDelta)
	}

	// --- End to end EvalSuite on a synthetic BEIR + NanoBEIR fixture. ---
	root := t.TempDir()
	beirDir := filepath.Join(root, "beir")
	nanoDir := filepath.Join(root, "nano")
	writeSyntheticBEIRFixture(t, filepath.Join(beirDir, "toybeir"), docIDs, docTexts,
		[]string{"q0", "q1", "q2", "q3"}, []string{"a b", "b a", "a 1", "1 a"},
		map[string]map[string]float64{
			"q0": {"d0": 1},
			"q1": {"d1": 1},
			"q2": {"d2": 1},
			"q3": {"d3": 1},
		})
	writeSyntheticBEIRFixture(t, filepath.Join(nanoDir, "toynano"), docIDs, docTexts,
		[]string{"nq0", "nq1"}, []string{"b 1", "1 b"},
		map[string]map[string]float64{
			"nq0": {"d4": 1},
			"nq1": {"d5": 1},
		})
	modelBytes := focusArchive(t, nil)
	basePath := filepath.Join(root, "base.omni")
	if err := os.WriteFile(basePath, modelBytes, 0o644); err != nil {
		t.Fatalf("write base model: %v", err)
	}
	outDir := filepath.Join(root, "evalout")
	report, err := EvalSuite(context.Background(), EvalConfig{
		BasePath:       basePath,
		RetDistillPath: basePath,
		BEIRDir:        beirDir,
		NanoDir:        nanoDir,
		OutDir:         outDir,
	})
	if err != nil {
		t.Fatalf("EvalSuite: %v", err)
	}
	if got := report.BEIR["focus_short"]["ndcg@10"]; got < .75 || got > 1+1e-12 {
		t.Fatalf("BEIR focus_short ndcg@10=%g, want in [0.75, 1]", got)
	}
	if got := report.BEIR["focus_short"]["toybeir"]; got < .75 || got > 1+1e-12 {
		t.Fatalf("BEIR focus_short toybeir=%g, want in [0.75, 1]", got)
	}
	if got := report.Nano["focus_short"]["ndcg@10"]; got < .75 || got > 1+1e-12 {
		t.Fatalf("Nano focus_short ndcg@10=%g, want in [0.75, 1]", got)
	}
	if got := report.Nano["focus_short"]["toynano"]; got < .75 || got > 1+1e-12 {
		t.Fatalf("Nano focus_short toynano=%g, want in [0.75, 1]", got)
	}
	if got := report.Hybrid["focus_hybrid_words"]["ndcg@10"]; got < .5 || got > 1+1e-12 {
		t.Fatalf("Hybrid focus_hybrid_words ndcg@10=%g, want in [0.5, 1]", got)
	}
	if got := report.Hybrid["retdistill_hybrid_bigrams"]["ndcg@10"]; got < .5 || got > 1+1e-12 {
		t.Fatalf("Hybrid retdistill_hybrid_bigrams ndcg@10=%g, want in [0.5, 1]", got)
	}
	rawPaired, ok := report.Paired["focus_raw"]
	if !ok {
		t.Fatalf("EvalSuite paired missing focus_raw: %v", report.Paired)
	}
	refMacro := report.BEIR["focus_short"]["ndcg@10"]
	if math.Abs(rawPaired.Delta-(rawPaired.Macro-refMacro)) > 1e-12 {
		t.Fatalf("focus_raw paired=%+v, delta inconsistent with ref macro %g", rawPaired, refMacro)
	}
	if rawPaired.CI95[0] > rawPaired.CI95[1] || math.IsNaN(rawPaired.CI95[0]) || math.IsNaN(rawPaired.CI95[1]) || math.IsInf(rawPaired.CI95[0], 0) || math.IsInf(rawPaired.CI95[1], 0) {
		t.Fatalf("focus_raw paired CI=%v, want a finite ordered interval", rawPaired.CI95)
	}
	bigPaired, ok := report.Paired["retdistill_hybrid_bigrams-vs-focus_hybrid_words"]
	if !ok {
		t.Fatalf("EvalSuite paired missing retdistill_hybrid_bigrams-vs-focus_hybrid_words: %v", report.Paired)
	}
	if bigPaired.CI95[0] > bigPaired.CI95[1] || math.IsNaN(bigPaired.CI95[0]) || math.IsNaN(bigPaired.CI95[1]) {
		t.Fatalf("bigram paired CI=%v, want a finite ordered interval", bigPaired.CI95)
	}
	for _, name := range []string{"retdistill-beir.json", "retdistill-nano.json", "retdistill-hybrid.json"} {
		if _, err := os.Stat(filepath.Join(outDir, name)); err != nil {
			t.Fatalf("missing EvalSuite output %s: %v", name, err)
		}
	}

	// --- WriteHybridInteractionIndex vs SearchWithBigrams on the fixture
	// corpus, using the same synthetic model EvalSuite evaluated. ---
	decoded, err := Decode(modelBytes)
	if err != nil {
		t.Fatalf("decode fixture model: %v", err)
	}
	var buf bytes.Buffer
	docsFn := func(yield func(string, error) bool) {
		for _, txt := range docTexts {
			if !yield(txt, nil) {
				return
			}
		}
	}
	nDocs, err := decoded.WriteHybridInteractionIndex(&buf, docsFn, HybridIndexConfig{BigramSlots: 8})
	if err != nil {
		t.Fatalf("WriteHybridInteractionIndex: %v", err)
	}
	if nDocs != int64(len(docTexts)) {
		t.Fatalf("hybrid interaction index rows=%d, want %d", nDocs, len(docTexts))
	}
	idx, err := decoded.OpenIndex(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
	if err != nil {
		t.Fatalf("OpenIndex: %v", err)
	}
	bhits, err := idx.SearchWithBigrams("a b", 3, HybridIndexConfig{BigramSlots: 8})
	if err != nil {
		t.Fatalf("SearchWithBigrams: %v", err)
	}
	if len(bhits) == 0 || bhits[0].Row != 0 {
		t.Fatalf("SearchWithBigrams top hit=%v, want row 0", bhits)
	}
	zHits, err := idx.SearchWithBigrams("a b", 3, HybridIndexConfig{BigramSlots: 0})
	if err != nil {
		t.Fatalf("SearchWithBigrams slots=0: %v", err)
	}
	sHits, err := idx.Search("a b", 3)
	if err != nil {
		t.Fatalf("Search: %v", err)
	}
	if len(zHits) != len(sHits) {
		t.Fatalf("slots=0 bigram search %v differs from plain search %v", zHits, sHits)
	}
	for i := range zHits {
		if zHits[i].Row != sHits[i].Row || math.Abs(zHits[i].Score-sHits[i].Score) > 1e-9 {
			t.Fatalf("slots=0 bigram search %v differs from plain search %v", zHits, sHits)
		}
	}
}
