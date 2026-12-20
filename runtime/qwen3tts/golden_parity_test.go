package qwen3tts

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"testing"
	"time"
)

type goldenVoiceDesign struct {
	Text               string    `json:"text"`
	Instruct           string    `json:"instruct"`
	Language           string    `json:"language"`
	NonStreamingMode   bool      `json:"non_streaming_mode"`
	SampleRate         int       `json:"sample_rate"`
	NumSamples         int       `json:"num_samples"`
	InputIDs           []int32   `json:"input_ids"`
	InstructIDs        []int32   `json:"instruct_ids"`
	PrefillSeqLen      int       `json:"prefill_seq_len"`
	Codes              [][]int32 `json:"codes"`
	FirstStepTop10IDs  []int32   `json:"first_step_top10_ids"`
	FirstStepTop10Logs []float32 `json:"first_step_top10_logits"`
}

type goldenCodecCodes struct {
	NumFrames  int       `json:"num_frames"`
	NumSamples int       `json:"num_samples"`
	Codes      [][]int32 `json:"codes"`
}

func readF32File(t *testing.T, path string) []float32 {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	if len(b)%4 != 0 {
		t.Fatalf("%s size %d not multiple of 4", path, len(b))
	}
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4 : (i+1)*4]))
	}
	return out
}

func wavMetrics(got, want []float32) (maxErr, rmse, corr float64) {
	n := min(len(got), len(want))
	if n == 0 {
		return 0, 0, 0
	}
	var sumG, sumW, sumSqG, sumSqW, sumGW, sumDiffSq float64
	for i := 0; i < n; i++ {
		g, w := float64(got[i]), float64(want[i])
		d := math.Abs(g - w)
		if d > maxErr {
			maxErr = d
		}
		sumDiffSq += d * d
		sumG += g
		sumW += w
		sumSqG += g * g
		sumSqW += w * w
		sumGW += g * w
	}
	rmse = math.Sqrt(sumDiffSq / float64(n))
	cov := sumGW - (sumG*sumW)/float64(n)
	vg := sumSqG - (sumG*sumG)/float64(n)
	vw := sumSqW - (sumW*sumW)/float64(n)
	if vg > 0 && vw > 0 {
		corr = cov / math.Sqrt(vg*vw)
	}
	return maxErr, rmse, corr
}

func topKIDs(logits []float32, k int) ([]int32, []float32) {
	type pair struct {
		id int32
		v  float32
	}
	ps := make([]pair, len(logits))
	for i, v := range logits {
		ps[i] = pair{int32(i), v}
	}
	sort.Slice(ps, func(i, j int) bool { return ps[i].v > ps[j].v })
	if k > len(ps) {
		k = len(ps)
	}
	ids := make([]int32, k)
	vals := make([]float32, k)
	for i := 0; i < k; i++ {
		ids[i] = ps[i].id
		vals[i] = ps[i].v
	}
	return ids, vals
}

func TestQwen3TTSGoldenParityCUDA(t *testing.T) {
	modelDir := os.Getenv("EOS_QWEN3TTS_MODEL")
	goldenDir := os.Getenv("EOS_QWEN3TTS_GOLDEN")
	if modelDir == "" || goldenDir == "" {
		t.Skip("set EOS_QWEN3TTS_MODEL and EOS_QWEN3TTS_GOLDEN to run real-checkpoint parity audit")
	}

	var gv goldenVoiceDesign
	b, err := os.ReadFile(filepath.Join(goldenDir, "golden_1b7_voicedesign.json"))
	if err != nil {
		t.Fatalf("read golden json: %v", err)
	}
	if err := json.Unmarshal(b, &gv); err != nil {
		t.Fatalf("unmarshal golden json: %v", err)
	}
	var gc goldenCodecCodes
	gb, err := os.ReadFile(filepath.Join(goldenDir, "golden_codec_codes.json"))
	if err != nil {
		t.Fatalf("read golden codec json: %v", err)
	}
	if err := json.Unmarshal(gb, &gc); err != nil {
		t.Fatalf("unmarshal golden codec json: %v", err)
	}
	wantCodecWav := readF32File(t, filepath.Join(goldenDir, "golden_codec_wav.f32"))
	wantFullWav := readF32File(t, filepath.Join(goldenDir, "golden_1b7_wav.f32"))

	// Test quant mode from env (default bf16/f32 for parity; can pass q8 too).
	quantMode := QuantF32
	if q := os.Getenv("EOS_QWEN3TTS_QUANT"); q != "" {
		qm, err := ParseQuantMode(q)
		if err != nil {
			t.Fatalf("parse quant: %v", err)
		}
		quantMode = qm
	}

	tLoad := time.Now()
	eng, err := LoadEngine(modelDir, quantMode)
	if err != nil {
		t.Fatalf("LoadEngine(%s): %v", quantMode, err)
	}
	loadDur := time.Since(tLoad)
	defer eng.Close()
	t.Logf("LOAD[%s] %.3fs", quantMode, loadDur.Seconds())

	// 1. Tokenizer exact match.
	gotAssist := eng.tokenizer.Encode(BuildAssistantText(gv.Text))
	gotInstruct := eng.tokenizer.Encode(BuildInstructText(gv.Instruct))
	if !slices.Equal(gotAssist, gv.InputIDs) {
		t.Errorf("assistant input_ids mismatch:\n got=%v\nwant=%v", gotAssist, gv.InputIDs)
	} else {
		t.Logf("TOKENIZER assistant input_ids: EXACT MATCH (%d tokens)", len(gotAssist))
	}
	if !slices.Equal(gotInstruct, gv.InstructIDs) {
		t.Errorf("instruct_ids mismatch:\n got=%v\nwant=%v", gotInstruct, gv.InstructIDs)
	} else {
		t.Logf("TOKENIZER instruct_ids: EXACT MATCH (%d tokens)", len(gotInstruct))
	}

	// 2. Enable CUDA (Talker + 1-Graph CodePredictor + Codec12Hz).
	tInit := time.Now()
	if err := eng.EnableCUDA(0); err != nil {
		t.Fatalf("EnableCUDA: %v", err)
	}
	t.Logf("ENABLE_CUDA[%s] %.3fs", quantMode, time.Since(tInit).Seconds())

	// 3. Standalone 12-frame Codec12Hz parity on CUDA.
	flat12 := make([]int32, 0, len(gc.Codes)*16)
	for _, row := range gc.Codes {
		flat12 = append(flat12, row...)
	}
	gotCodecWav, err := eng.codec.Decode(flat12, len(gc.Codes))
	if err != nil {
		t.Fatalf("CUDA Codec12Hz Decode(12): %v", err)
	}
	maxE, rmse, corr := wavMetrics(gotCodecWav, wantCodecWav)
	t.Logf("CODEC12HZ_CUDA (12 frames, %d samples): maxErr=%.6f rmse=%.6f corr=%.6f", len(gotCodecWav), maxE, rmse, corr)
	if corr < 0.99 {
		t.Fatalf("CUDA Codec12Hz correlation too low: %.6f", corr)
	}

	// 4. Full 23-frame Codec12Hz parity on CUDA.
	flatFull := make([]int32, 0, len(gv.Codes)*16)
	for _, row := range gv.Codes {
		flatFull = append(flatFull, row...)
	}
	gotFullWav, err := eng.codec.Decode(flatFull, len(gv.Codes))
	if err != nil {
		t.Fatalf("CUDA Codec12Hz Decode(full): %v", err)
	}
	maxEF, rmseF, corrF := wavMetrics(gotFullWav, wantFullWav)
	t.Logf("CODEC12HZ_CUDA (full %d frames, %d samples): maxErr=%.6f rmse=%.6f corr=%.6f", len(gv.Codes), len(gotFullWav), maxEF, rmseF, corrF)
	if corrF < 0.99 {
		t.Fatalf("CUDA Codec12Hz full correlation too low: %.6f", corrF)
	}

	// 5. Talker prompt length + first-step greedy logits & top10 parity.
	bp, err := BuildPrompt(eng.cfg, &eng.weights.Talker, eng.tokenizer, PromptRequest{
		Text:             gv.Text,
		Language:         gv.Language,
		Instruct:         gv.Instruct,
		NonStreamingMode: gv.NonStreamingMode,
	})
	if err != nil {
		t.Fatalf("BuildPrompt: %v", err)
	}
	totalPrefill := bp.PrefixTokens + bp.SuffixTokens
	t.Logf("PROMPT prefill=%d (prefix=%d suffix=%d) want=%d", totalPrefill, bp.PrefixTokens, bp.SuffixTokens, gv.PrefillSeqLen)
	if totalPrefill != gv.PrefillSeqLen {
		t.Errorf("prefill length mismatch: got %d want %d", totalPrefill, gv.PrefillSeqLen)
	}
	eng.talker.Reset()
	_, _, err = eng.talker.ForwardEmbeddings(bp.PrefixEmbeds, false)
	if err != nil {
		t.Fatalf("Talker prefill prefix: %v", err)
	}
	logits, _, err := eng.talker.ForwardEmbeddings(bp.SuffixEmbeds, true)
	if err != nil {
		t.Fatalf("Talker prefill suffix: %v", err)
	}
	// Apply exact suppress_tokens mask (vocab-1024..vocab-1 except eos) before checking top10.
	tc := &eng.cfg.Talker
	for id := tc.VocabSize - 1024; id < len(logits); id++ {
		if int32(id) != tc.CodecEOSTokenID {
			logits[id] = float32(math.Inf(-1))
		}
	}
	gotIDs, gotVals := topKIDs(logits, 10)
	t.Logf("TALKER[%s] step0 top10 got_ids=%v want_ids=%v", quantMode, gotIDs, gv.FirstStepTop10IDs)
	t.Logf("TALKER[%s] step0 top10 got_log=%v want_log=%v", quantMode, gotVals, gv.FirstStepTop10Logs)
	var maxLogitDiff float64
	for i, id := range gv.FirstStepTop10IDs {
		d := math.Abs(float64(logits[id] - gv.FirstStepTop10Logs[i]))
		if d > maxLogitDiff {
			maxLogitDiff = d
		}
	}
	t.Logf("TALKER[%s] step0 maxTop10LogitDiff=%.4f argmaxMatch=%v", quantMode, maxLogitDiff, gotIDs[0] == gv.FirstStepTop10IDs[0])

	// 6. Full greedy synthesis comparison (24 frames).
	doSample := false
	subDoSample := false
	repPen := 1.0
	_, codes, stats, err := eng.Synthesize(context.Background(), SynthesisRequest{
		Text:             gv.Text,
		Language:         gv.Language,
		Instruct:         gv.Instruct,
		NonStreamingMode: &gv.NonStreamingMode,
		MaxNewTokens:     24,
		DoSample:          &doSample,
		SubtalkerDoSample: &subDoSample,
		RepetitionPenalty: &repPen,
		Seed:             42,
	})
	if err != nil {
		t.Fatalf("Synthesize greedy: %v", err)
	}
	matchFrames := 0
	for i := 0; i < min(stats.Frames, len(gv.Codes)); i++ {
		if codes[i*16] == gv.Codes[i][0] {
			matchFrames++
		}
	}
	t.Logf("GREEDY[%s] frames=%d (want %d) code0_match=%d/%d ttfa=%.1fms rtf=%.3f (%.2fx RT)",
		quantMode, stats.Frames, len(gv.Codes), matchFrames, len(gv.Codes), stats.TTFAMs, stats.RTF, 1.0/max(stats.RTF, 1e-6))
	// Show first 8 code_0 tokens side by side.
	var gotC0, wantC0 []int32
	for i := 0; i < min(8, stats.Frames); i++ {
		gotC0 = append(gotC0, codes[i*16])
	}
	for i := 0; i < min(8, len(gv.Codes)); i++ {
		wantC0 = append(wantC0, gv.Codes[i][0])
	}
	t.Logf("GREEDY[%s] first8 code0 got=%v want=%v", quantMode, gotC0, wantC0)
}
