package neutts

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	eosruntime "m31labs.dev/eos/runtime"
)

func TestEspeakPhonemizePreservesPunctuation(t *testing.T) {
	if _, err := exec.LookPath("espeak-ng"); err != nil {
		t.Skip("espeak-ng not installed")
	}
	ctx := context.Background()
	cases := []struct {
		in   string
		want string
	}{
		{"Touchdown!", "tˈʌtʃdaʊn!"},
		{"The kick is up... and it is good!", "ðə kˈɪk ɪz ˈʌp... ænd ɪɾ ɪz ɡˈʊd!"},
		{"First down! Move the chains!", "fˈɜːst dˈaʊn! mˈuːv ðə tʃˈeɪnz!"},
		{"3.14", "θɹˈiː pɔɪnt wˈʌn fˈoːɹ"},
		{"   ", ""},
	}
	for _, tc := range cases {
		got, err := EspeakPhonemize(ctx, tc.in)
		if err != nil {
			t.Fatalf("EspeakPhonemize(%q): %v", tc.in, err)
		}
		if got != tc.want {
			t.Fatalf("EspeakPhonemize(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestOpenTextPromptAssemblyMatchesVoiceDave(t *testing.T) {
	if _, err := exec.LookPath("espeak-ng"); err != nil {
		t.Skip("espeak-ng not installed")
	}
	root := filepath.Join("..", "..", "runs", "neutts-air-if2112")
	tokPath := filepath.Join(root, "air", "tokenizer.json")
	voicePath := filepath.Join(root, "voice-dave.json")
	if _, err := os.Stat(tokPath); err != nil {
		t.Skip("local NeuTTS Air tokenizer not present")
	}
	if _, err := os.Stat(voicePath); err != nil {
		t.Skip("local voice-dave.json not present")
	}
	tok, err := eosruntime.LoadHFBPETokenizerFromFile(tokPath)
	if err != nil {
		t.Fatalf("LoadHFBPETokenizerFromFile: %v", err)
	}
	raw, err := os.ReadFile(voicePath)
	if err != nil {
		t.Fatal(err)
	}
	var pack VoicePack
	if err := json.Unmarshal(raw, &pack); err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	t0 := time.Now()
	tmpl, err := buildOpenTextTemplate(ctx, tok, pack.ReferenceCodes, pack.Reference, EspeakPhonemize)
	if err != nil {
		t.Fatalf("buildOpenTextTemplate: %v", err)
	}
	tmplDur := time.Since(t0)

	// Verify structural match against every compiled line in voice-dave.json
	// (prefix, text-prompt wrapper, middle chat tokens, and trailing speech reference codes).
	exactMatches := 0
	t1 := time.Now()
	for _, line := range pack.Lines {
		phones, err := EspeakPhonemize(ctx, line.Text)
		if err != nil {
			t.Fatalf("EspeakPhonemize(%q): %v", line.ID, err)
		}
		got, err := tmpl.assemblePrompt(tok, phones)
		if err != nil {
			t.Fatalf("assemblePrompt(%q): %v", line.ID, err)
		}
		if !slices.Equal(got[:len(tmpl.prefix)], line.Prompt[:len(tmpl.prefix)]) {
			t.Fatalf("%s: prefix mismatch: got %v, want %v", line.ID, got[:len(tmpl.prefix)], line.Prompt[:len(tmpl.prefix)])
		}
		tailLen := len(tmpl.middle) + len(tmpl.speechPrompt)
		if !slices.Equal(got[len(got)-tailLen:], line.Prompt[len(line.Prompt)-tailLen:]) {
			t.Fatalf("%s: suffix (middle+speech) mismatch", line.ID)
		}
		if !slices.Equal(got, line.Prompt) {
			t.Fatalf("%s: prompt token mismatch (len got=%d want=%d)", line.ID, len(got), len(line.Prompt))
		}
		exactMatches++
	}
	t.Logf("Checked %d cues against voice-dave.json: exact_token_matches=%d/%d (template=%v, 22_cues=%v)",
		len(pack.Lines), exactMatches, len(pack.Lines), tmplDur, time.Since(t1))
}

func TestOpenTextGatingAndRowSliceParity(t *testing.T) {
	// Build a tiny synthetic Qwen2 tokenizer & decoder model to verify:
	// 1) Open-text is disabled by default (ErrUnknownLine on unknown text)
	// 2) WithOpenText(true) enables arbitrary text while keeping known lines intact
	// 3) SetLogitRowRange + DecodeStepInto + sampleSpeechTokenOffset match full-vocab decoding.
	const (
		width = 16
		vocab = 48
	)
	vocabMap := map[string]int32{
		"user": 0, ":": 1, " ": 2, "Convert": 3, "the": 4, "text": 5, "to": 6, "speech": 7,
		"\n": 8, "assistant": 9, "hello": 10, "world": 11, "ref": 12, "open": 13,
	}
	// Make sure all single ASCII bytes needed are present
	nextID := int32(14)
	for _, s := range []string{
		"u", "s", "e", "r", "C", "o", "n", "v", "t", "h", "x", "p", "c", "a", "i",
		"l", "w", "d", "f", "g", "!", ".", ",", "Ġ", "Ċ",
	} {
		if _, exists := vocabMap[s]; !exists {
			vocabMap[s] = nextID
			nextID++
		}
	}
	type addedTok struct {
		ID      int32  `json:"id"`
		Content string `json:"content"`
		Special bool   `json:"special"`
	}
	added := []addedTok{
		{ID: 39, Content: "<|TEXT_REPLACE|>", Special: true},
		{ID: 40, Content: "<|SPEECH_REPLACE|>", Special: true},
		{ID: 41, Content: "<|TEXT_PROMPT_START|>", Special: true},
		{ID: 42, Content: "<|TEXT_PROMPT_END|>", Special: true},
		{ID: 43, Content: "<|SPEECH_GENERATION_START|>", Special: true},
		{ID: 44, Content: "<|SPEECH_GENERATION_END|>", Special: true},
		{ID: 45, Content: "<|speech_0|>", Special: true},
		{ID: 46, Content: "<|speech_1|>", Special: true},
		{ID: 47, Content: "<|speech_2|>", Special: true},
	}
	tokJSON, err := json.Marshal(map[string]any{
		"version":      "1.0",
		"added_tokens": added,
		"model": map[string]any{
			"type":   "BPE",
			"vocab":  vocabMap,
			"merges": []string{},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	tok, err := eosruntime.LoadHFBPETokenizerFromBytes(tokJSON)
	if err != nil {
		t.Fatalf("LoadHFBPETokenizerFromBytes: %v", err)
	}

	mat := func(rows, cols int, format eosruntime.WeightQuantFormat) *eosruntime.LinearWeight {
		weights := make([]float32, rows*cols)
		for i := range weights {
			weights[i] = float32((i*17+5)%19-9) / 32
		}
		w, err := eosruntime.QuantizeLinearWeight(rows, cols, weights, format, 16)
		if err != nil {
			t.Fatal(err)
		}
		return w
	}
	norm := make([]float32, width)
	for i := range norm {
		norm[i] = 1
	}
	cfg := eosruntime.DecoderConfig{
		ModelType: "qwen2", VocabSize: vocab, HiddenSize: width, IntermediateSize: width,
		NumHiddenLayers: 1, NumAttentionHeads: 2, NumKeyValueHeads: 2, HeadDim: width / 2,
		MaxPositionEmbeddings: 128, TieWordEmbeddings: true,
	}
	layer := eosruntime.DecoderLayerWeights{
		InputLayernorm: norm, PostAttentionLayernorm: norm,
		QProj:    mat(width, width, eosruntime.WeightFormatQ8),
		KProj:    mat(width, width, eosruntime.WeightFormatQ8),
		VProj:    mat(width, width, eosruntime.WeightFormatQ8),
		OProj:    mat(width, width, eosruntime.WeightFormatQ8),
		GateProj: mat(width, width, eosruntime.WeightFormatQ8),
		UpProj:   mat(width, width, eosruntime.WeightFormatQ8),
		DownProj: mat(width, width, eosruntime.WeightFormatQ8),
	}
	model, err := eosruntime.NewDecoderModel(cfg, mat(vocab, width, eosruntime.WeightFormatQ8), []eosruntime.DecoderLayerWeights{layer}, norm, nil)
	if err != nil {
		t.Fatal(err)
	}

	// Verify SetLogitRowRange + DecodeStepInto exact parity vs full vocab.
	cFull, err := model.NewKVCache(eosruntime.KVCacheModeDense, 0, 16)
	if err != nil {
		t.Fatal(err)
	}
	defer cFull.Close()
	fullLogits, err := model.Prefill([]int32{1, 2, 3}, cFull)
	if err != nil {
		t.Fatal(err)
	}
	fullNext, err := model.DecodeStep(45, cFull)
	if err != nil {
		t.Fatal(err)
	}

	if err := model.SetLogitRowRange(44, 4); err != nil {
		t.Fatalf("SetLogitRowRange: %v", err)
	}
	cSlice, err := model.NewKVCache(eosruntime.KVCacheModeDense, 0, 16)
	if err != nil {
		t.Fatal(err)
	}
	defer cSlice.Close()
	sliceLogits, err := model.Prefill([]int32{1, 2, 3}, cSlice)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(sliceLogits, fullLogits[44:48]) {
		t.Fatalf("sliced Prefill logits = %v, want %v", sliceLogits, fullLogits[44:48])
	}
	reuse := make([]float32, 0, 8)
	sliceNext, err := model.DecodeStepInto(45, cSlice, reuse)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(sliceNext, fullNext[44:48]) {
		t.Fatalf("sliced DecodeStepInto logits = %v, want %v", sliceNext, fullNext[44:48])
	}
	if cap(sliceNext) != 8 {
		t.Fatalf("DecodeStepInto did not reuse caller buffer: cap=%d, want 8", cap(sliceNext))
	}
	// Reset to full vocab for Air test
	if err := model.SetLogitRowRange(0, 0); err != nil {
		t.Fatal(err)
	}

	// Verify Air open-text gating & compilation with a deterministic mock G2P.
	air := &Air{
		model:     model,
		tokenizer: tok,
		codec:     &identityCodec{},
		voice: VoicePack{
			Version:        1,
			Voice:          "test",
			Reference:      "ref",
			ReferenceCodes: []uint16{0, 1},
			Lines:          []Line{{ID: "known", Text: "hello", Prompt: []int32{41, 10, 42, 43, 45, 46}}},
		},
		lines:     map[string]Line{"known": {ID: "known", Text: "hello", Prompt: []int32{41, 10, 42, 43, 45, 46}}},
		speech:    map[int32]uint16{45: 0, 46: 1, 47: 2},
		end:       44,
		maxTokens: 8,
		admission: make(chan struct{}, 1),
		g2p: func(_ context.Context, text string) (string, error) {
			return strings.TrimSpace(text), nil
		},
	}

	if air.HasLine("open world!") {
		t.Fatal("open-text should be disabled by default")
	}
	if _, err := air.Stream(context.Background(), "open world!", func([]float32) error { return nil }); !errors.Is(err, ErrUnknownLine) {
		t.Fatalf("expected ErrUnknownLine when open-text is off, got %v", err)
	}

	t.Run("script replaces cues without opening the server", func(t *testing.T) {
		ctx := context.Background()
		script := Script{Pronunciations: map[string]string{"name": "world"}, Lines: []ScriptLine{{ID: "play", Text: "hello", Delivery: "open {name}!"}}}
		directed, err := air.WithScript(ctx, script)
		if err != nil {
			t.Fatal(err)
		}
		if directed.OpenTextEnabled() || directed.HasLine("known") || !directed.HasLine("play") || !directed.HasLine("hello") || directed.HasLine("open world!") || air.HasLine("play") {
			t.Fatal("script leaked or changed lookup policy")
		}
		expected, err := directed.compileOpenTextLine(ctx, "open world!")
		if err != nil || !slices.Equal(directed.lines["play"].Prompt, expected.Prompt) {
			t.Fatalf("wrong delivery %v", err)
		}
		script.Pronunciations["name"] = "hello"
		changed, err := air.WithScript(ctx, script)
		if err != nil || changed.prefillIdentity == directed.prefillIdentity {
			t.Fatalf("stale cache: %v", err)
		}
		script.Lines = append(script.Lines, ScriptLine{ID: "hello", Text: "world"})
		if _, err := air.WithScript(ctx, script); err == nil {
			t.Fatal("ambiguous lookup")
		}
	})
	t.Run("pickup uses only the last delivery and keeps the standalone prompt", func(t *testing.T) {
		ctx := context.Background()
		script := Script{Lines: []ScriptLine{
			{ID: "start", Text: "hello"},
			{ID: "next", Text: "world", Delivery: "open!", Pickup: true},
			{ID: "end", Text: "hello world!", Pickup: true, Short: true},
		}}
		directed, err := air.WithScript(ctx, script)
		if err != nil {
			t.Fatal(err)
		}
		line := directed.lines["end"]
		expected := *directed.openTemplate
		expected.refPhones = "open!"
		expected.speechPrompt = nil
		want, err := expected.assemblePrompt(tok, "hello world!")
		if err != nil || !slices.Equal(line.pickupPrompt, want) || !line.short {
			t.Fatalf("bad pickup: %+v, %v", line, err)
		}
		plain, err := directed.compileOpenTextLine(ctx, "hello world!")
		if err != nil || !slices.Equal(line.Prompt, plain.Prompt) {
			t.Fatal("fallback lost the speaker prompt")
		}
		if _, err := directed.Stream(ctx, "end", func([]float32) error { return nil }); err == nil {
			t.Fatal("pickup accepted outside ordered render")
		}
		script.Lines[0].Pickup = true
		if _, err := air.WithScript(ctx, script); err == nil {
			t.Fatal("first cue accepted as pickup")
		}
	})
	t.Run("shared carrier phrases compile once", func(t *testing.T) {
		counted := *air
		calls := 0
		counted.g2p = func(_ context.Context, text string) (string, error) { calls++; return strings.TrimSpace(text), nil }
		script := Script{Pronunciations: map[string]string{"one": "world", "two": "hello"}, Lines: []ScriptLine{
			{ID: "one", Text: "hello", Delivery: "open {one}!"}, {ID: "two", Text: "world", Delivery: "open {two}!"}}}
		if _, err := counted.WithScript(context.Background(), script); err != nil {
			t.Fatal(err)
		}
		if calls != 2 {
			t.Fatalf("got %d phonemizer calls, want reference and one phrase", calls)
		}
	})
	openAir, err := air.WithOpenText(true)
	if err != nil {
		t.Fatalf("WithOpenText(true): %v", err)
	}
	if !openAir.HasLine("open world!") || !openAir.HasLine("known") || openAir.HasLine("   ") {
		t.Fatalf("unexpected HasLine results with open-text enabled")
	}
	line, err := openAir.compileOpenTextLine(context.Background(), "open world!")
	if err != nil {
		t.Fatalf("compileOpenTextLine: %v", err)
	}
	if line.Prompt[len(line.Prompt)-3] != 43 || line.Prompt[len(line.Prompt)-2] != 45 || line.Prompt[len(line.Prompt)-1] != 46 {
		t.Fatalf("open-text prompt missing speech start + reference codes: %v", line.Prompt)
	}
}

func TestScriptDialect(t *testing.T) {
	ctx := context.Background()
	if _, err := (&Air{}).WithScript(ctx, Script{Dialect: "unknown", Lines: []ScriptLine{{ID: "one", Text: "one"}}}); err == nil || !strings.Contains(err.Error(), "dialect") {
		t.Fatalf("bad dialect: %v", err)
	}
	if _, err := exec.LookPath("espeak-ng"); err != nil {
		t.Skip("requires espeak-ng")
	}
	const words = "Fourth quarter, last chance!"
	us, err := EspeakPhonemize(ctx, words)
	if err != nil {
		t.Fatal(err)
	}
	gb, err := phonemizeDialect(ctx, words, "en-gb")
	if err != nil || gb == us || !strings.Contains(gb, ",") || !strings.HasSuffix(gb, "!") {
		t.Fatalf("US %q British %q err %v", us, gb, err)
	}
}
