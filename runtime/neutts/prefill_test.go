package neutts

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"testing"

	eosruntime "m31labs.dev/eos/runtime"
)

func TestNeuTTSPrefillSurvivesReloadAndRepeatedRequests(t *testing.T) {
	const width, vocab = 4, 8
	mat := func(rows, cols int) *eosruntime.LinearWeight {
		weights := make([]float32, rows*cols)
		for i := range weights {
			weights[i] = float32(i%7-3) / 16
		}
		return &eosruntime.LinearWeight{Rows: rows, Cols: cols, Format: eosruntime.WeightFormatF32, F32: weights}
	}
	norm := []float32{1, 1, 1, 1}
	cfg := eosruntime.DecoderConfig{
		ModelType: "qwen2", VocabSize: vocab, HiddenSize: width, IntermediateSize: width,
		NumHiddenLayers: 1, NumAttentionHeads: 1, NumKeyValueHeads: 1, HeadDim: width,
		MaxPositionEmbeddings: 16, TieWordEmbeddings: true,
	}
	layer := eosruntime.DecoderLayerWeights{
		InputLayernorm: norm, PostAttentionLayernorm: norm,
		QProj: mat(width, width), KProj: mat(width, width), VProj: mat(width, width), OProj: mat(width, width),
		GateProj: mat(width, width), UpProj: mat(width, width), DownProj: mat(width, width),
	}
	model, err := eosruntime.NewDecoderModel(cfg, mat(vocab, width), []eosruntime.DecoderLayerWeights{layer}, norm, nil)
	if err != nil {
		t.Fatal(err)
	}
	cues := []Line{{ID: "first", Prompt: []int32{1, 2, 3}}, {ID: "second", Prompt: []int32{1, 2, 4, 5}}}
	air := &Air{model: model, voice: VoicePack{Lines: cues}, maxTokens: 6}
	ctx := context.Background()
	path := filepath.Join(t.TempDir(), "prompts.kv")
	for _, source := range []string{"built", "loaded"} {
		ready, err := air.WithPrefillCache(ctx, path)
		if err != nil {
			t.Fatal(err)
		}
		stats := ready.PrefillCacheStats()
		if stats.Source != source || stats.Entries != len(cues) || stats.Bytes != air.prefillPayloadBytes() {
			t.Fatalf("cache stats = %+v, want %s for both cues", stats, source)
		}
		for _, i := range []int{0, 1, 0} {
			line := cues[i]
			wantCache, want, _, err := air.requestPrefill(line, 6)
			if err != nil {
				t.Fatal(err)
			}
			gotCache, got, hit, err := ready.requestPrefill(line, 6)
			if err != nil || !hit || !slices.Equal(want, got) || gotCache.SeqLen(0) != len(line.Prompt) {
				t.Fatalf("%s prompt %s: cached=%v, err=%v", source, line.ID, hit, err)
			}
			wantNext, err := model.DecodeStep(6, wantCache)
			wantCache.Close()
			if err != nil {
				t.Fatal(err)
			}
			gotNext, err := model.DecodeStep(6, gotCache)
			if err != nil || !slices.Equal(wantNext, gotNext) {
				t.Fatalf("%s prompt %s: different next-token logits, %v", source, line.ID, err)
			}
		}
	}
	differentModel := *air
	differentModel.prefillIdentity[0]++
	if _, err := differentModel.WithPrefillCache(ctx, path); err == nil {
		t.Fatal("accepted cache with a different identity")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	raw[len(air.prefillHeader())] ^= 1
	if err := os.WriteFile(path, raw, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := air.WithPrefillCache(ctx, path); err == nil {
		t.Fatal("accepted cache with a corrupt payload")
	}
}
