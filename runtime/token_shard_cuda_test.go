//go:build cgo && linux

package eosruntime

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRunNativeLMTraining_TokenShardsAndResumeSchedule_CUDA(t *testing.T) {
	dir := t.TempDir()
	corpusPath := filepath.Join(dir, "corpus.jsonl")
	lines := []string{
		`{"text":"package main\nfunc add(a, b int) int { return a + b }\n"}`,
		`{"text":"func sub(a, b int) int { return a - b }\n"}`,
		`{"text":"func mul(a, b int) int { return a * b }\n"}`,
		`{"text":"func div(a, b int) int { return a / b }\n"}`,
	}
	if err := os.WriteFile(corpusPath, []byte(strings.Join(lines, "\n")+"\n"), 0o644); err != nil {
		t.Fatalf("write corpus: %v", err)
	}

	tokPath := filepath.Join(dir, "tokenizer.json")
	tokJSON, _, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		CorpusPaths:   []string{corpusPath},
		VocabSize:     320,
		MinFreq:       1,
		SpecialTokens: DefaultCodeSpecialTokens(),
		Workers:       2,
	})
	if err != nil {
		t.Fatalf("TrainByteBPETokenizer: %v", err)
	}
	if err := os.WriteFile(tokPath, tokJSON, 0o644); err != nil {
		t.Fatalf("write tokenizer: %v", err)
	}

	shardDir := filepath.Join(dir, "etok_shards")
	if _, err := TokenizeCorpusToShards(TokenizeCorpusConfig{
		CorpusPaths:       []string{corpusPath},
		TokenizerPath:     tokPath,
		OutDir:            shardDir,
		MaxTokensPerShard: 40,
		Workers:           2,
		Seed:              42,
	}); err != nil {
		t.Fatalf("TokenizeCorpusToShards: %v", err)
	}

	ckptPath := filepath.Join(dir, "session.ckpt")
	out1 := filepath.Join(dir, "s1.mll")
	rep1, err := RunNativeLMTraining(NativeLMTrainConfig{
		CorpusPaths:       []string{shardDir},
		TokenizerPath:     tokPath,
		OutPath:           out1,
		WeightFormat:      WeightFormatQ8,
		GroupSize:         16,
		Steps:             2,
		TotalSteps:        4,
		BatchSize:         2,
		SeqLen:            16,
		ModelDim:          64,
		FFNDim:            128,
		NumLayers:         2,
		NumQHeads:         4,
		NumKVHeads:        2,
		LearningRate:      1e-3,
		TieEmbeddings:     true,
		CheckpointOut:     ckptPath,
		Seed:              42,
	})
	if err != nil {
		t.Fatalf("RunNativeLMTraining shard session 1: %v", err)
	}
	if rep1.GlobalStep != 2 || rep1.Steps != 2 || rep1.ResumeCursor != 4 {
		t.Fatalf("unexpected session 1 report: %+v", rep1)
	}

	out2 := filepath.Join(dir, "s2.mll")
	rep2, err := RunNativeLMTraining(NativeLMTrainConfig{
		CorpusPaths:    []string{shardDir},
		TokenizerPath:  tokPath,
		OutPath:        out2,
		WeightFormat:   WeightFormatQ4,
		GroupSize:      16,
		Steps:          4,
		TotalSteps:     4,
		BatchSize:      2,
		SeqLen:         16,
		ModelDim:       64,
		FFNDim:         128,
		NumLayers:      2,
		NumQHeads:      4,
		NumKVHeads:     2,
		LearningRate:   1e-3,
		TieEmbeddings:  true,
		ResumePath:     ckptPath,
		ResumeSchedule: true,
		CheckpointOut:  ckptPath,
		Seed:           42,
	})
	if err != nil {
		t.Fatalf("RunNativeLMTraining shard session 2 resume: %v", err)
	}
	if rep2.GlobalStep != 4 || rep2.Steps != 2 || rep2.ResumeCursor != 8 {
		t.Fatalf("unexpected session 2 resume report: %+v", rep2)
	}
}
