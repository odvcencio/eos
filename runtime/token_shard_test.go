package eosruntime

import (
	"compress/gzip"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestTokenShard_PermSeqBijection(t *testing.T) {
	for _, n := range []int64{1, 2, 7, 16, 17, 100, 1023} {
		seen := make([]bool, n)
		for i := int64(0); i < n; i++ {
			got := permSeq(i, n, 42)
			if got < 0 || got >= n {
				t.Fatalf("permSeq(%d, %d) out of bounds: %d", i, n, got)
			}
			if seen[got] {
				t.Fatalf("permSeq(%d, %d) duplicate output %d", i, n, got)
			}
			seen[got] = true
		}
	}

	// Epochs 0 and 1 should cover all sequences in distinct permutations when n > 2.
	diff := 0
	for i := int64(0); i < 17; i++ {
		a := permSeq(i, 17, 42)
		b := permSeq(17+i, 17, 42)
		if a != b {
			diff++
		}
	}
	if diff == 0 {
		t.Fatalf("expected epoch 1 permutation to differ from epoch 0")
	}
}

func TestTokenShard_RoundTripCausalAndMaskedTargets(t *testing.T) {
	dir := t.TempDir()
	eosID := int32(2)
	padID := int32(3)

	// 1. Causal pretrain shard (!HasTargets): 4B/tok, EOS token predicts -100 target.
	causalDir := filepath.Join(dir, "causal")
	w, err := NewTokenShardWriter(causalDir, 100, TokenShardHeader{
		VocabSize:  64,
		EOSTokenID: eosID,
		PADTokenID: padID,
		HasTargets: false,
	})
	if err != nil {
		t.Fatalf("NewTokenShardWriter causal: %v", err)
	}
	if err := w.AppendDoc([]int32{10, 11, 12, eosID}, -1); err != nil {
		t.Fatalf("AppendDoc 1: %v", err)
	}
	if err := w.AppendDoc([]int32{20, 21, 22, eosID}, -1); err != nil {
		t.Fatalf("AppendDoc 2: %v", err)
	}
	if err := w.Close(); err != nil {
		t.Fatalf("Close causal: %v", err)
	}
	if !IsTokenShardCorpus([]string{causalDir}) {
		t.Fatalf("expected IsTokenShardCorpus(%q) == true", causalDir)
	}

	ds, err := OpenTokenShardDataset([]string{causalDir}, 8, 42)
	if err != nil {
		t.Fatalf("OpenTokenShardDataset causal: %v", err)
	}
	defer ds.Close()
	if ds.VocabSize() != 64 || ds.TotalTokens() != 8 || ds.TotalSequences() != 1 {
		t.Fatalf("unexpected dataset metadata: vocab=%d toks=%d seqs=%d", ds.VocabSize(), ds.TotalTokens(), ds.TotalSequences())
	}
	toks, tgts, nextCur, err := ds.ReadBatch(0, 1)
	if err != nil {
		t.Fatalf("ReadBatch causal: %v", err)
	}
	if nextCur != 1 {
		t.Fatalf("nextCur=%d, want 1", nextCur)
	}
	wantTok := []int32{10, 11, 12, eosID, 20, 21, 22, eosID}
	wantTgt := []int32{11, 12, eosID, -100, 21, 22, eosID, -100}
	for i := range wantTok {
		if toks[i] != wantTok[i] || tgts[i] != wantTgt[i] {
			t.Fatalf("pos %d: got (%d,%d), want (%d,%d)", i, toks[i], tgts[i], wantTok[i], wantTgt[i])
		}
	}

	// 2. Masked-prompt SFT shard (HasTargets=true): prompt positions <= boundary have target=-100.
	sftDir := filepath.Join(dir, "sft")
	wsft, err := NewTokenShardWriter(sftDir, 100, TokenShardHeader{
		VocabSize:  64,
		EOSTokenID: eosID,
		PADTokenID: padID,
		HasTargets: true,
	})
	if err != nil {
		t.Fatalf("NewTokenShardWriter sft: %v", err)
	}
	if err := wsft.AppendDoc([]int32{5, 6, 7, 8, 9, eosID}, 2); err != nil {
		t.Fatalf("AppendDoc sft: %v", err)
	}
	if err := wsft.Close(); err != nil {
		t.Fatalf("Close sft: %v", err)
	}
	dsSFT, err := OpenTokenShardDataset([]string{sftDir}, 8, 42)
	if err != nil {
		t.Fatalf("OpenTokenShardDataset sft: %v", err)
	}
	defer dsSFT.Close()
	sTok, sTgt, _, err := dsSFT.ReadBatch(0, 1)
	if err != nil {
		t.Fatalf("ReadBatch sft: %v", err)
	}
	wantSTok := []int32{5, 6, 7, 8, 9, eosID, padID, padID}
	wantSTgt := []int32{-100, -100, 8, 9, eosID, -100, -100, -100}
	for i := range wantSTok {
		if sTok[i] != wantSTok[i] || sTgt[i] != wantSTgt[i] {
			t.Fatalf("sft pos %d: got (%d,%d), want (%d,%d)", i, sTok[i], sTgt[i], wantSTok[i], wantSTgt[i])
		}
	}
}

func TestTokenizeCorpus_JSONLAndGzipMultiShard(t *testing.T) {
	dir := t.TempDir()
	tokPath := filepath.Join(dir, "tokenizer.json")
	rawCorpus := filepath.Join(dir, "part1.jsonl")
	gzCorpus := filepath.Join(dir, "part2.jsonl.gz")

	lines1 := []string{
		`{"text":"package main\nfunc add(a, b int) int { return a + b }\n"}`,
		`{"text":"func sub(a, b int) int { return a - b }\n"}`,
		`{"text":"func mul(a, b int) int { return a * b }\n"}`,
	}
	if err := os.WriteFile(rawCorpus, []byte(strings.Join(lines1, "\n")+"\n"), 0o644); err != nil {
		t.Fatalf("write raw jsonl: %v", err)
	}

	gzf, err := os.Create(gzCorpus)
	if err != nil {
		t.Fatalf("create gz: %v", err)
	}
	gw := gzip.NewWriter(gzf)
	lines2 := []string{
		`{"repo_ctx":"// math","fim_prefix":"func div(a, b int) int {\n","fim_suffix":"\n}","fim_middle":"\treturn a / b"}`,
		`{"text":"def greet(name: str) -> str:\n    return f'hello {name}'\n"}`,
		`{"text":"pub fn inc(v: i32) -> i32 { v + 1 }"}`,
	}
	if _, err := gw.Write([]byte(strings.Join(lines2, "\n") + "\n")); err != nil {
		t.Fatalf("write gz: %v", err)
	}
	if err := gw.Close(); err != nil {
		t.Fatalf("close gw: %v", err)
	}
	_ = gzf.Close()

	tokJSON, _, err := TrainByteBPETokenizer(ByteBPETrainConfig{
		CorpusPaths:   []string{rawCorpus},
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

	shardDir := filepath.Join(dir, "shards")
	rep, err := TokenizeCorpusToShards(TokenizeCorpusConfig{
		CorpusPaths:       []string{rawCorpus, gzCorpus},
		TokenizerPath:     tokPath,
		OutDir:            shardDir,
		MaxTokensPerShard: 40, // force multiple shards
		MaskPrompt:        false,
		Workers:           2,
		Seed:              99,
	})
	if err != nil {
		t.Fatalf("TokenizeCorpusToShards: %v", err)
	}
	if rep.ShardsWritten < 2 {
		t.Fatalf("expected >= 2 shards from rollover, got %d", rep.ShardsWritten)
	}
	if rep.TotalDocs != 6 || rep.TotalTokens <= 40 {
		t.Fatalf("unexpected tokenize report: %+v", rep)
	}
	if IsTokenShardCorpus([]string{rawCorpus}) {
		t.Fatalf("expected raw jsonl not to be treated as token shard corpus")
	}
	if !IsTokenShardCorpus([]string{shardDir}) {
		t.Fatalf("expected %q to be detected as token shard corpus", shardDir)
	}

	ds, err := OpenTokenShardDataset([]string{shardDir}, 16, 99)
	if err != nil {
		t.Fatalf("OpenTokenShardDataset: %v", err)
	}
	defer ds.Close()
	if ds.ShardCount() != rep.ShardsWritten {
		t.Fatalf("ds.ShardCount()=%d, want %d", ds.ShardCount(), rep.ShardsWritten)
	}
	bTok, bTgt, nextCur, err := ds.ReadBatch(0, 3)
	if err != nil {
		t.Fatalf("ReadBatch: %v", err)
	}
	if len(bTok) != 48 || len(bTgt) != 48 || nextCur != 3 {
		t.Fatalf("unexpected batch shape: %d/%d cur=%d", len(bTok), len(bTgt), nextCur)
	}
}

func TestLMCheckpointState_RoundTrip(t *testing.T) {
	dir := t.TempDir()
	ckpt := filepath.Join(dir, "step.ckpt")
	want := lmTrainCheckpointState{
		GlobalStep:      125,
		Cursor:          4096,
		TokensProcessed: 1048576,
		TotalSteps:      1000,
		SeqLen:          1024,
		BatchSize:       4,
		GradAccumSteps:  2,
		Seed:            42,
		ShardDataset:    true,
	}
	if err := writeLMCheckpointState(ckpt, want); err != nil {
		t.Fatalf("writeLMCheckpointState: %v", err)
	}
	got, ok, err := readLMCheckpointState(ckpt)
	if err != nil || !ok {
		t.Fatalf("readLMCheckpointState: ok=%v err=%v", ok, err)
	}
	if got.GlobalStep != want.GlobalStep || got.Cursor != want.Cursor || got.TokensProcessed != want.TokensProcessed ||
		got.TotalSteps != want.TotalSteps || !got.ShardDataset {
		t.Fatalf("checkpoint state mismatch: got %+v want %+v", got, want)
	}
}
