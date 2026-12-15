package eosruntime

import (
	"math/rand"
	"testing"
)

func BenchmarkMoESelection(b *testing.B) {
	rng := rand.New(rand.NewSource(42))
	random := func(n int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = rng.Float32()*20 - 10
		}
		return x
	}
	logits := random(151936)
	b.Run("LoopedTop64", func(b *testing.B) {
		for b.Loop() {
			extractLoopedTopKFromLogits(logits, 64)
		}
	})
	b.Run("ASTTop8", func(b *testing.B) {
		// Measure selection and adjustment independently of parser execution.
		tok := &HFBPETokenizer{}
		scorer := &mockASTScorerHook{validBonus: 1}
		for b.Loop() {
			applyASTCandidateLookahead(logits, 8, nil, "", tok, nil, scorer)
		}
	})
	b.Run("LoopedRouter", func(b *testing.B) {
		scores, bias := random(256), random(256)
		for b.Loop() {
			biasedTopKRoute(scores, bias, 8, "sigmoid", 1)
		}
	})
	b.Run("RecurrentIndex", func(b *testing.B) {
		const heads, width, block, top, tokens = 4, 128, 4, 512, 65539
		query, keys := random(heads*width), random(tokens/block*width)
		for b.Loop() {
			recurrentMoESelectBlocks(query, keys, heads, width, block, top, tokens)
		}
	})
}
