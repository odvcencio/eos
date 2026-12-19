package eosruntime

import (
	"os"
	"slices"
	"strings"
)

// Tokenization precedes admission to the shared decode slot. Publish one
// immutable entry per slot and hand each request its own writable tokens.
type recurrentMoEEncodedArchive struct {
	tokenizer *HFBPETokenizer
	prefix    string
	ids       []int32
}

func (s *recurrentMoELMSlot) encodePrompt(prompt string) ([]int32, int) {
	t := s.model.Tokenizer
	// Short semantic archives can still span several prefill blocks. Only
	// split them when serving opts into checkpointing the archive boundary.
	minCut := 64 << 10
	if m := s.model.Decoder; m != nil && m.evidence != nil && m.evidence.Version == 2 &&
		os.Getenv("EOS_RECURRENT_MOE_ARCHIVE_CUT") == "1" {
		minCut = 4 << 10
	}
	if s.shared == nil || len(prompt) < minCut {
		return t.Encode(prompt), 0
	}
	_, _, cut := semanticParts(prompt)
	if cut < minCut || cut > 8<<20 || cut == len(prompt) || prompt[cut] == '\r' || prompt[cut] == '\n' {
		return t.Encode(prompt), 0
	}
	// The blank line ends a complete byte-level newline piece. A special
	// token that straddles it, trims whitespace or looks at its neighbors
	// could still change segmentation, so decline those tokenizers.
	for _, a := range t.addedTokens {
		if a.LStrip || a.RStrip || a.SingleWord || strings.Contains(a.Content, "\n") {
			return t.Encode(prompt), 0
		}
	}
	prefix := prompt[:cut]
	tail := t.Encode(prompt[cut:])
	boundary := func(tokens int) int {
		// Preserve the established partition for large archives. For the
		// new short-archive path, splitting a quantized prefill block can
		// change reductions and the answer, even on the first request.
		if cut >= 64<<10 {
			return tokens
		}
		m := s.model.Decoder
		block := max(1, m.prefillBlockSize)
		align := max(1, m.cfg.IndexerBlock)
		// The checkpoint must be a whole number of both kinds of block.
		for n := tokens / block * block; n > 0; n -= block {
			if n%align == 0 {
				return n
			}
		}
		return 0
	}
	if saved := s.encoded.Load(); saved != nil && saved.tokenizer == t && saved.prefix == prefix {
		return slices.Concat(saved.ids, tail), boundary(len(saved.ids))
	}
	ids := t.Encode(prefix)
	if len(ids) > 0 && len(ids)+len(tail) < s.model.MaxContext && !s.closed.Load() {
		s.encoded.Store(&recurrentMoEEncodedArchive{tokenizer: t, prefix: strings.Clone(prefix), ids: ids})
		return slices.Concat(ids, tail), boundary(len(ids))
	}
	return slices.Concat(ids, tail), 0
}
