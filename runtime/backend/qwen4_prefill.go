package backend

import (
	"fmt"
	"strings"
)

// Qwen4KVFormat selects GPU KV cache element encoding for resident attention.
type Qwen4KVFormat string

const (
	Qwen4KVFP32 Qwen4KVFormat = "fp32"
	Qwen4KVFP16 Qwen4KVFormat = "fp16"
	// Qwen4KVQ8 stores 256-dim KV heads as 256 int8 values + 4 FP16 group-64 scales (264 B/head).
	Qwen4KVQ8 Qwen4KVFormat = "q8"
	// Qwen4KVQ4 stores 256-dim KV heads as 128 packed uint4 bytes + 4 FP16 (min, scale) pairs (144 B/head).
	Qwen4KVQ4 Qwen4KVFormat = "q4"
)

func ParseQwen4KVFormat(raw string) (Qwen4KVFormat, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", "fp32", "f32":
		return Qwen4KVFP32, nil
	case "fp16", "f16":
		return Qwen4KVFP16, nil
	case "q8", "int8", "q8_0":
		return Qwen4KVQ8, nil
	case "q4", "int4", "q4_0":
		return Qwen4KVQ4, nil
	default:
		return "", fmt.Errorf("unsupported Qwen4 KV format %q (valid: fp32, fp16, q8, q4)", raw)
	}
}

// HeadBytes returns the exact byte stride for one KV head of width elements.
func (f Qwen4KVFormat) HeadBytes(width int) int {
	groups := max(1, (width+63)/64)
	switch f {
	case Qwen4KVFP16:
		return width * 2
	case Qwen4KVQ8:
		// [width int8] + [groups * fp16 scale], 8-byte aligned for width=256 (256+8=264 B)
		return width + groups*2
	case Qwen4KVQ4:
		// [width/2 packed nibbles] + [groups * 2*fp16 (min, scale)], 16-byte aligned for width=256 (128+16=144 B)
		return width/2 + groups*4
	default:
		return width * 4
	}
}

// ResidualMixWeights describes one of a layer's hyper-connection mixers.
type ResidualMixWeights struct {
	Down, Up        Q4Projection
	Norm, Injection []float32
	Streams         int
	Epsilon         float32
}

type ResidualMixExecutor interface {
	LoadResidualMix(layer int, mlp bool, weights ResidualMixWeights) error
	ForwardResidualMix(layer int, mlp bool, mixed, injection, streams []float32) error
}

// IndexedAttentionWeights describes the device part of the Qwen4 attention
// layer. Optional Index* fields supply Qwen4's trained block-sparse indexer
// weights so GPU backends can attend O(1) Top-K blocks up to 1M tokens.
type IndexedAttentionWeights struct {
	Q, K, V, Output                   Q4Projection
	QueryNorm, KeyNorm                []float32
	Heads, KVHeads, Width, RotaryHalf int
	MaxVisible                        int
	Epsilon                           float32
	IndexQK                           []float32
	IndexQueryNorm, IndexKeyNorm      []float32
	IndexHeads, IndexWidth            int
	IndexBlock, IndexBudget           int
	RotaryInvFreq                     []float64
}

type IndexedAttentionExecutor interface {
	LoadIndexedAttention(layer int, weights IndexedAttentionWeights) error
	// Keys and values contain the old cache followed by space for the new rows.
	// Equal adjacent offsets select all causal positions for that query.
	ForwardIndexedAttention(layer int, dst, input, keys, values, rotary []float32, offsets, positions []int32) error
}

// Qwen4SparseIndexerExecutor is implemented by GPU backends that natively
// execute Qwen4's learned block-sparse indexer (Top-512 blocks of 4 tokens) on
// device, unlocking O(1)-compute attention up to cfg.MaxPositions (1,048,576).
type Qwen4SparseIndexerExecutor interface {
	SupportsSparseIndexer() bool
}

// Qwen4KVFormatExecutor configures GPU KV cache quantization (fp32/fp16/q8/q4).
type Qwen4KVFormatExecutor interface {
	SetKVFormat(format Qwen4KVFormat) error
	KVFormat() Qwen4KVFormat
}

// Qwen4GrowableKVSession lets a live GPU decode session dynamically expand its
// KV and indexer capacity via device-to-device blit as multi-turn sessions grow.
type Qwen4GrowableKVSession interface {
	KVCapacity() int
	GrowKV(newCapacity int) error
}

// IndexedAttentionBoundary identifies the prepared KV rows of one layer.
type IndexedAttentionBoundary struct {
	Layer        int
	Keys, Values []float32
}

// IndexedAttentionDecodeSession is an optional capability of a decode
// session. It owns KV for contexts that remain within the causal budget.
type IndexedAttentionDecodeSession interface {
	// LoadIndexedAttentionContext can decline residency when memory is tight.
	LoadIndexedAttentionContext(layers []IndexedAttentionBoundary, capacity int) (bool, error)
	ForwardIndexedAttentionToken(layer int, dst, input, rotary []float32) error
}
