package backend

import (
	"errors"
	"fmt"
	"sync"

	eosartifact "m31labs.dev/eos/artifact/eos"
)

// PortableDecoder runs causal inference with device-resident weights and state.
// Forward reads back the final token's logits or normalized hidden state.
type PortableDecoder interface {
	Close()
	NewCache(maxSeqLen int) (PortableDecoderCache, error)
	Forward(tokens []int32, cache PortableDecoderCache, logits bool) ([]float32, error)
	Stats() PortableDecoderStats
}

// PortableBatchDecoder projects one token from each independent cache in a
// single submission. A failed call leaves all logical positions unchanged.
type PortableBatchDecoder interface {
	PortableDecoder
	MaxDecodeBatch() int
	DecodeBatch(tokens []int32, caches []PortableDecoderCache) ([][]float32, error)
}

// ErrDecodeBatchUnavailable permits scalar retry before any dispatch.
var ErrDecodeBatchUnavailable = errors.New("packed decode batch unavailable")

type PortableDecoderCache interface {
	Reset()
	Close()
	StorageBytes() uint64
}

// PortableDecoderStats counts payload bytes and executions on a decoder engine.
// Allocator overhead and retained host copies are outside these byte counts.
type PortableDecoderStats struct {
	WeightBytes   uint64 `json:"weight_bytes"`
	KVBytes       uint64 `json:"kv_bytes"`
	ScratchBytes  uint64 `json:"scratch_bytes"`
	Submissions   uint64 `json:"submissions"`
	Dispatches    uint64 `json:"dispatches"`
	DecodeBatches uint64 `json:"decode_batches"`
	DecodeRows    uint64 `json:"decode_rows"`
	DownloadBytes uint64 `json:"download_bytes"`
}

type PortableDecoderFactory func(FastDecoderConfig, FastDecoderLinearWeight, []FastDecoderLayerWeights, []float32, FastDecoderLinearWeight) (PortableDecoder, error)

var portableDecoderFactories = struct {
	sync.RWMutex
	byBackend map[eosartifact.BackendKind]PortableDecoderFactory
}{byBackend: make(map[eosartifact.BackendKind]PortableDecoderFactory)}

func RegisterPortableDecoder(kind eosartifact.BackendKind, factory PortableDecoderFactory) {
	portableDecoderFactories.Lock()
	defer portableDecoderFactories.Unlock()
	portableDecoderFactories.byBackend[kind] = factory
}

func PortableDecoderRegistered(kind eosartifact.BackendKind) bool {
	portableDecoderFactories.RLock()
	defer portableDecoderFactories.RUnlock()
	return portableDecoderFactories.byBackend[kind] != nil
}

func NewPortableDecoder(kind eosartifact.BackendKind, cfg FastDecoderConfig, embed FastDecoderLinearWeight, layers []FastDecoderLayerWeights, norm []float32, head FastDecoderLinearWeight) (PortableDecoder, error) {
	portableDecoderFactories.RLock()
	factory := portableDecoderFactories.byBackend[kind]
	portableDecoderFactories.RUnlock()
	if factory == nil {
		return nil, fmt.Errorf("%s decoder backend is unavailable in this build", kind)
	}
	return factory(cfg, embed, layers, norm, head)
}
