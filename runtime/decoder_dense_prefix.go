package eosruntime

import (
	"fmt"
	"slices"
)

// CopyDensePrefixFrom replaces the host KV contents with a copy of src. The
// destination retains its own sequence capacity and can be decoded independently.
func (c *DecoderKVCache) CopyDensePrefixFrom(src *DecoderKVCache) error {
	if c == nil || src == nil || c.mode != KVCacheModeDense || src.mode != KVCacheModeDense ||
		c.cudaKV != nil || c.portableKV != nil || src.cudaKV != nil || src.portableKV != nil {
		return fmt.Errorf("copy dense prefix requires two host dense KV caches")
	}
	if c.numLayers != src.numLayers || c.numKVHeads != src.numKVHeads || c.headDim != src.headDim ||
		!slices.Equal(c.layerWindows, src.layerWindows) {
		return fmt.Errorf("dense KV prefix geometry differs from destination")
	}
	for _, n := range src.seqLens {
		if c.maxSeqLen > 0 && n > c.maxSeqLen {
			return fmt.Errorf("dense KV prefix length %d exceeds destination capacity %d", n, c.maxSeqLen)
		}
	}
	for layer := range c.seqLens {
		c.denseKeys[layer] = append(c.denseKeys[layer][:0], src.denseKeys[layer]...)
		c.denseValues[layer] = append(c.denseValues[layer][:0], src.denseValues[layer]...)
		c.seqLens[layer] = src.seqLens[layer]
	}
	return nil
}
