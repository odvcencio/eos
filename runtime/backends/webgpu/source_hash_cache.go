package webgpu

import (
	"crypto/sha256"
	"sync"
)

var wgslSourceHashCache sync.Map // map[string][32]byte

func cachedWGSLSourceHash(src string) [32]byte {
	if hash, ok := wgslSourceHashCache.Load(src); ok {
		return hash.([32]byte)
	}
	hash := sha256.Sum256([]byte(src))
	actual, _ := wgslSourceHashCache.LoadOrStore(src, hash)
	return actual.([32]byte)
}
