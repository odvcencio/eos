//go:build !unix

package zygotepool

import "sync"

var fallbackGPUMu sync.Mutex

// WithGPULock serializes GPU timing within the current process on non-Unix platforms.
func WithGPULock(_ string, fn func() error) error {
	fallbackGPUMu.Lock()
	defer fallbackGPUMu.Unlock()
	return fn()
}
