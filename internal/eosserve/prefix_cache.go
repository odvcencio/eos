package eosserve

import (
	"container/list"
	"sync"
)

// PrefixCacheStats reports byte-budgeted prefix cache activity.
type PrefixCacheStats struct {
	Entries   int   `json:"entries"`
	Bytes     int64 `json:"bytes"`
	MaxBytes  int64 `json:"max_bytes"`
	Hits      int64 `json:"hits"`
	Misses    int64 `json:"misses"`
	Evictions int64 `json:"evictions"`
}

type prefixEntry[S any] struct {
	tokens    []int
	snap      S
	sizeBytes int64
}

// PrefixCache is a thread-safe byte-budgeted LRU cache storing reusable hybrid/KV snapshots
// keyed by exact token prefixes.
type PrefixCache[S any] struct {
	mu        sync.Mutex
	maxBytes  int64
	usedBytes int64
	ll        *list.List // front = MRU, back = LRU
	hits      int64
	misses    int64
	evictions int64
}

// NewPrefixCache creates a prefix cache bounded to maxBytes (<= 0 disables storage).
func NewPrefixCache[S any](maxBytes int64) *PrefixCache[S] {
	return &PrefixCache[S]{
		maxBytes: maxBytes,
		ll:       list.New(),
	}
}

// MatchLongest finds the cached entry whose token sequence is the longest strict
// prefix of tokens (leaving at least 1 token to run forward so logits are fresh).
func (c *PrefixCache[S]) MatchLongest(tokens []int) (matchedLen int, snap S, ok bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.maxBytes <= 0 || len(tokens) < 2 {
		c.misses++
		return 0, snap, false
	}
	var bestEl *list.Element
	var bestLen int
	for el := c.ll.Front(); el != nil; el = el.Next() {
		ent := el.Value.(*prefixEntry[S])
		n := len(ent.tokens)
		if n == 0 || n >= len(tokens) || n <= bestLen {
			continue
		}
		match := true
		for i := 0; i < n; i++ {
			if ent.tokens[i] != tokens[i] {
				match = false
				break
			}
		}
		if match {
			bestEl = el
			bestLen = n
		}
	}
	if bestEl == nil {
		c.misses++
		return 0, snap, false
	}
	c.ll.MoveToFront(bestEl)
	c.hits++
	ent := bestEl.Value.(*prefixEntry[S])
	return bestLen, ent.snap, true
}

// Put inserts or replaces a snapshot for an exact token sequence, evicting LRU entries
// until the total byte usage fits within maxBytes.
func (c *PrefixCache[S]) Put(tokens []int, snap S, sizeBytes int64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.maxBytes <= 0 || len(tokens) == 0 || sizeBytes <= 0 || sizeBytes > c.maxBytes {
		return
	}
	// Replace exact duplicate prefix if already cached.
	for el := c.ll.Front(); el != nil; el = el.Next() {
		ent := el.Value.(*prefixEntry[S])
		if len(ent.tokens) != len(tokens) {
			continue
		}
		same := true
		for i := range tokens {
			if ent.tokens[i] != tokens[i] {
				same = false
				break
			}
		}
		if same {
			c.usedBytes -= ent.sizeBytes
			ent.snap = snap
			ent.sizeBytes = sizeBytes
			c.usedBytes += sizeBytes
			c.ll.MoveToFront(el)
			c.evictLocked()
			return
		}
	}
	tokCopy := make([]int, len(tokens))
	copy(tokCopy, tokens)
	c.ll.PushFront(&prefixEntry[S]{
		tokens:    tokCopy,
		snap:      snap,
		sizeBytes: sizeBytes,
	})
	c.usedBytes += sizeBytes
	c.evictLocked()
}

func (c *PrefixCache[S]) evictLocked() {
	for c.usedBytes > c.maxBytes && c.ll.Len() > 0 {
		back := c.ll.Back()
		ent := back.Value.(*prefixEntry[S])
		c.usedBytes -= ent.sizeBytes
		c.ll.Remove(back)
		c.evictions++
	}
}

// Stats returns a snapshot of current cache metrics.
func (c *PrefixCache[S]) Stats() PrefixCacheStats {
	c.mu.Lock()
	defer c.mu.Unlock()
	return PrefixCacheStats{
		Entries:   c.ll.Len(),
		Bytes:     c.usedBytes,
		MaxBytes:  c.maxBytes,
		Hits:      c.hits,
		Misses:    c.misses,
		Evictions: c.evictions,
	}
}
