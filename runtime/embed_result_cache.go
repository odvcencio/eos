package eosruntime

import (
	"container/list"
	"context"
	"crypto/sha256"
	"fmt"
	"slices"
	"sync"
)

// Share one budget across the server. Slots isolate models even if their
// identity strings are absent or equal. Never retain source text.
type embeddingResultKey struct {
	slot     *embedServerModelSlot
	role     string
	textHash [sha256.Size]byte
}

type embeddingResultEntry struct {
	key    embeddingResultKey
	vector []float32
}

type embeddingResultCache struct {
	mu           sync.Mutex
	budget, used int64
	rows         map[embeddingResultKey]*list.Element
	lru          list.List
}

func newEmbeddingResultCache(budget int64) *embeddingResultCache {
	if budget == 0 {
		return nil
	}
	return &embeddingResultCache{budget: budget, rows: make(map[embeddingResultKey]*list.Element)}
}

// Reserve space for the map key, list element and entry in addition to the
// float32 payload. The budget accounts for entries, not Go allocator overhead.
func embeddingRowBytes(dim int) int64 { return 256 + 4*int64(dim) }

func (c *embeddingResultCache) get(key embeddingResultKey) []float32 {
	c.mu.Lock()
	defer c.mu.Unlock()
	el := c.rows[key]
	if el == nil {
		return nil
	}
	c.lru.MoveToFront(el)
	return slices.Clone(el.Value.(embeddingResultEntry).vector)
}

func (c *embeddingResultCache) put(key embeddingResultKey, vector []float32) {
	cost := embeddingRowBytes(len(vector))
	if cost > c.budget || len(vector) == 0 {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if el := c.rows[key]; el != nil {
		c.lru.MoveToFront(el)
		return
	}
	for c.used > c.budget-cost {
		el := c.lru.Back()
		old := c.lru.Remove(el).(embeddingResultEntry)
		delete(c.rows, old.key)
		c.used -= embeddingRowBytes(len(old.vector))
	}
	c.rows[key] = c.lru.PushFront(embeddingResultEntry{key, slices.Clone(vector)})
	c.used += cost
}

// Cache native vectors before request-specific projection. Combine identical
// misses in this batch, then give each caller independent rows in input order.
func (slot *embedServerModelSlot) embedNative(ctx context.Context, role string, texts []string) ([][]float32, error) {
	cache := slot.cache
	if cache == nil {
		return slot.emb.EmbedBatch(ctx, role, texts)
	}
	out := make([][]float32, len(texts))
	var missing []string
	var keys []embeddingResultKey
	var positions []int
	var seen map[[sha256.Size]byte]int
	for i, text := range texts {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		key := embeddingResultKey{slot, role, sha256.Sum256([]byte(text))}
		if out[i] = cache.get(key); out[i] != nil {
			continue
		}
		if positions == nil {
			positions = make([]int, len(texts))
			seen = make(map[[sha256.Size]byte]int)
		}
		j, ok := seen[key.textHash]
		if !ok {
			j = len(missing)
			seen[key.textHash] = j
			missing = append(missing, text)
			keys = append(keys, key)
		}
		positions[i] = j
	}
	if len(missing) == 0 {
		return out, nil
	}
	rows, err := slot.emb.EmbedBatch(ctx, role, missing)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(rows) != len(missing) {
		return nil, fmt.Errorf("embedder returned %d rows for %d texts", len(rows), len(missing))
	}
	for _, row := range rows {
		if len(row) != slot.identity.Dim {
			return nil, fmt.Errorf("embedder returned dimension %d, want %d", len(row), slot.identity.Dim)
		}
	}
	for j, row := range rows {
		cache.put(keys[j], row)
	}
	for i, j := range positions {
		if out[i] == nil {
			out[i] = slices.Clone(rows[j])
		}
	}
	return out, nil
}
