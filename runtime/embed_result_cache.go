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

type embeddingLookup struct {
	key         embeddingResultKey
	first, last int
	vector      []float32
}

// Cache entries are immutable. Borrow them while building the response and
// clone outside the lock. The final occurrence decides each hit's LRU order.
func (c *embeddingResultCache) lookup(batch []embeddingLookup, positions []int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for i, j := range positions {
		if batch[j].last != i {
			continue
		}
		if el := c.rows[batch[j].key]; el != nil {
			c.lru.MoveToFront(el)
			batch[j].vector = el.Value.(embeddingResultEntry).vector
		}
	}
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
	// Plaintext keys stay local to this request. Hash each distinct text once.
	seen := make(map[string]int)
	batch := make([]embeddingLookup, 0, min(8, len(texts)))
	// Reuse the byte conversion for the next digest. Sum256 never retains it.
	var input []byte
	positions := make([]int, len(texts))
	for i, text := range texts {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		j, ok := seen[text]
		if !ok {
			j = len(batch)
			seen[text] = j
			input = append(input[:0], text...)
			key := embeddingResultKey{slot, role, sha256.Sum256(input)}
			batch = append(batch, embeddingLookup{key: key, first: i})
		}
		batch[j].last = i
		positions[i] = j
	}
	cache.lookup(batch, positions)
	var missing []string
	for i := range batch {
		if batch[i].vector == nil {
			missing = append(missing, texts[batch[i].first])
		}
	}
	if len(missing) > 0 {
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
		for i := range batch {
			if batch[i].vector == nil {
				batch[i].vector = rows[0]
				cache.put(batch[i].key, rows[0])
				rows = rows[1:]
			}
		}
	}
	out := make([][]float32, len(texts))
	for i, j := range positions {
		out[i] = slices.Clone(batch[j].vector)
	}
	return out, nil
}
