package eosruntime

import (
	"container/list"
	"strings"
	"sync"
)

type recurrentMoEEmbeddingKey struct {
	tensor string
	row    int64
}

type recurrentMoEEmbeddingEntry struct {
	key  recurrentMoEEmbeddingKey
	data SafeTensorData
	size int
}

const recurrentMoEEmbeddingCacheShards = 64

type recurrentMoEEmbeddingShard struct {
	mu       sync.RWMutex
	order    list.List
	entries  map[recurrentMoEEmbeddingKey]*list.Element
	used     int
	capacity int
}

type recurrentMoEEmbeddingCacheStore struct {
	shards []recurrentMoEEmbeddingShard
}

func recurrentMoEEmbeddingShardIndex(tensor string, row int64) uint64 {
	// FNV-1a mix of tensor suffix (shard number is near the end) and row index.
	var h uint64 = 14695981039346656037
	start := max(0, len(tensor)-24)
	for i := start; i < len(tensor); i++ {
		h ^= uint64(tensor[i])
		h *= 1099511628211
	}
	r := uint64(row)
	h ^= r
	h *= 1099511628211
	h ^= r >> 32
	h *= 1099511628211
	return (h ^ (h >> 29)) & (recurrentMoEEmbeddingCacheShards - 1)
}

func recurrentMoECacheableEmbedding(tensor string) bool {
	return strings.HasSuffix(tensor, "embed_tokens.weight") || strings.Contains(tensor, ".ple.ple_embedding.ngram_embedding")
}

func newRecurrentMoEEmbeddingCacheStore(capacity int) *recurrentMoEEmbeddingCacheStore {
	shardCount := recurrentMoEEmbeddingCacheShards
	if capacity < shardCount*1024 {
		shardCount = 1
	}
	shards := make([]recurrentMoEEmbeddingShard, shardCount)
	base := capacity / shardCount
	rem := capacity % shardCount
	for i := range shards {
		capI := base
		if i < rem {
			capI++
		}
		shards[i].capacity = capI
		shards[i].entries = make(map[recurrentMoEEmbeddingKey]*list.Element)
	}
	return &recurrentMoEEmbeddingCacheStore{shards: shards}
}

func (c *recurrentMoEEmbeddingCacheStore) shardFor(tensor string, row int64) *recurrentMoEEmbeddingShard {
	if len(c.shards) == 1 {
		return &c.shards[0]
	}
	return &c.shards[recurrentMoEEmbeddingShardIndex(tensor, row)]
}

func (c *recurrentMoEEmbeddingCacheStore) get(key recurrentMoEEmbeddingKey) (SafeTensorData, bool) {
	shard := c.shardFor(key.tensor, key.row)
	shard.mu.RLock()
	entry := shard.entries[key]
	if entry != nil {
		data := entry.Value.(recurrentMoEEmbeddingEntry).data
		shard.mu.RUnlock()
		return data, true
	}
	shard.mu.RUnlock()
	return SafeTensorData{}, false
}

func (c *recurrentMoEEmbeddingCacheStore) put(key recurrentMoEEmbeddingKey, data SafeTensorData) SafeTensorData {
	shard := c.shardFor(key.tensor, key.row)
	size := len(data.Bytes) + len(key.tensor) + 8*len(data.Shape) + 192
	if size > shard.capacity {
		return data
	}
	shard.mu.Lock()
	defer shard.mu.Unlock()
	if entry := shard.entries[key]; entry != nil {
		return entry.Value.(recurrentMoEEmbeddingEntry).data
	}
	for size > shard.capacity-shard.used {
		oldest := shard.order.Front()
		entry := shard.order.Remove(oldest).(recurrentMoEEmbeddingEntry)
		delete(shard.entries, entry.key)
		shard.used -= entry.size
	}
	shard.entries[key] = shard.order.PushBack(recurrentMoEEmbeddingEntry{key: key, data: data, size: size})
	shard.used += size
	return data
}

func (c *recurrentMoEEmbeddingCacheStore) wrap(read RecurrentMoETensorReader) RecurrentMoETensorReader {
	if read == nil {
		return nil
	}
	return func(tensor string, row *int64) (SafeTensorData, error) {
		if row == nil || !recurrentMoECacheableEmbedding(tensor) {
			return read(tensor, row)
		}
		key := recurrentMoEEmbeddingKey{tensor: tensor, row: *row}
		if data, ok := c.get(key); ok {
			return data, nil
		}
		data, err := read(tensor, row)
		if err != nil {
			return data, err
		}
		return c.put(key, data), nil
	}
}

// The model builds a disposable request list for each prefetch. Compact it in
// place so a warm row costs no path hashing, metadata probes or network work.
// A later read still checks the cache and loads any row evicted in between.
func (c *recurrentMoEEmbeddingCacheStore) wrapPrefetch(prefetch func([]RecurrentMoETensorRow) error) func([]RecurrentMoETensorRow) error {
	if prefetch == nil {
		return nil
	}
	return func(rows []RecurrentMoETensorRow) error {
		missing := rows[:0]
		for _, row := range rows {
			if _, hit := c.get(recurrentMoEEmbeddingKey{tensor: row.Tensor, row: row.Index}); !hit {
				missing = append(missing, row)
			}
		}
		if len(missing) == 0 {
			return nil
		}
		return prefetch(missing)
	}
}

func (c *recurrentMoEEmbeddingCacheStore) wrapBatch(batch RecurrentMoETensorBatchReader) RecurrentMoETensorBatchReader {
	if batch == nil {
		return nil
	}
	return func(rows []RecurrentMoETensorRow) ([]SafeTensorData, error) {
		if len(rows) == 0 {
			return nil, nil
		}
		out := make([]SafeTensorData, len(rows))
		var misses []RecurrentMoETensorRow
		var missIdx []int
		for i, row := range rows {
			if recurrentMoECacheableEmbedding(row.Tensor) {
				if data, ok := c.get(recurrentMoEEmbeddingKey{tensor: row.Tensor, row: row.Index}); ok {
					out[i] = data
					continue
				}
			}
			misses = append(misses, row)
			missIdx = append(missIdx, i)
		}
		if len(misses) == 0 {
			return out, nil
		}
		fetched, err := batch(misses)
		if err != nil {
			return nil, err
		}
		for j, idx := range missIdx {
			row := misses[j]
			data := fetched[j]
			if recurrentMoECacheableEmbedding(row.Tensor) {
				data = c.put(recurrentMoEEmbeddingKey{tensor: row.Tensor, row: row.Index}, data)
			}
			out[idx] = data
		}
		return out, nil
	}
}

// The same immutable rows can serve both normal reads and local-only drafts.
func newRecurrentMoEEmbeddingCache(capacity int) func(RecurrentMoETensorReader) RecurrentMoETensorReader {
	return newRecurrentMoEEmbeddingCacheStore(capacity).wrap
}
