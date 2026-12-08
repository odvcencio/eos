package eosruntime

import (
	"container/list"
	"strings"
	"sync"
)

type qwen4EmbeddingKey struct {
	tensor string
	row    int64
}

type qwen4EmbeddingEntry struct {
	key  qwen4EmbeddingKey
	data SafeTensorData
	size int
}

const qwen4EmbeddingCacheShards = 64

type qwen4EmbeddingShard struct {
	mu       sync.RWMutex
	order    list.List
	entries  map[qwen4EmbeddingKey]*list.Element
	used     int
	capacity int
}

type qwen4EmbeddingCacheStore struct {
	shards []qwen4EmbeddingShard
}

func qwen4EmbeddingShardIndex(tensor string, row int64) uint64 {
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
	return (h ^ (h >> 29)) & (qwen4EmbeddingCacheShards - 1)
}

func qwen4CacheableEmbedding(tensor string) bool {
	return tensor == qwen4LanguageModel+"embed_tokens.weight" ||
		(strings.HasPrefix(tensor, qwen4LanguageModel+"layers.") && strings.Contains(tensor, ".ple.ple_embedding.ngram_embedding"))
}

func newQwen4EmbeddingCacheStore(capacity int) *qwen4EmbeddingCacheStore {
	shardCount := qwen4EmbeddingCacheShards
	if capacity < shardCount*1024 {
		shardCount = 1
	}
	shards := make([]qwen4EmbeddingShard, shardCount)
	base := capacity / shardCount
	rem := capacity % shardCount
	for i := range shards {
		capI := base
		if i < rem {
			capI++
		}
		shards[i].capacity = capI
		shards[i].entries = make(map[qwen4EmbeddingKey]*list.Element)
	}
	return &qwen4EmbeddingCacheStore{shards: shards}
}

func (c *qwen4EmbeddingCacheStore) shardFor(tensor string, row int64) *qwen4EmbeddingShard {
	if len(c.shards) == 1 {
		return &c.shards[0]
	}
	return &c.shards[qwen4EmbeddingShardIndex(tensor, row)]
}

func (c *qwen4EmbeddingCacheStore) get(key qwen4EmbeddingKey) (SafeTensorData, bool) {
	shard := c.shardFor(key.tensor, key.row)
	shard.mu.RLock()
	entry := shard.entries[key]
	if entry != nil {
		data := entry.Value.(qwen4EmbeddingEntry).data
		shard.mu.RUnlock()
		return data, true
	}
	shard.mu.RUnlock()
	return SafeTensorData{}, false
}

func (c *qwen4EmbeddingCacheStore) put(key qwen4EmbeddingKey, data SafeTensorData) SafeTensorData {
	shard := c.shardFor(key.tensor, key.row)
	size := len(data.Bytes) + len(key.tensor) + 8*len(data.Shape) + 192
	if size > shard.capacity {
		return data
	}
	shard.mu.Lock()
	defer shard.mu.Unlock()
	if entry := shard.entries[key]; entry != nil {
		return entry.Value.(qwen4EmbeddingEntry).data
	}
	for size > shard.capacity-shard.used {
		oldest := shard.order.Front()
		entry := shard.order.Remove(oldest).(qwen4EmbeddingEntry)
		delete(shard.entries, entry.key)
		shard.used -= entry.size
	}
	shard.entries[key] = shard.order.PushBack(qwen4EmbeddingEntry{key: key, data: data, size: size})
	shard.used += size
	return data
}

func (c *qwen4EmbeddingCacheStore) wrap(read Qwen4TensorReader) Qwen4TensorReader {
	if read == nil {
		return nil
	}
	return func(tensor string, row *int64) (SafeTensorData, error) {
		if row == nil || !qwen4CacheableEmbedding(tensor) {
			return read(tensor, row)
		}
		key := qwen4EmbeddingKey{tensor: tensor, row: *row}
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

func (c *qwen4EmbeddingCacheStore) wrapBatch(batch Qwen4TensorBatchReader) Qwen4TensorBatchReader {
	if batch == nil {
		return nil
	}
	return func(rows []Qwen4TensorRow) ([]SafeTensorData, error) {
		if len(rows) == 0 {
			return nil, nil
		}
		out := make([]SafeTensorData, len(rows))
		var misses []Qwen4TensorRow
		var missIdx []int
		for i, row := range rows {
			if qwen4CacheableEmbedding(row.Tensor) {
				if data, ok := c.get(qwen4EmbeddingKey{tensor: row.Tensor, row: row.Index}); ok {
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
			if qwen4CacheableEmbedding(row.Tensor) {
				data = c.put(qwen4EmbeddingKey{tensor: row.Tensor, row: row.Index}, data)
			}
			out[idx] = data
		}
		return out, nil
	}
}

// The same immutable rows can serve both normal reads and local-only drafts.
func newQwen4EmbeddingCache(capacity int) func(Qwen4TensorReader) Qwen4TensorReader {
	return newQwen4EmbeddingCacheStore(capacity).wrap
}
