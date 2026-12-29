package eosruntime

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"time"

	"m31labs.dev/eos/runtime/backend"
)

// Each model owns one queue across aliases. Request goroutines retain their
// own tokenizer, sampling state, prompt and cache. Only decode is coalesced.
type decodeQueue struct {
	submitMu      sync.Mutex
	model         *DecoderModel
	slots         chan struct{}
	wait          time.Duration
	mu            sync.Mutex
	pending       []*decodeRow
	ready         chan struct{}
	batches, rows atomic.Uint64
}

type decodeRow struct {
	token  int32
	cache  *DecoderKVCache
	logits []float32
	err    error
	done   chan struct{}
}

func newDecodeQueue(m *DecoderModel, limit int, wait time.Duration) *decodeQueue {
	m.deviceMu.RLock()
	defer m.deviceMu.RUnlock()
	if m.portable == nil {
		return nil
	}
	engine, ok := m.portable.engine.(backend.PortableBatchDecoder)
	if !ok || limit < 2 || engine.MaxDecodeBatch() < 2 {
		return nil
	}
	if wait <= 0 {
		wait = 200 * time.Microsecond
	}
	return &decodeQueue{model: m, slots: make(chan struct{}, min(limit, engine.MaxDecodeBatch())), wait: wait}
}

func (q *decodeQueue) step(ctx context.Context, token int32, cache *DecoderKVCache) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(q.slots) == 1 {
		logits, err := q.model.DecodeStep(token, cache)
		if canceled := ctx.Err(); canceled != nil {
			return nil, canceled
		}
		return logits, err
	}
	r := &decodeRow{token: token, cache: cache, done: make(chan struct{})}
	q.mu.Lock()
	leader := len(q.pending) == 0
	if leader {
		q.ready = make(chan struct{}, 1)
	}
	ready := q.ready
	q.pending = append(q.pending, r)
	if len(q.pending) >= len(q.slots) {
		select {
		case ready <- struct{}{}:
		default:
		}
	}
	q.mu.Unlock()
	if leader {
		// Keep the queue open while a previous group owns the device.
		// Otherwise staggered requests time out one at a time behind it.
		q.submitMu.Lock()
		defer q.submitMu.Unlock()
		// The first arrival submits for the group. A slow prompt or a
		// departing request cannot hold up other sequences indefinitely.
		timer := time.NewTimer(q.wait)
		select {
		case <-ready:
			timer.Stop()
		case <-timer.C:
		case <-ctx.Done():
			timer.Stop()
		}
		q.mu.Lock()
		group := q.pending
		q.pending = nil
		q.mu.Unlock()
		q.submit(group)
		for _, row := range group {
			close(row.done)
		}
	} else {
		// Even a canceled request owns its cache until the GPU has finished.
		<-r.done
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return r.logits, r.err
}

func (q *decodeQueue) submit(group []*decodeRow) {
	if len(group) > 1 {
		err := q.project(group)
		if err == nil {
			q.batches.Add(1)
			q.rows.Add(uint64(len(group)))
			return
		}
		if !errors.Is(err, backend.ErrDecodeBatchUnavailable) {
			for _, row := range group {
				row.err = err
			}
			return
		}
	}
	for _, row := range group {
		row.logits, row.err = q.model.DecodeStep(row.token, row.cache)
	}
}

func (q *decodeQueue) project(group []*decodeRow) error {
	m := q.model
	m.deviceMu.RLock()
	defer m.deviceMu.RUnlock()
	if m.portable == nil {
		return backend.ErrDecodeBatchUnavailable
	}
	engine, ok := m.portable.engine.(backend.PortableBatchDecoder)
	if !ok || len(group) > engine.MaxDecodeBatch() {
		return backend.ErrDecodeBatchUnavailable
	}
	tokens := make([]int32, len(group))
	caches := make([]backend.PortableDecoderCache, len(group))
	for i, row := range group {
		tokens[i], caches[i] = row.token, row.cache.portableKV
	}
	out, err := engine.DecodeBatch(tokens, caches)
	if err != nil {
		return err
	}
	for i, row := range group {
		row.logits = out[i]
		for layer := range row.cache.seqLens {
			row.cache.seqLens[layer]++
		}
	}
	return nil
}
