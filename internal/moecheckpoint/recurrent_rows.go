package moecheckpoint

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"sync"
	"sync/atomic"

	eos "m31labs.dev/eos/runtime"
)

type RowRequest = eos.RecurrentMoETensorRow

const maxRowBatchBytes = 64 << 20

type cacheRow struct {
	shard, path string
	start, size int64
}

type rowLoad struct {
	done chan struct{}
	err  error
}

// PrefetchRows fills the same cache used by Read, streaming current gaps to
// discard. Maximum range bounds network retries without using staging disk.
func (s *RecurrentSource) PrefetchRows(rows []RowRequest, maxGapBytes int64, workers int, progress func(done, total int)) error {
	if maxGapBytes < 0 || maxGapBytes >= maxRowBatchBytes || workers < 1 || workers > 24 {
		return fmt.Errorf("invalid RecurrentMoE row prefetch limits")
	}
	spans := make(map[string]recurrentTensorSpan)
	fullTensor := make(map[string]bool)
	seenRows := make(map[RowRequest]bool, len(rows))
	seenPaths := make(map[string]bool)
	var prepared int
	var pending []cacheRow
	for _, row := range rows {
		if seenRows[row] {
			continue
		}
		seenRows[row] = true
		span, ok := spans[row.Tensor]
		if !ok {
			if entry, err := s.openIndexedTensor(row.Tensor, true); err == nil && entry != nil {
				span = entry.span
				fullTensor[row.Tensor] = true
			} else {
				span, err = s.span(row.Tensor)
				if err != nil {
					return err
				}
				fullTensor[row.Tensor] = recurrentSameSize(s.tensorPath(row.Tensor), span.size)
			}
			spans[row.Tensor] = span
		}
		offset, size, err := span.slice(row.Index)
		if err != nil {
			return err
		}
		if size > maxRowBatchBytes {
			return fmt.Errorf("RecurrentMoE prefetch row of %q exceeds the range limit", row.Tensor)
		}
		if fullTensor[row.Tensor] {
			prepared++
			continue
		}
		start := span.offset + offset
		path := s.slicePath(span.shard, start, size)
		if seenPaths[path] {
			continue
		}
		seenPaths[path] = true
		if !recurrentSameSize(path, size) {
			pending = append(pending, cacheRow{shard: span.shard, path: path, start: start, size: size})
		}
	}
	total := prepared + len(seenPaths)
	var done atomic.Int64
	done.Store(int64(total - len(pending)))
	if progress != nil {
		progress(int(done.Load()), total)
	}
	if len(pending) == 0 {
		return nil
	}
	slices.SortFunc(pending, func(a, b cacheRow) int {
		if byShard := strings.Compare(a.shard, b.shard); byShard != 0 {
			return byShard
		}
		return cmp.Compare(a.start, b.start)
	})
	var batches [][]cacheRow
	for len(pending) != 0 {
		first := pending[0]
		end, count := first.start+first.size, 1
		for count < len(pending) {
			next := pending[count]
			if next.shard != first.shard {
				break
			}
			if next.start < end {
				return fmt.Errorf("overlapping RecurrentMoE row ranges in %s", next.shard)
			}
			if next.start-end > maxGapBytes || next.start+next.size-first.start > maxRowBatchBytes {
				break
			}
			end = next.start + next.size
			count++
		}
		batches = append(batches, pending[:count])
		pending = pending[count:]
	}

	ctx, cancel := context.WithCancel(s.contextOr())
	defer cancel()
	jobs := make(chan []cacheRow)
	var group sync.WaitGroup
	var once sync.Once
	var firstError error
	for range min(workers, len(batches)) {
		group.Go(func() {
			for batch := range jobs {
				if ctx.Err() != nil {
					return
				}
				if err := s.fetchRows(ctx, batch); err != nil {
					once.Do(func() { firstError = err; cancel() })
					return
				}
				if count := done.Add(int64(len(batch))); progress != nil {
					progress(int(count), total)
				}
			}
		})
	}
send:
	for _, batch := range batches {
		select {
		case jobs <- batch:
		case <-ctx.Done():
			break send
		}
	}
	close(jobs)
	group.Wait()
	if firstError != nil {
		return firstError
	}
	return ctx.Err()
}

// fetchRows shares each missing slice across prefetch workers and direct
// reads. Own a contiguous prefix, complete it, then wait on an overlapping
// transfer. No worker waits while holding a reservation or a mutex.
func (s *RecurrentSource) fetchRows(ctx context.Context, rows []cacheRow) error {
	for len(rows) > 0 {
		if err := ctx.Err(); err != nil {
			return err
		}
		s.rowMu.Lock()
		if active := s.rowLoads[rows[0].path]; active != nil {
			s.rowMu.Unlock()
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-active.done:
			}
			// A sibling worker in another batch may have cancelled the
			// owner, or a later row in its range may have failed.
			if active.err != nil && !recurrentSameSize(rows[0].path, rows[0].size) {
				if errors.Is(active.err, context.Canceled) {
					continue
				}
				return active.err
			}
			rows = rows[1:]
			continue
		}
		if s.rowLoads == nil {
			s.rowLoads = make(map[string]*rowLoad)
		}
		load := &rowLoad{done: make(chan struct{})}
		n := 0
		for n < len(rows) && s.rowLoads[rows[n].path] == nil {
			s.rowLoads[rows[n].path] = load
			n++
		}
		s.rowMu.Unlock()

		load.err = s.retry(ctx, func() error {
			// Recheck after claiming. Queued work and interrupted ranges
			// may already have published some of the requested files.
			for batch := rows[:n]; len(batch) > 0; {
				i := 0
				for i < len(batch) && !recurrentSameSize(batch[i].path, batch[i].size) {
					i++
				}
				if i > 0 {
					if err := s.readRowBatch(ctx, batch[:i]); err != nil {
						return err
					}
				}
				batch = batch[min(i+1, len(batch)):]
			}
			return nil
		})
		s.rowMu.Lock()
		for _, row := range rows[:n] {
			delete(s.rowLoads, row.path)
		}
		close(load.done)
		s.rowMu.Unlock()
		if load.err != nil {
			return load.err
		}
		rows = rows[n:]
	}
	return nil
}

func (s *RecurrentSource) readRowBatch(ctx context.Context, rows []cacheRow) error {
	first, last := rows[0], rows[len(rows)-1]
	if len(rows) == 1 {
		return s.fetchOnce(ctx, first.shard, first.path, first.start, first.size, first.size)
	}
	resp, err := s.openDownload(ctx, first.shard, first.start, last.start+last.size-first.start)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	offset := first.start
	defer func() { s.received.Add(offset - first.start) }()
	for _, row := range rows {
		n, err := io.CopyN(io.Discard, resp.Body, row.start-offset)
		offset += n
		if err != nil {
			return err
		}
		if recurrentSameSize(row.path, row.size) {
			n, err := io.CopyN(io.Discard, resp.Body, row.size)
			offset += n
			if err != nil {
				return err
			}
			continue
		}
		if err := recurrentWriteAtomic(row.path, func(out *os.File) error {
			n, err := io.CopyN(out, resp.Body, row.size)
			offset += n
			return err
		}); err != nil {
			return err
		}
	}
	return nil
}
