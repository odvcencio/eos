package moecheckpoint

import (
	"cmp"
	"context"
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

// PrefetchRows fills the same cache used by Read, streaming current gaps to
// discard. Maximum range bounds network retries without using staging disk.
func (s *RecurrentSource) PrefetchRows(rows []RowRequest, maxGapBytes int64, workers int, progress func(done, total int)) error {
	if maxGapBytes < 0 || maxGapBytes >= maxRowBatchBytes || workers < 1 || workers > 24 {
		return fmt.Errorf("invalid RecurrentMoE row prefetch limits")
	}
	spans := make(map[string]recurrentTensorSpan)
	fullTensor := make(map[string]bool)
	type rowKey struct {
		tensor string
		index  int64
	}
	seenRows := make(map[rowKey]bool, len(rows))
	seenPaths := make(map[string]bool)
	var pending []cacheRow
	for _, row := range rows {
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
			seenRows[rowKey{row.Tensor, row.Index}] = true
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
	total := len(seenRows) + len(seenPaths)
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

	ctx, cancel := context.WithCancel(s.ctx)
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
				if err := s.retry(ctx, func() error { return s.readRowBatch(ctx, batch) }); err != nil {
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

func (s *RecurrentSource) readRowBatch(ctx context.Context, rows []cacheRow) error {
	first, last := rows[0], rows[len(rows)-1]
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
