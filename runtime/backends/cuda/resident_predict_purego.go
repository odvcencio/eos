//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"slices"
	"sync"
)

// The CPU sees only demand misses. Retain their order for a bounded
// sample of prefill blocks, without storing input tokens or activations.
type q4Block struct {
	tokens int
	layers [][]uint8
}

type q4Predictor struct {
	history [8]q4Block
	next    int
	current q4Block
	scores  [8]int
	seen    int

	// This approximate view only filters guesses. Synchronous fallback
	// fills may bypass it. Only the device planner can admit or evict.
	slots       []uint32
	resident    map[uint32]bool
	staged      [4]uint32
	reads, used int
}

func (q *q4Predictor) begin(m *ResidentExperts, tokens int) {
	d := m.paged.device
	if d.populated == 0 || q.slots == nil {
		q.slots = make([]uint32, d.capacity)
		q.resident = make(map[uint32]bool, d.capacity)
	}
	q.seen, q.reads, q.used = 0, 0, 0
	clear(q.staged[:])
	clear(q.scores[:])
	q.current = q4Block{}
	if tokens > 1 {
		q.current = q4Block{tokens: tokens, layers: make([][]uint8, len(m.banks))}
	}
}

func (q *q4Predictor) commit() {
	if q.seen != 0 {
		q.history[q.next] = q.current
		q.next = (q.next + 1) % len(q.history)
	}
}

// The layer is one-based so zero can stand for an unused slot or a
// failed speculative read. Expert IDs fit in eight bits on this pager.
func q4Key(layer, id int) uint32 { return uint32(layer+1)<<16 | uint32(id) }

func (q *q4Predictor) observe(layer, window int, requests []uint32) {
	for _, req := range requests {
		id, slot := uint8(req), req>>16
		key := q4Key(layer, int(id))
		delete(q.resident, q.slots[slot])
		q.slots[slot] = key
		q.resident[key] = true
		if q.current.tokens == 0 {
			continue
		}
		q.current.layers[layer] = append(q.current.layers[layer], id)
		// Compare only the first window at each layer so a single
		// large miss burst cannot dominate all later predictions.
		if window == 0 {
			q.seen++
			for i, h := range q.history {
				if h.tokens == q.current.tokens && slices.Contains(h.layers[layer], id) {
					q.scores[i]++
				}
			}
		}
	}
}

func (q *q4Predictor) predict(layer int) []uint8 {
	if layer >= len(q.current.layers) {
		return nil
	}
	best := 0
	for i, v := range q.scores {
		if v > q.scores[best] {
			best = i
		}
	}
	if q.scores[best] < 2 || q.scores[best]*2 < q.seen {
		return nil
	}
	return q.history[best].layers[layer]
}

// The next layer owns a separate first bank. Read at most four pages
// directly into their predicted positions while the GPU finishes the
// current layer. A failed or misplaced read is retried on demand.
func (p *q4DecodePager) prefetch(m *ResidentExperts, layer int) {
	q := p.predictor
	clear(q.staged[:])
	var wg sync.WaitGroup
	count := 0
	for _, id := range q.predict(layer) {
		key := q4Key(layer, int(id))
		if q.resident[key] {
			continue
		}
		i := count
		count++
		wg.Go(func() {
			if p.readPage(m, layer, 0, i, int(id)) == nil {
				q.staged[i] = key
			}
		})
		if count == len(q.staged) {
			break
		}
	}
	wg.Wait()
	q.reads += count
}
