//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"slices"
	"time"
)

// How long a demand read waits for an already-started matching speculative
// read before falling back to its own direct read. Kept far below the GPU's
// 500 ms mailbox deadline so a stalled guess can never expire demand paging.
const q4PrefetchWaitBudget = 50 * time.Millisecond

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
	slots    []uint32
	resident map[uint32]bool
	// Owned heap buffers keep stalled speculative goroutines isolated from
	// pinned CUDA memory (p.stage) and mailbox control words.
	staged      [4]uint32
	buf         [4][]byte
	done        [4]chan bool
	inflight    [4]bool
	reads, used int
}

func (q *q4Predictor) begin(m *ResidentExperts, tokens int) {
	d := m.paged.device
	if d.populated == 0 || q.slots == nil {
		q.slots = make([]uint32, d.capacity)
		q.resident = make(map[uint32]bool, d.capacity)
	}
	q.drainCompleted()
	q.seen, q.reads, q.used = 0, 0, 0
	clear(q.staged[:])
	clear(q.scores[:])
	q.current = q4Block{}
	if tokens > 1 {
		q.current = q4Block{tokens: tokens, layers: make([][]uint8, len(m.banks))}
	}
}

func (q *q4Predictor) drainCompleted() {
	for i := range q.inflight {
		if !q.inflight[i] || q.done[i] == nil {
			continue
		}
		select {
		case <-q.done[i]:
			q.inflight[i] = false
			q.staged[i] = 0
		default:
		}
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

// Read at most four predicted pages asynchronously into isolated heap buffers.
// The mailbox worker never blocks on speculative reads, and stalled reads
// never touch pinned staging memory or prevent finish from returning.
func (p *q4DecodePager) prefetch(m *ResidentExperts, layer int) {
	q := p.predictor
	q.drainCompleted()
	r := m.r
	gateBytes, downBytes := r.gateBytes, r.downBytes
	size := gateBytes + downBytes
	read := p.read
	slot := 0
	for _, id := range q.predict(layer) {
		key := q4Key(layer, int(id))
		if q.resident[key] {
			continue
		}
		for slot < len(q.staged) && q.inflight[slot] {
			slot++
		}
		if slot == len(q.staged) {
			break
		}
		i := slot
		slot++
		if len(q.buf[i]) != size {
			q.buf[i] = make([]byte, size)
		}
		done := make(chan bool, 1)
		q.done[i] = done
		q.staged[i] = key
		q.inflight[i] = true
		q.reads++
		buf := q.buf[i]
		go func() {
			done <- read(layer, int(id), buf[:gateBytes:gateBytes], buf[gateBytes:]) == nil
		}()
	}
}

func (q *q4Predictor) matches(layer, window, i, id int) bool {
	return q != nil && window == 0 && i < len(q.staged) && q.inflight[i] && q.staged[i] == q4Key(layer, id)
}

func (q *q4Predictor) hasInflight() bool {
	if q == nil {
		return false
	}
	for _, busy := range q.inflight {
		if busy {
			return true
		}
	}
	return false
}

// takePrefetch copies a completed matching prediction into the demand staging
// slot. Returns false immediately on a miss, on failure, or if a matching
// read exceeds q4PrefetchWaitBudget (leaving its isolated buffer untouched).
func (p *q4DecodePager) takePrefetch(m *ResidentExperts, layer, window, i, id int) bool {
	q := p.predictor
	if q == nil || window != 0 || i >= len(q.staged) || !q.inflight[i] || q.staged[i] != q4Key(layer, id) {
		return false
	}
	timer := time.NewTimer(q4PrefetchWaitBudget)
	defer timer.Stop()
	select {
	case ok := <-q.done[i]:
		q.inflight[i] = false
		q.staged[i] = 0
		if !ok {
			return false
		}
		r := m.r
		size := r.gateBytes + r.downBytes
		offset := (p.bank(layer, window)*8 + i) * size
		copy(p.stage[offset:offset+size], q.buf[i])
		q.used++
		return true
	case <-timer.C:
		// Leave inflight=true so the stalled goroutine keeps exclusive
		// ownership of q.buf[i] until it eventually finishes.
		return false
	}
}
