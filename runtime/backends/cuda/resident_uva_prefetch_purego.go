package cuda

import (
	"sort"
)

const uvaPrefetchHeadroomBytes uint64 = 384 << 20
const mibBytes uint64 = 1 << 20

// autoHotExpertMiB returns whole MiB available for a hot expert cache while
// retaining driver/workspace headroom.
func autoHotExpertMiB(availableBytes, uvaBytes uint64) uint64 {
	if availableBytes <= uvaPrefetchHeadroomBytes || uvaBytes == 0 {
		return 0
	}
	budget := availableBytes - uvaPrefetchHeadroomBytes
	if uvaBytes < budget {
		budget = uvaBytes
	}
	return budget / mibBytes
}

type zipfianHotTracker struct {
	decay float64
	scores [][]float64
}

func newZipfianHotTracker(layers, experts int, decay float64) *zipfianHotTracker {
	if decay < 0 { decay = 0 }
	if decay > 1 { decay = 1 }
	t := &zipfianHotTracker{decay: decay, scores: make([][]float64, max(layers, 0))}
	for i := range t.scores { t.scores[i] = make([]float64, max(experts, 0)) }
	return t
}

func (t *zipfianHotTracker) Record(layer int, expertIDs []int) {
	if t == nil || layer < 0 || layer >= len(t.scores) { return }
	for _, id := range expertIDs { if id >= 0 && id < len(t.scores[layer]) { t.scores[layer][id]++ } }
}

func (t *zipfianHotTracker) TopK(layer, k int) []int {
	if t == nil || layer < 0 || layer >= len(t.scores) || k <= 0 { return nil }
	scores := t.scores[layer]
	ids := make([]int, len(scores))
	for i := range ids { ids[i] = i }
	sort.Slice(ids, func(i,j int) bool { a,b:=ids[i],ids[j]; if scores[a] == scores[b] { return a < b }; return scores[a] > scores[b] })
	if k < len(ids) { ids = ids[:k] }
	return ids
}

func (t *zipfianHotTracker) HitRate(layer, topK int) float64 {
	if t == nil || layer < 0 || layer >= len(t.scores) || topK <= 0 { return 0 }
	scores := t.scores[layer]
	var total, hits float64
	for _, score := range scores { total += score }
	if total == 0 { return 0 }
	for _, id := range t.TopK(layer, topK) { hits += scores[id] }
	return hits / total
}

func (t *zipfianHotTracker) DecayAll() {
	if t == nil { return }
	for _, layer := range t.scores { for i := range layer { layer[i] *= t.decay } }
}

type uvaCopyDriver interface {
	EnqueueHtoD(slot int, layer int) error
	WaitCopy(slot int) error
	MarkComputeDone(slot int) error
	WaitCompute(slot int) error
}

type uvaPrefetchQueue struct { driver uvaCopyDriver }

func newUVAPrefetchQueue(driver uvaCopyDriver) *uvaPrefetchQueue { return &uvaPrefetchQueue{driver: driver} }

func (q *uvaPrefetchQueue) PrefetchPass(layers []int, consume func(slot, layer int) error) error {
	if q == nil || q.driver == nil { return nil }
	if len(layers) == 0 { return nil }
	if err := q.driver.EnqueueHtoD(0, layers[0]); err != nil { return err }
	for i, layer := range layers {
		slot := i & 1
		if err := q.driver.WaitCopy(slot); err != nil { return err }
		if i+1 < len(layers) {
			next := (i+1)&1
			if err := q.driver.WaitCompute(next); err != nil { return err }
			if err := q.driver.EnqueueHtoD(next, layers[i+1]); err != nil { return err }
		}
		if consume != nil { if err := consume(slot, layer); err != nil { return err } }
		if err := q.driver.MarkComputeDone(slot); err != nil { return err }
	}
	return nil
}
