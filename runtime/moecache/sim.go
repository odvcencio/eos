package moecache

import (
	"container/heap"
	"fmt"
	"math"
	"math/rand"
	"sort"

	"m31labs.dev/eos/runtime/backend"
)

// GenerateTrace returns seeded, distinct top-k routes indexed by token then layer.
// Each layer has an independent ranking. Phase changes that ranking halfway
// through a Zipf-1.0 trace. Correlated reuses 60% of the previous token's set,
// rounded to the nearest feasible number of experts.
func GenerateTrace(c Config, kind string, tokens int, seed int64) ([][][]backend.ExpertRoute, error) {
	if c.Layers <= 0 || c.Experts <= 0 || c.Layers > (1<<22)/c.Experts || c.TopK <= 0 || c.TopK > c.Experts || tokens < 0 {
		return nil, fmt.Errorf("invalid trace geometry")
	}
	var exponent float64
	switch kind {
	case "zipf-0.5":
		exponent = .5
	case "zipf-1.0", "phase":
		exponent = 1
	case "zipf-1.5":
		exponent = 1.5
	case "uniform", "correlated", "scan":
	default:
		return nil, fmt.Errorf("unknown trace distribution %q", kind)
	}
	rng := rand.New(rand.NewSource(seed))
	cdf := make([]float64, c.Experts)
	mass := 0.0
	for i := range cdf {
		mass += math.Pow(float64(i+1), -exponent)
		cdf[i] = mass
	}
	trace := make([][][]backend.ExpertRoute, tokens)
	for i := range trace {
		trace[i] = make([][]backend.ExpertRoute, c.Layers)
	}
	seen := make([]bool, c.Experts)
	for l := 0; l < c.Layers; l++ {
		ranks := rng.Perm(c.Experts)
		for t := range trace {
			if kind == "phase" && t == tokens/2 {
				ranks = rng.Perm(c.Experts)
			}
			rows := make([]backend.ExpertRoute, 0, c.TopK)
			add := func(id int) {
				seen[id] = true
				rows = append(rows, backend.ExpertRoute{Expert: id, Weight: 1 / float32(c.TopK)})
			}
			var prev []backend.ExpertRoute
			if kind == "correlated" && t > 0 {
				prev = trace[t-1][l]
				n := max(int(math.Round(.6*float64(c.TopK))), c.TopK-(c.Experts-c.TopK))
				offset := rng.Intn(c.TopK)
				for i := range n {
					add(prev[(i+offset)%c.TopK].Expert)
				}
				for _, row := range prev {
					seen[row.Expert] = true
				}
			}
			for len(rows) < c.TopK {
				var id int
				switch {
				case kind == "scan":
					id = (t*c.TopK + len(rows)) % c.Experts
				case exponent > 0:
					id = ranks[sort.SearchFloat64s(cdf, rng.Float64()*mass)]
				default:
					id = rng.Intn(c.Experts)
				}
				if !seen[id] {
					add(id)
				}
			}
			trace[t][l] = rows
			for _, group := range [][]backend.ExpertRoute{prev, rows} {
				for _, row := range group {
					seen[row.Expert] = false
				}
			}
		}
	}
	return trace, nil
}

type LayerStats struct{ Routes, HitRoutes, Unique, Hits, TransferBytes uint64 }

// SimResult separates repeated route rows from unique per-layer demands.
type SimResult struct {
	Layers                                                    []LayerStats
	ReservedBytes                                             uint64
	steps                                                     []int
	Tokens                                                    int
	Routes, HitRoutes, Unique, Hits, Evictions, TransferBytes uint64
	cfg                                                       Config
	groups                                                    []simGroup
}

type simGroup struct{ hits, misses int }

// Replay runs sequential decode with a cold cache. A layer's fills complete
// before the next layer starts. All policies use the planner's usable arena,
// after accounting for pinned shared experts and transient scratch.
// Policies are proposed, lru, lfu, static (offline frequency) and belady.
func Replay(c Config, policy string, trace [][][]backend.ExpertRoute) (SimResult, error) {
	p, err := New(c)
	if err != nil {
		return SimResult{}, err
	}
	c = p.cfg
	var base *simCache
	switch policy {
	case "proposed":
	case "lfu", "lru", "belady", "static":
		base = newSimCache(policy, c, len(p.slots))
	default:
		return SimResult{}, fmt.Errorf("unknown replay policy %q", policy)
	}
	for t, layers := range trace {
		if len(layers) != c.Layers {
			return SimResult{}, fmt.Errorf("token %d: expected %d layers", t, c.Layers)
		}
		for l, rows := range layers {
			if len(rows) == 0 || len(rows) > c.TopK {
				return SimResult{}, fmt.Errorf("token %d layer %d: invalid route count", t, l)
			}
			for _, r := range rows {
				if r.Expert < 0 || r.Expert >= c.Experts || math.IsNaN(float64(r.Weight)) || math.IsInf(float64(r.Weight), 0) {
					return SimResult{}, fmt.Errorf("token %d layer %d: invalid route", t, l)
				}
			}
		}
	}
	if policy == "belady" || policy == "static" {
		base.indexFuture(trace)
		if policy == "static" {
			// Offline frequency baseline. Charge cold demand fills even for
			// selected experts and never read unselected weights into a hot slot.
			order := make([]int, len(base.entries))
			for i := range order {
				order[i] = i
			}
			sort.SliceStable(order, func(i, j int) bool { return len(base.entries[order[i]].future) > len(base.entries[order[j]].future) })
			for _, id := range order[:base.capacity] {
				base.entries[id].selected = true
			}
		}
	}
	res := SimResult{Tokens: len(trace), cfg: c, Layers: make([]LayerStats, c.Layers), ReservedBytes: p.ReservedBytes()}
	shapes := make(map[[2]int]int)
	for _, layers := range trace {
		for l, rows := range layers {
			var hits, misses, hitRows, evicted int
			var copied uint64
			if base != nil {
				hits, misses, hitRows, evicted = base.step(l, rows)
				if !c.Unified {
					copied = uint64(misses) * c.ExpertBytes
				}
			} else {
				plan, err := p.PlanDecode(l, rows)
				if err != nil {
					return SimResult{}, err
				}
				for _, a := range plan.Misses {
					if a.Admit && !a.Pending {
						if err := p.Complete(a.Slot, a.Generation); err != nil {
							return SimResult{}, err
						}
					}
				}
				for _, a := range plan.Hits {
					hitRows += len(a.Rows)
				}
				hits, misses, evicted = len(plan.Hits), len(plan.Misses), len(plan.Evict)
				copied = plan.TransferBytes
				if err := p.Release(plan); err != nil {
					return SimResult{}, err
				}
			}
			res.Routes += uint64(len(rows))
			res.HitRoutes += uint64(hitRows)
			res.Unique += uint64(hits + misses)
			res.Hits += uint64(hits)
			res.Evictions += uint64(evicted)
			if copied > math.MaxUint64-res.TransferBytes {
				return SimResult{}, fmt.Errorf("transfer accounting overflow")
			}
			res.TransferBytes += copied
			shape := [2]int{hits, misses}
			i, ok := shapes[shape]
			if !ok {
				i = len(res.groups)
				shapes[shape] = i
				res.groups = append(res.groups, simGroup{hits: hits, misses: misses})
			}
			res.steps = append(res.steps, i)
			layer := &res.Layers[l]
			layer.Routes += uint64(len(rows))
			layer.HitRoutes += uint64(hitRows)
			layer.Unique += uint64(hits + misses)
			layer.Hits += uint64(hits)
			layer.TransferBytes += copied
		}
	}
	return res, nil
}

// simCache is an indexed priority queue. The root is the next victim.
// Belady keeps the nearest future uses, including the option of bypassing
// admission when the current miss would itself be the furthest future use.
type simEntry struct {
	selected                          bool
	id, index, last, freq, next, rows int
	future                            []int
}
type simCache struct {
	policy                   string
	experts, capacity, clock int
	entries                  []simEntry
	queue, active            []*simEntry
}

func newSimCache(policy string, c Config, slots int) *simCache {
	s := &simCache{policy: policy, experts: c.Experts, capacity: slots, entries: make([]simEntry, c.Layers*c.Experts)}
	for i := range s.entries {
		s.entries[i] = simEntry{id: i, index: -1}
	}
	return s
}

func (s *simCache) indexFuture(trace [][][]backend.ExpertRoute) {
	for t, layers := range trace {
		for l, rows := range layers {
			for _, r := range rows {
				e := &s.entries[l*s.experts+r.Expert]
				if len(e.future) == 0 || e.future[len(e.future)-1] != t {
					e.future = append(e.future, t)
				}
			}
		}
	}
}
func (s *simCache) Len() int           { return len(s.queue) }
func (s *simCache) Less(i, j int) bool { return s.colder(s.queue[i], s.queue[j]) }
func (s *simCache) colder(a, b *simEntry) bool {
	switch s.policy {
	case "lfu":
		if a.freq != b.freq {
			return a.freq < b.freq
		}
	case "belady":
		if a.next != b.next {
			return a.next > b.next
		}
	}
	if a.last != b.last {
		return a.last < b.last
	}
	return a.id < b.id
}
func (s *simCache) Swap(i, j int) {
	s.queue[i], s.queue[j] = s.queue[j], s.queue[i]
	s.queue[i].index, s.queue[j].index = i, j
}
func (s *simCache) Push(x any) {
	e := x.(*simEntry)
	e.index = len(s.queue)
	s.queue = append(s.queue, e)
}
func (s *simCache) Pop() any {
	i := len(s.queue) - 1
	e := s.queue[i]
	s.queue = s.queue[:i]
	e.index = -1
	return e
}

func (s *simCache) step(layer int, rows []backend.ExpertRoute) (hits, misses, hitRows, evicted int) {
	s.active = s.active[:0]
	for _, r := range rows {
		e := &s.entries[layer*s.experts+r.Expert]
		if e.rows == 0 {
			s.active = append(s.active, e)
		}
		e.rows++
	}
	// Resolve all hits before admitting a miss, even when rows repeat.
	for _, e := range s.active {
		e.freq += e.rows
		s.clock++
		e.last = s.clock
		if s.policy == "belady" {
			e.future = e.future[1:]
			e.next = math.MaxInt
			if len(e.future) > 0 {
				e.next = e.future[0]*(len(s.entries)/s.experts) + layer
			}
		}
		if e.index >= 0 {
			hits++
			hitRows += e.rows
			heap.Fix(s, e.index)
		} else {
			s.active[misses] = e
			misses++
		}
		e.rows = 0
	}
	for _, e := range s.active[:misses] {
		if s.capacity == 0 || s.policy == "static" && !e.selected {
			continue
		}
		if s.Len() >= s.capacity {
			if s.policy == "belady" && e.next >= s.queue[0].next {
				continue
			}
			heap.Pop(s)
			evicted++
		}
		heap.Push(s, e)
	}
	return
}

// Projection describes synthetic model bandwidth limits, not observed GPU speed.
type Projection struct {
	MedianStepSeconds, P95StepSeconds, ExposedCopySecondsPerToken, CopyOverlapFraction float64
	PCIeBytesPerToken, RouteHitRate, UniqueHitRate, EvictionsPerToken                  float64
	OptimisticTokensPerSecond, ScheduledTokensPerSecond                                float64
}

// Project models decimal GB/s. The optimistic ceiling fully overlaps PCIe and
// expert weight reads. The scheduled ceiling respects each layer's dependencies
// and lane contention. Both omit arithmetic, routing, other layers and launch costs.
func Project(res SimResult, pcieGBps, hbmGBps float64, expertBytes uint64, routesPerToken int) Projection {
	var out Projection
	if res.Tokens <= 0 {
		return out
	}
	n := float64(res.Tokens)
	out.PCIeBytesPerToken = float64(res.TransferBytes) / n
	out.EvictionsPerToken = float64(res.Evictions) / n
	if res.Routes > 0 {
		out.RouteHitRate = float64(res.HitRoutes) / float64(res.Routes)
	}
	if res.Unique > 0 {
		out.UniqueHitRate = float64(res.Hits) / float64(res.Unique)
	}
	if !(hbmGBps > 0) || !(pcieGBps > 0 || res.TransferBytes == 0) || expertBytes == 0 || routesPerToken <= 0 {
		return out
	}
	hbm, link := hbmGBps*1e9, pcieGBps*1e9
	// Replay loads a shared weight bank once even if the token repeated a
	// route. For hand-constructed estimates use the caller's route count.
	reads := float64(routesPerToken)
	if res.Unique > 0 {
		reads = float64(res.Unique) / n
	}
	seconds := float64(expertBytes) * reads / hbm
	if res.TransferBytes > 0 {
		seconds = math.Max(seconds, out.PCIeBytesPerToken/link)
	}
	out.OptimisticTokensPerSecond = 1 / seconds
	durations := make([]float64, len(res.groups))
	for group, g := range res.groups {
		p := Plan{Hits: make([]Assignment, g.hits), Misses: make([]Assignment, g.misses)}
		schedule(res.cfg, &p)
		var lanes [3]float64
		end := make([]float64, len(p.Ops))
		for i, op := range p.Ops {
			start := lanes[op.Lane]
			for _, dep := range op.Wait {
				start = math.Max(start, end[dep])
			}
			var duration float64
			switch op.Kind {
			case CopyGateUp, CopyDown:
				duration = float64(op.Bytes) / link
			case HitGateUp, MissGateUp:
				duration = float64(op.Count) * float64(res.cfg.GateUpBytes) / hbm
			case HitDown, MissDown:
				duration = float64(op.Count) * float64(res.cfg.DownBytes) / hbm
			}
			end[i] = start + duration
			lanes[op.Lane] = end[i]
		}
		durations[group] = end[len(end)-1]
	}
	if len(res.steps) > 0 {
		steps := make([]float64, res.Tokens)
		var elapsed float64
		for i, g := range res.steps {
			steps[i/res.cfg.Layers] += durations[g]
			elapsed += durations[g]
		}
		if elapsed > 0 {
			sort.Float64s(steps)
			out.ScheduledTokensPerSecond = n / elapsed
			out.MedianStepSeconds = (steps[(len(steps)-1)/2] + steps[len(steps)/2]) / 2
			out.P95StepSeconds = steps[int(math.Ceil(.95*n))-1]
			if res.TransferBytes > 0 {
				transfer := out.PCIeBytesPerToken / link
				out.ExposedCopySecondsPerToken = min(transfer, max(0, elapsed/n-float64(expertBytes)*reads/hbm))
				out.CopyOverlapFraction = 1 - out.ExposedCopySecondsPerToken/transfer
			}
		}
	}
	return out
}
