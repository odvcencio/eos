package moecache

import (
	"fmt"
	"math"
	"sort"

	"m31labs.dev/eos/runtime/backend"
)

type entry struct {
	slot            SlotID
	decode, prefill uint32
	last            uint64
}

func (e entry) score() uint64 { return uint64(e.decode) + uint64(min(e.prefill/8, 2)) }

type resident struct {
	Slot
	refs        int
	speculative bool
}

type lease struct {
	owner *Planner
	pins  []pin
}

type pin struct {
	id  SlotID
	gen uint64
}

// Planner is a single-owner scheduler. Submit plans in order on one compute
// lane so that the transient buffers are reused only after the last consumer.
// Completions can arrive out of order. Serialize calls on the host.
type Planner struct {
	cfg          Config
	slots        []resident
	free         []SlotID
	entries      [][]entry
	sizes, quota []int
	steps        []uint64
	seq          uint64
	stats        Stats
	hints        int
}

// New reserves the shared experts and double-buffered transfer space before
// allocating quotas. BudgetBytes is the amount left after KV and workspace.
func New(c Config) (*Planner, error) {
	if c.Layers <= 0 || c.Experts <= 0 || c.TopK <= 0 || c.TopK > c.Experts || c.Layers > (1<<22)/c.Experts ||
		c.SharedExperts < 0 || c.SharedExperts > math.MaxInt/c.Layers || c.TransientSlots < 0 ||
		c.GateUpBytes == 0 || c.DownBytes == 0 || c.GateUpBytes > math.MaxUint64-c.DownBytes ||
		c.GateUpBytes+c.DownBytes != c.ExpertBytes || c.ExpertBytes > math.MaxUint64/uint64(c.Experts) {
		return nil, fmt.Errorf("moecache: invalid dimensions or bank sizes")
	}
	if c.DecayEvery == 0 {
		c.DecayEvery = 256
	}
	if c.RebalanceEvery == 0 {
		c.RebalanceEvery = 512
	}
	if c.MaxMovePerEpoch == 0 {
		c.MaxMovePerEpoch = .02
	}
	if c.AdmitMargin == 0 {
		c.AdmitMargin = .10
	}
	if c.TransientSlots == 0 {
		c.TransientSlots = 2 * c.TopK
	}
	if c.Unified {
		c.TransientSlots = 0
	}
	if c.DecayEvery < 1 || c.RebalanceEvery < 1 || !(c.AdmitMargin >= 0 && c.AdmitMargin <= 1) || !(c.MaxMovePerEpoch > 0 && c.MaxMovePerEpoch <= 1) {
		return nil, fmt.Errorf("moecache: invalid policy")
	}
	total := c.BudgetBytes / c.ExpertBytes
	reserved := uint64(c.Layers*c.SharedExperts) + uint64(c.TransientSlots)
	if total < reserved {
		return nil, fmt.Errorf("moecache: insufficient budget for shared experts and scratch")
	}
	n := int(min(total-reserved, uint64(c.Layers*c.Experts)))
	quota := make([]int, c.Layers)
	if len(c.LayerQuota) == 0 {
		for l := range quota {
			quota[l] = n / c.Layers
			if l < n%c.Layers {
				quota[l]++
			}
		}
	} else {
		if len(c.LayerQuota) != c.Layers {
			return nil, fmt.Errorf("moecache: invalid layer quotas")
		}
		left := n
		for l, q := range c.LayerQuota {
			if q < 0 || q > min(left, c.Experts) {
				return nil, fmt.Errorf("moecache: invalid layer quota")
			}
			quota[l] = q
			left -= q
		}
		if left != 0 {
			return nil, fmt.Errorf("moecache: quotas must partition all available slots")
		}
	}
	c.LayerQuota = append([]int(nil), quota...)
	p := &Planner{cfg: c, quota: quota, sizes: make([]int, c.Layers), steps: make([]uint64, c.Layers), entries: make([][]entry, c.Layers), slots: make([]resident, n), free: make([]SlotID, n)}
	for i := range p.slots {
		p.free[n-i-1] = SlotID(i)
	}
	for l := range p.entries {
		p.entries[l] = make([]entry, c.Experts)
		for i := range p.entries[l] {
			p.entries[l][i].slot = -1
		}
	}
	return p, nil
}

// ResidentBytes includes pinned shared experts and all reserved hot slots.
func (p *Planner) ResidentBytes() uint64 {
	return uint64(len(p.slots)+p.cfg.SharedExperts*p.cfg.Layers) * p.cfg.ExpertBytes
}
func (p *Planner) ReservedBytes() uint64 {
	return p.ResidentBytes() + uint64(p.cfg.TransientSlots)*p.cfg.ExpertBytes
}
func (p *Planner) Stats() Stats       { return p.stats }
func (p *Planner) LayerQuotas() []int { return append([]int(nil), p.quota...) }

// Rebalance by marginal inclusion count per byte. Expert sizes are uniform
// and each layer is visited once per decode step. Move quotas, never weights.
func (p *Planner) rebalance() {
	ranks := make([][]uint64, len(p.entries))
	for l, layer := range p.entries {
		ranks[l] = make([]uint64, len(layer))
		for i, e := range layer {
			ranks[l][i] = e.score()
		}
		r := ranks[l]
		sort.Slice(r, func(i, j int) bool { return r[i] > r[j] })
	}
	moves := max(1, int(float64(len(p.slots))*p.cfg.MaxMovePerEpoch))
	for range moves {
		donor, taker := -1, -1
		for l, n := range p.quota {
			if n > 0 && (donor < 0 || ranks[l][n-1] < ranks[donor][p.quota[donor]-1]) {
				donor = l
			}
			if n < len(ranks[l]) && (taker < 0 || ranks[l][n] > ranks[taker][p.quota[taker]]) {
				taker = l
			}
		}
		if donor < 0 || taker < 0 || ranks[donor][p.quota[donor]-1] >= ranks[taker][p.quota[taker]] {
			break
		}
		p.quota[donor]--
		p.quota[taker]++
	}
}

func (p *Planner) coldest(layer int) SlotID {
	best := SlotID(-1)
	var cold entry
	for _, e := range p.entries[layer] {
		if e.slot < 0 || p.slots[e.slot].State != Ready {
			continue
		}
		if best < 0 || e.score() < cold.score() || e.score() == cold.score() && e.last < cold.last {
			cold = e
			best = e.slot
		}
	}
	return best
}

func (p *Planner) take(k Key, prefill bool) SlotID {
	if n := len(p.free); n > 0 {
		id := p.free[n-1]
		p.free = p.free[:n-1]
		return id
	}
	if prefill || len(p.slots) == 0 {
		return -1
	}
	l := k.Layer
	if p.sizes[l] < p.quota[l] {
		for donor, size := range p.sizes {
			if size > p.quota[donor] {
				if id := p.coldest(donor); id >= 0 {
					return id
				}
			}
		}
	}
	id := p.coldest(l)
	if id < 0 {
		return -1
	}
	old := p.slots[id].Key
	cur, prev := p.entries[l][k.Expert].score(), p.entries[l][old.Expert].score()
	if !p.slots[id].speculative && float64(cur) <= float64(prev)*(1+p.cfg.AdmitMargin) {
		return -1
	}
	return id
}

func (p *Planner) forget(id SlotID) {
	s := &p.slots[id]
	p.entries[s.Key.Layer][s.Key.Expert].slot = -1
	p.sizes[s.Key.Layer]--
	if s.speculative {
		p.hints--
		p.stats.Wasted++
	}
	*s = resident{Slot: Slot{Generation: s.Generation}}
}

func (p *Planner) reserve(id SlotID, k Key, spec bool) Assignment {
	s := &p.slots[id]
	*s = resident{Slot: Slot{Key: k, Generation: s.Generation + 1, State: Loading}, speculative: spec}
	p.entries[k.Layer][k.Expert].slot = id
	p.sizes[k.Layer]++
	return Assignment{Key: k, Slot: id, Generation: s.Generation, Admit: true}
}

// Hint only borrows free space, bounded by one staging group. An in-flight
// fill selected by demand becomes Pending and must be awaited by the caller.
func (p *Planner) Hint(layer int, preds []Prediction) []Assignment {
	if layer < 0 || layer >= len(p.entries) || p.cfg.Unified {
		return nil
	}
	order := append([]Prediction(nil), preds...)
	sort.SliceStable(order, func(i, j int) bool { return order[i].Confidence > order[j].Confidence })
	var out []Assignment
	for _, v := range order {
		if p.hints >= max(1, p.cfg.TransientSlots/2) || len(p.free) == 0 {
			break
		}
		k := v.Key
		if v.Confidence == 0 || k.Layer != layer || k.Expert < 0 || k.Expert >= p.cfg.Experts || p.entries[layer][k.Expert].slot >= 0 {
			continue
		}
		a := p.reserve(p.take(k, false), k, true)
		out = append(out, a)
		p.hints++
		p.stats.Prefetched++
		p.stats.PrefetchBytes += p.cfg.ExpertBytes
	}
	return out
}

func (p *Planner) PlanDecode(layer int, routes []backend.ExpertRoute) (Plan, error) {
	return p.plan(layer, [][]backend.ExpertRoute{routes}, false)
}

func (p *Planner) PlanPrefill(layer int, routes [][]backend.ExpertRoute) (Plan, error) {
	return p.plan(layer, routes, true)
}

func (p *Planner) plan(layer int, rows [][]backend.ExpertRoute, prefill bool) (Plan, error) {
	if layer < 0 || layer >= len(p.entries) || len(rows) == 0 {
		return Plan{}, fmt.Errorf("moecache: invalid layer or empty batch")
	}
	var plan Plan
	var all []Assignment
	index := make(map[int]int)
	for _, rs := range rows {
		if len(rs) == 0 || len(rs) > p.cfg.TopK {
			return Plan{}, fmt.Errorf("moecache: invalid number of routes")
		}
		for _, r := range rs {
			if r.Expert < 0 || r.Expert >= p.cfg.Experts || math.IsNaN(float64(r.Weight)) || math.IsInf(float64(r.Weight), 0) {
				return Plan{}, fmt.Errorf("moecache: invalid route")
			}
			i, ok := index[r.Expert]
			if !ok {
				i = len(all)
				index[r.Expert] = i
				all = append(all, Assignment{Key: Key{layer, r.Expert}, Slot: -1})
			}
			all[i].Rows = append(all[i].Rows, len(plan.Routes))
			plan.Routes = append(plan.Routes, r)
		}
	}
	if !prefill {
		p.steps[layer]++
		if p.steps[layer]%uint64(p.cfg.DecayEvery) == 0 {
			for i := range p.entries[layer] {
				e := &p.entries[layer][i]
				e.decode /= 2
				e.prefill /= 2
			}
		}
	}
	p.seq++
	plan.lease = &lease{owner: p}
	p.stats.Routes += uint64(len(plan.Routes))
	p.stats.Unique += uint64(len(all))
	// Pin the entire working set before choosing any victims. A miss early
	// in the route list must not evict a hit needed later in the same pass.
	for i := range all {
		a := &all[i]
		e := &p.entries[layer][a.Key.Expert]
		if prefill {
			e.prefill = uint32(min(uint64(math.MaxUint32), uint64(e.prefill)+uint64(len(a.Rows))))
		} else {
			if e.decode < math.MaxUint32 {
				e.decode++
			}
			e.last = p.seq
		}
		if e.slot < 0 {
			continue
		}
		s := &p.slots[e.slot]
		a.Slot = e.slot
		a.Generation = s.Generation
		if s.speculative {
			s.speculative = false
			p.hints--
			p.stats.Useful++
		}
		s.refs++
		plan.lease.pins = append(plan.lease.pins, pin{a.Slot, a.Generation})
		if s.State == Loading {
			a.Pending = true
			plan.Misses = append(plan.Misses, *a)
		} else {
			s.State = InUse
			plan.Hits = append(plan.Hits, *a)
			p.stats.Hits++
			p.stats.HitRoutes += uint64(len(a.Rows))
		}
	}
	for _, a := range all {
		if a.Slot >= 0 {
			continue
		}
		if id := p.take(a.Key, prefill); id >= 0 {
			if p.slots[id].State != Free {
				p.forget(id)
				plan.Evict = append(plan.Evict, id)
				p.stats.Evictions++
			}
			fresh := p.reserve(id, a.Key, false)
			fresh.Rows = a.Rows
			a = fresh
			p.slots[id].refs++
			plan.lease.pins = append(plan.lease.pins, pin{id, a.Generation})
			p.stats.Admissions++
		}
		plan.Misses = append(plan.Misses, a)
		if !p.cfg.Unified {
			plan.TransferBytes += p.cfg.ExpertBytes
		}
	}
	p.stats.DemandBytes += plan.TransferBytes
	if !prefill && layer == p.cfg.Layers-1 && p.steps[layer]%uint64(p.cfg.RebalanceEvery) == 0 {
		p.rebalance()
	}
	schedule(p.cfg, &plan)
	return plan, nil
}

func (p *Planner) loading(id SlotID, gen uint64) bool {
	return id >= 0 && int(id) < len(p.slots) && p.slots[id].State == Loading && p.slots[id].Generation == gen
}

// Complete publishes a fill only once both tensor banks are valid.
func (p *Planner) Complete(id SlotID, gen uint64) error {
	if !p.loading(id, gen) {
		return fmt.Errorf("moecache: stale completion")
	}
	s := &p.slots[id]
	s.State = Ready
	if s.refs > 0 {
		s.State = InUse
	}
	return nil
}

// Abort invalidates a failed fill and all dependent plans. Discard those
// plans and release their remaining pins before retrying.
func (p *Planner) Abort(id SlotID, gen uint64) error {
	if !p.loading(id, gen) {
		return fmt.Errorf("moecache: stale abort")
	}
	p.forget(id)
	p.free = append(p.free, id)
	return nil
}

// Release unpins completed work. Generation checks protect replacement
// slots when a late release follows Abort.
func (p *Planner) Release(plan Plan) error {
	if plan.lease == nil || plan.lease.owner != p {
		return fmt.Errorf("moecache: unknown or released plan")
	}
	for _, r := range plan.lease.pins {
		if p.loading(r.id, r.gen) {
			return fmt.Errorf("moecache: transfer still pending")
		}
	}
	for _, r := range plan.lease.pins {
		s := &p.slots[r.id]
		if s.Generation != r.gen || s.State == Free {
			continue
		}
		s.refs--
		if s.refs == 0 {
			s.State = Ready
		}
	}
	plan.lease.owner = nil
	return nil
}
