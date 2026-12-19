package mistral

import (
	"fmt"
	"math"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/moecache"
)

// ExpertCacheStats counts packed payload bytes, excluding the page cache,
// metadata and decoder activations. Reads include shared and transient experts.
type ExpertCacheStats struct {
	Reserved  uint64 `json:"reserved_bytes"`
	Read      uint64 `json:"read_bytes"`
	Hits      uint64 `json:"routed_hits"`
	Routes    uint64 `json:"routes"`
	Evictions uint64 `json:"evictions"`
}

type expertPage struct {
	data           []byte
	gate, up, down packedMatrix
}

type expertCache struct {
	planner                              *moecache.Planner
	slots, shared                        []expertPage
	scratch                              expertPage
	active                               map[int]*expertPage
	input, width, gateBytes, expertBytes int
	read                                 uint64
}

// EnableExpertCache gives this decoder a private packed NVFP4 payload budget.
// The shared experts and a reusable scratch expert are reserved first. Payloads
// are read on demand. Setting bytes to zero returns to streaming projections.
func (d *Decoder) EnableExpertCache(bytes uint64) error {
	if bytes == 0 {
		d.cache = nil
		return nil
	}
	if d.gpu != nil || d.nano != nil {
		return fmt.Errorf("mistral: CPU NVFP4 cache requires Small 4 CPU decoder")
	}
	m := d.c.MoE
	input, width := int(d.c.Dim), int(m.HiddenDim)
	gate, err := packedBytes(width, input)
	if err != nil {
		return err
	}
	down, err := packedBytes(input, width)
	if err != nil {
		return err
	}
	if gate > (math.MaxInt-down)/2 {
		return fmt.Errorf("mistral: expert size overflow")
	}
	size := 2*gate + down
	cfg := moecache.Config{Layers: int(d.c.Layers), Experts: int(m.Experts), TopK: int(m.ExpertsPerToken), SharedExperts: int(m.SharedExperts),
		BudgetBytes: bytes, ExpertBytes: uint64(size), GateUpBytes: uint64(2 * gate), DownBytes: uint64(down), TransientSlots: 1}
	p, err := moecache.New(cfg)
	if err != nil {
		return err
	}
	shared := cfg.Layers * cfg.SharedExperts
	count := int(p.ResidentBytes()/cfg.ExpertBytes) - shared
	d.cache = &expertCache{planner: p, slots: make([]expertPage, count), shared: make([]expertPage, shared), active: make(map[int]*expertPage, cfg.TopK), input: input, width: width, gateBytes: gate, expertBytes: size}
	return nil
}

func (d *Decoder) ExpertCacheStats() *ExpertCacheStats {
	c := d.cache
	if c == nil {
		return nil
	}
	st := c.planner.Stats()
	return &ExpertCacheStats{Reserved: c.planner.ReservedBytes(), Read: c.read, Hits: st.Hits, Routes: st.Routes, Evictions: st.Evictions}
}

func (c *expertCache) load(w *Weights, page *expertPage, base string) error {
	if page.data == nil {
		page.data = make([]byte, c.expertBytes)
	}
	n := c.gateBytes
	var err error
	page.gate, err = w.loadPacked(base+".w1", c.width, c.input, page.data[:n])
	if err != nil {
		return err
	}
	page.up, err = w.loadPacked(base+".w3", c.width, c.input, page.data[n:2*n])
	if err != nil {
		return err
	}
	page.down, err = w.loadPacked(base+".w2", c.input, c.width, page.data[2*n:])
	if err == nil {
		c.read += uint64(c.expertBytes)
	}
	return err
}

// pin is synchronous in the CPU reference. Publish a page only after all
// three matrices have loaded. A failed read cancels all unissued fills.
func (c *expertCache) pin(w *Weights, layer int, prefix string, ids []int, weights []float64) (func() error, error) {
	routes := make([]backend.ExpertRoute, len(ids))
	for i, id := range ids {
		routes[i] = backend.ExpertRoute{Expert: id, Weight: float32(weights[i])}
	}
	plan, err := c.planner.PlanDecode(layer, routes)
	if err != nil {
		return nil, err
	}
	release := func() error { return c.planner.Release(plan) }
	clear(c.active)
	for _, a := range plan.Hits {
		c.active[a.Key.Expert] = &c.slots[a.Slot]
	}
	for i, a := range plan.Misses {
		if !a.Admit {
			continue
		}
		page := &c.slots[a.Slot]
		err = c.load(w, page, fmt.Sprintf("%s.experts.%d", prefix, a.Key.Expert))
		if err == nil {
			err = c.planner.Complete(a.Slot, a.Generation)
		}
		if err != nil {
			for _, b := range plan.Misses[i:] {
				if b.Admit {
					_ = c.planner.Abort(b.Slot, b.Generation)
				}
			}
			_ = release()
			return nil, err
		}
		c.active[a.Key.Expert] = page
	}
	return release, nil
}

func (c *expertCache) project(w *Weights, layer, expert int, base, kind string, x []float32) ([]float32, error) {
	page := c.active[expert]
	if expert < 0 {
		page = &c.shared[layer]
		if page.data == nil {
			if err := c.load(w, page, base); err != nil {
				*page = expertPage{}
				return nil, err
			}
		}
	} else if page == nil {
		// Routed visits gate, up and down for each expert consecutively.
		page = &c.scratch
		if kind == "gate" {
			if err := c.load(w, page, base); err != nil {
				return nil, err
			}
		}
	}
	switch kind {
	case "gate":
		return page.gate.project(x)
	case "up":
		return page.up.project(x)
	case "down":
		return page.down.project(x)
	}
	return nil, fmt.Errorf("mistral: unknown projection %q", kind)
}
