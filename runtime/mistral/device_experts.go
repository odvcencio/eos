package mistral

import (
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/moecache"
)

type splitJoinExecutor interface {
	PinHost(n int) (unsafe.Pointer, []byte, error)
	FreeHost(ptr unsafe.Pointer)
	ExecutePlanRaw(plan moecache.Plan, x []float32, scale float32, guPtrs, dnPtrs []unsafe.Pointer, guBytes, dnBytes [][]byte, gains [][3]float32) ([]float32, error)
	Close()
}

// One bank holds all the projections of an expert. Admit and evict them
// together. A hit later in this layer must survive every earlier miss.
type expertBank struct {
	planner *moecache.Planner
	dma     splitJoinExecutor
	dmaPins []unsafe.Pointer
	dmaBufs [][]byte
	slots   [][3]gpuWeight
	staging []byte
	layers  map[int]int
	parts   []matrixPart
	// Only one batch may own the staging buffer and per-route slots.
	fills      []expertFill
	order      []int
	busy       bool
	size, topK int
	upBytes    int
	mx         bool
}

type matrixPart struct {
	suffix                  string
	rows, cols, start, size int
}

func (d *Decoder) initExpertBank(limit uint64) error {
	b := &d.gpu.bank
	c, m := d.c, d.c.MoE
	b.topK = int(m.ExpertsPerToken)
	b.mx = d.nano != nil
	layers, dim, width, block := int(c.Layers), int(c.Dim), int(m.HiddenDim), 16
	if b.mx {
		dim, block = int(m.LatentDim), 32
		b.layers = make(map[int]int)
		for _, l := range d.nano {
			if l.shortcut {
				b.layers[l.index] = len(b.layers)
			}
		}
		layers = len(b.layers)
	}
	add := func(suffix string, rows, cols int) error {
		if rows < 1 || cols < 1 || cols > projectionBytes/4 || rows > deviceTileBytes/((cols+1)/2+(cols+block-1)/block) {
			return fmt.Errorf("mistral: oversized GPU expert projection")
		}
		size := rows * ((cols+1)/2 + (cols+block-1)/block)
		b.parts = append(b.parts, matrixPart{suffix, rows, cols, b.size, size})
		b.size += size
		return nil
	}
	if err := add(".w1", width, dim); err != nil {
		return err
	}
	if !b.mx {
		if err := add(".w3", width, dim); err != nil {
			return err
		}
	}
	up := uint64(b.size)
	b.upBytes = b.size
	if err := add(".w2", dim, width); err != nil {
		return err
	}
	useDMA := false
	if !b.mx && os.Getenv("EOS_MISTRAL_SPLIT_JOIN") != "0" && limit >= uint64(4*b.topK)*uint64(b.size) {
		p, perr := moecache.New(moecache.Config{
			Layers: layers, Experts: int(m.Experts), TopK: b.topK,
			ExpertBytes: uint64(b.size), GateUpBytes: up, DownBytes: uint64(b.size) - up,
			BudgetBytes: limit, TransientSlots: 2 * b.topK, Unified: false,
		})
		if perr == nil {
			resSlots := int(p.ResidentBytes() / uint64(b.size))
			format := 3
			clamp := float32(0)
			if b.mx {
				format = 4
				clamp = float32(c.SquaredReLUTanhClampScale)
			}
			exec, derr := openSplitJoin(d.gpu.Device, format, dim, width, b.topK, resSlots, 2*b.topK, clamp)
			if derr == nil && exec != nil {
				b.planner = p
				b.dma = exec
				b.slots = make([][3]gpuWeight, resSlots)
				b.dmaPins = make([]unsafe.Pointer, b.topK)
				b.dmaBufs = make([][]byte, b.topK)
				for i := 0; i < b.topK; i++ {
					if ptr, slice, ferr := exec.PinHost(b.size); ferr == nil {
						b.dmaPins[i] = ptr
						b.dmaBufs[i] = slice
					}
				}
				useDMA = true
			}
		}
	}
	if !useDMA {
		// The projector already owns a transient slot outside the resident
		// budget. Use the planner's no-transfer-reservation mode on both devices.
		p, err := moecache.New(moecache.Config{Layers: layers, Experts: int(m.Experts), TopK: b.topK, ExpertBytes: uint64(b.size), GateUpBytes: up, DownBytes: uint64(b.size) - up, BudgetBytes: limit, Unified: true})
		if err != nil {
			return err
		}
		b.planner = p
		b.slots = make([][3]gpuWeight, p.ResidentBytes()/uint64(b.size))
	}
	return nil
}

// runSplitJoin executes the entire top-K routed expert pass in one split-join
// CUDA DAG call (overlapped H2D copies + resident compute + miss compute).
func (a *deviceBatch) runSplitJoin(w *Weights, x []float32, scale float32) ([]float32, error) {
	b := &a.g.bank
	if b.dma == nil {
		return nil, nil
	}
	nMiss := len(a.plan.Misses)
	guPtrs := make([]unsafe.Pointer, nMiss)
	dnPtrs := make([]unsafe.Pointer, nMiss)
	guBytes := make([][]byte, nMiss)
	dnBytes := make([][]byte, nMiss)
	gains := make([][3]float32, nMiss)
	for i, miss := range a.plan.Misses {
		e := &a.entries[miss.Rows[0]]
		if e.done != nil {
			<-e.done
		} else {
			if i < len(b.dmaBufs) && b.dmaBufs[i] != nil {
				e.data = b.dmaBufs[i]
			} else {
				e.data = make([]byte, b.size)
			}
			e.err = b.read(w, e)
		}
		if e.err != nil {
			return nil, e.err
		}
		guBytes[i] = e.data[:b.upBytes]
		dnBytes[i] = e.data[b.upBytes:b.size]
		gains[i] = e.gain
		if i < len(b.dmaPins) && b.dmaPins[i] != nil && len(e.data) == b.size && &e.data[0] == (*byte)(b.dmaPins[i]) {
			guPtrs[i] = b.dmaPins[i]
			dnPtrs[i] = unsafe.Add(b.dmaPins[i], b.upBytes)
		}
	}
	out, err := b.dma.ExecutePlanRaw(a.plan, x, scale, guPtrs, dnPtrs, guBytes, dnBytes, gains)
	if err != nil {
		return nil, err
	}
	for _, miss := range a.plan.Misses {
		e := &a.entries[miss.Rows[0]]
		if e.Admit {
			if cerr := b.planner.Complete(e.Slot, e.Generation); cerr != nil {
				return nil, cerr
			}
			e.Admit = false
			a.g.stats.ExpertBytes += uint64(b.size)
		}
		a.g.stats.Uploaded += uint64(b.size)
	}
	a.g.stats.Projections += uint64(len(a.plan.Routes))
	return out, nil
}

// Launch disk reads only for the exact top-k misses. The GPU consumes hits
// first. A miss joins only its own read, and final sums use router order.
type deviceBatch struct {
	g         *accelerator
	plan      moecache.Plan
	selection tokenSelection
	entries   []expertFill
}
type expertFill struct {
	moecache.Assignment
	base string
	slot *[3]gpuWeight
	data []byte
	gain [3]float32
	done chan struct{}
	err  error
}

func (g *accelerator) beginExperts(w *Weights, layer int, prefix string, scores, bias []float32) (*deviceBatch, error) {
	b := &g.bank
	if b.busy {
		return nil, fmt.Errorf("mistral: previous expert batch still active")
	}
	if b.mx {
		i, ok := b.layers[layer]
		if !ok {
			return nil, fmt.Errorf("mistral: unknown Nano expert layer %d", layer)
		}
		layer = i
	}
	if len(scores) < b.topK || b.mx && len(bias) != len(scores) || !finiteVector(scores) || !finiteVector(bias) {
		return nil, fmt.Errorf("mistral: invalid GPU router input")
	}
	ids, weights := routedTopK(scores, bias, b.topK)
	routes := make([]backend.ExpertRoute, len(ids))
	for i, id := range ids {
		routes[i] = backend.ExpertRoute{Expert: id, Weight: float32(weights[i])}
	}
	plan, err := b.planner.PlanDecode(layer, routes)
	if err != nil {
		return nil, err
	}
	if b.fills == nil {
		b.fills = make([]expertFill, b.topK)
		b.order = make([]int, 0, b.topK)
	}
	b.busy = true
	a := &deviceBatch{g: g, plan: plan, selection: tokenSelection{ids: ids, weights: weights, order: b.order}, entries: b.fills}
	g.stats.ExpertHits += uint64(len(plan.Hits) * len(b.parts))
	g.stats.ExpertMisses += uint64(len(plan.Misses) * len(b.parts))
	g.stats.Evictions += uint64(len(plan.Evict))
	for _, hit := range plan.Hits {
		a.selection.order = append(a.selection.order, hit.Rows[0])
		a.entries[hit.Rows[0]] = expertFill{Assignment: hit, slot: &b.slots[hit.Slot]}
	}
	// Reserve at most one 64 MiB window per decoder. Larger top-k sets
	// reuse one additional expert buffer synchronously for their tail.
	n := min(len(plan.Misses), 16, (64<<20)/b.size)
	if cap(b.staging) < n*b.size {
		b.staging = make([]byte, n*b.size)
	}
	for i, miss := range plan.Misses {
		a.selection.order = append(a.selection.order, miss.Rows[0])
		e := &a.entries[miss.Rows[0]]
		*e = expertFill{Assignment: miss, base: fmt.Sprintf("%s.experts.%d", strings.TrimSuffix(prefix, "."), miss.Key.Expert)}
		if miss.Admit {
			e.slot = &b.slots[miss.Slot]
		}
		if i < n {
			if b.dma != nil && i < len(b.dmaBufs) && b.dmaBufs[i] != nil {
				e.data = b.dmaBufs[i]
			} else {
				e.data = b.staging[i*b.size : (i+1)*b.size]
			}
			e.done = make(chan struct{})
			go func() { defer close(e.done); e.err = b.read(w, e) }()
		}
	}
	return a, nil
}

func (b *expertBank) read(w *Weights, e *expertFill) error {
	var src [3]packedSource
	contiguous := true
	for i, p := range b.parts {
		name := e.base + p.suffix
		var err error
		if b.mx {
			src[i], err = w.mxSource(name, p.rows, p.cols)
		} else {
			var gain [4]byte
			src[i], err = w.packedSource(name, p.rows, p.cols, gain[:])
		}
		if err != nil {
			return err
		}
		s, start := src[i], src[0].codes
		e.gain[i] = s.multiplier
		if s.codes.file != start.file || s.scales.file != start.file || s.codes.offset != start.offset+int64(p.start) || s.scales.offset != s.codes.offset+int64(p.rows*s.codes.shape[1]) {
			contiguous = false
		}
	}
	if contiguous {
		_, err := src[0].codes.file.ReadAt(e.data, src[0].codes.offset)
		return err
	}
	for i, p := range b.parts {
		payload := e.data[p.start : p.start+p.size]
		split := p.rows * src[i].codes.shape[1]
		if err := src[i].readRows(0, payload[:split], payload[split:]); err != nil {
			return err
		}
	}
	return nil
}

func (a *deviceBatch) project(w *Weights, id int, kind string, x []float32) ([]float32, error) {
	// Router IDs are distinct and top-k is small (4 or 10). Indexing by
	// router row avoids a map and separate heap object for each expert.
	row := slices.Index(a.selection.ids, id)
	if row < 0 || row >= len(a.entries) {
		return nil, fmt.Errorf("mistral: unknown or released GPU expert")
	}
	g, e := a.g, &a.entries[row]
	b := &g.bank
	idx, format := 0, 3
	if b.mx {
		format = 4
	}
	if kind == "down" {
		idx = len(b.parts) - 1
	} else if kind == "up" && !b.mx {
		idx = 1
	}
	p := b.parts[idx]
	if len(x) != p.cols {
		return nil, fmt.Errorf("mistral: invalid expert request")
	}
	if e.Slot >= 0 && !e.Admit {
		return g.apply(&e.slot[idx], p.rows, p.cols, 1, x)
	}
	if idx == 0 {
		if e.done != nil {
			<-e.done
		} else {
			e.data = g.buffer(b.size)
			e.err = b.read(w, e)
		}
		if e.err != nil {
			return nil, e.err
		}
	}
	dst := &g.scratch
	if e.slot != nil {
		dst = &e.slot[idx]
	}
	fresh := dst.size == 0
	if err := g.transfer(dst, weightKey{e.base + p.suffix, 0}, e.data[p.start:p.start+p.size], format, e.gain[idx]); err != nil {
		return nil, err
	}
	if e.slot == nil {
		g.stats.ScratchBytes = uint64(p.size)
	} else if fresh {
		g.stats.ExpertBytes += uint64(p.size)
	}
	out, err := g.apply(dst, p.rows, p.cols, 1, x)
	if err == nil && e.Admit && kind == "down" {
		err = b.planner.Complete(e.Slot, e.Generation)
		if err == nil {
			e.Admit = false
		}
	}
	return out, err
}

// Reads borrow the decoder's host buffers, including on decode failure.
func (a *deviceBatch) finish() error {
	if a.entries == nil {
		return nil
	}
	var err error
	for i := range a.entries {
		e := &a.entries[i]
		if e.done != nil {
			<-e.done
		}
		if e.Admit {
			err = errors.Join(err, a.g.bank.planner.Abort(e.Slot, e.Generation))
		}
	}
	err = errors.Join(err, a.g.bank.planner.Release(a.plan))
	clear(a.entries)
	a.entries = nil
	a.g.bank.busy = false
	return err
}
