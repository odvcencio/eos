//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"unsafe"
)

func (p *q4DecodePager) bank(layer, window int) int {
	if p.pipeline == 0 || p.groupTokens <= 1 {
		return 0
	}
	// On publication of window N, the GPU may still be copying N-1.
	// Use N+1's bank for the early read. Its last owner, N-2, finished
	// before publication. Reserve a distinct first bank for prediction.
	if p.staging() {
		bank := window % 3
		if bank == 0 && p.predictor != nil && layer&1 != 0 {
			return 3
		}
		return bank
	}
	// Odd windows share bank one. With prediction enabled, consecutive
	// layers have separate even-window banks (zero and two).
	if p.predictor != nil && window&1 == 0 {
		return (layer & 1) * 2
	}
	return window & 1
}

// Both Kuda planners retain each resolved page for the whole group.
// Duplicate routes share a slot, so a layer can request at most one
// fill per expert. Bound launches without reading the plan back.
func (m *ResidentExperts) q4FillWindows(tokens int) uint32 {
	return uint32(min(tokens, (m.numExperts+7)/8))
}

// A plan lists missing pages in token order. After copying four windows
// the first four tokens must be resident, even if all 32 routes missed.
// Their slots stay protected until the whole group has been consumed.
func (p *q4DecodePager) enqueuePipeline(m *ResidentExperts, layer, tokens int, ids, input, weights, out uint64) error {
	r, d, g := m.r, m.paged.device, m.r.decodeGraphs
	if tokens != p.groupTokens || layer < 0 || layer >= len(m.banks) {
		return fmt.Errorf("invalid Q4 pipeline of %d tokens at layer %d", tokens, layer)
	}
	if err := m.launchQ4Plan(layer, ids, d.slots, tokens*8, 8, layer == 0 && d.populated == 0); err != nil {
		return err
	}
	index, count := uint32(layer), uint32(tokens*8)
	const prefix = 4
	staged := p.staging()
	if staged {
		if err := p.splitRoutes(m, layer, prefix*8); err != nil {
			return err
		}
	}
	// Keep captured batch decode on its original stream. Only ordinary
	// prefill can borrow the auxiliary stream and its two events.
	windows := m.q4FillWindows(tokens)
	fork := windows > prefix && p.prefill && tokens >= 2*prefix && r.launchStream == 0 && g != nil && g.pagedAux && g.auxStream != 0
	for step := uint32(0); step <= windows; step++ {
		if err := r.gpuLaunch(p.pipeline, 1, 1, 1, unsafe.Pointer(&d.requests), unsafe.Pointer(&p.window),
			unsafe.Pointer(&p.addr), unsafe.Pointer(&index), unsafe.Pointer(&count), unsafe.Pointer(&step)); err != nil {
			return err
		}
		if step == 0 {
			continue
		}
		if err := p.copyPages(m, p.window, p.bank(layer, int(step)-1)); err != nil {
			return err
		}
		if fork && step == prefix {
			p.forks++
			if err := g.fork(r, func() error {
				if staged {
					// Include every route using an already resident slot or
					// one of the first 32 fills, including duplicate routes.
					return m.projectDeviceQ4(input, p.masks, tokens)
				}
				return m.batchDeviceQ4(input, weights, out, d.slots, prefix)
			}); err != nil {
				return err
			}
		}
	}
	slots := d.slots
	if fork {
		// Wait for the early projections before reusing scratch or reducing.
		if err := g.joinOn(r.launchStream); err != nil {
			return err
		}
		if staged {
			// Both masks use original route indices. Their writes are
			// disjoint. Sum just once in the original token/expert order.
			late := p.masks + uint64(count)*4
			return m.batchDeviceQ4(input, weights, out, late, tokens)
		}
		delta := uint64(prefix * r.hidden * 4)
		input += delta
		out += delta
		weights += prefix * 8 * 4
		slots += prefix * 8 * 4
		tokens -= prefix
	}
	return m.batchDeviceQ4(input, weights, out, slots, tokens)
}
