package eosruntime

import (
	"fmt"
	"slices"
	"strings"

	"m31labs.dev/eos/runtime/backend"
)

// Attaches needle adapter.
func (m *LoopedMoEDecoder) AttachNeedle(needle *MoENeedleV3) error {
	if m == nil {
		return fmt.Errorf("nil looped MoE decoder")
	}
	if needle == nil {
		return fmt.Errorf("nil v3 needle")
	}
	geom := ComputeLoopedGeometryHash(m.cfg)
	for _, cand := range []string{needle.Spec.GeometryHash, needle.Spec.NeedleSpec.BaseGeometryHash} {
		if cand != "" && !strings.EqualFold(cand, geom) {
			return fmt.Errorf("needle geometry hash mismatch")
		}
	}
	specCopy := needle.Spec
	v3SyncSpec(&specCopy)
	attached := make([]attachedLoRAProj, 0, len(needle.Weights.Projections))
	biasMap := make(map[int][][]float32)
	for _, p := range needle.Weights.Projections {
		if p.Target != "" && !backend.ValidMoENeedleTarget(p.Target) {
			return fmt.Errorf("invalid needle target %q", p.Target)
		}
		ap := attachedLoRAProj{proj: p, scale: v3ProjScaleForSpec(p, specCopy)}
		if p.Rank > 0 {
			aF, bF, err := v3ProjF32AB(p)
			if err != nil {
				return err
			}
			ap.a = append([]float32(nil), aF...)
			ap.b = append([]float32(nil), bF...)
			ap.proj.AF32 = append([]float32(nil), aF...)
			ap.proj.BF32 = append([]float32(nil), bF...)
		}
		attached = append(attached, ap)
		if p.Target == backend.MoETargetRouterBias && len(p.BiasDelta) > 0 {
			// CUDA and Metal add all applicable deltas in adapter order.
			// Copy a shared delta once and share it between layer lists.
			delta := slices.Clone(p.BiasDelta)
			if p.Layer < 0 {
				for layer := range biasMap {
					if layer >= 0 {
						biasMap[layer] = append(biasMap[layer], delta)
					}
				}
				biasMap[-1] = append(biasMap[-1], delta)
			} else {
				if _, ok := biasMap[p.Layer]; !ok {
					biasMap[p.Layer] = slices.Clone(biasMap[-1])
				}
				biasMap[p.Layer] = append(biasMap[p.Layer], delta)
			}
		}
	}
	m.needleMu.Lock()
	defer m.needleMu.Unlock()
	var handle backend.MoELoRAHandle
	if m.gpuActive && m.deviceExec != nil {
		weights := needle.Weights
		if weights.AdapterID == "" {
			weights.AdapterID = specCopy.ID
		}
		if weights.Digest == "" {
			weights.Digest = needle.PayloadSHA256
		}
		if weights.InferenceClass == "" {
			weights.InferenceClass = string(specCopy.InferenceClass)
		}
		h, err := m.deviceExec.LoadLoopedLoRA(weights)
		if err != nil {
			return err
		}
		if err := m.deviceExec.SetActiveLoopedLoRA(h); err != nil {
			_ = h.Release()
			return err
		}
		handle = h
	}
	oldHandle := m.needleHandle
	m.needle = needle
	m.attachedSpec = specCopy
	m.attachedLoRA = attached
	m.routerBiasByLayer = biasMap
	m.needleHandle = handle
	m.needlePaused, m.needleSyncNeeded = false, false
	if oldHandle != nil {
		_ = oldHandle.Release()
	}
	return nil
}

// setNeedleActive switches between the installed adapter and base weights
// without re-uploading either. The serving slot serializes whole requests.
func (m *LoopedMoEDecoder) setNeedleActive(active bool) error {
	m.needleMu.Lock()
	defer m.needleMu.Unlock()
	if m.needle == nil {
		return fmt.Errorf("no looped MoE needle installed")
	}
	if !m.needleSyncNeeded && m.needlePaused == !active {
		return nil
	}
	if m.needleHandle != nil {
		var handle backend.MoELoRAHandle
		if active {
			handle = m.needleHandle
		}
		if err := m.deviceExec.SetActiveLoopedLoRA(handle); err != nil {
			// A device can switch handles before refreshing router biases.
			// Require an explicit refresh before the next generation.
			m.needleSyncNeeded = true
			return fmt.Errorf("switch looped MoE needle: %w", err)
		}
	}
	m.needlePaused, m.needleSyncNeeded = !active, false
	return nil
}

// Detaches needle adapter.
func (m *LoopedMoEDecoder) DetachNeedle() error {
	if m == nil {
		return fmt.Errorf("nil looped MoE decoder")
	}
	m.needleMu.Lock()
	defer m.needleMu.Unlock()
	oldHandle := m.needleHandle
	m.needle = nil
	m.needleHandle = nil
	m.needlePaused, m.needleSyncNeeded = false, false
	m.attachedLoRA = nil
	m.routerBiasByLayer = nil
	m.attachedSpec = MoENeedleV3Spec{}
	if oldHandle == nil {
		return nil
	}
	var retErr error
	if m.gpuActive && m.deviceExec != nil {
		if err := m.deviceExec.SetActiveLoopedLoRA(nil); err != nil {
			retErr = err
		}
	}
	if err := oldHandle.Release(); err != nil && retErr == nil {
		retErr = err
	}
	return retErr
}

func (m *LoopedMoEDecoder) hasRouterBiasDelta(layer int) bool {
	if m == nil || m.needlePaused || len(m.routerBiasByLayer) == 0 {
		return false
	}
	if _, ok := m.routerBiasByLayer[layer]; ok {
		return true
	}
	_, ok := m.routerBiasByLayer[-1]
	return ok
}

func (m *LoopedMoEDecoder) routerBiasForLayer(state *LoopedMoEState, layer int, base []float32) []float32 {
	if m == nil || !m.hasRouterBiasDelta(layer) {
		return base
	}
	deltas, ok := m.routerBiasByLayer[layer]
	if !ok {
		deltas = m.routerBiasByLayer[-1]
	}
	scr := m.ensureScratch(state)
	buf := scr.routerBiasBuf
	if len(buf) < len(base) {
		buf = make([]float32, len(base))
		scr.routerBiasBuf = buf
	}
	copy(buf, base)
	for _, delta := range deltas {
		// CUDA and Metal ignore the whole delta if the expert counts differ.
		if len(delta) != len(base) {
			continue
		}
		for i := range delta {
			buf[i] += delta[i]
		}
	}
	return buf[:len(base)]
}

func (m *LoopedMoEDecoder) applyLoRA(state *LoopedMoEState, layer int, target backend.MoENeedleTarget, x, dst []float32) {
	if m == nil || m.needlePaused || len(dst) == 0 || len(x) == 0 {
		return
	}
	for idx := range m.attachedLoRA {
		ap := &m.attachedLoRA[idx]
		p := ap.proj
		if p.Target != target || len(ap.a) == 0 || len(ap.b) == 0 {
			continue
		}
		if target != backend.MoETargetVocabHead && p.Layer >= 0 && p.Layer != layer {
			continue
		}
		if len(x) != p.InDim {
			continue
		}
		outDim := p.OutDim
		if target == backend.MoETargetVocabHead {
			if len(dst) < outDim {
				outDim = len(dst)
			}
		} else if len(dst) != outDim {
			continue
		}
		if outDim > len(dst) {
			outDim = len(dst)
		}
		rank := p.Rank
		if rank <= 0 {
			continue
		}
		var mid []float32
		if state != nil && state.scratch != nil && len(state.scratch.loraMid) >= rank {
			mid = state.scratch.loraMid[:rank]
		} else {
			mid = make([]float32, rank)
			if state != nil && state.scratch != nil {
				state.scratch.loraMid = mid
			}
		}
		for k := 0; k < rank; k++ {
			var dot float32
			row := ap.a[k*p.InDim : (k+1)*p.InDim]
			for j := 0; j < p.InDim; j++ {
				dot += row[j] * x[j]
			}
			mid[k] = dot
		}
		scale := ap.scale
		for r := 0; r < outDim; r++ {
			var dot float32
			row := ap.b[r*rank : (r+1)*rank]
			for k := 0; k < rank; k++ {
				dot += row[k] * mid[k]
			}
			dst[r] += scale * dot
		}
	}
}
