package eosruntime

import (
	"fmt"
	"math"
	"strings"
)

// Cache storage precision.
type LoopedKVFormat string

const (
	// Full precision cache.
	LoopedKVFP32 LoopedKVFormat = "fp32"
	// Eight bit cache.
	LoopedKVQ8 LoopedKVFormat = "q8"
	// Four bit cache.
	LoopedKVQ4 LoopedKVFormat = "q4"
)

// Parses cache precision string.
func ParseLoopedKVFormat(raw string) (LoopedKVFormat, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", "fp32", "f32", "float32":
		return LoopedKVFP32, nil
	case "q8", "int8":
		return LoopedKVQ8, nil
	case "q4", "int4":
		return LoopedKVQ4, nil
	default:
		return "", fmt.Errorf("unsupported KV format %q (want fp32, q8, or q4)", raw)
	}
}

func loopedKVFormatOrDefault(f LoopedKVFormat) LoopedKVFormat {
	if f == "" {
		return LoopedKVFP32
	}
	parsed, err := ParseLoopedKVFormat(string(f))
	if err != nil {
		return LoopedKVFP32
	}
	return parsed
}

// Holds per-slot cache rings.
type LoopedKVSlotSet struct {
	format LoopedKVFormat
	rings  []*loopedKVRing
}

func newLoopedKVSlotSet(format LoopedKVFormat, rings []*loopedKVRing) *LoopedKVSlotSet {
	return &LoopedKVSlotSet{format: loopedKVFormatOrDefault(format), rings: rings}
}

// Returns ring for slot.
func (s *LoopedKVSlotSet) Ring(slot int) *loopedKVRing {
	if s == nil || slot < 0 || slot >= len(s.rings) {
		return nil
	}
	return s.rings[slot]
}

// Reports ring count.
func (s *LoopedKVSlotSet) Len() int {
	if s == nil {
		return 0
	}
	return len(s.rings)
}

// Reports cache precision.
func (s *LoopedKVSlotSet) Format() LoopedKVFormat {
	if s == nil {
		return LoopedKVFP32
	}
	return s.format
}

func (s *LoopedKVSlotSet) snapshotAll() []*loopedKVSnapshot {
	if s == nil {
		return nil
	}
	out := make([]*loopedKVSnapshot, len(s.rings))
	for i, r := range s.rings {
		out[i] = r.snapshotKV()
	}
	return out
}

func (s *LoopedKVSlotSet) restoreAll(snaps []*loopedKVSnapshot) {
	if s == nil {
		return
	}
	for i, snap := range snaps {
		if i < len(s.rings) {
			s.rings[i].restoreKV(snap)
		}
	}
}

type loopedKVSnapshot struct {
	visitCount int
	count      int
	posCache   []int
	keysF      []float32
	valsF      []float32
	keysQ8     []int8
	valsQ8     []int8
	keysQ4     []byte
	valsQ4     []byte
	kScales    []float32
	vScales    []float32
}

type loopedKVRing struct {
	format     LoopedKVFormat
	capacity   int
	heads      int
	kvHeads    int
	headDim    int
	dim        int
	visitCount int
	count      int
	posCache   []int
	keysF      []float32
	valsF      []float32
	keysQ8     []int8
	valsQ8     []int8
	keysQ4     []byte
	valsQ4     []byte
	kScales    []float32
	vScales    []float32
	scores     []float64
	included   []bool
}

func newLoopedKVRing(format LoopedKVFormat, capacity, heads, kvHeads, headDim int) *loopedKVRing {
	if capacity < 0 {
		capacity = 0
	}
	if heads <= 0 {
		heads = 1
	}
	if kvHeads <= 0 {
		kvHeads = 1
	}
	if headDim < 0 {
		headDim = 0
	}
	r := &loopedKVRing{format: loopedKVFormatOrDefault(format), capacity: capacity, heads: heads, kvHeads: kvHeads, headDim: headDim, dim: kvHeads * headDim}
	if capacity > 0 {
		r.posCache = make([]int, capacity)
		for i := range r.posCache {
			r.posCache[i] = -1
		}
		r.scores = make([]float64, capacity)
		r.included = make([]bool, capacity)
	}
	return r
}

func (r *loopedKVRing) ensureStorage() {
	if r == nil || r.capacity <= 0 || r.dim <= 0 {
		return
	}
	if r.posCache == nil {
		r.posCache = make([]int, r.capacity)
		for i := range r.posCache {
			r.posCache[i] = -1
		}
	}
	if r.scores == nil || len(r.scores) < r.capacity {
		r.scores = make([]float64, r.capacity)
	}
	if r.included == nil || len(r.included) < r.capacity {
		r.included = make([]bool, r.capacity)
	}
	switch r.format {
	case LoopedKVQ8:
		if r.keysQ8 == nil {
			r.keysQ8 = make([]int8, r.capacity*r.dim)
			r.valsQ8 = make([]int8, r.capacity*r.dim)
			r.kScales = make([]float32, r.capacity*r.kvHeads)
			r.vScales = make([]float32, r.capacity*r.kvHeads)
		}
	case LoopedKVQ4:
		if r.keysQ4 == nil {
			per := (r.dim + 1) / 2
			r.keysQ4 = make([]byte, r.capacity*per)
			r.valsQ4 = make([]byte, r.capacity*per)
			r.kScales = make([]float32, r.capacity*r.kvHeads)
			r.vScales = make([]float32, r.capacity*r.kvHeads)
		}
	default:
		if r.keysF == nil {
			r.keysF = make([]float32, r.capacity*r.dim)
			r.valsF = make([]float32, r.capacity*r.dim)
		}
	}
}

func (r *loopedKVRing) resetKV() {
	if r == nil {
		return
	}
	r.visitCount = 0
	r.count = 0
	for i := range r.posCache {
		r.posCache[i] = -1
	}
}

func (r *loopedKVRing) appendKV(pos int, k, v []float32) {
	if r == nil || r.capacity <= 0 || r.dim <= 0 {
		return
	}
	r.ensureStorage()
	idx := r.visitCount % r.capacity
	switch r.format {
	case LoopedKVQ8:
		r.appendQ8Locked(idx, k, v)
	case LoopedKVQ4:
		r.appendQ4Locked(idx, k, v)
	default:
		kDst := r.keysF[idx*r.dim : (idx+1)*r.dim]
		vDst := r.valsF[idx*r.dim : (idx+1)*r.dim]
		copy(kDst, k)
		for i := len(k); i < len(kDst); i++ {
			kDst[i] = 0
		}
		copy(vDst, v)
		for i := len(v); i < len(vDst); i++ {
			vDst[i] = 0
		}
	}
	if idx < len(r.posCache) {
		r.posCache[idx] = pos
	}
	r.visitCount++
	if r.count < r.capacity {
		r.count++
	}
}

func (r *loopedKVRing) appendQ8Locked(idx int, k, v []float32) {
	for h := 0; h < r.kvHeads; h++ {
		start := h * r.headDim
		end := start + r.headDim
		if start >= len(r.keysQ8) {
			return
		}
		if end > r.dim {
			end = r.dim
		}
		base := idx*r.dim + start
		var kMax, vMax float32
		for c := start; c < end; c++ {
			if c < len(k) {
				if a := float32(math.Abs(float64(k[c]))); a > kMax {
					kMax = a
				}
			}
			if c < len(v) {
				if a := float32(math.Abs(float64(v[c]))); a > vMax {
					vMax = a
				}
			}
		}
		var kScale, vScale float32
		if kMax > 0 {
			kScale = kMax / 127
		}
		if vMax > 0 {
			vScale = vMax / 127
		}
		r.kScales[idx*r.kvHeads+h] = kScale
		r.vScales[idx*r.kvHeads+h] = vScale
		for c := start; c < end; c++ {
			off := base + (c - start)
			if c < len(k) && kScale > 0 {
				q := int(math.Round(float64(k[c] / kScale)))
				if q > 127 {
					q = 127
				} else if q < -127 {
					q = -127
				}
				r.keysQ8[off] = int8(q)
			} else {
				r.keysQ8[off] = 0
			}
			if c < len(v) && vScale > 0 {
				q := int(math.Round(float64(v[c] / vScale)))
				if q > 127 {
					q = 127
				} else if q < -127 {
					q = -127
				}
				r.valsQ8[off] = int8(q)
			} else {
				r.valsQ8[off] = 0
			}
		}
	}
}

func (r *loopedKVRing) appendQ4Locked(idx int, k, v []float32) {
	per := (r.dim + 1) / 2
	kBase := idx * per
	vBase := idx * per
	for i := 0; i < per; i++ {
		r.keysQ4[kBase+i] = 0x88
		r.valsQ4[vBase+i] = 0x88
	}
	for h := 0; h < r.kvHeads; h++ {
		start := h * r.headDim
		end := start + r.headDim
		if end > r.dim {
			end = r.dim
		}
		var kMax, vMax float32
		for c := start; c < end; c++ {
			if c < len(k) {
				if a := float32(math.Abs(float64(k[c]))); a > kMax {
					kMax = a
				}
			}
			if c < len(v) {
				if a := float32(math.Abs(float64(v[c]))); a > vMax {
					vMax = a
				}
			}
		}
		var kScale, vScale float32
		if kMax > 0 {
			kScale = kMax / 7
		}
		if vMax > 0 {
			vScale = vMax / 7
		}
		r.kScales[idx*r.kvHeads+h] = kScale
		r.vScales[idx*r.kvHeads+h] = vScale
		for c := start; c < end; c++ {
			if c < len(k) && kScale > 0 {
				q := int(math.Round(float64(k[c] / kScale)))
				if q > 7 {
					q = 7
				} else if q < -7 {
					q = -7
				}
				nib := byte(q+8) & 0x0f
				posByte := kBase + c/2
				if c%2 == 0 {
					r.keysQ4[posByte] = (r.keysQ4[posByte] & 0xf0) | nib
				} else {
					r.keysQ4[posByte] = (r.keysQ4[posByte] & 0x0f) | (nib << 4)
				}
			}
			if c < len(v) && vScale > 0 {
				q := int(math.Round(float64(v[c] / vScale)))
				if q > 7 {
					q = 7
				} else if q < -7 {
					q = -7
				}
				nib := byte(q+8) & 0x0f
				posByte := vBase + c/2
				if c%2 == 0 {
					r.valsQ4[posByte] = (r.valsQ4[posByte] & 0xf0) | nib
				} else {
					r.valsQ4[posByte] = (r.valsQ4[posByte] & 0x0f) | (nib << 4)
				}
			}
		}
	}
}

func (r *loopedKVRing) kValue(entryIdx, col int) float32 {
	if r == nil || col < 0 || col >= r.dim || entryIdx < 0 || entryIdx >= r.capacity {
		return 0
	}
	switch r.format {
	case LoopedKVQ8:
		if r.headDim <= 0 || entryIdx*r.kvHeads+col/r.headDim >= len(r.kScales) {
			return 0
		}
		off := entryIdx*r.dim + col
		if off >= len(r.keysQ8) {
			return 0
		}
		return float32(r.keysQ8[off]) * r.kScales[entryIdx*r.kvHeads+col/r.headDim]
	case LoopedKVQ4:
		if r.headDim <= 0 || entryIdx*r.kvHeads+col/r.headDim >= len(r.kScales) {
			return 0
		}
		per := (r.dim + 1) / 2
		off := entryIdx*per + col/2
		if off >= len(r.keysQ4) {
			return 0
		}
		b := r.keysQ4[off]
		var nib int
		if col%2 == 0 {
			nib = int(b & 0x0f)
		} else {
			nib = int(b >> 4)
		}
		return float32(nib-8) * r.kScales[entryIdx*r.kvHeads+col/r.headDim]
	default:
		off := entryIdx*r.dim + col
		if off < 0 || off >= len(r.keysF) {
			return 0
		}
		return r.keysF[off]
	}
}

func (r *loopedKVRing) vValue(entryIdx, col int) float32 {
	if r == nil || col < 0 || col >= r.dim || entryIdx < 0 || entryIdx >= r.capacity {
		return 0
	}
	switch r.format {
	case LoopedKVQ8:
		if r.headDim <= 0 || entryIdx*r.kvHeads+col/r.headDim >= len(r.vScales) {
			return 0
		}
		off := entryIdx*r.dim + col
		if off >= len(r.valsQ8) {
			return 0
		}
		return float32(r.valsQ8[off]) * r.vScales[entryIdx*r.kvHeads+col/r.headDim]
	case LoopedKVQ4:
		if r.headDim <= 0 || entryIdx*r.kvHeads+col/r.headDim >= len(r.vScales) {
			return 0
		}
		per := (r.dim + 1) / 2
		off := entryIdx*per + col/2
		if off >= len(r.valsQ4) {
			return 0
		}
		b := r.valsQ4[off]
		var nib int
		if col%2 == 0 {
			nib = int(b & 0x0f)
		} else {
			nib = int(b >> 4)
		}
		return float32(nib-8) * r.vScales[entryIdx*r.kvHeads+col/r.headDim]
	default:
		off := entryIdx*r.dim + col
		if off < 0 || off >= len(r.valsF) {
			return 0
		}
		return r.valsF[off]
	}
}

func (r *loopedKVRing) attendRingKV(q, rel, sinks []float32, pos int, slidingWindowEff int, relProj []float32, dRel int, relExtent int, out []float32) {
	for i := range out {
		out[i] = 0
	}
	if r == nil || r.capacity <= 0 || r.count <= 0 || r.dim <= 0 || r.heads <= 0 || r.kvHeads <= 0 || r.headDim <= 0 {
		return
	}
	if len(r.scores) < r.capacity {
		r.scores = make([]float64, r.capacity)
	}
	if len(r.included) < r.capacity {
		r.included = make([]bool, r.capacity)
	}
	group := r.heads / r.kvHeads
	if group <= 0 {
		group = 1
	}
	attnScale := 1.0
	if r.headDim > 0 {
		attnScale = 1 / math.Sqrt(float64(r.headDim))
	}
	startVisit := r.visitCount - r.count
	for headIdx := 0; headIdx < r.heads; headIdx++ {
		kh := headIdx / group
		if kh >= r.kvHeads {
			kh = r.kvHeads - 1
		}
		if kh < 0 {
			kh = 0
		}
		qStart := headIdx * r.headDim
		maxScore := 0.0
		hasScore := false
		if headIdx < len(sinks) {
			maxScore = float64(sinks[headIdx])
			hasScore = true
		}
		for i := 0; i < r.count; i++ {
			r.scores[i] = 0
			r.included[i] = false
		}
		for ci := 0; ci < r.count; ci++ {
			visit := startVisit + ci
			idx := visit % r.capacity
			if idx < 0 {
				idx += r.capacity
			}
			entryPos := 0
			if idx < len(r.posCache) {
				entryPos = r.posCache[idx]
			}
			dist := pos - entryPos
			if slidingWindowEff > 0 && dist >= slidingWindowEff {
				continue
			}
			var dot float64
			kStart := kh * r.headDim
			for j := 0; j < r.headDim; j++ {
				qi := qStart + j
				if qi >= 0 && qi < len(q) {
					dot += float64(q[qi]) * float64(r.kValue(idx, kStart+j))
				}
			}
			score := dot * attnScale
			if dist >= 0 && dist < relExtent && dRel > 0 {
				var rdot float64
				rStart := headIdx * dRel
				for j := 0; j < dRel; j++ {
					ri := rStart + j
					projIdx := j*relExtent + dist
					if ri >= 0 && ri < len(rel) && projIdx >= 0 && projIdx < len(relProj) {
						rdot += float64(rel[ri]) * float64(relProj[projIdx])
					}
				}
				score += rdot
			}
			r.scores[ci] = score
			r.included[ci] = true
			if !hasScore || score > maxScore {
				maxScore = score
				hasScore = true
			}
		}
		if !hasScore {
			continue
		}
		var denom float64
		if headIdx < len(sinks) {
			denom += math.Exp(float64(sinks[headIdx]) - maxScore)
		}
		for ci := 0; ci < r.count; ci++ {
			if r.included[ci] {
				denom += math.Exp(r.scores[ci] - maxScore)
			}
		}
		if denom == 0 || math.IsInf(denom, 0) || math.IsNaN(denom) {
			continue
		}
		for ci := 0; ci < r.count; ci++ {
			if !r.included[ci] {
				continue
			}
			visit := startVisit + ci
			idx := visit % r.capacity
			if idx < 0 {
				idx += r.capacity
			}
			w := math.Exp(r.scores[ci]-maxScore) / denom
			vStart := kh * r.headDim
			for j := 0; j < r.headDim; j++ {
				oi := qStart + j
				if oi >= 0 && oi < len(out) {
					out[oi] += float32(w) * r.vValue(idx, vStart+j)
				}
			}
		}
	}
}

func (r *loopedKVRing) snapshotKV() *loopedKVSnapshot {
	if r == nil {
		return &loopedKVSnapshot{}
	}
	return &loopedKVSnapshot{visitCount: r.visitCount, count: r.count, posCache: append([]int(nil), r.posCache...), keysF: append([]float32(nil), r.keysF...), valsF: append([]float32(nil), r.valsF...), keysQ8: append([]int8(nil), r.keysQ8...), valsQ8: append([]int8(nil), r.valsQ8...), keysQ4: append([]byte(nil), r.keysQ4...), valsQ4: append([]byte(nil), r.valsQ4...), kScales: append([]float32(nil), r.kScales...), vScales: append([]float32(nil), r.vScales...)}
}

func (r *loopedKVRing) restoreKV(snap *loopedKVSnapshot) {
	if r == nil || snap == nil {
		return
	}
	r.visitCount = snap.visitCount
	r.count = snap.count
	if snap.posCache != nil {
		r.posCache = append([]int(nil), snap.posCache...)
	} else if r.posCache == nil && r.capacity > 0 {
		r.posCache = make([]int, r.capacity)
		for i := range r.posCache {
			r.posCache[i] = -1
		}
	}
	r.keysF = append([]float32(nil), snap.keysF...)
	r.valsF = append([]float32(nil), snap.valsF...)
	r.keysQ8 = append([]int8(nil), snap.keysQ8...)
	r.valsQ8 = append([]int8(nil), snap.valsQ8...)
	r.keysQ4 = append([]byte(nil), snap.keysQ4...)
	r.valsQ4 = append([]byte(nil), snap.valsQ4...)
	r.kScales = append([]float32(nil), snap.kScales...)
	r.vScales = append([]float32(nil), snap.vScales...)
	if r.scores == nil && r.capacity > 0 {
		r.scores = make([]float64, r.capacity)
		r.included = make([]bool, r.capacity)
	}
}

func (m *LoopedMoEDecoder) effectiveMaxContextLen() int {
	if m != nil && m.maxContextLen > 0 {
		return m.maxContextLen
	}
	return 4096
}

func (m *LoopedMoEDecoder) kvCapacityForSlot(slot int) int {
	if m == nil {
		return 4096
	}
	phys := m.physicalLayerForSlot(slot)
	sliding := false
	relExtent := 0
	if phys >= 0 && phys < len(m.layers) {
		sliding = m.layers[phys].sliding
		relExtent = m.layers[phys].relExtent
	} else {
		_, _, _, relExtent, sliding = m.cfg.LayerGeometry(phys)
	}
	if sliding {
		capacity := m.cfg.slidingWindowSize()
		if capacity <= 0 {
			capacity = relExtent
		}
		if capacity <= 0 {
			capacity = m.effectiveMaxContextLen()
		}
		return capacity
	}
	return m.effectiveMaxContextLen()
}

func (m *LoopedMoEDecoder) buildKVSlotSet(count int) *LoopedKVSlotSet {
	if m == nil {
		return newLoopedKVSlotSet(LoopedKVFP32, nil)
	}
	if count < 0 {
		count = 0
	}
	rings := make([]*loopedKVRing, count)
	for slot := 0; slot < count; slot++ {
		phys := m.physicalLayerForSlot(slot)
		heads := 0
		kvHeads := 0
		headDim := 0
		if phys >= 0 && phys < len(m.layers) {
			lw := &m.layers[phys]
			heads = lw.heads
			kvHeads = lw.kvHeads
			headDim = lw.headDim
		} else {
			heads, kvHeads, headDim, _, _ = m.cfg.LayerGeometry(phys)
		}
		rings[slot] = newLoopedKVRing(m.kvFormat, m.kvCapacityForSlot(slot), heads, kvHeads, headDim)
	}
	return newLoopedKVSlotSet(m.kvFormat, rings)
}
