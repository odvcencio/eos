//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"math"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

// An indexed kernel takes byte pitches as u32. Zero broadcasts, so check
// the full size before narrowing and bound the last bank address as well.
func (m *ResidentExperts) kudaBank(bank, input, out uint64, rows, cols, pitch int) (kudaQ4Projection, bool) {
	a, ok := kudaQ4Args(bank, input, out, rows, cols)
	if !ok || pitch <= 0 || pitch > math.MaxUint32 || pitch != backend.Q4PageMatrixBytes(rows, cols) ||
		uint64(m.numExperts) > (math.MaxUint64-bank)/uint64(pitch) {
		return kudaQ4Projection{}, false
	}
	return a, true
}

// The TQ3 warp reads two rows at a time, with one register per norm.
// Four groups share an unrolled loop. Only contiguous rotated inputs
// and complete tiles are eligible. Mapped UVA banks use the same layout.
func (m *ResidentExperts) canKudaTQ3(bank, input, out uint64, rows, cols, pitch, step, count int) bool {
	if !m.r.kuda.standalone || (m.tq3 != 1 && m.tq3 != 2) ||
		rows <= 0 || rows%8 != 0 || rows > math.MaxInt32 || cols <= 0 || cols > 2048 || cols%256 != 0 ||
		count <= 0 || count > 65535 || count > m.r.topK || rows > math.MaxUint32/count ||
		(step != 0 && step != cols) || m.numExperts <= 0 || m.numExperts > 65536 ||
		bank == 0 || bank%4 != 0 || input == 0 || input%16 != 0 || out == 0 || out%8 != 0 ||
		m.ids == 0 || m.ids%4 != 0 || m.centroids == 0 || m.centroids%4 != 0 {
		return false
	}
	size := backend.ExpertTQ3.MatrixBytes(rows, cols)
	if m.tq3 == 2 {
		size = tq3CompactBytes(rows, cols)
	}
	return size == pitch && size > 0 && size <= math.MaxUint32 &&
		uint64(m.numExperts) <= (math.MaxUint64-bank)/uint64(size)
}

// The backward pass calls enqueueRouted directly. It needs both projections
// in gateOut to differentiate SwiGLU. Forward only needs the activation.
func (m *ResidentExperts) enqueueLoopedExperts(layer int, input uint64, count int) error {
	r := m.r
	if r.kuda.q4Gate == 0 || m.tq3 != 0 || r.gateSoftcap != 0 || r.upSoftcap != 0 ||
		r.hot != nil && r.hot.layers[layer].bytes != 0 ||
		count <= 0 || count > 65535 || m.numExperts <= 0 || m.numExperts > math.MaxUint32 ||
		m.ids == 0 || m.ids%4 != 0 || r.width <= 0 || r.width > math.MaxInt32/2 || r.width%64 != 0 {
		return m.enqueueRouted(layer, input, count)
	}
	banks := m.banks[layer]
	gate, ok := m.kudaBank(banks[0], input, r.activated, 2*r.width, r.hidden, m.gateBytes)
	if !ok {
		return m.enqueueRouted(layer, input, count)
	}

	// A bank packs both sets of codes, then both sets of scales.
	// Pitch selects an expert. The input is broadcast to every route.
	rows, slots, n := uint32(r.width), uint32(count), uint32(m.numExperts)
	pitch, zero := uint32(m.gateBytes), uint32(0)
	up := gate.codes + uint64(r.width)*uint64(r.hidden)/2
	upScales := gate.scales + uint64(r.width)*uint64(r.hidden/backend.RoutedQ4GroupSize)*4
	ids := m.ids
	if err := r.gpuLaunch(r.kuda.q4Gate, (r.width+3)/4, count, 128,
		unsafe.Pointer(&gate.codes), unsafe.Pointer(&gate.scales), unsafe.Pointer(&up), unsafe.Pointer(&upScales),
		unsafe.Pointer(&gate.input), unsafe.Pointer(&gate.output), unsafe.Pointer(&rows), unsafe.Pointer(&gate.words),
		unsafe.Pointer(&ids), unsafe.Pointer(&slots), unsafe.Pointer(&n),
		unsafe.Pointer(&pitch), unsafe.Pointer(&pitch), unsafe.Pointer(&pitch), unsafe.Pointer(&pitch), unsafe.Pointer(&zero)); err != nil {
		return err
	}
	r.stats.KudaExpertGate = true

	if r.kuda.standalone && r.kuda.q4Indexed != 0 {
		if down, ok := m.kudaBank(banks[1], r.activated, r.partial, r.hidden, r.width, m.downBytes); ok {
			pitch, inputStride := uint32(m.downBytes), uint32(r.width*4)
			if err := r.gpuLaunch(r.kuda.q4Indexed, (r.hidden+3)/4, count, 128,
				unsafe.Pointer(&down.codes), unsafe.Pointer(&down.scales), unsafe.Pointer(&down.input), unsafe.Pointer(&down.output),
				unsafe.Pointer(&down.rows), unsafe.Pointer(&down.words), unsafe.Pointer(&ids), unsafe.Pointer(&slots), unsafe.Pointer(&n),
				unsafe.Pointer(&pitch), unsafe.Pointer(&pitch), unsafe.Pointer(&inputStride)); err != nil {
				return err
			}
			r.stats.KudaExpertDown = true
			return nil
		}
	}
	return m.multiply(banks[1], r.activated, r.partial, r.hidden, r.width, m.downBytes, r.width, count, false)
}
