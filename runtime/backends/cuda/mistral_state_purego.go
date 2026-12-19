//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"errors"
	"fmt"
	"math"
	"unsafe"

	"m31labs.dev/eos/runtime/backends/internal/mistralops"
)

type mistralState struct {
	attention, delta uintptr
	layers           map[int]*mistralLayer
	input            []float32
}

type mistralGeometry struct {
	heads, dim, extra, capacity, steps int
}

type mistralLayer struct {
	shape mistralGeometry
	ptr   uint64
	next  int
	rows  int // allocated attention rows, independent of the logical cursor
	bytes int // requested allocation size, excluding driver overhead
}

// MistralStateBytes reports current allocation sizes, including spare KV rows.
func (p *MistralProjector) MistralStateBytes() (kv, recurrent uint64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, l := range p.state.layers {
		if l.shape.steps == 0 {
			kv += uint64(l.bytes)
		} else {
			recurrent += uint64(l.bytes)
		}
	}
	return kv, recurrent
}

func (p *MistralProjector) initState() error {
	r := p.r
	p.state.layers = make(map[int]*mistralLayer)
	if err := routedCUDAError("Mistral attention kernel", r.d.function(&p.state.attention, r.module, "eos_mistral_attention")); err != nil {
		return err
	}
	return routedCUDAError("Mistral delta kernel", r.d.function(&p.state.delta, r.module, "eos_mistral_delta"))
}

// Attention stores one shared KV row and returns [heads,dim]. With extra
// rotary channels the value is the latent prefix of the key. A nil selection
// attends to the whole prefix, including the newly supplied position.
func (p *MistralProjector) Attention(layer, pos, capacity, heads, dim, extra int, scale float32, q, k, v []float32, positions []int) ([]float32, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if err := mistralops.ValidateAttention(layer, pos, capacity, heads, dim, extra, scale, q, k, v, positions); err != nil {
		return nil, err
	}
	if extra > 0 {
		v = nil
	}
	x := append(p.state.input[:0], q...)
	x = append(x, k...)
	x = append(x, v...)
	// Pack int32 indices verbatim after the FP32 input for one host transfer.
	for _, index := range positions {
		x = append(x, math.Float32frombits(uint32(index)))
	}
	p.state.input = x
	shape := mistralGeometry{heads: heads, dim: dim, extra: extra, capacity: capacity}
	at, d, e, count := int32(pos), int32(dim), int32(extra), int32(len(positions))
	return p.runState(layer, pos, shape, heads*dim, p.state.attention, heads, 256,
		unsafe.Pointer(&at), unsafe.Pointer(&d), unsafe.Pointer(&e), unsafe.Pointer(&count), unsafe.Pointer(&scale))
}

// Delta updates the recurrent state once per token and returns [heads,valueDim].
// Keys and values use step-major order. Position zero starts a fresh sequence.
func (p *MistralProjector) Delta(layer, pos, heads, keyDim, valueDim, steps int, q, k, v, beta, decay []float32) ([]float32, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if err := mistralops.ValidateDelta(layer, pos, heads, keyDim, valueDim, steps, q, k, v, beta, decay); err != nil {
		return nil, err
	}
	x := append(p.state.input[:0], q...)
	x = append(x, k...)
	x = append(x, v...)
	x = append(x, beta...)
	p.state.input = append(x, decay...)
	shape := mistralGeometry{heads: heads, dim: keyDim, extra: valueDim, steps: steps}
	at, h, kd, vd, st := int32(pos), int32(heads), int32(keyDim), int32(valueDim), int32(steps)
	n := heads * valueDim
	return p.runState(layer, pos, shape, n, p.state.delta, (n+3)/4, 128,
		unsafe.Pointer(&at), unsafe.Pointer(&h), unsafe.Pointer(&kd), unsafe.Pointer(&vd), unsafe.Pointer(&st))
}

// ensureStorage keeps the fixed delta matrix separate from the growing KV
// cache. The projector holds its mutex and has the CUDA context current.
func (slot *mistralLayer) ensureStorage(r *RoutedQ4, pos int) error {
	s := slot.shape
	if s.steps > 0 {
		if slot.ptr != 0 {
			return nil
		}
		n := s.heads * s.dim * s.extra * 4
		if err := r.allocate(&slot.ptr, n, true); err != nil {
			return err
		}
		slot.bytes = n
		return nil
	}
	if pos < slot.rows {
		return nil
	}
	rowBytes := (s.dim + s.extra) * 4
	if s.extra == 0 {
		rowBytes = 2 * s.dim * 4
	}
	rows := min(s.capacity, max(128, pos+1, slot.rows+slot.rows/2))
	var ptr uint64
	if err := r.allocate(&ptr, rows*rowBytes, true); err != nil {
		return err
	}
	if slot.ptr != 0 {
		// Each cache row is contiguous. Keep the old allocation and cursor
		// available for retry until both the copy and release succeed.
		err := routedCUDAError("grow Mistral KV cache", r.d.copy(ptr, slot.ptr, uintptr(pos*rowBytes)))
		if err == nil {
			err = r.freePrefillBuffer(slot.ptr, slot.rows*rowBytes)
		}
		if err != nil {
			return errors.Join(err, r.freePrefillBuffer(ptr, rows*rowBytes))
		}
	}
	slot.ptr, slot.rows, slot.bytes = ptr, rows, rows*rowBytes
	return nil
}

// runState owns the per-layer cursor under p.mu. A failed update may already
// have modified device memory, so only a reset may follow such an error.
func (p *MistralProjector) runState(layer, pos int, shape mistralGeometry, outputs int, kernel uintptr, blocks, threads int, args ...unsafe.Pointer) ([]float32, error) {
	r := p.r
	if r == nil || kernel == 0 {
		return nil, fmt.Errorf("Mistral state unavailable")
	}
	slot := p.state.layers[layer]
	if slot == nil {
		slot = &mistralLayer{shape: shape}
	}
	if slot.shape != shape || pos != 0 && (pos > slot.next || shape.steps > 0 && pos != slot.next) {
		return nil, fmt.Errorf("incompatible Mistral state geometry or position for layer %d", layer)
	}
	out := make([]float32, outputs)
	err := r.withContext(func() error {
		if err := slot.ensureStorage(r, pos); err != nil {
			return err
		}
		if p.state.layers[layer] == nil {
			p.state.layers[layer] = slot
		}
		x := p.state.input
		if err := routedCUDAError("upload Mistral state input", r.d.upload(p.x, unsafe.Pointer(&x[0]), uintptr(len(x)*4))); err != nil {
			return err
		}
		params := []unsafe.Pointer{unsafe.Pointer(&slot.ptr), unsafe.Pointer(&p.x), unsafe.Pointer(&p.y)}
		slot.next = -1
		if err := r.gpuLaunch(kernel, blocks, 1, threads, append(params, args...)...); err != nil {
			return err
		}
		return routedCUDAError("download Mistral state output", r.d.download(unsafe.Pointer(&out[0]), p.y, uintptr(len(out)*4)))
	})
	if err != nil {
		return nil, err
	}
	if err := mistralops.Check(out); err != nil {
		return nil, err
	}
	slot.next = pos + 1
	return out, nil
}
