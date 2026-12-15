//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

const residentLoRADescBytes = 24 // sizeof(RecurrentMoELoRALayerDesc): u64 aPtr, u64 bPtr, f32 scale, i32 rank

type residentRecurrentMoELoRA struct {
	model      *ResidentExperts
	adapterID  string
	digest     string
	allocation uint64 // single contiguous GPU blob: [descTable][aligned BF16 A/B_T payloads]
	bytes      int
	refs       int
	released   bool
}

func (h *residentRecurrentMoELoRA) AdapterID() string { return h.adapterID }
func (h *residentRecurrentMoELoRA) Digest() string    { return h.digest }
func (h *residentRecurrentMoELoRA) DeviceBytes() int  { return h.bytes }

func (h *residentRecurrentMoELoRA) Release() error {
	if h == nil || h.model == nil {
		return nil
	}
	r := h.model.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if h.released {
		return nil
	}
	h.released = true
	return h.releaseLocked()
}

func (h *residentRecurrentMoELoRA) acquireLocked() {
	if h != nil {
		h.refs++
	}
}

func (h *residentRecurrentMoELoRA) releaseLocked() error {
	if h == nil || h.refs <= 0 {
		return nil
	}
	h.refs--
	if h.refs > 0 || h.allocation == 0 {
		return nil
	}
	r := h.model.r
	if r.lib == 0 {
		h.allocation = 0
		return nil
	}
	addr, size := h.allocation, h.bytes
	h.allocation = 0
	return r.withContext(func() error {
		return r.freePrefillBuffer(addr, size)
	})
}

func align16Bytes(n int) int {
	return (n + 15) &^ 15
}

// LoadRecurrentMoELoRA uploads one immutable BF16 RecurrentMoE Needle adapter (restricted Path A:
// DeltaNet linear_attn.out_proj, IndexedAttention self_attn.o_proj, and SharedExpert
// mlp.shared_expert.down_proj) into a single contiguous GPU allocation with a
// coalesced transposed B layout and reference-counted session leases.
func (m *ResidentExperts) LoadRecurrentMoELoRA(weights backend.RecurrentMoELoRAWeights) (_ backend.RecurrentMoELoRAHandle, err error) {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 || len(m.banks) == 0 {
		return nil, fmt.Errorf("CUDA resident workspace is closed")
	}
	numLayers := len(m.banks)
	totalSlots := numLayers * backend.RecurrentMoELoRATargetCount
	seen := make([]bool, totalSlots)

	descBytes := align16Bytes(totalSlots * residentLoRADescBytes)
	payloadBytes := 0
	type packedProj struct {
		slot   int
		rank   int
		inDim  int
		outDim int
		scale  float32
		aOff   int
		bOff   int
		src    backend.RecurrentMoELoRAProjection
	}
	packed := make([]packedProj, 0, len(weights.Projections))

	for idx, p := range weights.Projections {
		if p.Layer < 0 || p.Layer >= numLayers {
			return nil, fmt.Errorf("RecurrentMoE LoRA projection %d invalid layer %d (layers=%d)", idx, p.Layer, numLayers)
		}
		if p.Target < 0 || p.Target >= backend.RecurrentMoELoRATargetCount {
			return nil, fmt.Errorf("RecurrentMoE LoRA projection %d invalid target %d", idx, p.Target)
		}
		if p.Rank < 1 || p.Rank > backend.RecurrentMoELoRAMaxRank {
			return nil, fmt.Errorf("RecurrentMoE LoRA projection %d rank %d out of [1, %d]", idx, p.Rank, backend.RecurrentMoELoRAMaxRank)
		}
		slot := p.Layer*backend.RecurrentMoELoRATargetCount + p.Target
		if seen[slot] {
			return nil, fmt.Errorf("RecurrentMoE LoRA duplicate projection for layer %d target %d", p.Layer, p.Target)
		}
		seen[slot] = true

		var wantIn, wantOut int
		switch p.Target {
		case backend.RecurrentMoELoRATargetAttnOut:
			if m.delta != nil && p.Layer < len(m.delta.layers) && m.delta.layers[p.Layer].output != 0 {
				wantIn = m.delta.shape.valueColumns()
				wantOut = m.delta.shape.hidden
			} else if m.indexed != nil && p.Layer < len(m.indexed.layers) && m.indexed.layers[p.Layer].output != 0 {
				wantIn = m.indexed.shape.output()
				wantOut = m.indexed.shape.hidden
			} else {
				return nil, fmt.Errorf("RecurrentMoE LoRA layer %d attn_out has no loaded DeltaNet or IndexedAttention projection", p.Layer)
			}
		case backend.RecurrentMoELoRATargetSharedDown:
			if m.shared == nil || !m.shared.loaded(p.Layer) {
				return nil, fmt.Errorf("RecurrentMoE LoRA layer %d shared_down has no loaded shared expert", p.Layer)
			}
			wantIn = m.shared.width
			wantOut = r.hidden
		}
		if p.InDim != wantIn || p.OutDim != wantOut {
			return nil, fmt.Errorf("RecurrentMoE LoRA layer %d target %d shape (%d->%d), want (%d->%d)",
				p.Layer, p.Target, p.InDim, p.OutDim, wantIn, wantOut)
		}
		if len(p.A) != p.Rank*p.InDim || len(p.B) != p.OutDim*p.Rank {
			return nil, fmt.Errorf("RecurrentMoE LoRA layer %d target %d payload len (%d,%d), want (%d,%d)",
				p.Layer, p.Target, len(p.A), len(p.B), p.Rank*p.InDim, p.OutDim*p.Rank)
		}
		scale := p.Scale
		if math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) {
			return nil, fmt.Errorf("RecurrentMoE LoRA layer %d target %d non-finite scale", p.Layer, p.Target)
		}

		aOff := descBytes + payloadBytes
		payloadBytes += align16Bytes(2 * p.Rank * p.InDim)
		bOff := descBytes + payloadBytes
		payloadBytes += align16Bytes(2 * p.Rank * p.OutDim)
		packed = append(packed, packedProj{
			slot:   slot,
			rank:   p.Rank,
			inDim:  p.InDim,
			outDim: p.OutDim,
			scale:  scale,
			aOff:   aOff,
			bOff:   bOff,
			src:    p,
		})
	}

	totalBytes := descBytes + payloadBytes
	var allocation uint64
	err = r.withContext(func() (err error) {
		if m.loraDownQ8 == 0 {
			if err := r.loadPrefillKernels(
				prefillKernel{"eos_rmoe_lora_down_q8", &m.loraDownQ8},
				prefillKernel{"eos_rmoe_lora_down_f32", &m.loraDownF32},
				prefillKernel{"eos_rmoe_lora_up_bf16", &m.loraUpBF16},
			); err != nil {
				return err
			}
		}
		if err = routedCUDAError("allocate RecurrentMoE LoRA adapter", r.d.alloc(&allocation, uintptr(totalBytes))); err != nil {
			return err
		}
		defer func() {
			if err != nil {
				err = errors.Join(err, routedCUDAError("free incomplete RecurrentMoE LoRA adapter", r.d.free(allocation)))
			}
		}()

		hostBuf := make([]byte, totalBytes)
		for _, pp := range packed {
			dOff := pp.slot * residentLoRADescBytes
			binary.LittleEndian.PutUint64(hostBuf[dOff+0:], allocation+uint64(pp.aOff))
			binary.LittleEndian.PutUint64(hostBuf[dOff+8:], allocation+uint64(pp.bOff))
			binary.LittleEndian.PutUint32(hostBuf[dOff+16:], math.Float32bits(pp.scale))
			binary.LittleEndian.PutUint32(hostBuf[dOff+20:], uint32(pp.rank))

			// Pack A row-major [rank, inDim] (coalesced along inDim).
			aDst := hostBuf[pp.aOff:]
			for i, v := range pp.src.A {
				binary.LittleEndian.PutUint16(aDst[2*i:], v)
			}
			// Pack B transposed [rank, outDim] (coalesced along outDim).
			bDst := hostBuf[pp.bOff:]
			for o := range pp.outDim {
				for rk := range pp.rank {
					v := pp.src.B[o*pp.rank+rk]
					binary.LittleEndian.PutUint16(bDst[2*(rk*pp.outDim+o):], v)
				}
			}
		}
		if err = routedCUDAError("upload RecurrentMoE LoRA adapter", r.d.upload(allocation, unsafe.Pointer(&hostBuf[0]), uintptr(totalBytes))); err != nil {
			return err
		}
		r.allocations = append(r.allocations, allocation)
		r.stats.TotalDeviceBufferBytes += uint64(totalBytes)
		return nil
	})
	if err != nil {
		return nil, err
	}

	return &residentRecurrentMoELoRA{
		model:      m,
		adapterID:  weights.AdapterID,
		digest:     weights.Digest,
		allocation: allocation,
		bytes:      totalBytes,
		refs:       1,
	}, nil
}

// AdapterIdentity returns the immutable Activated LoRA provenance bound to this session.
func (s *deltaNetDecodeSession) AdapterIdentity() backend.RecurrentMoEAdapterIdentity {
	r := s.model.r
	r.mu.Lock()
	defer r.mu.Unlock()
	return s.adapterIdent
}

// ActivateAdapter binds a resident RecurrentMoE LoRA handle to this session at atPos.
// Once activated, recurrent DeltaNet/KV/PLE state depends on this adapter, so
// switching to a different adapter or deactivating on the same session is rejected.
func (s *deltaNetDecodeSession) ActivateAdapter(raw backend.RecurrentMoELoRAHandle, atPos int) error {
	m := s.model
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 || s.failed || s.allocation == 0 {
		return fmt.Errorf("cannot activate adapter on closed or failed RecurrentMoE CUDA session")
	}
	if raw == nil {
		if s.adapterIdent.Active {
			return fmt.Errorf("cannot deactivate adapter %q on session with mutated recurrent state", s.adapterIdent.AdapterID)
		}
		return nil
	}
	h, ok := raw.(*residentRecurrentMoELoRA)
	if !ok || h == nil || h.model != m || h.allocation == 0 || h.refs <= 0 {
		return fmt.Errorf("invalid or released RecurrentMoE CUDA LoRA handle")
	}
	if s.adapterIdent.Active {
		if s.adapter == h || (s.adapterIdent.Digest != "" && s.adapterIdent.Digest == h.digest) {
			return nil
		}
		return fmt.Errorf("cannot switch session adapter from %q to %q; clone from pre-activation prefix instead", s.adapterIdent.AdapterID, h.adapterID)
	}
	h.acquireLocked()
	s.adapter = h
	s.adapterIdent = backend.RecurrentMoEAdapterIdentity{
		AdapterID:      h.adapterID,
		Digest:         h.digest,
		ActivatedAtPos: atPos,
		Active:         true,
	}
	if s.mtp != nil {
		s.mtp.anchored = false
	}
	return nil
}

func (m *ResidentExperts) enqueueBatchLoRAQ8(xQuant, xScales, output, slotTables, mid uint64, targetIdx, inDim, outDim, batch int) error {
	r := m.r
	tIdx, inD, outD := int32(targetIdx), int32(inDim), int32(outDim)
	if err := r.gpuLaunch(m.loraDownQ8, backend.RecurrentMoELoRAMaxRank, batch, 256,
		unsafe.Pointer(&xQuant), unsafe.Pointer(&xScales), unsafe.Pointer(&slotTables),
		unsafe.Pointer(&mid), unsafe.Pointer(&tIdx), unsafe.Pointer(&inD)); err != nil {
		return err
	}
	return r.gpuLaunch(m.loraUpBF16, (outDim+255)/256, batch, 256,
		unsafe.Pointer(&mid), unsafe.Pointer(&slotTables), unsafe.Pointer(&output),
		unsafe.Pointer(&tIdx), unsafe.Pointer(&outD))
}

func (m *ResidentExperts) enqueueBatchLoRAF32(x, tokGate, output, slotTables, mid uint64, targetIdx, inDim, outDim, batch int) error {
	r := m.r
	tIdx, inD, outD := int32(targetIdx), int32(inDim), int32(outDim)
	if err := r.gpuLaunch(m.loraDownF32, backend.RecurrentMoELoRAMaxRank, batch, 256,
		unsafe.Pointer(&x), unsafe.Pointer(&tokGate), unsafe.Pointer(&slotTables),
		unsafe.Pointer(&mid), unsafe.Pointer(&tIdx), unsafe.Pointer(&inD)); err != nil {
		return err
	}
	return r.gpuLaunch(m.loraUpBF16, (outDim+255)/256, batch, 256,
		unsafe.Pointer(&mid), unsafe.Pointer(&slotTables), unsafe.Pointer(&output),
		unsafe.Pointer(&tIdx), unsafe.Pointer(&outD))
}
