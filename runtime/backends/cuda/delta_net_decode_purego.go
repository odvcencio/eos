//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"errors"
	"fmt"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

type deltaNetDecodeSession struct {
	model      *ResidentExperts
	state      []uint64
	allocation uint64
	bytes      int
	failed     bool
	indexed    *residentIndexedDecode
	routed     *residentRoutedDecodeState
	draft      *residentDraftState
	mtp        *residentMTPSequence
	dflash              *residentDFlashSession
	noDraft             bool
	fp16Delta           bool
	overlapDFlashCommit bool
	adapter      *residentRecurrentMoELoRA
	adapterIdent backend.RecurrentMoEAdapterIdentity
	turnSlots    [2]residentTurnSlot
}

// StartDeltaNetDecode imports a request's host boundary once. Each sequence
// owns its device history, including when requests share the operator scratch.
func (m *ResidentExperts) StartDeltaNetDecode(state []backend.DeltaNetBoundary) (backend.DeltaNetDecodeSession, error) {
	return m.startDeltaNetDecode(state, false)
}

func (m *ResidentExperts) StartZeroDeltaNetDecode(layers []int) (backend.DeltaNetDecodeSession, error) {
	state := make([]backend.DeltaNetBoundary, len(layers))
	for i, layer := range layers {
		state[i].Layer = layer
	}
	return m.startDeltaNetDecode(state, true)
}

func (m *ResidentExperts) startDeltaNetDecode(state []backend.DeltaNetBoundary, zero bool) (_ backend.DeltaNetDecodeSession, err error) {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	d := m.delta
	if r.lib == 0 || d == nil || len(state) == 0 || len(state) > len(d.layers) {
		return nil, fmt.Errorf("resident DeltaNet decode requires loaded CUDA layers")
	}
	shape := d.shape
	fp16Delta := m.fp16Delta
	recurElemBytes := 4
	if fp16Delta {
		recurElemBytes = 2
	}
	stride := 4*shape.historySize() + recurElemBytes*shape.stateSize()
	s := &deltaNetDecodeSession{
		model:        m,
		state:        make([]uint64, len(d.layers)),
		bytes:        stride * len(state),
		fp16Delta:    fp16Delta,
		adapterIdent: backend.RecurrentMoEAdapterIdentity{ActivatedAtPos: -1},
	}
	seen := make([]bool, len(d.layers))
	for _, layer := range state {
		if layer.Layer < 0 || layer.Layer >= len(d.layers) || d.layers[layer.Layer].qkv == 0 || seen[layer.Layer] ||
			(!zero && (len(layer.Convolution) != shape.historySize() || len(layer.Recurrent) != shape.stateSize())) {
			return nil, fmt.Errorf("invalid DeltaNet decode boundary")
		}
		seen[layer.Layer] = true
	}
	err = r.withContext(func() (err error) {
		if err = routedCUDAError("allocate DeltaNet decode state", r.d.alloc(&s.allocation, uintptr(s.bytes))); err != nil {
			return err
		}
		defer func() {
			if err != nil {
				err = errors.Join(err, routedCUDAError("free incomplete DeltaNet decode state", r.d.free(s.allocation)))
			}
		}()
		if zero {
			if err = routedCUDAError("clear DeltaNet decode state", r.d.memset32(s.allocation, 0, uintptr(s.bytes/4))); err != nil {
				return err
			}
			r.stats.DeltaNetDecodeStateBytesZeroed += uint64(s.bytes)
		} else {
			for i, layer := range state {
				conv := s.allocation + uint64(i*stride)
				recur := conv + uint64(4*shape.historySize())
				if err = r.uploadPrefillVectors(prefillVector{&conv, layer.Convolution}); err != nil {
					return err
				}
				if fp16Delta {
					halfRecur := float32SliceToFP16(layer.Recurrent)
					if err = routedCUDAError("upload FP16 DeltaNet recurrent state", r.d.upload(recur, unsafe.Pointer(unsafe.SliceData(halfRecur)), uintptr(2*len(halfRecur)))); err != nil {
						return err
					}
				} else if err = r.uploadPrefillVectors(prefillVector{&recur, layer.Recurrent}); err != nil {
					return err
				}
			}
			r.stats.DeltaNetDecodeStateBytesUploaded += uint64(s.bytes)
		}
		for i, layer := range state {
			s.state[layer.Layer] = s.allocation + uint64(i*stride)
		}
		r.allocations = append(r.allocations, s.allocation)
		r.stats.TotalDeviceBufferBytes += uint64(s.bytes)
		return nil
	})
	if err != nil {
		return nil, err
	}
	return s, nil
}

func (s *deltaNetDecodeSession) ForwardDeltaNetToken(layer int, dst, input []float32) error {
	r := s.model.r
	r.mu.Lock()
	defer r.mu.Unlock()
	d := s.model.delta
	if r.lib == 0 || s.allocation == 0 || s.failed || layer < 0 || layer >= len(s.state) || s.state[layer] == 0 ||
		len(input) != d.shape.hidden || len(dst) != len(input) {
		return fmt.Errorf("invalid resident DeltaNet decode token")
	}
	started := time.Now()
	err := r.withContext(func() error {
		if err := s.syncPingPongToPrimary(); err != nil {
			return err
		}
		if err := r.uploadPrefillVectors(prefillVector{&d.input, input}); err != nil {
			return err
		}
		conv := s.state[layer]
		recur := conv + uint64(4*d.shape.historySize())
		if err := d.forwardWithPrecision(r, d.layers[layer], 1, d.input, conv, recur, s.fp16Delta); err != nil {
			return err
		}
		return r.readPrefillVectors(prefillVector{&d.output, dst})
	})
	if err != nil {
		s.failed = true
		return err
	}
	r.stats.DeltaNetDecodeCalls++
	r.stats.DeltaNetDecodeNanos += uint64(time.Since(started))
	return nil
}

func (s *deltaNetDecodeSession) PrepareDeltaNetMoE(layer int, streams, mixed, injection []float32) (bool, error) {
	r := s.model.r
	r.mu.Lock()
	defer r.mu.Unlock()
	d, mix := s.model.delta, s.model.residual
	if r.lib == 0 || s.allocation == 0 || s.failed || layer < 0 || layer >= len(s.state) || s.state[layer] == 0 {
		return false, fmt.Errorf("invalid resident DeltaNet decode layer")
	}
	if mix == nil || !mix.hasDecodeKernels() || mix.layers[layer][0].down == 0 || mix.layers[layer][1].down == 0 {
		return false, nil
	}
	width := mix.hidden * mix.streams
	if len(streams) != width || len(mixed) != mix.hidden || len(injection) != mix.streams {
		return false, fmt.Errorf("invalid resident DeltaNet layer buffers")
	}
	started := time.Now()
	err := r.withContext(func() error {
		if err := s.syncPingPongToPrimary(); err != nil {
			return err
		}
		// The block gate workspace is idle during single-token mixing.
		raw := mix.gates
		if err := r.uploadPrefillVectors(prefillVector{&raw, streams}); err != nil {
			return err
		}
		attnGate := mix.mixed + uint64(4*mix.hidden)
		if err := mix.forwardDecode(r, mix.layers[layer][0], raw, mix.mixed, attnGate); err != nil {
			return err
		}
		conv := s.state[layer]
		recur := conv + uint64(4*d.shape.historySize())
		if err := d.forwardWithPrecision(r, d.layers[layer], 1, mix.mixed, conv, recur, s.fp16Delta); err != nil {
			return err
		}
		if err := mix.injectDecode(r, raw, d.output, attnGate); err != nil {
			return err
		}
		mlpInput := raw + uint64(4*width)
		mlpGate := mlpInput + uint64(4*mix.hidden)
		if err := mix.forwardDecode(r, mix.layers[layer][1], raw, mlpInput, mlpGate); err != nil {
			return err
		}
		return r.readPrefillVectors(prefillVector{&raw, mix.layerOutput})
	})
	if err != nil {
		s.failed = true
		return false, err
	}
	copy(streams, mix.layerOutput[:width])
	copy(mixed, mix.layerOutput[width:width+mix.hidden])
	copy(injection, mix.layerOutput[width+mix.hidden:])
	r.stats.DeltaNetDecodeCalls++
	r.stats.ResidualMixBlocks += 2
	r.stats.ResidualMixTokens += 2
	r.stats.QueuedDeltaNetLayers++
	r.stats.QueuedDeltaNetNanos += uint64(time.Since(started))
	return true, nil
}

func (s *deltaNetDecodeSession) Close() error {
	r := s.model.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if (s.allocation == 0 && s.indexed == nil && s.routed == nil) || r.lib == 0 {
		return nil
	}
	return r.withContext(func() error {
		var closeErr error
		for i := range s.turnSlots {
			slot := &s.turnSlots[i]
			if slot.device != 0 {
				if err := r.freePrefillBuffer(slot.device, s.bytes); err != nil {
					return err
				}
			}
			*slot = residentTurnSlot{}
		}
		if s.draft != nil {
			if err := s.closeResidentDraft(); err != nil {
				return err
			}
		}
		if s.mtp != nil {
			if err := s.closeResidentMTP(); err != nil {
				return err
			}
		}
		if s.dflash != nil {
			if err := s.closeResidentDFlash(); err != nil {
				return err
			}
		}
		if s.routed != nil {
			for mode, exec := range s.routed.graphExec {
				if exec == 0 {
					continue
				}
				if err := r.decodeGraphs.release(exec); err != nil {
					return err
				}
				s.routed.graphExec[mode] = 0
			}
			if s.routed.allocation != 0 {
				closeErr = errors.Join(closeErr, r.freePrefillBuffer(s.routed.allocation, s.routed.bytes))
			}
			if closeErr == nil {
				s.routed = nil
			}
		}
		if s.indexed != nil {
			if s.indexed.idxAlloc != 0 {
				if err := r.freePrefillBuffer(s.indexed.idxAlloc, s.indexed.idxBytes); err != nil {
					closeErr = errors.Join(closeErr, err)
				} else {
					s.indexed.idxAlloc = 0
				}
			}
			if err := r.freePrefillBuffer(s.indexed.allocation, s.indexed.bytes); err != nil {
				closeErr = errors.Join(closeErr, err)
			} else if s.indexed.idxAlloc == 0 {
				s.indexed = nil
			}
		}
		if s.allocation != 0 {
			if err := r.freePrefillBuffer(s.allocation, s.bytes); err != nil {
				return errors.Join(closeErr, err)
			}
			s.allocation = 0
		}
		if s.adapter != nil {
			if err := s.adapter.releaseLocked(); err != nil {
				closeErr = errors.Join(closeErr, err)
			}
			s.adapter = nil
		}
		return closeErr
	})
}
