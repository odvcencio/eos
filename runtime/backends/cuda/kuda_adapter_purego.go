//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"strings"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

// Keep one bounded staging buffer per workspace. Training replaces the
// adapter after every step, so there can be hundreds of small tensors.
const kudaLoRAPackBytes = 1 << 20

type loopedLoRATensor struct {
	dst  *uint64
	data []byte
}

func loopedLoRATensorOf[T float32 | uint16](dst *uint64, src []T) loopedLoRATensor {
	return loopedLoRATensor{dst, unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(src))), len(src)*int(unsafe.Sizeof(src[0])))}
}

// Validate the whole adapter before making any device allocations. The
// projection array must stay fixed because both the index and the upload
// list point into it. The handle never retains caller-owned payloads.
func (h *loopedLoRAHandleImpl) prepareTensors(projs []backend.MoELoRAProjection) ([]loopedLoRATensor, error) {
	h.projs = make([]loopedLoRAProjDev, len(projs))
	h.byKey = make(map[loopedLoRAKey]*loopedLoRAProjDev, len(projs))
	tensors := make([]loopedLoRATensor, 0, 2*len(projs))
	for i, src := range projs {
		if !backend.ValidMoENeedleTarget(src.Target) {
			return nil, fmt.Errorf("unsupported looped LoRA target %q", src.Target)
		}
		key := loopedLoRAKey{layer: src.Layer, target: src.Target}
		if _, dup := h.byKey[key]; dup {
			return nil, fmt.Errorf("duplicate looped LoRA projection %s at layer %d", src.Target, src.Layer)
		}
		p := &h.projs[i]
		*p = loopedLoRAProjDev{layer: src.Layer, target: src.Target, inDim: src.InDim, outDim: src.OutDim, rank: src.Rank, scale: src.Scale}
		h.byKey[key] = p
		if src.Target != backend.MoETargetRouterBias || len(src.BiasDelta) == 0 {
			if p.inDim <= 0 || p.outDim <= 0 || p.rank <= 0 || p.rank > 4096 {
				return nil, fmt.Errorf("looped LoRA %s has invalid dims rank=%d in=%d out=%d", src.Target, p.rank, p.inDim, p.outDim)
			}
			switch strings.ToLower(strings.TrimSpace(src.DType)) {
			case "bf16", "q4", "":
				p.isBF16 = len(src.ABF16) != 0 || len(src.AF32) == 0
			case "f32":
			default:
				return nil, fmt.Errorf("unsupported looped LoRA dtype %q for %s", src.DType, src.Target)
			}
			// Division also rejects dimensions whose product would overflow.
			matches := func(n, dim int) bool { return n%p.rank == 0 && n/p.rank == dim }
			if p.isBF16 {
				if !matches(len(src.ABF16), p.inDim) || !matches(len(src.BBF16), p.outDim) {
					return nil, fmt.Errorf("looped LoRA %s BF16 payload has invalid size", src.Target)
				}
				tensors = append(tensors, loopedLoRATensorOf(&p.aPtr, src.ABF16), loopedLoRATensorOf(&p.bPtr, src.BBF16))
			} else {
				if !matches(len(src.AF32), p.inDim) || !matches(len(src.BF32), p.outDim) {
					return nil, fmt.Errorf("looped LoRA %s F32 payload has invalid size", src.Target)
				}
				tensors = append(tensors, loopedLoRATensorOf(&p.aPtr, src.AF32), loopedLoRATensorOf(&p.bPtr, src.BF32))
			}
		}
		if len(src.BiasDelta) > 0 {
			p.biasHost = append([]float32(nil), src.BiasDelta...)
			p.hasBias = true
			tensors = append(tensors, loopedLoRATensorOf(&p.biasPtr, p.biasHost))
		}
	}
	return tensors, nil
}

func (ld *residentLoopedDevice) uploadLoRATensors(h *loopedLoRAHandleImpl, tensors []loopedLoRATensor) error {
	r := ld.model.r
	pack := r.kuda.enabled
	for len(tensors) > 0 {
		count, size := 1, len(tensors[0].data)
		// Keep each start word aligned without charging the handle for
		// padding. An odd-length BF16 tensor can end a pack.
		for pack && count < len(tensors) && size%4 == 0 && len(tensors[count].data) <= kudaLoRAPackBytes-size {
			size += len(tensors[count].data)
			count++
		}
		var base uint64
		code := r.d.alloc(&base, uintptr(size))
		if code == 2 && count > 1 { // CUDA_ERROR_OUT_OF_MEMORY
			// Fragmented VRAM may still fit the original smaller tensors.
			pack = false
			continue
		}
		if err := routedCUDAError("allocate looped LoRA", code); err != nil {
			return err
		}
		h.allocs = append(h.allocs, base)
		h.bytes += size
		src := tensors[0].data
		if count == 1 {
			*tensors[0].dst = base
		} else {
			if cap(ld.loraUpload) < size {
				ld.loraUpload = make([]byte, size)
			}
			src = ld.loraUpload[:size]
			offset := 0
			for _, t := range tensors[:count] {
				*t.dst = base + uint64(offset)
				offset += copy(src[offset:], t.data)
			}
		}
		if err := ld.uploadBytes(base, src); err != nil {
			return err
		}
		if count > 1 {
			r.stats.KudaLoRAPacks++
		}
		tensors = tensors[count:]
	}
	return nil
}
