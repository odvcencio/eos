//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"math"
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

// Keep the v3 codes exactly as trained. Only the last group of each row
// may need padding. Never pack a stale copy after a caller edits AF32
// or BF32. The caller has already checked the dense dimensions.
func kudaQ4Words(codes []byte, scales, dense []float32, rows, cols, align int) []byte {
	rowBytes, groups := (cols+1)/2, (cols+63)/64
	if len(codes) != rows*rowBytes || len(scales) != rows*groups {
		return nil
	}
	for row := 0; row < rows; row++ {
		for j := 0; j < cols; j++ {
			q := (codes[row*rowBytes+j/2] >> (4 * (j % 2))) & 15
			w := float32(int(q)-8) * scales[row*groups+j/64]
			if math.Float32bits(w) != math.Float32bits(dense[row*cols+j]) {
				return nil
			}
		}
	}
	pitch := ((cols + align - 1) / align) * (align / 2)
	if cols%align == 0 {
		return codes
	}
	words := make([]byte, rows*pitch)
	for row := 0; row < rows; row++ {
		// A zero activation is insufficient. Decoding -8 with a
		// large finite scale can overflow before that multiply.
		dst := words[row*pitch : (row+1)*pitch]
		copy(dst, codes[row*rowBytes:(row+1)*rowBytes])
		if cols%2 != 0 {
			dst[rowBytes-1] = dst[rowBytes-1]&15 | 0x80
		}
		for j := rowBytes; j < pitch; j++ {
			dst[j] = 0x88
		}
	}
	return words
}

func (p *loopedLoRAProjDev) packedTensors(src backend.MoELoRAProjection) []loopedLoRATensor {
	q := src.PackedQ4
	if q == nil || p.rank > kudaLoRAMaxRank || p.inDim > math.MaxInt32-63 || p.outDim > math.MaxInt32 {
		return nil
	}
	a := kudaQ4Words(q.A, q.AScales, src.AF32, p.rank, p.inDim, 64)
	if a == nil {
		return nil
	}
	b := kudaQ4Words(q.B, q.BScales, src.BF32, p.outDim, p.rank, 8)
	if b == nil {
		return nil
	}
	// The rank product reads one scale per eight weights. Repeat
	// existing scales without recomputing or requantizing any values.
	bs := q.BScales
	if p.rank > 8 {
		words, groups := (p.rank+7)/8, (p.rank+63)/64
		bs = make([]float32, p.outDim*words)
		for i := range bs {
			bs[i] = q.BScales[(i/words)*groups+(i%words)/8]
		}
	}
	p.isQ4 = true
	tensors := []loopedLoRATensor{
		{&p.aPtr, a}, loopedLoRATensorOf(&p.aScale, q.AScales),
		{&p.bPtr, b}, loopedLoRATensorOf(&p.bScale, bs),
	}
	if p.inDim%64 != 0 {
		// The activation copy overwrites only valid columns. The tail
		// stays zero for every launch, including graph replays.
		tensors = append(tensors, loopedLoRATensor{&p.paddedInput, make([]byte, 4*((p.inDim+63)&^63))})
	}
	return tensors
}

// Validate the whole adapter before making any device allocations. The
// projection array must stay fixed because both the index and the upload
// list point into it. The handle never retains caller-owned payloads.
func (h *loopedLoRAHandleImpl) prepareTensors(projs []backend.MoELoRAProjection, allowQ4 bool) ([]loopedLoRATensor, error) {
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
			dtype := strings.ToLower(strings.TrimSpace(src.DType))
			switch dtype {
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
				if allowQ4 && dtype == "q4" {
					tensors = append(tensors, p.packedTensors(src)...)
				}
				if !p.isQ4 {
					tensors = append(tensors, loopedLoRATensorOf(&p.aPtr, src.AF32), loopedLoRATensorOf(&p.bPtr, src.BF32))
				}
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
