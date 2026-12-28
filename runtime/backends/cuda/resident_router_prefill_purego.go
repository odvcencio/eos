//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"errors"
	"fmt"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

type residentPrefillRouter struct {
	weights     []uint64
	project     uintptr
	projectOne    uintptr
	projectPair   uintptr
	projectTriple uintptr
	projectBatch  uintptr
	projectGEMM   uintptr
	output      uint64
	scores      []float32
}

func (m *ResidentExperts) LoadPrefillRouterBF16(layer int, weights []byte) error {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	b := m.prefill
	if r.lib == 0 || b == nil || layer < 0 || layer >= len(m.banks) || len(weights) != 2*m.numExperts*r.hidden {
		return fmt.Errorf("invalid BF16 prefill router layer or weights")
	}
	return r.withContext(func() error {
		if b.router == nil {
			var err error
			b.router, err = newResidentPrefillRouter(r, len(m.banks), m.numExperts, b.tokens)
			if err != nil {
				return err
			}
		}
		if err := b.router.upload(r, layer, weights); err != nil {
			return err
		}
		r.stats.ResidentRouterBF16Bytes += uint64(len(weights))
		return nil
	})
}

func newResidentPrefillRouter(r *RoutedQ4, layers, experts, tokens int) (*residentPrefillRouter, error) {
	q := &residentPrefillRouter{weights: make([]uint64, layers), scores: make([]float32, experts*tokens)}
	if err := r.loadPrefillKernels(prefillKernel{"eos_rmoe_router_prefill", &q.project},
		prefillKernel{"eos_rmoe_router_project_one", &q.projectOne},
		prefillKernel{"eos_rmoe_router_project_pair", &q.projectPair},
		prefillKernel{"eos_rmoe_router_project_triple", &q.projectTriple},
		prefillKernel{"eos_rmoe_router_project_batch", &q.projectBatch},
		prefillKernel{"eos_rmoe_router_gemm", &q.projectGEMM}); err != nil {
		return nil, err
	}
	if err := r.allocate(&q.output, len(q.scores)*4, true); err != nil {
		return nil, err
	}
	return q, nil
}

func (q *residentPrefillRouter) upload(r *RoutedQ4, layer int, weights []byte) (err error) {
	if q.weights[layer] != 0 {
		return fmt.Errorf("BF16 prefill router layer %d already loaded", layer)
	}
	var address uint64
	if err = routedCUDAError("allocate BF16 prefill router", r.d.alloc(&address, uintptr(len(weights)))); err != nil {
		return err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, routedCUDAError("free incomplete prefill router", r.d.free(address)))
		}
	}()
	if err = routedCUDAError("upload BF16 prefill router", r.d.upload(address, unsafe.Pointer(unsafe.SliceData(weights)), uintptr(len(weights)))); err != nil {
		return err
	}
	r.allocations = append(r.allocations, address)
	q.weights[layer] = address
	return nil
}

func (q *residentPrefillRouter) forward(r *RoutedQ4, layer, tokens, experts int, input uint64) ([]float32, error) {
	if err := q.enqueue(r, layer, tokens, experts, input); err != nil {
		return nil, err
	}
	scores := q.scores[:tokens*experts]
	if err := r.readPrefillVectors(prefillVector{&q.output, scores}); err != nil {
		return nil, err
	}
	return scores, nil
}

func (q *residentPrefillRouter) enqueue(r *RoutedQ4, layer, tokens, experts int, input uint64) error {
	weight := q.weights[layer]
	if weight == 0 {
		return fmt.Errorf("BF16 router layer %d is unavailable", layer)
	}
	return q.enqueueWeights(r, weight, tokens, experts, input)
}

func (q *residentPrefillRouter) enqueueWeights(r *RoutedQ4, weight uint64, tokens, experts int, input uint64) error {
	rows, hidden, count := int32(experts), int32(r.hidden), int32(tokens)
	// Each BF16 router kernel must match its CUDA reduction order.
	// The split-K kernel uses four warps per score through 16 tokens.
	// For 17 to 31 tokens, each block computes four independent scores
	// for one expert. Longer prefills use the tiled CUDA GEMM.
	if c := r.cache; c != nil && c.router2048 != 0 && r.hidden == 2048 && tokens > 0 && tokens < 32 && (weight|input)&15 == 0 {
		project, tiles := c.router2048, tokens
		if tokens > residentBatchMaxTokens {
			project, tiles = c.routerWarp2048, (tokens+3)/4
		}
		if err := r.gpuLaunch(project, experts, tiles, 128, unsafe.Pointer(&weight), unsafe.Pointer(&input),
			unsafe.Pointer(&q.output), unsafe.Pointer(&rows), unsafe.Pointer(&count)); err != nil {
			return err
		}
		r.stats.KudaRouterBF16Tokens += uint64(tokens)
		return nil
	}
	if tokens >= 32 && r.hidden%32 == 0 {
		return r.gpuLaunch(q.projectGEMM, (experts+63)/64, (tokens+63)/64, 256,
			unsafe.Pointer(&weight), unsafe.Pointer(&input), unsafe.Pointer(&q.output), unsafe.Pointer(&rows),
			unsafe.Pointer(&hidden), unsafe.Pointer(&count))
	}
	var avx int32
	if backend.SIMDAccelerationInfo() == "avx2+fma" {
		avx = 1
	}
	const threads = 128
	const rowsPerBlock = threads / 32
	project, tiles := q.project, (tokens+15)/16
	blocks := (experts + rowsPerBlock - 1) / rowsPerBlock
	if tokens == 1 {
		project, tiles = q.projectOne, 1
		if r.hidden >= 1024 && r.hidden%256 == 0 {
			blocks = experts
		}
	} else if tokens == 2 {
		project, tiles = q.projectPair, 1
		if r.hidden >= 1024 && r.hidden%256 == 0 {
			blocks = experts
		}
	} else if tokens == 3 {
		project, tiles = q.projectTriple, 1
		if r.hidden >= 1024 && r.hidden%256 == 0 {
			blocks = experts
		}
	} else if tokens >= 4 && tokens <= residentBatchMaxTokens {
		project, tiles = q.projectBatch, (tokens+7)/8
		if r.hidden >= 1024 && r.hidden%256 == 0 {
			blocks = experts
		}
	}
	return r.gpuLaunch(project, blocks, tiles, threads,
		unsafe.Pointer(&weight), unsafe.Pointer(&input), unsafe.Pointer(&q.output), unsafe.Pointer(&rows),
		unsafe.Pointer(&hidden), unsafe.Pointer(&count), unsafe.Pointer(&avx))
}
