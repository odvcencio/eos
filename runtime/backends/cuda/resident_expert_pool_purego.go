//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"slices"
	"sync"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

// ResidentExpertBankPool retains identical TQ3 banks while decoders take turns
// using a device. The common banks outlive each decoder's weights and scratch.
type ResidentExpertBankPool struct {
	mu       sync.Mutex
	owner    *RoutedQ4
	active   *ResidentExperts
	digests  [][2][sha256.Size]byte
	banks    [][2]uint64
	geometry [3]int
}

// NewResidentExpertBankPool accepts the SHA-256 of each bank shared by both
// checkpoints. An all-zero digest marks a bank owned by the current decoder.
func NewResidentExpertBankPool(device int, digests [][2][sha256.Size]byte) (*ResidentExpertBankPool, error) {
	if len(digests) == 0 {
		return nil, fmt.Errorf("CUDA expert bank pool requires layer digests")
	}
	owner, err := newRoutedWorkspace(device, backend.RoutedQ4GroupSize, backend.RoutedQ4GroupSize, 1, false)
	if err != nil {
		return nil, err
	}
	return &ResidentExpertBankPool{owner: owner, digests: slices.Clone(digests), banks: make([][2]uint64, len(digests))}, nil
}

// Load opens a decoder's expert banks with the compact, one-byte TQ3 norms.
func (p *ResidentExpertBankPool) Load(ctx context.Context, device, hidden, width, topK, layers, experts int,
	spec turboquant.QuantizerSpec, read backend.ExpertBankReader) (*ResidentExperts, error) {
	return newResidentExperts(ctx, device, hidden, width, topK, layers, experts, backend.ExpertTQ3, spec, read, 1, 0, 0, p, nil)
}

func (p *ResidentExpertBankPool) acquire(m *ResidentExperts) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.owner == nil || p.active != nil {
		return fmt.Errorf("CUDA expert bank pool is closed or already in use")
	}
	shape := [3]int{m.r.hidden, m.r.width, m.numExperts}
	if m.r.ctx != p.owner.ctx || len(m.banks) != len(p.banks) || (p.geometry != [3]int{} && p.geometry != shape) {
		return fmt.Errorf("CUDA expert bank pool does not match the decoder device or geometry")
	}
	p.geometry, p.active = shape, m
	return nil
}

func (p *ResidentExpertBankPool) release(m *ResidentExperts) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.active == m {
		p.active = nil
	}
}

func (p *ResidentExpertBankPool) residentBytes(gateBytes, downBytes int, experts int) uint64 {
	var bytes uint64
	for _, bank := range p.banks {
		if bank[0] != 0 {
			bytes += uint64(gateBytes) * uint64(experts)
		}
		if bank[1] != 0 {
			bytes += uint64(downBytes) * uint64(experts)
		}
	}
	return bytes
}

func (p *ResidentExpertBankPool) upload(layer, bank int, data []byte) (uint64, error) {
	r := p.owner
	var ptr uint64
	if err := routedCUDAError("allocate shared expert bank", r.d.alloc(&ptr, uintptr(len(data)))); err != nil {
		return 0, err
	}
	if err := routedCUDAError("upload shared expert bank", r.d.upload(ptr, unsafe.Pointer(&data[0]), uintptr(len(data)))); err != nil {
		return 0, errors.Join(err, routedCUDAError("free incomplete shared expert bank", r.d.free(ptr)))
	}
	r.allocations = append(r.allocations, ptr)
	p.banks[layer][bank] = ptr
	return ptr, nil
}

// Close frees the shared banks after the last decoder is closed.
func (p *ResidentExpertBankPool) Close() error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.active != nil {
		return fmt.Errorf("close the active decoder before closing its expert bank pool")
	}
	if p.owner == nil {
		return nil
	}
	err := p.owner.Close()
	p.owner = nil
	return err
}
