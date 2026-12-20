//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	_ "embed"
	"errors"
	"fmt"
	"sync"
	"unsafe"

	"m31labs.dev/eos/runtime/backends/internal/mistralops"
)

//go:generate nvcc -arch=compute_75 -ptx mistral.cu -o mistral.ptx
//go:embed mistral.ptx.gz
var mistralPTX []byte

type mistralBinding struct {
	ptr  uint64
	size int
}

// MistralProjector uses a dedicated CUDA primary context reference. Only local
// allocation IDs leave the backend. Downloads complete before a slot is reused.
type MistralProjector struct {
	state   mistralState
	mu      sync.Mutex
	r       *RoutedQ4
	kernel  uintptr
	handles map[uint64]mistralBinding
	dmas    []*MistralExpertDMA
	next    uint64
	x, y    uint64
}

func NewMistralProjector(device int) (*MistralProjector, error) {
	r, e := openCUDAWorkspace(device)
	if e != nil {
		return nil, e
	}
	p := &MistralProjector{r: r, handles: make(map[uint64]mistralBinding)}
	e = r.withContext(func() error {
		if err := routedCUDAError("load Mistral PTX", loadPTXGZ(r.d.load, &r.module, mistralPTX)); err != nil {
			return err
		}
		if err := routedCUDAError("Mistral kernel", r.d.function(&p.kernel, r.module, "eos_mistral_matvec")); err != nil {
			return err
		}
		if err := r.allocate(&p.x, 4<<20, true); err != nil {
			return err
		}
		if err := r.allocate(&p.y, 4<<20, true); err != nil {
			return err
		}
		return p.initState()
	})
	if e != nil {
		_ = r.Close()
		return nil, e
	}
	return p, nil
}

func (p *MistralProjector) Upload(data []byte) (uint64, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	r := p.r
	if r == nil || len(data) == 0 {
		return 0, fmt.Errorf("closed Mistral projector or empty payload")
	}
	var ptr uint64
	err := r.withContext(func() error {
		if err := routedCUDAError("allocate Mistral weights", r.d.alloc(&ptr, uintptr(len(data)))); err != nil {
			return err
		}
		if err := routedCUDAError("upload Mistral weights", r.d.upload(ptr, unsafe.Pointer(&data[0]), uintptr(len(data)))); err != nil {
			_ = r.d.free(ptr)
			return err
		}
		return nil
	})
	if err != nil {
		return 0, err
	}
	p.next++
	p.handles[p.next] = mistralBinding{ptr, len(data)}
	return p.next, nil
}

func (p *MistralProjector) Replace(h uint64, data []byte) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	b, ok := p.handles[h]
	if !ok || b.size != len(data) {
		return fmt.Errorf("invalid Mistral allocation")
	}
	return p.r.withContext(func() error {
		return routedCUDAError("replace Mistral weights", p.r.d.upload(b.ptr, unsafe.Pointer(&data[0]), uintptr(len(data))))
	})
}

func (p *MistralProjector) Free(h uint64) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	b, ok := p.handles[h]
	if !ok {
		return fmt.Errorf("invalid or stale Mistral handle")
	}
	err := p.r.withContext(func() error { return routedCUDAError("free Mistral weights", p.r.d.free(b.ptr)) })
	if err == nil {
		delete(p.handles, h)
	}
	return err
}

func (p *MistralProjector) MatVec(h uint64, format, rows, cols, groups int, multiplier float32, x []float32) ([]float32, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	b, ok := p.handles[h]
	if !ok {
		return nil, fmt.Errorf("invalid or stale Mistral handle")
	}
	if err := mistralops.Validate(b.size, format, rows, cols, groups, multiplier, len(x)); err != nil {
		return nil, err
	}
	if format != 3 {
		multiplier = 1
	}
	out := make([]float32, groups*rows)
	r := p.r
	err := r.withContext(func() error {
		if err := routedCUDAError("upload Mistral input", r.d.upload(p.x, unsafe.Pointer(&x[0]), uintptr(len(x)*4))); err != nil {
			return err
		}
		f, rr, cc, gg := int32(format), int32(rows), int32(cols), int32(groups)
		if err := r.gpuLaunch(p.kernel, (rows+3)/4, groups, 128, unsafe.Pointer(&b.ptr), unsafe.Pointer(&p.x), unsafe.Pointer(&p.y), unsafe.Pointer(&f), unsafe.Pointer(&rr), unsafe.Pointer(&cc), unsafe.Pointer(&gg), unsafe.Pointer(&multiplier)); err != nil {
			return err
		}
		return routedCUDAError("download Mistral output", r.d.download(unsafe.Pointer(&out[0]), p.y, uintptr(len(out)*4)))
	})
	if err != nil {
		return nil, err
	}
	return out, mistralops.Check(out)
}
func (p *MistralProjector) Close() error {
	p.mu.Lock()
	dmas := p.dmas
	p.dmas = nil
	p.mu.Unlock()
	for _, dma := range dmas {
		dma.Close()
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.r == nil {
		return nil
	}
	r := p.r
	err := r.withContext(func() error {
		var e error
		for _, b := range p.handles {
			e = errors.Join(e, routedCUDAError("free Mistral weights", r.d.free(b.ptr)))
		}
		return e
	})
	p.r = nil
	p.state = mistralState{}
	p.handles = nil
	return errors.Join(err, r.Close())
}
