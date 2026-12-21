//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"sync"
	"unsafe"

	"m31labs.dev/eos/runtime/backends/internal/mistralops"
)

const mistralMaxScratchBytes = 64 << 20

type mistralFastKernels struct {
	gateUp uintptr
	gemm   uintptr
}

type mistralFastScratch struct {
	r     *RoutedQ4
	x     uint64
	xCap  int
	y     uint64
	yCap  int
}

var (
	mistralFastMu      sync.Mutex
	mistralFastCache   = map[uintptr]mistralFastKernels{}
	mistralFastScratchCache = map[*MistralProjector]*mistralFastScratch{}
	// Optional sm_80+ Tensor Core hook registered by mistral_mma_linux.go.
	mistralTCMatMulHook func(p *MistralProjector, wPtr, xPtr, yPtr uint64, format, rows, cols, batch int, multiplier float32) (bool, error)
)

func (p *MistralProjector) ensureFastScratchLocked(xBytes, yBytes int) (xPtr, yPtr uint64, err error) {
	if xBytes > mistralMaxScratchBytes || yBytes > mistralMaxScratchBytes {
		return 0, 0, fmt.Errorf("Mistral MatMul exceeds %d MiB scratch buffer", mistralMaxScratchBytes>>20)
	}
	const baseCap = 4 << 20
	xPtr, yPtr = p.x, p.y
	if xBytes <= baseCap && yBytes <= baseCap {
		return xPtr, yPtr, nil
	}
	mistralFastMu.Lock()
	sc := mistralFastScratchCache[p]
	if sc == nil || sc.r != p.r {
		sc = &mistralFastScratch{r: p.r}
		mistralFastScratchCache[p] = sc
	}
	mistralFastMu.Unlock()

	grow := func(cur uint64, curCap, want int) (uint64, int, error) {
		if want <= curCap {
			return cur, curCap, nil
		}
		nCap := baseCap
		if curCap*2 > nCap {
			nCap = curCap * 2
		}
		for nCap < want {
			nCap *= 2
		}
		if nCap > mistralMaxScratchBytes {
			nCap = mistralMaxScratchBytes
		}
		var ptr uint64
		if aerr := p.r.allocate(&ptr, nCap, true); aerr != nil {
			return 0, 0, aerr
		}
		return ptr, nCap, nil
	}
	if xBytes > baseCap {
		if sc.x, sc.xCap, err = grow(sc.x, sc.xCap, xBytes); err != nil {
			return 0, 0, err
		}
		xPtr = sc.x
	}
	if yBytes > baseCap {
		if sc.y, sc.yCap, err = grow(sc.y, sc.yCap, yBytes); err != nil {
			return 0, 0, err
		}
		yPtr = sc.y
	}
	return xPtr, yPtr, nil
}

func (p *MistralProjector) fastKernelsLocked() (mistralFastKernels, error) {
	mistralFastMu.Lock()
	defer mistralFastMu.Unlock()
	if k, ok := mistralFastCache[p.r.module]; ok {
		return k, nil
	}
	var k mistralFastKernels
	if err := routedCUDAError("Mistral gate_up_swiglu kernel", p.r.d.function(&k.gateUp, p.r.module, "eos_mistral_gate_up_swiglu")); err != nil {
		return k, err
	}
	if err := routedCUDAError("Mistral gemm kernel", p.r.d.function(&k.gemm, p.r.module, "eos_mistral_gemm")); err != nil {
		return k, err
	}
	mistralFastCache[p.r.module] = k
	return k, nil
}

// GateUpSwiGLU computes silu(W1 @ x) * (W3 @ x) in one fused GPU launch reading x once.
func (p *MistralProjector) GateUpSwiGLU(h1, h3 uint64, format, rows, cols int, m1, m3 float32, x []float32) ([]float32, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	b1, ok1 := p.handles[h1]
	b3, ok3 := p.handles[h3]
	if !ok1 || !ok3 {
		return nil, fmt.Errorf("invalid or stale Mistral handle")
	}
	if err := mistralops.Validate(b1.size, format, rows, cols, 1, m1, len(x)); err != nil {
		return nil, err
	}
	if err := mistralops.Validate(b3.size, format, rows, cols, 1, m3, len(x)); err != nil {
		return nil, err
	}
	if format != 3 {
		m1, m3 = 1, 1
	}
	if len(x)*4 > 4<<20 || rows*4 > 4<<20 {
		return nil, fmt.Errorf("Mistral GateUpSwiGLU exceeds scratch buffer")
	}
	out := make([]float32, rows)
	r := p.r
	err := r.withContext(func() error {
		k, err := p.fastKernelsLocked()
		if err != nil {
			return err
		}
		if err := routedCUDAError("upload Mistral input", r.d.upload(p.x, unsafe.Pointer(&x[0]), uintptr(len(x)*4))); err != nil {
			return err
		}
		f, rr, cc := int32(format), int32(rows), int32(cols)
		if err := r.gpuLaunch(k.gateUp, (rows+3)/4, 1, 128,
			unsafe.Pointer(&b1.ptr), unsafe.Pointer(&b3.ptr),
			unsafe.Pointer(&p.x), unsafe.Pointer(&p.y),
			unsafe.Pointer(&f), unsafe.Pointer(&rr), unsafe.Pointer(&cc),
			unsafe.Pointer(&m1), unsafe.Pointer(&m3)); err != nil {
			return err
		}
		return routedCUDAError("download Mistral GateUpSwiGLU output", r.d.download(unsafe.Pointer(&out[0]), p.y, uintptr(rows*4)))
	})
	if err != nil {
		return nil, err
	}
	return out, mistralops.Check(out)
}

// MatMul computes a batched projection Y[batch, rows] = X[batch, cols] @ W^T,
// reusing each packed weight row across up to 8 tokens per thread tile.
func (p *MistralProjector) MatMul(h uint64, format, rows, cols, batch int, multiplier float32, x []float32) ([]float32, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	b, ok := p.handles[h]
	if !ok {
		return nil, fmt.Errorf("invalid or stale Mistral handle")
	}
	if batch <= 0 || len(x) != batch*cols {
		return nil, fmt.Errorf("invalid Mistral batch shape (batch=%d cols=%d len=%d)", batch, cols, len(x))
	}
	if err := mistralops.Validate(b.size, format, rows, cols, 1, multiplier, cols); err != nil {
		return nil, err
	}
	if format != 3 {
		multiplier = 1
	}
	xBytes := len(x) * 4
	yBytes := batch * rows * 4
	if xBytes > mistralMaxScratchBytes || yBytes > mistralMaxScratchBytes {
		return nil, fmt.Errorf("Mistral MatMul exceeds scratch buffer")
	}
	out := make([]float32, batch*rows)
	r := p.r
	err := r.withContext(func() error {
		xPtr, yPtr, serr := p.ensureFastScratchLocked(xBytes, yBytes)
		if serr != nil {
			return serr
		}
		if err := routedCUDAError("upload Mistral batch input", r.d.upload(xPtr, unsafe.Pointer(&x[0]), uintptr(xBytes))); err != nil {
			return err
		}
		if mistralTCMatMulHook != nil {
			used, tcErr := mistralTCMatMulHook(p, b.ptr, xPtr, yPtr, format, rows, cols, batch, multiplier)
			if tcErr != nil {
				return tcErr
			}
			if used {
				return routedCUDAError("download Mistral batch output", r.d.download(unsafe.Pointer(&out[0]), yPtr, uintptr(yBytes)))
			}
		}
		k, err := p.fastKernelsLocked()
		if err != nil {
			return err
		}
		f, rr, cc, bb := int32(format), int32(rows), int32(cols), int32(batch)
		if err := r.gpuLaunch(k.gemm, (rows+3)/4, (batch+7)/8, 128,
			unsafe.Pointer(&b.ptr), unsafe.Pointer(&xPtr), unsafe.Pointer(&yPtr),
			unsafe.Pointer(&f), unsafe.Pointer(&rr), unsafe.Pointer(&cc), unsafe.Pointer(&bb),
			unsafe.Pointer(&multiplier)); err != nil {
			return err
		}
		return routedCUDAError("download Mistral batch output", r.d.download(unsafe.Pointer(&out[0]), yPtr, uintptr(yBytes)))
	})
	if err != nil {
		return nil, err
	}
	return out, mistralops.Check(out)
}
