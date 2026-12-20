//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"os"
	"runtime"
	"unsafe"

	"m31labs.dev/eos/runtime/backends/internal/mistralops"
	"m31labs.dev/eos/runtime/moecache"
)

const (
	mistralStreamNonBlocking  = 1
	mistralEventDisableTiming = 2
)

// MistralExpertDMAConfig configures the chonk.cpp-style async H2D split-join
// CUDA DMA executor driven by moecache.Plan DAGs.
type MistralExpertDMAConfig struct {
	Format         int     // 3 = NVFP4 (w1/w3/w2), 4 = MXFP4 (w1/w2 + squared ReLU)
	Dim            int     // input / output hidden dimension
	HiddenDim      int     // expert intermediate width
	TopK           int     // routed experts per token
	ResidentSlots  int     // preallocated GPU resident expert slots
	TransientSlots int     // double-buffered staging slots (2 * topK typical)
	TanhClamp      float32 // squared-ReLU clamp for format 4 (MXFP4)
	SyncMode       bool    // force single-stream execution for A/B benchmarking
}

// MistralMissPayload supplies host packed bytes (preferring pinned pointers)
// for a single miss entry aligned with moecache.Plan.Misses.
type MistralMissPayload struct {
	GateUpPtr   unsafe.Pointer
	DownPtr     unsafe.Pointer
	GateUpBytes []byte
	DownBytes   []byte
	Gain        [3]float32 // [w1, w3, w2] for format 3; [w1, 0, w2] for format 4
}

// MistralExpertDMA executes moecache.Plan split-join DAGs across dual
// non-blocking CUDA streams (copyStream + computeStream) with minimal event
// barriers so resident expert compute overlaps miss H2D transfers and miss
// gate/up compute overlaps miss down-projection H2D transfers.
type MistralExpertDMA struct {
	p      *MistralProjector
	cfg    MistralExpertDMAConfig
	w1Size int
	guSize int
	dnSize int

	buffers int
	width   int

	kGateUp      uintptr
	kMatVec      uintptr
	kSquaredReLU uintptr

	resGateUp []uint64
	resDown   []uint64
	resGain   [][3]float32

	transGateUp [2][]uint64
	transDown   [2][]uint64
	transGain   [2][][3]float32

	dX   uint64
	dMid uint64
	dOut uint64

	hXPtr, hOutPtr unsafe.Pointer
	hX, hOut       []float32

	pinGU [2][]unsafe.Pointer
	pinDN [2][]unsafe.Pointer
	bufGU [2][][]byte
	bufDN [2][][]byte

	userPins map[unsafe.Pointer]struct{}

	copyStream    uintptr
	computeStream uintptr
	opEvents      []uintptr
	syncMode      bool
	closed        bool
}

func mistralPackedBytes(rows, cols, format int) (int, error) {
	if rows <= 0 || cols <= 0 {
		return 0, fmt.Errorf("mistral dma: invalid matrix shape %dx%d", rows, cols)
	}
	block := 16
	if format == 4 {
		block = 32
	} else if format != 3 {
		return 0, fmt.Errorf("mistral dma: unsupported quantized format %d (want 3 or 4)", format)
	}
	return rows * ((cols+1)/2 + (cols+block-1)/block), nil
}

// NewExpertDMA allocates resident/transient GPU expert banks and dual CUDA
// streams for split-join moecache.Plan execution.
func (p *MistralProjector) NewExpertDMA(cfg MistralExpertDMAConfig) (*MistralExpertDMA, error) {
	if p == nil || p.r == nil {
		return nil, fmt.Errorf("mistral dma: closed projector")
	}
	if cfg.Dim <= 0 || cfg.HiddenDim <= 0 || cfg.TopK <= 0 || cfg.ResidentSlots < 0 || cfg.TransientSlots < 0 {
		return nil, fmt.Errorf("mistral dma: invalid config %+v", cfg)
	}
	w1Size, err := mistralPackedBytes(cfg.HiddenDim, cfg.Dim, cfg.Format)
	if err != nil {
		return nil, err
	}
	dnSize, err := mistralPackedBytes(cfg.Dim, cfg.HiddenDim, cfg.Format)
	if err != nil {
		return nil, err
	}
	// Match runtime/mistral/device_experts.go contiguous packing (w1 immediately followed by w3).
	guSize := w1Size
	if cfg.Format == 3 {
		guSize = 2 * w1Size
	}
	if cfg.TransientSlots == 0 {
		cfg.TransientSlots = 2 * cfg.TopK
	}
	buffers := min(2, max(1, cfg.TransientSlots))
	width := max(1, cfg.TransientSlots/2)

	e := &MistralExpertDMA{
		p:        p,
		cfg:      cfg,
		w1Size:   w1Size,
		guSize:   guSize,
		dnSize:   dnSize,
		buffers:  buffers,
		width:    width,
		kMatVec:  p.kernel,
		userPins: make(map[unsafe.Pointer]struct{}),
	}

	p.mu.Lock()
	defer p.mu.Unlock()
	r := p.r
	if r == nil {
		return nil, fmt.Errorf("mistral dma: projector closed")
	}
	e.syncMode = cfg.SyncMode || os.Getenv("EOS_MOECACHE_SYNC") == "1" || !r.d.hasAsync

	err = r.withContext(func() error {
		fk, kerr := p.fastKernelsLocked()
		if kerr != nil {
			return kerr
		}
		e.kGateUp = fk.gateUp
		if cfg.Format == 4 {
			if sqErr := routedCUDAError("Mistral squared_relu kernel", r.d.function(&e.kSquaredReLU, r.module, "eos_mistral_squared_relu")); sqErr != nil {
				return sqErr
			}
		}

		// Dual streams for copy/compute overlap.
		if !e.syncMode {
			if serr := routedCUDAError("create copy stream", r.d.streamCreate(&e.copyStream, mistralStreamNonBlocking)); serr != nil {
				return serr
			}
			if serr := routedCUDAError("create compute stream", r.d.streamCreate(&e.computeStream, mistralStreamNonBlocking)); serr != nil {
				return serr
			}
		} else if r.d.hasAsync {
			if serr := routedCUDAError("create sync stream", r.d.streamCreate(&e.computeStream, mistralStreamNonBlocking)); serr != nil {
				return serr
			}
		}

		// Preallocate resident slots.
		e.resGateUp = make([]uint64, cfg.ResidentSlots)
		e.resDown = make([]uint64, cfg.ResidentSlots)
		e.resGain = make([][3]float32, cfg.ResidentSlots)
		for i := 0; i < cfg.ResidentSlots; i++ {
			if aerr := routedCUDAError("alloc resident gateUp", r.d.alloc(&e.resGateUp[i], uintptr(guSize))); aerr != nil {
				return aerr
			}
			if aerr := routedCUDAError("alloc resident down", r.d.alloc(&e.resDown[i], uintptr(dnSize))); aerr != nil {
				return aerr
			}
		}

		// Preallocate double-buffered transient banks matching moecache/dag.go.
		for t := 0; t < buffers; t++ {
			e.transGateUp[t] = make([]uint64, width)
			e.transDown[t] = make([]uint64, width)
			e.transGain[t] = make([][3]float32, width)
			e.pinGU[t] = make([]unsafe.Pointer, width)
			e.pinDN[t] = make([]unsafe.Pointer, width)
			e.bufGU[t] = make([][]byte, width)
			e.bufDN[t] = make([][]byte, width)
			for s := 0; s < width; s++ {
				if aerr := routedCUDAError("alloc transient gateUp", r.d.alloc(&e.transGateUp[t][s], uintptr(guSize))); aerr != nil {
					return aerr
				}
				if aerr := routedCUDAError("alloc transient down", r.d.alloc(&e.transDown[t][s], uintptr(dnSize))); aerr != nil {
					return aerr
				}
				var pgu, pdn unsafe.Pointer
				if r.d.hostAlloc(&pgu, uintptr(guSize), 1) == 0 && pgu != nil {
					e.pinGU[t][s] = pgu
					e.bufGU[t][s] = unsafe.Slice((*byte)(pgu), guSize)
				}
				if r.d.hostAlloc(&pdn, uintptr(dnSize), 1) == 0 && pdn != nil {
					e.pinDN[t][s] = pdn
					e.bufDN[t][s] = unsafe.Slice((*byte)(pdn), dnSize)
				}
			}
		}

		// Activation device + pinned host buffers.
		if aerr := routedCUDAError("alloc dX", r.d.alloc(&e.dX, uintptr(cfg.Dim*4))); aerr != nil {
			return aerr
		}
		if aerr := routedCUDAError("alloc dMid", r.d.alloc(&e.dMid, uintptr(cfg.TopK*cfg.HiddenDim*4))); aerr != nil {
			return aerr
		}
		if aerr := routedCUDAError("alloc dOut", r.d.alloc(&e.dOut, uintptr(cfg.TopK*cfg.Dim*4))); aerr != nil {
			return aerr
		}
		if r.d.hostAlloc(&e.hXPtr, uintptr(cfg.Dim*4), 1) == 0 && e.hXPtr != nil {
			e.hX = unsafe.Slice((*float32)(e.hXPtr), cfg.Dim)
		} else {
			e.hX = make([]float32, cfg.Dim)
		}
		if r.d.hostAlloc(&e.hOutPtr, uintptr(cfg.TopK*cfg.Dim*4), 1) == 0 && e.hOutPtr != nil {
			e.hOut = unsafe.Slice((*float32)(e.hOutPtr), cfg.TopK*cfg.Dim)
		} else {
			e.hOut = make([]float32, cfg.TopK*cfg.Dim)
		}
		return nil
	})
	if err != nil {
		e.Close()
		return nil, err
	}
	p.dmas = append(p.dmas, e)
	return e, nil
}

// NewSplitJoinExecutor exposes MistralExpertDMA through a stdlib+moecache
// interface so runtime/mistral can execute split-join DAGs with zero import cycles.
func (p *MistralProjector) NewSplitJoinExecutor(format, dim, hiddenDim, topK, residentSlots, transientSlots int, tanhClamp float32) (*MistralExpertDMA, error) {
	return p.NewExpertDMA(MistralExpertDMAConfig{
		Format:         format,
		Dim:            dim,
		HiddenDim:      hiddenDim,
		TopK:           topK,
		ResidentSlots:  residentSlots,
		TransientSlots: transientSlots,
		TanhClamp:      tanhClamp,
	})
}

// PinHost allocates portable page-locked host memory for zero-copy DMA transfers.
func (e *MistralExpertDMA) PinHost(n int) (unsafe.Pointer, []byte, error) {
	if e == nil || e.closed || n <= 0 {
		return nil, nil, fmt.Errorf("mistral dma: invalid PinHost args")
	}
	var ptr unsafe.Pointer
	err := e.p.r.withContext(func() error {
		return routedCUDAError("cuMemHostAlloc", e.p.r.d.hostAlloc(&ptr, uintptr(n), 1))
	})
	if err != nil || ptr == nil {
		return nil, nil, fmt.Errorf("mistral dma: PinHost(%d): %w", n, err)
	}
	e.p.mu.Lock()
	e.userPins[ptr] = struct{}{}
	e.p.mu.Unlock()
	return ptr, unsafe.Slice((*byte)(ptr), n), nil
}

// FreeHost releases memory returned by PinHost.
func (e *MistralExpertDMA) FreeHost(ptr unsafe.Pointer) {
	if e == nil || ptr == nil || e.p == nil || e.p.r == nil {
		return
	}
	e.p.mu.Lock()
	if _, ok := e.userPins[ptr]; !ok {
		e.p.mu.Unlock()
		return
	}
	delete(e.userPins, ptr)
	e.p.mu.Unlock()
	_ = e.p.r.withContext(func() error {
		_ = e.p.r.d.hostFree(ptr)
		return nil
	})
}

// SetResidentSlot preloads a resident GPU expert slot synchronously.
func (e *MistralExpertDMA) SetResidentSlot(slot int, gateUp, down []byte, gain [3]float32) error {
	if e == nil || e.closed {
		return fmt.Errorf("mistral dma: closed")
	}
	if slot < 0 || slot >= e.cfg.ResidentSlots {
		return fmt.Errorf("mistral dma: slot %d out of range [0,%d)", slot, e.cfg.ResidentSlots)
	}
	if len(gateUp) != e.guSize || len(down) != e.dnSize {
		return fmt.Errorf("mistral dma: bad slot payload sizes gu=%d/%d dn=%d/%d", len(gateUp), e.guSize, len(down), e.dnSize)
	}
	e.p.mu.Lock()
	defer e.p.mu.Unlock()
	r := e.p.r
	return r.withContext(func() error {
		if err := routedCUDAError("upload resident gateUp", r.d.upload(e.resGateUp[slot], unsafe.Pointer(&gateUp[0]), uintptr(e.guSize))); err != nil {
			return err
		}
		if err := routedCUDAError("upload resident down", r.d.upload(e.resDown[slot], unsafe.Pointer(&down[0]), uintptr(e.dnSize))); err != nil {
			return err
		}
		e.resGain[slot] = gain
		return nil
	})
}

func (e *MistralExpertDMA) ensureEvents(n int) error {
	r := e.p.r
	for len(e.opEvents) < n {
		var ev uintptr
		if err := routedCUDAError("create op event", r.d.eventCreate(&ev, mistralEventDisableTiming)); err != nil {
			return err
		}
		e.opEvents = append(e.opEvents, ev)
	}
	return nil
}

func (e *MistralExpertDMA) launchOnStream(k uintptr, gx, gy, bx uint32, stream uintptr, params ...unsafe.Pointer) error {
	err := routedCUDAError("mistral dma launch", e.p.r.d.launch(k, gx, gy, 1, bx, 1, 1, 0, stream, unsafe.Pointer(&params[0]), nil))
	runtime.KeepAlive(params)
	return err
}

func (e *MistralExpertDMA) launchGateUp(guPtr uint64, gain [3]float32, outMid uint64, stream uintptr) error {
	fmt32 := int32(e.cfg.Format)
	h32 := int32(e.cfg.HiddenDim)
	d32 := int32(e.cfg.Dim)
	if e.cfg.Format == 3 {
		w1 := guPtr
		w3 := guPtr + uint64(e.w1Size)
		m1, m3 := gain[0], gain[1]
		return e.launchOnStream(e.kGateUp, uint32((e.cfg.HiddenDim+3)/4), 1, 128, stream,
			unsafe.Pointer(&w1), unsafe.Pointer(&w3), unsafe.Pointer(&e.dX), unsafe.Pointer(&outMid),
			unsafe.Pointer(&fmt32), unsafe.Pointer(&h32), unsafe.Pointer(&d32),
			unsafe.Pointer(&m1), unsafe.Pointer(&m3))
	}
	g32 := int32(1)
	mul := float32(1.0)
	if err := e.launchOnStream(e.kMatVec, uint32((e.cfg.HiddenDim+3)/4), 1, 128, stream,
		unsafe.Pointer(&guPtr), unsafe.Pointer(&e.dX), unsafe.Pointer(&outMid),
		unsafe.Pointer(&fmt32), unsafe.Pointer(&h32), unsafe.Pointer(&d32), unsafe.Pointer(&g32), unsafe.Pointer(&mul)); err != nil {
		return err
	}
	clamp := e.cfg.TanhClamp
	return e.launchOnStream(e.kSquaredReLU, uint32((e.cfg.HiddenDim+255)/256), 1, 256, stream,
		unsafe.Pointer(&outMid), unsafe.Pointer(&h32), unsafe.Pointer(&clamp))
}

func (e *MistralExpertDMA) launchDown(dnPtr uint64, gain [3]float32, inMid, outVec uint64, stream uintptr) error {
	fmt32 := int32(e.cfg.Format)
	d32 := int32(e.cfg.Dim)
	h32 := int32(e.cfg.HiddenDim)
	g32 := int32(1)
	mul := float32(1.0)
	if e.cfg.Format == 3 {
		mul = gain[2]
	}
	return e.launchOnStream(e.kMatVec, uint32((e.cfg.Dim+3)/4), 1, 128, stream,
		unsafe.Pointer(&dnPtr), unsafe.Pointer(&inMid), unsafe.Pointer(&outVec),
		unsafe.Pointer(&fmt32), unsafe.Pointer(&d32), unsafe.Pointer(&h32), unsafe.Pointer(&g32), unsafe.Pointer(&mul))
}

// ExecutePlanRaw is a stdlib-only adapter matching runtime/mistral's split-join interface.
func (e *MistralExpertDMA) ExecutePlanRaw(
	plan moecache.Plan,
	x []float32,
	scale float32,
	guPtrs, dnPtrs []unsafe.Pointer,
	guBytes, dnBytes [][]byte,
	gains [][3]float32,
) ([]float32, error) {
	misses := make([]MistralMissPayload, len(plan.Misses))
	for i := range misses {
		if i < len(guPtrs) {
			misses[i].GateUpPtr = guPtrs[i]
		}
		if i < len(dnPtrs) {
			misses[i].DownPtr = dnPtrs[i]
		}
		if i < len(guBytes) {
			misses[i].GateUpBytes = guBytes[i]
		}
		if i < len(dnBytes) {
			misses[i].DownBytes = dnBytes[i]
		}
		if i < len(gains) {
			misses[i].Gain = gains[i]
		}
	}
	return e.ExecuteMoEPlan(plan, x, scale, misses)
}

// ExecuteMoEPlan executes a single-token moecache.Plan DAG on CUDA and returns
// the exact router-order weighted reduction over all top-K experts.
func (e *MistralExpertDMA) ExecuteMoEPlan(plan moecache.Plan, x []float32, scale float32, misses []MistralMissPayload) ([]float32, error) {
	if e == nil || e.closed {
		return nil, fmt.Errorf("mistral dma: closed")
	}
	if len(x) != e.cfg.Dim {
		return nil, fmt.Errorf("mistral dma: input length %d != %d", len(x), e.cfg.Dim)
	}
	if len(misses) != len(plan.Misses) {
		return nil, fmt.Errorf("mistral dma: misses length %d != %d", len(misses), len(plan.Misses))
	}
	if len(plan.Routes) > e.cfg.TopK {
		return nil, fmt.Errorf("mistral dma: route count %d exceeds topK %d", len(plan.Routes), e.cfg.TopK)
	}

	e.p.mu.Lock()
	defer e.p.mu.Unlock()
	r := e.p.r
	if r == nil {
		return nil, fmt.Errorf("mistral dma: projector closed")
	}

	// Precompute which ops need cross-lane CUDA events (zero wasted records).
	needsEvent := make([]bool, len(plan.Ops))
	if !e.syncMode {
		for _, op := range plan.Ops {
			for _, dep := range op.Wait {
				if dep >= 0 && dep < len(plan.Ops) && plan.Ops[dep].Lane != op.Lane {
					needsEvent[dep] = true
				}
			}
		}
	}

	copyAsync := func(dst uint64, ptr unsafe.Pointer, raw []byte, fallbackPtr unsafe.Pointer, fallbackBuf []byte, n int, st uintptr) error {
		if ptr != nil && st != 0 && r.d.hasAsync {
			return routedCUDAError("mistral dma htoDAsync", r.d.uploadAsync(dst, ptr, uintptr(n), st))
		}
		if len(raw) >= n {
			if fallbackPtr != nil && st != 0 && r.d.hasAsync {
				copy(fallbackBuf[:n], raw[:n])
				return routedCUDAError("mistral dma htoDAsync(staged)", r.d.uploadAsync(dst, fallbackPtr, uintptr(n), st))
			}
			return routedCUDAError("mistral dma htoD", r.d.upload(dst, unsafe.Pointer(&raw[0]), uintptr(n)))
		}
		if ptr != nil {
			return routedCUDAError("mistral dma htoD(ptr)", r.d.upload(dst, ptr, uintptr(n)))
		}
		return fmt.Errorf("mistral dma: missing host payload (%d bytes)", n)
	}

	err := r.withContext(func() error {
		if !e.syncMode {
			if eerr := e.ensureEvents(len(plan.Ops)); eerr != nil {
				return eerr
			}
		}

		copy(e.hX, x)
		compSt := e.computeStream
		if e.hXPtr != nil && compSt != 0 && r.d.hasAsync {
			if err := routedCUDAError("mistral dma upload x", r.d.uploadAsync(e.dX, e.hXPtr, uintptr(e.cfg.Dim*4), compSt)); err != nil {
				return err
			}
		} else {
			if err := routedCUDAError("mistral dma upload x", r.d.upload(e.dX, unsafe.Pointer(&e.hX[0]), uintptr(e.cfg.Dim*4))); err != nil {
				return err
			}
		}

		// Track per-group base index so misses map cleanly into transient tile banks.
		groupBase := make([]int, len(plan.Ops)+1)
		for i := range groupBase {
			groupBase[i] = -1
		}
		for _, op := range plan.Ops {
			if op.Group >= 0 && op.Group < len(groupBase) && (groupBase[op.Group] < 0 || op.Start < groupBase[op.Group]) {
				switch op.Kind {
				case moecache.CopyGateUp, moecache.CopyDown, moecache.MissGateUp, moecache.MissDown:
					groupBase[op.Group] = op.Start
				}
			}
		}
		// Compute local group slot index: group index relative to first miss in that group.
		missSlotPtr := func(group, k int, isDown bool) (uint64, *[3]float32) {
			m := plan.Misses[k]
			if m.Admit && m.Slot >= 0 && int(m.Slot) < e.cfg.ResidentSlots {
				if isDown {
					return e.resDown[m.Slot], &e.resGain[m.Slot]
				}
				return e.resGateUp[m.Slot], &e.resGain[m.Slot]
			}
			tile := group % e.buffers
			local := (k - groupBase[group]) % e.width
			if local < 0 {
				local = 0
			}
			if isDown {
				return e.transDown[tile][local], &e.transGain[tile][local]
			}
			return e.transGateUp[tile][local], &e.transGain[tile][local]
		}

		for i, op := range plan.Ops {
			st := compSt
			if !e.syncMode && op.Lane == moecache.Copy {
				st = e.copyStream
			}
			if !e.syncMode {
				for _, dep := range op.Wait {
					if dep >= 0 && dep < len(plan.Ops) && plan.Ops[dep].Lane != op.Lane {
						if werr := routedCUDAError("mistral dma wait", r.d.streamWaitEvent(st, e.opEvents[dep], 0)); werr != nil {
							return werr
						}
					}
				}
			}

			switch op.Kind {
			case moecache.HitGateUp:
				for _, h := range plan.Hits {
					if h.Slot < 0 || int(h.Slot) >= e.cfg.ResidentSlots {
						return fmt.Errorf("mistral dma: invalid hit slot %d", h.Slot)
					}
					row := h.Rows[0]
					outMid := e.dMid + uint64(row*e.cfg.HiddenDim*4)
					if lerr := e.launchGateUp(e.resGateUp[h.Slot], e.resGain[h.Slot], outMid, st); lerr != nil {
						return lerr
					}
				}
			case moecache.HitDown:
				for _, h := range plan.Hits {
					row := h.Rows[0]
					inMid := e.dMid + uint64(row*e.cfg.HiddenDim*4)
					outVec := e.dOut + uint64(row*e.cfg.Dim*4)
					if lerr := e.launchDown(e.resDown[h.Slot], e.resGain[h.Slot], inMid, outVec, st); lerr != nil {
						return lerr
					}
				}
			case moecache.CopyGateUp:
				tile := op.Group % e.buffers
				for k := op.Start; k < op.Start+op.Count; k++ {
					dst, gainPtr := missSlotPtr(op.Group, k, false)
					*gainPtr = misses[k].Gain
					local := (k - groupBase[op.Group]) % e.width
					if cerr := copyAsync(dst, misses[k].GateUpPtr, misses[k].GateUpBytes, e.pinGU[tile][local], e.bufGU[tile][local], e.guSize, st); cerr != nil {
						return cerr
					}
				}
			case moecache.CopyDown:
				tile := op.Group % e.buffers
				for k := op.Start; k < op.Start+op.Count; k++ {
					dst, gainPtr := missSlotPtr(op.Group, k, true)
					(*gainPtr)[2] = misses[k].Gain[2]
					local := (k - groupBase[op.Group]) % e.width
					if cerr := copyAsync(dst, misses[k].DownPtr, misses[k].DownBytes, e.pinDN[tile][local], e.bufDN[tile][local], e.dnSize, st); cerr != nil {
						return cerr
					}
				}
			case moecache.MissGateUp:
				for k := op.Start; k < op.Start+op.Count; k++ {
					m := plan.Misses[k]
					row := m.Rows[0]
					src, gainPtr := missSlotPtr(op.Group, k, false)
					outMid := e.dMid + uint64(row*e.cfg.HiddenDim*4)
					if lerr := e.launchGateUp(src, *gainPtr, outMid, st); lerr != nil {
						return lerr
					}
				}
			case moecache.MissDown:
				for k := op.Start; k < op.Start+op.Count; k++ {
					m := plan.Misses[k]
					row := m.Rows[0]
					src, gainPtr := missSlotPtr(op.Group, k, true)
					inMid := e.dMid + uint64(row*e.cfg.HiddenDim*4)
					outVec := e.dOut + uint64(row*e.cfg.Dim*4)
					if lerr := e.launchDown(src, *gainPtr, inMid, outVec, st); lerr != nil {
						return lerr
					}
				}
			case moecache.Reduce:
				nBytes := uintptr(len(plan.Routes) * e.cfg.Dim * 4)
				if e.hOutPtr != nil && compSt != 0 && r.d.hasAsync {
					if derr := routedCUDAError("mistral dma dtoHAsync", r.d.downloadAsync(e.hOutPtr, e.dOut, nBytes, compSt)); derr != nil {
						return derr
					}
					if serr := routedCUDAError("mistral dma sync", r.d.streamSync(compSt)); serr != nil {
						return serr
					}
				} else {
					if compSt != 0 && r.d.hasAsync {
						if serr := routedCUDAError("mistral dma sync", r.d.streamSync(compSt)); serr != nil {
							return serr
						}
					}
					if derr := routedCUDAError("mistral dma dtoH", r.d.download(unsafe.Pointer(&e.hOut[0]), e.dOut, nBytes)); derr != nil {
						return derr
					}
				}
			}

			if needsEvent[i] {
				if rerr := routedCUDAError("mistral dma record", r.d.eventRecord(e.opEvents[i], st)); rerr != nil {
					return rerr
				}
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}

	out := make([]float32, e.cfg.Dim)
	for j, rt := range plan.Routes {
		w := rt.Weight * scale
		row := e.hOut[j*e.cfg.Dim : (j+1)*e.cfg.Dim]
		for d := 0; d < e.cfg.Dim; d++ {
			out[d] += row[d] * w
		}
	}
	return out, mistralops.Check(out)
}

// Close releases all GPU slots, transient banks, pinned host slabs, streams, and events.
func (e *MistralExpertDMA) Close() {
	if e == nil || e.closed {
		return
	}
	e.closed = true
	if e.p == nil || e.p.r == nil {
		return
	}
	r := e.p.r
	_ = r.withContext(func() error {
		if e.copyStream != 0 {
			_ = r.d.streamSync(e.copyStream)
		}
		if e.computeStream != 0 {
			_ = r.d.streamSync(e.computeStream)
		}
		for _, ev := range e.opEvents {
			if ev != 0 {
				_ = r.d.eventDestroy(ev)
			}
		}
		e.opEvents = nil
		if e.copyStream != 0 {
			_ = r.d.streamDestroy(e.copyStream)
			e.copyStream = 0
		}
		if e.computeStream != 0 {
			_ = r.d.streamDestroy(e.computeStream)
			e.computeStream = 0
		}
		for _, ptr := range e.resGateUp {
			if ptr != 0 {
				_ = r.d.free(ptr)
			}
		}
		for _, ptr := range e.resDown {
			if ptr != 0 {
				_ = r.d.free(ptr)
			}
		}
		for t := 0; t < e.buffers; t++ {
			for s := range e.transGateUp[t] {
				if e.transGateUp[t][s] != 0 {
					_ = r.d.free(e.transGateUp[t][s])
				}
				if e.transDown[t][s] != 0 {
					_ = r.d.free(e.transDown[t][s])
				}
				if e.pinGU[t][s] != nil {
					_ = r.d.hostFree(e.pinGU[t][s])
				}
				if e.pinDN[t][s] != nil {
					_ = r.d.hostFree(e.pinDN[t][s])
				}
			}
		}
		for _, ptr := range []uint64{e.dX, e.dMid, e.dOut} {
			if ptr != 0 {
				_ = r.d.free(ptr)
			}
		}
		if e.hXPtr != nil {
			_ = r.d.hostFree(e.hXPtr)
			e.hXPtr = nil
		}
		if e.hOutPtr != nil {
			_ = r.d.hostFree(e.hOutPtr)
			e.hOutPtr = nil
		}
		for ptr := range e.userPins {
			_ = r.d.hostFree(ptr)
		}
		e.userPins = nil
		return nil
	})
}
