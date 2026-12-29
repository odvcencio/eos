//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"errors"
	"fmt"
	"os"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

const (
	sharedFormatNone uint8 = iota
	sharedFormatBF16
	sharedFormatQ4
	sharedFormatNVFP4
)

type sharedExpertLayer struct {
	format                           uint8
	gate, up, down, score            uint64
	gateScale, upScale, downScale    uint64
	gateGlobal, upGlobal, downGlobal float32
}

const residentBatchMaxTokens = 16
const sharedForkMaxTokens = residentBatchMaxTokens

type residentSharedExpert struct {
	layers                   []sharedExpertLayer
	width                    int
	tokens                   int
	outTokens                int
	hasQuant                 bool
	bf16TC8                  bool
	qTokens                  int
	qBytes                   int
	gateUp                   uintptr
	down                     uintptr
	gatePair                 uintptr
	downPair                 uintptr
	gateTriple               uintptr
	downTriple               uintptr
	gateQuad                 uintptr
	downQuad                 uintptr
	gateBatch                uintptr
	downBatch                uintptr
	gateGEMM                 uintptr
	downGEMM                 uintptr
	scoreFn                  uintptr
	gateUpBF16TC8            uintptr
	downBF16TC8              uintptr
	quantizeQ4               uintptr
	gateUpQ4TC8              uintptr
	downQ4TC8                uintptr
	gateUpQ4One              uintptr
	downQ4One                uintptr
	act, weight, out         uint64
	qCodes, qScales, qGlobal uint64
	nvfp4Reuse               nvfp4ReuseTracker
}

func (m *ResidentExperts) ensureSharedExpertWorkspace(width int) (*residentSharedExpert, error) {
	r := m.r
	s := m.shared
	if s != nil {
		if s.width != width {
			return nil, fmt.Errorf("shared expert has width %d, got %d", s.width, width)
		}
		return s, nil
	}
	s = &residentSharedExpert{width: width, layers: make([]sharedExpertLayer, len(m.banks)), bf16TC8: os.Getenv("EOS_RECURRENT_MOE_SHARED_BF16_TC8") == "1"}
	if err := r.loadPrefillKernels(prefillKernel{"eos_rmoe_shared_gate_up", &s.gateUp},
		prefillKernel{"eos_rmoe_shared_down", &s.down},
		prefillKernel{"eos_rmoe_shared_gate_up_pair", &s.gatePair},
		prefillKernel{"eos_rmoe_shared_down_pair", &s.downPair},
		prefillKernel{"eos_rmoe_shared_gate_up_triple", &s.gateTriple},
		prefillKernel{"eos_rmoe_shared_down_triple", &s.downTriple},
		prefillKernel{"eos_rmoe_shared_gate_up_quad", &s.gateQuad},
		prefillKernel{"eos_rmoe_shared_down_quad", &s.downQuad},
		prefillKernel{"eos_rmoe_shared_gate_up_batch", &s.gateBatch},
		prefillKernel{"eos_rmoe_shared_down_batch", &s.downBatch},
		prefillKernel{"eos_rmoe_shared_gate_up_gemm", &s.gateGEMM},
		prefillKernel{"eos_rmoe_shared_down_gemm", &s.downGEMM},
		prefillKernel{"eos_rmoe_shared_score", &s.scoreFn},
		prefillKernel{"eos_rmoe_shared_gate_up_bf16_tc8", &s.gateUpBF16TC8},
		prefillKernel{"eos_rmoe_shared_down_bf16_tc8", &s.downBF16TC8},
		prefillKernel{"eos_delta_quantize", &s.quantizeQ4},
		prefillKernel{"eos_rmoe_shared_q4_gate_up_tc8", &s.gateUpQ4TC8},
		prefillKernel{"eos_rmoe_shared_q4_down_tc8", &s.downQ4TC8},
		prefillKernel{"eos_rmoe_shared_q4_gate_up_one", &s.gateUpQ4One},
		prefillKernel{"eos_rmoe_shared_q4_down_one", &s.downQ4One}); err != nil {
		return nil, err
	}
	tokens := 1
	if m.prefill != nil {
		tokens = m.prefill.tokens
	}
	s.outTokens = sharedForkMaxTokens
	if enableResidentSharedFork(r.smMajor, r.smMinor) && tokens == backend.MaxResidentExpertPrefillBlock &&
		r.decodeGraphs != nil && r.decodeGraphs.auxStream != 0 {
		s.outTokens = tokens
	}
	if err := s.reserve(r, tokens); err != nil {
		return nil, err
	}
	m.shared = s
	return s, nil
}

// LoadSharedExpertBF16 uploads the source matrices once. Both resident MoE
// entry points then use the same device input and output for routed and shared work.
func (m *ResidentExperts) LoadSharedExpertBF16(layer int, weights backend.SharedExpertBF16Weights) error {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	width := weights.Width
	if r.lib == 0 || layer < 0 || layer >= len(m.banks) || width < 1 || width > 16384 {
		return fmt.Errorf("invalid resident BF16 shared expert layer or width")
	}
	matrix := 2 * width * r.hidden
	if len(weights.Gate) != matrix || len(weights.Up) != matrix || len(weights.Down) != matrix || len(weights.Score) != 2*r.hidden {
		return fmt.Errorf("invalid resident BF16 shared expert payload")
	}
	return r.withContext(func() (err error) {
		s, err := m.ensureSharedExpertWorkspace(width)
		if err != nil {
			return err
		}
		if s.layers[layer].format != sharedFormatNone {
			return fmt.Errorf("shared expert already loaded on layer %d", layer)
		}
		bytes := 3*matrix + 2*r.hidden
		var allocation uint64
		if err = routedCUDAError("allocate resident BF16 shared expert", r.d.alloc(&allocation, uintptr(bytes))); err != nil {
			return err
		}
		defer func() {
			if err != nil {
				err = errors.Join(err, routedCUDAError("free incomplete shared expert weights", r.d.free(allocation)))
			}
		}()
		data := sharedExpertLayer{format: sharedFormatBF16}
		address := allocation
		for _, part := range []struct {
			ptr    *uint64
			weight []byte
		}{{&data.gate, weights.Gate}, {&data.up, weights.Up}, {&data.down, weights.Down}, {&data.score, weights.Score}} {
			*part.ptr = address
			if err = routedCUDAError("upload BF16 shared expert", r.d.upload(address, unsafe.Pointer(unsafe.SliceData(part.weight)), uintptr(len(part.weight)))); err != nil {
				return err
			}
			address += uint64(len(part.weight))
		}
		r.allocations = append(r.allocations, allocation)
		r.stats.ResidentSharedExpertBF16Bytes += uint64(bytes)
		s.layers[layer] = data
		return nil
	})
}

// LoadSharedExpertQ4 uploads group-64 Q4_0 shared expert matrices (BF16 score)
// for reduced HBM bandwidth during decode and speculative verification.
func (m *ResidentExperts) LoadSharedExpertQ4(layer int, weights backend.SharedExpertQ4Weights) error {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	width := weights.Width
	if r.lib == 0 || layer < 0 || layer >= len(m.banks) || width < 64 || width > 16384 || width%64 != 0 || r.hidden%64 != 0 {
		return fmt.Errorf("invalid resident Q4 shared expert layer or geometry (hidden=%d width=%d)", r.hidden, width)
	}
	if len(weights.Score) != 2*r.hidden {
		return fmt.Errorf("invalid resident Q4 shared expert score length %d", len(weights.Score))
	}
	specs := []struct {
		name       string
		w          backend.Q4Projection
		rows, cols int
	}{
		{"gate", weights.Gate, width, r.hidden},
		{"up", weights.Up, width, r.hidden},
		{"down", weights.Down, r.hidden, width},
	}
	type q4Part struct {
		ptr   *uint64
		data  unsafe.Pointer
		bytes int
	}
	var parts []q4Part
	data := sharedExpertLayer{format: sharedFormatQ4}
	ptrs := []*uint64{&data.gate, &data.up, &data.down}
	totalBytes := len(weights.Score)
	for i, sp := range specs {
		if sp.w.Rows != sp.rows || sp.w.Cols != sp.cols ||
			len(sp.w.Codes) != sp.rows*(sp.cols/2) ||
			len(sp.w.Scales) != sp.rows*(sp.cols/backend.RoutedQ4GroupSize) {
			return fmt.Errorf("invalid resident Q4 shared expert %s shape", sp.name)
		}
		parts = append(parts,
			q4Part{ptrs[i], unsafe.Pointer(&sp.w.Codes[0]), len(sp.w.Codes)},
			q4Part{nil, unsafe.Pointer(&sp.w.Scales[0]), 4 * len(sp.w.Scales)},
		)
		totalBytes += len(sp.w.Codes) + 4*len(sp.w.Scales)
	}
	parts = append(parts, q4Part{&data.score, unsafe.Pointer(unsafe.SliceData(weights.Score)), len(weights.Score)})

	return r.withContext(func() (err error) {
		s, err := m.ensureSharedExpertWorkspace(width)
		if err != nil {
			return err
		}
		if s.layers[layer].format != sharedFormatNone {
			return fmt.Errorf("shared expert already loaded on layer %d", layer)
		}
		s.hasQuant = true
		if err := s.reserveQuant(r, max(sharedForkMaxTokens, s.tokens)); err != nil {
			return err
		}
		var allocation uint64
		if err = routedCUDAError("allocate resident Q4 shared expert", r.d.alloc(&allocation, uintptr(totalBytes))); err != nil {
			return err
		}
		defer func() {
			if err != nil {
				err = errors.Join(err, routedCUDAError("free incomplete Q4 shared expert", r.d.free(allocation)))
			}
		}()
		address := allocation
		for _, p := range parts {
			if p.ptr != nil {
				*p.ptr = address
			}
			if err = routedCUDAError("upload Q4 shared expert", r.d.upload(address, p.data, uintptr(p.bytes))); err != nil {
				return err
			}
			address += uint64(p.bytes)
		}
		r.allocations = append(r.allocations, allocation)
		r.stats.ResidentSharedExpertBF16Bytes += uint64(totalBytes)
		s.layers[layer] = data
		return nil
	})
}

// LoadSharedExpertNVFP4 uploads Blackwell sm_120a NVFP4 (E2M1 + UE4M3 block-16)
// shared expert matrices and BF16 score vector.
func (m *ResidentExperts) LoadSharedExpertNVFP4(layer int, weights backend.SharedExpertNVFP4Weights) error {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if !r.hasNVFP4() {
		return fmt.Errorf("resident NVFP4 shared expert requires sm_120+ (device sm_%d%d)", r.smMajor, r.smMinor)
	}
	width := weights.Width
	if r.lib == 0 || layer < 0 || layer >= len(m.banks) || width < 64 || width > 16384 || width%64 != 0 || r.hidden%64 != 0 {
		return fmt.Errorf("invalid resident NVFP4 shared expert layer or geometry (hidden=%d width=%d)", r.hidden, width)
	}
	if len(weights.Score) != 2*r.hidden {
		return fmt.Errorf("invalid resident NVFP4 shared expert score length %d", len(weights.Score))
	}
	specs := []struct {
		name       string
		w          backend.NVFP4Projection
		rows, cols int
		codesPtr   *uint64
		scalesPtr  *uint64
		globalPtr  *float32
	}{
		{"gate", weights.Gate, width, r.hidden, nil, nil, nil},
		{"up", weights.Up, width, r.hidden, nil, nil, nil},
		{"down", weights.Down, r.hidden, width, nil, nil, nil},
	}
	data := sharedExpertLayer{
		format:     sharedFormatNVFP4,
		gateGlobal: weights.Gate.GlobalScale,
		upGlobal:   weights.Up.GlobalScale,
		downGlobal: weights.Down.GlobalScale,
	}
	specs[0].codesPtr, specs[0].scalesPtr = &data.gate, &data.gateScale
	specs[1].codesPtr, specs[1].scalesPtr = &data.up, &data.upScale
	specs[2].codesPtr, specs[2].scalesPtr = &data.down, &data.downScale

	totalBytes := len(weights.Score)
	for _, sp := range specs {
		if sp.w.Rows != sp.rows || sp.w.Cols != sp.cols ||
			len(sp.w.Codes) != sp.rows*(sp.cols/2) ||
			len(sp.w.Scales) != sp.rows*(sp.cols/backend.NVFP4GroupSize) {
			return fmt.Errorf("invalid resident NVFP4 shared expert %s shape", sp.name)
		}
		totalBytes += len(sp.w.Codes) + len(sp.w.Scales)
	}

	return r.withContext(func() (err error) {
		if err := r.ensureNVFP4Kernels(); err != nil {
			return err
		}
		s, err := m.ensureSharedExpertWorkspace(width)
		if err != nil {
			return err
		}
		if s.layers[layer].format != sharedFormatNone {
			return fmt.Errorf("shared expert already loaded on layer %d", layer)
		}
		s.hasQuant = true
		if err := s.reserveQuant(r, max(sharedForkMaxTokens, s.tokens)); err != nil {
			return err
		}
		var allocation uint64
		if err = routedCUDAError("allocate resident NVFP4 shared expert", r.d.alloc(&allocation, uintptr(totalBytes))); err != nil {
			return err
		}
		defer func() {
			if err != nil {
				err = errors.Join(err, routedCUDAError("free incomplete NVFP4 shared expert", r.d.free(allocation)))
			}
		}()
		address := allocation
		for _, sp := range specs {
			*sp.codesPtr = address
			if err = routedCUDAError("upload NVFP4 shared expert codes", r.d.upload(address, unsafe.Pointer(&sp.w.Codes[0]), uintptr(len(sp.w.Codes)))); err != nil {
				return err
			}
			address += uint64(len(sp.w.Codes))
			*sp.scalesPtr = address
			if err = routedCUDAError("upload NVFP4 shared expert scales", r.d.upload(address, unsafe.Pointer(&sp.w.Scales[0]), uintptr(len(sp.w.Scales)))); err != nil {
				return err
			}
			address += uint64(len(sp.w.Scales))
		}
		data.score = address
		if err = routedCUDAError("upload NVFP4 shared expert score", r.d.upload(address, unsafe.Pointer(unsafe.SliceData(weights.Score)), uintptr(len(weights.Score)))); err != nil {
			return err
		}
		r.allocations = append(r.allocations, allocation)
		r.stats.ResidentSharedExpertBF16Bytes += uint64(totalBytes)
		s.layers[layer] = data
		return nil
	})
}

type nvfp4ReuseTracker struct {
	src   uint64
	elems int
	valid bool
}

func (t *nvfp4ReuseTracker) record(src uint64, elems int) {
	t.src, t.elems, t.valid = src, elems, src != 0 && elems > 0
}
func (t *nvfp4ReuseTracker) reusable(src uint64, elems int) bool {
	return t.valid && src != 0 && elems > 0 && t.src == src && t.elems == elems
}
func (t *nvfp4ReuseTracker) invalidate(src uint64) {
	if src == 0 || t.src == src {
		t.valid = false
	}
}
func (t *nvfp4ReuseTracker) endStep() { t.valid = false }

func (s *residentSharedExpert) reserve(r *RoutedQ4, tokens int) error {
	if s.out == 0 {
		capacity := s.outTokens
		if capacity == 0 {
			capacity = sharedForkMaxTokens
		}
		if err := r.allocatePrefillBuffers(prefillBuffer{&s.out, capacity * r.hidden}); err != nil {
			if capacity <= sharedForkMaxTokens {
				return err
			}
			// The larger fork output is optional: on allocation
			// failure (e.g. OOM) fall back to the normal small
			// output so the workload is preserved. If the small
			// allocation also fails, return the original error.
			s.out = 0
			if ferr := r.allocatePrefillBuffers(prefillBuffer{&s.out, sharedForkMaxTokens * r.hidden}); ferr != nil {
				return err
			}
			capacity = sharedForkMaxTokens
		}
		s.outTokens = capacity
	}
	if s.hasQuant && tokens > s.qTokens {
		if err := s.reserveQuant(r, tokens); err != nil {
			return err
		}
	}
	if tokens <= s.tokens {
		return nil
	}
	if s.act != 0 {
		if err := r.freePrefillBuffer(s.act, 4*s.tokens*(s.width+1)); err != nil {
			return err
		}
		s.act, s.weight, s.tokens = 0, 0, 0
	}
	if err := r.allocatePrefillBuffers(prefillBuffer{&s.act, tokens * s.width}, prefillBuffer{&s.weight, tokens}); err != nil {
		return err
	}
	s.tokens = tokens
	return nil
}

func (s *residentSharedExpert) reserveQuant(r *RoutedQ4, tokens int) error {
	if tokens <= s.qTokens && s.qCodes != 0 {
		return nil
	}
	if s.qCodes != 0 {
		if err := r.freePrefillBuffer(s.qCodes, s.qBytes); err != nil {
			return err
		}
		s.qCodes, s.qScales, s.qGlobal, s.qTokens, s.qBytes = 0, 0, 0, 0, 0
	}
	dim := max(r.hidden, s.width)
	// Round up to keep float32 buffers 16-byte aligned and handle Q4 int8 codes (dim bytes/tok)
	// and group-16 UE4M3 scales or group-64 f32 scales (dim/16 bytes/tok).
	codesElems := (tokens*dim + 3) / 4
	scalesElems := (tokens*dim + 63) / 64
	globalElems := tokens
	if err := r.allocatePrefillBuffers(
		prefillBuffer{&s.qCodes, codesElems},
		prefillBuffer{&s.qScales, scalesElems},
		prefillBuffer{&s.qGlobal, globalElems},
	); err != nil {
		return err
	}
	s.qTokens = tokens
	s.qBytes = 4 * (codesElems + scalesElems + globalElems)
	return nil
}

func (s *residentSharedExpert) loaded(layer int) bool {
	return s != nil && layer >= 0 && layer < len(s.layers) && s.layers[layer].format != sharedFormatNone
}

func (s *residentSharedExpert) canFork(layer, tokens int) bool {
	return s.loaded(layer) && s.out != 0 && tokens <= s.outTokens && tokens <= s.tokens && (!s.hasQuant || tokens <= s.qTokens)
}

func (s *residentSharedExpert) forward(r *RoutedQ4, layer, tokens int, input, output uint64) error {
	return s.forwardWeightsMode(r, s.layers[layer], tokens, input, output, 0)
}

func (s *residentSharedExpert) forwardStore(r *RoutedQ4, layer, tokens int, input uint64) error {
	return s.forwardWeightsMode(r, s.layers[layer], tokens, input, s.out, 1)
}

func (s *residentSharedExpert) forwardWeights(r *RoutedQ4, data sharedExpertLayer, tokens int, input, output uint64) error {
	return s.forwardWeightsMode(r, data, tokens, input, output, 0)
}

func (s *residentSharedExpert) forwardWeightsStore(r *RoutedQ4, data sharedExpertLayer, tokens int, input uint64) error {
	return s.forwardWeightsMode(r, data, tokens, input, s.out, 1)
}

// Paged decode must produce the same logits as the batch shrinks. TC8 sums
// Q4 groups in a different order than the single-sequence shared kernels.
func (s *residentSharedExpert) forwardPagedBatch(r *RoutedQ4, layer, tokens int, input, output uint64) error {
	return s.forwardWithQ4TC8(r, s.layers[layer], tokens, input, output, 0, false)
}

func (s *residentSharedExpert) forwardWeightsMode(r *RoutedQ4, data sharedExpertLayer, tokens int, input, output uint64, overwrite int32) error {
	return s.forwardWithQ4TC8(r, data, tokens, input, output, overwrite, tokens >= 2 && r.smMajor >= 8)
}

func (s *residentSharedExpert) forwardWithQ4TC8(r *RoutedQ4, data sharedExpertLayer, tokens int, input, output uint64, overwrite int32, q4TC8 bool) error {
	if err := s.reserve(r, tokens); err != nil {
		return err
	}
	hidden, width, count := int32(r.hidden), int32(s.width), int32(tokens)
	switch data.format {
	case sharedFormatQ4:
		if err := s.reserveQuant(r, tokens); err != nil {
			return err
		}
		if err := r.gpuLaunch(s.scoreFn, tokens, 1, 128,
			unsafe.Pointer(&data.score), unsafe.Pointer(&input), unsafe.Pointer(&s.weight),
			unsafe.Pointer(&hidden), unsafe.Pointer(&count)); err != nil {
			return err
		}
		if err := r.gpuLaunch(s.quantizeQ4, r.hidden/backend.RoutedQ4GroupSize, tokens, 32,
			unsafe.Pointer(&input), unsafe.Pointer(&s.qCodes), unsafe.Pointer(&s.qScales),
			unsafe.Pointer(&hidden)); err != nil {
			return err
		}
		if q4TC8 {
			if err := r.gpuLaunch(s.gateUpQ4TC8, (s.width+15)/16, (tokens+7)/8, 128,
				unsafe.Pointer(&data.gate), unsafe.Pointer(&data.up),
				unsafe.Pointer(&s.qCodes), unsafe.Pointer(&s.qScales),
				unsafe.Pointer(&s.act), unsafe.Pointer(&hidden), unsafe.Pointer(&width),
				unsafe.Pointer(&count)); err != nil {
				return err
			}
		} else {
			qStep := uint64(r.hidden)
			sStep := uint64((r.hidden / backend.RoutedQ4GroupSize) * 4)
			aStep := uint64(s.width * 4)
			for t := 0; t < tokens; t++ {
				qPtr := s.qCodes + uint64(t)*qStep
				sPtr := s.qScales + uint64(t)*sStep
				aPtr := s.act + uint64(t)*aStep
				if err := r.gpuLaunch(s.gateUpQ4One, (s.width+3)/4, 1, 128,
					unsafe.Pointer(&data.gate), unsafe.Pointer(&data.up),
					unsafe.Pointer(&qPtr), unsafe.Pointer(&sPtr),
					unsafe.Pointer(&aPtr), unsafe.Pointer(&hidden), unsafe.Pointer(&width)); err != nil {
					return err
				}
			}
		}
		if err := r.gpuLaunch(s.quantizeQ4, s.width/backend.RoutedQ4GroupSize, tokens, 32,
			unsafe.Pointer(&s.act), unsafe.Pointer(&s.qCodes), unsafe.Pointer(&s.qScales),
			unsafe.Pointer(&width)); err != nil {
			return err
		}
		if q4TC8 {
			return r.gpuLaunch(s.downQ4TC8, (r.hidden+15)/16, (tokens+7)/8, 128,
				unsafe.Pointer(&data.down), unsafe.Pointer(&s.qCodes), unsafe.Pointer(&s.qScales),
				unsafe.Pointer(&s.weight), unsafe.Pointer(&output),
				unsafe.Pointer(&hidden), unsafe.Pointer(&width), unsafe.Pointer(&count),
				unsafe.Pointer(&overwrite))
		}
		qStep := uint64(s.width)
		sStep := uint64((s.width / backend.RoutedQ4GroupSize) * 4)
		oStep := uint64(r.hidden * 4)
		for t := 0; t < tokens; t++ {
			qPtr := s.qCodes + uint64(t)*qStep
			sPtr := s.qScales + uint64(t)*sStep
			wPtr := s.weight + uint64(t)*4
			oPtr := output + uint64(t)*oStep
			if err := r.gpuLaunch(s.downQ4One, (r.hidden+3)/4, 1, 128,
				unsafe.Pointer(&data.down), unsafe.Pointer(&qPtr), unsafe.Pointer(&sPtr),
				unsafe.Pointer(&wPtr), unsafe.Pointer(&oPtr),
				unsafe.Pointer(&hidden), unsafe.Pointer(&width), unsafe.Pointer(&overwrite)); err != nil {
				return err
			}
		}
		return nil

	case sharedFormatNVFP4:
		if err := s.reserveQuant(r, tokens); err != nil {
			return err
		}
		if err := r.gpuLaunch(s.scoreFn, tokens, 1, 128,
			unsafe.Pointer(&data.score), unsafe.Pointer(&input), unsafe.Pointer(&s.weight),
			unsafe.Pointer(&hidden), unsafe.Pointer(&count)); err != nil {
			return err
		}
		if !s.nvfp4Reuse.reusable(input, r.hidden*tokens) {
			if err := r.gpuLaunch(r.nvfp4Quantize, 1, tokens, 256,
				unsafe.Pointer(&input), unsafe.Pointer(&s.qCodes), unsafe.Pointer(&s.qScales),
				unsafe.Pointer(&s.qGlobal), unsafe.Pointer(&hidden)); err != nil {
				s.nvfp4Reuse.invalidate(input)
				return err
			}
			s.nvfp4Reuse.record(input, r.hidden*tokens)
		}
		gGlobal, uGlobal, dGlobal := data.gateGlobal, data.upGlobal, data.downGlobal
		if err := r.gpuLaunch(r.nvfp4GateUpSwiGLU, (s.width+15)/16, (tokens+7)/8, 128,
			unsafe.Pointer(&data.gate), unsafe.Pointer(&data.gateScale), unsafe.Pointer(&gGlobal),
			unsafe.Pointer(&data.up), unsafe.Pointer(&data.upScale), unsafe.Pointer(&uGlobal),
			unsafe.Pointer(&s.qCodes), unsafe.Pointer(&s.qScales), unsafe.Pointer(&s.qGlobal),
			unsafe.Pointer(&s.act), unsafe.Pointer(&width), unsafe.Pointer(&hidden),
			unsafe.Pointer(&count)); err != nil {
			return err
		}
		if err := r.gpuLaunch(r.nvfp4Quantize, 1, tokens, 256,
			unsafe.Pointer(&s.act), unsafe.Pointer(&s.qCodes), unsafe.Pointer(&s.qScales),
			unsafe.Pointer(&s.qGlobal), unsafe.Pointer(&width)); err != nil {
			return err
		}
		return r.gpuLaunch(r.nvfp4DownAdd, (r.hidden+15)/16, (tokens+7)/8, 128,
			unsafe.Pointer(&data.down), unsafe.Pointer(&data.downScale), unsafe.Pointer(&dGlobal),
			unsafe.Pointer(&s.qCodes), unsafe.Pointer(&s.qScales), unsafe.Pointer(&s.qGlobal),
			unsafe.Pointer(&s.weight), unsafe.Pointer(&output),
			unsafe.Pointer(&hidden), unsafe.Pointer(&width), unsafe.Pointer(&count),
			unsafe.Pointer(&overwrite))
	}

	if s.bf16TC8 && tokens >= 2 && tokens <= 8 && r.smMajor >= 8 && r.hidden%16 == 0 && s.width%16 == 0 && s.gateUpBF16TC8 != 0 {
		if err := r.gpuLaunch(s.gateUpBF16TC8, (s.width+15)/16+1, 1, 128,
			unsafe.Pointer(&data.gate), unsafe.Pointer(&data.up), unsafe.Pointer(&data.score),
			unsafe.Pointer(&input), unsafe.Pointer(&s.act), unsafe.Pointer(&s.weight),
			unsafe.Pointer(&hidden), unsafe.Pointer(&width), unsafe.Pointer(&count)); err != nil {
			return err
		}
		return r.gpuLaunch(s.downBF16TC8, (r.hidden+15)/16, 1, 128,
			unsafe.Pointer(&data.down), unsafe.Pointer(&s.act), unsafe.Pointer(&s.weight),
			unsafe.Pointer(&output), unsafe.Pointer(&hidden), unsafe.Pointer(&width),
			unsafe.Pointer(&count), unsafe.Pointer(&overwrite))
	}
	if overwrite == 0 && tokens >= 32 && r.hidden%32 == 0 && s.width%64 == 0 {
		tokTiles := (tokens + 63) / 64
		if err := r.gpuLaunch(s.gateGEMM, s.width/64+1, tokTiles, 256,
			unsafe.Pointer(&data.gate), unsafe.Pointer(&data.up), unsafe.Pointer(&data.score), unsafe.Pointer(&input),
			unsafe.Pointer(&s.act), unsafe.Pointer(&s.weight), unsafe.Pointer(&hidden), unsafe.Pointer(&width),
			unsafe.Pointer(&count)); err != nil {
			return err
		}
		return r.gpuLaunch(s.downGEMM, (r.hidden+63)/64, tokTiles, 256,
			unsafe.Pointer(&data.down), unsafe.Pointer(&s.act), unsafe.Pointer(&s.weight), unsafe.Pointer(&output),
			unsafe.Pointer(&hidden), unsafe.Pointer(&width), unsafe.Pointer(&count))
	}
	var avx int32
	if backend.SIMDAccelerationInfo() == "avx2+fma" {
		avx = 1
	}
	tiles := (tokens + 15) / 16
	gate, down := s.gateUp, s.down
	if tokens == 2 {
		gate, down = s.gatePair, s.downPair
		tiles = 1
	} else if tokens == 3 {
		gate, down = s.gateTriple, s.downTriple
		tiles = 1
	} else if tokens == 4 {
		gate, down = s.gateQuad, s.downQuad
		tiles = 1
	} else if tokens >= 5 && tokens <= residentBatchMaxTokens {
		gate, down = s.gateBatch, s.downBatch
		tiles = (tokens + 7) / 8
	}
	const gateThreads, downThreads = 128, 128
	const gateRows, downRows = gateThreads / 32, downThreads / 32
	if err := r.gpuLaunch(gate, (s.width+1+gateRows-1)/gateRows, tiles, gateThreads,
		unsafe.Pointer(&data.gate), unsafe.Pointer(&data.up), unsafe.Pointer(&data.score), unsafe.Pointer(&input),
		unsafe.Pointer(&s.act), unsafe.Pointer(&s.weight), unsafe.Pointer(&hidden), unsafe.Pointer(&width),
		unsafe.Pointer(&count), unsafe.Pointer(&avx)); err != nil {
		return err
	}
	return r.gpuLaunch(down, (r.hidden+downRows-1)/downRows, tiles, downThreads,
		unsafe.Pointer(&data.down), unsafe.Pointer(&s.act), unsafe.Pointer(&s.weight), unsafe.Pointer(&output),
		unsafe.Pointer(&hidden), unsafe.Pointer(&width), unsafe.Pointer(&count), unsafe.Pointer(&overwrite))
}
