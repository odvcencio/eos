//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

type residentQ4Projector struct {
	quantize, projectQ4, projectOne, projectPair, projectTriple, projectBatch, projectTC8, projectShort, projectShortDown, projectWide, projectRows128 uintptr
	quantized, inputScales                                                                                                                             uint64
}

type prefillKernel struct {
	name string
	ptr  *uintptr
}

func (r *RoutedQ4) loadPrefillKernels(kernels ...prefillKernel) error {
	if r.densePrefillModule == 0 {
		r.densePrefillSM80 = loadPTXGZ(r.d.load, &r.densePrefillModule, deltaNetPrefillSM80PTX) == 0
		if !r.densePrefillSM80 {
			if err := routedCUDAError("load dense prefill module", loadPTXGZ(r.d.load, &r.densePrefillModule, deltaNetPrefillPTX)); err != nil {
				return err
			}
		}
	}
	for _, kernel := range kernels {
		if err := routedCUDAError(kernel.name, r.d.function(kernel.ptr, r.densePrefillModule, kernel.name)); err != nil {
			return err
		}
	}
	return nil
}

func (d *residentQ4Projector) load(r *RoutedQ4) error {
	if err := r.loadPrefillKernels(prefillKernel{"eos_delta_quantize", &d.quantize}, prefillKernel{"eos_delta_q4_project", &d.projectQ4},
		prefillKernel{"eos_delta_q4_project_one", &d.projectOne}, prefillKernel{"eos_delta_q4_project_pair", &d.projectPair},
		prefillKernel{"eos_delta_q4_project_triple", &d.projectTriple}, prefillKernel{"eos_delta_q4_project_batch", &d.projectBatch},
		prefillKernel{"eos_delta_q4_project_tc8", &d.projectTC8},
		prefillKernel{"eos_delta_q4_project_short", &d.projectShort},
		prefillKernel{"eos_delta_q4_project_short_down", &d.projectShortDown}, prefillKernel{"eos_delta_q4_project_wide", &d.projectWide},
		prefillKernel{"eos_delta_q4_project_rows128", &d.projectRows128}); err != nil {
		return err
	}
	if !enableResidentRows128(r.smMajor, r.smMinor, r.densePrefillSM80) {
		d.projectRows128 = 0
	}
	return nil
}

type prefillBuffer struct {
	ptr   *uint64
	words int
}

func (b prefillBuffer) alignedWords() int { return (b.words + 3) &^ 3 }

func (r *RoutedQ4) allocatePrefillBuffers(buffers ...prefillBuffer) error {
	bytes := 0
	for _, b := range buffers {
		bytes += b.alignedWords() * 4
	}
	var address uint64
	if err := r.allocate(&address, bytes, true); err != nil {
		return err
	}
	for _, b := range buffers {
		*b.ptr = address
		address += uint64(b.alignedWords() * 4)
	}
	return nil
}

func (r *RoutedQ4) freePrefillBuffer(address uint64, bytes int) error {
	i := slices.Index(r.allocations, address)
	if i < 0 {
		return fmt.Errorf("CUDA prefill buffer is unavailable")
	}
	if err := routedCUDAError("free CUDA dense buffer", r.d.free(address)); err != nil {
		return err
	}
	r.allocations = slices.Delete(r.allocations, i, i+1)
	r.stats.TotalDeviceBufferBytes -= uint64(bytes)
	return nil
}

type prefillMatrix struct {
	ptr        *uint64
	weight     backend.Q4Projection
	rows, cols int
}

type prefillVector struct {
	ptr  *uint64
	data []float32
}

func (r *RoutedQ4) loadPrefillWeights(matrices []prefillMatrix, vectors ...prefillVector) (_ uint64, err error) {
	type part struct {
		ptr   *uint64
		data  unsafe.Pointer
		bytes int
	}
	var parts []part
	var bytes int
	for _, matrix := range matrices {
		w := matrix.weight
		if w.Rows != matrix.rows || w.Cols != matrix.cols || w.Cols%backend.RoutedQ4GroupSize != 0 ||
			len(w.Codes) != matrix.rows*(matrix.cols/2) || len(w.Scales) != matrix.rows*(matrix.cols/backend.RoutedQ4GroupSize) {
			return 0, fmt.Errorf("invalid dense prefill group-64 Q4 projection")
		}
		parts = append(parts, part{matrix.ptr, unsafe.Pointer(unsafe.SliceData(w.Codes)), len(w.Codes)},
			part{nil, unsafe.Pointer(unsafe.SliceData(w.Scales)), 4 * len(w.Scales)})
		bytes += len(w.Codes) + 4*len(w.Scales)
	}
	for _, v := range vectors {
		parts = append(parts, part{v.ptr, unsafe.Pointer(unsafe.SliceData(v.data)), 4 * len(v.data)})
		bytes += 4 * len(v.data)
	}
	var allocation uint64
	if err = routedCUDAError("allocate dense prefill weights", r.d.alloc(&allocation, uintptr(bytes))); err != nil {
		return 0, err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, routedCUDAError("free incomplete prefill weights", r.d.free(allocation)))
		}
	}()
	address := allocation
	for _, part := range parts {
		if part.ptr != nil {
			*part.ptr = address
		}
		if err = routedCUDAError("upload dense prefill weights", r.d.upload(address, part.data, uintptr(part.bytes))); err != nil {
			return 0, err
		}
		address += uint64(part.bytes)
	}
	r.allocations = append(r.allocations, allocation)
	return uint64(bytes), nil
}

func (r *RoutedQ4) uploadPrefillVectors(vectors ...prefillVector) error {
	for _, v := range vectors {
		if len(v.data) == 0 {
			continue
		}
		if err := routedCUDAError("upload dense prefill activations", r.d.upload(*v.ptr, unsafe.Pointer(&v.data[0]), uintptr(4*len(v.data)))); err != nil {
			return err
		}
	}
	return nil
}

func (r *RoutedQ4) readPrefillVectors(vectors ...prefillVector) error {
	for _, v := range vectors {
		if len(v.data) == 0 {
			continue
		}
		if err := routedCUDAError("read dense prefill activations", r.d.download(unsafe.Pointer(&v.data[0]), *v.ptr, uintptr(4*len(v.data)))); err != nil {
			return err
		}
	}
	return nil
}

func prefillAVXMode(cols int) int32 {
	if backend.Q4MatVecQuantizesInput(cols, backend.RoutedQ4GroupSize) {
		return 1
	}
	return 0
}

func validPrefillEpsilon(eps float32) bool {
	return eps > 0 && !math.IsInf(float64(eps), 0)
}

type residentMixLayer struct {
	down, up, norm, inject uint64
	epsilon                float32
}

type residentResidualMix struct {
	residentQ4Projector
	layers                                                    [][2]residentMixLayer
	streams, hidden, rank, tokens                             int
	normalize, activate, combine, inject, injectTiled         uintptr
	decodeNorm, decodeDown, decodeUp                          uintptr
	shortDown, batchDown, pairDown, pairUp, tripleUp, batchUp uintptr
	add, addNorm, fused4                                      uintptr
	input, low, gates, mixed, injection                       uint64
	decodeOutput                                              []float32
	layerOutput                                               []float32
}

func (m *ResidentExperts) newResidualMix(streams, rank int) (*residentResidualMix, error) {
	r := m.r
	s := &residentResidualMix{streams: streams, hidden: r.hidden, rank: rank, tokens: m.prefill.tokens,
		layers: make([][2]residentMixLayer, len(m.banks))}
	if err := r.loadPrefillKernels(prefillKernel{"eos_rmoe_residual_norm", &s.normalize},
		prefillKernel{"eos_rmoe_residual_activation", &s.activate}, prefillKernel{"eos_rmoe_residual_combine", &s.combine},
		prefillKernel{"eos_rmoe_residual_inject_weights", &s.inject},
		prefillKernel{"eos_rmoe_residual_inject_weights_tiled", &s.injectTiled},
		prefillKernel{"eos_rmoe_residual_decode_norm", &s.decodeNorm}, prefillKernel{"eos_rmoe_residual_decode_down", &s.decodeDown},
		prefillKernel{"eos_rmoe_residual_short_down", &s.shortDown}, prefillKernel{"eos_rmoe_residual_batch_down", &s.batchDown},
		prefillKernel{"eos_rmoe_residual_pair_down", &s.pairDown},
		prefillKernel{"eos_rmoe_residual_pair_up", &s.pairUp}, prefillKernel{"eos_rmoe_residual_triple_up", &s.tripleUp},
		prefillKernel{"eos_rmoe_residual_batch_up", &s.batchUp},
		prefillKernel{"eos_rmoe_residual_decode_up", &s.decodeUp}, prefillKernel{"eos_rmoe_residual_add", &s.add},
		prefillKernel{"eos_rmoe_residual_add_norm", &s.addNorm}); err != nil {
		return nil, err
	}
	if err := s.residentQ4Projector.load(r); err != nil {
		return nil, err
	}
	// The SM75 fallback module does not contain the tensor core specialization.
	if enableResidentResidualWarp4(r.smMajor, r.smMinor, r.densePrefillSM80) && s.tokens == 1024 && s.hidden == 2048 && rank == 256 && streams == 4 {
		var kernel uintptr
		if r.d.function(&kernel, r.densePrefillModule, "eos_rmoe_residual_warp4") == 0 {
			s.fused4 = kernel
		}
	}
	width := s.hidden * streams
	activationElements := s.tokens * max(width, rank)
	buffers := []prefillBuffer{
		{&s.low, s.tokens * rank}, {&s.mixed, s.tokens * s.hidden},
		{&s.quantized, activationElements / 4}, {&s.inputScales, activationElements / backend.RoutedQ4GroupSize},
		{&s.injection, s.tokens * streams},
	}
	if m.delta != nil && m.delta.qkv != 0 && m.delta.tokens >= s.tokens && m.delta.shape.qkvRows() >= width {
		s.input = m.delta.qkv
	} else {
		buffers = append([]prefillBuffer{{&s.input, s.tokens * width}}, buffers...)
	}
	gates := prefillBuffer{&s.gates, s.tokens * width}
	if !m.prefill.reuseScratch(gates) {
		buffers = append(buffers, gates)
	}
	if err := r.allocatePrefillBuffers(buffers...); err != nil {
		return nil, err
	}
	if s.streams == 4 {
		s.decodeOutput = make([]float32, s.hidden+s.streams)
		s.layerOutput = make([]float32, width+s.hidden+s.streams)
	}
	return s, nil
}

func (m *ResidentExperts) LoadResidualMix(layer int, mlp bool, weights backend.ResidualMixWeights) error {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 || m.prefill == nil || layer < 0 || layer >= len(m.banks) {
		return fmt.Errorf("residual mixing requires an open CUDA block workspace and valid layer")
	}
	streams, rank := weights.Streams, weights.Down.Rows
	if streams < 1 || streams > 128 || rank < 1 || rank > 16384 || rank%backend.RoutedQ4GroupSize != 0 || !validPrefillEpsilon(weights.Epsilon) {
		return fmt.Errorf("invalid CUDA residual mixing geometry")
	}
	width := r.hidden * streams
	if len(weights.Norm) != width || len(weights.Injection) != width*streams {
		return fmt.Errorf("invalid CUDA residual mixing vectors")
	}
	return r.withContext(func() error {
		if m.residual == nil {
			var err error
			m.residual, err = m.newResidualMix(streams, rank)
			if err != nil {
				return err
			}
		}
		mix := &m.residual.layers[layer][residualMixIndex(mlp)]
		if m.residual.streams != streams || m.residual.rank != rank || mix.down != 0 {
			return fmt.Errorf("residual mixer already loaded or has different geometry")
		}
		data := residentMixLayer{epsilon: weights.Epsilon}
		bytes, err := r.loadPrefillWeights([]prefillMatrix{
			{&data.down, weights.Down, rank, width}, {&data.up, weights.Up, width, rank},
		}, prefillVector{&data.norm, weights.Norm}, prefillVector{&data.inject, weights.Injection})
		if err != nil {
			return err
		}
		r.stats.ResidentResidualMixBytes += bytes
		*mix = data
		return nil
	})
}

func residualMixIndex(mlp bool) int {
	if mlp {
		return 1
	}
	return 0
}

func (m *ResidentExperts) ForwardResidualMix(layer int, mlp bool, mixed, injection, streams []float32) error {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	s := m.residual
	if r.lib == 0 || s == nil || layer < 0 || layer >= len(s.layers) || s.layers[layer][residualMixIndex(mlp)].down == 0 {
		return fmt.Errorf("CUDA residual mixer is unavailable")
	}
	width := s.hidden * s.streams
	tokens := len(streams) / width
	if tokens < 1 || tokens > s.tokens || len(streams) != tokens*width || len(mixed) != tokens*s.hidden || len(injection) != tokens*s.streams {
		return fmt.Errorf("invalid CUDA residual mixing buffers")
	}
	started := time.Now()
	if err := r.withContext(func() error {
		if err := r.uploadPrefillVectors(prefillVector{&s.input, streams}); err != nil {
			return err
		}
		weights := s.layers[layer][residualMixIndex(mlp)]
		if tokens == 1 && s.hasDecodeKernels() {
			gate := s.mixed + uint64(4*s.hidden)
			if err := s.forwardDecode(r, weights, s.input, s.mixed, gate); err != nil {
				return err
			}
			if err := r.readPrefillVectors(prefillVector{&s.mixed, s.decodeOutput}); err != nil {
				return err
			}
			copy(mixed, s.decodeOutput[:s.hidden])
			copy(injection, s.decodeOutput[s.hidden:])
			return nil
		}
		if err := s.forward(r, weights, tokens, s.input); err != nil {
			return err
		}
		return r.readPrefillVectors(prefillVector{&s.mixed, mixed}, prefillVector{&s.injection, injection})
	}); err != nil {
		return err
	}
	r.stats.ResidualMixBlocks++
	r.stats.ResidualMixTokens += uint64(tokens)
	r.stats.ResidualMixNanos += uint64(time.Since(started))
	return nil
}

func (s *residentResidualMix) hasDecodeKernels() bool {
	width := s.hidden * s.streams
	return s.streams == 4 && s.tokens >= 2 && 4*width/backend.RoutedQ4GroupSize <= 48<<10 &&
		prefillAVXMode(s.hidden) != 0 && prefillAVXMode(s.rank) != 0
}

func (s *residentResidualMix) hasShortKernels(tokens int) bool {
	width := s.hidden * s.streams
	if tokens < 2 || !s.hasDecodeKernels() {
		return false
	}
	if tokens <= 8 {
		return width >= 4096 && width <= 16384 && s.rank <= 256
	}
	return tokens <= residentBatchMaxTokens && width == 8192 && s.rank == 256 && s.batchDown != 0 && s.batchUp != 0
}

func (s *residentResidualMix) injectDecode(r *RoutedQ4, streams, update, gates uint64) error {
	return s.injectBlock(r, streams, update, gates, 1)
}

func (s *residentResidualMix) injectBlock(r *RoutedQ4, streams, update, gates uint64, tokens int) error {
	const threads = 128
	hidden, width := int32(s.hidden), int32(s.hidden*s.streams)
	vecs := (int(width) + 3) / 4
	return r.gpuLaunch(s.add, (vecs+threads-1)/threads, tokens, threads, unsafe.Pointer(&streams),
		unsafe.Pointer(&update), unsafe.Pointer(&gates), unsafe.Pointer(&hidden), unsafe.Pointer(&width))
}

func (s *residentResidualMix) shortNormThreads() int {
	if s.hidden == 2048 {
		return 512
	}
	return 128
}

func (s *residentResidualMix) injectBeforeMix(r *RoutedQ4, weights residentMixLayer, streams, update uint64, tokens int) error {
	if s.hasShortKernels(tokens) {
		hidden := int32(s.hidden)
		if err := r.gpuLaunch(s.addNorm, s.streams, tokens, s.shortNormThreads(),
			unsafe.Pointer(&streams), unsafe.Pointer(&update), unsafe.Pointer(&s.injection), unsafe.Pointer(&weights.norm),
			unsafe.Pointer(&s.input), unsafe.Pointer(&s.quantized), unsafe.Pointer(&s.inputScales),
			unsafe.Pointer(&hidden), unsafe.Pointer(&weights.epsilon)); err != nil {
			return err
		}
		if err := s.enqueueShortDown(r, weights, tokens); err != nil {
			return err
		}
		return s.finishBlock(r, weights, tokens)
	}
	if s.hidden%backend.RoutedQ4GroupSize == 0 && s.addNorm != 0 {
		const threads = 128
		cols, streamCount := int32(s.hidden), int32(s.streams)
		width := s.hidden * s.streams
		invStreams := 1 / float32(s.streams)
		if err := r.gpuLaunch(s.addNorm, s.streams, tokens, threads,
			unsafe.Pointer(&streams), unsafe.Pointer(&update), unsafe.Pointer(&s.injection), unsafe.Pointer(&weights.norm),
			unsafe.Pointer(&s.input), unsafe.Pointer(&s.quantized), unsafe.Pointer(&s.inputScales),
			unsafe.Pointer(&cols), unsafe.Pointer(&weights.epsilon)); err != nil {
			return err
		}
		mode := prefillAVXMode(width)
		widthParam := int32(width)
		if weights.inject != 0 {
			if mode != 0 && tokens >= 16 && s.injectTiled != 0 {
				tokCount := int32(tokens)
				if err := r.gpuLaunch(s.injectTiled, s.streams, (tokens+31)/32, 256, unsafe.Pointer(&s.input), unsafe.Pointer(&weights.inject),
					unsafe.Pointer(&s.injection), unsafe.Pointer(&widthParam), unsafe.Pointer(&streamCount), unsafe.Pointer(&tokCount), unsafe.Pointer(&invStreams)); err != nil {
					return err
				}
			} else if err := r.gpuLaunch(s.inject, (s.streams+3)/4, tokens, 32, unsafe.Pointer(&s.input), unsafe.Pointer(&weights.inject),
				unsafe.Pointer(&s.injection), unsafe.Pointer(&widthParam), unsafe.Pointer(&streamCount), unsafe.Pointer(&invStreams), unsafe.Pointer(&mode)); err != nil {
				return err
			}
		}
		if err := s.project(r, weights.down, s.input, s.low, s.rank, width, tokens, true); err != nil {
			return err
		}
		elements := int32(tokens * s.rank)
		if err := r.gpuLaunch(s.activate, (int(elements)+threads-1)/threads, 1, threads,
			unsafe.Pointer(&s.low), unsafe.Pointer(&elements), unsafe.Pointer(&invStreams)); err != nil {
			return err
		}
		return s.finishBlock(r, weights, tokens)
	}
	if err := s.injectBlock(r, streams, update, s.injection, tokens); err != nil {
		return err
	}
	return s.forward(r, weights, tokens, streams)
}

func (s *residentResidualMix) forwardDecode(r *RoutedQ4, weights residentMixLayer, input, mixed, injection uint64) error {
	return s.forwardDecodeWithInject(r, weights, input, 0, 0, mixed, injection)
}

func (s *residentResidualMix) forwardDecodeAfterInject(r *RoutedQ4, weights residentMixLayer, streams, update, prevGates, mixed, injection uint64) error {
	return s.forwardDecodeWithInject(r, weights, streams, update, prevGates, mixed, injection)
}

func (s *residentResidualMix) forwardDecodeWithInject(r *RoutedQ4, weights residentMixLayer, input, update, prevGates, mixed, injection uint64) error {
	const threads = 128
	normThreads := s.shortNormThreads()
	hidden, rank := int32(s.hidden), int32(s.rank)
	width := hidden * int32(s.streams)
	if update != 0 && s.addNorm != 0 {
		if err := r.gpuLaunch(s.addNorm, s.streams, 1, normThreads, unsafe.Pointer(&input), unsafe.Pointer(&update), unsafe.Pointer(&prevGates),
			unsafe.Pointer(&weights.norm), unsafe.Pointer(&s.input), unsafe.Pointer(&s.quantized), unsafe.Pointer(&s.inputScales),
			unsafe.Pointer(&hidden), unsafe.Pointer(&weights.epsilon)); err != nil {
			return err
		}
	} else {
		if update != 0 {
			if err := s.injectDecode(r, input, update, prevGates); err != nil {
				return err
			}
		}
		if err := r.gpuLaunch(s.decodeNorm, s.streams, 1, normThreads, unsafe.Pointer(&input), unsafe.Pointer(&s.input), unsafe.Pointer(&weights.norm),
			unsafe.Pointer(&s.quantized), unsafe.Pointer(&s.inputScales), unsafe.Pointer(&hidden), unsafe.Pointer(&weights.epsilon)); err != nil {
			return err
		}
	}
	blocks := s.rank
	if weights.inject != 0 {
		blocks += s.streams
	}
	if err := r.gpuLaunch(s.decodeDown, blocks, 1, 2*threads, unsafe.Pointer(&weights.down),
		unsafe.Pointer(&s.quantized), unsafe.Pointer(&s.inputScales), unsafe.Pointer(&s.input), unsafe.Pointer(&weights.inject),
		unsafe.Pointer(&s.low), unsafe.Pointer(&injection), unsafe.Pointer(&rank), unsafe.Pointer(&width)); err != nil {
		return err
	}
	var lowPtr uint64
	if s.rank <= 256 && s.rank%backend.RoutedQ4GroupSize == 0 {
		lowPtr = s.low
	} else {
		if _, err := s.quantizeInput(r, s.low, s.rank, 1); err != nil {
			return err
		}
	}
	const upThreads = 256
	columnsPerBlock := upThreads / 32
	if s.rank == 256 {
		columnsPerBlock *= 2
	}
	return r.gpuLaunch(s.decodeUp, (s.hidden+columnsPerBlock-1)/columnsPerBlock, 1, upThreads, unsafe.Pointer(&weights.up),
		unsafe.Pointer(&s.quantized), unsafe.Pointer(&s.inputScales), unsafe.Pointer(&s.input), unsafe.Pointer(&mixed),
		unsafe.Pointer(&lowPtr), unsafe.Pointer(&hidden), unsafe.Pointer(&rank))
}

func (s *residentResidualMix) forward(r *RoutedQ4, weights residentMixLayer, tokens int, source uint64) error {
	const threads = 128
	cols, streamCount := int32(s.hidden), int32(s.streams)
	width := s.hidden * s.streams
	invStreams := 1 / float32(s.streams)
	if s.hasShortKernels(tokens) {
		if err := s.forwardShortDown(r, weights, tokens, source); err != nil {
			return err
		}
		return s.finishBlock(r, weights, tokens)
	}
	// Fuse RMSNorm + group-64 int8 quantization in prefill too (eliminates 81 separate quantize launches!).
	quantized := false
	if s.hidden%backend.RoutedQ4GroupSize == 0 {
		if err := r.gpuLaunch(s.decodeNorm, s.streams, tokens, threads, unsafe.Pointer(&source), unsafe.Pointer(&s.input), unsafe.Pointer(&weights.norm),
			unsafe.Pointer(&s.quantized), unsafe.Pointer(&s.inputScales), unsafe.Pointer(&cols), unsafe.Pointer(&weights.epsilon)); err != nil {
			return err
		}
		quantized = true
	} else {
		if err := r.gpuLaunch(s.normalize, s.streams, tokens, threads, unsafe.Pointer(&source), unsafe.Pointer(&s.input), unsafe.Pointer(&weights.norm),
			unsafe.Pointer(&cols), unsafe.Pointer(&weights.epsilon)); err != nil {
			return err
		}
	}
	mode := prefillAVXMode(width)
	widthParam := int32(width)
	if weights.inject != 0 {
		if mode != 0 && tokens >= 16 && s.injectTiled != 0 {
			tokCount := int32(tokens)
			if err := r.gpuLaunch(s.injectTiled, s.streams, (tokens+31)/32, 256, unsafe.Pointer(&s.input), unsafe.Pointer(&weights.inject),
				unsafe.Pointer(&s.injection), unsafe.Pointer(&widthParam), unsafe.Pointer(&streamCount), unsafe.Pointer(&tokCount), unsafe.Pointer(&invStreams)); err != nil {
				return err
			}
		} else if err := r.gpuLaunch(s.inject, (s.streams+3)/4, tokens, 32, unsafe.Pointer(&s.input), unsafe.Pointer(&weights.inject),
			unsafe.Pointer(&s.injection), unsafe.Pointer(&widthParam), unsafe.Pointer(&streamCount), unsafe.Pointer(&invStreams), unsafe.Pointer(&mode)); err != nil {
			return err
		}
	}
	if !quantized {
		var err error
		quantized, err = s.quantizeInput(r, s.input, width, tokens)
		if err != nil {
			return err
		}
	}
	if err := s.project(r, weights.down, s.input, s.low, s.rank, width, tokens, quantized); err != nil {
		return err
	}
	elements := int32(tokens * s.rank)
	if err := r.gpuLaunch(s.activate, (int(elements)+threads-1)/threads, 1, threads,
		unsafe.Pointer(&s.low), unsafe.Pointer(&elements), unsafe.Pointer(&invStreams)); err != nil {
		return err
	}
	return s.finishBlock(r, weights, tokens)
}

func (s *residentResidualMix) forwardShortDown(r *RoutedQ4, weights residentMixLayer, tokens int, input uint64) error {
	hidden := int32(s.hidden)
	if err := r.gpuLaunch(s.decodeNorm, s.streams, tokens, s.shortNormThreads(), unsafe.Pointer(&input), unsafe.Pointer(&s.input), unsafe.Pointer(&weights.norm),
		unsafe.Pointer(&s.quantized), unsafe.Pointer(&s.inputScales), unsafe.Pointer(&hidden), unsafe.Pointer(&weights.epsilon)); err != nil {
		return err
	}
	return s.enqueueShortDown(r, weights, tokens)
}

func (s *residentResidualMix) enqueueShortDown(r *RoutedQ4, weights residentMixLayer, tokens int) error {
	const threads = 128
	rank, width, n := int32(s.rank), int32(s.hidden*s.streams), int32(tokens)
	if tokens >= 2 && tokens <= residentBatchMaxTokens && s.hidden*s.streams == 8192 && weights.down&7 == 0 && s.quantized&15 == 0 && s.batchDown != 0 {
		blocks := (s.rank + 15) / 16
		if weights.inject != 0 {
			blocks += s.streams
		}
		return r.gpuLaunch(s.batchDown, blocks, (tokens+7)/8, 2*threads, unsafe.Pointer(&weights.down),
			unsafe.Pointer(&s.quantized), unsafe.Pointer(&s.inputScales), unsafe.Pointer(&s.input), unsafe.Pointer(&weights.inject),
			unsafe.Pointer(&s.low), unsafe.Pointer(&s.injection), unsafe.Pointer(&rank), unsafe.Pointer(&width), unsafe.Pointer(&n))
	}
	blocks := s.rank
	if weights.inject != 0 {
		blocks += s.streams
	}
	return r.gpuLaunch(s.shortDown, blocks, 1, 2*threads, unsafe.Pointer(&weights.down),
		unsafe.Pointer(&s.quantized), unsafe.Pointer(&s.inputScales), unsafe.Pointer(&s.input), unsafe.Pointer(&weights.inject),
		unsafe.Pointer(&s.low), unsafe.Pointer(&s.injection), unsafe.Pointer(&rank), unsafe.Pointer(&width), unsafe.Pointer(&n))
}

func (s *residentResidualMix) finishBlock(r *RoutedQ4, weights residentMixLayer, tokens int) error {
	const threads = 128
	cols, streamCount := int32(s.hidden), int32(s.streams)
	invStreams := 1 / float32(s.streams)
	if tokens >= 2 && tokens <= residentBatchMaxTokens && s.rank == 256 && weights.up&15 == 0 && s.batchUp != 0 && s.hasDecodeKernels() {
		hidden, rank, tokCount := int32(s.hidden), int32(s.rank), int32(tokens)
		const upThreads = 128
		const columnsPerBlock = 16
		lowPtr := s.low
		return r.gpuLaunch(s.batchUp, (s.hidden+columnsPerBlock-1)/columnsPerBlock, (tokens+7)/8, upThreads, unsafe.Pointer(&weights.up),
			unsafe.Pointer(&s.quantized), unsafe.Pointer(&s.inputScales), unsafe.Pointer(&s.input), unsafe.Pointer(&s.mixed),
			unsafe.Pointer(&lowPtr), unsafe.Pointer(&hidden), unsafe.Pointer(&rank), unsafe.Pointer(&tokCount))
	}
	if (tokens == 2 || tokens == 3) && s.hasDecodeKernels() {
		var lowPtr uint64
		if s.rank <= 256 && s.rank%backend.RoutedQ4GroupSize == 0 {
			lowPtr = s.low
		} else {
			quantized, err := s.quantizeInput(r, s.low, s.rank, tokens)
			if err != nil {
				return err
			}
			if !quantized {
				goto fallback
			}
		}
		hidden, rank := int32(s.hidden), int32(s.rank)
		const upThreads = 256
		columnsPerBlock := upThreads / 32
		if s.rank == 256 {
			columnsPerBlock *= 2
		}
		kernel := s.pairUp
		if tokens == 3 {
			kernel = s.tripleUp
		}
		return r.gpuLaunch(kernel, (s.hidden+columnsPerBlock-1)/columnsPerBlock, 1, upThreads, unsafe.Pointer(&weights.up),
			unsafe.Pointer(&s.quantized), unsafe.Pointer(&s.inputScales), unsafe.Pointer(&s.input), unsafe.Pointer(&s.mixed),
			unsafe.Pointer(&lowPtr), unsafe.Pointer(&hidden), unsafe.Pointer(&rank))
	}
fallback:
	quantized, err := s.quantizeInput(r, s.low, s.rank, tokens)
	if err != nil {
		return err
	}
	if quantized && tokens == 1024 && s.fused4 != 0 {
		return r.gpuLaunch(s.fused4, 128, 16, 256, unsafe.Pointer(&weights.up), unsafe.Pointer(&s.quantized), unsafe.Pointer(&s.inputScales), unsafe.Pointer(&s.input), unsafe.Pointer(&s.mixed))
	}
	if err := s.project(r, weights.up, s.low, s.gates, s.hidden*s.streams, s.rank, tokens, quantized); err != nil {
		return err
	}
	return r.gpuLaunch(s.combine, (s.hidden+threads-1)/threads, tokens, threads, unsafe.Pointer(&s.input), unsafe.Pointer(&s.gates),
		unsafe.Pointer(&s.mixed), unsafe.Pointer(&cols), unsafe.Pointer(&streamCount), unsafe.Pointer(&invStreams))
}
