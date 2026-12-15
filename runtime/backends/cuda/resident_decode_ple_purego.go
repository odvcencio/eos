//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"fmt"
	"math"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

type residentPLELayer struct {
	key, value, keyNorm, queryNorm, convNorm, conv uint64
	epsilon                                        float32
}

type decodePLEShape struct {
	hidden, streams, embedding, ngram, kernel int
}

func (s decodePLEShape) width() int { return s.hidden * s.streams }

func (s decodePLEShape) historyWords() int { return s.width() * (s.kernel - 1) * s.ngram }

type residentDecodePLE struct {
	residentQ4Projector
	shape                       decodePLEShape
	layers                      []residentPLELayer
	normalize, update, batchUpdate uintptr
	keys, queries, value, gated uint64
}

func (m *ResidentExperts) LoadDecodePLE(layer int, weights backend.RecurrentMoEDecodePLEWeights) error {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 || m.residual == nil || layer < 0 || layer >= len(m.banks) {
		return fmt.Errorf("RecurrentMoE decode PLE requires loaded residual mixers")
	}
	shape := decodePLEShape{r.hidden, m.residual.streams, weights.Key.Cols, weights.NGram, weights.Kernel}
	if shape.embedding <= 0 || shape.embedding > 16384 || shape.embedding%backend.RoutedQ4GroupSize != 0 ||
		shape.ngram < 2 || shape.ngram > 128 || shape.kernel < 1 || shape.kernel > 128 || !validPrefillEpsilon(weights.Epsilon) ||
		len(weights.KeyNorm) != shape.width() || len(weights.QueryNorm) != shape.width() ||
		len(weights.ConvNorm) != shape.width() || len(weights.Conv) != shape.width()*shape.kernel {
		return fmt.Errorf("invalid RecurrentMoE decode PLE geometry")
	}
	return r.withContext(func() error {
		p := m.ple
		if p == nil {
			p = &residentDecodePLE{shape: shape, layers: make([]residentPLELayer, len(m.banks))}
			if err := r.loadPrefillKernels(prefillKernel{"eos_rmoe_decode_ple_norm", &p.normalize},
				prefillKernel{"eos_rmoe_decode_ple_update", &p.update},
				prefillKernel{"eos_rmoe_batch_ple_update", &p.batchUpdate}); err != nil {
				return err
			}
			if err := p.residentQ4Projector.load(r); err != nil {
				return err
			}
			if err := r.allocatePrefillBuffers(prefillBuffer{&p.keys, shape.width()}, prefillBuffer{&p.queries, shape.width()},
				prefillBuffer{&p.gated, shape.width()}, prefillBuffer{&p.value, shape.hidden},
				prefillBuffer{&p.quantized, shape.embedding / 4}, prefillBuffer{&p.inputScales, shape.embedding / backend.RoutedQ4GroupSize}); err != nil {
				return err
			}
			m.ple = p
		}
		if p.shape != shape || p.layers[layer].key != 0 {
			return fmt.Errorf("RecurrentMoE decode PLE layer already loaded or has different geometry")
		}
		data := residentPLELayer{epsilon: weights.Epsilon}
		bytes, err := r.loadPrefillWeights([]prefillMatrix{
			{&data.key, weights.Key, shape.width(), shape.embedding}, {&data.value, weights.Value, shape.hidden, shape.embedding},
		}, prefillVector{&data.keyNorm, weights.KeyNorm}, prefillVector{&data.queryNorm, weights.QueryNorm},
			prefillVector{&data.convNorm, weights.ConvNorm}, prefillVector{&data.conv, weights.Conv})
		if err != nil {
			return err
		}
		p.layers[layer] = data
		r.stats.ResidentDecodePLEBytes += bytes
		return nil
	})
}

func (p *residentDecodePLE) enqueue(r *RoutedQ4, layer int, streams, embedding, history uint64) error {
	s, w := p.shape, p.layers[layer]
	quantized, err := p.quantizeInput(r, embedding, s.embedding, 1)
	if err != nil {
		return err
	}
	if err := p.project(r, w.key, embedding, p.keys, s.width(), s.embedding, 1, quantized); err != nil {
		return err
	}
	if err := p.project(r, w.value, embedding, p.value, s.hidden, s.embedding, 1, quantized); err != nil {
		return err
	}
	const threads = 128
	hidden, count, ngram, kernel := int32(s.hidden), int32(s.streams), int32(s.ngram), int32(s.kernel)
	if err := r.gpuLaunch(p.normalize, 2*s.streams, 1, threads, unsafe.Pointer(&p.keys), unsafe.Pointer(&streams),
		unsafe.Pointer(&p.queries), unsafe.Pointer(&w.keyNorm), unsafe.Pointer(&w.queryNorm), unsafe.Pointer(&hidden),
		unsafe.Pointer(&count), unsafe.Pointer(&w.epsilon)); err != nil {
		return err
	}
	invSqrt, avx := float32(1/math.Sqrt(float64(s.hidden))), prefillAVXMode(s.hidden)
	return r.gpuLaunch(p.update, s.streams, 1, threads, unsafe.Pointer(&streams), unsafe.Pointer(&p.keys),
		unsafe.Pointer(&p.queries), unsafe.Pointer(&p.value), unsafe.Pointer(&p.gated), unsafe.Pointer(&w.convNorm),
		unsafe.Pointer(&w.conv), unsafe.Pointer(&history), unsafe.Pointer(&hidden), unsafe.Pointer(&ngram), unsafe.Pointer(&kernel),
		unsafe.Pointer(&invSqrt), unsafe.Pointer(&w.epsilon), unsafe.Pointer(&avx))
}

func (s *deltaNetDecodeSession) enqueuePrefillPLE(layer, tokens int, embedding uint64) error {
	return s.enqueuePrefillPLETree(layer, tokens, embedding, false, 0)
}

func (s *deltaNetDecodeSession) enqueuePrefillPLETree(layer, tokens int, embedding uint64, treeMode bool, treeParents uint64) error {
	m := s.model
	r, p, f, mix := m.r, m.ple, m.prefillStack, m.residual
	shape, w := p.shape, p.layers[layer]
	projector := p.residentQ4Projector
	projector.quantized, projector.inputScales = f.quantized, f.scales
	q, err := projector.quantizeInput(r, embedding, shape.embedding, tokens)
	if err != nil {
		return err
	}
	// The PLE convolution finishes before the residual mixers use this scratch.
	keys, queries, value := mix.input, mix.gates, mix.mixed
	if err := projector.project(r, w.key, embedding, keys, shape.width(), shape.embedding, tokens, q); err != nil {
		return err
	}
	if err := projector.project(r, w.value, embedding, value, shape.hidden, shape.embedding, tokens, q); err != nil {
		return err
	}
	const threads = 128
	hidden, count := int32(shape.hidden), int32(shape.streams)
	if err := r.gpuLaunch(p.normalize, 2*shape.streams, tokens, threads, unsafe.Pointer(&keys), unsafe.Pointer(&f.streams),
		unsafe.Pointer(&queries), unsafe.Pointer(&w.keyNorm), unsafe.Pointer(&w.queryNorm), unsafe.Pointer(&hidden),
		unsafe.Pointer(&count), unsafe.Pointer(&w.epsilon)); err != nil {
		return err
	}
	invSqrt, avx := float32(1/math.Sqrt(float64(shape.hidden))), prefillAVXMode(shape.hidden)
	if err := r.gpuLaunch(f.pleGate, shape.streams, tokens, threads, unsafe.Pointer(&f.streams), unsafe.Pointer(&keys),
		unsafe.Pointer(&queries), unsafe.Pointer(&value), unsafe.Pointer(&w.convNorm), unsafe.Pointer(&hidden),
		unsafe.Pointer(&invSqrt), unsafe.Pointer(&w.epsilon), unsafe.Pointer(&avx)); err != nil {
		return err
	}
	width, ngram, kernel := int32(shape.width()), int32(shape.ngram), int32(shape.kernel)
	history := s.routed.history[layer]
	blocks := (shape.width() + threads - 1) / threads
	if treeMode && f.pleConvTree != 0 {
		return r.gpuLaunch(f.pleConvTree, blocks, tokens, threads, unsafe.Pointer(&f.streams), unsafe.Pointer(&keys),
			unsafe.Pointer(&w.conv), unsafe.Pointer(&history), unsafe.Pointer(&treeParents),
			unsafe.Pointer(&width), unsafe.Pointer(&ngram), unsafe.Pointer(&kernel))
	}
	if err := r.gpuLaunch(f.pleConv, blocks, tokens, threads, unsafe.Pointer(&f.streams), unsafe.Pointer(&keys),
		unsafe.Pointer(&w.conv), unsafe.Pointer(&history), unsafe.Pointer(&width), unsafe.Pointer(&ngram), unsafe.Pointer(&kernel)); err != nil {
		return err
	}
	if history == 0 {
		return nil
	}
	historyWidth, n := (kernel-1)*ngram, int32(tokens)
	return r.gpuLaunch(f.pleHistory, blocks, 1, threads, unsafe.Pointer(&keys), unsafe.Pointer(&history),
		unsafe.Pointer(&width), unsafe.Pointer(&historyWidth), unsafe.Pointer(&n))
}

func (m *ResidentExperts) enqueueBatchPLE(layer, batch int, embedding, historyPtrs uint64) error {
	r, p, f, mix := m.r, m.ple, m.prefillStack, m.residual
	shape, w := p.shape, p.layers[layer]
	projector := p.residentQ4Projector
	projector.quantized, projector.inputScales = f.quantized, f.scales
	q, err := projector.quantizeInput(r, embedding, shape.embedding, batch)
	if err != nil {
		return err
	}
	keys, queries, value := mix.input, mix.gates, mix.mixed
	if err := projector.project(r, w.key, embedding, keys, shape.width(), shape.embedding, batch, q); err != nil {
		return err
	}
	if err := projector.project(r, w.value, embedding, value, shape.hidden, shape.embedding, batch, q); err != nil {
		return err
	}
	const threads = 128
	hidden, count, ngram, kernel := int32(shape.hidden), int32(shape.streams), int32(shape.ngram), int32(shape.kernel)
	if err := r.gpuLaunch(p.normalize, 2*shape.streams, batch, threads, unsafe.Pointer(&keys), unsafe.Pointer(&f.streams),
		unsafe.Pointer(&queries), unsafe.Pointer(&w.keyNorm), unsafe.Pointer(&w.queryNorm), unsafe.Pointer(&hidden),
		unsafe.Pointer(&count), unsafe.Pointer(&w.epsilon)); err != nil {
		return err
	}
	invSqrt, avx := float32(1/math.Sqrt(float64(shape.hidden))), prefillAVXMode(shape.hidden)
	return r.gpuLaunch(p.batchUpdate, shape.streams, batch, threads, unsafe.Pointer(&f.streams), unsafe.Pointer(&keys),
		unsafe.Pointer(&queries), unsafe.Pointer(&value), unsafe.Pointer(&keys), unsafe.Pointer(&w.convNorm),
		unsafe.Pointer(&w.conv), unsafe.Pointer(&historyPtrs), unsafe.Pointer(&hidden), unsafe.Pointer(&ngram), unsafe.Pointer(&kernel),
		unsafe.Pointer(&invSqrt), unsafe.Pointer(&w.epsilon), unsafe.Pointer(&avx))
}
