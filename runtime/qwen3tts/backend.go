package qwen3tts

import (
	"fmt"
	"math"
	"runtime"
	"sync"
)

// DecoderStepper executes incremental causal Transformer forward passes over
// continuous input embeddings (used for both Talker and CodePredictor).
//
// embeds is flattened row-major [seqLen, hiddenSize].
// When computeLogits is true, logits holds the last token's logits [vocabSize].
// lastHidden always holds the last token's post-norm hidden state [hiddenSize].
type DecoderStepper interface {
	ForwardEmbeddings(embeds []float32, computeLogits bool) (logits []float32, lastHidden []float32, err error)
	Reset()
	SeqLen() int
	Snapshot() (any, error)
	Restore(snap any) error
	Close() error
}

// DualCacheStepper is optionally implemented by DecoderStepper backends to support
// zero-copy dual-branch Classifier-Free Guidance without duplicating model weights.
type DualCacheStepper interface {
	SetActiveCache(slot int) error // 0 = primary, 1 = secondary (lazily allocated)
	ResetCache(slot int)
}

// DualBatchStepper is optionally implemented by DecoderStepper backends to run
// both CFG branches (slot 0 and slot 1) in a single fused pass sharing weight reads.
type DualBatchStepper interface {
	ForwardEmbeddingsDual(embed0, embed1 []float32, computeLogits bool) (logits0, hidden0, logits1, hidden1 []float32, err error)
}

// MultiBatchStepper is optionally implemented by DecoderStepper backends to run
// up to MaxBatchSlots() concurrent decode sequences in a single fused pass sharing
// weight reads across all active slots.
//
// embeds is flattened row-major [len(slots) * hidden].
// When computeLogits is true, logits holds flattened [len(slots) * vocab].
// hiddens always holds flattened [len(slots) * hidden].
type MultiBatchStepper interface {
	MaxBatchSlots() int
	EnsureBatchSlots(n int) error
	ResetCache(slot int)
	SetActiveCache(slot int) error
	ForwardEmbeddingsBatch(slots []int, embeds []float32, computeLogits bool) (logits []float32, hiddens []float32, err error)
}

// Codec12HzDecoder decodes discrete 12Hz RVQ codes (flattened [frames, numQuantizers])
// into mono 24 kHz float32 audio samples clamped to [-1, 1].
type Codec12HzDecoder interface {
	Decode(codes []int32, frames int) ([]float32, error)
	Close() error
}

// CodePredictorFastPath executes all nSub sub-codebook autoregressive steps
// (prefill [pastHidden, talker_codec_embed(code0)] + nSub-1 decode steps),
// samples outSub[0..nSub-1], and optionally accumulates sumEmbed[talkerH] =
// talker_codec_embed(code0) + sum_{g=1..nSub} cp_codec_embed[g-1](outSub[g-1]).
// If sumEmbed is non-nil (len == talkerH), implementations must write the full
// sum into sumEmbed; returning a nil error guarantees outSub (and sumEmbed if
// non-nil) are populated.
type CodePredictorFastPath interface {
	PredictFrame(
		pastHidden []float32,
		code0 int32,
		outSub []int32,
		sumEmbed []float32,
		doSample bool,
		temperature float64,
		topK int,
		topP float64,
		seed uint64,
	) error
	Close() error
}

// Qwen3StepperSpec configures a CPU Qwen3-family Transformer decoder.
type Qwen3StepperSpec struct {
	HiddenSize        int
	IntermediateSize  int
	NumLayers         int
	NumAttentionHeads int
	NumKeyValueHeads  int
	HeadDim           int
	RMSNormEps        float64
	RopeTheta         float64
	SlidingWindow     int // 0 disables sliding window
	HasQKNorm         bool
	HasLayerScale     bool
	Layers            []DecoderLayerWeights
	FinalNorm         []float32
	LMHead            *LinearWeight // optional; required if computeLogits=true
}

type cpuKVCacheSnapshot struct {
	seqLen int
	k      [][]float32
	v      [][]float32
}

// cpuQwen3Stepper is the pure-Go reference implementation of DecoderStepper.
// It supports GQA, optional q_norm/k_norm, NeoX 1D RoPE (rotate_half),
// optional sliding-window attention, and optional layer scales.
type cpuQwen3Stepper struct {
	spec    Qwen3StepperSpec
	seqLen  int
	kvDim   int
	qDim    int
	nGroups int
	scale   float32
	invFreq []float32

	// KV cache: per-layer flattened [seqLen, kvDim].
	kCache [][]float32
	vCache [][]float32

	// Optional secondary KV cache slot for dual-branch Classifier-Free Guidance.
	activeSlot int
	altSeqLen  int
	altKCache  [][]float32
	altVCache  [][]float32

	// Reusable per-step scratch buffers.
	xBuf    []float32
	normBuf []float32
	qBuf    []float32
	kBuf    []float32
	vBuf    []float32
	attnOut []float32
	projBuf []float32
	gateBuf []float32
	upBuf   []float32
	scores  []float32
	cosBuf  []float32
	sinBuf  []float32
}

func newCPUQwen3Stepper(spec Qwen3StepperSpec) (*cpuQwen3Stepper, error) {
	if spec.HiddenSize <= 0 || spec.NumLayers <= 0 || spec.NumAttentionHeads <= 0 || spec.NumKeyValueHeads <= 0 || spec.HeadDim <= 0 {
		return nil, fmt.Errorf("invalid stepper spec dimensions")
	}
	if spec.NumAttentionHeads%spec.NumKeyValueHeads != 0 {
		return nil, fmt.Errorf("q_heads (%d) must be divisible by kv_heads (%d)", spec.NumAttentionHeads, spec.NumKeyValueHeads)
	}
	if len(spec.Layers) != spec.NumLayers {
		return nil, fmt.Errorf("expected %d layers, got %d", spec.NumLayers, len(spec.Layers))
	}
	if spec.HeadDim%2 != 0 {
		return nil, fmt.Errorf("head_dim must be even for RoPE, got %d", spec.HeadDim)
	}
	half := spec.HeadDim / 2
	invFreq := make([]float32, half)
	for i := 0; i < half; i++ {
		invFreq[i] = float32(1.0 / math.Pow(spec.RopeTheta, float64(2*i)/float64(spec.HeadDim)))
	}
	s := &cpuQwen3Stepper{
		spec:    spec,
		kvDim:   spec.NumKeyValueHeads * spec.HeadDim,
		qDim:    spec.NumAttentionHeads * spec.HeadDim,
		nGroups: spec.NumAttentionHeads / spec.NumKeyValueHeads,
		scale:   float32(1.0 / math.Sqrt(float64(spec.HeadDim))),
		invFreq: invFreq,
		kCache:  make([][]float32, spec.NumLayers),
		vCache:  make([][]float32, spec.NumLayers),
	}
	return s, nil
}

func (s *cpuQwen3Stepper) Reset() {
	s.seqLen = 0
	for i := range s.kCache {
		s.kCache[i] = s.kCache[i][:0]
		s.vCache[i] = s.vCache[i][:0]
	}
}

func (s *cpuQwen3Stepper) SetActiveCache(slot int) error {
	if slot != 0 && slot != 1 {
		return fmt.Errorf("invalid cache slot %d (want 0 or 1)", slot)
	}
	if slot == s.activeSlot {
		return nil
	}
	if slot == 1 && s.altKCache == nil {
		s.altKCache = make([][]float32, s.spec.NumLayers)
		s.altVCache = make([][]float32, s.spec.NumLayers)
	}
	s.seqLen, s.altSeqLen = s.altSeqLen, s.seqLen
	s.kCache, s.altKCache = s.altKCache, s.kCache
	s.vCache, s.altVCache = s.altVCache, s.vCache
	s.activeSlot = slot
	return nil
}

func (s *cpuQwen3Stepper) ResetCache(slot int) {
	if slot == s.activeSlot {
		s.Reset()
		return
	}
	if slot == 0 || slot == 1 {
		s.altSeqLen = 0
		for i := range s.altKCache {
			s.altKCache[i] = s.altKCache[i][:0]
			s.altVCache[i] = s.altVCache[i][:0]
		}
	}
}

func (s *cpuQwen3Stepper) SeqLen() int {
	return s.seqLen
}

func (s *cpuQwen3Stepper) Snapshot() (any, error) {
	snap := &cpuKVCacheSnapshot{
		seqLen: s.seqLen,
		k:      make([][]float32, s.spec.NumLayers),
		v:      make([][]float32, s.spec.NumLayers),
	}
	for i := 0; i < s.spec.NumLayers; i++ {
		n := s.seqLen * s.kvDim
		if n > 0 {
			snap.k[i] = make([]float32, n)
			copy(snap.k[i], s.kCache[i][:n])
			snap.v[i] = make([]float32, n)
			copy(snap.v[i], s.vCache[i][:n])
		}
	}
	return snap, nil
}

func (s *cpuQwen3Stepper) Restore(raw any) error {
	snap, ok := raw.(*cpuKVCacheSnapshot)
	if !ok || snap == nil {
		return fmt.Errorf("invalid cpu KV cache snapshot type %T", raw)
	}
	if len(snap.k) != s.spec.NumLayers || len(snap.v) != s.spec.NumLayers {
		return fmt.Errorf("KV cache snapshot layer mismatch: got %d, want %d", len(snap.k), s.spec.NumLayers)
	}
	s.seqLen = snap.seqLen
	for i := 0; i < s.spec.NumLayers; i++ {
		n := snap.seqLen * s.kvDim
		if cap(s.kCache[i]) < n {
			s.kCache[i] = make([]float32, n)
		} else {
			s.kCache[i] = s.kCache[i][:n]
		}
		if cap(s.vCache[i]) < n {
			s.vCache[i] = make([]float32, n)
		} else {
			s.vCache[i] = s.vCache[i][:n]
		}
		if n > 0 {
			copy(s.kCache[i], snap.k[i][:n])
			copy(s.vCache[i], snap.v[i][:n])
		}
	}
	return nil
}

func (s *cpuQwen3Stepper) Close() error { return nil }

func growF32(buf []float32, n int) []float32 {
	if cap(buf) < n {
		return make([]float32, n)
	}
	return buf[:n]
}

func (s *cpuQwen3Stepper) ForwardEmbeddings(embeds []float32, computeLogits bool) ([]float32, []float32, error) {
	H := s.spec.HiddenSize
	if len(embeds) == 0 || len(embeds)%H != 0 {
		return nil, nil, fmt.Errorf("invalid embeds length %d for hidden_size %d", len(embeds), H)
	}
	if computeLogits && s.spec.LMHead == nil {
		return nil, nil, fmt.Errorf("computeLogits requested but LMHead is nil")
	}
	T := len(embeds) / H
	startPos := s.seqLen
	totalLen := startPos + T
	headDim := s.spec.HeadDim
	half := headDim / 2
	eps := float32(s.spec.RMSNormEps)

	s.xBuf = growF32(s.xBuf, T*H)
	copy(s.xBuf, embeds)
	s.normBuf = growF32(s.normBuf, T*H)
	s.qBuf = growF32(s.qBuf, T*s.qDim)
	s.kBuf = growF32(s.kBuf, T*s.kvDim)
	s.vBuf = growF32(s.vBuf, T*s.kvDim)
	s.attnOut = growF32(s.attnOut, T*s.qDim)
	s.projBuf = growF32(s.projBuf, T*H)
	s.gateBuf = growF32(s.gateBuf, T*s.spec.IntermediateSize)
	s.upBuf = growF32(s.upBuf, T*s.spec.IntermediateSize)
	s.cosBuf = growF32(s.cosBuf, T*half)
	s.sinBuf = growF32(s.sinBuf, T*half)
	s.scores = growF32(s.scores, totalLen)

	for t := 0; t < T; t++ {
		pos := float64(startPos + t)
		base := t * half
		for i := 0; i < half; i++ {
			angle := pos * float64(s.invFreq[i])
			s.cosBuf[base+i] = float32(math.Cos(angle))
			s.sinBuf[base+i] = float32(math.Sin(angle))
		}
	}

	for l := 0; l < s.spec.NumLayers; l++ {
		layer := &s.spec.Layers[l]

		// 1. Input RMSNorm
		for t := 0; t < T; t++ {
			rmsNormInto(s.normBuf[t*H:(t+1)*H], s.xBuf[t*H:(t+1)*H], layer.InputNorm, eps)
		}

		// 2. Q/K/V projections
		layer.QProj.MatMul(s.qBuf, s.normBuf, T)
		layer.KProj.MatMul(s.kBuf, s.normBuf, T)
		layer.VProj.MatMul(s.vBuf, s.normBuf, T)

		// 3. Optional per-head q_norm / k_norm + NeoX RoPE (rotate_half)
		for t := 0; t < T; t++ {
			cos := s.cosBuf[t*half : (t+1)*half]
			sin := s.sinBuf[t*half : (t+1)*half]
			for h := 0; h < s.spec.NumAttentionHeads; h++ {
				q := s.qBuf[t*s.qDim+h*headDim : t*s.qDim+(h+1)*headDim]
				if s.spec.HasQKNorm && len(layer.QNorm) == headDim {
					rmsNormInto(q, q, layer.QNorm, eps)
				}
				applyNeoXRoPE(q, cos, sin)
			}
			for h := 0; h < s.spec.NumKeyValueHeads; h++ {
				k := s.kBuf[t*s.kvDim+h*headDim : t*s.kvDim+(h+1)*headDim]
				if s.spec.HasQKNorm && len(layer.KNorm) == headDim {
					rmsNormInto(k, k, layer.KNorm, eps)
				}
				applyNeoXRoPE(k, cos, sin)
			}
		}

		// 4. Append K/V to cache
		s.kCache[l] = append(s.kCache[l][:startPos*s.kvDim], s.kBuf[:T*s.kvDim]...)
		s.vCache[l] = append(s.vCache[l][:startPos*s.kvDim], s.vBuf[:T*s.kvDim]...)
		kAll := s.kCache[l]
		vAll := s.vCache[l]

		// 5. Causal (optionally sliding-window) GQA attention
		for t := 0; t < T; t++ {
			absPos := startPos + t
			winStart := 0
			if s.spec.SlidingWindow > 0 && absPos-s.spec.SlidingWindow+1 > 0 {
				winStart = absPos - s.spec.SlidingWindow + 1
			}
			nKeys := absPos - winStart + 1
			for h := 0; h < s.spec.NumAttentionHeads; h++ {
				kvh := h / s.nGroups
				q := s.qBuf[t*s.qDim+h*headDim : t*s.qDim+(h+1)*headDim]
				scores := s.scores[:nKeys]
				maxScore := float32(math.Inf(-1))
				for j := 0; j < nKeys; j++ {
					k := kAll[(winStart+j)*s.kvDim+kvh*headDim : (winStart+j)*s.kvDim+(kvh+1)*headDim]
					dot := dotF32(q, k) * s.scale
					scores[j] = dot
					if dot > maxScore {
						maxScore = dot
					}
				}
				var sum float64
				for j := 0; j < nKeys; j++ {
					w := math.Exp(float64(scores[j] - maxScore))
					scores[j] = float32(w)
					sum += w
				}
				invSum := float32(1.0 / sum)
				out := s.attnOut[t*s.qDim+h*headDim : t*s.qDim+(h+1)*headDim]
				clear(out)
				for j := 0; j < nKeys; j++ {
					w := scores[j] * invSum
					v := vAll[(winStart+j)*s.kvDim+kvh*headDim : (winStart+j)*s.kvDim+(kvh+1)*headDim]
					for d := 0; d < headDim; d++ {
						out[d] += w * v[d]
					}
				}
			}
		}

		// 6. O projection + optional layer scale + residual
		layer.OProj.MatMul(s.projBuf, s.attnOut, T)
		if s.spec.HasLayerScale && len(layer.AttnLayerScale) == H {
			for t := 0; t < T; t++ {
				rowX := s.xBuf[t*H : (t+1)*H]
				rowP := s.projBuf[t*H : (t+1)*H]
				for d := 0; d < H; d++ {
					rowX[d] += rowP[d] * layer.AttnLayerScale[d]
				}
			}
		} else {
			for i := 0; i < T*H; i++ {
				s.xBuf[i] += s.projBuf[i]
			}
		}

		// 7. Post-attention RMSNorm + SwiGLU MLP + optional layer scale + residual
		for t := 0; t < T; t++ {
			rmsNormInto(s.normBuf[t*H:(t+1)*H], s.xBuf[t*H:(t+1)*H], layer.PostNorm, eps)
		}
		layer.GateProj.MatMul(s.gateBuf, s.normBuf, T)
		layer.UpProj.MatMul(s.upBuf, s.normBuf, T)
		interTotal := T * s.spec.IntermediateSize
		for i := 0; i < interTotal; i++ {
			g := s.gateBuf[i]
			s.gateBuf[i] = siluF32(g) * s.upBuf[i]
		}
		layer.DownProj.MatMul(s.projBuf, s.gateBuf, T)
		if s.spec.HasLayerScale && len(layer.MLPLayerScale) == H {
			for t := 0; t < T; t++ {
				rowX := s.xBuf[t*H : (t+1)*H]
				rowP := s.projBuf[t*H : (t+1)*H]
				for d := 0; d < H; d++ {
					rowX[d] += rowP[d] * layer.MLPLayerScale[d]
				}
			}
		} else {
			for i := 0; i < T*H; i++ {
				s.xBuf[i] += s.projBuf[i]
			}
		}
	}

	s.seqLen = totalLen

	// Final RMSNorm on the last token.
	lastHidden := make([]float32, H)
	rmsNormInto(lastHidden, s.xBuf[(T-1)*H:T*H], s.spec.FinalNorm, eps)

	var logits []float32
	if computeLogits {
		logits = make([]float32, s.spec.LMHead.Rows)
		s.spec.LMHead.MatVec(logits, lastHidden)
	}
	return logits, lastHidden, nil
}

// ForwardAll applies the transformer from position 0 and returns all post-norm
// hidden states [T, hiddenSize]. Used by Codec12Hz pre_transformer.
func (s *cpuQwen3Stepper) forwardAllNoCache(embeds []float32) ([]float32, error) {
	H := s.spec.HiddenSize
	if len(embeds) == 0 || len(embeds)%H != 0 {
		return nil, fmt.Errorf("invalid embeds length %d for hidden_size %d", len(embeds), H)
	}
	s.Reset()
	T := len(embeds) / H
	if _, _, err := s.ForwardEmbeddings(embeds, false); err != nil {
		return nil, err
	}
	out := make([]float32, T*H)
	eps := float32(s.spec.RMSNormEps)
	for t := 0; t < T; t++ {
		rmsNormInto(out[t*H:(t+1)*H], s.xBuf[t*H:(t+1)*H], s.spec.FinalNorm, eps)
	}
	return out, nil
}

func rmsNormInto(dst, src, weight []float32, eps float32) {
	n := len(src)
	var sumSq float64
	for i := 0; i < n; i++ {
		v := float64(src[i])
		sumSq += v * v
	}
	inv := float32(1.0 / math.Sqrt(sumSq/float64(n)+float64(eps)))
	if len(weight) == n {
		for i := 0; i < n; i++ {
			dst[i] = src[i] * inv * weight[i]
		}
	} else {
		for i := 0; i < n; i++ {
			dst[i] = src[i] * inv
		}
	}
}

func applyNeoXRoPE(vec, cos, sin []float32) {
	half := len(cos)
	for i := 0; i < half; i++ {
		x1 := vec[i]
		x2 := vec[i+half]
		c := cos[i]
		s := sin[i]
		vec[i] = x1*c - x2*s
		vec[i+half] = x2*c + x1*s
	}
}

func siluF32(x float32) float32 {
	return float32(float64(x) / (1.0 + math.Exp(-float64(x))))
}

func dotF32(a, b []float32) float32 {
	var sum float32
	n := len(a)
	i := 0
	for ; i+3 < n; i += 4 {
		sum += a[i]*b[i] + a[i+1]*b[i+1] + a[i+2]*b[i+2] + a[i+3]*b[i+3]
	}
	for ; i < n; i++ {
		sum += a[i] * b[i]
	}
	return sum
}

// parallelRows runs fn(start, end) across up to GOMAXPROCS workers when work is large.
func parallelRows(totalRows, workPerRow int, fn func(start, end int)) {
	const minWork = 65536
	workers := runtime.GOMAXPROCS(0)
	if workers <= 1 || totalRows <= 1 || totalRows*workPerRow < minWork {
		fn(0, totalRows)
		return
	}
	if workers > totalRows {
		workers = totalRows
	}
	chunk := (totalRows + workers - 1) / workers
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		start := w * chunk
		if start >= totalRows {
			break
		}
		end := start + chunk
		if end > totalRows {
			end = totalRows
		}
		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			fn(s, e)
		}(start, end)
	}
	wg.Wait()
}
