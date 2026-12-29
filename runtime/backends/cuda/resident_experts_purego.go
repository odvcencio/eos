//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"runtime"
	"strings"
	"sync"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

// ResidentExperts owns the packed GPU weight banks and reuses one workspace.
// The hot path transfers route IDs, coefficients, and activations.
type ResidentExperts struct {
	r                            *RoutedQ4
	banks                        [][2]uint64
	paged                        *pagedQ4
	uvaBanks                     [][2]bool
	numExperts                   int
	gateBytes, downBytes         int
	kudaQ4, kudaQ4Mapped         uintptr
	kudaTQ3, kudaTQ3Staged       uintptr
	matvec, rotate, swigluRotateFn, rotateOnlyFn uintptr
	softcapSwigluRotateFn        uintptr
	ids, centroids               uint64
	inputWords                   []uint32
	perm, sign1, sign2           uint64
	inputRot, actRot             uint64
	rotationRounds               int32
	tq3                          int32
	vocabWeights                 uint64
	vocabLogits                  uint64
	vocabRows                    int
	vocabInput                   []float32
	vocabArgmax, vocabFinal, vocabGreedyTC8                   uintptr
	vocabTopKPartial, vocabTopKFinal, vocabGatherSelected uintptr
	vocabTopK16TC8, vocabTopK16Partial, vocabTopK16Final  uintptr
	loraDownQ8, loraDownF32, loraUpBF16                   uintptr
	vocabShort, vocabPair, vocabTriple, vocabQuad uintptr
	vocabCandidates, vocabChoice uint64
	vocabRound                   uintptr
	greedyReadout                residentMixLayer
	prefill                      *residentPrefill
	shared                       *residentSharedExpert
	delta                        *residentDeltaNet
	residual                     *residentResidualMix
	indexed                      *residentIndexedAttention
	ple                          *residentDecodePLE
	routedDecode                 *residentRoutedDecode
	prefillStack                 *residentPrefillStack
	mtp                          *residentMTP
	dflash                       *residentDFlash
	pendingDFlash                *deltaNetDecodeSession
	batch                        *residentBatchState
	bankPool                     *ResidentExpertBankPool
	kvFormat                     backend.RecurrentMoEKVFormat
	fp16KV                       bool
	fp16Delta                    bool
}

var (
	_ backend.RecurrentMoESparseIndexerExecutor = (*ResidentExperts)(nil)
	_ backend.RecurrentMoEKVFormatExecutor      = (*ResidentExperts)(nil)
	_ backend.RecurrentMoEDFlashExecutor        = (*ResidentExperts)(nil)
	_ backend.RecurrentMoEGrowableKVSession     = (*deltaNetDecodeSession)(nil)
	_ backend.RecurrentMoEDFlashSession         = (*deltaNetDecodeSession)(nil)
)

// Softcap configures SwiGLU activation caps.
func (m *ResidentExperts) SetSoftcaps(gateCap, upCap float32) error {
	if m.r == nil {
		return fmt.Errorf("resident CUDA experts are unavailable")
	}
	return m.r.SetSoftcaps(gateCap, upCap)
}

// SetFP16State configures whether newly started decode sessions store Indexed
// Attention KV caches and/or DeltaNet recurrent states in IEEE FP16 (halving
// per-session VRAM and state bandwidth while keeping all compute in FP32).
func (m *ResidentExperts) SetFP16State(kv, delta bool) {
	m.r.mu.Lock()
	defer m.r.mu.Unlock()
	m.fp16Delta = delta
	if m.kvFormat == "" || m.kvFormat == backend.RecurrentMoEKVFP32 || m.kvFormat == backend.RecurrentMoEKVFP16 {
		m.fp16KV = kv
		if kv {
			m.kvFormat = backend.RecurrentMoEKVFP16
		} else {
			m.kvFormat = backend.RecurrentMoEKVFP32
		}
	}
}

// SetKVFormat selects the KV cache quantization format (fp32, fp16, q8, q4)
// for newly created CUDA resident decode sessions.
func (m *ResidentExperts) SetKVFormat(format backend.RecurrentMoEKVFormat) error {
	parsed, err := backend.ParseRecurrentMoEKVFormat(string(format))
	if err != nil {
		return err
	}
	m.r.mu.Lock()
	defer m.r.mu.Unlock()
	m.kvFormat = parsed
	m.fp16KV = (parsed == backend.RecurrentMoEKVFP16)
	return nil
}

// KVFormat returns the active KV cache format for new CUDA resident sessions.
func (m *ResidentExperts) KVFormat() backend.RecurrentMoEKVFormat {
	m.r.mu.Lock()
	defer m.r.mu.Unlock()
	if m.kvFormat == "" {
		if m.fp16KV {
			return backend.RecurrentMoEKVFP16
		}
		return backend.RecurrentMoEKVFP32
	}
	return m.kvFormat
}

// SupportsSparseIndexer reports that the CUDA resident backend executes RecurrentMoE's
// learned block-sparse indexer on GPU without host round trips.
func (m *ResidentExperts) SupportsSparseIndexer() bool { return true }

func cudaKVMode(format backend.RecurrentMoEKVFormat) int32 {
	switch format {
	case backend.RecurrentMoEKVFP16:
		return 1
	case backend.RecurrentMoEKVQ8:
		return 2
	case backend.RecurrentMoEKVQ4:
		return 3
	default:
		return 0
	}
}

func float32ToFloat16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xff) - 127
	mant := bits & 0x7fffff
	if exp == 128 {
		if mant != 0 {
			return sign | 0x7e00
		}
		return sign | 0x7c00
	}
	if exp > 15 {
		return sign | 0x7c00
	}
	if exp < -14 {
		if exp < -24 {
			return sign
		}
		m := mant | 0x800000
		shift := uint(-14 - exp + 13)
		half := uint32(1) << (shift - 1)
		rem := m & ((uint32(1) << shift) - 1)
		q := m >> shift
		if rem > half || (rem == half && (q&1) != 0) {
			q++
		}
		return sign | uint16(q)
	}
	q := mant >> 13
	rem := mant & 0x1fff
	if rem > 0x1000 || (rem == 0x1000 && (q&1) != 0) {
		q++
		if q == 0x400 {
			q = 0
			exp++
		}
	}
	if exp > 15 {
		return sign | 0x7c00
	}
	return sign | uint16((exp+15)<<10) | uint16(q)
}

func float32SliceToFP16(src []float32) []uint16 {
	out := make([]uint16, len(src))
	for i, v := range src {
		out[i] = float32ToFloat16(v)
	}
	return out
}

func NewResidentExperts(ctx context.Context, device, hidden, width, topK, layers, experts int,
	packing backend.ExpertPacking, spec turboquant.QuantizerSpec, read backend.ExpertBankReader, tqNormBytes int) (*ResidentExperts, error) {
	return newResidentExperts(ctx, device, hidden, width, topK, layers, experts, packing, spec, read, tqNormBytes, 0, 0, nil, nil)
}

// NewResidentExpertsWithUVALayers loads routed expert banks onto CUDA while
// placing the trailing uvaLayers (or auto-computed deficit when uvaLayers < 0)
// into zero-copy pinned host UVA memory instead of device VRAM.
func NewResidentExpertsWithUVALayers(ctx context.Context, device, hidden, width, topK, layers, experts int,
	packing backend.ExpertPacking, spec turboquant.QuantizerSpec, read backend.ExpertBankReader, tqNormBytes, uvaLayers int) (*ResidentExperts, error) {
	return newResidentExperts(ctx, device, hidden, width, topK, layers, experts, packing, spec, read, tqNormBytes, uvaLayers, 0, nil, nil)
}

// NewResidentExpertsWithUVABanks loads routed expert banks onto CUDA while
// spilling uvaBanks in down-first order (trailing layers first, col=1 before
// col=0) into zero-copy pinned host UVA memory when uvaBanks > 0, or falling
// back to uvaLayers policy when uvaBanks <= 0.
func NewResidentExpertsWithUVABanks(ctx context.Context, device, hidden, width, topK, layers, experts int,
	packing backend.ExpertPacking, spec turboquant.QuantizerSpec, read backend.ExpertBankReader, tqNormBytes, uvaLayers, uvaBanks int) (*ResidentExperts, error) {
	return newResidentExperts(ctx, device, hidden, width, topK, layers, experts, packing, spec, read, tqNormBytes, uvaLayers, uvaBanks, nil, nil)
}

func planUVASpillBanks(layers, uvaLayers, uvaBanks int, gateBankBytes, downBankBytes, need, available uint64) ([][2]bool, uint64) {
	spill := make([][2]bool, layers)
	bankBytes := [2]uint64{gateBankBytes, downBankBytes}
	var spilledBytes uint64
	mark := func(layer, col int) {
		if spill[layer][col] {
			return
		}
		spill[layer][col] = true
		spilledBytes += bankBytes[col]
	}
	switch {
	case uvaBanks > 0:
		rem := min(uvaBanks, 2*layers)
		for col := 1; col >= 0 && rem > 0; col-- {
			for layer := layers - 1; layer >= 0 && rem > 0; layer-- {
				mark(layer, col)
				rem--
			}
		}
	case uvaLayers > 0:
		n := min(uvaLayers, layers)
		for layer := layers - n; layer < layers; layer++ {
			mark(layer, 0)
			mark(layer, 1)
		}
	case uvaLayers < 0:
		const autoReserveBytes = uint64(3968) << 20
		if layers >= 8 && gateBankBytes+downBankBytes > 0 && uint64(available) < need+autoReserveBytes {
			gpuNeed := need
			for col := 1; col >= 0 && gpuNeed+autoReserveBytes > available; col-- {
				for layer := layers - 1; layer >= 0 && gpuNeed+autoReserveBytes > available; layer-- {
					mark(layer, col)
					gpuNeed -= bankBytes[col]
				}
			}
		}
	}
	return spill, spilledBytes
}

func newResidentExperts(ctx context.Context, device, hidden, width, topK, layers, experts int,
	packing backend.ExpertPacking, spec turboquant.QuantizerSpec, read backend.ExpertBankReader, tqNormBytes, uvaLayers, uvaBanks int,
	pool *ResidentExpertBankPool, paged *pagedQ4) (_ *ResidentExperts, setupErr error) {
	if _, err := backend.ParseExpertPacking(string(packing)); err != nil {
		return nil, err
	}
	if (read == nil && paged == nil) || layers < 1 || experts < topK || experts > 65536 || hidden%packing.GroupSize() != 0 || width%packing.GroupSize() != 0 {
		return nil, fmt.Errorf("invalid resident expert bank geometry")
	}
	if paged != nil && paged.segmented && (layers > 65535 || experts > 256) {
		return nil, fmt.Errorf("segmented Q4 eviction requires up to 65535 layers and 256 experts")
	}
	if tqNormBytes != 0 && tqNormBytes != 1 && tqNormBytes != 4 {
		return nil, fmt.Errorf("TQ3 norms must be auto, one byte, or four bytes")
	}
	r, err := newRoutedWorkspace(device, hidden, width, topK, false)
	if err != nil {
		return nil, err
	}
	m := &ResidentExperts{r: r, paged: paged, banks: make([][2]uint64, layers), numExperts: experts,
		gateBytes: packing.MatrixBytes(width*2, hidden), downBytes: packing.MatrixBytes(hidden, width),
		ids: r.coef + uint64(topK*4), inputWords: make([]uint32, hidden+2*topK)}
	defer func() {
		if setupErr != nil {
			setupErr = errors.Join(setupErr, m.Close())
		}
	}()
	if pool != nil {
		if err := pool.acquire(m); err != nil {
			return nil, err
		}
		m.bankPool = pool
	}
	if err := r.withContext(func() error {
		if err := routedCUDAError("load resident expert matvec", r.d.function(&m.matvec, r.module, "eos_resident_expert_matvec")); err != nil {
			return err
		}
		if packing == backend.ExpertQ4 && r.kudaSumModule != 0 {
			if err := routedCUDAError("resolve Kuda Q4 expert projection", r.d.function(&m.kudaQ4, r.kudaSumModule, "kd_expert_q4")); err != nil {
				return err
			}
			if err := routedCUDAError("resolve mapped Kuda Q4 projection", r.d.function(&m.kudaQ4Mapped, r.kudaSumModule, "kd_expert_q4_mapped")); err != nil {
				return err
			}
		}
		if packing == backend.ExpertTQ3 {
			if r.kudaSumModule != 0 {
				if err := r.loadKudaTQ3(); err != nil {
					return err
				}
				if err := routedCUDAError("resolve staged Kuda TQ3 expert projection", r.d.function(&m.kudaTQ3Staged, r.kudaSumModule, "kd_expert_tq3_staged")); err != nil {
					return err
				}
				if err := routedCUDAError("resolve Kuda TQ3 expert projection", r.d.function(&m.kudaTQ3, r.kudaSumModule, "kd_expert_tq3")); err != nil {
					return err
				}
			}
			if err := m.setRotation(spec); err != nil {
				return err
			}
		}
		var available, capacity uintptr
		if err := routedCUDAError("query resident expert memory", r.d.memInfo(&available, &capacity)); err != nil {
			return err
		}
		if paged != nil {
			return m.initPagedQ4(available)
		}
		need := uint64(layers) * uint64(experts) * uint64(m.gateBytes+m.downBytes)
		gateOriginal, downOriginal := m.gateBytes, m.downBytes
		if packing == backend.ExpertTQ3 {
			r.stats.TQ3NormBytes = 4
			if tqNormBytes == 1 || (tqNormBytes == 0 && need > uint64(available)) {
				m.gateBytes, m.downBytes = tq3CompactBytes(2*width, hidden), tq3CompactBytes(hidden, width)
				need = uint64(layers) * uint64(experts) * uint64(m.gateBytes+m.downBytes)
				m.tq3, r.stats.TQ3NormBytes = 2, 1
			}
		}
		if pool != nil {
			need -= pool.residentBytes(m.gateBytes, m.downBytes, experts)
		}
		var spillBank [][2]bool
		var spilledBytes uint64
		if pool == nil {
			gateBankBytes := uint64(experts) * uint64(m.gateBytes)
			downBankBytes := uint64(experts) * uint64(m.downBytes)
			spillBank, spilledBytes = planUVASpillBanks(layers, uvaLayers, uvaBanks, gateBankBytes, downBankBytes, need, uint64(available))
			if spilledBytes != 0 {
				m.uvaBanks = spillBank
			}
		}
		gpuNeed := need - spilledBytes
		if gpuNeed > uint64(available) {
			return fmt.Errorf("%s expert bank needs %.2f GiB of free VRAM, CUDA reports %.2f GiB on %s", packing,
				float64(gpuNeed)/(1<<30), float64(available)/(1<<30), r.stats.Device)
		}
		if err := m.initHotExperts(uint64(available)-gpuNeed); err != nil {
			return err
		}
		if pool != nil {
			for layer := range layers {
				for col, stride := range []int{gateOriginal, downOriginal} {
					if err := ctx.Err(); err != nil {
						return err
					}
					data, err := read(layer, col == 1)
					if err != nil {
						return fmt.Errorf("read resident expert bank at layer %d: %w", layer, err)
					}
					if len(data) != stride*experts {
						return fmt.Errorf("resident layer %d bank %d has %d bytes, want %d", layer, col, len(data), stride*experts)
					}
					shared := pool.digests[layer][col] != [sha256.Size]byte{}
					if shared {
						if sha256.Sum256(data) != pool.digests[layer][col] {
							return fmt.Errorf("shared TQ3 digest mismatch at layer %d bank %d", layer, col)
						}
						if ptr := pool.banks[layer][col]; ptr != 0 {
							m.banks[layer][col] = ptr
							bytes := uint64(experts) * uint64([2]int{m.gateBytes, m.downBytes}[col])
							r.stats.ResidentExpertBytes += bytes
							r.stats.ReusedExpertBytes += bytes
							r.stats.ReusedExpertBanks++
							continue
						}
					}
					if m.tq3 == 2 {
						rows, cols := 2*width, hidden
						if col == 1 {
							rows, cols = hidden, width
						}
						data, err = compactTQ3Bank(data, experts, rows, cols)
						if err != nil {
							return fmt.Errorf("compact resident TQ3 bank at layer %d: %w", layer, err)
						}
					}
					ptr := &m.banks[layer][col]
					if shared {
						*ptr, err = pool.upload(layer, col, data)
						if err != nil {
							return err
						}
					} else {
						if err := r.allocate(ptr, len(data), false); err != nil {
							return fmt.Errorf("allocate resident expert bank at layer %d: %w", layer, err)
						}
						if err := routedCUDAError("upload resident expert bank", r.d.upload(*ptr, unsafe.Pointer(&data[0]), uintptr(len(data)))); err != nil {
							return err
						}
					}
					r.stats.ResidentExpertBytes += uint64(len(data))
					r.stats.StartupExpertBytes += uint64(len(data))
				}
			}
			return nil
		}

		// Pipeline non-pooled bank reading and TQ3 compaction 1 bank ahead
		// while preserving strict sequential read() invocation order.
		type preparedBank struct {
			layer, col int
			data       []byte
			err        error
		}
		stop := make(chan struct{})
		var stopOnce sync.Once
		stopProducer := func() {
			stopOnce.Do(func() { close(stop) })
		}
		ch := make(chan preparedBank, 1)
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			defer close(ch)
			for layer := range layers {
				for col, stride := range []int{gateOriginal, downOriginal} {
					if err := ctx.Err(); err != nil {
						select {
						case ch <- preparedBank{layer: layer, col: col, err: err}:
						case <-stop:
						}
						return
					}
					data, err := read(layer, col == 1)
					if err != nil {
						select {
						case ch <- preparedBank{layer: layer, col: col, err: fmt.Errorf("read resident expert bank at layer %d: %w", layer, err)}:
						case <-stop:
						}
						return
					}
					if len(data) != stride*experts {
						select {
						case ch <- preparedBank{layer: layer, col: col, err: fmt.Errorf("resident layer %d bank %d has %d bytes, want %d", layer, col, len(data), stride*experts)}:
						case <-stop:
						}
						return
					}
					if m.tq3 == 2 {
						rows, cols := 2*width, hidden
						if col == 1 {
							rows, cols = hidden, width
						}
						data, err = compactTQ3Bank(data, experts, rows, cols)
						if err != nil {
							select {
							case ch <- preparedBank{layer: layer, col: col, err: fmt.Errorf("compact resident TQ3 bank at layer %d: %w", layer, err)}:
							case <-stop:
							}
							return
						}
					}
					select {
					case ch <- preparedBank{layer: layer, col: col, data: data}:
					case <-stop:
						return
					}
				}
			}
		}()
		defer func() {
			stopProducer()
			wg.Wait()
		}()

		layerHasUVA := false
		for item := range ch {
			if err := ctx.Err(); err != nil {
				return err
			}
			if item.err != nil {
				return item.err
			}
			layer, col, data := item.layer, item.col, item.data
			item.data = nil
			if col == 0 {
				layerHasUVA = false
			}
			ptr := &m.banks[layer][col]
			if spillBank != nil && spillBank[layer][col] {
				var hPtr unsafe.Pointer
				if err := r.allocatePinnedUVA(&hPtr, ptr, len(data)); err != nil {
					return fmt.Errorf("allocate pinned UVA expert bank at layer %d: %w", layer, err)
				}
				copy(unsafe.Slice((*byte)(hPtr), len(data)), data)
				r.stats.ResidentExpertUVABytes += uint64(len(data))
				r.stats.ResidentExpertUVABanks++
				if !layerHasUVA {
					layerHasUVA = true
					r.stats.ResidentExpertUVALayers++
				}
				continue
			}
			if err := r.allocate(ptr, len(data), false); err != nil {
				return fmt.Errorf("allocate resident expert bank at layer %d: %w", layer, err)
			}
			if err := routedCUDAError("upload resident expert bank", r.d.upload(*ptr, unsafe.Pointer(&data[0]), uintptr(len(data)))); err != nil {
				return err
			}
			r.stats.ResidentExpertBytes += uint64(len(data))
			r.stats.StartupExpertBytes += uint64(len(data))
		}
		return nil
	}); err != nil {
		return nil, err
	}
	m.kvFormat = backend.RecurrentMoEKVFP32
	switch strings.ToLower(strings.TrimSpace(os.Getenv("EOS_RECURRENT_MOE_FP16_STATE"))) {
	case "kv":
		m.fp16KV = true
		m.kvFormat = backend.RecurrentMoEKVFP16
	case "delta":
		m.fp16Delta = true
	case "all", "1", "true":
		m.fp16KV = true
		m.fp16Delta = true
		m.kvFormat = backend.RecurrentMoEKVFP16
	}
	if envKV := strings.TrimSpace(os.Getenv("EOS_RECURRENT_MOE_KV_FORMAT")); envKV != "" {
		if parsed, err := backend.ParseRecurrentMoEKVFormat(envKV); err == nil {
			m.kvFormat = parsed
			m.fp16KV = (parsed == backend.RecurrentMoEKVFP16)
		}
	}
	return m, nil
}

func tq3CompactBytes(rows, cols int) int {
	return rows * (cols*3/8 + cols/backend.RoutedTQ3GroupSize)
}

func compactTQ3Bank(data []byte, experts, rows, cols int) ([]byte, error) {
	oldStride := backend.ExpertTQ3.MatrixBytes(rows, cols)
	newStride := tq3CompactBytes(rows, cols)
	codes := rows * cols * 3 / 8
	out := make([]byte, experts*newStride)
	minNorm, maxNorm := math.Exp2(-16), math.Exp2(15.75)
	lut, calibrated := backend.TQ3LogNormLUTFromEnv()
	compactExpert := func(id int) error {
		src := data[id*oldStride : (id+1)*oldStride]
		dst := out[id*newStride : (id+1)*newStride]
		copy(dst[:codes], src[:codes])
		for i := range newStride - codes {
			norm := float64(math.Float32frombits(binary.LittleEndian.Uint32(src[codes+i*4:])))
			if norm == 0 {
				continue
			}
			if calibrated {
				dst[codes+i] = lut.Encode(float32(norm))
				continue
			}
			if norm < minNorm || norm > maxNorm || math.IsNaN(norm) {
				return fmt.Errorf("expert %d has norm %g outside the 8-bit log range", id, norm)
			}
			dst[codes+i] = byte(int(math.Round(math.Log2(norm)*8)) + 129)
		}
		return nil
	}
	workers := min(runtime.GOMAXPROCS(0), experts)
	if workers <= 1 || experts < 8 {
		for id := range experts {
			if err := compactExpert(id); err != nil {
				return nil, err
			}
		}
		return out, nil
	}
	errs := make([]error, workers)
	var wg sync.WaitGroup
	for w := range workers {
		start := w * experts / workers
		end := (w + 1) * experts / workers
		wg.Add(1)
		go func(w, start, end int) {
			defer wg.Done()
			for id := start; id < end; id++ {
				if err := compactExpert(id); err != nil {
					errs[w] = err
					return
				}
			}
		}(w, start, end)
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

func (m *ResidentExperts) setRotation(spec turboquant.QuantizerSpec) error {
	const dim = backend.RoutedTQ3GroupSize
	if spec.Dim != dim || spec.BitWidth != 3 || len(spec.Centroids) != 8 || len(spec.Rounds) < 1 || len(spec.Rounds) > 8 ||
		len(spec.Blocks) != 1 || spec.Blocks[0].Offset != 0 || spec.Blocks[0].Size != dim {
		return fmt.Errorf("invalid resident TQ3 rotation specification")
	}
	var permutation []int32
	var sign1, sign2 []float32
	for _, round := range spec.Rounds {
		if len(round.Perm) != dim || len(round.Signs1) != dim || len(round.Signs2) != dim {
			return fmt.Errorf("invalid resident TQ3 rotation round")
		}
		var seen [dim]bool
		for _, p := range round.Perm {
			if p < 0 || p >= dim || seen[p] {
				return fmt.Errorf("invalid resident TQ3 rotation permutation")
			}
			seen[p] = true
			permutation = append(permutation, int32(p))
		}
		sign1, sign2 = append(sign1, round.Signs1...), append(sign2, round.Signs2...)
	}
	r := m.r
	centroids := append([]float32(nil), spec.Centroids...)
	centroids = append(centroids, 0)
	if lut, calibrated := backend.TQ3LogNormLUTFromEnv(); calibrated {
		table := lut.Table()
		centroids = append(centroids, table[1:]...)
	} else {
		for i := 1; i < 256; i++ {
			centroids = append(centroids, float32(math.Exp2(float64(i-129)/8)))
		}
	}
	if err := routedCUDAError("load resident expert rotation", r.d.function(&m.rotate, r.module, "eos_resident_expert_rotate")); err != nil {
		return err
	}
	if err := routedCUDAError("load resident expert fused swiglu rotate", r.d.function(&m.swigluRotateFn, r.module, "eos_routed_q4_swiglu_rotate")); err != nil {
		return err
	}
	if err := routedCUDAError("load resident expert softcap swiglu rotate", r.d.function(&m.softcapSwigluRotateFn, r.module, "eos_routed_q4_softcap_swiglu_rotate")); err != nil {
		return err
	}
	if err := routedCUDAError("load resident expert rotate only", r.d.function(&m.rotateOnlyFn, r.module, "eos_routed_q4_rotate_only")); err != nil {
		return err
	}
	for _, table := range []struct {
		ptr   *uint64
		data  unsafe.Pointer
		bytes int
	}{
		{&m.perm, unsafe.Pointer(&permutation[0]), len(permutation) * 4},
		{&m.sign1, unsafe.Pointer(&sign1[0]), len(sign1) * 4}, {&m.sign2, unsafe.Pointer(&sign2[0]), len(sign2) * 4},
		{&m.centroids, unsafe.Pointer(&centroids[0]), len(centroids) * 4},
	} {
		if err := r.allocate(table.ptr, table.bytes, true); err != nil {
			return err
		}
		if err := routedCUDAError("upload TQ3 rotation table", r.d.upload(*table.ptr, table.data, uintptr(table.bytes))); err != nil {
			return err
		}
	}
	if err := r.allocate(&m.inputRot, r.hidden*4, true); err != nil {
		return err
	}
	if err := r.allocate(&m.actRot, r.topK*r.width*4, true); err != nil {
		return err
	}
	m.rotationRounds, m.tq3 = int32(len(spec.Rounds)), 1
	return nil
}

func (m *ResidentExperts) rotateInput(input, out uint64, cols, count int) error {
	width, rounds := int32(cols), m.rotationRounds
	perm, sign1, sign2 := m.perm, m.sign1, m.sign2
	fn := m.rotate
	useKuda := m.r.tq3Kernels.rotate != 0 && m.canKudaRotate(input, out, cols, count, false)
	if useKuda {
		fn = m.r.tq3Kernels.rotate
	}
	err := m.r.gpuLaunch(fn, cols/backend.RoutedTQ3GroupSize, count, backend.RoutedTQ3GroupSize,
		unsafe.Pointer(&input), unsafe.Pointer(&out), unsafe.Pointer(&perm), unsafe.Pointer(&sign1), unsafe.Pointer(&sign2),
		unsafe.Pointer(&width), unsafe.Pointer(&rounds))
	if useKuda && err == nil {
		m.r.stats.KudaTQ3Rotate = true
	}
	return err
}

func (m *ResidentExperts) swigluRotate(gateUp, out uint64, cols, count int) error {
	width, rounds := int32(cols), m.rotationRounds
	perm, sign1, sign2 := m.perm, m.sign1, m.sign2
	gateCap, upCap := m.r.gateSoftcap, m.r.upSoftcap
	if gateCap > 0 || upCap > 0 {
		return m.r.gpuLaunch(m.softcapSwigluRotateFn, cols/backend.RoutedTQ3GroupSize, count, backend.RoutedTQ3GroupSize,
			unsafe.Pointer(&gateUp), unsafe.Pointer(&out), unsafe.Pointer(&perm), unsafe.Pointer(&sign1), unsafe.Pointer(&sign2),
			unsafe.Pointer(&width), unsafe.Pointer(&rounds), unsafe.Pointer(&gateCap), unsafe.Pointer(&upCap))
	}
	fn := m.swigluRotateFn
	useKuda := m.r.tq3Kernels.swiglu != 0 && m.canKudaRotate(gateUp, out, cols, count, true)
	if useKuda {
		fn = m.r.tq3Kernels.swiglu
	}
	err := m.r.gpuLaunch(fn, cols/backend.RoutedTQ3GroupSize, count, backend.RoutedTQ3GroupSize,
		unsafe.Pointer(&gateUp), unsafe.Pointer(&out), unsafe.Pointer(&perm), unsafe.Pointer(&sign1), unsafe.Pointer(&sign2),
		unsafe.Pointer(&width), unsafe.Pointer(&rounds))
	if useKuda && err == nil {
		m.r.stats.KudaTQ3SwiGLU = true
	}
	return err
}

func (m *ResidentExperts) multiply(bank, input, out uint64, rows, cols, stride, inputStride, count int, mapped bool) error {
	r32, c32, b32, i32 := int32(rows), int32(cols), int32(stride), int32(inputStride)
	ids, centroids, tq3 := m.ids, m.centroids, m.tq3
	// Small register loads are expensive over PCIe. Use a vectorized
	// tile on mapped banks, falling back to CUDA for partial tiles.
	fn := m.kudaTQ3
	if mapped {
		fn = m.kudaTQ3Staged
		if cols%512 != 0 || bank%16 != 0 || stride%16 != 0 {
			fn = 0
		}
	}
	if fn != 0 && m.canKudaTQ3(bank, input, out, rows, cols, stride, inputStride, count) {
		if err := m.launchKudaTQ3(fn, bank, input, out, ids, rows, cols, stride, inputStride, count, m.numExperts); err != nil {
			return err
		}
		if mapped {
			m.r.stats.KudaTQ3Staged = true
		}
		return nil
	}
	rowsPerBlock := 4
	if tq3 != 0 {
		rowsPerBlock = 8
	}
	return m.r.gpuLaunch(m.matvec, (rows+rowsPerBlock-1)/rowsPerBlock, count, 128, unsafe.Pointer(&bank), unsafe.Pointer(&input), unsafe.Pointer(&out),
		unsafe.Pointer(&ids), unsafe.Pointer(&centroids), unsafe.Pointer(&tq3), unsafe.Pointer(&r32), unsafe.Pointer(&c32),
		unsafe.Pointer(&b32), unsafe.Pointer(&i32))
}

func (m *ResidentExperts) ForwardResident(layer int, dst, input []float32, routes []backend.ExpertRoute) error {
	r, count := m.r, len(routes)
	if len(dst) != r.hidden || len(input) != r.hidden || count < 1 || count > r.topK || layer < 0 || layer >= len(m.banks) {
		return fmt.Errorf("invalid resident expert batch")
	}
	for _, route := range routes {
		if route.Expert < 0 || route.Expert >= m.numExperts {
			return fmt.Errorf("invalid resident expert %d", route.Expert)
		}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 {
		return fmt.Errorf("resident CUDA expert workspace is closed")
	}
	copy(m.inputWords[:r.hidden], unsafe.Slice((*uint32)(unsafe.Pointer(&input[0])), r.hidden))
	for i, route := range routes {
		m.inputWords[r.hidden+i] = math.Float32bits(route.Weight)
		m.inputWords[r.hidden+r.topK+i] = uint32(route.Expert)
	}
	return r.withContext(func() error {
		bytes := (r.hidden + r.topK + count) * 4
		if err := routedCUDAError("upload resident expert inputs", r.d.upload(r.x, unsafe.Pointer(&m.inputWords[0]), uintptr(bytes))); err != nil {
			return err
		}
		if err := m.enqueueRouted(layer, r.x, count); err != nil {
			return err
		}
		if !m.shared.loaded(layer) {
			return r.finish(dst, count)
		}
		if err := r.reduceExperts(count); err != nil {
			return err
		}
		if err := m.shared.forward(r, layer, 1, r.x, r.out); err != nil {
			return err
		}
		if err := r.readExpertOutput(dst, count); err != nil {
			return err
		}
		r.stats.SharedExpertTokens++
		return nil
	})
}

// enqueueRouted consumes the resident route ID and coefficient buffers. The
// activation can come from an upload or the preceding device operator.
func (m *ResidentExperts) enqueueRouted(layer int, input uint64, count int) error {
	return m.enqueueRoutedMode(layer, input, count, false)
}

// Backpropagation needs both projections in gateOut to differentiate SwiGLU.
func (m *ResidentExperts) enqueueRoutedMode(layer int, input uint64, count int, keepGate bool) error {
	if m.paged != nil {
		if m.paged.device != nil {
			if p := m.paged.device.decode; p != nil && p.active {
				return p.enqueue(m, layer, input)
			}
			if err := m.planDeviceQ4(layer, m.ids, m.r.cache.ids, count, count); err != nil {
				return err
			}
			return m.enqueuePagedProjections(layer, input, count)
		}
		ids, err := m.pagedIDs(m.ids, count)
		if err != nil {
			return err
		}
		return m.enqueuePagedQ4(layer, input, ids)
	}
	if h := m.r.hot; h != nil && h.layers[layer].bytes != 0 {
		if h.failed != nil {
			return h.failed
		}
		// A failed fill may have updated tags without populating the payload.
		err := h.planAndFill(m, layer, count)
		var submitted bool
		if err == nil {
			submitted, err = m.enqueueKudaQ4(m.banks[layer], input, count, h, layer, keepGate)
		}
		if err == nil && !submitted {
			err = m.routedProjections(input, count, func(col int, x, out uint64, rows, cols, stride, inputStride int) error {
				return h.multiply(m, layer, col, x, out, rows, cols, stride, inputStride, count)
			})
		}
		h.failed = err
		return err
	}
	if submitted, err := m.enqueueKudaQ4(m.banks[layer], input, count, nil, layer, keepGate); submitted {
		return err
	}
	var mapped [2]bool
	if len(m.uvaBanks) != 0 {
		mapped = m.uvaBanks[layer]
	}
	return m.enqueueRoutedBanks(m.banks[layer], input, count, mapped)
}

func (m *ResidentExperts) enqueueRoutedBanks(banks [2]uint64, input uint64, count int, mapped [2]bool) error {
	return m.routedProjections(input, count, func(col int, x, out uint64, rows, cols, stride, inputStride int) error {
		return m.multiply(banks[col], x, out, rows, cols, stride, inputStride, count, mapped[col])
	})
}

func (m *ResidentExperts) routedProjections(input uint64, count int, multiply func(int, uint64, uint64, int, int, int, int) error) error {
	r, x := m.r, input
	activation := r.activated
	if m.tq3 != 0 {
		if err := m.rotateInput(x, m.inputRot, r.hidden, 1); err != nil {
			return err
		}
		x = m.inputRot
	}
	if err := multiply(0, x, r.gateOut, 2*r.width, r.hidden, m.gateBytes, 0); err != nil {
		return err
	}
	if m.tq3 != 0 {
		if err := m.swigluRotate(r.gateOut, m.actRot, r.width, count); err != nil {
			return err
		}
		activation = m.actRot
	} else {
		if err := r.activate(count); err != nil {
			return err
		}
	}
	return multiply(1, activation, r.partial, r.hidden, r.width, m.downBytes, r.width)
}

// LoadQ4VocabHead uploads one group-64 output projection to the expert context.
func (m *ResidentExperts) LoadQ4VocabHead(rows, cols int, codes []byte, scales []float32) error {
	r := m.r
	const group = backend.RoutedQ4GroupSize
	if rows < 1 || cols != r.hidden || cols < group || cols%group != 0 || rows > math.MaxInt32/cols ||
		len(codes) != rows*(cols/2) || len(scales) != rows*(cols/group) {
		return fmt.Errorf("invalid resident Q4 vocabulary projection")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 || m.vocabWeights != 0 {
		return fmt.Errorf("resident CUDA vocabulary projection is already loaded or the workspace is closed")
	}
	weightBytes, logitsBytes := len(codes)+4*len(scales), 4*rows
	return r.withContext(func() (err error) {
		// Resolve the Q4 projection before any recurrent graph can capture it.
		if r.kuda.standalone && r.smMajor*10+r.smMinor >= 75 {
			if err := r.loadKudaLooped(); err != nil {
				return err
			}
		}
		if err := r.loadPrefillKernels(prefillKernel{"eos_rmoe_vocab_argmax_partial", &m.vocabArgmax},
			prefillKernel{"eos_rmoe_vocab_argmax_final", &m.vocabFinal},
			prefillKernel{"eos_rmoe_vocab_topk_partial", &m.vocabTopKPartial},
			prefillKernel{"eos_rmoe_vocab_topk_final", &m.vocabTopKFinal},
			prefillKernel{"eos_rmoe_vocab_topk16_partial", &m.vocabTopK16Partial},
			prefillKernel{"eos_rmoe_vocab_topk16_final", &m.vocabTopK16Final},
			prefillKernel{"eos_rmoe_vocab_gather_selected", &m.vocabGatherSelected}); err != nil {
			return err
		}
		if r.d.function(&m.vocabGreedyTC8, r.densePrefillModule, "eos_delta_q4_vocab_greedy_tc8") != 0 {
			m.vocabGreedyTC8 = 0
		}
		if r.d.function(&m.vocabTopK16TC8, r.densePrefillModule, "eos_delta_q4_vocab_topk16_tc8") != 0 {
			m.vocabTopK16TC8 = 0
		}
		const argmaxBytes = 128*3*4 + 2*4
		var weights uint64
		if err = routedCUDAError("allocate vocabulary projection", r.d.alloc(&weights, uintptr(weightBytes+logitsBytes+argmaxBytes))); err != nil {
			return err
		}
		defer func() {
			if err != nil {
				err = errors.Join(err, routedCUDAError("free incomplete vocabulary projection", r.d.free(weights)))
			}
		}()
		if err = routedCUDAError("upload vocabulary codes", r.d.upload(weights, unsafe.Pointer(&codes[0]), uintptr(len(codes)))); err != nil {
			return err
		}
		if err = routedCUDAError("upload vocabulary scales", r.d.upload(weights+uint64(len(codes)), unsafe.Pointer(&scales[0]), uintptr(4*len(scales)))); err != nil {
			return err
		}
		r.allocations = append(r.allocations, weights)
		r.stats.ResidentVocabHeadBytes = uint64(weightBytes)
		r.stats.TotalDeviceBufferBytes += uint64(logitsBytes + argmaxBytes)
		m.vocabWeights, m.vocabLogits, m.vocabRows = weights, weights+uint64(weightBytes), rows
		m.vocabCandidates = m.vocabLogits + uint64(logitsBytes)
		m.vocabChoice = m.vocabCandidates + 128*3*4
		m.vocabInput = make([]float32, cols)
		return nil
	})
}

func (m *ResidentExperts) ForwardVocabHead(logits, input []float32) error {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 || m.vocabWeights == 0 || len(logits) != m.vocabRows || len(input) != r.hidden {
		return fmt.Errorf("invalid resident CUDA vocabulary projection request")
	}
	return r.withContext(func() error {
		if err := m.projectVocabHead(input); err != nil {
			return err
		}
		if err := routedCUDAError("download vocabulary logits", r.d.download(unsafe.Pointer(&logits[0]), m.vocabLogits, uintptr(len(logits)*4))); err != nil {
			return err
		}
		r.stats.VocabHeadEvaluations++
		return nil
	})
}

func (m *ResidentExperts) projectVocabHead(input []float32) error {
	r := m.r
	backend.CopyQ4MatVecInput(m.vocabInput, input, backend.RoutedQ4GroupSize)
	if err := routedCUDAError("upload vocabulary input", r.d.upload(r.x, unsafe.Pointer(&m.vocabInput[0]), uintptr(len(input)*4))); err != nil {
		return err
	}
	return m.enqueueVocabProjection()
}

// Both paths round the input before projection. Keep the resident
// selection kernels so non-finite logits still report the failing row.
func (m *ResidentExperts) enqueueVocabProjection() error {
	r := m.r
	if r.kuda.standalone && r.kuda.q4 != 0 {
		if a, ok := kudaQ4Args(m.vocabWeights, r.x, m.vocabLogits, m.vocabRows, r.hidden); ok {
			return r.kudaQ4Matvec(a)
		}
	}
	return r.matVec(m.vocabWeights, r.x, m.vocabLogits, m.vocabRows, r.hidden, 0, 0, 1)
}

// LoadGreedyReadout uploads the final residual mixer for the resident vocabulary head.
func (m *ResidentExperts) LoadGreedyReadout(weights backend.ResidualMixWeights) error {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	s := m.residual
	if r.lib == 0 || m.vocabWeights == 0 || s == nil || !s.hasDecodeKernels() {
		return fmt.Errorf("greedy readout requires the resident CUDA decode mixer and vocabulary head")
	}
	if m.greedyReadout.down != 0 {
		return fmt.Errorf("resident CUDA greedy readout is already loaded")
	}
	width := s.streams * s.hidden
	if weights.Streams != s.streams || len(weights.Norm) != width || len(weights.Injection) != 0 || !validPrefillEpsilon(weights.Epsilon) {
		return fmt.Errorf("invalid CUDA greedy readout mixer geometry")
	}
	return r.withContext(func() error {
		if err := r.loadPrefillKernels(prefillKernel{"eos_rmoe_vocab_round_input", &m.vocabRound},
			prefillKernel{"eos_rmoe_vocab_matvec_short", &m.vocabShort},
			prefillKernel{"eos_rmoe_vocab_matvec_pair", &m.vocabPair},
			prefillKernel{"eos_rmoe_vocab_matvec_triple", &m.vocabTriple},
			prefillKernel{"eos_rmoe_vocab_matvec_quad", &m.vocabQuad}); err != nil {
			return err
		}
		data := residentMixLayer{epsilon: weights.Epsilon}
		bytes, err := r.loadPrefillWeights([]prefillMatrix{
			{&data.down, weights.Down, s.rank, width}, {&data.up, weights.Up, width, s.rank},
		}, prefillVector{&data.norm, weights.Norm})
		if err != nil {
			return err
		}
		r.stats.ResidentResidualMixBytes += bytes
		m.greedyReadout = data
		return nil
	})
}

// enqueueGreedyReadout writes the selected token and first invalid logit row
// to result, which must point to two device int32 values.
func (m *ResidentExperts) enqueueGreedyReadout(streams, result uint64) error {
	return m.enqueueMixedGreedyReadout(m.greedyReadout, streams, result)
}

func (m *ResidentExperts) enqueueMixedGreedyReadout(weights residentMixLayer, streams, result uint64) error {
	return m.enqueueMixedGreedyReadoutAfterInject(weights, streams, 0, 0, result)
}

func (m *ResidentExperts) enqueueMixedGreedyReadoutAfterInject(weights residentMixLayer, streams, update, prevGates, result uint64) error {
	r, s := m.r, m.residual
	if err := s.forwardDecodeAfterInject(r, weights, streams, update, prevGates, s.mixed, 0); err != nil {
		return err
	}
	// LoadGreedyReadout requires the resident mixer with AVX2-compatible activation rounding.
	const group = backend.RoutedQ4GroupSize
	if err := r.gpuLaunch(m.vocabRound, r.hidden/group, 1, 32, unsafe.Pointer(&s.mixed), unsafe.Pointer(&r.x)); err != nil {
		return err
	}
	if err := m.enqueueVocabProjection(); err != nil {
		return err
	}
	return m.enqueueVocabChoice(result)
}

func (m *ResidentExperts) enqueueVocabChoice(result uint64) error {
	return m.enqueueVocabChoices(m.vocabLogits, m.vocabCandidates, result, 1)
}

func (m *ResidentExperts) enqueueVocabChoices(logits, partial, result uint64, tokens int) error {
	const threads = 128
	r := m.r
	rows := int32(m.vocabRows)
	blocks := min(threads, (rows+threads-1)/threads)
	if err := r.gpuLaunch(m.vocabArgmax, int(blocks), tokens, threads, unsafe.Pointer(&logits),
		unsafe.Pointer(&partial), unsafe.Pointer(&rows)); err != nil {
		return err
	}
	return r.gpuLaunch(m.vocabFinal, 1, tokens, threads, unsafe.Pointer(&partial), unsafe.Pointer(&result), unsafe.Pointer(&blocks))
}

const residentVocabTopKBlocks = 32
const residentVocabTopKWords = 64 + 64 + 4 // 132 x 4B = 528 bytes per token/block

const (
	residentVocabTopK16Blocks     = 128
	residentVocabTopK16BlockWords = 16 + 16 + 1 // 33 x 4B
	residentVocabTopK16OutWords   = 16 + 16 + 2 // 34 x 4B
)

func (m *ResidentExperts) enqueueVocabGreedyTC8(quantized, inputScales, partial, result uint64, tokens int) error {
	const threads = 128
	r := m.r
	rows, cols, toks := int32(m.vocabRows), int32(r.hidden), int32(tokens)
	blocks := min(int32(threads), (rows+15)/16)
	if blocks < 1 {
		blocks = 1
	}
	if err := r.gpuLaunch(m.vocabGreedyTC8, int(blocks), 1, threads,
		unsafe.Pointer(&m.vocabWeights), unsafe.Pointer(&quantized), unsafe.Pointer(&inputScales),
		unsafe.Pointer(&partial), unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&toks)); err != nil {
		return err
	}
	return r.gpuLaunch(m.vocabFinal, 1, tokens, threads, unsafe.Pointer(&partial), unsafe.Pointer(&result), unsafe.Pointer(&blocks))
}

func (m *ResidentExperts) enqueueVocabTopK16TC8(quantized, inputScales, partial, out uint64, tokens int) error {
	return m.enqueueVocabTopK16TC8For(m.vocabWeights, m.vocabRows, quantized, inputScales, partial, out, tokens)
}

func (m *ResidentExperts) enqueueVocabTopK16TC8For(weights uint64, vocabRows int, quantized, inputScales, partial, out uint64, tokens int) error {
	const threads = 128
	r := m.r
	rows, cols, toks := int32(vocabRows), int32(r.hidden), int32(tokens)
	blocks := min(int32(residentVocabTopK16Blocks), (rows+15)/16)
	if blocks < 1 {
		blocks = 1
	}
	if err := r.gpuLaunch(m.vocabTopK16TC8, int(blocks), 1, threads,
		unsafe.Pointer(&weights), unsafe.Pointer(&quantized), unsafe.Pointer(&inputScales),
		unsafe.Pointer(&partial), unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&toks)); err != nil {
		return err
	}
	return r.gpuLaunch(m.vocabTopK16Final, 1, tokens, threads,
		unsafe.Pointer(&partial), unsafe.Pointer(&out), unsafe.Pointer(&blocks))
}

func (m *ResidentExperts) enqueueVocabTopK16(logits, partial, out uint64, tokens int) error {
	return m.enqueueVocabTopK16For(m.vocabRows, logits, partial, out, tokens)
}

func (m *ResidentExperts) enqueueVocabTopK16For(vocabRows int, logits, partial, out uint64, tokens int) error {
	const threads = 128
	r := m.r
	rows := int32(vocabRows)
	blocks := min(int32(residentVocabTopK16Blocks), (rows+threads-1)/threads)
	if blocks < 1 {
		blocks = 1
	}
	if err := r.gpuLaunch(m.vocabTopK16Partial, int(blocks), tokens, threads,
		unsafe.Pointer(&logits), unsafe.Pointer(&partial), unsafe.Pointer(&rows)); err != nil {
		return err
	}
	return r.gpuLaunch(m.vocabTopK16Final, 1, tokens, threads,
		unsafe.Pointer(&partial), unsafe.Pointer(&out), unsafe.Pointer(&blocks))
}

func (m *ResidentExperts) enqueueVocabTopK(logits, partial, out, choices uint64, tokens int) error {
	return m.enqueueVocabTopKFor(m.vocabRows, logits, partial, out, choices, tokens)
}

func (m *ResidentExperts) enqueueVocabTopKFor(vocabRows int, logits, partial, out, choices uint64, tokens int) error {
	const threads = 256
	r := m.r
	rows := int32(vocabRows)
	blocks := min(int32(residentVocabTopKBlocks), (rows+threads-1)/threads)
	if blocks < 1 {
		blocks = 1
	}
	if err := r.gpuLaunch(m.vocabTopKPartial, int(blocks), tokens, threads,
		unsafe.Pointer(&logits), unsafe.Pointer(&partial), unsafe.Pointer(&rows)); err != nil {
		return err
	}
	return r.gpuLaunch(m.vocabTopKFinal, 1, tokens, threads,
		unsafe.Pointer(&partial), unsafe.Pointer(&out), unsafe.Pointer(&choices), unsafe.Pointer(&blocks))
}

func (m *ResidentExperts) enqueueVocabGatherSelected(logits, selIDs, selCounts, outVals uint64, tokens, firstTok int) error {
	r := m.r
	rows := int32(m.vocabRows)
	maxSel := int32(backend.RecurrentMoEBatchMaxSelectedLogits)
	ft := int32(firstTok)
	return r.gpuLaunch(m.vocabGatherSelected, tokens, 1, backend.RecurrentMoEBatchMaxSelectedLogits,
		unsafe.Pointer(&logits), unsafe.Pointer(&selIDs), unsafe.Pointer(&selCounts), unsafe.Pointer(&outVals),
		unsafe.Pointer(&rows), unsafe.Pointer(&maxSel), unsafe.Pointer(&ft))
}

func (m *ResidentExperts) ForwardGreedyVocabHead(input []float32) (int32, error) {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 || m.vocabWeights == 0 || len(input) != r.hidden {
		return 0, fmt.Errorf("invalid resident CUDA vocabulary projection request")
	}
	var result [2]int32
	err := r.withContext(func() error {
		if err := m.projectVocabHead(input); err != nil {
			return err
		}
		if err := m.enqueueVocabChoice(m.vocabChoice); err != nil {
			return err
		}
		return routedCUDAError("download vocabulary choice", r.d.download(unsafe.Pointer(&result[0]), m.vocabChoice, 8))
	})
	if err != nil {
		return 0, err
	}
	if result[1] != math.MaxInt32 {
		return 0, fmt.Errorf("RecurrentMoE vocabulary logit %d is non-finite", result[1])
	}
	r.stats.VocabHeadEvaluations++
	r.stats.VocabHeadGreedyEvaluations++
	return result[0], nil
}

func (m *ResidentExperts) Stats() RoutedQ4Stats { return m.r.Stats() }

func (m *ResidentExperts) Close() error {
	err := m.closeBatch()
	err = errors.Join(err, m.closeLoopedDevice())
	err = errors.Join(err, m.r.Close())
	if m.bankPool != nil {
		m.bankPool.release(m)
	}
	return err
}
