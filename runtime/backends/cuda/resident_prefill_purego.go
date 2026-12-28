//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	_ "embed"
	"errors"
	"fmt"
	"math"
	"slices"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

//go:generate nvcc -arch=compute_75 --fmad=false -ptx resident_prefill.cu -o resident_prefill.ptx
//go:generate nvcc -arch=compute_80 --fmad=false -ptx resident_prefill.cu -o resident_prefill_sm80.ptx
//go:embed resident_prefill.ptx.gz
var residentPrefillPTX []byte

//go:embed resident_prefill_sm80.ptx.gz
var residentPrefillSM80PTX []byte

const (
	residentUVADownPrefillMinTokens = 256
	residentUVADownPrefillWidth     = 512
)

type residentPrefill struct {
	matvec, matvecShort, matvecBatch, matvecBatchVec4, matvecPair, matvecTriple, reduce uintptr
	matvecPairRegisters, matvecTripleRegisters                                          uintptr
	batchReduce                                                                         uintptr
	gateUpSwigluBatch, gateUpSwigluVec4                                                 uintptr
	matvecFullBlock32, matvecUVADown, matvecUVADownByExpert, matvecUVAGateByExpert      uintptr
	rotatePackedB, matvecGatePackedB32, matvecDownPackedB32, swigluPackedB              uintptr
	tokens, routesPerTile                                                               int
	scratchWords                                                                        int
	order                                                                               []int
	metadata                                                                            []uint32
	groups, tokenIDs, scatter                                                           uint64
	weights, input, inputRot                                                            uint64
	gate, act, partial, out                                                             uint64
	router                                                                              *residentPrefillRouter
}

// EnableTQ3Prefill allocates the bounded workspace and loads the block kernels.
func (m *ResidentExperts) EnableTQ3Prefill(tokens int) error {
	return m.EnableTQ3PrefillWithTile(tokens, 4)
}

// EnableTQ3PrefillWithTile selects how many routes share one expert weight tile.
func (m *ResidentExperts) EnableTQ3PrefillWithTile(tokens, routesPerTile int) error {
	var kernel, uvaDownKernel string
	switch routesPerTile {
	case 4:
		kernel = "eos_tq3_prefill_matvec"
	case 8:
		kernel = "eos_tq3_prefill_matvec8"
	case 16:
		kernel = "eos_tq3_prefill_matvec16"
		uvaDownKernel = "eos_tq3_prefill_matvec16_uva_down"
	case 32:
		kernel = "eos_tq3_prefill_matvec32"
		uvaDownKernel = "eos_tq3_prefill_matvec32_uva_down"
	case 40:
		kernel = "eos_tq3_prefill_matvec40"
		uvaDownKernel = "eos_tq3_prefill_matvec40_uva_down"
	default:
		return fmt.Errorf("resident TQ3 prefill requires a route tile of 4, 8, 16, 32, or 40")
	}
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 || m.prefill != nil || m.tq3 == 0 || tokens < 2 || tokens > backend.MaxResidentExpertPrefillBlock {
		return fmt.Errorf("resident prefill requires an open TQ3 workspace and a block size from 2 to %d", backend.MaxResidentExpertPrefillBlock)
	}
	routes := tokens * r.topK
	b := &residentPrefill{tokens: tokens, routesPerTile: routesPerTile, order: make([]int, routes), metadata: make([]uint32, 6*routes),
		scratchWords: routes * max(r.hidden, 2*r.width)}
	return r.withContext(func() (err error) {
		var module uintptr
		sm80Module := loadPTXGZ(r.d.load, &module, residentPrefillSM80PTX) == 0
		if !sm80Module {
			if err = routedCUDAError("load prefill module", loadPTXGZ(r.d.load, &module, residentPrefillPTX)); err != nil {
				return err
			}
		}
		defer func() {
			if err != nil {
				err = errors.Join(err, routedCUDAError("unload incomplete prefill module", r.d.unload(module)))
			}
		}()
		if err = routedCUDAError("load prefill matvec", r.d.function(&b.matvec, module, kernel)); err != nil {
			return err
		}
		if enableResidentPackedB(r.smMajor, r.smMinor, sm80Module) && routesPerTile == 40 && tokens == backend.MaxResidentExpertPrefillBlock &&
			r.hidden == 2048 && r.width == 512 && r.topK == 8 && m.numExperts == 256 && m.tq3 == 2 {
			if err = routedCUDAError("load full-block 32-route TQ3 matvec",
				r.d.function(&b.matvecFullBlock32, module, "eos_tq3_prefill_matvec32")); err != nil {
				return err
			}
			if err = routedCUDAError("load packed-B resident expert rotation", r.d.function(&b.rotatePackedB, r.module, "eos_resident_expert_rotate_packed_b")); err != nil {
				return err
			}
			if err = routedCUDAError("load packed-B SwiGLU rotation", r.d.function(&b.swigluPackedB, r.module, "eos_routed_q4_swiglu_rotate_packed_b")); err != nil {
				return err
			}
			if err = routedCUDAError("load packed-B full-block TQ3 gate matvec", r.d.function(&b.matvecGatePackedB32, module, "eos_tq3_prefill_gate_packed_b32")); err != nil {
				return err
			}
			if err = routedCUDAError("load packed-B full-block TQ3 down matvec", r.d.function(&b.matvecDownPackedB32, module, "eos_tq3_prefill_down_packed_b32")); err != nil {
				return err
			}
		}
		if err = routedCUDAError("load short TQ3 prefill matvec", r.d.function(&b.matvecShort, module, "eos_tq3_prefill_matvec_short")); err != nil {
			return err
		}
		if err = routedCUDAError("load batch TQ3 prefill matvec", r.d.function(&b.matvecBatch, module, "eos_tq3_prefill_matvec_batch")); err != nil {
			return err
		}
		if err = routedCUDAError("load aligned vec4 batch TQ3 prefill matvec", r.d.function(&b.matvecBatchVec4, module, "eos_tq3_prefill_matvec_batch_vec4")); err != nil {
			return err
		}
		if err = routedCUDAError("load paired TQ3 prefill matvec", r.d.function(&b.matvecPair, module, "eos_tq3_prefill_matvec_pair")); err != nil {
			return err
		}
		if err = routedCUDAError("load triple TQ3 prefill matvec", r.d.function(&b.matvecTriple, module, "eos_tq3_prefill_matvec_triple")); err != nil {
			return err
		}
		if err = routedCUDAError("load resident two-position TQ3 matvec", r.d.function(&b.matvecPairRegisters, module, "eos_tq3_prefill_matvec_pair_registers")); err != nil {
			return err
		}
		if err = routedCUDAError("load resident three-position TQ3 matvec", r.d.function(&b.matvecTripleRegisters, module, "eos_tq3_prefill_matvec_triple_registers")); err != nil {
			return err
		}
		if err = routedCUDAError("load prefill reduce", r.d.function(&b.reduce, module, "eos_tq3_prefill_reduce")); err != nil {
			return err
		}
		if err = routedCUDAError("load prefill batch reduce", r.d.function(&b.batchReduce, module, "eos_tq3_batch_reduce")); err != nil {
			return err
		}
		if err = routedCUDAError("load fused gate_up swiglu TQ3 batch", r.d.function(&b.gateUpSwigluBatch, module, "eos_tq3_prefill_gate_up_swiglu_batch")); err != nil {
			return err
		}
		if err = routedCUDAError("load aligned vec4 fused gate_up swiglu TQ3", r.d.function(&b.gateUpSwigluVec4, module, "eos_tq3_prefill_gate_up_swiglu_vec4")); err != nil {
			return err
		}
		if tokens >= residentUVADownPrefillMinTokens && uvaDownKernel != "" && r.width == residentUVADownPrefillWidth &&
			r.hidden%128 == 0 && m.tq3 == 2 && m.downBytes%16 == 0 &&
			slices.ContainsFunc(m.uvaBanks, func(bank [2]bool) bool { return bank[1] }) {
			if err = routedCUDAError("load TQ3 UVA down projection",
				r.d.function(&b.matvecUVADown, module, uvaDownKernel)); err != nil {
				return err
			}
		}

		if routesPerTile == 40 && tokens >= 1024 && b.matvecUVADown != 0 {
			if err = routedCUDAError("load expert-grouped TQ3 UVA down projection",
				r.d.function(&b.matvecUVADownByExpert, module, "eos_tq3_prefill_uva_down_by_expert")); err != nil {
				return err
			}
		}

		if b.matvecFullBlock32 != 0 && m.gateBytes%16 == 0 &&
			slices.ContainsFunc(m.uvaBanks, func(bank [2]bool) bool { return bank[0] }) {
			if err = routedCUDAError("load expert-grouped TQ3 UVA gate projection",
				r.d.function(&b.matvecUVAGateByExpert, module, "eos_tq3_prefill_uva_gate_by_expert")); err != nil {
				return err
			}
		}

		// Resolve all symbols before reserving the workspace so a failed
		// module load can be retried without retaining a second buffer.
		if r.tq3Kernels.module != 0 && sm80Module && r.smMajor >= 8 &&
			tokens > residentBatchMaxTokens && (routesPerTile == 8 || routesPerTile == 16) {
			if err = r.loadKudaTQ3Tensor(); err != nil {
				return err
			}
		}

		// All offsets are in floats or 32-bit routing words. The metadata is
		// copied together and the vector buffers stay aligned for float4 loads.
		padding := (-len(b.metadata)) & 3
		layout := []struct {
			ptr   *uint64
			words int
		}{
			{&b.groups, 3 * routes}, {&b.tokenIDs, routes}, {&b.scatter, routes}, {&b.weights, routes + padding},
			{&b.input, tokens * r.hidden}, {&b.act, max(tokens*r.hidden, routes*r.width)},
			{&b.partial, b.scratchWords}, {&b.out, tokens * r.hidden},
		}
		n := 0
		for _, buf := range layout {
			n += 4 * buf.words
		}
		var workspace uint64
		if err = r.allocate(&workspace, n, true); err != nil {
			return err
		}
		for _, buf := range layout {
			*buf.ptr = workspace
			workspace += uint64(4 * buf.words)
		}
		// SwiGLU consumes gate outputs before the down projection overwrites
		// them. The routed gate projection consumes inputRot before SwiGLU.
		b.gate, b.inputRot = b.partial, b.act
		r.prefillModule, m.prefill = module, b
		return nil
	})
}

// Attention, DeltaNet, residual mixing, and routed experts use the scratch
// in sequence on the same stream. Each caller supplies its simultaneous buffers.
func (b *residentPrefill) reuseScratch(buffers ...prefillBuffer) bool {
	words := 0
	for _, buffer := range buffers {
		words += buffer.words
	}
	if words > b.scratchWords {
		return false
	}
	address := b.partial
	for _, buffer := range buffers {
		*buffer.ptr = address
		address += uint64(4 * buffer.words)
	}
	return true
}

// ForwardResidentBlock shares weights between routes from different tokens and
// combines outputs in each token's original route order.
func (m *ResidentExperts) ForwardResidentBlock(layer int, dst, input []float32, routes []backend.ExpertRoute) error {
	return m.forwardResidentBlock(layer, dst, input, routes, nil)
}

func (m *ResidentExperts) ForwardResidentBlockWithRouter(layer int, dst, input []float32, selectRoutes func([]float32) ([]backend.ExpertRoute, error)) error {
	if selectRoutes == nil {
		return fmt.Errorf("resident prefill router requires an expert selector")
	}
	return m.forwardResidentBlock(layer, dst, input, nil, selectRoutes)
}

func (m *ResidentExperts) forwardResidentBlock(layer int, dst, input []float32, routes []backend.ExpertRoute,
	selectRoutes func([]float32) ([]backend.ExpertRoute, error)) error {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	b := m.prefill
	tokens := len(input) / r.hidden
	if r.lib == 0 || b == nil || tokens < 1 || tokens > b.tokens || len(input) != tokens*r.hidden ||
		len(dst) != len(input) || layer < 0 || layer >= len(m.banks) || (selectRoutes != nil && b.router == nil) {
		return fmt.Errorf("invalid resident prefill block")
	}
	return r.withContext(func() error {
		if err := routedCUDAError("upload prefill inputs", r.d.upload(b.input, unsafe.Pointer(&input[0]), uintptr(len(input)*4))); err != nil {
			return err
		}
		if selectRoutes != nil {
			scores, err := b.router.forward(r, layer, tokens, m.numExperts, b.input)
			if err != nil {
				return err
			}
			routes, err = selectRoutes(scores)
			if err != nil {
				return err
			}
		}
		if len(routes) != tokens*r.topK {
			return fmt.Errorf("invalid resident prefill route count")
		}
		shared := m.shared.loaded(layer)
		if m.paged != nil {
			if err := m.enqueuePagedBlock(layer, tokens, b.input, routes, shared); err != nil {
				return err
			}
		} else {
			groups, err := b.packRoutes(routes, m.numExperts, r.topK)
			if err != nil {
				return err
			}
			if err := routedCUDAError("upload prefill routing", r.d.upload(b.groups, unsafe.Pointer(&b.metadata[0]), uintptr(len(b.metadata)*4))); err != nil {
				return err
			}
			if err := m.enqueuePrefillExperts(layer, tokens, b.input, groups, 0, shared); err != nil {
				return err
			}
		}
		if err := routedCUDAError("download prefill outputs", r.d.download(unsafe.Pointer(&dst[0]), b.out, uintptr(len(dst)*4))); err != nil {
			return err
		}
		r.stats.ExpertBatches += uint64(tokens)
		r.stats.ExpertEvaluations += uint64(len(routes))
		r.stats.PrefillExpertBlocks++
		r.stats.PrefillExpertTokens += uint64(tokens)
		if selectRoutes != nil {
			r.stats.RouterPrefillTokens += uint64(tokens)
		}
		if shared {
			r.stats.SharedExpertTokens += uint64(tokens)
			r.stats.SharedExpertPrefillTokens += uint64(tokens)
		}
		return nil
	})
}

func (m *ResidentExperts) enqueuePrefillExperts(layer, tokens int, input uint64, groups int, active uint64, shared bool) error {
	return m.enqueuePrefillExpertsWithBias(layer, tokens, input, groups, active, shared, false)
}

func (m *ResidentExperts) enqueuePrefillExpertsWithBias(layer, tokens int, input uint64, groups int, active uint64, shared, joinSharedFork bool) error {
	return m.enqueuePrefillExpertsWithDown(layer, tokens, input, groups, active, shared, joinSharedFork, 0)
}

func (m *ResidentExperts) enqueuePrefillExpertsWithDown(layer, tokens int, input uint64, groups int, active uint64, shared, joinSharedFork bool, stagedDown uint64) error {
	if m.paged != nil {
		return m.enqueuePagedBlock(layer, tokens, input, nil, shared)
	}
	r, b := m.r, m.prefill
	routes := tokens * r.topK
	short := 0
	if tokens <= residentBatchMaxTokens {
		short = tokens
	}
	// The CUDA full-block kernels and Kuda tensor kernels each need
	// their matching packed producer. Short blocks keep FP32 activations.
	usePackedDown := b.swigluPackedB != 0 && b.matvecDownPackedB32 != 0 && active != 0 &&
		tokens == backend.MaxResidentExpertPrefillBlock && m.downBytes%16 == 0 &&
		(stagedDown != 0 || len(m.uvaBanks) == 0 || !m.uvaBanks[layer][1])
	usePackedGate := b.rotatePackedB != 0 && b.matvecGatePackedB32 != 0 &&
		tokens == backend.MaxResidentExpertPrefillBlock && m.gateBytes%16 == 0 &&
		(len(m.uvaBanks) == 0 || !m.uvaBanks[layer][0])
	useTensorGate := m.canKudaTensor(tokens, groups, active, false, m.banks[layer][0], input)
	// Keep the large, explicitly staged UVA paths on their own layout.
	useTensorDown := stagedDown == 0 && (tokens < residentUVADownPrefillMinTokens ||
		b.matvecUVADown == 0 || len(m.uvaBanks) == 0 || !m.uvaBanks[layer][1]) &&
		m.canKudaTensor(tokens, groups, active, true, m.banks[layer][1], input)
	if useTensorGate || usePackedGate {
		fn := b.rotatePackedB
		if useTensorGate {
			fn = r.tq3Kernels.pack
		}
		if err := m.packTQ3(fn, input, b.inputRot, r.hidden, tokens); err != nil {
			return err
		}
	} else if err := m.rotateInput(input, b.inputRot, r.hidden, tokens); err != nil {
		return err
	}
	if short != 0 && b.routesPerTile <= 8 && b.gateUpSwigluBatch != 0 && m.rotateOnlyFn != 0 {
		w32, c32, s32, comp := int32(r.width), int32(r.hidden), int32(m.gateBytes), m.tq3-1
		bank := m.banks[layer][0]
		gateKernel := b.gateUpSwigluBatch
		if b.gateUpSwigluVec4 != 0 && r.hidden%512 == 0 && m.gateBytes%16 == 0 && (bank&15) == 0 {
			gateKernel = b.gateUpSwigluVec4
		}
		if err := r.gpuLaunch(gateKernel, (r.width+3)/4, groups, 128,
			unsafe.Pointer(&bank), unsafe.Pointer(&b.inputRot), unsafe.Pointer(&b.gate),
			unsafe.Pointer(&b.groups), unsafe.Pointer(&b.tokenIDs), unsafe.Pointer(&m.centroids),
			unsafe.Pointer(&w32), unsafe.Pointer(&c32), unsafe.Pointer(&s32), unsafe.Pointer(&comp), unsafe.Pointer(&active)); err != nil {
			return err
		}
		rounds := m.rotationRounds
		if err := r.gpuLaunch(m.rotateOnlyFn, r.width/backend.RoutedTQ3GroupSize, routes, backend.RoutedTQ3GroupSize,
			unsafe.Pointer(&b.gate), unsafe.Pointer(&b.act), unsafe.Pointer(&m.perm), unsafe.Pointer(&m.sign1), unsafe.Pointer(&m.sign2),
			unsafe.Pointer(&w32), unsafe.Pointer(&rounds)); err != nil {
			return err
		}
	} else {
		bank := m.banks[layer][0]
		if useTensorGate {
			if err := m.launchPrefillMatVec(r.tq3Kernels.tensor, 64, 128, bank, b.inputRot, b.gate, b.tokenIDs, active,
				2*r.width, r.hidden, m.gateBytes, groups); err != nil {
				return err
			}
			r.stats.KudaTQ3TensorGate = true
		} else if usePackedGate {
			if err := m.launchPrefillMatVec(b.matvecGatePackedB32, 128, 256, bank, b.inputRot, b.gate, b.tokenIDs, active,
				2*r.width, r.hidden, m.gateBytes, groups); err != nil {
				return err
			}
		} else if f := m.prefillStack; b.matvecUVAGateByExpert != 0 && tokens == backend.MaxResidentExpertPrefillBlock &&
			f != nil && active == f.active && m.uvaBanks[layer][0] && bank%16 == 0 {
			rows, cols, stride := int32(2*r.width), int32(r.hidden), int32(m.gateBytes)
			if err := r.gpuLaunch(b.matvecUVAGateByExpert, 2*r.width/32, m.numExperts, 64,
				unsafe.Pointer(&bank), unsafe.Pointer(&b.inputRot), unsafe.Pointer(&b.gate),
				unsafe.Pointer(&f.offsets), unsafe.Pointer(&f.counts), unsafe.Pointer(&b.tokenIDs),
				unsafe.Pointer(&m.centroids), unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&stride)); err != nil {
				return err
			}
		} else if err := m.prefillMatVec(bank, b.inputRot, b.gate, b.tokenIDs, active, 2*r.width, r.hidden, m.gateBytes, groups, tokens); err != nil {
			return err
		}
		if useTensorDown || usePackedDown {
			fn := b.swigluPackedB
			if useTensorDown {
				fn = r.tq3Kernels.swigluPack
			}
			if err := m.packTQ3(fn, b.gate, b.act, r.width, routes); err != nil {
				return err
			}
		} else if err := m.swigluRotate(b.gate, b.act, r.width, routes); err != nil {
			return err
		}
	}
	down := m.banks[layer][1]
	if stagedDown != 0 {
		g := r.decodeGraphs
		if err := routedCUDAError("wait for staged TQ3 down bank", g.waitEvent(r.launchStream, g.commitJoinEvent, 0)); err != nil {
			return err
		}
		down = stagedDown
		r.stats.PrefillUVAStagedDownBanks++
	}
	if useTensorDown {
		fn := r.tq3Kernels.tensor
		if len(m.uvaBanks) != 0 && m.uvaBanks[layer][1] && m.tq3 == 2 && r.width == 512 {
			fn = r.tq3Kernels.staged
		}
		if err := m.launchPrefillMatVec(fn, 64, 128, down, b.act, b.partial, 0, active,
			r.hidden, r.width, m.downBytes, groups); err != nil {
			return err
		}
		r.stats.KudaTQ3TensorDown = true
		if fn == r.tq3Kernels.staged {
			r.stats.KudaTQ3TensorStaged = true
		}
	} else if usePackedDown {
		if stagedDown != 0 {
			r.stats.PrefillUVASharedDownBanks++
		}
		if err := m.launchPrefillMatVec(b.matvecDownPackedB32, 128, 256, down, b.act, b.partial, 0, active,
			r.hidden, r.width, m.downBytes, groups); err != nil {
			return err
		}
	} else if tokens >= residentUVADownPrefillMinTokens && b.matvecUVADown != 0 && down%16 == 0 && m.uvaBanks[layer][1] {
		if f := m.prefillStack; b.matvecUVADownByExpert != 0 && tokens >= 1024 && f != nil && active == f.active {
			// The staged bank is in device memory. Reuse the gate projection’s 32-route groups.
			if stagedDown != 0 && tokens == backend.MaxResidentExpertPrefillBlock && b.matvecFullBlock32 != 0 {
				if err := m.prefillMatVec(down, b.act, b.partial, 0, active, r.hidden, r.width, m.downBytes, groups, tokens); err != nil {
					return err
				}
			} else {
				// Gate/up already grouped the routes by expert. Reuse those offsets
				// and keep each packed weight tile staged across all its routes.
				rows, cols, stride := int32(r.hidden), int32(r.width), int32(m.downBytes)
				if err := r.gpuLaunch(b.matvecUVADownByExpert, r.hidden/128, m.numExperts, 256,
					unsafe.Pointer(&down), unsafe.Pointer(&b.act), unsafe.Pointer(&b.partial),
					unsafe.Pointer(&f.offsets), unsafe.Pointer(&f.counts), unsafe.Pointer(&m.centroids),
					unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&stride)); err != nil {
					return err
				}
			}
		} else if err := m.launchPrefillMatVec(b.matvecUVADown, 128, 256, down, b.act, b.partial, 0,
			active, r.hidden, r.width, m.downBytes, groups); err != nil {
			return err
		}
		r.stats.PrefillUVASharedDownBanks++
	} else if err := m.prefillMatVec(down, b.act, b.partial, 0, active, r.hidden, r.width, m.downBytes, groups, tokens); err != nil {
		return err
	}
	hidden, topK := int32(r.hidden), int32(r.topK)
	redBlocks, redThreads := (r.hidden+127)/128, 128
	if r.hidden%4 == 0 {
		redBlocks, redThreads = (r.hidden/4+31)/32, 32
	}
	var bias uint64
	if joinSharedFork {
		if err := r.decodeGraphs.joinOn(r.launchStream); err != nil {
			return err
		}
		bias = m.shared.out
	}
	reduceFn := b.reduce
	if short != 0 {
		reduceFn = b.batchReduce
	}
	kudaReduce := m.kudaReduce(bias, tokens)
	if kudaReduce != 0 {
		reduceFn = kudaReduce
	}
	if err := r.gpuLaunch(reduceFn, redBlocks, tokens, redThreads, unsafe.Pointer(&b.partial),
		unsafe.Pointer(&b.scatter), unsafe.Pointer(&b.weights), unsafe.Pointer(&b.out), unsafe.Pointer(&bias),
		unsafe.Pointer(&hidden), unsafe.Pointer(&topK)); err != nil {
		return err
	}
	if kudaReduce != 0 {
		r.stats.KudaTQ3Reduce = true
	}
	if shared {
		return m.shared.forward(r, layer, tokens, input, b.out)
	}
	return nil
}

func (b *residentPrefill) batchRouteTile(tokens int) int {
	if tokens == backend.MaxResidentExpertPrefillBlock && b.matvecFullBlock32 != 0 {
		return 32
	}
	if tokens <= residentBatchMaxTokens && b.routesPerTile > 8 {
		return 8
	}
	return b.routesPerTile
}

func (b *residentPrefill) packRoutes(routes []backend.ExpertRoute, experts, topK int) (int, error) {
	order := b.order[:len(routes)]
	for i, route := range routes {
		if route.Expert < 0 || route.Expert >= experts {
			return 0, fmt.Errorf("invalid resident expert %d", route.Expert)
		}
		order[i] = i
	}
	slices.SortFunc(order, func(i, j int) int {
		if byExpert := routes[i].Expert - routes[j].Expert; byExpert != 0 {
			return byExpert
		}
		return i - j
	})
	capacity := len(b.order)
	tile := b.batchRouteTile(len(routes) / topK)
	groups := 0
	for start := 0; start < len(order); {
		expert := routes[order[start]].Expert
		end := start + 1
		for end < min(start+tile, len(order)) && routes[order[end]].Expert == expert {
			end++
		}
		b.metadata[3*groups], b.metadata[3*groups+1], b.metadata[3*groups+2] = uint32(expert), uint32(start), uint32(end-start)
		groups++
		start = end
	}
	for slot, original := range order {
		b.metadata[3*capacity+slot] = uint32(original / topK)
		b.metadata[4*capacity+original] = uint32(slot)
		b.metadata[5*capacity+original] = math.Float32bits(routes[original].Weight)
	}
	return groups, nil
}

func (m *ResidentExperts) prefillMatVec(bank, input, out, tokens, active uint64, rows, cols, stride, groups, batch int) error {
	b := m.prefill
	short := 0
	if batch <= residentBatchMaxTokens {
		short = batch
	}
	if fn := m.r.tq3Kernels.grouped; fn != 0 && short != 0 &&
		m.canKudaGrouped(bank, input, out, tokens, active, rows, cols, stride, groups, batch) {
		err := m.launchPrefillMatVec(fn, 8, 128, bank, input, out, tokens, active, rows, cols, stride, groups)
		if err == nil {
			m.r.stats.KudaTQ3Grouped = true
		}
		return err
	}
	kernel, rowsPerBlock, threads := b.matvec, 4, 128
	// Shared-pointer short kernels avoid register pointer pressure and beat RegisterPointers by 0.25-0.43 ms.
	if short == 2 {
		kernel, rowsPerBlock = b.matvecPair, 8
	} else if short == 3 {
		kernel, rowsPerBlock = b.matvecTriple, 8
	} else if short > 5 {
		kernel, rowsPerBlock = b.matvecBatch, 8
		if b.matvecBatchVec4 != 0 && cols%512 == 0 && stride%16 == 0 && (bank&15) == 0 {
			kernel = b.matvecBatchVec4
		}
	} else if short != 0 {
		kernel, rowsPerBlock = b.matvecShort, 8
	} else if b.routesPerTile >= 8 {
		rowsPerBlock, threads = 128, 256
		if batch == backend.MaxResidentExpertPrefillBlock && b.matvecFullBlock32 != 0 {
			kernel = b.matvecFullBlock32
		}
	}
	return m.launchPrefillMatVec(kernel, rowsPerBlock, threads, bank, input, out, tokens, active, rows, cols, stride, groups)
}

func (m *ResidentExperts) launchPrefillMatVec(kernel uintptr, rowsPerBlock, threads int, bank, input, out, tokens, active uint64,
	rows, cols, stride, groups int) error {
	b := m.prefill
	r32, c32, s32, compact := int32(rows), int32(cols), int32(stride), m.tq3-1
	return m.r.gpuLaunch(kernel, (rows+rowsPerBlock-1)/rowsPerBlock, groups, threads, unsafe.Pointer(&bank), unsafe.Pointer(&input),
		unsafe.Pointer(&out), unsafe.Pointer(&b.groups), unsafe.Pointer(&tokens), unsafe.Pointer(&m.centroids),
		unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&s32), unsafe.Pointer(&compact), unsafe.Pointer(&active))
}
