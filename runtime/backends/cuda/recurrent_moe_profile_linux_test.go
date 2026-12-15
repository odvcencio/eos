//go:build linux && (amd64 || arm64)

package cuda

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"os"
	"slices"
	"sort"
	"testing"
	"unsafe"

	"github.com/ebitengine/purego"
	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

func TestRecurrentMoEProductionProfile(t *testing.T) {
	if os.Getenv("EOS_PROFILE_RECURRENT_MOE") != "1" {
		t.Skip("set EOS_PROFILE_RECURRENT_MOE=1 to run RecurrentMoE production shape CUDA profile")
	}
	const (
		hidden      = 2048
		expertWidth = 512
		sharedWidth = 512
		numExperts  = 256
		topK        = 8
		numLayers   = 2
		streams     = 4
		rank        = 256
		keyHeads    = 16
		valueHeads  = 32
		deltaW      = 128
		attnHeads   = 16
		kvHeads     = 2
		attnW       = 256
		rotaryHalf  = 32
		maxVisible  = 2048
		vocabSize   = 248320
		prefillToks = 512
	)
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	rng := rand.New(rand.NewSource(42))
	q4 := func(rows, cols int) backend.Q4Projection {
		codes := make([]byte, rows*cols/2)
		scales := make([]float32, rows*(cols/64))
		for i := range scales {
			scales[i] = 0.01
		}
		return backend.Q4Projection{Rows: rows, Cols: cols, Codes: codes, Scales: scales}
	}
	f32 := func(n int, v float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = v
		}
		return out
	}
	bf16 := func(n int) []byte {
		return make([]byte, 2*n)
	}
	packing := backend.ExpertTQ3
	bankRNG := rand.New(rand.NewSource(141))
	expertBank := func(rows, cols int) []byte {
		page := packing.MatrixBytes(rows, cols)
		codes := rows * cols * 3 / 8
		bank := make([]byte, numExperts*page)
		_, _ = bankRNG.Read(bank[:codes])
		for i := codes; i < page; i += 4 {
			binary.LittleEndian.PutUint32(bank[i:], math.Float32bits(1.0/32))
		}
		for i := page; i < len(bank); i += page {
			copy(bank[i:i+page], bank[:page])
		}
		return bank
	}
	gateBuf := expertBank(2*expertWidth, hidden)
	downBuf := expertBank(hidden, expertWidth)

	m, err := NewResidentExperts(context.Background(), 0, hidden, expertWidth, topK, numLayers, numExperts, packing, spec,
		func(_ int, down bool) ([]byte, error) {
			if down {
				return downBuf, nil
			}
			return gateBuf, nil
		}, 1)
	if err != nil {
		t.Fatalf("NewResidentExperts: %v", err)
	}
	defer m.Close()

	if err := m.EnableTQ3PrefillWithTile(prefillToks, 16); err != nil {
		t.Fatalf("EnableTQ3PrefillWithTile: %v", err)
	}
	mixW := backend.ResidualMixWeights{
		Down:      q4(rank, hidden*streams),
		Up:        q4(hidden*streams, rank),
		Norm:      f32(hidden*streams, 1.0),
		Injection: f32(hidden*streams*streams, 0.01),
		Streams:   streams,
		Epsilon:   1e-6,
	}
	for l := range numLayers {
		if err := m.LoadResidualMix(l, false, mixW); err != nil {
			t.Fatalf("LoadResidualMix attn %d: %v", l, err)
		}
		if err := m.LoadResidualMix(l, true, mixW); err != nil {
			t.Fatalf("LoadResidualMix mlp %d: %v", l, err)
		}
		if err := m.LoadSharedExpertBF16(l, backend.SharedExpertBF16Weights{
			Gate:  bf16(sharedWidth * hidden),
			Up:    bf16(sharedWidth * hidden),
			Down:  bf16(hidden * sharedWidth),
			Score: bf16(hidden),
			Width: sharedWidth,
		}); err != nil {
			t.Fatalf("LoadSharedExpertBF16 %d: %v", l, err)
		}
		if err := m.LoadPrefillRouterBF16(l, bf16(numExperts*hidden)); err != nil {
			t.Fatalf("LoadPrefillRouterBF16 %d: %v", l, err)
		}
	}
	qkvRows := (2*keyHeads + valueHeads) * deltaW
	valDim := valueHeads * deltaW
	deltaWts := backend.DeltaNetPrefillWeights{
		QKV: q4(qkvRows, hidden), Z: q4(valDim, hidden), A: q4(valueHeads, hidden), B: q4(valueHeads, hidden),
		Output: q4(hidden, valDim), Convolution: f32(qkvRows*4, 0.1), DecayLog: f32(valueHeads, -2.0),
		TimeBias: f32(valueHeads, 0.0), Norm: f32(deltaW, 1.0),
		KeyHeads: keyHeads, ValueHeads: valueHeads, KeyWidth: deltaW, ValueWidth: deltaW, ConvolutionWidth: 4, Epsilon: 1e-6,
	}
	for l := range numLayers {
		if err := m.LoadDeltaNetPrefillLayer(l, deltaWts); err != nil {
			t.Fatalf("LoadDeltaNetPrefillLayer %d: %v", l, err)
		}
	}
	attnWts := backend.IndexedAttentionWeights{
		Q: q4(2*attnHeads*attnW, hidden), K: q4(kvHeads*attnW, hidden), V: q4(kvHeads*attnW, hidden), Output: q4(hidden, attnHeads*attnW),
		QueryNorm: f32(attnW, 1.0), KeyNorm: f32(attnW, 1.0),
		Heads: attnHeads, KVHeads: kvHeads, Width: attnW, RotaryHalf: rotaryHalf, MaxVisible: maxVisible, Epsilon: 1e-6,
	}
	for l := range numLayers {
		if err := m.LoadIndexedAttention(l, attnWts); err != nil {
			t.Fatalf("LoadIndexedAttention %d: %v", l, err)
		}
	}
	const pleKernel, pleNGram = 4, 3
	width := streams * hidden
	if err := m.LoadDecodePLE(0, backend.RecurrentMoEDecodePLEWeights{
		Key: q4(width, hidden), Value: q4(hidden, hidden), KeyNorm: f32(width, 1), QueryNorm: f32(width, 1),
		ConvNorm: f32(width, 1), Conv: f32(pleKernel*width, 0), Kernel: pleKernel, NGram: pleNGram, Epsilon: 1e-6,
	}); err != nil {
		t.Fatal(err)
	}
	vocabCodes := make([]byte, vocabSize*hidden/2)
	vocabScales := f32(vocabSize*(hidden/64), 0.01)
	if err := m.LoadQ4VocabHead(vocabSize, hidden, vocabCodes, vocabScales); err != nil {
		t.Fatalf("LoadQ4VocabHead: %v", err)
	}
	readoutMix := mixW
	readoutMix.Injection = nil
	if err := m.LoadGreedyReadout(readoutMix); err != nil {
		t.Fatalf("LoadGreedyReadout: %v", err)
	}
	if err := m.EnableRoutedDecodeGraph(); err != nil {
		t.Fatalf("EnableRoutedDecodeGraph: %v", err)
	}
	r := m.r
	var deltaConv, deltaRec, attnK, attnV, status uint64
	if err := r.withContext(func() error {
		if err := m.newRoutedDecode([]int{0}, true); err != nil {
			return err
		}
		if err := m.loadPrefillStack(); err != nil {
			return err
		}
		if m.prefillStack == nil {
			return errors.New("could not allocate the PLE prefill workspace")
		}
		f, p := m.prefillStack, m.ple
		projector := p.residentQ4Projector
		projector.quantized, projector.inputScales = f.quantized, f.scales
		if err := r.uploadPrefillVectors(prefillVector{&f.pleInputs[0], f32(prefillToks*hidden, 0.3)}); err != nil {
			return err
		}
		quantized, err := projector.quantizeInput(r, f.pleInputs[0], hidden, prefillToks)
		if err != nil {
			return err
		}
		if err := projector.project(r, p.layers[0].key, f.pleInputs[0], m.residual.input, width, hidden, prefillToks, quantized); err != nil {
			return err
		}
		if err := r.readPrefillVectors(prefillVector{&m.residual.input, make([]float32, 1)}); err != nil {
			return fmt.Errorf("verify wide Q4 projection in the PLE prefill workspace: %w", err)
		}
		if err := r.allocate(&status, 16, true); err != nil {
			return err
		}
		if err := r.allocate(&deltaConv, 4*qkvRows*3, true); err != nil {
			return err
		}
		if err := r.allocate(&deltaRec, 4*valueHeads*deltaW*deltaW, true); err != nil {
			return err
		}
		if err := r.allocate(&attnK, 4*(prefillToks+8)*kvHeads*attnW, true); err != nil {
			return err
		}
		if err := r.allocate(&attnV, 4*(prefillToks+8)*kvHeads*attnW, true); err != nil {
			return err
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	var dummy int32
	syncGPU := func() {
		if err := routedCUDAError("sync", r.d.download(unsafe.Pointer(&dummy), status, 4)); err != nil {
			t.Fatalf("sync: %v", err)
		}
	}

	// Build realistic routes (Zipf-ish mix of shared + spread across 256 experts)
	makeRoutes := func(tokens int) []backend.ExpertRoute {
		routes := make([]backend.ExpertRoute, tokens*topK)
		for tok := range tokens {
			used := make(map[int]bool, topK)
			for k := range topK {
				var e int
				for {
					if rng.Intn(3) == 0 {
						e = rng.Intn(32)
					} else {
						e = rng.Intn(numExperts)
					}
					if !used[e] {
						used[e] = true
						break
					}
				}
				routes[tok*topK+k] = backend.ExpertRoute{Expert: e, Weight: 1.0 / topK}
			}
		}
		return routes
	}

	var evCreate func(*uintptr, uint32) int32
	var evDestroy func(uintptr) int32
	var evRecord func(uintptr, uintptr) int32
	var evElapsed func(*float32, uintptr, uintptr) int32
	for _, sym := range []struct {
		name string
		dst  any
	}{
		{"cuEventCreate", &evCreate}, {"cuEventDestroy_v2", &evDestroy},
		{"cuEventRecord", &evRecord}, {"cuEventElapsedTime", &evElapsed},
	} {
		ptr, err := purego.Dlsym(r.lib, sym.name)
		if err != nil {
			t.Fatalf("dlsym %s: %v", sym.name, err)
		}
		purego.RegisterFunc(sym.dst, ptr)
	}
	var evStart, evEnd uintptr
	if err := r.withContext(func() error {
		if c := evCreate(&evStart, 0); c != 0 {
			return routedCUDAError("evCreate", c)
		}
		if c := evCreate(&evEnd, 0); c != 0 {
			return routedCUDAError("evCreate", c)
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	defer func() {
		_ = r.withContext(func() error {
			evDestroy(evStart)
			evDestroy(evEnd)
			return nil
		})
	}()

	// Hook r.d.launch to measure per-kernel GPU time cleanly via CUDA events
	kNames := map[uintptr]string{
		m.residual.normalize: "res_norm", m.residual.inject: "res_inject", m.residual.activate: "res_act",
		m.residual.combine: "res_combine", m.residual.decodeNorm: "res_dec_norm", m.residual.decodeDown: "res_dec_down",
		m.residual.shortDown: "res_short_down", m.residual.pairDown: "res_pair_down", m.residual.decodeUp: "res_dec_up", m.residual.pairUp: "res_pair_up", m.residual.tripleUp: "res_triple_up",
		m.residual.add: "res_add", m.residual.addNorm: "res_add_norm", m.residual.quantize: "q4_quantize",
		m.residual.projectQ4: "q4_proj", m.residual.projectOne: "q4_one", m.residual.projectPair: "q4_pair", m.residual.projectTriple: "q4_triple",
		m.residual.projectShort: "q4_short", m.residual.projectShortDown: "q4_short_down", m.residual.projectWide: "q4_wide",
		m.delta.conv: "delta_conv", m.delta.convOne: "delta_conv1", m.delta.convPair: "delta_conv2", m.delta.convTriple: "delta_conv3", m.delta.history: "delta_hist",
		m.delta.projectInputsOne: "delta_in1", m.delta.projectInputsPair: "delta_in2", m.delta.projectInputsTriple: "delta_in3",
		m.delta.queryKey: "delta_qk", m.delta.queryKeyGates: "delta_qk_gates",
		m.delta.gates: "delta_gates", m.delta.recurrent: "delta_recur", m.delta.outputGate: "delta_outgate",
		m.indexed.normRoPE: "attn_norm_rope", m.indexed.prepareDecode: "attn_prepare_decode", m.indexed.attend: "attn_attend",
		m.indexed.attendSplitK: "attn_splitk", m.indexed.attendReduce: "attn_reduce",
		m.indexed.projectQKV[0]: "attn_qkv1", m.indexed.projectQKV[1]: "attn_qkv2", m.indexed.projectQKV[2]: "attn_qkv3",
		m.prefill.router.project: "router_blk", m.prefill.router.projectOne: "router_1", m.prefill.router.projectPair: "router_2", m.prefill.router.projectTriple: "router_3", m.prefill.router.projectGEMM: "router_gemm",
		m.routedDecode.selectRoutes: "route_dec", m.routedDecode.selectTop8: "route_top8",
		m.shared.gateUp: "shared_gu", m.shared.gatePair: "shared_gu2", m.shared.gateTriple: "shared_gu3", m.shared.down: "shared_dn", m.shared.downPair: "shared_dn2", m.shared.downTriple: "shared_dn3",
		m.shared.gateGEMM: "shared_gu_gemm", m.shared.downGEMM: "shared_dn_gemm",
		m.prefill.matvec: "tq3_blk", m.prefill.matvecShort: "tq3_short", m.prefill.matvecPair: "tq3_pair", m.prefill.reduce: "tq3_red",
		m.prefill.matvecPairRegisters: "tq3_pair_reg", m.prefill.matvecTripleRegisters: "tq3_triple_reg",
		m.matvec: "tq3_dec", m.rotate: "tq3_rot", m.swigluRotateFn: "tq3_swiglu_rot", r.reduce: "tq3_dec_red",
		m.vocabPair: "vocab_pair", m.vocabTriple: "vocab_triple", m.vocabShort: "vocab_short", m.vocabArgmax: "vocab_argm", m.vocabFinal: "vocab_fin", m.vocabRound: "vocab_rnd",
	}

	origLaunch := r.d.launch
	var traceEnabled bool
	var traceScale float64
	traceMs := map[string]float64{}
	var kEv [2]uintptr
	_ = r.withContext(func() error {
		evCreate(&kEv[0], 0)
		evCreate(&kEv[1], 0)
		return nil
	})
	defer func() {
		_ = r.withContext(func() error {
			evDestroy(kEv[0])
			evDestroy(kEv[1])
			return nil
		})
	}()
	r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, sh uint32, st uintptr, p, e unsafe.Pointer) int32 {
		if !traceEnabled {
			return origLaunch(fn, gx, gy, gz, bx, by, bz, sh, st, p, e)
		}
		evRecord(kEv[0], st)
		rc := origLaunch(fn, gx, gy, gz, bx, by, bz, sh, st, p, e)
		evRecord(kEv[1], st)
		syncGPU()
		var ms float32
		evElapsed(&ms, kEv[0], kEv[1])
		name := kNames[fn]
		if name == "" {
			name = "other"
		}
		traceMs[name] += float64(ms) * traceScale
		return rc
	}

	timeOp := func(warmup, iters int, scale float64, fn func(iter int) error) float64 {
		samples := make([]float64, iters)
		if err := r.withContext(func() error {
			traceEnabled = false
			for i := range warmup {
				if err := fn(i); err != nil {
					return err
				}
			}
			syncGPU()
			for i := range iters {
				evRecord(evStart, 0)
				if err := fn(i); err != nil {
					return err
				}
				evRecord(evEnd, 0)
				syncGPU()
				var gpuMs float32
				evElapsed(&gpuMs, evStart, evEnd)
				samples[i] = float64(gpuMs)
			}
			traceEnabled = true
			traceScale = scale / 2.0
			for i := range 2 {
				if err := fn(i); err != nil {
					return err
				}
			}
			traceEnabled = false
			return nil
		}); err != nil {
			t.Fatalf("timeOp: %v", err)
		}
		sort.Float64s(samples)
		return samples[len(samples)/2]
	}
	timePair := func(fn func(run int, fused bool) error) [2]float64 {
		const warmup, count = 6, 40
		var samples [2][count]float32
		if err := r.withContext(func() error {
			for run := range warmup + count {
				for offset := range 2 {
					path := (run + offset) % 2
					evRecord(evStart, 0)
					if err := fn(run, path == 1); err != nil {
						return err
					}
					evRecord(evEnd, 0)
					syncGPU()
					if run >= warmup {
						evElapsed(&samples[path][run-warmup], evStart, evEnd)
					}
				}
			}
			return nil
		}); err != nil {
			t.Fatal(err)
		}
		var medians [2]float64
		for path := range samples {
			slices.Sort(samples[path][:])
			medians[path] = float64(samples[path][count/2])
		}
		return medians
	}

	var residualStreams, residualUpdate, shortGroups uint64
	streamInput, mixedUpdate := f32(3*streams*hidden, 0), f32(3*hidden, 0)
	for i := range streamInput {
		streamInput[i] = rng.Float32() - 0.5
	}
	for i := range mixedUpdate {
		mixedUpdate[i] = rng.Float32() - 0.5
	}
	if err := r.withContext(func() error {
		return r.allocatePrefillBuffers(prefillBuffer{&residualStreams, len(streamInput)},
			prefillBuffer{&residualUpdate, len(mixedUpdate)}, prefillBuffer{&shortGroups, 1})
	}); err != nil {
		t.Fatal(err)
	}
	if m.residual.hasShortKernels(3) {
		const tokens = 3
		mix := m.residual
		if err := r.withContext(func() error {
			return r.uploadPrefillVectors(prefillVector{&residualStreams, streamInput}, prefillVector{&residualUpdate, mixedUpdate},
				prefillVector{&mix.injection, f32(tokens*streams, 0.5)})
		}); err != nil {
			t.Fatal(err)
		}
		timings := timePair(func(iter int, fused bool) error {
			weights := mix.layers[iter%numLayers][1]
			if fused {
				return mix.injectBeforeMix(r, weights, residualStreams, residualUpdate, tokens)
			}
			if err := mix.injectBlock(r, residualStreams, residualUpdate, mix.injection, tokens); err != nil {
				return err
			}
			return mix.forward(r, weights, tokens, residualStreams)
		})
		t.Logf("tokens=%d residual add and mix over 40 layers  separate %.3f ms  fused %.3f ms", tokens, 40*timings[0], 40*timings[1])
	}

	for _, tokens := range []int{512, 2, 3, 1} {
		routes := makeRoutes(tokens)
		groups, err := m.prefill.packRoutes(routes, numExperts, topK)
		if err != nil {
			t.Fatalf("packRoutes(%d): %v", tokens, err)
		}
		past := 512
		if tokens == 512 {
			past = 0
		}

		clear(traceMs)
		resMs := timeOp(2, 10, 81, func(i int) error {
			l := i & 1
			if tokens == 1 {
				return m.residual.forwardDecode(r, m.residual.layers[l][0], m.residual.input, m.residual.mixed, m.residual.injection)
			}
			return m.residual.forward(r, m.residual.layers[l][0], tokens, m.residual.input)
		})
		resAddMs := timeOp(2, 10, 80, func(i int) error {
			return m.residual.injectBlock(r, m.residual.input, m.residual.mixed, m.residual.injection, tokens)
		})
		deltaMs := timeOp(2, 10, 30, func(i int) error {
			l := i & 1
			return m.delta.forward(r, m.delta.layers[l], tokens, m.delta.input, deltaConv, deltaRec)
		})
		attnMs := timeOp(2, 6, 10, func(i int) error {
			l := i & 1
			return m.indexed.forward(r, m.indexed.layers[l], m.indexed.input, m.indexed.rotary, attnK, attnV, 0, 0, past, tokens)
		})
		routerMs := timeOp(2, 10, 40, func(i int) error {
			l := i & 1
			if err := m.prefill.router.enqueue(r, l, tokens, numExperts, m.prefill.input); err != nil {
				return err
			}
			return m.enqueueRouteSelection(l, tokens, 1, m.prefill.router.output, m.prefill.weights, m.prefill.tokenIDs, status)
		})
		sharedMs := timeOp(2, 10, 40, func(i int) error {
			l := i & 1
			return m.shared.forward(r, l, tokens, m.prefill.input, m.prefill.out)
		})
		// Router timing writes its own token IDs and weights. Restore the expert fixture before timing it.
		if err := r.withContext(func() error {
			return routedCUDAError("upload expert route fixture", r.d.upload(m.prefill.groups, unsafe.Pointer(&m.prefill.metadata[0]), uintptr(4*len(m.prefill.metadata))))
		}); err != nil {
			t.Fatal(err)
		}
		var expertsMs float64
		if tokens == 1 {
			expertsMs = timeOp(2, 10, 40, func(i int) error {
				l := i & 1
				return m.enqueueRouted(l, m.prefill.input, topK)
			})
		} else {
			if tokens <= 3 {
				if err := r.withContext(func() error {
					return r.uploadPrefillVectors(prefillVector{&m.prefill.input, streamInput[:tokens*hidden]})
				}); err != nil {
					t.Fatal(err)
				}
			}
			expertsMs = timeOp(2, 10, 40, func(i int) error {
				l := i & 1
				return m.enqueuePrefillExperts(l, tokens, m.prefill.input, groups, 0, false)
			})
		}
		if tokens == 2 || tokens == 3 {
			outputs := [2][]float32{make([]float32, tokens*hidden), make([]float32, tokens*hidden)}
			b := m.prefill
			kernel, baseline := &b.matvecTripleRegisters, b.matvecShort
			if tokens == 2 {
				kernel, baseline = &b.matvecPairRegisters, b.matvecPair
			}
			registers := *kernel
			forward := func(iter int, fused bool) error {
				*kernel = baseline
				if fused {
					*kernel = registers
				}
				return m.enqueuePrefillExperts(iter&1, tokens, b.input, groups, shortGroups, false)
			}
			if err := r.withContext(func() error {
				count := int32(groups)
				return routedCUDAError("upload short TQ3 group count", r.d.upload(shortGroups, unsafe.Pointer(&count), 4))
			}); err != nil {
				t.Fatal(err)
			}
			timings := timePair(forward)
			if err := r.withContext(func() error {
				for path := range outputs {
					if err := forward(0, path == 1); err != nil {
						return err
					}
					if err := r.readPrefillVectors(prefillVector{&b.out, outputs[path]}); err != nil {
						return err
					}
				}
				return nil
			}); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(outputs[0], outputs[1]) {
				t.Fatalf("%d tokens: register-pointer TQ3 output differs", tokens)
			}
			greedy := make([]float32, hidden)
			for pos := range tokens {
				row := streamInput[pos*hidden : (pos+1)*hidden]
				shared := m.shared
				m.shared = nil
				err := m.ForwardResident(0, greedy, row, routes[pos*topK:(pos+1)*topK])
				m.shared = shared
				if err != nil {
					t.Fatal(err)
				}
				want := outputs[1][pos*hidden : (pos+1)*hidden]
				for i := range greedy {
					if greedy[i] != want[i] {
						t.Fatalf("%d tokens: TQ3 position %d column %d differs from single-token decode (%g versus %g)", tokens, pos, i, want[i], greedy[i])
					}
				}
			}
			t.Logf("tokens=%d TQ3 across 40 layers  shared pointers %.3f ms  register pointers %.3f ms", tokens, 40*timings[0], 40*timings[1])
		}
		var vocabMs float64
		if tokens == 1 {
			vocabMs = timeOp(2, 6, 1, func(i int) error {
				if err := r.matVec(m.vocabWeights, r.x, m.vocabLogits, vocabSize, hidden, 0, 0, 1); err != nil {
					return err
				}
				return m.enqueueVocabChoice(m.vocabChoice)
			})
		} else if tokens <= 3 {
			vocabMs = timeOp(2, 6, 1, func(i int) error {
				r32, c32, n32 := int32(vocabSize), int32(hidden), int32(tokens)
				kernel := m.vocabShort
				if tokens == 2 {
					kernel = m.vocabPair
				} else if tokens == 3 {
					kernel = m.vocabTriple
				}
				if err := r.gpuLaunch(kernel, (vocabSize+3)/4, 1, 128, unsafe.Pointer(&m.vocabWeights),
					unsafe.Pointer(&m.prefill.input), unsafe.Pointer(&m.vocabLogits),
					unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&n32)); err != nil {
					return err
				}
				return m.enqueueVocabChoices(m.vocabLogits, m.vocabCandidates, m.vocabChoice, tokens)
			})
		}

		// Measure true P0-boosted CUDA-graphed 40-layer breakdown for short decode/verify batches.
		if tokens <= 3 {
			timeGraph := func(reps int, enqueue func(i int) error) float64 {
				const warmup, count = 4, 15
				samples := make([]float64, count)
				if err := r.withContext(func() error {
					exec, err := r.decodeGraphs.capture(r, func() error {
						for i := range reps {
							if err := enqueue(i); err != nil {
								return err
							}
						}
						return nil
					})
					if err != nil {
						return err
					}
					defer func() { _ = r.decodeGraphs.release(exec) }()
					for i := range warmup {
						_ = i
						if err := routedCUDAError("warmup graph", r.decodeGraphs.launch(exec, r.decodeGraphs.stream)); err != nil {
							return err
						}
					}
					syncGPU()
					for i := range count {
						evRecord(evStart, r.decodeGraphs.stream)
						if err := routedCUDAError("replay graph", r.decodeGraphs.launch(exec, r.decodeGraphs.stream)); err != nil {
							return err
						}
						evRecord(evEnd, r.decodeGraphs.stream)
						syncGPU()
						var ms float32
						evElapsed(&ms, evStart, evEnd)
						samples[i] = float64(ms)
					}
					return nil
				}); err != nil {
					t.Fatalf("timeGraph: %v", err)
				}
				sort.Float64s(samples)
				return samples[len(samples)/2]
			}
			gRes := timeGraph(81, func(i int) error {
				l := i & 1
				if tokens == 1 {
					return m.residual.forwardDecodeAfterInject(r, m.residual.layers[l][0], residualStreams, residualUpdate, m.residual.injection, m.residual.mixed, m.residual.injection)
				}
				return m.residual.injectBeforeMix(r, m.residual.layers[l][0], residualStreams, residualUpdate, tokens)
			})
			gDelta := timeGraph(30, func(i int) error {
				return m.delta.forward(r, m.delta.layers[i&1], tokens, m.delta.input, deltaConv, deltaRec)
			})
			gAttn := timeGraph(10, func(i int) error {
				return m.indexed.forward(r, m.indexed.layers[i&1], m.indexed.input, m.indexed.rotary, attnK, attnV, 0, 0, past, tokens)
			})
			gRouter := timeGraph(40, func(i int) error {
				l := i & 1
				if err := m.prefill.router.enqueue(r, l, tokens, numExperts, m.prefill.input); err != nil {
					return err
				}
				return m.enqueueRouteSelection(l, tokens, 1, m.prefill.router.output, m.prefill.weights, m.prefill.tokenIDs, status)
			})
			gShared := timeGraph(40, func(i int) error {
				return m.shared.forward(r, i&1, tokens, m.prefill.input, m.prefill.out)
			})
			if err := r.withContext(func() error {
				return routedCUDAError("restore routes", r.d.upload(m.prefill.groups, unsafe.Pointer(&m.prefill.metadata[0]), uintptr(4*len(m.prefill.metadata))))
			}); err != nil {
				t.Fatal(err)
			}
			gTQ3 := timeGraph(40, func(i int) error {
				l := i & 1
				if tokens == 1 {
					return m.enqueueRouted(l, m.prefill.input, topK)
				}
				return m.enqueuePrefillExperts(l, tokens, m.prefill.input, groups, 0, false)
			})
			gVocab := timeGraph(1, func(i int) error {
				if tokens == 1 {
					if err := r.matVec(m.vocabWeights, r.x, m.vocabLogits, vocabSize, hidden, 0, 0, 1); err != nil {
						return err
					}
					return m.enqueueVocabChoice(m.vocabChoice)
				}
				r32, c32, n32 := int32(vocabSize), int32(hidden), int32(tokens)
				kernel := m.vocabShort
				if tokens == 2 {
					kernel = m.vocabPair
				} else if tokens == 3 {
					kernel = m.vocabTriple
				}
				if err := r.gpuLaunch(kernel, (vocabSize+3)/4, 1, 128, unsafe.Pointer(&m.vocabWeights),
					unsafe.Pointer(&m.prefill.input), unsafe.Pointer(&m.vocabLogits),
					unsafe.Pointer(&r32), unsafe.Pointer(&c32), unsafe.Pointer(&n32)); err != nil {
					return err
				}
				return m.enqueueVocabChoices(m.vocabLogits, m.vocabCandidates, m.vocabChoice, tokens)
			})
			gTot := gRes + gDelta + gAttn + gRouter + gShared + gTQ3 + gVocab
			t.Logf("GRAPHED tokens=%d | 40L=%.2f ms (res81=%.2f delta30=%.2f attn10=%.2f router40=%.2f shared40=%.2f tq3_40=%.2f vocab=%.2f)",
				tokens, gTot, gRes, gDelta, gAttn, gRouter, gShared, gTQ3, gVocab)
		}

		total40 := 81*resMs + 80*resAddMs + 30*deltaMs + 10*attnMs + 40*routerMs + 40*sharedMs + 40*expertsMs + vocabMs
		t.Logf("tokens=%3d | 40L GPU=%.2f ms (res81=%.2f add80=%.2f delta30=%.2f attn10=%.2f router40=%.2f shared40=%.2f tq3_40=%.2f vocab=%.2f) [groups=%d]",
			tokens, total40, 81*resMs, 80*resAddMs, 30*deltaMs, 10*attnMs, 40*routerMs, 40*sharedMs, 40*expertsMs, vocabMs, groups)
		type kv struct {
			k string
			v float64
		}
		var rows []kv
		for k, v := range traceMs {
			rows = append(rows, kv{k, v})
		}
		sort.Slice(rows, func(i, j int) bool { return rows[i].v > rows[j].v })
		for idx, item := range rows {
			if idx >= 12 || item.v < 0.15 {
				break
			}
			t.Logf("    %-18s %6.2f ms", item.k, item.v)
		}
	}
}

func TestRecurrentMoESpeculativeVerifyProfile(t *testing.T) {
	if os.Getenv("EOS_PROFILE_RECURRENT_MOE") != "1" {
		t.Skip("set EOS_PROFILE_RECURRENT_MOE=1 to run RecurrentMoE speculative verify CUDA profile")
	}
	const (
		hidden      = 2048
		expertWidth = 512
		sharedWidth = 512
		numExperts  = 256
		topK        = 8
		numLayers   = 3
		streams     = 4
		rank        = 256
		keyHeads    = 16
		valueHeads  = 32
		deltaW      = 128
		attnHeads   = 16
		kvHeads     = 2
		attnW       = 256
		rotaryHalf  = 32
		maxVisible  = 2048
		vocabSize   = 248320
		prefillToks = 64
	)
	spec := turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42).Spec()
	rng := rand.New(rand.NewSource(42))
	q4 := func(rows, cols int) backend.Q4Projection {
		codes := make([]byte, rows*cols/2)
		scales := make([]float32, rows*(cols/64))
		for i := range scales {
			scales[i] = 0.01
		}
		return backend.Q4Projection{Rows: rows, Cols: cols, Codes: codes, Scales: scales}
	}
	nvfp4Proj := func(rows, cols int) backend.NVFP4Projection {
		codes := make([]byte, rows*(cols/2))
		_, _ = rng.Read(codes)
		scales := make([]byte, rows*(cols/16))
		for i := range scales {
			scales[i] = byte(0x20 + rng.Intn(0x24))
		}
		return backend.NVFP4Projection{Rows: rows, Cols: cols, Codes: codes, Scales: scales, GlobalScale: 0.02}
	}
	f32 := func(n int, v float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = v
		}
		return out
	}
	bf16 := func(n int) []byte {
		return make([]byte, 2*n)
	}
	packing := backend.ExpertTQ3
	bankRNG := rand.New(rand.NewSource(141))
	expertBank := func(rows, cols int) []byte {
		page := packing.MatrixBytes(rows, cols)
		codes := rows * cols * 3 / 8
		bank := make([]byte, numExperts*page)
		_, _ = bankRNG.Read(bank[:codes])
		for i := codes; i < page; i += 4 {
			binary.LittleEndian.PutUint32(bank[i:], math.Float32bits(1.0/32))
		}
		for i := page; i < len(bank); i += page {
			copy(bank[i:i+page], bank[:page])
		}
		return bank
	}
	gateBuf := expertBank(2*expertWidth, hidden)
	downBuf := expertBank(hidden, expertWidth)

	m, err := NewResidentExperts(context.Background(), 0, hidden, expertWidth, topK, numLayers, numExperts, packing, spec,
		func(_ int, down bool) ([]byte, error) {
			if down {
				return downBuf, nil
			}
			return gateBuf, nil
		}, 1)
	if err != nil {
		t.Fatalf("NewResidentExperts: %v", err)
	}
	defer m.Close()

	if err := m.EnableTQ3PrefillWithTile(prefillToks, 16); err != nil {
		t.Fatalf("EnableTQ3PrefillWithTile: %v", err)
	}
	mixW := backend.ResidualMixWeights{
		Down:      q4(rank, hidden*streams),
		Up:        q4(hidden*streams, rank),
		Norm:      f32(hidden*streams, 1.0),
		Injection: f32(hidden*streams*streams, 0.01),
		Streams:   streams,
		Epsilon:   1e-6,
	}
	for l := range numLayers {
		if err := m.LoadResidualMix(l, false, mixW); err != nil {
			t.Fatalf("LoadResidualMix attn %d: %v", l, err)
		}
		if err := m.LoadResidualMix(l, true, mixW); err != nil {
			t.Fatalf("LoadResidualMix mlp %d: %v", l, err)
		}
		if err := m.LoadPrefillRouterBF16(l, bf16(numExperts*hidden)); err != nil {
			t.Fatalf("LoadPrefillRouterBF16 %d: %v", l, err)
		}
	}
	if err := m.LoadSharedExpertBF16(0, backend.SharedExpertBF16Weights{
		Gate:  bf16(sharedWidth * hidden),
		Up:    bf16(sharedWidth * hidden),
		Down:  bf16(hidden * sharedWidth),
		Score: bf16(hidden),
		Width: sharedWidth,
	}); err != nil {
		t.Fatalf("LoadSharedExpertBF16: %v", err)
	}
	if err := m.LoadSharedExpertQ4(1, backend.SharedExpertQ4Weights{
		Gate:  q4(sharedWidth, hidden),
		Up:    q4(sharedWidth, hidden),
		Down:  q4(hidden, sharedWidth),
		Score: bf16(hidden),
		Width: sharedWidth,
	}); err != nil {
		t.Fatalf("LoadSharedExpertQ4: %v", err)
	}
	hasNV := m.r.hasNVFP4()
	if hasNV {
		if err := m.LoadSharedExpertNVFP4(2, backend.SharedExpertNVFP4Weights{
			Gate:  nvfp4Proj(sharedWidth, hidden),
			Up:    nvfp4Proj(sharedWidth, hidden),
			Down:  nvfp4Proj(hidden, sharedWidth),
			Score: bf16(hidden),
			Width: sharedWidth,
		}); err != nil {
			t.Fatalf("LoadSharedExpertNVFP4: %v", err)
		}
	}

	qkvRows := (2*keyHeads + valueHeads) * deltaW
	valDim := valueHeads * deltaW
	deltaWts := backend.DeltaNetPrefillWeights{
		QKV: q4(qkvRows, hidden), Z: q4(valDim, hidden), A: q4(valueHeads, hidden), B: q4(valueHeads, hidden),
		Output: q4(hidden, valDim), Convolution: f32(qkvRows*4, 0.1), DecayLog: f32(valueHeads, -2.0),
		TimeBias: f32(valueHeads, 0.0), Norm: f32(deltaW, 1.0),
		KeyHeads: keyHeads, ValueHeads: valueHeads, KeyWidth: deltaW, ValueWidth: deltaW, ConvolutionWidth: 4, Epsilon: 1e-6,
	}
	for l := range numLayers {
		if err := m.LoadDeltaNetPrefillLayer(l, deltaWts); err != nil {
			t.Fatalf("LoadDeltaNetPrefillLayer %d: %v", l, err)
		}
	}
	attnWts := backend.IndexedAttentionWeights{
		Q: q4(2*attnHeads*attnW, hidden), K: q4(kvHeads*attnW, hidden), V: q4(kvHeads*attnW, hidden), Output: q4(hidden, attnHeads*attnW),
		QueryNorm: f32(attnW, 1.0), KeyNorm: f32(attnW, 1.0),
		Heads: attnHeads, KVHeads: kvHeads, Width: attnW, RotaryHalf: rotaryHalf, MaxVisible: maxVisible, Epsilon: 1e-6,
	}
	for l := range numLayers {
		if err := m.LoadIndexedAttention(l, attnWts); err != nil {
			t.Fatalf("LoadIndexedAttention %d: %v", l, err)
		}
	}
	const pleKernel, pleNGram = 4, 3
	width := streams * hidden
	if err := m.LoadDecodePLE(0, backend.RecurrentMoEDecodePLEWeights{
		Key: q4(width, hidden), Value: q4(hidden, hidden), KeyNorm: f32(width, 1), QueryNorm: f32(width, 1),
		ConvNorm: f32(width, 1), Conv: f32(pleKernel*width, 0), Kernel: pleKernel, NGram: pleNGram, Epsilon: 1e-6,
	}); err != nil {
		t.Fatal(err)
	}
	vocabCodes := make([]byte, vocabSize*hidden/2)
	vocabScales := f32(vocabSize*(hidden/64), 0.01)
	if err := m.LoadQ4VocabHead(vocabSize, hidden, vocabCodes, vocabScales); err != nil {
		t.Fatalf("LoadQ4VocabHead: %v", err)
	}
	readoutMix := mixW
	readoutMix.Injection = nil
	if err := m.LoadGreedyReadout(readoutMix); err != nil {
		t.Fatalf("LoadGreedyReadout: %v", err)
	}
	if err := m.EnableRoutedDecodeGraph(); err != nil {
		t.Fatalf("EnableRoutedDecodeGraph: %v", err)
	}

	r := m.r
	var deltaConv, deltaRec, attnK, attnV, status, tc8Partial, tc8Result uint64
	var residualStreams, residualUpdate uint64
	if err := r.withContext(func() error {
		if err := m.newRoutedDecode([]int{0}, true); err != nil {
			return err
		}
		if err := m.loadPrefillStack(); err != nil {
			return err
		}
		if err := r.allocate(&status, 16, true); err != nil {
			return err
		}
		if err := r.allocate(&deltaConv, 4*qkvRows*3, true); err != nil {
			return err
		}
		if err := r.allocate(&deltaRec, 4*valueHeads*deltaW*deltaW, true); err != nil {
			return err
		}
		if err := r.allocate(&attnK, 4*(prefillToks+520)*kvHeads*attnW, true); err != nil {
			return err
		}
		if err := r.allocate(&attnV, 4*(prefillToks+520)*kvHeads*attnW, true); err != nil {
			return err
		}
		if err := r.allocate(&tc8Partial, 128*8*16*4, true); err != nil {
			return err
		}
		if err := r.allocate(&tc8Result, 64, true); err != nil {
			return err
		}
		if err := r.allocatePrefillBuffers(
			prefillBuffer{&residualStreams, 8 * streams * hidden},
			prefillBuffer{&residualUpdate, 8 * hidden},
		); err != nil {
			return err
		}
		return r.uploadPrefillVectors(
			prefillVector{&m.prefill.input, f32(8*hidden, 0.25)},
			prefillVector{&m.residual.injection, f32(8*streams, 0.5)},
			prefillVector{&residualStreams, f32(8*streams*hidden, 0.1)},
			prefillVector{&residualUpdate, f32(8*hidden, 0.1)},
		)
	}); err != nil {
		t.Fatal(err)
	}

	var dummy int32
	syncGPU := func() {
		if err := routedCUDAError("sync", r.d.download(unsafe.Pointer(&dummy), status, 4)); err != nil {
			t.Fatalf("sync: %v", err)
		}
	}
	var evCreate func(*uintptr, uint32) int32
	var evDestroy func(uintptr) int32
	var evRecord func(uintptr, uintptr) int32
	var evElapsed func(*float32, uintptr, uintptr) int32
	for _, sym := range []struct {
		name string
		dst  any
	}{
		{"cuEventCreate", &evCreate}, {"cuEventDestroy_v2", &evDestroy},
		{"cuEventRecord", &evRecord}, {"cuEventElapsedTime", &evElapsed},
	} {
		ptr, err := purego.Dlsym(r.lib, sym.name)
		if err != nil {
			t.Fatalf("dlsym %s: %v", sym.name, err)
		}
		purego.RegisterFunc(sym.dst, ptr)
	}
	var evStart, evEnd uintptr
	if err := r.withContext(func() error {
		if c := evCreate(&evStart, 0); c != 0 {
			return routedCUDAError("evCreate", c)
		}
		if c := evCreate(&evEnd, 0); c != 0 {
			return routedCUDAError("evCreate", c)
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	defer func() {
		_ = r.withContext(func() error {
			evDestroy(evStart)
			evDestroy(evEnd)
			return nil
		})
	}()

	timeGraph := func(reps int, enqueue func(i int) error) float64 {
		const warmup, count = 4, 15
		samples := make([]float64, count)
		if err := r.withContext(func() error {
			exec, err := r.decodeGraphs.capture(r, func() error {
				for i := range reps {
					if err := enqueue(i); err != nil {
						return err
					}
				}
				return nil
			})
			if err != nil {
				return err
			}
			defer func() { _ = r.decodeGraphs.release(exec) }()
			for i := range warmup {
				_ = i
				if err := routedCUDAError("warmup graph", r.decodeGraphs.launch(exec, r.decodeGraphs.stream)); err != nil {
					return err
				}
			}
			syncGPU()
			for i := range count {
				evRecord(evStart, r.decodeGraphs.stream)
				if err := routedCUDAError("replay graph", r.decodeGraphs.launch(exec, r.decodeGraphs.stream)); err != nil {
					return err
				}
				evRecord(evEnd, r.decodeGraphs.stream)
				syncGPU()
				var ms float32
				evElapsed(&ms, evStart, evEnd)
				samples[i] = float64(ms)
			}
			return nil
		}); err != nil {
			t.Fatalf("timeGraph: %v", err)
		}
		sort.Float64s(samples)
		return samples[len(samples)/2]
	}

	makeRoutes := func(tokens int) []backend.ExpertRoute {
		routes := make([]backend.ExpertRoute, tokens*topK)
		for tok := range tokens {
			used := make(map[int]bool, topK)
			for k := range topK {
				var e int
				for {
					if rng.Intn(3) == 0 {
						e = rng.Intn(32)
					} else {
						e = rng.Intn(numExperts)
					}
					if !used[e] {
						used[e] = true
						break
					}
				}
				routes[tok*topK+k] = backend.ExpertRoute{Expert: e, Weight: 1.0 / topK}
			}
		}
		return routes
	}

	const past = 512
	for _, tokens := range []int{1, 2, 4, 6, 8} {
		routes := makeRoutes(tokens)
		groups, err := m.prefill.packRoutes(routes, numExperts, topK)
		if err != nil {
			t.Fatalf("packRoutes(%d): %v", tokens, err)
		}
		gRes := timeGraph(81, func(i int) error {
			l := i & 1
			if tokens == 1 {
				return m.residual.forwardDecodeAfterInject(r, m.residual.layers[l][0], residualStreams, residualUpdate, m.residual.injection, m.residual.mixed, m.residual.injection)
			}
			return m.residual.injectBeforeMix(r, m.residual.layers[l][0], residualStreams, residualUpdate, tokens)
		})
		gDelta := timeGraph(30, func(i int) error {
			return m.delta.forward(r, m.delta.layers[i&1], tokens, m.delta.input, deltaConv, deltaRec)
		})
		gAttn := timeGraph(10, func(i int) error {
			return m.indexed.forward(r, m.indexed.layers[i&1], m.indexed.input, m.indexed.rotary, attnK, attnV, 0, 0, past, tokens)
		})
		gRouter := timeGraph(40, func(i int) error {
			l := i & 1
			if err := m.prefill.router.enqueue(r, l, tokens, numExperts, m.prefill.input); err != nil {
				return err
			}
			return m.enqueueRouteSelection(l, tokens, 1, m.prefill.router.output, m.prefill.weights, m.prefill.tokenIDs, status)
		})
		m.shared.bf16TC8 = false
		gSharedBF16 := timeGraph(40, func(i int) error {
			return m.shared.forward(r, 0, tokens, m.prefill.input, m.prefill.out)
		})
		m.shared.bf16TC8 = true
		gSharedBF16TC8 := timeGraph(40, func(i int) error {
			return m.shared.forward(r, 0, tokens, m.prefill.input, m.prefill.out)
		})
		gSharedQ4 := timeGraph(40, func(i int) error {
			return m.shared.forward(r, 1, tokens, m.prefill.input, m.prefill.out)
		})
		var gSharedNVFP4 float64
		if hasNV {
			gSharedNVFP4 = timeGraph(40, func(i int) error {
				return m.shared.forward(r, 2, tokens, m.prefill.input, m.prefill.out)
			})
		}
		if err := r.withContext(func() error {
			return routedCUDAError("restore routes", r.d.upload(m.prefill.groups, unsafe.Pointer(&m.prefill.metadata[0]), uintptr(4*len(m.prefill.metadata))))
		}); err != nil {
			t.Fatal(err)
		}
		gTQ3 := timeGraph(40, func(i int) error {
			l := i & 1
			if tokens == 1 {
				return m.enqueueRouted(l, m.prefill.input, topK)
			}
			return m.enqueuePrefillExperts(l, tokens, m.prefill.input, groups, 0, false)
		})
		gVocab := timeGraph(1, func(i int) error {
			if tokens == 1 {
				if err := r.matVec(m.vocabWeights, r.x, m.vocabLogits, vocabSize, hidden, 0, 0, 1); err != nil {
					return err
				}
				return m.enqueueVocabChoice(m.vocabChoice)
			}
			quantized, qErr := m.delta.quantizeInput(r, m.prefill.input, hidden, tokens)
			if qErr != nil {
				return qErr
			}
			if !quantized {
				return errors.New("vocab tc8 input quantization unavailable")
			}
			return m.enqueueVocabGreedyTC8(m.delta.quantized, m.delta.inputScales, tc8Partial, tc8Result, tokens)
		})
		base := gRes + gDelta + gAttn + gRouter + gTQ3 + gVocab
		totBF16 := base + gSharedBF16
		totTC8 := base + gSharedBF16TC8
		totQ4 := base + gSharedQ4
		totNV := base + gSharedNVFP4
		t.Logf("VERIFY tokens=%d | total(bf16=%.2f bf16_tc8=%.2f q4=%.2f nvfp4=%.2f ms) | shared40(bf16=%.2f tc8=%.2f q4=%.2f nvfp4=%.2f) | res81=%.2f delta30=%.2f attn10=%.2f router40=%.2f tq3_40=%.2f vocab=%.2f",
			tokens, totBF16, totTC8, totQ4, totNV, gSharedBF16, gSharedBF16TC8, gSharedQ4, gSharedNVFP4, gRes, gDelta, gAttn, gRouter, gTQ3, gVocab)
	}
}
