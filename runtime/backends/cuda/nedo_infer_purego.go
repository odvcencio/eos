//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	_ "embed"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"unsafe"

	"m31labs.dev/eos/runtime/nedo"
)

var nedoDenseTCHook func(r *RoutedQ4) uintptr

//go:generate nvcc -ptx -arch=compute_75 -O3 --fmad=false -o nedo_infer.ptx nedo_infer.cu
//go:embed nedo_infer.ptx.gz
var nedoInferencePTX []byte

//go:embed kuda_nedo.ptx.gz
var kudaNeDOPTX []byte

// Resolve functions before recording either the predictor or solver
// graph. The CUDA driver owns both modules for the life of the graphs.
func (r *RoutedQ4) nedoKernel(fn *uintptr, name string) error {
	module := r.module
	if r.nedoKudaModule != 0 {
		switch name {
		case "nedo_pack", "nedo_global_mean_infer", "nedo_history", "kd_nedo_linear", "nedo_v4_pack_precond":
			module = r.nedoKudaModule
		}
	}
	return routedCUDAError(name, r.d.function(fn, module, name))
}

// NeDOPredictor runs the learned update of a NeDO simulation on CUDA. One
// instance owns one graph, a snapshot of the weights and topology, and
// pinned staging buffers. Close it when the simulation finishes.
type NeDOPredictor struct {
	r               *RoutedQ4
	w               *nedo.Weights
	cfg             nedo.Config
	csr             []uint32
	n               int
	hostIn, hostOut []float32
	// v4 curvature state. diagH changes every iteration, so it lives in
	// its own pinned staging buffer (hostDiag) and is re-uploaded by the
	// captured graph on every replay; the other buffers are device-only
	// scratch written by the v4 kernels. Zero for v1/v2/v3 configs.
	dDiagH, dPCurr      uint64
	dSqrtDiag, dLogDiag uint64
	dStats              uint64 // 8 floats; [rms_g, rms_p, mean_log_h, 0...]
	hostDiag            []float32
	exec                uintptr
	deviceIn, deviceOut uint64
	kernelArgsScratch   []unsafe.Pointer
	network             func(nedoLaunch)
	syncStream          func(uintptr) int32
	upload              func(uint64, unsafe.Pointer, uintptr, uintptr) int32
	download            func(unsafe.Pointer, uint64, uintptr, uintptr) int32
}

var _ nedo.Predictor = (*NeDOPredictor)(nil)

// NewNeDOPredictor selects the first visible CUDA device. The weights must
// stay immutable. Create a new predictor when weights or topology change.
func NewNeDOPredictor(w *nedo.Weights, rowPtr, colIdx []uint32) (*NeDOPredictor, error) {
	flat, off, err := w.PackFlatWeights()
	if err != nil {
		return nil, err
	}
	n := len(rowPtr) - 1
	if err := checkNeDOMesh(w.Config, rowPtr, colIdx); err != nil {
		return nil, err
	}
	// All dense kernels consume [input,output] for coalesced warp loads.
	// DirW2 uses DirOutDim() columns: 3 for nedo_v1, 4 with LocalScale,
	// 5 with ResidualSkip (nedo_v4).
	h := w.Config.LatentDim
	type transpose struct {
		off  uint32
		src  []float32
		cols int
	}
	transposes := []transpose{
		{off.EncW1, w.EncW1, h}, {off.EncW2, w.EncW2, h},
		{off.AggW1, w.AggW1, 4 * h}, {off.AggW2, w.AggW2, h},
		{off.DirW1, w.DirW1, h}, {off.DirW2, w.DirW2, w.Config.DirOutDim()},
		{off.ScaleW1, w.ScaleW1, h},
	}
	// Extra aggregation layers: W1 is [4*h, aggIn], W2 is [h, 4*h].
	for i := range w.ExtraAgg {
		transposes = append(transposes,
			transpose{off.ExtraAgg[i].W1, w.ExtraAgg[i].W1, 4 * h},
			transpose{off.ExtraAgg[i].W2, w.ExtraAgg[i].W2, h},
		)
	}
	for _, m := range transposes {
		rows := len(m.src) / m.cols
		for i := range rows {
			for j := range m.cols {
				flat[int(m.off)+i*m.cols+j] = m.src[j*rows+i]
			}
		}
	}
	r, err := openCUDAWorkspace(0)
	if err != nil {
		return nil, err
	}
	p := &NeDOPredictor{r: r, w: w, cfg: w.Config, n: n, csr: slices.Concat(rowPtr, colIdx)}
	if err := r.withContext(func() error { return p.record(flat, off) }); err != nil {
		return nil, errors.Join(err, r.Close())
	}
	return p, nil
}

// Check prevents accidentally reusing a captured graph for a different mesh.
func (p *NeDOPredictor) Check(w *nedo.Weights, rowPtr, colIdx []uint32) error {
	if p == nil || p.r == nil {
		return fmt.Errorf("cuda nedo: uninitialized predictor")
	}
	p.r.mu.Lock()
	defer p.r.mu.Unlock()
	if p.r.lib == 0 {
		return fmt.Errorf("cuda nedo: closed predictor")
	}
	if p.w != w || w.Config != p.cfg || !slices.Equal(rowPtr, p.csr[:p.n+1]) || !slices.Equal(colIdx, p.csr[p.n+1:]) {
		return fmt.Errorf("cuda nedo: weights or topology changed")
	}
	return nil
}

func (p *NeDOPredictor) Close() error {
	if p == nil || p.r == nil {
		return nil
	}
	return p.r.Close()
}

// Device returns the name of the device on which the graph was captured.
func (p *NeDOPredictor) Device() string { return p.r.stats.Device }

// Predict implements nedo.Predictor.
func (p *NeDOPredictor) Predict(dst, grad []float32, state *nedo.HistoryState) (float32, error) {
	res, err := p.Forward(dst, grad, state)
	return res.ScaleNew, err
}

// Forward writes the displacement into dst without mutating state. The
// gradient starts on the host, so compute the ordered RMS here instead of
// serializing 3*N additions on a single CUDA thread.
func (p *NeDOPredictor) Forward(dst, grad []float32, state *nedo.HistoryState) (nedo.ForwardResult, error) {
	if p == nil || p.r == nil {
		return nedo.ForwardResult{}, fmt.Errorf("cuda nedo: uninitialized predictor")
	}
	r := p.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 {
		return nedo.ForwardResult{}, fmt.Errorf("cuda nedo: closed predictor")
	}
	n3 := 3 * p.n
	k := p.cfg.KHis
	if state == nil || state.NumVerts != p.n || state.KHis != k || len(grad) != n3 || len(dst) != n3 || len(state.GradHist) != k*n3 || len(state.DXHist) != k*n3 {
		return nedo.ForwardResult{}, fmt.Errorf("cuda nedo: invalid displacement, gradient or history dimensions")
	}
	if !(state.Scale > 0 && state.Scale <= math.MaxFloat32) {
		return nedo.ForwardResult{}, fmt.Errorf("cuda nedo: invalid scale %g", state.Scale)
	}
	isV4 := p.cfg.CurvaturePrecond || p.cfg.EdgeWeightAgg || p.cfg.ResidualSkip
	if isV4 && len(state.DiagH) != 0 && len(state.DiagH) != p.n {
		return nedo.ForwardResult{}, fmt.Errorf("cuda nedo: diagH len %d != 0 and != n (%d)", len(state.DiagH), p.n)
	}
	// Curvature preconditioning accumulates the RMS sums in float64 on
	// the CPU reference (scale robustness); the legacy v1/v2/v3 float32
	// sum stays bit-identical when no v4 flag is set.
	var rms float32
	if p.cfg.CurvaturePrecond {
		var sq64 float64
		for _, x := range grad {
			sq64 += float64(x) * float64(x)
		}
		rms = float32(math.Sqrt(sq64/float64(n3))) + p.cfg.RMSEps
	} else {
		var sum float32
		for _, x := range grad {
			sum += x * x
		}
		rms = float32(math.Sqrt(float64(sum/float32(n3)))) + p.cfg.RMSEps
	}
	if !(rms <= math.MaxFloat32) {
		return nedo.ForwardResult{}, fmt.Errorf("cuda nedo: non-finite gradient RMS")
	}
	in := p.hostIn
	copy(in, grad)
	copy(in[n3:], state.GradHist)
	copy(in[n3*(1+k):], state.DXHist)
	in[len(in)-2], in[len(in)-1] = rms, state.Scale
	if isV4 && len(p.hostDiag) == p.n {
		// diagH changes every iteration and the captured graph uploads
		// hostDiag ahead of its kernels on every replay, so refresh the
		// pinned staging buffer here, before replay. Absent diagH means
		// identity curvature (all ones), matching the CPU h_i = 1 path.
		if len(state.DiagH) == p.n {
			copy(p.hostDiag, state.DiagH)
		} else {
			for i := range p.hostDiag {
				p.hostDiag[i] = 1.0
			}
		}
	}
	if err := p.replay(p.exec); err != nil {
		return nedo.ForwardResult{}, err
	}
	for _, x := range p.hostOut {
		if !(x >= -math.MaxFloat32 && x <= math.MaxFloat32) {
			return nedo.ForwardResult{}, fmt.Errorf("cuda nedo: non-finite prediction")
		}
	}
	copy(dst, p.hostOut[:n3])
	return nedo.ForwardResult{DXPred: dst, RMS: rms, ScaleNew: p.hostOut[n3], LogScaleDelta: p.hostOut[n3+1]}, nil
}

func (p *NeDOPredictor) record(flat []float32, off nedo.WeightOffsets) error {
	r := p.r
	g, err := r.graphDriver()
	if err != nil {
		return err
	}
	if err := routedCUDAError("create NeDO stream", g.createStream(&g.stream, 1)); err != nil {
		return err
	}
	r.decodeGraphs = g
	for _, sym := range []struct {
		name string
		fn   any
	}{
		{"cuMemcpyHtoDAsync_v2", &p.upload}, {"cuMemcpyDtoHAsync_v2", &p.download}, {"cuStreamSynchronize", &p.syncStream},
	} {
		addr, err := lookupCUDASym(r.lib, sym.name)
		if err != nil {
			return fmt.Errorf("cuda nedo: load %s: %w", sym.name, err)
		}
		registerCUDAFunc(sym.fn, addr)
	}
	if err := routedCUDAError("load NeDO PTX", loadPTXGZ(r.d.load, &r.module, nedoInferencePTX)); err != nil {
		return err
	}
	var linearHead uintptr
	if r.kuda.standalone {
		if err := routedCUDAError("load Kuda NeDO PTX", loadPTXGZ(r.d.load, &r.nedoKudaModule, kudaNeDOPTX)); err != nil {
			return err
		}
		if err := r.nedoKernel(&linearHead, "kd_nedo_linear"); err != nil {
			return err
		}
	}
	var pack, dense, tiled, norm, normLap, normLapGlob, globalMean, scale, output, outputLocalScale uintptr
	var v4ReduceStats, v4PackPrecond, v4NormLapGlobWeighted, v4OutputNewtonSkip uintptr
	for _, k := range []struct {
		name string
		fn   *uintptr
	}{
		{"nedo_pack", &pack}, {"nedo_dense", &dense}, {"nedo_dense_tiled", &tiled}, {"nedo_norm", &norm}, {"nedo_norm_lap", &normLap}, {"nedo_global_mean_infer", &globalMean}, {"nedo_norm_lap_glob", &normLapGlob}, {"nedo_scale", &scale}, {"nedo_output", &output}, {"nedo_output_local_scale", &outputLocalScale},
	} {
		if err := r.nedoKernel(k.fn, k.name); err != nil {
			return err
		}
	}
	// v4 kernels sit alongside the v2/v3 ones. They are only required
	// when a v4 flag is set, so a stale PTX without them still serves
	// v1/v2/v3 predictors; the parent regenerates nedo_infer.ptx from
	// nedo_infer.cu before running v4 configs.
	isV4 := p.cfg.CurvaturePrecond || p.cfg.EdgeWeightAgg || p.cfg.ResidualSkip
	for _, k := range []struct {
		name string
		fn   *uintptr
	}{
		{"nedo_v4_reduce_stats", &v4ReduceStats}, {"nedo_v4_pack_precond", &v4PackPrecond}, {"nedo_v4_norm_lap_glob_weighted", &v4NormLapGlobWeighted}, {"nedo_v4_output_newton_skip", &v4OutputNewtonSkip},
	} {
		if err := routedCUDAError(k.name, r.d.function(k.fn, r.module, k.name)); err != nil && isV4 {
			return err
		}
	}
	cfg := p.cfg
	n, h, f := p.n, cfg.LatentDim, cfg.InputDim
	inLen, outLen := n*f+2, n*3+2
	var host unsafe.Pointer
	if err := routedCUDAError("allocate NeDO staging", r.d.hostAlloc(&host, uintptr(4*(inLen+outLen)), 0)); err != nil {
		return err
	}
	r.hostAllocations = append(r.hostAllocations, host)
	stage := unsafe.Slice((*float32)(host), inLen+outLen)
	p.hostIn, p.hostOut = stage[:inLen:inLen], stage[inLen:]
	if isV4 {
		// Pinned staging for diagH: refreshed by Forward before every
		// replay and uploaded by the captured graph (see capture).
		var diagHost unsafe.Pointer
		if err := routedCUDAError("allocate NeDO diag staging", r.d.hostAlloc(&diagHost, uintptr(4*n), 0)); err != nil {
			return err
		}
		r.hostAllocations = append(r.hostAllocations, diagHost)
		p.hostDiag = unsafe.Slice((*float32)(diagHost), n)
		for i := range p.hostDiag {
			p.hostDiag[i] = 1.0
		}
	}
	// Live ranges: packed features and aggregation hidden share wide.
	// v0 and the direction hidden share a. b holds both LayerNorm outputs.
	var weights, csr, in, out, wide, a, b, v1, gmean, dirRaw uint64
	type bufSpec struct {
		ptr   *uint64
		elems int
	}
	bufs := []bufSpec{
		{&weights, len(flat)}, {&csr, len(p.csr)}, {&in, inLen}, {&out, outLen},
		{&wide, n * max(f, 4*h)}, {&a, n * h}, {&b, n * max(h, cfg.AggInputDim())}, {&v1, n * h}, {&gmean, h},
	}
	if isV4 {
		// v4 scratch: diagH [n], pCurr [3n], sqrtDiag/logDiag [n] and
		// the 8-float stats block written by nedo_v4_reduce_stats.
		bufs = append(bufs,
			bufSpec{&p.dDiagH, n},
			bufSpec{&p.dPCurr, 3 * n},
			bufSpec{&p.dSqrtDiag, n},
			bufSpec{&p.dLogDiag, n},
			bufSpec{&p.dStats, 8},
		)
	}
	if cfg.DirOutDim() == 5 {
		// Materialized raw direction outputs for the Newton skip head.
		bufs = append(bufs, bufSpec{&dirRaw, n * cfg.DirOutDim()})
	}
	for _, buf := range bufs {
		if err := r.allocate(buf.ptr, 4*buf.elems, true); err != nil {
			return err
		}
	}
	if err := routedCUDAError("upload NeDO weights", r.d.upload(weights, unsafe.Pointer(&flat[0]), uintptr(4*len(flat)))); err != nil {
		return err
	}
	if err := routedCUDAError("upload NeDO CSR", r.d.upload(csr, unsafe.Pointer(&p.csr[0]), uintptr(4*len(p.csr)))); err != nil {
		return err
	}
	w := func(o uint32) uint64 { return weights + uint64(o)*4 }
	fp := func(x float32) uint64 { return uint64(math.Float32bits(x)) }
	sMin, sMax := cfg.EffectiveScaleBounds()
	N, H, F, eps := uint64(n), uint64(h), uint64(f), fp(cfg.LayerNormEps)
	p.deviceIn, p.deviceOut = in, out
	var denseTC uintptr
	if nedoDenseTCHook != nil && os.Getenv("EOS_NEDO_NO_TC") != "1" {
		denseTC = nedoDenseTCHook(r)
	}
	p.network = func(launch nedoLaunch) {
		linear := func(x, y uint64, weight, bias uint32, residual, inner, width, activate uint64) {
			if linearHead != 0 && activate == 0 && width <= 8 {
				launch(linearHead, (n+127)/128, int(width), 128, x, w(weight), w(bias), y, residual, N, inner, width)
				return
			}
			if denseTC != 0 && n >= 32 && inner%16 == 0 && width%16 == 0 {
				launch(denseTC, (n+31)/32, int(width+31)/32, 128, x, w(weight), w(bias), y, residual, N, inner, width, activate)
				return
			}
			// The wider tile pays off on long dots. Keep the warp
			// kernel for small meshes and short or ragged layers.
			fn, rows := dense, 4
			if n >= 512 && inner >= 96 && inner%32 == 0 && width%32 == 0 && (activate == 0 || n >= 2048) {
				fn, rows = tiled, 16
			}
			launch(fn, (n+rows-1)/rows, int(width+31)/32, 128, x, w(weight), w(bias), y, residual, N, inner, width, activate)
		}
		block := ((h + 31) / 32) * 32
		if isV4 {
			// Fresh diagH/grad stats every step: block-0 reduction over
			// the device input buffer and the just-uploaded diagH.
			usePrecond := uint64(0)
			if cfg.CurvaturePrecond {
				usePrecond = 1
			}
			launch(v4ReduceStats, 1, 1, 256, in, p.dDiagH, p.dPCurr, p.dSqrtDiag, p.dLogDiag, p.dStats, N, fp(cfg.RMSEps), usePrecond)
			if cfg.CurvaturePrecond && f >= 3+6*cfg.KHis+4 {
				launch(v4PackPrecond, (n+127)/128, 1, 128, in, p.dDiagH, p.dPCurr, p.dLogDiag, p.dStats, wide, N, uint64(cfg.KHis), F, fp(cfg.RMSEps))
			} else {
				launch(pack, (n*f+127)/128, 1, 128, in, wide, N, F)
			}
		} else {
			launch(pack, (n*f+127)/128, 1, 128, in, wide, N, F)
		}
		linear(wide, b, off.EncW1, off.EncB1, 0, F, H, 1)
		linear(b, a, off.EncW2, off.EncB2, 0, H, H, 0)
		// Aggregation layers ping-pong between a (v0) and v1: cur is the
		// layer input and next its residual output. b holds the LayerNorm
		// output (AggInputDim wide: 2*H for LaplacianAgg, up to 3*H with
		// GlobalContext, fed into wide below). nedo_norm_lap_glob also
		// writes AggInputDim channels itself when GlobalContext is set.
		cur, next := a, v1
		for l := 0; l < cfg.EffectiveAggLayers(); l++ {
			var aggLNWeight, aggLNBias, aggW1, aggB1, aggW2, aggB2 uint32
			if l == 0 {
				aggLNWeight, aggLNBias = off.AggLNWeight, off.AggLNBias
				aggW1, aggB1, aggW2, aggB2 = off.AggW1, off.AggB1, off.AggW2, off.AggB2
			} else {
				eo := off.ExtraAgg[l-1]
				aggLNWeight, aggLNBias = eo.LNWeight, eo.LNBias
				aggW1, aggB1, aggW2, aggB2 = eo.W1, eo.B1, eo.W2, eo.B2
			}
			if isV4 {
				useLap, useGlob, useEdge := uint64(0), uint64(0), uint64(0)
				if cfg.LaplacianAgg {
					useLap = 1
				}
				if cfg.GlobalContext {
					launch(globalMean, h, 1, 256, cur, gmean, N, H)
					useGlob = 1
				}
				if cfg.EdgeWeightAgg {
					useEdge = 1
				}
				// Split views of the combined CSR buffer: row_ptr at
				// csr, col_idx just past row_ptr's n+1 entries.
				launch(v4NormLapGlobWeighted, n, 1, block, cur, csr, csr+uint64((n+1)*4), p.dSqrtDiag, gmean, w(aggLNWeight), w(aggLNBias), b, N, H, eps, useLap, useGlob, useEdge)
			} else if cfg.GlobalContext {
				launch(globalMean, h, 1, 256, cur, gmean, N, H)
				useLap := uint64(0)
				if cfg.LaplacianAgg {
					useLap = 1
				}
				launch(normLapGlob, n, 1, block, cur, csr, gmean, w(aggLNWeight), w(aggLNBias), b, N, H, eps, useLap, 1)
			} else if cfg.LaplacianAgg {
				launch(normLap, n, 1, block, cur, csr, w(aggLNWeight), w(aggLNBias), b, N, H, eps)
			} else {
				launch(norm, n, 1, block, cur, csr, w(aggLNWeight), w(aggLNBias), b, N, H, eps)
			}
			linear(b, wide, aggW1, aggB1, 0, uint64(cfg.AggInputDim()), 4*H, 1)
			linear(wide, next, aggW2, aggB2, cur, 4*H, H, 0)
			cur, next = next, cur
		}
		vFinal := cur
		launch(norm, n, 1, block, vFinal, 0, w(off.DirLNWeight), w(off.DirLNBias), b, N, H, eps)
		// Scale reads vFinal before DirW1 below overwrites a, which is
		// vFinal itself after an even number of aggregation layers. The
		// heads are otherwise independent and share no mutable state.
		launch(scale, 1, 1, block, vFinal, in, w(off.ScaleLNWeight), w(off.ScaleLNBias), w(off.ScaleW1), w(off.ScaleB1), w(off.ScaleW2), w(off.ScaleB2), out, N, F, H, eps, fp(cfg.MaxLogScaleDelta), fp(sMin), fp(sMax))
		linear(b, a, off.DirW1, off.DirB1, 0, H, H, 1)
		if cfg.ResidualSkip && cfg.DirOutDim() == 5 {
			// Materialize dir_raw [n*5], then the Newton skip head reads
			// s_new (out[3n], written by nedo_scale) and rms_p (stats[1])
			// through device pointers so per-step values stay fresh.
			linear(a, dirRaw, off.DirW2, off.DirB2, 0, H, uint64(cfg.DirOutDim()), 0)
			launch(v4OutputNewtonSkip, (n+127)/128, 1, 128, dirRaw, p.dPCurr, out+uint64(3*n*4), p.dStats+4, fp(cfg.EffectiveLocalScaleMax()), out, N)
		} else if cfg.LocalScale {
			launch(outputLocalScale, (n+127)/128, 1, 128, a, w(off.DirW2), w(off.DirB2), out, N, H, fp(cfg.EffectiveLocalScaleMax()))
		} else {
			launch(output, (n*3+127)/128, 1, 128, a, w(off.DirW2), w(off.DirB2), out, N, H)
		}
	}
	p.exec, err = p.capture(in, out, p.hostIn, p.hostOut, p.network)
	return err
}

type nedoLaunch func(fn uintptr, gx, gy, threads int, args ...uint64)

func (p *NeDOPredictor) capture(in, out uint64, inputs, outputs []float32, enqueue func(nedoLaunch)) (uintptr, error) {
	r := p.r
	g := r.decodeGraphs
	return g.capture(r, func() error {
		if inputs != nil {
			if err := routedCUDAError("capture NeDO input", p.upload(in, unsafe.Pointer(&inputs[0]), uintptr(len(inputs)*4), g.stream)); err != nil {
				return err
			}
		}
		if p.dDiagH != 0 && len(p.hostDiag) > 0 {
			// v4: diagH changes every iteration. Forward refreshes the
			// pinned hostDiag staging buffer before each replay, and
			// this captured node re-uploads it ahead of the kernels so
			// nedo_v4_reduce_stats always sees fresh diagH (and the
			// input node above always sees fresh gradCurr).
			if err := routedCUDAError("capture NeDO diagH", p.upload(p.dDiagH, unsafe.Pointer(&p.hostDiag[0]), uintptr(len(p.hostDiag)*4), g.stream)); err != nil {
				return err
			}
		}
		// CUDA reads each parameter using its declared size. Our Linux
		// targets are little-endian, so a slot can carry a pointer or a
		// low 32-bit integer/float. No Go address survives graph capture.
		var launchErr error
		launch := func(fn uintptr, gx, gy, threads int, args ...uint64) {
			if launchErr != nil {
				return
			}
			if cap(p.kernelArgsScratch) < len(args) {
				p.kernelArgsScratch = make([]unsafe.Pointer, len(args))
			} else {
				p.kernelArgsScratch = p.kernelArgsScratch[:len(args)]
			}
			params := p.kernelArgsScratch
			for i := range args {
				params[i] = unsafe.Pointer(&args[i])
			}
			launchErr = r.gpuLaunch(fn, gx, gy, threads, params...)
		}
		enqueue(launch)
		if launchErr != nil {
			return launchErr
		}
		if outputs == nil {
			return nil
		}
		return routedCUDAError("capture NeDO output", p.download(unsafe.Pointer(&outputs[0]), out, uintptr(len(outputs)*4), g.stream))
	})
}

func (p *NeDOPredictor) replay(exec uintptr) error {
	r := p.r
	return r.withContext(func() error {
		g := r.decodeGraphs
		if err := routedCUDAError("launch NeDO graph", g.launch(exec, g.stream)); err != nil {
			return err
		}
		return routedCUDAError("synchronize NeDO graph", p.syncStream(g.stream))
	})
}
