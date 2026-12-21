//go:build (linux || windows) && cgo

package vulkan

/*
#include "recurrent_moe_vk.h"
*/
import "C"

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"strings"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

var (
	_ backend.LoopedMoEDeviceExecutor   = (*RecurrentMoEResident)(nil)
	_ backend.LoopedMoETrainAccelerator = (*RecurrentMoEResident)(nil)
)

const (
	vkLoopedOpRMSNorm         = 0
	vkLoopedOpBlockAttnRes    = 1
	vkLoopedOpQ4MatVec        = 2
	vkLoopedOpF32MatVec       = 3
	vkLoopedOpLoRAApplyBF16   = 4
	vkLoopedOpLoRAApplyF32    = 5
	vkLoopedOpMessageGate     = 6
	vkLoopedOpL2Clip          = 7
	vkLoopedOpShortConv       = 8
	vkLoopedOpRingKVAttention = 9
	vkLoopedOpBiasedTopK      = 10
	vkLoopedOpSoftcap         = 11
	vkLoopedOpSwiGLU          = 12
	vkLoopedOpArgmax          = 13
	vkLoopedOpAddScaled       = 14
	vkLoopedOpMoEReduce       = 15
	vkLoopedOpLoRAForward     = 16
	vkLoopedOpLoRABackwardDB  = 17
	vkLoopedOpLoRABackwardDA  = 18
	vkLoopedOpLoRABackwardDX  = 19
	vkLoopedOpAdamW           = 20

	vkLoopedRingCap   = 512
	vkLoopedMaxRank   = 128
	vkLoopedPipeSlot  = 3
	vkLoopedStateVer  = 1
	vkLoopedStateHDR  = 8 + 4 + 4 + 4 + 4
)

type vkLoopedProj struct {
	q4, f32   *vkBuf
	rows, cols int
}

func (p vkLoopedProj) present() bool { return p.q4 != nil || p.f32 != nil }

type vkLoopedCtrl struct {
	down, forget, gain vkLoopedProj
	rank               int
}

type vkLoopedLayer struct {
	heads, kvHeads, headDim          int
	dRel, relExtent                  int
	sConvKernel, convKernel          int
	slidingWindow                    int
	sliding                          bool
	qkClip, relClip, relScale        float32
	qDim, kvDim                      int
	wq, wk, wv, wo, wr, gateAttn     vkLoopedProj
	routerBuf                        *vkBuf
	routerRows, routerCols           int
	routerBias                       *vkBuf
	sinkProjBuf                      *vkBuf
	sinkRows, sinkCols               int
	sinkDirectBuf                    *vkBuf
	kProjBuf, vProjBuf               *vkBuf
	kProjRows, kProjCols             int
	vProjRows, vProjCols             int
	relTableBuf                      *vkBuf
	relTableLen                      int
	attnNorm, qNorm, kNorm, vNorm    *vkBuf
	attnNormLen, qNormLen            int
	kNormLen, vNormLen               int
	ksConv, vsConv                   *vkBuf
	attnSConv, mlpSConv, mlpQuery    *vkBuf
	kStatic, vStatic                 *vkBuf
	ql2Scale, relL2Scale             *vkBuf
	mlpNorm                          *vkBuf
	mlpNormLen                       int
	ctrlAttn, ctrlK, ctrlV, ctrlMLP  vkLoopedCtrl
	attnQueries                      [][]float32
	ringK, ringV                     *vkBuf
	ringCap                          int
	convHistK, convHistV             *vkBuf
	attnConvHist, mlpConvHist        *vkBuf
}

type vkLoopedModel struct {
	cfg           backend.LoopedModelDeviceConfig
	layers        []vkLoopedLayer
	pos, step     int
	convApplied   []int
	active        *vkLoopedLoRA
	inputStage   *vkBuf
	queryStage   *vkBuf
	xBuf         *vkBuf
	mixedBuf     *vkBuf
	normBuf      *vkBuf
	streamsBuf   *vkBuf
	updateBuf    *vkBuf
	qBuf         *vkBuf
	kBuf         *vkBuf
	vBuf         *vkBuf
	attnBuf      *vkBuf
	lowBuf       *vkBuf
	gateVecBuf   *vkBuf
	gateBuf      *vkBuf
	scoresBuf    *vkBuf
	routeIDsBuf  *vkBuf
	routeWBuf    *vkBuf
	expertBuf    *vkBuf
	moeOutBuf    *vkBuf
	logitsBuf    *vkBuf
	argmaxBuf    *vkBuf
	sinkBuf      *vkBuf
	attnScoresBuf *vkBuf
	embedNormBuf *vkBuf
	finalNormBuf *vkBuf
	outputQueryBuf *vkBuf
	outputRows   int
	outputCols   int
	msgQueries   [][][]float32
}

type vkLoopedLoRAProj struct {
	aBuf, bBuf, biasBuf *vkBuf
	rank, inDim, outDim int
	scale               float32
	bf16                bool
}

type vkLoopedLoRA struct {
	model     *RecurrentMoEResident
	adapterID string
	digest    string
	projs     map[string]vkLoopedLoRAProj
	bytes     int
	released  bool
}

func (h *vkLoopedLoRA) AdapterID() string { return h.adapterID }
func (h *vkLoopedLoRA) Digest() string    { return h.digest }
func (h *vkLoopedLoRA) DeviceBytes() int  { return h.bytes }
func (h *vkLoopedLoRA) Release() error {
	if h == nil || h.model == nil {
		return nil
	}
	h.model.mu.Lock()
	defer h.model.mu.Unlock()
	if h.released {
		return nil
	}
	h.released = true
	for _, pr := range h.projs {
		h.model.freeBufLocked(pr.aBuf)
		h.model.freeBufLocked(pr.bBuf)
		h.model.freeBufLocked(pr.biasBuf)
	}
	h.projs = nil
	h.bytes = 0
	return nil
}

func vkLoopedLoRAKey(layer int, target backend.MoENeedleTarget) string {
	return fmt.Sprintf("%d\x00%s", layer, target)
}

func (v *RecurrentMoEResident) ensureLoopedPipeLocked() error {
	if v.loopedPipe {
		return nil
	}
	if v.ctx == nil {
		return fmt.Errorf("Vulkan looped MoE requires an open Vulkan device")
	}
	spv := loopedMoESPIRV
	useSub := v.info.has_subgroup_arith != 0 && os.Getenv("EOS_VULKAN_NO_SUBGROUPS") != "1" && len(loopedMoESubgroupSPIRV) >= 20
	if useSub {
		spv = loopedMoESubgroupSPIRV
	}
	words, err := decodeSPIRVWords(spv)
	if err != nil {
		return err
	}
	var verr C.vkq4_error
	if C.vkq4_load_pipe(v.ctx, C.int(vkLoopedPipeSlot),
		(*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(words))), C.size_t(len(spv)), &verr) != 0 {
		if useSub {
			baseWords, berr := decodeSPIRVWords(loopedMoESPIRV)
			if berr != nil {
				return berr
			}
			if C.vkq4_load_pipe(v.ctx, C.int(vkLoopedPipeSlot),
				(*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(baseWords))), C.size_t(len(loopedMoESPIRV)), &verr) != 0 {
				return vkq4Err(&verr)
			}
		} else {
			return vkq4Err(&verr)
		}
	}
	v.loopedPipe = true
	return nil
}

func (v *RecurrentMoEResident) freeLoopedProjLocked(p *vkLoopedProj) {
	if p == nil {
		return
	}
	v.freeBufLocked(p.q4)
	v.freeBufLocked(p.f32)
	*p = vkLoopedProj{}
}

func (v *RecurrentMoEResident) freeLoopedCtrlLocked(c *vkLoopedCtrl) {
	if c == nil {
		return
	}
	v.freeLoopedProjLocked(&c.down)
	v.freeLoopedProjLocked(&c.forget)
	v.freeLoopedProjLocked(&c.gain)
	c.rank = 0
}

func (v *RecurrentMoEResident) freeLoopedLayerLocked(l *vkLoopedLayer) {
	if l == nil {
		return
	}
	for _, p := range []*vkLoopedProj{&l.wq, &l.wk, &l.wv, &l.wo, &l.wr, &l.gateAttn} {
		v.freeLoopedProjLocked(p)
	}
	for _, c := range []*vkLoopedCtrl{&l.ctrlAttn, &l.ctrlK, &l.ctrlV, &l.ctrlMLP} {
		v.freeLoopedCtrlLocked(c)
	}
	for _, b := range []*vkBuf{
		l.routerBuf, l.routerBias, l.sinkProjBuf, l.sinkDirectBuf,
		l.kProjBuf, l.vProjBuf, l.relTableBuf,
		l.attnNorm, l.qNorm, l.kNorm, l.vNorm,
		l.ksConv, l.vsConv, l.attnSConv, l.mlpSConv, l.mlpQuery,
		l.kStatic, l.vStatic, l.ql2Scale, l.relL2Scale, l.mlpNorm,
		l.ringK, l.ringV, l.convHistK, l.convHistV, l.attnConvHist, l.mlpConvHist,
	} {
		v.freeBufLocked(b)
	}
	*l = vkLoopedLayer{}
}

func (v *RecurrentMoEResident) freeLoopedLocked() {
	m := v.looped
	if m == nil {
		return
	}
	v.looped = nil
	if m.active != nil {
		m.active.released = true
		for _, pr := range m.active.projs {
			v.freeBufLocked(pr.aBuf)
			v.freeBufLocked(pr.bBuf)
			v.freeBufLocked(pr.biasBuf)
		}
		m.active.projs = nil
		m.active = nil
	}
	for i := range m.layers {
		v.freeLoopedLayerLocked(&m.layers[i])
	}
	for _, b := range []*vkBuf{
		m.inputStage, m.queryStage, m.xBuf, m.mixedBuf, m.normBuf, m.streamsBuf,
		m.updateBuf, m.qBuf, m.kBuf, m.vBuf, m.attnBuf, m.lowBuf, m.gateVecBuf,
		m.gateBuf, m.scoresBuf, m.routeIDsBuf, m.routeWBuf, m.expertBuf,
		m.moeOutBuf, m.logitsBuf, m.argmaxBuf, m.sinkBuf, m.attnScoresBuf,
		m.embedNormBuf, m.finalNormBuf, m.outputQueryBuf,
	} {
		v.freeBufLocked(b)
	}
}

func (v *RecurrentMoEResident) ensureDevBufLocked(dst **vkBuf, floats int) error {
	if floats < 1 {
		floats = 1
	}
	if *dst != nil && (*dst).bytes >= 4*floats {
		return nil
	}
	v.freeBufLocked(*dst)
	b, err := v.allocDeviceLocked(4*floats, nil, false)
	if err != nil {
		return err
	}
	*dst = b
	return nil
}

func (v *RecurrentMoEResident) ensureHostBufLocked(dst **vkBuf, bytes int) error {
	if bytes < 16 {
		bytes = 16
	}
	if *dst != nil && (*dst).bytes >= bytes {
		return nil
	}
	v.freeBufLocked(*dst)
	b, err := v.allocHostLocked(bytes, nil)
	if err != nil {
		return err
	}
	*dst = b
	return nil
}

func (v *RecurrentMoEResident) zeroDevBufLocked(dst **vkBuf) error {
	if *dst == nil {
		return nil
	}
	n := (*dst).bytes
	v.freeBufLocked(*dst)
	b, err := v.allocDeviceLocked(n, nil, true)
	if err != nil {
		return err
	}
	*dst = b
	return nil
}

func (v *RecurrentMoEResident) copyDevLocked(src *vkBuf, srcOff int, dst *vkBuf, dstOff int, nbytes int) error {
	if nbytes <= 0 {
		return nil
	}
	if src == nil || dst == nil || src.ptr == nil || dst.ptr == nil {
		return fmt.Errorf("Vulkan looped copy with nil buffer")
	}
	srcs := []*C.vkq4_buf{src.ptr}
	dsts := []*C.vkq4_buf{dst.ptr}
	so := []C.size_t{C.size_t(srcOff)}
	do := []C.size_t{C.size_t(dstOff)}
	sz := []C.size_t{C.size_t(nbytes)}
	var verr C.vkq4_error
	if C.vkq4_copy_multi(v.ctx, &srcs[0], &so[0], &dsts[0], &do[0], &sz[0], 1, &verr) != 0 {
		return vkq4Err(&verr)
	}
	return nil
}

func (v *RecurrentMoEResident) uploadVecLocked(vals []float32) (*vkBuf, error) {
	if len(vals) == 0 {
		return nil, nil
	}
	return v.uploadF32Locked(vals)
}

func (v *RecurrentMoEResident) uploadF32AutoLocked(vals []float32, expRows, expCols int) (*vkBuf, int, int, error) {
	if len(vals) == 0 {
		return nil, 0, 0, nil
	}
	rows, cols := expRows, expCols
	switch {
	case rows > 0 && cols > 0 && rows*cols == len(vals):
	case rows > 0 && len(vals)%rows == 0:
		cols = len(vals) / rows
	case cols > 0 && len(vals)%cols == 0:
		rows = len(vals) / cols
	default:
		rows, cols = len(vals), 1
	}
	buf, err := v.uploadF32Locked(vals)
	return buf, rows, cols, err
}

func (v *RecurrentMoEResident) uploadProjLocked(w backend.Q4Projection, f32 []float32, expRows, expCols int) (vkLoopedProj, error) {
	if len(w.Codes) > 0 {
		rows, cols := w.Rows, w.Cols
		if rows <= 0 {
			rows = expRows
		}
		if cols <= 0 {
			cols = expCols
		}
		if rows <= 0 || cols <= 0 {
			return vkLoopedProj{}, fmt.Errorf("Vulkan looped Q4 projection shape %dx%d unknown", rows, cols)
		}
		if cols%64 != 0 {
			return vkLoopedProj{}, fmt.Errorf("Vulkan looped Q4 cols %d must be a multiple of 64", cols)
		}
		buf, err := v.uploadQ4Locked(w, rows, cols)
		if err != nil {
			return vkLoopedProj{}, err
		}
		return vkLoopedProj{q4: buf, rows: rows, cols: cols}, nil
	}
	if len(f32) > 0 {
		buf, rows, cols, err := v.uploadF32AutoLocked(f32, expRows, expCols)
		if err != nil {
			return vkLoopedProj{}, err
		}
		return vkLoopedProj{f32: buf, rows: rows, cols: cols}, nil
	}
	return vkLoopedProj{}, nil
}

func (v *RecurrentMoEResident) loadCtrlLocked(c backend.LoopedGateControllerWeights, hidden int) (vkLoopedCtrl, error) {
	rank := c.GateRank
	if rank <= 0 {
		rank = 1
	}
	out := vkLoopedCtrl{rank: rank}
	var err error
	if out.down, err = v.uploadProjLocked(c.Down, c.DownF32, rank, hidden); err != nil {
		return out, err
	}
	if out.forget, err = v.uploadProjLocked(c.Forget, c.ForgetF32, rank, hidden); err != nil {
		return out, err
	}
	if out.gain, err = v.uploadProjLocked(c.Gain, c.GainF32, hidden, rank); err != nil {
		return out, err
	}
	if out.down.rows > 0 {
		out.rank = out.down.rows
	}
	return out, nil
}

func (v *RecurrentMoEResident) addLoopedOpLocked(op uint32, gx, gy int, bufs [8]*vkBuf, params [16]uint32) {
	params[0] = op
	v.addOp(C.VKQ4_PIPE_LOOPED_MOE, gx, gy, bufs, params)
}

func (v *RecurrentMoEResident) execPhaseLocked() error {
	if len(v.ops) == 0 {
		return nil
	}
	err := v.execOpsLocked()
	v.ops = v.ops[:0]
	return err
}

func (v *RecurrentMoEResident) execSingleLoopedLocked(op uint32, gx, gy int, bufs [8]*vkBuf, params [16]uint32) error {
	v.ops = v.ops[:0]
	v.addLoopedOpLocked(op, gx, gy, bufs, params)
	err := v.execOpsLocked()
	v.ops = v.ops[:0]
	return err
}

func (v *RecurrentMoEResident) dispatchProjLocked(p vkLoopedProj, in, out *vkBuf, accum bool) {
	if p.q4 != nil {
		acc := uint32(0)
		if accum {
			acc = 1
		}
		v.addLoopedOpLocked(vkLoopedOpQ4MatVec, p.rows, 1,
			[8]*vkBuf{p.q4, in, nil, nil, out}, [16]uint32{0, uint32(p.rows), uint32(p.cols), 0, 0, acc})
		return
	}
	if p.f32 != nil {
		acc := uint32(0)
		if accum {
			acc = 1
		}
		v.addLoopedOpLocked(vkLoopedOpF32MatVec, p.rows, 1,
			[8]*vkBuf{p.f32, in, nil, nil, out}, [16]uint32{0, uint32(p.rows), uint32(p.cols), 0, 0, acc})
	}
}

func (v *RecurrentMoEResident) runRMSNormLocked(inB, weight *vkBuf, inLen int, out *vkBuf, eps float32) error {
	hasW := uint32(0)
	if weight != nil {
		hasW = 1
	}
	v.ops = v.ops[:0]
	v.addLoopedOpLocked(vkLoopedOpRMSNorm, 1, 1,
		[8]*vkBuf{inB, weight, nil, nil, out},
		[16]uint32{0, uint32(inLen), math.Float32bits(eps), hasW, 0, 0})
	return v.execPhaseLocked()
}

func (v *RecurrentMoEResident) ensureLoopedScratchLocked() error {
	m := v.looped
	if m == nil {
		return fmt.Errorf("Vulkan looped MoE not initialized")
	}
	hidden := m.cfg.Hidden
	maxQ, maxKV, maxHeads, maxRank, maxCap := hidden, hidden, 1, max(1, m.cfg.GateRank), vkLoopedRingCap
	for i := range m.layers {
		l := &m.layers[i]
		maxQ = max(maxQ, l.qDim)
		maxKV = max(maxKV, l.kvDim)
		maxHeads = max(maxHeads, l.heads)
		maxCap = max(maxCap, l.ringCap)
		for _, c := range []vkLoopedCtrl{l.ctrlAttn, l.ctrlK, l.ctrlV, l.ctrlMLP} {
			maxRank = max(maxRank, c.rank)
		}
	}
	nStreams := max(1, m.cfg.AttnResBlockSize)
	topK := max(1, m.cfg.TopK)
	if err := v.ensureHostBufLocked(&m.inputStage, 4*hidden); err != nil {
		return err
	}
	if err := v.ensureHostBufLocked(&m.queryStage, 4*hidden); err != nil {
		return err
	}
	for dst, n := range map[* *vkBuf]int{
		&m.xBuf: hidden, &m.mixedBuf: hidden, &m.normBuf: hidden,
		&m.streamsBuf: nStreams * hidden, &m.updateBuf: hidden,
		&m.qBuf: maxQ, &m.kBuf: maxKV, &m.vBuf: maxKV, &m.attnBuf: maxQ,
		&m.lowBuf: maxRank, &m.gateVecBuf: hidden, &m.gateBuf: maxQ,
		&m.routeIDsBuf: topK, &m.routeWBuf: topK, &m.expertBuf: topK * hidden,
		&m.moeOutBuf: hidden, &m.sinkBuf: maxHeads, &m.attnScoresBuf: max(maxCap+1, nStreams),
	} {
		if err := v.ensureDevBufLocked(dst, n); err != nil {
			return err
		}
	}
	if err := v.ensureHostBufLocked(&m.scoresBuf, 4*max(1, m.cfg.NumExperts)); err != nil {
		return err
	}
	if err := v.ensureHostBufLocked(&m.logitsBuf, 4*max(1, m.cfg.VocabRows)); err != nil {
		return err
	}
	if err := v.ensureHostBufLocked(&m.argmaxBuf, 16); err != nil {
		return err
	}
	return nil
}

// Initializes looped device model state.
func (v *RecurrentMoEResident) InitLoopedDevice(cfg backend.LoopedModelDeviceConfig) error {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.closed || v.ctx == nil {
		return fmt.Errorf("Vulkan looped MoE requires an open device")
	}
	if cfg.Hidden < 1 || cfg.NumLayers < 1 || cfg.TopK < 1 || cfg.NumExperts < cfg.TopK {
		return fmt.Errorf("invalid looped config hidden=%d layers=%d topK=%d experts=%d", cfg.Hidden, cfg.NumLayers, cfg.TopK, cfg.NumExperts)
	}
	if cfg.LoopStart < 0 || cfg.LoopStart >= cfg.NumLayers {
		return fmt.Errorf("invalid looped LoopStart %d", cfg.LoopStart)
	}
	if cfg.LoopEnd == 0 {
		cfg.LoopEnd = cfg.NumLayers
	}
	if cfg.LoopEnd <= cfg.LoopStart || cfg.LoopEnd > cfg.NumLayers {
		return fmt.Errorf("invalid looped loop range [%d,%d) of %d layers", cfg.LoopStart, cfg.LoopEnd, cfg.NumLayers)
	}
	if cfg.LoopPasses < 0 || cfg.GateRank < 0 || cfg.AttnResBlockSize < 0 || cfg.VocabRows < 0 {
		return fmt.Errorf("invalid looped config negative sizes")
	}
	if cfg.LoopPasses == 0 {
		cfg.LoopPasses = 1
	}
	if cfg.AttnResBlockSize == 0 {
		cfg.AttnResBlockSize = 4
	}
	if cfg.RMSNormEps == 0 {
		cfg.RMSNormEps = 1e-5
	}
	if cfg.RouteScale == 0 {
		cfg.RouteScale = 1
	}
	if !vkLoopedFinite(cfg.RMSNormEps) || !vkLoopedFinite(cfg.RouteScale) || !vkLoopedFinite(cfg.FinalSoftcap) || cfg.FinalSoftcap < 0 {
		return fmt.Errorf("invalid looped config scalars")
	}
	switch strings.ToLower(strings.TrimSpace(cfg.KVFormat)) {
	case "", "f32", "fp32":
		cfg.KVFormat = "f32"
	case "q4":
		cfg.KVFormat = "q4"
	default:
		return fmt.Errorf("unsupported looped KV format %q", cfg.KVFormat)
	}
	if len(cfg.EmbedNorm) > 0 && len(cfg.EmbedNorm) != cfg.Hidden {
		return fmt.Errorf("looped EmbedNorm length %d, want %d", len(cfg.EmbedNorm), cfg.Hidden)
	}
	if len(cfg.FinalNorm) > 0 && len(cfg.FinalNorm) != cfg.Hidden {
		return fmt.Errorf("looped FinalNorm length %d, want %d", len(cfg.FinalNorm), cfg.Hidden)
	}
	v.freeLoopedLocked()
	m := &vkLoopedModel{
		cfg:         cfg,
		layers:      make([]vkLoopedLayer, cfg.NumLayers),
		convApplied: make([]int, cfg.NumLayers),
	}
	for i := range m.convApplied {
		m.convApplied[i] = -1
	}
	for li := range cfg.MsgQueries {
		row := make([][]float32, len(cfg.MsgQueries[li]))
		for qi := range cfg.MsgQueries[li] {
			row[qi] = append([]float32(nil), cfg.MsgQueries[li][qi]...)
		}
		m.msgQueries = append(m.msgQueries, row)
	}
	v.looped = m
	if err := v.ensureLoopedPipeLocked(); err != nil {
		v.freeLoopedLocked()
		return err
	}
	if err := v.ensureLoopedScratchLocked(); err != nil {
		v.freeLoopedLocked()
		return err
	}
	var err error
	if m.embedNormBuf, err = v.uploadVecLocked(cfg.EmbedNorm); err != nil {
		v.freeLoopedLocked()
		return err
	}
	if m.finalNormBuf, err = v.uploadVecLocked(cfg.FinalNorm); err != nil {
		v.freeLoopedLocked()
		return err
	}
	if len(cfg.OutputQuery) > 0 {
		if cfg.VocabRows > 0 && len(cfg.OutputQuery) == cfg.VocabRows*cfg.Hidden {
			m.outputRows, m.outputCols = cfg.VocabRows, cfg.Hidden
		} else if len(cfg.OutputQuery) == cfg.Hidden {
			m.outputRows, m.outputCols = 1, cfg.Hidden
		} else if len(cfg.OutputQuery)%cfg.Hidden == 0 {
			m.outputRows, m.outputCols = len(cfg.OutputQuery)/cfg.Hidden, cfg.Hidden
		} else {
			v.freeLoopedLocked()
			return fmt.Errorf("looped OutputQuery length %d incompatible with hidden %d", len(cfg.OutputQuery), cfg.Hidden)
		}
		if m.outputQueryBuf, err = v.uploadF32Locked(cfg.OutputQuery); err != nil {
			v.freeLoopedLocked()
			return err
		}
	}
	return nil
}

// Loads one dense looped layer.
func (v *RecurrentMoEResident) LoadLoopedDenseLayer(w backend.LoopedLayerDenseWeightsQ4) error {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.closed || v.ctx == nil {
		return fmt.Errorf("Vulkan looped MoE requires an open device")
	}
	m := v.looped
	if m == nil {
		return fmt.Errorf("Vulkan looped MoE not initialized")
	}
	if w.Layer < 0 || w.Layer >= m.cfg.NumLayers {
		return fmt.Errorf("looped layer %d out of range [0,%d)", w.Layer, m.cfg.NumLayers)
	}
	hidden := m.cfg.Hidden
	v.freeLoopedLayerLocked(&m.layers[w.Layer])
	l := &m.layers[w.Layer]
	l.heads = w.Heads
	if l.heads <= 0 {
		l.heads = 1
	}
	l.kvHeads = w.KVHeads
	if l.kvHeads <= 0 {
		l.kvHeads = l.heads
	}
	l.headDim = w.HeadDim
	if l.headDim <= 0 {
		if hidden%l.heads == 0 {
			l.headDim = hidden / l.heads
		} else {
			l.headDim = hidden
		}
	}
	l.dRel, l.relExtent = w.DRel, w.RelExtent
	l.sConvKernel, l.convKernel = w.SConvKernel, w.ConvKernel
	l.slidingWindow, l.sliding = w.SlidingWindow, w.Sliding
	l.qkClip, l.relClip = w.QKClip, w.RelClip
	l.relScale = 1
	if len(w.RelL2Scale) > 0 {
		l.relScale = w.RelL2Scale[0]
	}
	l.qDim = l.heads * l.headDim
	l.kvDim = l.kvHeads * l.headDim

	var err error
	// Projections.
	if l.wq, err = v.uploadProjLocked(w.WQ, nil, l.qDim, hidden); err != nil {
		return err
	}
	if l.wk, err = v.uploadProjLocked(w.WK, nil, l.kvDim, hidden); err != nil {
		return err
	}
	if l.wv, err = v.uploadProjLocked(w.WV, nil, l.kvDim, hidden); err != nil {
		return err
	}
	if l.wo, err = v.uploadProjLocked(w.WO, nil, hidden, l.qDim); err != nil {
		return err
	}
	relRows := l.dRel
	if relRows <= 0 {
		relRows = l.qDim
	}
	if l.wr, err = v.uploadProjLocked(w.WR, nil, relRows, l.qDim); err != nil {
		return err
	}
	if l.gateAttn, err = v.uploadProjLocked(w.GateAttn, nil, l.qDim, hidden); err != nil {
		return err
	}
	if len(w.WRF32) > 0 {
		relTableElems := (l.relExtent + 1) * l.headDim
		if l.relExtent > 0 && len(w.WRF32) == relTableElems && !l.wr.present() {
			if l.relTableBuf, err = v.uploadF32Locked(w.WRF32); err != nil {
				return err
			}
			l.relTableLen = len(w.WRF32)
		} else if !l.wr.present() {
			if l.wr, err = v.uploadProjLocked(backend.Q4Projection{}, w.WRF32, relRows, l.qDim); err != nil {
				return err
			}
		}
	}
	if len(w.RelProj) > 0 {
		// RelProj is used as the relative-position table when sized as one.
		if l.relTableBuf == nil {
			if l.relTableBuf, err = v.uploadF32Locked(w.RelProj); err != nil {
				return err
			}
			l.relTableLen = len(w.RelProj)
		}
	}
	// Router and sinks.
	if len(w.RouterF32) > 0 {
		if l.routerBuf, l.routerRows, l.routerCols, err = v.uploadF32AutoLocked(w.RouterF32, m.cfg.NumExperts, hidden); err != nil {
			return err
		}
	}
	if l.routerBias, err = v.uploadVecLocked(w.RouterBias); err != nil {
		return err
	}
	if len(w.SinkProjF32) > 0 {
		if len(w.SinkProjF32) == l.heads {
			if l.sinkDirectBuf, err = v.uploadF32Locked(w.SinkProjF32); err != nil {
				return err
			}
		} else if l.sinkProjBuf, l.sinkRows, l.sinkCols, err = v.uploadF32AutoLocked(w.SinkProjF32, l.heads, hidden); err != nil {
			return err
		}
	}
	if len(w.KWeightProjF32) > 0 {
		if l.kProjBuf, l.kProjRows, l.kProjCols, err = v.uploadF32AutoLocked(w.KWeightProjF32, l.kvDim, hidden); err != nil {
			return err
		}
	}
	if len(w.VWeightProjF32) > 0 {
		if l.vProjBuf, l.vProjRows, l.vProjCols, err = v.uploadF32AutoLocked(w.VWeightProjF32, l.kvDim, hidden); err != nil {
			return err
		}
	}
	// Norms, convolutions, static vectors and scales.
	if l.attnNorm, err = v.uploadVecLocked(w.AttnNorm); err != nil {
		return err
	}
	l.attnNormLen = len(w.AttnNorm)
	if l.qNorm, err = v.uploadVecLocked(w.QInputNorm); err != nil {
		return err
	}
	l.qNormLen = len(w.QInputNorm)
	if l.kNorm, err = v.uploadVecLocked(w.KInputNorm); err != nil {
		return err
	}
	l.kNormLen = len(w.KInputNorm)
	if l.vNorm, err = v.uploadVecLocked(w.VInputNorm); err != nil {
		return err
	}
	l.vNormLen = len(w.VInputNorm)
	if l.mlpNorm, err = v.uploadVecLocked(w.MLPNorm); err != nil {
		return err
	}
	l.mlpNormLen = len(w.MLPNorm)
	if l.ksConv, err = v.uploadVecLocked(w.KSConv); err != nil {
		return err
	}
	if l.vsConv, err = v.uploadVecLocked(w.VSConv); err != nil {
		return err
	}
	if l.kStatic, err = v.uploadVecLocked(w.KStaticW); err != nil {
		return err
	}
	if l.vStatic, err = v.uploadVecLocked(w.VStaticW); err != nil {
		return err
	}
	if l.ql2Scale, err = v.uploadVecLocked(w.QL2Scale); err != nil {
		return err
	}
	if l.relL2Scale, err = v.uploadVecLocked(w.RelL2Scale); err != nil {
		return err
	}
	if l.attnSConv, err = v.uploadVecLocked(w.AttnSConv); err != nil {
		return err
	}
	if l.mlpSConv, err = v.uploadVecLocked(w.MLPSConv); err != nil {
		return err
	}
	if l.mlpQuery, err = v.uploadVecLocked(w.MLPQuery); err != nil {
		return err
	}
	// Gate controllers.
	if l.ctrlAttn, err = v.loadCtrlLocked(w.CtrlAttn, hidden); err != nil {
		return err
	}
	if l.ctrlK, err = v.loadCtrlLocked(w.CtrlK, hidden); err != nil {
		return err
	}
	if l.ctrlV, err = v.loadCtrlLocked(w.CtrlV, hidden); err != nil {
		return err
	}
	if l.ctrlMLP, err = v.loadCtrlLocked(w.CtrlMLP, hidden); err != nil {
		return err
	}
	for _, q := range w.AttnQueries {
		if len(q) > 0 {
			l.attnQueries = append(l.attnQueries, append([]float32(nil), q...))
		}
	}
	// Ring KV cache and convolution histories.
	l.ringCap = vkLoopedRingCap
	if w.SlidingWindow > 0 {
		l.ringCap = w.SlidingWindow
	}
	l.ringCap = m.cfg.KVCapacity(l.ringCap)
	kvFloats := l.ringCap * l.kvDim
	if m.cfg.KVFormat == "q4" && l.headDim%64 == 0 {
		kvFloats = l.ringCap * l.kvHeads * (l.headDim/8 + l.headDim/64) + kvFloats
	}
	if l.ringK, err = v.allocDeviceLocked(4*max(kvFloats, 1), nil, true); err != nil {
		return err
	}
	if l.ringV, err = v.allocDeviceLocked(4*max(kvFloats, 1), nil, true); err != nil {
		return err
	}
	kernel := l.sConvKernel
	if kernel > 0 && (len(w.KSConv) > 0 || len(w.VSConv) > 0) {
		if l.convHistK, err = v.allocDeviceLocked(4*kernel*l.kvDim, nil, true); err != nil {
			return err
		}
		if l.convHistV, err = v.allocDeviceLocked(4*kernel*l.kvDim, nil, true); err != nil {
			return err
		}
	}
	attnKernel := l.convKernel
	if attnKernel <= 0 {
		attnKernel = l.sConvKernel
	}
	if attnKernel > 0 && len(w.AttnSConv) == hidden*attnKernel {
		if l.attnConvHist, err = v.allocDeviceLocked(4*attnKernel*hidden, nil, true); err != nil {
			return err
		}
	}
	if attnKernel > 0 && len(w.MLPSConv) == hidden*attnKernel {
		if l.mlpConvHist, err = v.allocDeviceLocked(4*attnKernel*hidden, nil, true); err != nil {
			return err
		}
	}
	return nil
}

func (v *RecurrentMoEResident) packBF16Locked(vals []uint16) (*vkBuf, error) {
	if len(vals) == 0 {
		return nil, nil
	}
	words := make([]uint32, (len(vals)+1)/2)
	for i := 0; i < len(vals); i += 2 {
		lo := uint32(vals[i])
		hi := uint32(0)
		if i+1 < len(vals) {
			hi = uint32(vals[i+1])
		}
		words[i/2] = lo | hi<<16
	}
	return v.allocDeviceLocked(4*len(words), unsafe.Pointer(unsafe.SliceData(words)), false)
}

// Uploads a generalized needle adapter.
func (v *RecurrentMoEResident) LoadLoopedLoRA(weights backend.MoELoRAWeights) (backend.MoELoRAHandle, error) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.closed || v.ctx == nil {
		return nil, fmt.Errorf("Vulkan looped MoE requires an open device")
	}
	m := v.looped
	if m == nil {
		return nil, fmt.Errorf("Vulkan looped MoE not initialized")
	}
	h := &vkLoopedLoRA{model: v, adapterID: weights.AdapterID, digest: weights.Digest, projs: make(map[string]vkLoopedLoRAProj)}
	fail := func(err error) (backend.MoELoRAHandle, error) {
		h.released = true
		for _, pr := range h.projs {
			v.freeBufLocked(pr.aBuf)
			v.freeBufLocked(pr.bBuf)
			v.freeBufLocked(pr.biasBuf)
		}
		return nil, err
	}
	for _, pr := range weights.Projections {
		if pr.Layer < 0 || pr.Layer >= m.cfg.NumLayers {
			return fail(fmt.Errorf("looped LoRA layer %d out of range", pr.Layer))
		}
		if !backend.ValidMoENeedleTarget(pr.Target) {
			return fail(fmt.Errorf("looped LoRA target %q invalid", pr.Target))
		}
		if pr.Rank < 1 || pr.Rank > vkLoopedMaxRank || pr.InDim < 1 || pr.OutDim < 1 {
			return fail(fmt.Errorf("looped LoRA rank/dims invalid rank=%d in=%d out=%d", pr.Rank, pr.InDim, pr.OutDim))
		}
		if !vkLoopedFinite(pr.Scale) {
			return fail(fmt.Errorf("looped LoRA scale %g invalid", pr.Scale))
		}
		key := vkLoopedLoRAKey(pr.Layer, pr.Target)
		if _, dup := h.projs[key]; dup {
			return fail(fmt.Errorf("duplicate looped LoRA layer=%d target=%q", pr.Layer, pr.Target))
		}
		proj := vkLoopedLoRAProj{rank: pr.Rank, inDim: pr.InDim, outDim: pr.OutDim, scale: pr.Scale}
		var err error
		switch strings.ToLower(strings.TrimSpace(pr.DType)) {
		case "f32":
			if len(pr.AF32) != pr.Rank*pr.InDim || len(pr.BF32) != pr.OutDim*pr.Rank {
				return fail(fmt.Errorf("looped LoRA f32 A/B length mismatch"))
			}
			if proj.aBuf, err = v.uploadF32Locked(pr.AF32); err != nil {
				return fail(err)
			}
			if proj.bBuf, err = v.uploadF32Locked(pr.BF32); err != nil {
				return fail(err)
			}
		case "bf16", "q4", "":
			if len(pr.ABF16) > 0 || len(pr.BBF16) > 0 {
				if len(pr.ABF16) != pr.Rank*pr.InDim || len(pr.BBF16) != pr.OutDim*pr.Rank {
					return fail(fmt.Errorf("looped LoRA bf16 A/B length mismatch"))
				}
				proj.bf16 = true
				if proj.aBuf, err = v.packBF16Locked(pr.ABF16); err != nil {
					return fail(err)
				}
				if proj.bBuf, err = v.packBF16Locked(pr.BBF16); err != nil {
					return fail(err)
				}
			} else if len(pr.AF32) == pr.Rank*pr.InDim && len(pr.BF32) == pr.OutDim*pr.Rank {
				if proj.aBuf, err = v.uploadF32Locked(pr.AF32); err != nil {
					return fail(err)
				}
				if proj.bBuf, err = v.uploadF32Locked(pr.BF32); err != nil {
					return fail(err)
				}
			} else {
				return fail(fmt.Errorf("looped LoRA dtype %q has no A/B payload", pr.DType))
			}
		default:
			return fail(fmt.Errorf("unsupported looped LoRA dtype %q", pr.DType))
		}
		if len(pr.BiasDelta) > 0 {
			if len(pr.BiasDelta) != pr.OutDim {
				return fail(fmt.Errorf("looped LoRA bias length %d, want %d", len(pr.BiasDelta), pr.OutDim))
			}
			if proj.biasBuf, err = v.uploadF32Locked(pr.BiasDelta); err != nil {
				return fail(err)
			}
		}
		for _, b := range []*vkBuf{proj.aBuf, proj.bBuf, proj.biasBuf} {
			if b != nil {
				h.bytes += b.bytes
			}
		}
		h.projs[key] = proj
	}
	return h, nil
}

// Activates a previously loaded adapter.
func (v *RecurrentMoEResident) SetActiveLoopedLoRA(handle backend.MoELoRAHandle) error {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.closed || v.looped == nil {
		return fmt.Errorf("Vulkan looped MoE not initialized")
	}
	if handle == nil {
		v.looped.active = nil
		return nil
	}
	h, ok := handle.(*vkLoopedLoRA)
	if !ok || h == nil || h.model != v || h.released {
		return fmt.Errorf("invalid or released looped LoRA handle")
	}
	v.looped.active = h
	return nil
}

func (v *RecurrentMoEResident) loopedStateBuffersLocked() []*vkBuf {
	m := v.looped
	bufs := []*vkBuf{
		m.xBuf, m.mixedBuf, m.normBuf, m.streamsBuf, m.updateBuf,
		m.qBuf, m.kBuf, m.vBuf, m.attnBuf, m.lowBuf, m.gateVecBuf, m.gateBuf,
		m.routeIDsBuf, m.routeWBuf, m.expertBuf, m.moeOutBuf, m.sinkBuf, m.attnScoresBuf,
	}
	for i := range m.layers {
		l := &m.layers[i]
		bufs = append(bufs, l.ringK, l.ringV, l.convHistK, l.convHistV, l.attnConvHist, l.mlpConvHist)
	}
	return bufs
}

func (v *RecurrentMoEResident) readLoopedBufLocked(b *vkBuf) ([]byte, error) {
	if b == nil || b.ptr == nil || b.bytes <= 0 {
		return nil, nil
	}
	if mp := C.vkq4_buf_mapping(b.ptr); mp != nil {
		out := make([]byte, b.bytes)
		copy(out, unsafe.Slice((*byte)(mp), b.bytes))
		return out, nil
	}
	stage, err := v.allocHostLocked(b.bytes, nil)
	if err != nil {
		return nil, err
	}
	defer v.freeBufLocked(stage)
	if err := v.copyDevLocked(b, 0, stage, 0, b.bytes); err != nil {
		return nil, err
	}
	var verr C.vkq4_error
	_ = C.vkq4_invalidate_host(v.ctx, stage.ptr, &verr)
	out := make([]byte, b.bytes)
	copy(out, unsafe.Slice((*byte)(C.vkq4_buf_mapping(stage.ptr)), b.bytes))
	return out, nil
}

func (v *RecurrentMoEResident) writeLoopedBufLocked(b *vkBuf, data []byte) error {
	if b == nil || len(data) == 0 {
		return nil
	}
	if len(data) > b.bytes {
		data = data[:b.bytes]
	}
	if mp := C.vkq4_buf_mapping(b.ptr); mp != nil {
		copy(unsafe.Slice((*byte)(mp), len(data)), data)
		var verr C.vkq4_error
		_ = C.vkq4_flush_host(v.ctx, b.ptr, &verr)
		return nil
	}
	stage, err := v.allocHostLocked(b.bytes, nil)
	if err != nil {
		return err
	}
	defer v.freeBufLocked(stage)
	copy(unsafe.Slice((*byte)(C.vkq4_buf_mapping(stage.ptr)), len(data)), data)
	var verr C.vkq4_error
	_ = C.vkq4_flush_host(v.ctx, stage.ptr, &verr)
	return v.copyDevLocked(stage, 0, b, 0, len(data))
}

// Clears recurrent device state.
func (v *RecurrentMoEResident) ResetLoopedStateGPU() error {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.closed || v.ctx == nil || v.looped == nil {
		return fmt.Errorf("Vulkan looped MoE not initialized")
	}
	m := v.looped
	if err := v.zeroDevBufLocked(&m.streamsBuf); err != nil {
		return err
	}
	if err := v.zeroDevBufLocked(&m.xBuf); err != nil {
		return err
	}
	for i := range m.layers {
		l := &m.layers[i]
		for _, dst := range []**vkBuf{&l.ringK, &l.ringV, &l.convHistK, &l.convHistV, &l.attnConvHist, &l.mlpConvHist} {
			if err := v.zeroDevBufLocked(dst); err != nil {
				return err
			}
		}
		m.convApplied[i] = -1
	}
	m.pos = 0
	m.step = 0
	return nil
}

// Captures recurrent device state.
func (v *RecurrentMoEResident) SnapshotLoopedStateGPU() (*backend.LoopedMoEStateSnapshot, error) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.closed || v.ctx == nil || v.looped == nil {
		return nil, fmt.Errorf("Vulkan looped MoE not initialized")
	}
	if err := v.ensureLoopedScratchLocked(); err != nil {
		return nil, err
	}
	m := v.looped
	bufs := v.loopedStateBuffersLocked()
	data := make([]byte, 0, 1024)
	hdr := make([]byte, vkLoopedStateHDR)
	copy(hdr, []byte{'E', 'L', 'O', 'O', 'P', 'M', 'O', 'E'})
	binary.LittleEndian.PutUint32(hdr[8:], vkLoopedStateVer)
	binary.LittleEndian.PutUint32(hdr[12:], uint32(m.pos))
	binary.LittleEndian.PutUint32(hdr[16:], uint32(m.step))
	binary.LittleEndian.PutUint32(hdr[20:], uint32(len(bufs)))
	data = append(data, hdr...)
	for _, b := range bufs {
		raw, err := v.readLoopedBufLocked(b)
		if err != nil {
			return nil, err
		}
		var sz [4]byte
		binary.LittleEndian.PutUint32(sz[:], uint32(len(raw)))
		data = append(data, sz[:]...)
		data = append(data, raw...)
	}
	return &backend.LoopedMoEStateSnapshot{Pos: m.pos, Data: data}, nil
}

// Restores recurrent device state.
func (v *RecurrentMoEResident) RestoreLoopedStateGPU(snap *backend.LoopedMoEStateSnapshot) error {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.closed || v.ctx == nil || v.looped == nil {
		return fmt.Errorf("Vulkan looped MoE not initialized")
	}
	if snap == nil || len(snap.Data) < vkLoopedStateHDR {
		return fmt.Errorf("invalid looped state snapshot")
	}
	if string(snap.Data[:8]) != "ELOOPMOE" {
		return fmt.Errorf("invalid looped state snapshot magic")
	}
	if binary.LittleEndian.Uint32(snap.Data[8:]) != vkLoopedStateVer {
		return fmt.Errorf("unsupported looped state snapshot version")
	}
	if err := v.ensureLoopedScratchLocked(); err != nil {
		return err
	}
	m := v.looped
	bufs := v.loopedStateBuffersLocked()
	if int(binary.LittleEndian.Uint32(snap.Data[20:])) != len(bufs) {
		return fmt.Errorf("looped state snapshot buffer count mismatch")
	}
	off := vkLoopedStateHDR
	for _, b := range bufs {
		if off+4 > len(snap.Data) {
			return fmt.Errorf("truncated looped state snapshot")
		}
		n := int(binary.LittleEndian.Uint32(snap.Data[off:]))
		off += 4
		if n < 0 || off+n > len(snap.Data) {
			return fmt.Errorf("truncated looped state snapshot")
		}
		if n > 0 && b != nil {
			if err := v.writeLoopedBufLocked(b, snap.Data[off:off+n]); err != nil {
				return err
			}
		}
		off += n
	}
	m.pos = int(binary.LittleEndian.Uint32(snap.Data[12:]))
	m.step = int(binary.LittleEndian.Uint32(snap.Data[16:]))
	for i := range m.convApplied {
		m.convApplied[i] = -1
	}
	return nil
}

func (v *RecurrentMoEResident) runControllerGateLocked(c vkLoopedCtrl, inB, oldB, newB, outB *vkBuf, hidden int) error {
	m := v.looped
	v.ops = v.ops[:0]
	if !c.down.present() || !c.gain.present() {
		v.addLoopedOpLocked(vkLoopedOpAddScaled, hidden, 1,
			[8]*vkBuf{oldB, newB, nil, nil, outB},
			[16]uint32{0, uint32(hidden), math.Float32bits(1), math.Float32bits(1), 0, 0, 0})
		return v.execPhaseLocked()
	}
	v.dispatchProjLocked(c.down, inB, m.lowBuf, false)
	v.addBarrier()
	if c.forget.present() {
		v.dispatchProjLocked(c.forget, inB, m.lowBuf, true)
		v.addBarrier()
	}
	v.dispatchProjLocked(c.gain, m.lowBuf, m.gateVecBuf, false)
	v.addBarrier()
	v.addLoopedOpLocked(vkLoopedOpMessageGate, (hidden+127)/128, 1,
		[8]*vkBuf{oldB, newB, m.gateVecBuf, nil, outB},
		[16]uint32{0, uint32(hidden), 0, 0, 0, 0, 0})
	return v.execPhaseLocked()
}

func (v *RecurrentMoEResident) runLoRAApplyLocked(layer int, targets []backend.MoENeedleTarget, inB, outB *vkBuf, inDim, outDim int) error {
	m := v.looped
	if m.active == nil || m.active.released {
		return nil
	}
	for _, tgt := range targets {
		pr, ok := m.active.projs[vkLoopedLoRAKey(layer, tgt)]
		if !ok || pr.inDim != inDim || pr.outDim != outDim {
			continue
		}
		v.ops = v.ops[:0]
		op := uint32(vkLoopedOpLoRAApplyF32)
		if pr.bf16 {
			op = vkLoopedOpLoRAApplyBF16
		}
		v.addLoopedOpLocked(op, outDim, 1,
			[8]*vkBuf{pr.aBuf, pr.bBuf, inB, nil, outB},
			[16]uint32{0, uint32(inDim), uint32(outDim), uint32(pr.rank), math.Float32bits(pr.scale), 0, 0, 1})
		if err := v.execPhaseLocked(); err != nil {
			return err
		}
		if pr.biasBuf != nil {
			v.ops = v.ops[:0]
			v.addLoopedOpLocked(vkLoopedOpAddScaled, (outDim+127)/128, 1,
				[8]*vkBuf{outB, pr.biasBuf, nil, nil, outB},
				[16]uint32{0, uint32(outDim), math.Float32bits(1), math.Float32bits(1), 0, 0, 0})
			if err := v.execPhaseLocked(); err != nil {
				return err
			}
		}
		return nil
	}
	return nil
}

func (v *RecurrentMoEResident) writeLoopedHostVecLocked(dst *vkBuf, vals []float32) error {
	if dst == nil || dst.ptr == nil {
		return fmt.Errorf("Vulkan looped host stage buffer missing")
	}
	mp := C.vkq4_buf_mapping(dst.ptr)
	if mp == nil {
		return fmt.Errorf("Vulkan looped host stage buffer unmapped")
	}
	n := min(len(vals), dst.bytes/4)
	copy(unsafe.Slice((*float32)(mp), dst.bytes/4)[:n], vals)
	var verr C.vkq4_error
	_ = C.vkq4_flush_host(v.ctx, dst.ptr, &verr)
	return nil
}

// Advances one token on device.
func (v *RecurrentMoEResident) ForwardLoopedTokenGPU(embedRow []float32, computeLogits bool, logitsOut []float32, maxPass int) (int32, error) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.closed || v.ctx == nil || v.looped == nil {
		return 0, fmt.Errorf("Vulkan looped MoE not initialized")
	}
	m := v.looped
	hidden := m.cfg.Hidden
	if len(embedRow) < hidden {
		return 0, fmt.Errorf("looped embed row length %d, want %d", len(embedRow), hidden)
	}
	if err := v.ensureLoopedScratchLocked(); err != nil {
		return 0, err
	}
	if err := v.writeLoopedHostVecLocked(m.inputStage, embedRow[:hidden]); err != nil {
		return 0, err
	}
	eps := m.cfg.RMSNormEps
	// Seed x with the (optionally normed) embedding.
	{
		hasW := uint32(0)
		if m.embedNormBuf != nil {
			hasW = 1
		}
		v.ops = v.ops[:0]
		v.addLoopedOpLocked(vkLoopedOpRMSNorm, 1, 1,
			[8]*vkBuf{m.inputStage, m.embedNormBuf, nil, nil, m.xBuf},
			[16]uint32{0, uint32(hidden), math.Float32bits(eps), hasW, 0, 0})
		if err := v.execPhaseLocked(); err != nil {
			return 0, err
		}
	}
	passes := m.cfg.LoopPasses
	if maxPass > 0 && maxPass < passes {
		passes = maxPass
	}
	if passes < 1 {
		passes = 1
	}
	var order []int
	for l := 0; l < m.cfg.LoopStart; l++ {
		order = append(order, l)
	}
	for p := 0; p < passes; p++ {
		for l := m.cfg.LoopStart; l < m.cfg.LoopEnd; l++ {
			order = append(order, l)
		}
	}
	for l := m.cfg.LoopEnd; l < m.cfg.NumLayers; l++ {
		order = append(order, l)
	}
	seenLayer := make([]bool, m.cfg.NumLayers)
	nStreams := max(1, m.cfg.AttnResBlockSize)
	writeQuery := func(vals []float32) error {
		if len(vals) != hidden {
			vals = nil
		}
		if vals == nil {
			zeros := make([]float32, hidden)
			return v.writeLoopedHostVecLocked(m.queryStage, zeros)
		}
		return v.writeLoopedHostVecLocked(m.queryStage, vals)
	}
	attnResStage := func(l *vkLoopedLayer, layerIdx int) error {
		var qvals []float32
		if len(l.attnQueries) > 0 {
			qvals = l.attnQueries[m.step%len(l.attnQueries)]
		} else if layerIdx < len(m.msgQueries) && len(m.msgQueries[layerIdx]) > 0 {
			qvals = m.msgQueries[layerIdx][m.step%len(m.msgQueries[layerIdx])]
		}
		if err := writeQuery(qvals); err != nil {
			return err
		}
		v.ops = v.ops[:0]
		v.addLoopedOpLocked(vkLoopedOpBlockAttnRes, 1, 1,
			[8]*vkBuf{m.streamsBuf, m.queryStage, nil, nil, m.mixedBuf, m.attnScoresBuf},
			[16]uint32{0, uint32(hidden), uint32(nStreams), 0, 0, 0, 0})
		return v.execPhaseLocked()
	}
	injectStream := func() error {
		off := (m.step % nStreams) * hidden * 4
		if err := v.copyDevLocked(m.xBuf, 0, m.streamsBuf, off, hidden*4); err != nil {
			return err
		}
		m.step++
		return nil
	}
	applyShortConv := func(hist, weights, vec *vkBuf, dim, kernel, vecLen int) error {
		if hist == nil || weights == nil || kernel <= 0 {
			return nil
		}
		if kernel > 1 {
			if err := v.copyDevLocked(hist, dim*4, hist, 0, (kernel-1)*dim*4); err != nil {
				return err
			}
		}
		if err := v.copyDevLocked(vec, 0, hist, (kernel-1)*dim*4, dim*4); err != nil {
			return err
		}
		v.ops = v.ops[:0]
		v.addLoopedOpLocked(vkLoopedOpShortConv, (dim+127)/128, 1,
			[8]*vkBuf{hist, weights, nil, nil, vec},
			[16]uint32{0, uint32(dim), uint32(kernel), uint32(kernel), 0, 0, 0})
		return v.execPhaseLocked()
	}

	for _, layerIdx := range order {
		l := &m.layers[layerIdx]
		if l.heads <= 0 {
			continue
		}
		firstPass := !seenLayer[layerIdx]
		seenLayer[layerIdx] = true

		// --- Attention sublayer ---
		if err := attnResStage(l, layerIdx); err != nil {
			return 0, err
		}
		{
			wgt := l.attnNorm
			if l.attnNormLen != hidden {
				wgt = nil
			}
			if err := v.runRMSNormLocked(m.mixedBuf, wgt, hidden, m.normBuf, eps); err != nil {
				return 0, err
			}
		}
		v.ops = v.ops[:0]
		v.dispatchProjLocked(l.wq, m.normBuf, m.qBuf, false)
		v.dispatchProjLocked(l.wk, m.normBuf, m.kBuf, false)
		v.dispatchProjLocked(l.wv, m.normBuf, m.vBuf, false)
		v.dispatchProjLocked(l.gateAttn, m.normBuf, m.gateBuf, false)
		if err := v.execPhaseLocked(); err != nil {
			return 0, err
		}
		if l.qNormLen == l.qDim && l.qNorm != nil {
			if err := v.runRMSNormLocked(m.qBuf, l.qNorm, l.qDim, m.qBuf, eps); err != nil {
				return 0, err
			}
		}
		if l.kNormLen == l.kvDim && l.kNorm != nil {
			if err := v.runRMSNormLocked(m.kBuf, l.kNorm, l.kvDim, m.kBuf, eps); err != nil {
				return 0, err
			}
		}
		if l.vNormLen == l.kvDim && l.vNorm != nil {
			if err := v.runRMSNormLocked(m.vBuf, l.vNorm, l.kvDim, m.vBuf, eps); err != nil {
				return 0, err
			}
		}
		if l.qkClip > 0 {
			v.ops = v.ops[:0]
			v.addLoopedOpLocked(vkLoopedOpL2Clip, 1, 1,
				[8]*vkBuf{m.qBuf, nil, nil, nil, m.qBuf},
				[16]uint32{0, uint32(l.qDim), math.Float32bits(l.qkClip), 0, 0, 0})
			v.addLoopedOpLocked(vkLoopedOpL2Clip, 1, 1,
				[8]*vkBuf{m.kBuf, nil, nil, nil, m.kBuf},
				[16]uint32{0, uint32(l.kvDim), math.Float32bits(l.qkClip), 0, 0, 0})
			if err := v.execPhaseLocked(); err != nil {
				return 0, err
			}
		}
		if firstPass && l.sConvKernel > 0 {
			if err := applyShortConv(l.convHistK, l.ksConv, m.kBuf, l.kvDim, l.sConvKernel, l.kvDim); err != nil {
				return 0, err
			}
			if err := applyShortConv(l.convHistV, l.vsConv, m.vBuf, l.kvDim, l.sConvKernel, l.kvDim); err != nil {
				return 0, err
			}
			m.convApplied[layerIdx] = m.pos
		}
		if l.kStatic != nil && l.kStatic.bytes >= 4*l.kvDim {
			v.ops = v.ops[:0]
			v.addLoopedOpLocked(vkLoopedOpAddScaled, (l.kvDim+127)/128, 1,
				[8]*vkBuf{m.kBuf, l.kStatic, nil, nil, m.kBuf},
				[16]uint32{0, uint32(l.kvDim), math.Float32bits(1), math.Float32bits(1), 0, 0, 0})
			if err := v.execPhaseLocked(); err != nil {
				return 0, err
			}
		}
		if l.vStatic != nil && l.vStatic.bytes >= 4*l.kvDim {
			v.ops = v.ops[:0]
			v.addLoopedOpLocked(vkLoopedOpAddScaled, (l.kvDim+127)/128, 1,
				[8]*vkBuf{m.vBuf, l.vStatic, nil, nil, m.vBuf},
				[16]uint32{0, uint32(l.kvDim), math.Float32bits(1), math.Float32bits(1), 0, 0, 0})
			if err := v.execPhaseLocked(); err != nil {
				return 0, err
			}
		}
		// Sink logits and gate logits.
		var sinkBind *vkBuf
		var flags uint32
		if l.sinkDirectBuf != nil && l.sinkDirectBuf.bytes >= 4*l.heads {
			sinkBind = l.sinkDirectBuf
			flags |= 1
		} else if l.sinkProjBuf != nil && l.sinkRows == l.heads && l.sinkCols == hidden {
			sp := vkLoopedProj{f32: l.sinkProjBuf, rows: l.sinkRows, cols: l.sinkCols}
			v.ops = v.ops[:0]
			v.dispatchProjLocked(sp, m.normBuf, m.sinkBuf, false)
			if err := v.execPhaseLocked(); err != nil {
				return 0, err
			}
			sinkBind = m.sinkBuf
			flags |= 1
		}
		hasGate := l.gateAttn.present() && l.gateAttn.rows == l.heads
		if hasGate {
			flags |= 4
		}
		var relBind *vkBuf
		relExtent := uint32(0)
		if l.relTableBuf != nil && l.relExtent > 0 && l.relTableLen >= (l.relExtent+1)*l.headDim {
			relBind = l.relTableBuf
			relExtent = uint32(l.relExtent)
			flags |= 2
		}
		// Write current K/V into the ring.
		slot := 0
		seqLen := m.pos + 1
		ringStart := 0
		if l.ringCap > 0 {
			slot = m.pos % l.ringCap
			if seqLen > l.ringCap {
				ringStart = (m.pos + 1 - l.ringCap) % l.ringCap
				seqLen = l.ringCap
			}
			if l.ringK != nil {
				if err := v.copyDevLocked(m.kBuf, 0, l.ringK, slot*l.kvDim*4, l.kvDim*4); err != nil {
					return 0, err
				}
			}
			if l.ringV != nil {
				if err := v.copyDevLocked(m.vBuf, 0, l.ringV, slot*l.kvDim*4, l.kvDim*4); err != nil {
					return 0, err
				}
			}
		}
		attnFormat := uint32(0)
		if m.cfg.KVFormat == "q4" {
			// Ring storage was written as fp32 above; keep format fp32.
			attnFormat = 0
		}
		scale := float32(1.0)
		if l.headDim > 0 {
			scale = float32(1.0 / math.Sqrt(float64(l.headDim)))
		}
		v.ops = v.ops[:0]
		v.addLoopedOpLocked(vkLoopedOpRingKVAttention, l.heads, 1,
			[8]*vkBuf{m.qBuf, l.ringK, l.ringV, sinkBind, m.attnBuf, relBind, m.gateBuf, m.attnScoresBuf},
			[16]uint32{0, uint32(l.heads), uint32(l.kvHeads), uint32(l.headDim), uint32(max(l.ringCap, 1)), uint32(seqLen),
				uint32(ringStart), attnFormat, math.Float32bits(scale), relExtent, flags,
				math.Float32bits(l.qkClip), math.Float32bits(l.relClip), math.Float32bits(l.relScale), 0, 0})
		if err := v.execPhaseLocked(); err != nil {
			return 0, err
		}
		v.ops = v.ops[:0]
		v.dispatchProjLocked(l.wo, m.attnBuf, m.updateBuf, false)
		if err := v.execPhaseLocked(); err != nil {
			return 0, err
		}
		if firstPass {
			if err := applyShortConvAttn(l, m, v, hidden); err != nil {
				return 0, err
			}
		}
		if err := v.runLoRAApplyLocked(layerIdx, []backend.MoENeedleTarget{backend.MoETargetAttnOut, backend.MoETargetAttnQ, backend.MoETargetAttnK, backend.MoETargetAttnV, backend.MoETargetAttnGate}, m.attnBuf, m.updateBuf, l.qDim, hidden); err != nil {
			return 0, err
		}
		if err := v.runControllerGateLocked(l.ctrlAttn, m.normBuf, m.xBuf, m.updateBuf, m.xBuf, hidden); err != nil {
			return 0, err
		}
		if err := injectStream(); err != nil {
			return 0, err
		}

		// --- MLP / MoE sublayer ---
		if err := attnResStage(l, layerIdx); err != nil {
			return 0, err
		}
		{
			wgt := l.mlpNorm
			if l.mlpNormLen != hidden {
				wgt = nil
			}
			if err := v.runRMSNormLocked(m.mixedBuf, wgt, hidden, m.normBuf, eps); err != nil {
				return 0, err
			}
		}
		if firstPass && l.mlpConvHist != nil {
			kern := l.convKernel
			if kern <= 0 {
				kern = l.sConvKernel
			}
			if kern > 0 {
				if err := applyShortConv(l.mlpConvHist, l.mlpSConv, m.normBuf, hidden, kern, hidden); err != nil {
					return 0, err
				}
			}
		}
		// Router scores.
		if l.routerBuf != nil && l.routerRows > 0 {
			rp := vkLoopedProj{f32: l.routerBuf, rows: l.routerRows, cols: l.routerCols}
			v.ops = v.ops[:0]
			v.dispatchProjLocked(rp, m.normBuf, m.scoresBuf, false)
			if err := v.execPhaseLocked(); err != nil {
				return 0, err
			}
		} else {
			raw, err := v.readLoopedBufLocked(m.normBuf)
			if err != nil {
				return 0, err
			}
			vals := make([]float32, m.cfg.NumExperts)
			for i := 0; i < len(vals) && 4*i+4 <= len(raw); i++ {
				vals[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
			}
			if err := v.writeLoopedHostVecLocked(m.scoresBuf, vals); err != nil {
				return 0, err
			}
		}
		mode := uint32(0)
		if strings.Contains(strings.ToLower(m.cfg.ScoringFunc), "sigmoid") {
			mode = 1
		}
		{
			var biasBind *vkBuf
			if l.routerBias != nil && l.routerBias.bytes >= 4*m.cfg.NumExperts {
				biasBind = l.routerBias
			}
			v.ops = v.ops[:0]
			v.addLoopedOpLocked(vkLoopedOpBiasedTopK, 1, 1,
				[8]*vkBuf{m.scoresBuf, biasBind, nil, nil, m.routeIDsBuf, m.routeWBuf},
				[16]uint32{0, uint32(m.cfg.NumExperts), uint32(m.cfg.TopK), boolU32(biasBind != nil), 1, mode, math.Float32bits(m.cfg.RouteScale)})
			if err := v.execPhaseLocked(); err != nil {
				return 0, err
			}
		}
		for k := 0; k < m.cfg.TopK; k++ {
			if err := v.copyDevLocked(m.normBuf, 0, m.expertBuf, k*hidden*4, hidden*4); err != nil {
				return 0, err
			}
		}
		v.ops = v.ops[:0]
		v.addLoopedOpLocked(vkLoopedOpMoEReduce, (hidden+127)/128, 1,
			[8]*vkBuf{m.expertBuf, m.routeWBuf, nil, nil, m.moeOutBuf},
			[16]uint32{0, uint32(hidden), uint32(m.cfg.TopK), 0, 0, 0, 0})
		if err := v.execPhaseLocked(); err != nil {
			return 0, err
		}
		if v.gateSoftcap > 0 {
			v.ops = v.ops[:0]
			v.addLoopedOpLocked(vkLoopedOpSoftcap, (hidden+127)/128, 1,
				[8]*vkBuf{m.moeOutBuf, nil, nil, nil, m.moeOutBuf},
				[16]uint32{0, uint32(hidden), math.Float32bits(v.gateSoftcap), 0, 0, 0})
			if err := v.execPhaseLocked(); err != nil {
				return 0, err
			}
		}
		if err := v.runLoRAApplyLocked(layerIdx, []backend.MoENeedleTarget{backend.MoETargetMLPParallel}, m.normBuf, m.moeOutBuf, hidden, hidden); err != nil {
			return 0, err
		}
		if err := v.runControllerGateLocked(l.ctrlMLP, m.normBuf, m.xBuf, m.moeOutBuf, m.xBuf, hidden); err != nil {
			return 0, err
		}
		if err := injectStream(); err != nil {
			return 0, err
		}
	}

	// Final norm and readout.
	{
		wgt := m.finalNormBuf
		if err := v.runRMSNormLocked(m.xBuf, wgt, hidden, m.normBuf, eps); err != nil {
			return 0, err
		}
	}
	var token int32
	if m.cfg.VocabRows > 0 {
		if m.outputQueryBuf != nil && m.outputCols == hidden && m.outputRows > 0 {
			rows := m.outputRows
			// Logits buffer holds VocabRows entries; clamp the projection.
			projRows := min(rows, m.cfg.VocabRows)
			op := vkLoopedProj{f32: m.outputQueryBuf, rows: projRows, cols: hidden}
			// f32_matvec indexes weights by row*cols; a clamped row count is
			// safe because only the first projRows rows are read.
			v.ops = v.ops[:0]
			v.dispatchProjLocked(op, m.normBuf, m.logitsBuf, false)
			if err := v.execPhaseLocked(); err != nil {
				return 0, err
			}
		} else if v.vocabBuf != nil && v.vocabRows > 0 && v.vocabRows <= m.cfg.VocabRows && v.hidden == hidden {
			v.ops = v.ops[:0]
			v.addLoopedOpLocked(vkLoopedOpQ4MatVec, v.vocabRows, 1,
				[8]*vkBuf{v.vocabBuf, m.normBuf, nil, nil, m.logitsBuf},
				[16]uint32{0, uint32(v.vocabRows), uint32(hidden), 0, 0, 0})
			if err := v.execPhaseLocked(); err != nil {
				return 0, err
			}
			if v.vocabRows != m.cfg.VocabRows {
				// Logits beyond the resident head stay zero in the host stage.
			}
		}
		v.ops = v.ops[:0]
		v.addLoopedOpLocked(vkLoopedOpArgmax, 1, 1,
			[8]*vkBuf{m.logitsBuf, nil, nil, nil, m.argmaxBuf},
			[16]uint32{0, uint32(m.cfg.VocabRows), 0, math.Float32bits(m.cfg.FinalSoftcap), 0, 0})
		if err := v.execPhaseLocked(); err != nil {
			return 0, err
		}
		if mp := C.vkq4_buf_mapping(m.argmaxBuf.ptr); mp != nil {
			var verr C.vkq4_error
			_ = C.vkq4_invalidate_host(v.ctx, m.argmaxBuf.ptr, &verr)
			token = int32(unsafe.Slice((*int32)(mp), 1)[0])
		}
		if computeLogits && len(logitsOut) > 0 {
			if mp := C.vkq4_buf_mapping(m.logitsBuf.ptr); mp != nil {
				var verr C.vkq4_error
				_ = C.vkq4_invalidate_host(v.ctx, m.logitsBuf.ptr, &verr)
				n := min(len(logitsOut), m.cfg.VocabRows)
				copy(logitsOut[:n], unsafe.Slice((*float32)(mp), m.logitsBuf.bytes/4)[:n])
				for i := n; i < len(logitsOut); i++ {
					logitsOut[i] = 0
				}
			}
		}
	}
	m.pos++
	return token, nil
}

func applyShortConvAttn(l *vkLoopedLayer, m *vkLoopedModel, v *RecurrentMoEResident, hidden int) error {
	if l.attnConvHist == nil || l.attnSConv == nil {
		return nil
	}
	kern := l.convKernel
	if kern <= 0 {
		kern = l.sConvKernel
	}
	if kern <= 0 {
		return nil
	}
	hist := l.attnConvHist
	vec := m.updateBuf
	if kern > 1 {
		if err := v.copyDevLocked(hist, hidden*4, hist, 0, (kern-1)*hidden*4); err != nil {
			return err
		}
	}
	if err := v.copyDevLocked(vec, 0, hist, (kern-1)*hidden*4, hidden*4); err != nil {
		return err
	}
	v.ops = v.ops[:0]
	v.addLoopedOpLocked(vkLoopedOpShortConv, (hidden+127)/128, 1,
		[8]*vkBuf{hist, l.attnSConv, nil, nil, vec},
		[16]uint32{0, uint32(hidden), uint32(kern), uint32(kern), 0, 0, 0})
	return v.execPhaseLocked()
}

func boolU32(b bool) uint32 {
	if b {
		return 1
	}
	return 0
}

// Returns train backend name.
func (v *RecurrentMoEResident) TrainBackendName() string { return "vulkan" }

// Accumulates scaled low-rank forward output.
func (v *RecurrentMoEResident) LoRAForwardBatch(x, a, b, dst []float32, batch, inDim, outDim, rank int, scale float32) error {
	if v != nil {
		v.mu.Lock()
		if !v.closed && v.ctx != nil && v.loopedPipe && rank <= vkLoopedMaxRank {
			err := v.loraForwardBatchLocked(x, a, b, dst, batch, inDim, outDim, rank, scale)
			v.mu.Unlock()
			if err == nil {
				return nil
			}
		} else {
			v.mu.Unlock()
		}
	}
	return vkLoopedLoRAForwardHost(x, a, b, dst, batch, inDim, outDim, rank, scale)
}

func (v *RecurrentMoEResident) uploadTrainF32Locked(vals []float32) (*vkBuf, error) {
	return v.uploadF32Locked(vals)
}

func (v *RecurrentMoEResident) loraForwardBatchLocked(x, a, b, dst []float32, batch, inDim, outDim, rank int, scale float32) error {
	if err := vkLoopedCheckLoRAShape(batch, inDim, outDim, rank, scale); err != nil {
		return err
	}
	if len(x) != batch*inDim || len(a) != rank*inDim || len(b) != outDim*rank || len(dst) != batch*outDim {
		return fmt.Errorf("LoRA forward length mismatch")
	}
	xb, err := v.uploadTrainF32Locked(x)
	if err != nil {
		return err
	}
	defer v.freeBufLocked(xb)
	ab, err := v.uploadTrainF32Locked(a)
	if err != nil {
		return err
	}
	defer v.freeBufLocked(ab)
	bb, err := v.uploadTrainF32Locked(b)
	if err != nil {
		return err
	}
	defer v.freeBufLocked(bb)
	out, err := v.allocHostLocked(4*len(dst), unsafe.Pointer(unsafe.SliceData(dst)))
	if err != nil {
		return err
	}
	defer v.freeBufLocked(out)
	var verr C.vkq4_error
	_ = C.vkq4_flush_host(v.ctx, out.ptr, &verr)
	if err := v.execSingleLoopedLocked(vkLoopedOpLoRAForward, outDim, batch,
		[8]*vkBuf{xb, ab, bb, nil, out},
		[16]uint32{0, uint32(batch), uint32(inDim), uint32(outDim), uint32(rank), math.Float32bits(scale)}); err != nil {
		return err
	}
	_ = C.vkq4_invalidate_host(v.ctx, out.ptr, &verr)
	copy(dst, unsafe.Slice((*float32)(C.vkq4_buf_mapping(out.ptr)), len(dst)))
	return nil
}

// Accumulates low-rank parameter and input gradients.
func (v *RecurrentMoEResident) LoRABackwardBatch(x, dy, a, b, dA, dB, dx []float32, batch, inDim, outDim, rank int, scale float32) error {
	if v != nil {
		v.mu.Lock()
		if !v.closed && v.ctx != nil && v.loopedPipe && rank <= vkLoopedMaxRank {
			err := v.loraBackwardBatchLocked(x, dy, a, b, dA, dB, dx, batch, inDim, outDim, rank, scale)
			v.mu.Unlock()
			if err == nil {
				return nil
			}
		} else {
			v.mu.Unlock()
		}
	}
	return vkLoopedLoRABackwardHost(x, dy, a, b, dA, dB, dx, batch, inDim, outDim, rank, scale)
}

func (v *RecurrentMoEResident) hostOutLocked(init []float32) (*vkBuf, []float32, error) {
	if init == nil {
		return nil, nil, nil
	}
	buf, err := v.allocHostLocked(4*len(init), unsafe.Pointer(unsafe.SliceData(init)))
	if err != nil {
		return nil, nil, err
	}
	var verr C.vkq4_error
	_ = C.vkq4_flush_host(v.ctx, buf.ptr, &verr)
	return buf, make([]float32, len(init)), nil
}

func (v *RecurrentMoEResident) loraBackwardBatchLocked(x, dy, a, b, dA, dB, dx []float32, batch, inDim, outDim, rank int, scale float32) error {
	if err := vkLoopedCheckLoRAShape(batch, inDim, outDim, rank, scale); err != nil {
		return err
	}
	if len(x) != batch*inDim || len(dy) != batch*outDim || len(a) != rank*inDim || len(b) != outDim*rank {
		return fmt.Errorf("LoRA backward length mismatch")
	}
	if dA != nil && len(dA) != rank*inDim {
		return fmt.Errorf("LoRA backward dA mismatch")
	}
	if dB != nil && len(dB) != outDim*rank {
		return fmt.Errorf("LoRA backward dB mismatch")
	}
	if dx != nil && len(dx) != batch*inDim {
		return fmt.Errorf("LoRA backward dx mismatch")
	}
	xb, err := v.uploadTrainF32Locked(x)
	if err != nil {
		return err
	}
	defer v.freeBufLocked(xb)
	dyb, err := v.uploadTrainF32Locked(dy)
	if err != nil {
		return err
	}
	defer v.freeBufLocked(dyb)
	ab, err := v.uploadTrainF32Locked(a)
	if err != nil {
		return err
	}
	defer v.freeBufLocked(ab)
	bb, err := v.uploadTrainF32Locked(b)
	if err != nil {
		return err
	}
	defer v.freeBufLocked(bb)
	dABuf, dARes, err := v.hostOutLocked(dA)
	if err != nil {
		return err
	}
	defer v.freeBufLocked(dABuf)
	dBBuf, dBRes, err := v.hostOutLocked(dB)
	if err != nil {
		return err
	}
	defer v.freeBufLocked(dBBuf)
	dxBuf, dxRes, err := v.hostOutLocked(dx)
	if err != nil {
		return err
	}
	defer v.freeBufLocked(dxBuf)
	params := [16]uint32{0, uint32(batch), uint32(inDim), uint32(outDim), uint32(rank), math.Float32bits(scale)}
	var verr C.vkq4_error
	// dB: b0=x b1=dy b2=A b4=dB, grid (out*rank,batch)
	if dBBuf != nil {
		if err := v.execSingleLoopedLocked(vkLoopedOpLoRABackwardDB, outDim*rank, batch,
			[8]*vkBuf{xb, dyb, ab, nil, dBBuf}, params); err != nil {
			return err
		}
		_ = C.vkq4_invalidate_host(v.ctx, dBBuf.ptr, &verr)
		copy(dBRes, unsafe.Slice((*float32)(C.vkq4_buf_mapping(dBBuf.ptr)), len(dBRes)))
	}
	// dA: b0=x b1=dy b2=B b4=dA, grid (rank*in,batch)
	if dABuf != nil {
		if err := v.execSingleLoopedLocked(vkLoopedOpLoRABackwardDA, rank*inDim, batch,
			[8]*vkBuf{xb, dyb, bb, nil, dABuf}, params); err != nil {
			return err
		}
		_ = C.vkq4_invalidate_host(v.ctx, dABuf.ptr, &verr)
		copy(dARes, unsafe.Slice((*float32)(C.vkq4_buf_mapping(dABuf.ptr)), len(dARes)))
	}
	// dx: b1=dy b2=A b3=B b4=dx, grid (in,batch)
	if dxBuf != nil {
		if err := v.execSingleLoopedLocked(vkLoopedOpLoRABackwardDX, inDim, batch,
			[8]*vkBuf{xb, dyb, ab, bb, dxBuf}, params); err != nil {
			return err
		}
		_ = C.vkq4_invalidate_host(v.ctx, dxBuf.ptr, &verr)
		copy(dxRes, unsafe.Slice((*float32)(C.vkq4_buf_mapping(dxBuf.ptr)), len(dxRes)))
	}
	if dA != nil {
		copy(dA, dARes)
	}
	if dB != nil {
		copy(dB, dBRes)
	}
	if dx != nil {
		copy(dx, dxRes)
	}
	return nil
}

// Applies one AdamW optimizer step.
func (v *RecurrentMoEResident) AdamWUpdate(param, grad, m, vState []float32, lr, beta1, beta2, eps, weightDecay float32, step int) error {
	if v != nil {
		v.mu.Lock()
		if !v.closed && v.ctx != nil && v.loopedPipe {
			err := v.adamWLocked(param, grad, m, vState, lr, beta1, beta2, eps, weightDecay, step)
			v.mu.Unlock()
			if err == nil {
				return nil
			}
		} else {
			v.mu.Unlock()
		}
	}
	return vkLoopedAdamWHost(param, grad, m, vState, lr, beta1, beta2, eps, weightDecay, step)
}

func (v *RecurrentMoEResident) adamWLocked(param, grad, m, vState []float32, lr, beta1, beta2, eps, weightDecay float32, step int) error {
	// Validate via a scratch-free check mirroring the host rules.
	if len(param) < 1 || len(grad) != len(param) || len(m) != len(param) || len(vState) != len(param) {
		return fmt.Errorf("AdamW length mismatch")
	}
	if step < 1 || lr < 0 || beta1 < 0 || beta1 >= 1 || beta2 < 0 || beta2 >= 1 || eps < 0 || weightDecay < 0 ||
		!vkLoopedFinite(lr) || !vkLoopedFinite(beta1) || !vkLoopedFinite(beta2) || !vkLoopedFinite(eps) || !vkLoopedFinite(weightDecay) {
		return fmt.Errorf("invalid AdamW hyperparameters")
	}
	gradBuf, err := v.uploadTrainF32Locked(grad)
	if err != nil {
		return err
	}
	defer v.freeBufLocked(gradBuf)
	paramBuf, _, err := v.hostOutLocked(param)
	if err != nil {
		return err
	}
	defer v.freeBufLocked(paramBuf)
	mBuf, _, err := v.hostOutLocked(m)
	if err != nil {
		return err
	}
	defer v.freeBufLocked(mBuf)
	vBuf, _, err := v.hostOutLocked(vState)
	if err != nil {
		return err
	}
	defer v.freeBufLocked(vBuf)
	invBc1 := float32(1.0 / (1.0 - math.Pow(float64(beta1), float64(step))))
	invBc2 := float32(1.0 / (1.0 - math.Pow(float64(beta2), float64(step))))
	if err := v.execSingleLoopedLocked(vkLoopedOpAdamW, (len(param)+127)/128, 1,
		[8]*vkBuf{paramBuf, gradBuf, mBuf, vBuf, paramBuf},
		[16]uint32{0, uint32(len(param)), math.Float32bits(lr), math.Float32bits(beta1), math.Float32bits(beta2),
			math.Float32bits(eps), math.Float32bits(weightDecay), math.Float32bits(invBc1), math.Float32bits(invBc2)}); err != nil {
		return err
	}
	var verr C.vkq4_error
	for _, hb := range []*vkBuf{paramBuf, mBuf, vBuf} {
		_ = C.vkq4_invalidate_host(v.ctx, hb.ptr, &verr)
	}
	copy(param, unsafe.Slice((*float32)(C.vkq4_buf_mapping(paramBuf.ptr)), len(param)))
	copy(m, unsafe.Slice((*float32)(C.vkq4_buf_mapping(mBuf.ptr)), len(m)))
	copy(vState, unsafe.Slice((*float32)(C.vkq4_buf_mapping(vBuf.ptr)), len(vState)))
	return nil
}

// Computes CE, KL gradients and losses.
func (v *RecurrentMoEResident) CrossEntropyKLBackward(logits, baseLogits []float32, targets []int32, mask []uint8, lambdaKL float32, dLogits []float32) (float64, float64, int, error) {
	return vkLoopedCrossEntropyKLHost(logits, baseLogits, targets, mask, lambdaKL, dLogits)
}
