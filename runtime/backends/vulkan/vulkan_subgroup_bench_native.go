//go:build (linux || windows) && cgo

package vulkan

/*
#include "recurrent_moe_vk.h"
#include "matmul.h"
*/
import "C"

import (
	"fmt"
	"math"
	"math/rand"
	"time"
	"unsafe"
)

type subgroupBenchResult struct {
	Name    string
	BaseDur time.Duration
	SubDur  time.Duration
	MaxDiff float64
}

func runSubgroupBenchSuite(nedoBaseSPV []byte) (device string, sgSize uint32, hasArith bool, results []subgroupBenchResult, err error) {
	linW, err := decodeSPIRVWords(recurrentMoELinearSPIRV)
	if err != nil {
		return "", 0, false, nil, err
	}
	linSubW, err := decodeSPIRVWords(recurrentMoELinearSubgroupSPIRV)
	if err != nil {
		return "", 0, false, nil, err
	}
	moeW, err := decodeSPIRVWords(recurrentMoEMoETQ3SPIRV)
	if err != nil {
		return "", 0, false, nil, err
	}
	moeSubW, err := decodeSPIRVWords(recurrentMoEMoETQ3SubgroupSPIRV)
	if err != nil {
		return "", 0, false, nil, err
	}
	stvW, err := decodeSPIRVWords(recurrentMoEStateVocabSPIRV)
	if err != nil {
		return "", 0, false, nil, err
	}
	loopW, err := decodeSPIRVWords(loopedMoESPIRV)
	if err != nil {
		return "", 0, false, nil, err
	}
	loopSubW, err := decodeSPIRVWords(loopedMoESubgroupSPIRV)
	if err != nil {
		return "", 0, false, nil, err
	}
	nedoBaseW, err := decodeSPIRVWords(nedoBaseSPV)
	if err != nil {
		return "", 0, false, nil, err
	}
	nedoSubW, err := decodeSPIRVWords(nedoVulkanSubgroupSPIRV)
	if err != nil {
		return "", 0, false, nil, err
	}

	var ctx *C.vkq4_ctx
	var info C.vkq4_info
	var verr C.vkq4_error
	if C.vkq4_open(
		(*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(linW))), C.size_t(len(recurrentMoELinearSPIRV)),
		(*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(moeW))), C.size_t(len(recurrentMoEMoETQ3SPIRV)),
		(*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(stvW))), C.size_t(len(recurrentMoEStateVocabSPIRV)),
		&ctx, &info, &verr) != 0 {
		return "", 0, false, nil, vkq4Err(&verr)
	}
	defer C.vkq4_close(ctx)

	device = C.GoString(&info.device_name[0])
	sgSize = uint32(info.subgroup_size)
	hasArith = info.has_subgroup_arith != 0
	if !hasArith || sgSize != 32 {
		return device, sgSize, hasArith, nil, nil
	}

	benchPair := func(name string, baseSPV, subSPV []uint32, op C.vkq4_op, outBuf *C.vkq4_buf, outLen, iters int) (subgroupBenchResult, error) {
		run := func(spv []uint32) ([]float32, time.Duration, error) {
			if C.vkq4_load_pipe(ctx, C.VKQ4_PIPE_LOOPED_MOE, (*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(spv))), C.size_t(len(spv)*4), &verr) != 0 {
				return nil, 0, vkq4Err(&verr)
			}
			op.pipe = C.VKQ4_PIPE_LOOPED_MOE
			if C.vkq4_exec_ops(ctx, &op, 1, &verr) != 0 {
				return nil, 0, vkq4Err(&verr)
			}
			_ = C.vkq4_invalidate_host(ctx, outBuf, &verr)
			got := make([]float32, outLen)
			copy(got, unsafe.Slice((*float32)(C.vkq4_buf_mapping(outBuf)), outLen))

			var bar C.vkq4_op
			bar.pipe = -1
			ops1 := []C.vkq4_op{op}
			opsN := make([]C.vkq4_op, 0, (iters+1)*2)
			for i := range iters + 1 {
				opsN = append(opsN, op)
				if i < iters {
					opsN = append(opsN, bar)
				}
			}
			// Extra warmup so first submit clock/cache state doesn't skew d1.
			if C.vkq4_exec_ops(ctx, unsafe.SliceData(ops1), 1, &verr) != 0 {
				return nil, 0, vkq4Err(&verr)
			}
			t1 := time.Now()
			if C.vkq4_exec_ops(ctx, unsafe.SliceData(ops1), 1, &verr) != 0 {
				return nil, 0, vkq4Err(&verr)
			}
			d1 := time.Since(t1)
			tN := time.Now()
			if C.vkq4_exec_ops(ctx, unsafe.SliceData(opsN), C.size_t(len(opsN)), &verr) != 0 {
				return nil, 0, vkq4Err(&verr)
			}
			dN := time.Since(tN)
			per := (dN - d1) / time.Duration(iters)
			if per <= 0 {
				per = dN / time.Duration(iters+1)
			}
			return got, per, nil
		}
		bOut, bDur, err := run(baseSPV)
		if err != nil {
			return subgroupBenchResult{}, fmt.Errorf("%s base: %w", name, err)
		}
		sOut, sDur, err := run(subSPV)
		if err != nil {
			return subgroupBenchResult{}, fmt.Errorf("%s subgroup: %w", name, err)
		}
		var maxDiff float64
		for i := range bOut {
			d := math.Abs(float64(sOut[i] - bOut[i]))
			if d > maxDiff {
				maxDiff = d
			}
		}
		return subgroupBenchResult{Name: name, BaseDur: bDur, SubDur: sDur, MaxDiff: maxDiff}, nil
	}

	allocDev := func(b []byte) (*C.vkq4_buf, error) {
		var buf *C.vkq4_buf
		if C.vkq4_alloc_device(ctx, C.size_t(len(b)), unsafe.Pointer(unsafe.SliceData(b)), 1, &buf, &verr) != 0 {
			return nil, vkq4Err(&verr)
		}
		return buf, nil
	}
	allocHostF32 := func(n int) (*C.vkq4_buf, error) {
		var buf *C.vkq4_buf
		if C.vkq4_alloc_host(ctx, C.size_t(n)*4, nil, &buf, &verr) != 0 {
			return nil, vkq4Err(&verr)
		}
		return buf, nil
	}
	f32Bytes := func(s []float32) []byte {
		out := make([]byte, len(s)*4)
		copy(out, unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(s))), len(out)))
		return out
	}

	rng := rand.New(rand.NewSource(99))

	// 1. recurrent_moe_linear op=5 (q4_matvec, 1024x2048, B=1)
	{
		rows, cols := 1024, 2048
		wordsPerRow := cols / 8
		groupsPerRow := cols / 64
		w := make([]byte, (rows*wordsPerRow+rows*groupsPerRow)*4)
		for i := 0; i < rows*wordsPerRow*4; i++ {
			w[i] = byte(rng.Intn(256))
		}
		for i := range rows * groupsPerRow {
			off := (rows*wordsPerRow + i) * 4
			bits := math.Float32bits(rng.Float32()*0.05 + 0.005)
			w[off], w[off+1], w[off+2], w[off+3] = byte(bits), byte(bits>>8), byte(bits>>16), byte(bits>>24)
		}
		x := make([]float32, cols)
		for i := range x {
			x[i] = (rng.Float32()*2 - 1) * 0.5
		}
		bW, err := allocDev(w)
		if err != nil {
			return device, sgSize, hasArith, nil, err
		}
		defer C.vkq4_free_buf(ctx, bW)
		bX, err := allocDev(f32Bytes(x))
		if err != nil {
			return device, sgSize, hasArith, nil, err
		}
		defer C.vkq4_free_buf(ctx, bX)
		bOut, err := allocHostF32(rows)
		if err != nil {
			return device, sgSize, hasArith, nil, err
		}
		defer C.vkq4_free_buf(ctx, bOut)
		var op C.vkq4_op
		op.gx, op.gy, op.gz = C.uint32_t((rows+3)/4), 1, 1
		op.bufs[0], op.bufs[1], op.bufs[4] = bW, bX, bOut
		op.params[0], op.params[1], op.params[2], op.params[3] = 5, C.uint32_t(rows), C.uint32_t(cols), 1
		r, err := benchPair("recurrent_moe_linear op=5 (1024x2048)", linW, linSubW, op, bOut, rows, 80)
		if err != nil {
			return device, sgSize, hasArith, nil, err
		}
		results = append(results, r)
	}

	// 2. recurrent_moe_moe_tq3 op=3 (route_select, B=8, E=256, K=8)
	{
		batch, experts, topK := 8, 256, 8
		scores := make([]float32, batch*experts)
		for i := range scores {
			scores[i] = (rng.Float32()*2 - 1) * 4.0
		}
		bScores, err := allocDev(f32Bytes(scores))
		if err != nil {
			return device, sgSize, hasArith, nil, err
		}
		defer C.vkq4_free_buf(ctx, bScores)
		bIDs, err := allocHostF32(batch * topK)
		if err != nil {
			return device, sgSize, hasArith, nil, err
		}
		defer C.vkq4_free_buf(ctx, bIDs)
		bWts, err := allocHostF32(batch * topK)
		if err != nil {
			return device, sgSize, hasArith, nil, err
		}
		defer C.vkq4_free_buf(ctx, bWts)
		var op C.vkq4_op
		op.gx, op.gy, op.gz = C.uint32_t(batch), 1, 1
		op.bufs[0], op.bufs[4], op.bufs[5] = bScores, bIDs, bWts
		op.params[0], op.params[1], op.params[2], op.params[3] = 3, C.uint32_t(experts), C.uint32_t(topK), 1
		r, err := benchPair("recurrent_moe_moe_tq3 op=3 (B=8, E=256, K=8)", moeW, moeSubW, op, bWts, batch*topK, 80)
		if err != nil {
			return device, sgSize, hasArith, nil, err
		}
		results = append(results, r)
	}

	// 3. looped_moe op=3 (f32_matvec, 512x1024)
	{
		rows, cols := 512, 1024
		w := make([]float32, rows*cols)
		x := make([]float32, cols)
		for i := range w {
			w[i] = (rng.Float32()*2 - 1) * 0.25
		}
		for i := range x {
			x[i] = (rng.Float32()*2 - 1) * 0.5
		}
		bW, err := allocDev(f32Bytes(w))
		if err != nil {
			return device, sgSize, hasArith, nil, err
		}
		defer C.vkq4_free_buf(ctx, bW)
		bX, err := allocDev(f32Bytes(x))
		if err != nil {
			return device, sgSize, hasArith, nil, err
		}
		defer C.vkq4_free_buf(ctx, bX)
		bOut, err := allocHostF32(rows)
		if err != nil {
			return device, sgSize, hasArith, nil, err
		}
		defer C.vkq4_free_buf(ctx, bOut)
		var op C.vkq4_op
		op.gx, op.gy, op.gz = C.uint32_t(rows), 1, 1
		op.bufs[0], op.bufs[1], op.bufs[4] = bW, bX, bOut
		op.params[0], op.params[1], op.params[2] = 3, C.uint32_t(rows), C.uint32_t(cols)
		r, err := benchPair("looped_moe op=3 (512x1024)", loopW, loopSubW, op, bOut, rows, 80)
		if err != nil {
			return device, sgSize, hasArith, nil, err
		}
		results = append(results, r)
	}

	// 4. nedo_infer op=0 (CSR aggregation, 256 rows x 64 nnz/row)
	{
		rows, deg := 256, 64
		nnz := rows * deg
		rowOff := make([]uint32, rows+1)
		colIdx := make([]uint32, nnz)
		vals := make([]float32, nnz)
		vec := make([]float32, rows)
		for r := range rows {
			rowOff[r+1] = uint32((r + 1) * deg)
			vec[r] = rng.Float32()*2 - 1
			for j := range deg {
				colIdx[r*deg+j] = uint32(rng.Intn(rows))
				vals[r*deg+j] = rng.Float32() * 0.1
			}
		}
		bR, err := allocDev(unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(rowOff))), len(rowOff)*4))
		if err != nil {
			return device, sgSize, hasArith, nil, err
		}
		defer C.vkq4_free_buf(ctx, bR)
		bC, err := allocDev(unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(colIdx))), len(colIdx)*4))
		if err != nil {
			return device, sgSize, hasArith, nil, err
		}
		defer C.vkq4_free_buf(ctx, bC)
		bV, err := allocDev(f32Bytes(vals))
		if err != nil {
			return device, sgSize, hasArith, nil, err
		}
		defer C.vkq4_free_buf(ctx, bV)
		bVec, err := allocDev(f32Bytes(vec))
		if err != nil {
			return device, sgSize, hasArith, nil, err
		}
		defer C.vkq4_free_buf(ctx, bVec)
		bOut, err := allocHostF32(rows)
		if err != nil {
			return device, sgSize, hasArith, nil, err
		}
		defer C.vkq4_free_buf(ctx, bOut)
		var op C.vkq4_op
		op.gx, op.gy, op.gz = C.uint32_t(rows), 1, 1
		op.bufs[0], op.bufs[1], op.bufs[2], op.bufs[3], op.bufs[4] = bR, bC, bV, bVec, bOut
		op.params[0], op.params[1], op.params[2] = 0, 1, 0
		r, err := benchPair("nedo_infer op=0 CSR (256x64)", nedoBaseW, nedoSubW, op, bOut, rows, 80)
		if err != nil {
			return device, sgSize, hasArith, nil, err
		}
		results = append(results, r)
	}

	// 5. decoder op=1 (f32 matvec, 512x1024)
	{
		var dev *C.vkmm_device
		var lim C.vkmm_limits
		var merr C.vkmm_error
		if C.vkmm_open((*C.uint32_t)(&matmulSPIRV[0]), C.size_t(len(matmulSPIRV)*4), &dev, &lim, &merr) != 0 || dev == nil {
			return device, sgSize, hasArith, nil, vkError(&merr)
		}
		defer C.vkmm_close(dev)
		rows, cols := 512, 1024
		w := make([]float32, rows*cols)
		s := make([]float32, cols+rows)
		for i := range w {
			w[i] = (rng.Float32()*2 - 1) * 0.25
		}
		for i := range cols {
			s[i] = (rng.Float32()*2 - 1) * 0.5
		}
		var bW, bS, bKV *C.vkmm_buffer
		if C.vkmm_alloc_device(dev, C.size_t(len(w))*4, unsafe.Pointer(unsafe.SliceData(w)), &bW, &merr) != 0 ||
			C.vkmm_alloc_device(dev, C.size_t(len(s))*4, unsafe.Pointer(unsafe.SliceData(s)), &bS, &merr) != 0 ||
			C.vkmm_alloc_device(dev, 64, nil, &bKV, &merr) != 0 {
			return device, sgSize, hasArith, nil, vkError(&merr)
		}
		defer C.vkmm_free(dev, bW)
		defer C.vkmm_free(dev, bS)
		defer C.vkmm_free(dev, bKV)
		grp := C.vkmm_decoder_group{weights: bW, scratch: bS, kv: bKV}
		var step C.eos_decoder_dispatch
		step.x, step.y = C.uint32_t(rows), 1
		step.params = C.eos_decoder_params{
			op: 1, src: 0, dst: C.uint32_t(cols), width: C.uint32_t(cols),
			a: C.uint32_t(rows), b: C.uint32_t(rows),
		}
		runDec := func(spv []byte) ([]float32, time.Duration, error) {
			words, err := decodeSPIRVWords(spv)
			if err != nil {
				return nil, 0, err
			}
			if C.vkmm_enable_decoder(dev, (*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(words))), C.size_t(len(spv)), &merr) != 0 {
				return nil, 0, vkError(&merr)
			}
			out := make([]float32, rows)
			if C.vkmm_run_decoder(dev, &grp, 1, &step, 1, C.size_t(cols)*4, C.size_t(rows)*4, (*C.float)(unsafe.Pointer(unsafe.SliceData(out))), &merr) != 0 {
				return nil, 0, vkError(&merr)
			}
			const iters = 80
			stepsN := make([]C.eos_decoder_dispatch, iters+1)
			for i := range stepsN {
				stepsN[i] = step
			}
			// Warmup submit before timing d1
			if C.vkmm_run_decoder(dev, &grp, 1, &step, 1, 0, 0, nil, &merr) != 0 {
				return nil, 0, vkError(&merr)
			}
			t1 := time.Now()
			if C.vkmm_run_decoder(dev, &grp, 1, &step, 1, 0, 0, nil, &merr) != 0 {
				return nil, 0, vkError(&merr)
			}
			d1 := time.Since(t1)
			tN := time.Now()
			if C.vkmm_run_decoder(dev, &grp, 1, unsafe.SliceData(stepsN), C.size_t(len(stepsN)), 0, 0, nil, &merr) != 0 {
				return nil, 0, vkError(&merr)
			}
			dN := time.Since(tN)
			per := (dN - d1) / iters
			if per <= 0 {
				per = dN / (iters + 1)
			}
			return out, per, nil
		}
		bOut, bDur, err := runDec(decoderSPIRV)
		if err != nil {
			return device, sgSize, hasArith, nil, err
		}
		sOut, sDur, err := runDec(decoderSubgroupSPIRV)
		if err != nil {
			return device, sgSize, hasArith, nil, err
		}
		var maxDiff float64
		for i := range bOut {
			d := math.Abs(float64(sOut[i] - bOut[i]))
			if d > maxDiff {
				maxDiff = d
			}
		}
		results = append(results, subgroupBenchResult{
			Name: "decoder op=1 (512x1024)", BaseDur: bDur, SubDur: sDur, MaxDiff: maxDiff,
		})
	}

	return device, sgSize, hasArith, results, nil
}
