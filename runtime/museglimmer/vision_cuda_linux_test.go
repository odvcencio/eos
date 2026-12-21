//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"runtime"
	"testing"
	"time"
	"unsafe"
)

func f32SliceToBF16Bytes(x []float32) []byte {
	b := make([]byte, len(x)*2)
	for i, v := range x {
		bits := math.Float32bits(v)
		// round to nearest even BF16
		bits += 0x7fff + ((bits >> 16) & 1)
		binary.LittleEndian.PutUint16(b[i*2:], uint16(bits>>16))
	}
	return b
}

func makeSyntheticMXFP8(rng *rand.Rand, rows, cols int, withBias bool) realLinear {
	data := make([]byte, rows*cols)
	scales := make([]byte, rows*(cols/32))
	for i := range scales {
		scales[i] = byte(121 + rng.Intn(4)) // 2^-6 .. 2^-3
	}
	for i := range data {
		// valid non-NaN E4M3 codes
		sign := byte(rng.Intn(2)) << 7
		code := byte(rng.Intn(0x60))
		data[i] = sign | code
	}
	var bias []float32
	if withBias {
		bias = make([]float32, rows)
		for i := range bias {
			bias[i] = (rng.Float32() - 0.5) * 0.1
		}
	}
	return realLinear{kind: "MXFP8", rows: rows, cols: cols, data: data, scales: scales, bias: bias}
}

func makeSyntheticNVFP4(rng *rand.Rand, rows, cols int, withBias bool) realLinear {
	x := make([]float32, rows*cols)
	for i := range x {
		x[i] = (rng.Float32() - 0.5) * 0.25
	}
	codes, scales, s2, err := QuantizeNVFP4CPU(x, rows, cols)
	if err != nil {
		panic(err)
	}
	var bias []float32
	if withBias {
		bias = make([]float32, rows)
		for i := range bias {
			bias[i] = (rng.Float32() - 0.5) * 0.1
		}
	}
	return realLinear{kind: "NVFP4", rows: rows, cols: cols, data: codes, scales: scales, scale2: s2, bias: bias}
}

func makeSyntheticBF16(rng *rand.Rand, rows, cols int, withBias bool) realLinear {
	x := make([]float32, rows*cols)
	for i := range x {
		x[i] = (rng.Float32() - 0.5) * 0.2
	}
	var bias []float32
	if withBias {
		bias = make([]float32, rows)
		for i := range bias {
			bias[i] = (rng.Float32() - 0.5) * 0.1
		}
	}
	return realLinear{kind: "BF16", rows: rows, cols: cols, data: f32SliceToBF16Bytes(x), bias: bias}
}

func buildSyntheticVisionTower(seed int64) *RealVisionTower {
	rng := rand.New(rand.NewSource(seed))
	const (
		H       = 128
		I       = 256
		nHeads  = 4
		patchD  = 64
		outH    = 96
		adapter = 160
		peH     = 8
		peW     = 8
		nLayers = 3
	)
	cfg := DefaultGlimmer15Config()
	cfg.VisionConfig.HiddenSize = H
	cfg.VisionConfig.IntermediateSize = I
	cfg.VisionConfig.NumAttentionHeads = nHeads
	cfg.VisionConfig.NumHiddenLayers = nLayers
	cfg.VisionConfig.MergeSize = 2
	cfg.VisionConfig.PosEmbHeight = peH
	cfg.VisionConfig.PosEmbWidth = peW
	cfg.VisionConfig.LayerNormEps = 1e-5
	cfg.TextConfig.HiddenSize = outH

	randVec := func(n int, scale, off float32) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = (rng.Float32()-0.5)*scale + off
		}
		return v
	}

	vt := &RealVisionTower{
		Config:      cfg,
		patchW:      makeSyntheticBF16(rng, H, patchD, false),
		posTable:    randVec(peH*peW*H, 0.1, 0),
		lnPreW:      randVec(H, 0.2, 1.0),
		lnPreB:      randVec(H, 0.05, 0),
		lnPostW:     randVec(H, 0.2, 1.0),
		lnPostB:     randVec(H, 0.05, 0),
		layers:      make([]realVisionLayer, nLayers),
		adapterFC1:  makeSyntheticBF16(rng, adapter, 4*H, false),
		adapterFC2:  makeSyntheticBF16(rng, adapter, adapter, false),
		projection:  makeSyntheticBF16(rng, outH, adapter, false),
		hidden:      H,
		inter:       I,
		nHeads:      nHeads,
		headDim:     H / nHeads,
		outHidden:   outH,
		layerNormEp: 1e-5,
	}
	for i := range vt.layers {
		vt.layers[i] = realVisionLayer{
			norm1W: randVec(H, 0.2, 1.0),
			norm1B: randVec(H, 0.05, 0),
			norm2W: randVec(H, 0.2, 1.0),
			norm2B: randVec(H, 0.05, 0),
			q:      makeSyntheticMXFP8(rng, H, H, true),
			k:      makeSyntheticMXFP8(rng, H, H, true),
			v:      makeSyntheticMXFP8(rng, H, H, true),
			proj:   makeSyntheticMXFP8(rng, H, H, true),
			fc1:    makeSyntheticNVFP4(rng, I, H, true),
			fc2:    makeSyntheticMXFP8(rng, H, I, true),
		}
	}
	return vt
}

func compareVisionOutputs(a, b [][]float32) (maxAbs float64, cosSim float64) {
	var dot, na, nb float64
	for i := range a {
		for j := range a[i] {
			va, vb := float64(a[i][j]), float64(b[i][j])
			d := math.Abs(va - vb)
			if d > maxAbs {
				maxAbs = d
			}
			dot += va * vb
			na += va * va
			nb += vb * vb
		}
	}
	if na > 0 && nb > 0 {
		cosSim = dot / math.Sqrt(na*nb)
	}
	return maxAbs, cosSim
}

func TestVisionCUDAKernelUnitIsolation(t *testing.T) {
	vt := buildSyntheticVisionTower(42)
	acc, err := newVisionCUDAAccel(vt, false)
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer acc.close()
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	acc.mu.Lock()
	defer acc.mu.Unlock()
	if e := cudaErr("push", acc.d.push(acc.ctx)); e != nil {
		t.Fatal(e)
	}
	var prev uintptr
	defer acc.d.pop(&prev)

	const gh, gw = 4, 4
	nP := gh * gw
	nMerged := 4
	if err := acc.ensureScratch(nP, nMerged, 2); err != nil {
		t.Fatal(err)
	}
	patches := make([]float32, nP*vt.patchW.cols)
	for i := range patches {
		patches[i] = float32(i%7-3) * 0.1
	}
	step := func(name string, err error) {
		if err != nil {
			t.Fatalf("%s launch: %v", name, err)
		}
		if e := cudaErr(name+" sync", acc.d.sync()); e != nil {
			t.Fatalf("%s: %v", name, e)
		}
	}
	step("htoD patches", cudaErr("htoD", acc.d.htoD(acc.dPatches, unsafe.Pointer(&patches[0]), uintptr(len(patches))*4)))
	step("patchW", acc.launchLinear(&acc.patchW, acc.dPatches, acc.dX, nP, false))
	H32, eps := int32(vt.hidden), vt.layerNormEp
	gh32, gw32, peH32, peW32 := int32(gh), int32(gw), int32(acc.peH), int32(acc.peW)
	step("addPos", acc.launch(acc.kAddPos, uint32(nP), 1, 1, 256, 1, 1, 0,
		unsafe.Pointer(&acc.dX), unsafe.Pointer(&acc.posDev),
		unsafe.Pointer(&gh32), unsafe.Pointer(&gw32), unsafe.Pointer(&peH32), unsafe.Pointer(&peW32), unsafe.Pointer(&H32)))
	step("lnPre", acc.launch(acc.kLN, uint32(nP), 1, 1, 256, 1, 1, 0,
		unsafe.Pointer(&acc.dX), unsafe.Pointer(&acc.lnPreW), unsafe.Pointer(&acc.lnPreB), unsafe.Pointer(&acc.dX),
		unsafe.Pointer(&H32), unsafe.Pointer(&eps)))
	ly := acc.layers[0]
	step("ln1", acc.launch(acc.kLN, uint32(nP), 1, 1, 256, 1, 1, 0,
		unsafe.Pointer(&acc.dX), unsafe.Pointer(&ly.norm1W), unsafe.Pointer(&ly.norm1B), unsafe.Pointer(&acc.dNorm),
		unsafe.Pointer(&H32), unsafe.Pointer(&eps)))
	step("q", acc.launchLinear(&ly.q, acc.dNorm, acc.dQ, nP, false))
	step("k", acc.launchLinear(&ly.k, acc.dNorm, acc.dK, nP, false))
	step("v", acc.launchLinear(&ly.v, acc.dNorm, acc.dV, nP, false))
	nP32, nH32, hd32 := int32(nP), int32(vt.nHeads), int32(vt.headDim)
	sc := float32(1.0 / math.Sqrt(float64(vt.headDim)))
	bc32 := int32(32)
	smem := uint32((2*32 + 8) * vt.headDim * 4)
	step("mha", acc.launch(acc.kMHA, uint32((nP+3)/4), uint32(vt.nHeads), 1, 128, 1, 1, smem,
		unsafe.Pointer(&acc.dQ), unsafe.Pointer(&acc.dK), unsafe.Pointer(&acc.dV), unsafe.Pointer(&acc.dAttn),
		unsafe.Pointer(&nP32), unsafe.Pointer(&nH32), unsafe.Pointer(&hd32), unsafe.Pointer(&sc), unsafe.Pointer(&bc32)))
	step("proj", acc.launchLinear(&ly.proj, acc.dAttn, acc.dProj, nP, false))
	nPH := int32(nP * vt.hidden)
	step("add1", acc.launch(acc.kAdd, uint32((int(nPH)+255)/256), 1, 1, 256, 1, 1, 0,
		unsafe.Pointer(&acc.dX), unsafe.Pointer(&acc.dProj), unsafe.Pointer(&nPH)))
	step("fc1", acc.launchLinear(&ly.fc1, acc.dNorm, acc.dMLPMid, nP, true))
	step("fc2", acc.launchLinear(&ly.fc2, acc.dMLPMid, acc.dProj, nP, false))
	ms32 := int32(2)
	step("merge", acc.launch(acc.kMerge, uint32(nMerged), 1, 1, 256, 1, 1, 0,
		unsafe.Pointer(&acc.dX), unsafe.Pointer(&acc.dMerged),
		unsafe.Pointer(&gh32), unsafe.Pointer(&gw32), unsafe.Pointer(&ms32), unsafe.Pointer(&H32)))
	step("adapter1", acc.launchLinear(&acc.adapterFC1, acc.dMerged, acc.dA1, nMerged, true))
	step("adapter2", acc.launchLinear(&acc.adapterFC2, acc.dA1, acc.dA2, nMerged, true))
	step("projection", acc.launchLinear(&acc.projection, acc.dA2, acc.dOut, nMerged, false))
}

func TestVisionCUDASyntheticParity(t *testing.T) {
	vt := buildSyntheticVisionTower(42)
	rng := rand.New(rand.NewSource(99))
	const gh, gw = 4, 4
	patches := make([]float32, gh*gw*vt.patchW.cols)
	for i := range patches {
		patches[i] = rng.Float32()*2 - 1
	}
	want, err := vt.EncodeImageCPU(patches, gh, gw)
	if err != nil {
		t.Fatalf("EncodeImageCPU: %v", err)
	}

	for _, stream := range []bool{false, true} {
		name := "resident"
		if stream {
			name = "streaming"
		}
		t.Run(name, func(t *testing.T) {
			acc, err := newVisionCUDAAccel(vt, stream)
			if err != nil {
				t.Skipf("CUDA unavailable: %v", err)
			}
			defer acc.close()
			got, err := acc.encodeImage(patches, gh, gw)
			if err != nil {
				t.Fatalf("encodeImage(%s): %v", name, err)
			}
			maxAbs, cos := compareVisionOutputs(want, got)
			t.Logf("%s synthetic parity: max_abs=%.6g cos=%.8f vram=%.2f MiB", name, maxAbs, cos, float64(acc.vramBytes)/(1024*1024))
			if maxAbs > 1e-3 || cos < 0.99999 {
				t.Fatalf("%s parity failed: max_abs=%g cos=%g", name, maxAbs, cos)
			}
		})
	}
}

func loadOrComputeVisionRef(t *testing.T, vt *RealVisionTower, patches []float32, gh, gw int) ([][]float32, time.Duration) {
	t.Helper()
	if refPath := os.Getenv("EOS_VISION_REF_FILE"); refPath != "" {
		if b, err := os.ReadFile(refPath); err == nil && len(b) >= 16 {
			rows := int(binary.LittleEndian.Uint32(b[0:4]))
			cols := int(binary.LittleEndian.Uint32(b[4:8]))
			cpuNS := int64(binary.LittleEndian.Uint64(b[8:16]))
			if len(b) == 16+rows*cols*4 {
				flat := make([]float32, rows*cols)
				for i := range flat {
					flat[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[16+i*4:]))
				}
				out := make([][]float32, rows)
				for i := 0; i < rows; i++ {
					out[i] = flat[i*cols : (i+1)*cols]
				}
				return out, time.Duration(cpuNS)
			}
		}
	}
	t0 := time.Now()
	want, err := vt.EncodeImageCPU(patches, gh, gw)
	if err != nil {
		t.Fatalf("EncodeImageCPU: %v", err)
	}
	return want, time.Since(t0)
}

func saveVisionRef(path string, out [][]float32, dur time.Duration) error {
	rows := len(out)
	cols := len(out[0])
	buf := make([]byte, 16+rows*cols*4)
	binary.LittleEndian.PutUint32(buf[0:4], uint32(rows))
	binary.LittleEndian.PutUint32(buf[4:8], uint32(cols))
	binary.LittleEndian.PutUint64(buf[8:16], uint64(dur.Nanoseconds()))
	off := 16
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			binary.LittleEndian.PutUint32(buf[off:], math.Float32bits(out[i][j]))
			off += 4
		}
	}
	return os.WriteFile(path, buf, 0o600)
}

func TestVisionCPURealShard5Dump(t *testing.T) {
	refPath := os.Getenv("EOS_VISION_REF_FILE")
	if refPath == "" || os.Getenv("EOS_VISION_WRITE_REF") != "1" {
		t.Skip("set EOS_VISION_REF_FILE and EOS_VISION_WRITE_REF=1 to generate reference")
	}
	const modelDir = "/home/draco/work/eos/datasets/muse-glimmer-1.5-30b-nvfp4"
	if _, err := os.Stat(modelDir + "/model-00005-of-00005.safetensors"); err != nil {
		t.Skip("real checkpoint shard 5 not present")
	}
	t.Setenv("EOS_VISION_NO_GPU", "1")
	vt, err := LoadVisionTowerFromDir(modelDir)
	if err != nil {
		t.Fatalf("LoadVisionTowerFromDir: %v", err)
	}
	rng := rand.New(rand.NewSource(7))
	const gh, gw = 16, 16
	patches := make([]float32, gh*gw*vt.patchW.cols)
	for i := range patches {
		patches[i] = rng.Float32()*2 - 1
	}
	t0 := time.Now()
	want, err := vt.EncodeImageCPU(patches, gh, gw)
	if err != nil {
		t.Fatalf("EncodeImageCPU: %v", err)
	}
	cpuDur := time.Since(t0)
	if err := saveVisionRef(refPath, want, cpuDur); err != nil {
		t.Fatalf("saveVisionRef: %v", err)
	}
	t.Logf("CPU 50-layer 224x224 saved to %s: %v (%d x %d)", refPath, cpuDur, len(want), len(want[0]))
}

func TestVisionCUDARealShard5(t *testing.T) {
	const modelDir = "/home/draco/work/eos/datasets/muse-glimmer-1.5-30b-nvfp4"
	if _, err := os.Stat(modelDir + "/model-00005-of-00005.safetensors"); err != nil {
		t.Skip("real checkpoint shard 5 not present")
	}
	t.Setenv("EOS_VISION_NO_GPU", "1")
	vt, err := LoadVisionTowerFromDir(modelDir)
	if err != nil {
		t.Fatalf("LoadVisionTowerFromDir: %v", err)
	}
	rng := rand.New(rand.NewSource(7))
	const gh, gw = 16, 16 // 224x224 -> 256 patches -> 64 merged tokens x 6656
	patches := make([]float32, gh*gw*vt.patchW.cols)
	for i := range patches {
		patches[i] = rng.Float32()*2 - 1
	}

	want, cpuDur := loadOrComputeVisionRef(t, vt, patches, gh, gw)
	t.Logf("CPU 50-layer 224x224: %v (%d x %d)", cpuDur, len(want), len(want[0]))

	for _, stream := range []bool{false, true} {
		mode := "resident"
		if stream {
			mode = "streaming"
		}
		acc, err := newVisionCUDAAccel(vt, stream)
		if err != nil {
			t.Skipf("CUDA unavailable: %v", err)
		}
		// Warmup
		if _, err := acc.encodeImage(patches, gh, gw); err != nil {
			acc.close()
			t.Fatalf("warmup %s: %v", mode, err)
		}
		t1 := time.Now()
		got, err := acc.encodeImage(patches, gh, gw)
		gpuDur := time.Since(t1)
		vramMiB := float64(acc.vramBytes) / (1024 * 1024)
		acc.close()
		if err != nil {
			t.Fatalf("encodeImage %s: %v", mode, err)
		}
		maxAbs, cos := compareVisionOutputs(want, got)
		t.Logf("CUDA(%s) 50-layer 224x224: %v (speedup %.1fx vs CPU) max_abs=%.6g cos=%.8f vram=%.2f MiB",
			mode, gpuDur, float64(cpuDur)/float64(gpuDur), maxAbs, cos, vramMiB)
		if maxAbs > 1e-2 || cos < 0.9999 {
			t.Fatalf("CUDA(%s) parity failed: max_abs=%g cos=%g", mode, maxAbs, cos)
		}
	}
}
