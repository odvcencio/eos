//go:build darwin && cgo

package museglimmer

import (
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"testing"
	"time"
)

func metalF32ToBF16(x []float32) []byte {
	b := make([]byte, len(x)*2)
	for i, v := range x {
		bits := math.Float32bits(v)
		bits += 0x7fff + ((bits >> 16) & 1)
		binary.LittleEndian.PutUint16(b[i*2:], uint16(bits>>16))
	}
	return b
}

func metalSynthMXFP8(rng *rand.Rand, rows, cols int, withBias bool) realLinear {
	data := make([]byte, rows*cols)
	scales := make([]byte, rows*(cols/32))
	for i := range scales {
		scales[i] = byte(121 + rng.Intn(4))
	}
	for i := range data {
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

func metalSynthNVFP4(rng *rand.Rand, rows, cols int, withBias bool) realLinear {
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

func metalSynthBF16(rng *rand.Rand, rows, cols int, withBias bool) realLinear {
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
	return realLinear{kind: "BF16", rows: rows, cols: cols, data: metalF32ToBF16(x), bias: bias}
}

func metalBuildSyntheticVision(seed int64) *RealVisionTower {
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
		patchW:      metalSynthBF16(rng, H, patchD, false),
		posTable:    randVec(peH*peW*H, 0.1, 0),
		lnPreW:      randVec(H, 0.2, 1.0),
		lnPreB:      randVec(H, 0.05, 0),
		lnPostW:     randVec(H, 0.2, 1.0),
		lnPostB:     randVec(H, 0.05, 0),
		layers:      make([]realVisionLayer, nLayers),
		adapterFC1:  metalSynthBF16(rng, adapter, 4*H, false),
		adapterFC2:  metalSynthBF16(rng, adapter, adapter, false),
		projection:  metalSynthBF16(rng, outH, adapter, false),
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
			q:      metalSynthMXFP8(rng, H, H, true),
			k:      metalSynthMXFP8(rng, H, H, true),
			v:      metalSynthMXFP8(rng, H, H, true),
			proj:   metalSynthMXFP8(rng, H, H, true),
			fc1:    metalSynthNVFP4(rng, I, H, true),
			fc2:    metalSynthMXFP8(rng, H, I, true),
		}
	}
	return vt
}

func metalCompareVision(a, b [][]float32) (maxAbs, cosSim float64) {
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

func TestVisionMetalSyntheticParity(t *testing.T) {
	vt := metalBuildSyntheticVision(42)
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

	for _, tc := range []struct {
		name string
		mode int
		tol  float64
	}{
		{"fp32_tiled", 0, 1e-3},
		{"mma_f32", 2, 1e-3},
		{"mma_half_diag", 1, 0.1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			acc, err := newVisionMetalAccel(vt, tc.mode)
			if err != nil {
				t.Skipf("Metal unavailable: %v", err)
			}
			defer acc.close()
			got, err := acc.encodeImage(patches, gh, gw)
			if err != nil {
				t.Fatalf("encodeImage(%s): %v", tc.name, err)
			}
			maxAbs, cos := metalCompareVision(want, got)
			t.Logf("Metal(%s) synthetic parity: max_abs=%.6g cos=%.8f unified=%.2f MiB",
				tc.name, maxAbs, cos, float64(acc.metalBytes())/(1024*1024))
			if maxAbs > tc.tol || cos < 0.999 {
				t.Fatalf("Metal(%s) parity failed: max_abs=%g cos=%g", tc.name, maxAbs, cos)
			}
		})
	}
}

func metalLoadOrComputeRef(t *testing.T, vt *RealVisionTower, patches []float32, gh, gw int) ([][]float32, time.Duration) {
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

func TestVisionMetalRealShard5(t *testing.T) {
	modelDir := "/Users/oscar/eos-glimmer-model"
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

	want, cpuDur := metalLoadOrComputeRef(t, vt, patches, gh, gw)
	t.Logf("CPU 50-layer 224x224: %v (%d x %d)", cpuDur, len(want), len(want[0]))

	for _, tc := range []struct {
		name string
		mode int
	}{
		{"mma_f32", 2},
		{"mma_half", 1},
		{"fp32_tiled", 0},
	} {
		acc, err := newVisionMetalAccel(vt, tc.mode)
		if err != nil {
			t.Skipf("Metal unavailable: %v", err)
		}
		// Warmup
		if _, err := acc.encodeImage(patches, gh, gw); err != nil {
			acc.close()
			t.Fatalf("warmup %s: %v", tc.name, err)
		}
		t1 := time.Now()
		got, err := acc.encodeImage(patches, gh, gw)
		gpuDur := time.Since(t1)
		memMiB := float64(acc.metalBytes()) / (1024 * 1024)
		acc.close()
		if err != nil {
			t.Fatalf("encodeImage %s: %v", tc.name, err)
		}
		maxAbs, cos := metalCompareVision(want, got)
		t.Logf("Metal(%s) 50-layer 224x224: %v (speedup %.1fx vs CPU) max_abs=%.6g cos=%.8f unified=%.2f MiB",
			tc.name, gpuDur, float64(cpuDur)/float64(gpuDur), maxAbs, cos, memMiB)
		if tc.mode != 1 && (maxAbs > 1e-2 || cos < 0.9999) {
			t.Errorf("Metal(%s) parity outside target: max_abs=%g cos=%g", tc.name, maxAbs, cos)
		}
	}
}
