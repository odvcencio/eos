package museglimmer

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sync"
)

// realLinear holds a compact host-RAM linear layer in one of three native checkpoint encodings:
// "BF16" (row-major uint16 LE), "MXFP8" (F8_E4M3 + UE8M0 block-32), or "NVFP4" (E2M1 + UE4M3 + scale2).
type realLinear struct {
	kind   string // "BF16", "MXFP8", "NVFP4"
	rows   int
	cols   int
	data   []byte
	scales []byte
	scale2 float32
	bias   []float32
}

func readRealLinear(store *SafetensorsStore, prefix string, withBias bool) (realLinear, error) {
	wRaw, wInfo, err := store.ReadRaw(prefix + ".weight")
	if err != nil {
		return realLinear{}, err
	}
	if len(wInfo.Shape) != 2 {
		return realLinear{}, fmt.Errorf("%s.weight must be 2D, got %v", prefix, wInfo.Shape)
	}
	rows, cols := wInfo.Shape[0], wInfo.Shape[1]
	rl := realLinear{rows: rows, cols: cols, data: wRaw}
	switch wInfo.DType {
	case "BF16":
		rl.kind = "BF16"
	case "F8_E4M3":
		rl.kind = "MXFP8"
		sc, sInfo, serr := store.ReadRaw(prefix + ".weight_scale_inv")
		if serr != nil {
			return realLinear{}, serr
		}
		if sInfo.DType != "U8" && sInfo.DType != "F8_E8M0" && sInfo.DType != "F32" {
			return realLinear{}, fmt.Errorf("%s.weight_scale_inv unsupported dtype %s", prefix, sInfo.DType)
		}
		rl.scales = sc
	case "U8":
		rl.kind = "NVFP4"
		rl.cols = cols * 2
		sc, _, serr := store.ReadRaw(prefix + ".weight_scale")
		if serr != nil {
			return realLinear{}, serr
		}
		s2, _, s2err := store.ReadFloat32(prefix + ".weight_scale_2")
		if s2err != nil || len(s2) != 1 {
			return realLinear{}, fmt.Errorf("%s.weight_scale_2 missing or non-scalar", prefix)
		}
		rl.scales = sc
		rl.scale2 = s2[0]
	default:
		return realLinear{}, fmt.Errorf("%s.weight unsupported dtype %s", prefix, wInfo.DType)
	}
	if withBias && store.Has(prefix+".bias") {
		b, _, berr := store.ReadFloat32(prefix + ".bias")
		if berr != nil {
			return realLinear{}, berr
		}
		rl.bias = b
	}
	return rl, nil
}

func decodeUE8M0(b byte) float32 {
	if b == 0xff {
		return 0
	}
	return math.Float32frombits(uint32(b) << 23)
}

// toFloat32 dequantizes a BF16, MXFP8, or NVFP4 linear weight into row-major FP32 [rows, cols].
func (l *realLinear) toFloat32() ([]float32, error) {
	if l.rows <= 0 || l.cols <= 0 || len(l.data) == 0 {
		return nil, fmt.Errorf("empty linear weight (%s %dx%d)", l.kind, l.rows, l.cols)
	}
	out := make([]float32, l.rows*l.cols)
	switch l.kind {
	case "BF16":
		for i := 0; i < l.rows*l.cols; i++ {
			out[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(l.data[i*2:])) << 16)
		}
	case "MXFP8":
		groups := l.cols / 32
		for r := 0; r < l.rows; r++ {
			wOff := r * l.cols
			sOff := r * groups
			dst := out[r*l.cols : (r+1)*l.cols]
			for g := 0; g < groups; g++ {
				sc := decodeUE8M0(l.scales[sOff+g])
				base := g * 32
				for j := 0; j < 32; j++ {
					dst[base+j] = DecodeFP8E4M3(l.data[wOff+base+j]) * sc
				}
			}
		}
	case "NVFP4":
		groups := l.cols / 16
		for r := 0; r < l.rows; r++ {
			wOff := r * (l.cols / 2)
			sOff := r * groups
			dst := out[r*l.cols : (r+1)*l.cols]
			for g := 0; g < groups; g++ {
				sc := DecodeFP8E4M3(l.scales[sOff+g]) * l.scale2
				base := g * 16
				cb := wOff + g*8
				for j := 0; j < 8; j++ {
					bv := l.data[cb+j]
					dst[base+j*2] = DecodeFP4E2M1(bv&0x0f) * sc
					dst[base+j*2+1] = DecodeFP4E2M1(bv>>4) * sc
				}
			}
		}
	default:
		return nil, fmt.Errorf("unsupported linear kind %q", l.kind)
	}
	return out, nil
}

// matmul computes out[B, rows] = x[B, cols] @ W^T + bias using parallel row workers.
func (l *realLinear) matmul(x []float32, B int, out []float32) {
	workers := runtime.GOMAXPROCS(0)
	if workers > l.rows {
		workers = l.rows
	}
	if workers < 1 {
		workers = 1
	}
	rowsPer := (l.rows + workers - 1) / workers
	var wg sync.WaitGroup
	wg.Add(workers)
	for w := 0; w < workers; w++ {
		r0 := w * rowsPer
		r1 := r0 + rowsPer
		if r1 > l.rows {
			r1 = l.rows
		}
		go func(rStart, rEnd int) {
			defer wg.Done()
			for r := rStart; r < rEnd; r++ {
				var bVal float32
				if r < len(l.bias) {
					bVal = l.bias[r]
				}
				switch l.kind {
				case "BF16":
					wOff := r * l.cols * 2
					for b := 0; b < B; b++ {
						xr := x[b*l.cols : (b+1)*l.cols]
						var acc float32
						for c := 0; c < l.cols; c++ {
							wv := math.Float32frombits(uint32(binary.LittleEndian.Uint16(l.data[wOff+c*2:])) << 16)
							acc += xr[c] * wv
						}
						out[b*l.rows+r] = acc + bVal
					}
				case "MXFP8":
					groups := l.cols / 32
					wOff := r * l.cols
					sOff := r * groups
					for b := 0; b < B; b++ {
						xr := x[b*l.cols : (b+1)*l.cols]
						var acc float32
						for g := 0; g < groups; g++ {
							sc := decodeUE8M0(l.scales[sOff+g])
							base := g * 32
							var gs float32
							for j := 0; j < 32; j++ {
								gs += xr[base+j] * DecodeFP8E4M3(l.data[wOff+base+j])
							}
							acc += gs * sc
						}
						out[b*l.rows+r] = acc + bVal
					}
				case "NVFP4":
					groups := l.cols / 16
					wOff := r * (l.cols / 2)
					sOff := r * groups
					for b := 0; b < B; b++ {
						xr := x[b*l.cols : (b+1)*l.cols]
						var acc float32
						for g := 0; g < groups; g++ {
							sc := DecodeFP8E4M3(l.scales[sOff+g]) * l.scale2
							base := g * 16
							cb := wOff + g*8
							var gs float32
							for j := 0; j < 8; j++ {
								bv := l.data[cb+j]
								gs += xr[base+j*2] * DecodeFP4E2M1(bv&0x0f)
								gs += xr[base+j*2+1] * DecodeFP4E2M1(bv>>4)
							}
							acc += gs * sc
						}
						out[b*l.rows+r] = acc + bVal
					}
				}
			}
		}(r0, r1)
	}
	wg.Wait()
}

type realVisionLayer struct {
	norm1W, norm1B []float32
	norm2W, norm2B []float32
	q, k, v, proj  realLinear
	fc1, fc2       realLinear
}

// visionAccelerator is an optional GPU backend (CUDA/Metal) for RealVisionTower.
type visionAccelerator interface {
	name() string
	encodeImage(patches []float32, gridH, gridW int) ([][]float32, error)
	close()
}

// initVisionAccel is registered by platform GPU files (vision_cuda_linux.go,
// vision_metal_darwin.go) via init(). When nil or when EOS_VISION_NO_GPU=1,
// RealVisionTower falls back cleanly to EncodeImageCPU.
var initVisionAccel func(v *RealVisionTower) (visionAccelerator, error)

// RealVisionTower holds real Muse Glimmer 1.5 vision_tower + adapter + projection weights
// kept compact in host RAM, with an optional GPU accelerator (CUDA/Metal).
type RealVisionTower struct {
	Config      Config
	patchW      realLinear
	posTable    []float32
	lnPreW      []float32
	lnPreB      []float32
	lnPostW     []float32
	lnPostB     []float32
	layers      []realVisionLayer
	adapterFC1  realLinear
	adapterFC2  realLinear
	projection  realLinear
	hidden      int
	inter       int
	nHeads      int
	headDim     int
	outHidden   int
	layerNormEp float32
	ropeTheta   float32
	rmsNormEps  float32
	accel       visionAccelerator
}

// LoadVisionTowerFromDir loads all real model.vision_tower.*, vision_adapter.*, and
// vision_projection.* tensors from a Muse Glimmer 1.5 safetensors directory.
func LoadVisionTowerFromDir(modelDir string) (*RealVisionTower, error) {
	cfg, err := LoadConfigFile(filepath.Join(modelDir, "config.json"))
	if err != nil {
		return nil, err
	}
	store, err := OpenSafetensorsDir(modelDir)
	if err != nil {
		return nil, err
	}
	defer store.Close()

	vc := cfg.VisionConfig
	if vc.HiddenSize <= 0 || vc.NumHiddenLayers <= 0 || vc.NumAttentionHeads <= 0 {
		return nil, fmt.Errorf("invalid vision_config in %s", modelDir)
	}
	eps := float32(vc.LayerNormEps)
	if eps <= 0 {
		eps = 1e-5
	}
	ropeTheta := float32(vc.RopeParameters.RopeTheta)
	if ropeTheta <= 0 {
		ropeTheta = 10000.0
	}
	rmsNormEps := float32(cfg.TextConfig.RMSNormEps)
	if rmsNormEps <= 0 {
		rmsNormEps = 1e-5
	}
	vt := &RealVisionTower{
		Config:      cfg,
		hidden:      vc.HiddenSize,
		inter:       vc.IntermediateSize,
		nHeads:      vc.NumAttentionHeads,
		headDim:     vc.HiddenSize / vc.NumAttentionHeads,
		outHidden:   cfg.TextConfig.HiddenSize,
		layerNormEp: eps,
		ropeTheta:   ropeTheta,
		rmsNormEps:  rmsNormEps,
		layers:      make([]realVisionLayer, vc.NumHiddenLayers),
	}
	if vt.patchW, err = readRealLinear(store, "model.vision_tower.patch_embedder.patch_embedding", false); err != nil {
		return nil, err
	}
	if vt.posTable, _, err = store.ReadFloat32("model.vision_tower.patch_embedder.position_embedding_table.weight"); err != nil {
		return nil, err
	}
	if vt.lnPreW, _, err = store.ReadFloat32("model.vision_tower.ln_pre.weight"); err != nil {
		return nil, err
	}
	if vt.lnPreB, _, err = store.ReadFloat32("model.vision_tower.ln_pre.bias"); err != nil {
		return nil, err
	}
	if vt.lnPostW, _, err = store.ReadFloat32("model.vision_tower.ln_post.weight"); err != nil {
		return nil, err
	}
	if vt.lnPostB, _, err = store.ReadFloat32("model.vision_tower.ln_post.bias"); err != nil {
		return nil, err
	}
	for i := 0; i < vc.NumHiddenLayers; i++ {
		pfx := fmt.Sprintf("model.vision_tower.layers.%d", i)
		ly := &vt.layers[i]
		if ly.norm1W, _, err = store.ReadFloat32(pfx + ".norm1.weight"); err != nil {
			return nil, err
		}
		if ly.norm1B, _, err = store.ReadFloat32(pfx + ".norm1.bias"); err != nil {
			return nil, err
		}
		if ly.norm2W, _, err = store.ReadFloat32(pfx + ".norm2.weight"); err != nil {
			return nil, err
		}
		if ly.norm2B, _, err = store.ReadFloat32(pfx + ".norm2.bias"); err != nil {
			return nil, err
		}
		if ly.q, err = readRealLinear(store, pfx+".attn.q_proj", true); err != nil {
			return nil, err
		}
		if ly.k, err = readRealLinear(store, pfx+".attn.k_proj", true); err != nil {
			return nil, err
		}
		if ly.v, err = readRealLinear(store, pfx+".attn.v_proj", true); err != nil {
			return nil, err
		}
		if ly.proj, err = readRealLinear(store, pfx+".attn.proj", true); err != nil {
			return nil, err
		}
		if ly.fc1, err = readRealLinear(store, pfx+".mlp.fc1", true); err != nil {
			return nil, err
		}
		if ly.fc2, err = readRealLinear(store, pfx+".mlp.fc2", true); err != nil {
			return nil, err
		}
	}
	if vt.adapterFC1, err = readRealLinear(store, "model.vision_adapter.fc1", false); err != nil {
		return nil, err
	}
	if vt.adapterFC2, err = readRealLinear(store, "model.vision_adapter.fc2", false); err != nil {
		return nil, err
	}
	if vt.projection, err = readRealLinear(store, "model.vision_projection", false); err != nil {
		return nil, err
	}
	vt.outHidden = vt.projection.rows
	if initVisionAccel != nil && os.Getenv("EOS_VISION_NO_GPU") != "1" {
		if acc, aerr := initVisionAccel(vt); aerr == nil && acc != nil {
			vt.accel = acc
		}
	}
	return vt, nil
}

// BackendName returns the active execution backend ("cuda", "metal", or "cpu").
func (v *RealVisionTower) BackendName() string {
	if v != nil && v.accel != nil {
		return v.accel.name()
	}
	return "cpu"
}

// Close releases any GPU accelerator resources attached to this vision tower.
func (v *RealVisionTower) Close() {
	if v != nil && v.accel != nil {
		v.accel.close()
		v.accel = nil
	}
}

// LayerCount returns the number of loaded ViT layers.
func (v *RealVisionTower) LayerCount() int { return len(v.layers) }

// PreprocessImageFile loads a PNG/JPEG file and converts it into patch_temporal*3*patch*patch patches.
func PreprocessImageFile(path string, vc VisionConfig, maxDim int) (patches []float32, gridH, gridW int, err error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, 0, 0, err
	}
	return PreprocessImageBytes(b, vc, maxDim)
}

// PreprocessImageBytes decodes PNG/JPEG bytes, resizes to a multiple of patch_size*merge_size,
// normalizes RGB to [-1, 1], and flattens patches duplicated across patch_temporal=2.
func PreprocessImageBytes(data []byte, vc VisionConfig, maxDim int) (patches []float32, gridH, gridW int, err error) {
	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, 0, 0, fmt.Errorf("decode image: %w", err)
	}
	ps := vc.PatchSize
	if ps <= 0 {
		ps = 14
	}
	ms := vc.MergeSize
	if ms <= 0 {
		ms = 2
	}
	pt := vc.PatchTemporal
	if pt <= 0 {
		pt = 2
	}
	unit := ps * ms
	if maxDim <= 0 {
		maxDim = 224 // 16x16 patches -> 8x8 = 64 merged visual tokens (fast CPU ingest)
	}
	bounds := img.Bounds()
	srcW, srcH := bounds.Dx(), bounds.Dy()
	scale := 1.0
	if srcW > maxDim || srcH > maxDim {
		if srcW >= srcH {
			scale = float64(maxDim) / float64(srcW)
		} else {
			scale = float64(maxDim) / float64(srcH)
		}
	}
	dstW := int(math.Round(float64(srcW)*scale/float64(unit))) * unit
	dstH := int(math.Round(float64(srcH)*scale/float64(unit))) * unit
	if dstW < unit {
		dstW = unit
	}
	if dstH < unit {
		dstH = unit
	}
	gridW = dstW / ps
	gridH = dstH / ps
	nPatches := gridH * gridW
	patchDim := 3 * pt * ps * ps
	patches = make([]float32, nPatches*patchDim)

	// Bilinear-free nearest-area RGB sampling into CHW temporal-duplicated patches.
	for gy := 0; gy < gridH; gy++ {
		for gx := 0; gx < gridW; gx++ {
			pBase := (gy*gridW + gx) * patchDim
			for py := 0; py < ps; py++ {
				sy := bounds.Min.Y + ((gy*ps+py)*srcH)/dstH
				if sy >= bounds.Max.Y {
					sy = bounds.Max.Y - 1
				}
				for px := 0; px < ps; px++ {
					sx := bounds.Min.X + ((gx*ps+px)*srcW)/dstW
					if sx >= bounds.Max.X {
						sx = bounds.Max.X - 1
					}
					r, g, b, _ := img.At(sx, sy).RGBA()
					rf32 := float32(r)/32767.5 - 1.0
					gf32 := float32(g)/32767.5 - 1.0
					bf32 := float32(b)/32767.5 - 1.0
					spatial := py*ps + px
					for t := 0; t < pt; t++ {
						// HF MuseGlimmerImageProcessor patchifies as (temporal, channel, ps, ps).
						patches[pBase+(t*3+0)*ps*ps+spatial] = rf32
						patches[pBase+(t*3+1)*ps*ps+spatial] = gf32
						patches[pBase+(t*3+2)*ps*ps+spatial] = bf32
					}
				}
			}
		}
	}
	return patches, gridH, gridW, nil
}

func layerNormRow(x, w, b, out []float32, eps float32) {
	n := len(x)
	var mean float32
	for _, v := range x {
		mean += v
	}
	mean /= float32(n)
	var variance float32
	for _, v := range x {
		d := v - mean
		variance += d * d
	}
	inv := float32(1.0 / math.Sqrt(float64(variance/float32(n)+eps)))
	for i := range x {
		out[i] = (x[i]-mean)*inv*w[i] + b[i]
	}
}

func geluApprox(x float32) float32 {
	return float32(0.5 * float64(x) * (1.0 + math.Erf(float64(x)*0.7071067811865475)))
}

// EncodeImage runs the real 50-layer Muse Glimmer vision tower + 2x2 merge +
// vision_adapter + vision_projection, using the attached GPU accelerator if
// available and otherwise falling back to EncodeImageCPU.
func (v *RealVisionTower) EncodeImage(patches []float32, gridH, gridW int) ([][]float32, error) {
	if v.accel != nil {
		return v.accel.encodeImage(patches, gridH, gridW)
	}
	return v.EncodeImageCPU(patches, gridH, gridW)
}

// EncodeImageCPU runs the real 50-layer Muse Glimmer vision tower + 2x2 merge +
// vision_adapter + vision_projection on CPU, returning [nMergedTokens][6656].
func (v *RealVisionTower) EncodeImageCPU(patches []float32, gridH, gridW int) ([][]float32, error) {
	nP := gridH * gridW
	if nP <= 0 || len(patches) != nP*v.patchW.cols {
		return nil, fmt.Errorf("invalid patches len=%d for grid %dx%d (patchDim=%d)", len(patches), gridH, gridW, v.patchW.cols)
	}
	ms := v.Config.VisionConfig.MergeSize
	if ms <= 0 {
		ms = 2
	}
	if gridH%ms != 0 || gridW%ms != 0 {
		return nil, fmt.Errorf("grid %dx%d must be divisible by merge_size=%d", gridH, gridW, ms)
	}

	H := v.hidden
	I := v.inter
	x := make([]float32, nP*H)
	v.patchW.matmul(patches, nP, x)

	// Add 2D position embedding (bilinear align_corners=False, padding="zeros", matching HF grid_thw[:, [0, 2, 1]]).
	peH := v.Config.VisionConfig.PosEmbHeight
	peW := v.Config.VisionConfig.PosEmbWidth
	if peH <= 0 || peW <= 0 || len(v.posTable) != peH*peW*H {
		peH, peW = 32, 32
	}
	if len(v.posTable) == peH*peW*H {
		for p := 0; p < nP; p++ {
			row := p / gridH
			col := p % gridH
			srcY := (float64(row)+0.5)*float64(peH)/float64(gridW) - 0.5
			srcX := (float64(col)+0.5)*float64(peW)/float64(gridH) - 0.5
			fy := math.Floor(srcY)
			fx := math.Floor(srcX)
			wy1 := srcY - fy
			wy0 := 1.0 - wy1
			wx1 := srcX - fx
			wx0 := 1.0 - wx1
			pOff := p * H
			for dy := 0; dy < 2; dy++ {
				iy := int(fy) + dy
				if iy < 0 || iy >= peH {
					continue
				}
				wy := wy0
				if dy == 1 {
					wy = wy1
				}
				for dx := 0; dx < 2; dx++ {
					ix := int(fx) + dx
					if ix < 0 || ix >= peW {
						continue
					}
					wx := wx0
					if dx == 1 {
						wx = wx1
					}
					w := float32(wy * wx)
					tOff := (iy*peW + ix) * H
					for d := 0; d < H; d++ {
						x[pOff+d] += v.posTable[tOff+d] * w
					}
				}
			}
		}
	}

	norm := make([]float32, nP*H)
	for p := 0; p < nP; p++ {
		layerNormRow(x[p*H:(p+1)*H], v.lnPreW, v.lnPreB, x[p*H:(p+1)*H], v.layerNormEp)
	}

	q := make([]float32, nP*H)
	k := make([]float32, nP*H)
	val := make([]float32, nP*H)
	attnOut := make([]float32, nP*H)
	projOut := make([]float32, nP*H)
	mlpMid := make([]float32, nP*I)
	scores := make([]float32, nP)
	scale := float32(1.0 / math.Sqrt(float64(v.headDim)))

	// Precompute 2D axial RoPE inverse frequencies (spatial_dim = headDim/2, position_ids = (gx+1, gy+1)).
	halfHD := v.headDim / 2
	qtrHD := v.headDim / 4
	theta := float64(v.ropeTheta)
	if theta <= 0 {
		theta = 10000.0
	}
	invFreq := make([]float64, qtrHD)
	for k := 0; k < qtrHD; k++ {
		invFreq[k] = 1.0 / math.Pow(theta, float64(2*k)/float64(halfHD))
	}

	for li := range v.layers {
		ly := &v.layers[li]
		for p := 0; p < nP; p++ {
			layerNormRow(x[p*H:(p+1)*H], ly.norm1W, ly.norm1B, norm[p*H:(p+1)*H], v.layerNormEp)
		}
		ly.q.matmul(norm, nP, q)
		ly.k.matmul(norm, nP, k)
		ly.v.matmul(norm, nP, val)

		// Apply 2D axial RoPE to Q and K.
		for p := 0; p < nP; p++ {
			gy := p / gridW
			gx := p - gy*gridW
			posX := float64(gx + 1)
			posY := float64(gy + 1)
			for h := 0; h < v.nHeads; h++ {
				base := p*H + h*v.headDim
				for i := 0; i < halfHD; i++ {
					var angle float64
					if i < qtrHD {
						angle = posX * invFreq[i]
					} else {
						angle = posY * invFreq[i-qtrHD]
					}
					c := float32(math.Cos(angle))
					s := float32(math.Sin(angle))
					q0, q1 := q[base+i], q[base+i+halfHD]
					q[base+i] = q0*c - q1*s
					q[base+i+halfHD] = q1*c + q0*s
					k0, k1 := k[base+i], k[base+i+halfHD]
					k[base+i] = k0*c - k1*s
					k[base+i+halfHD] = k1*c + k0*s
				}
			}
		}

		for h := 0; h < v.nHeads; h++ {
			hOff := h * v.headDim
			for p := 0; p < nP; p++ {
				qp := q[p*H+hOff : p*H+hOff+v.headDim]
				maxS := float32(-1e30)
				for j := 0; j < nP; j++ {
					kp := k[j*H+hOff : j*H+hOff+v.headDim]
					var dot float32
					for d := 0; d < v.headDim; d++ {
						dot += qp[d] * kp[d]
					}
					sc := dot * scale
					scores[j] = sc
					if sc > maxS {
						maxS = sc
					}
				}
				var sum float32
				for j := 0; j < nP; j++ {
					e := float32(math.Exp(float64(scores[j] - maxS)))
					scores[j] = e
					sum += e
				}
				invS := float32(1.0) / sum
				op := attnOut[p*H+hOff : p*H+hOff+v.headDim]
				for d := 0; d < v.headDim; d++ {
					var acc float32
					for j := 0; j < nP; j++ {
						acc += scores[j] * val[j*H+hOff+d]
					}
					op[d] = acc * invS
				}
			}
		}
		ly.proj.matmul(attnOut, nP, projOut)
		for i := range x {
			x[i] += projOut[i]
		}
		for p := 0; p < nP; p++ {
			layerNormRow(x[p*H:(p+1)*H], ly.norm2W, ly.norm2B, norm[p*H:(p+1)*H], v.layerNormEp)
		}
		ly.fc1.matmul(norm, nP, mlpMid)
		for i := range mlpMid {
			mlpMid[i] = geluApprox(mlpMid[i])
		}
		ly.fc2.matmul(mlpMid, nP, projOut)
		for i := range x {
			x[i] += projOut[i]
		}
	}

	for p := 0; p < nP; p++ {
		layerNormRow(x[p*H:(p+1)*H], v.lnPostW, v.lnPostB, x[p*H:(p+1)*H], v.layerNormEp)
	}

	// 2x2 spatial pixel_shuffle merge -> [nMerged, H*ms*ms] (channel-major).
	mH := gridH / ms
	mW := gridW / ms
	nMerged := mH * mW
	mergeFactor := ms * ms
	mergeDim := mergeFactor * H
	merged := make([]float32, nMerged*mergeDim)
	for my := 0; my < mH; my++ {
		for mx := 0; mx < mW; mx++ {
			dst := merged[(my*mW+mx)*mergeDim:]
			for dy := 0; dy < ms; dy++ {
				for dx := 0; dx < ms; dx++ {
					sub := dy*ms + dx
					src := x[((my*ms+dy)*gridW+(mx*ms+dx))*H:]
					for d := 0; d < H; d++ {
						dst[d*mergeFactor+sub] = src[d]
					}
				}
			}
		}
	}

	// vision_adapter.fc1 -> GELU -> vision_adapter.fc2 -> vision_projection -> perception_emb_norm.
	a1 := make([]float32, nMerged*v.adapterFC1.rows)
	v.adapterFC1.matmul(merged, nMerged, a1)
	for i := range a1 {
		a1[i] = geluApprox(a1[i])
	}
	a2 := make([]float32, nMerged*v.adapterFC2.rows)
	v.adapterFC2.matmul(a1, nMerged, a2)
	for i := range a2 {
		a2[i] = geluApprox(a2[i])
	}
	proj := make([]float32, nMerged*v.projection.rows)
	v.projection.matmul(a2, nMerged, proj)
	outRows := v.projection.rows
	rmsEps := v.rmsNormEps
	if rmsEps <= 0 {
		rmsEps = 1e-5
	}
	for r := 0; r < nMerged; r++ {
		row := proj[r*outRows : (r+1)*outRows]
		var sumSq float64
		for _, val := range row {
			vf := float64(val)
			sumSq += vf * vf
		}
		inv := float32(math.Pow(sumSq/float64(outRows)+float64(rmsEps), -0.5))
		for d := range row {
			row[d] *= inv
		}
	}

	out := make([][]float32, nMerged)
	for i := 0; i < nMerged; i++ {
		out[i] = proj[i*v.projection.rows : (i+1)*v.projection.rows]
	}
	return out, nil
}
