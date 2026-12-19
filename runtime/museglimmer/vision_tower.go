package museglimmer

import (
	"errors"
	"fmt"
	"math"
	"math/rand"
)

type VisionBlockWeights struct {
	Norm1W, Norm1B                       []float32
	QW, QB, KW, KB, VW, VB, ProjW, ProjB []float32
	Norm2W, Norm2B                       []float32
	FC1W, FC1B, FC2W, FC2B               []float32
}

type visionLinear struct {
	in, out int
	w, b    []float32
}

func (l visionLinear) apply(x []float32) []float32 {
	y := make([]float32, l.out)
	for o := range y {
		s := l.b[o]
		for i, v := range x {
			s += v * l.w[o*l.in+i]
		}
		y[o] = s
	}
	return y
}

type VisionTower struct {
	Config                            VisionConfig
	TextHidden, OutHidden, ProjHidden int
	patchEmbed                        visionLinear
	PosEmbeddings                     [][]float32
	lnPreW, lnPreB, lnPostW, lnPostB  []float32
	Blocks                            []VisionBlockWeights
	adapter1, adapter2, projection    visionLinear
}

func randomLinear(r *rand.Rand, in, out int) visionLinear {
	l := visionLinear{in: in, out: out, w: make([]float32, in*out), b: make([]float32, out)}
	scale := float32(1 / math.Sqrt(float64(in)))
	for i := range l.w {
		l.w[i] = (r.Float32()*2 - 1) * scale
	}
	return l
}
func NewSyntheticVisionTower(vcfg VisionConfig, textHidden, outHidden, projHidden int, seed int64) (*VisionTower, error) {
	if vcfg.PatchSize <= 0 || vcfg.MergeSize <= 0 || vcfg.HiddenSize <= 0 || vcfg.NumHiddenLayers < 0 || textHidden <= 0 || outHidden <= 0 || projHidden <= 0 {
		return nil, errors.New("invalid vision tower dimensions")
	}
	r := rand.New(rand.NewSource(seed))
	h := vcfg.HiddenSize
	t := &VisionTower{Config: vcfg, TextHidden: textHidden, OutHidden: outHidden, ProjHidden: projHidden, patchEmbed: randomLinear(r, vcfg.PatchSize*vcfg.PatchSize*3, h), lnPreW: make([]float32, h), lnPreB: make([]float32, h), lnPostW: make([]float32, h), lnPostB: make([]float32, h), adapter1: randomLinear(r, vcfg.MergeSize*vcfg.MergeSize*h, projHidden), adapter2: randomLinear(r, projHidden, outHidden), projection: randomLinear(r, outHidden, textHidden)}
	for i := 0; i < h; i++ {
		t.lnPreW[i] = 1
		t.lnPostW[i] = 1
	}
	ph, pw := vcfg.PosEmbHeight, vcfg.PosEmbWidth
	if ph <= 0 {
		ph = 1
	}
	if pw <= 0 {
		pw = 1
	}
	t.PosEmbeddings = make([][]float32, ph*pw)
	for i := range t.PosEmbeddings {
		t.PosEmbeddings[i] = make([]float32, h)
		for j := range t.PosEmbeddings[i] {
			t.PosEmbeddings[i][j] = (r.Float32()*2 - 1) * .02
		}
	}
	for n := 0; n < vcfg.NumHiddenLayers; n++ {
		b := VisionBlockWeights{Norm1W: onesVision(h), Norm1B: make([]float32, h), Norm2W: onesVision(h), Norm2B: make([]float32, h)}
		q := randomLinear(r, h, h)
		k := randomLinear(r, h, h)
		v := randomLinear(r, h, h)
		p := randomLinear(r, h, h)
		f := randomLinear(r, h, vcfg.IntermediateSize)
		g := randomLinear(r, vcfg.IntermediateSize, h)
		b.QW, b.QB = q.w, q.b
		b.KW, b.KB = k.w, k.b
		b.VW, b.VB = v.w, v.b
		b.ProjW, b.ProjB = p.w, p.b
		b.FC1W, b.FC1B = f.w, f.b
		b.FC2W, b.FC2B = g.w, g.b
		t.Blocks = append(t.Blocks, b)
	}
	return t, nil
}
func onesVision(n int) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = 1
	}
	return x
}
func normalize(x, w, b []float32, eps float64) {
	var mean float64
	for _, v := range x {
		mean += float64(v)
	}
	mean /= float64(len(x))
	var variance float64
	for _, v := range x {
		d := float64(v) - mean
		variance += d * d
	}
	variance /= float64(len(x))
	inv := float32(1 / math.Sqrt(variance+eps))
	for i := range x {
		x[i] = (x[i]-float32(mean))*inv*w[i] + b[i]
	}
}
func linearArrays(x, w, b []float32, in, out int) []float32 {
	y := make([]float32, out)
	for o := range y {
		s := b[o]
		for i, v := range x {
			s += v * w[o*in+i]
		}
		y[o] = s
	}
	return y
}
func gelu(x float32) float32 {
	return x * .5 * (1 + float32(math.Tanh(.7978845608*(float64(x)+.044715*math.Pow(float64(x), 3)))))
}
func (t *VisionTower) EncodeImage(rgb []float32, height, width int) ([][]float32, error) {
	p, m, h := t.Config.PatchSize, t.Config.MergeSize, t.Config.HiddenSize
	if height <= 0 || width <= 0 || height%(p*m) != 0 || width%(p*m) != 0 || len(rgb) != height*width*3 {
		return nil, fmt.Errorf("invalid image dimensions or RGB length")
	}
	gh, gw := height/p, width/p
	tokens := make([][]float32, gh*gw)
	for y := 0; y < gh; y++ {
		for x := 0; x < gw; x++ {
			patch := make([]float32, 0, p*p*3)
			for dy := 0; dy < p; dy++ {
				for dx := 0; dx < p; dx++ {
					idx := ((y*p+dy)*width + x*p + dx) * 3
					patch = append(patch, rgb[idx:idx+3]...)
				}
			}
			z := t.patchEmbed.apply(patch)
			if t.Config.UseIJPosEncoding {
				pi, pj := y, x
				if t.Config.PosEmbHeight > 0 {
					pi %= t.Config.PosEmbHeight
				}
				if t.Config.PosEmbWidth > 0 {
					pj %= t.Config.PosEmbWidth
				}
				pos := t.PosEmbeddings[pi*maxInt(1, t.Config.PosEmbWidth)+pj]
				for i := range z {
					z[i] += pos[i]
				}
			}
			normalize(z, t.lnPreW, t.lnPreB, eps(t.Config.LayerNormEps))
			tokens[y*gw+x] = z
		}
	}
	for bi, b := range t.Blocks {
		for n, z := range tokens {
			q := linearArrays(z, b.QW, b.QB, h, h)
			_ = linearArrays(z, b.KW, b.KB, h, h)
			_ = linearArrays(z, b.VW, b.VB, h, h)
			att := make([]float32, h)
			count := 0
			for j, other := range tokens {
				same := len(t.Config.LayerTypes) == 0 || t.Config.LayerTypes[bi%len(t.Config.LayerTypes)] != "window_attention"
				if same || ((j/gw)/m == (n/gw)/m && (j%gw)/m == (n%gw)/m) {
					for k := range att {
						att[k] += other[k]
					}
					count++
				}
			}
			if count > 0 {
				for k := range att {
					att[k] /= float32(count)
				}
			}
			out := linearArrays(att, b.ProjW, b.ProjB, h, h)
			for k := range z {
				z[k] += out[k]
			}
			normalize(z, b.Norm2W, b.Norm2B, eps(t.Config.LayerNormEps))
			ff := linearArrays(z, b.FC1W, b.FC1B, h, len(b.FC1B))
			for k := range ff {
				ff[k] = gelu(ff[k])
			}
			ff = linearArrays(ff, b.FC2W, b.FC2B, len(b.FC1B), h)
			for k := range z {
				z[k] += ff[k]
			}
			_ = q
		}
	}
	for _, z := range tokens {
		normalize(z, t.lnPostW, t.lnPostB, eps(t.Config.LayerNormEps))
	}
	mh, mw := gh/m, gw/m
	result := make([][]float32, 0, mh*mw)
	for y := 0; y < gh; y += m {
		for x := 0; x < gw; x += m {
			merged := make([]float32, 0, m*m*h)
			for dy := 0; dy < m; dy++ {
				for dx := 0; dx < m; dx++ {
					merged = append(merged, tokens[(y+dy)*gw+x+dx]...)
				}
			}
			a := t.adapter1.apply(merged)
			for i := range a {
				a[i] = gelu(a[i])
			}
			result = append(result, t.projection.apply(t.adapter2.apply(a)))
		}
	}
	return result, nil
}
func eps(x float64) float64 {
	if x <= 0 {
		return 1e-6
	}
	return x
}
func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
func (t *VisionTower) EncodeVideoFrames(frames [][]float32, height, width int) ([][]float32, error) {
	step := t.Config.PatchTemporal
	if step <= 0 {
		step = 2
	}
	var out [][]float32
	for i := 0; i < len(frames); i += step {
		end := i + step
		if end > len(frames) {
			end = len(frames)
		}
		avg := make([]float32, len(frames[i]))
		for _, f := range frames[i:end] {
			if len(f) != len(avg) {
				return nil, errors.New("inconsistent frame sizes")
			}
			for j, v := range f {
				avg[j] += v / float32(end-i)
			}
		}
		tokens, err := t.EncodeImage(avg, height, width)
		if err != nil {
			return nil, err
		}
		out = append(out, tokens...)
	}
	return out, nil
}

var _ = fmt.Sprintf
