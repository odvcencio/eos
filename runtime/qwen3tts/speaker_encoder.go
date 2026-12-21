package qwen3tts

import (
	"fmt"
	"math"
	"runtime"
	"sync"
)

// ecpaConv1d holds a 1D convolution weight [OutCh, InCh, Kernel] (row-major) and bias [OutCh].
type ecapaConv1d struct {
	OutCh    int
	InCh     int
	Kernel   int
	Dilation int
	Weight   []float32
	Bias     []float32
}

// ecapaSERes2NetBlock mirrors SqueezeExcitationRes2NetBlock in Qwen3TTSSpeakerEncoder.
type ecapaSERes2NetBlock struct {
	TDNN1  ecapaConv1d
	Res2   []ecapaConv1d // len = scale - 1 (7 blocks for scale=8)
	TDNN2  ecapaConv1d
	SEConv1 ecapaConv1d
	SEConv2 ecapaConv1d
	Scale  int
}

// SpeakerEncoderWeights holds the ECAPA-TDNN speaker_encoder.* weights from 0.6B/1.7B-Base.
type SpeakerEncoderWeights struct {
	Cfg      SpeakerEncoderConfig
	Initial  ecapaConv1d
	Blocks   []ecapaSERes2NetBlock
	MFA      ecapaConv1d
	ASPTDNN  ecapaConv1d
	ASPConv  ecapaConv1d
	FC       ecapaConv1d
}

func loadECAPAConv1d(store *safetensorsStore, prefix string, dilation int) (ecapaConv1d, error) {
	cw, err := loadConv1d(store, prefix, 1, dilation)
	if err != nil {
		return ecapaConv1d{}, err
	}
	return ecapaConv1d{
		OutCh:    cw.OutCh,
		InCh:     cw.InCh,
		Kernel:   cw.Kernel,
		Dilation: cw.Dilation,
		Weight:   cw.Weight,
		Bias:     cw.Bias,
	}, nil
}

func loadSpeakerEncoderWeights(store *safetensorsStore, cfg SpeakerEncoderConfig) (*SpeakerEncoderWeights, error) {
	if len(cfg.EncChannels) < 3 {
		cfg.EncChannels = []int{512, 512, 512, 512, 1536}
	}
	if len(cfg.EncKernelSizes) != len(cfg.EncChannels) {
		cfg.EncKernelSizes = []int{5, 3, 3, 3, 1}
	}
	if len(cfg.EncDilations) != len(cfg.EncChannels) {
		cfg.EncDilations = []int{1, 2, 3, 4, 1}
	}
	if cfg.EncRes2NetScale <= 0 {
		cfg.EncRes2NetScale = 8
	}
	initConv, err := loadECAPAConv1d(store, "speaker_encoder.blocks.0.conv", cfg.EncDilations[0])
	if err != nil {
		return nil, fmt.Errorf("load speaker_encoder initial block: %w", err)
	}
	numSERes := len(cfg.EncChannels) - 2
	blocks := make([]ecapaSERes2NetBlock, numSERes)
	for i := 0; i < numSERes; i++ {
		idx := i + 1
		base := fmt.Sprintf("speaker_encoder.blocks.%d", idx)
		dil := cfg.EncDilations[idx]
		tdnn1, err := loadECAPAConv1d(store, base+".tdnn1.conv", 1)
		if err != nil {
			return nil, fmt.Errorf("load %s.tdnn1: %w", base, err)
		}
		res2 := make([]ecapaConv1d, cfg.EncRes2NetScale-1)
		for r := range res2 {
			c, err := loadECAPAConv1d(store, fmt.Sprintf("%s.res2net_block.blocks.%d.conv", base, r), dil)
			if err != nil {
				return nil, fmt.Errorf("load %s.res2net_block.%d: %w", base, r, err)
			}
			res2[r] = c
		}
		tdnn2, err := loadECAPAConv1d(store, base+".tdnn2.conv", 1)
		if err != nil {
			return nil, fmt.Errorf("load %s.tdnn2: %w", base, err)
		}
		se1, err := loadECAPAConv1d(store, base+".se_block.conv1", 1)
		if err != nil {
			return nil, fmt.Errorf("load %s.se_block.conv1: %w", base, err)
		}
		se2, err := loadECAPAConv1d(store, base+".se_block.conv2", 1)
		if err != nil {
			return nil, fmt.Errorf("load %s.se_block.conv2: %w", base, err)
		}
		blocks[i] = ecapaSERes2NetBlock{
			TDNN1:   tdnn1,
			Res2:    res2,
			TDNN2:   tdnn2,
			SEConv1: se1,
			SEConv2: se2,
			Scale:   cfg.EncRes2NetScale,
		}
	}
	mfa, err := loadECAPAConv1d(store, "speaker_encoder.mfa.conv", cfg.EncDilations[len(cfg.EncDilations)-1])
	if err != nil {
		return nil, fmt.Errorf("load speaker_encoder.mfa: %w", err)
	}
	aspTDNN, err := loadECAPAConv1d(store, "speaker_encoder.asp.tdnn.conv", 1)
	if err != nil {
		return nil, fmt.Errorf("load speaker_encoder.asp.tdnn: %w", err)
	}
	aspConv, err := loadECAPAConv1d(store, "speaker_encoder.asp.conv", 1)
	if err != nil {
		return nil, fmt.Errorf("load speaker_encoder.asp.conv: %w", err)
	}
	fc, err := loadECAPAConv1d(store, "speaker_encoder.fc", 1)
	if err != nil {
		return nil, fmt.Errorf("load speaker_encoder.fc: %w", err)
	}
	return &SpeakerEncoderWeights{
		Cfg:     cfg,
		Initial: initConv,
		Blocks:  blocks,
		MFA:     mfa,
		ASPTDNN: aspTDNN,
		ASPConv: aspConv,
		FC:      fc,
	}, nil
}

// reflectIndex mirrors PyTorch F.pad(..., mode="reflect") indexing (does not repeat edges).
func reflectIndex(idx, length int) int {
	if length <= 1 {
		return 0
	}
	for idx < 0 || idx >= length {
		if idx < 0 {
			idx = -idx
		} else {
			idx = 2*(length-1) - idx
		}
	}
	return idx
}

// conv1dSameReflect runs Conv1d(x:[InCh, T]) -> [OutCh, T] with padding="same", padding_mode="reflect".
func conv1dSameReflect(c *ecapaConv1d, x []float32, frames int, relu bool) []float32 {
	out := make([]float32, c.OutCh*frames)
	inCh, outCh, k, dil := c.InCh, c.OutCh, c.Kernel, c.Dilation
	if dil <= 0 {
		dil = 1
	}
	padL := ((k - 1) * dil) / 2

	workers := runtime.GOMAXPROCS(0)
	if workers > outCh {
		workers = outCh
	}
	if workers < 1 || outCh*inCh*frames < 262144 {
		workers = 1
	}

	runRange := func(o0, o1 int, srcIdx []int) {
		if k == 1 {
			for o := o0; o < o1; o++ {
				var b float32
				if o < len(c.Bias) {
					b = c.Bias[o]
				}
				wRow := c.Weight[o*inCh : (o+1)*inCh]
				oRow := out[o*frames : (o+1)*frames]
				for t := 0; t < frames; t++ {
					oRow[t] = b
				}
				for i := 0; i < inCh; i++ {
					w := wRow[i]
					xRow := x[i*frames : (i+1)*frames]
					for t := 0; t < frames; t++ {
						oRow[t] += w * xRow[t]
					}
				}
				if relu {
					for t := 0; t < frames; t++ {
						if oRow[t] < 0 {
							oRow[t] = 0
						}
					}
				}
			}
			return
		}
		for o := o0; o < o1; o++ {
			var b float32
			if o < len(c.Bias) {
				b = c.Bias[o]
			}
			oRow := out[o*frames : (o+1)*frames]
			for t := 0; t < frames; t++ {
				oRow[t] = b
			}
			wBase := o * inCh * k
			for i := 0; i < inCh; i++ {
				xRow := x[i*frames : (i+1)*frames]
				wi := wBase + i*k
				for ki := 0; ki < k; ki++ {
					w := c.Weight[wi+ki]
					idxRow := srcIdx[ki*frames : (ki+1)*frames]
					for t := 0; t < frames; t++ {
						oRow[t] += w * xRow[idxRow[t]]
					}
				}
			}
			if relu {
				for t := 0; t < frames; t++ {
					if oRow[t] < 0 {
						oRow[t] = 0
					}
				}
			}
		}
	}

	var srcIdx []int
	if k > 1 {
		// Build reflect-padded index table for each kernel tap so inner loop is branch-free.
		srcIdx = make([]int, k*frames)
		for ki := 0; ki < k; ki++ {
			off := ki*dil - padL
			row := srcIdx[ki*frames : (ki+1)*frames]
			for t := 0; t < frames; t++ {
				row[t] = reflectIndex(t+off, frames)
			}
		}
	}

	if workers == 1 {
		runRange(0, outCh, srcIdx)
		return out
	}
	var wg sync.WaitGroup
	chunk := (outCh + workers - 1) / workers
	for w := 0; w < workers; w++ {
		o0 := w * chunk
		if o0 >= outCh {
			break
		}
		o1 := o0 + chunk
		if o1 > outCh {
			o1 = outCh
		}
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			runRange(start, end, srcIdx)
		}(o0, o1)
	}
	wg.Wait()
	return out
}

// ExtractSpeakerEmbedding computes the [EncDim] speaker embedding from mono 24 kHz audio.
func (se *SpeakerEncoderWeights) ExtractSpeakerEmbedding(audio24k []float32) ([]float32, error) {
	if se == nil {
		return nil, fmt.Errorf("speaker encoder weights are nil")
	}
	if len(audio24k) < 1024 {
		return nil, fmt.Errorf("reference audio too short (%d samples; need >= 1024 at 24kHz)", len(audio24k))
	}
	mel, frames := MelSpectrogram24k(audio24k) // [128, frames]
	if frames <= 0 {
		return nil, fmt.Errorf("mel spectrogram produced zero frames")
	}

	// Block 0: initial TDNN(128 -> 512, k=5, d=1) + ReLU.
	h := conv1dSameReflect(&se.Initial, mel, frames, true)

	// SE-Res2Net blocks 1..3; collect outputs for MFA.
	blockOuts := make([][]float32, len(se.Blocks))
	for bi := range se.Blocks {
		blk := &se.Blocks[bi]
		residual := h

		x := conv1dSameReflect(&blk.TDNN1, h, frames, true)

		// Res2Net multi-scale split along channel dim.
		C := blk.TDNN1.OutCh
		chPerPart := C / blk.Scale
		res2Out := make([]float32, C*frames)
		var prevPart []float32
		for s := 0; s < blk.Scale; s++ {
			part := x[s*chPerPart*frames : (s+1)*chPerPart*frames]
			var outPart []float32
			if s == 0 {
				outPart = part
			} else if s == 1 {
				outPart = conv1dSameReflect(&blk.Res2[s-1], part, frames, true)
			} else {
				sumIn := make([]float32, chPerPart*frames)
				for idx := range sumIn {
					sumIn[idx] = part[idx] + prevPart[idx]
				}
				outPart = conv1dSameReflect(&blk.Res2[s-1], sumIn, frames, true)
			}
			prevPart = outPart
			copy(res2Out[s*chPerPart*frames:(s+1)*chPerPart*frames], outPart)
		}

		x = conv1dSameReflect(&blk.TDNN2, res2Out, frames, true)

		// Squeeze-and-Excitation: mean over time -> conv1+ReLU -> conv2+Sigmoid.
		means := make([]float32, C)
		invT := float32(1.0 / float64(frames))
		for c := 0; c < C; c++ {
			var s float32
			row := x[c*frames : (c+1)*frames]
			for t := 0; t < frames; t++ {
				s += row[t]
			}
			means[c] = s * invT
		}
		seMid := conv1dSameReflect(&blk.SEConv1, means, 1, true)
		seGate := conv1dSameReflect(&blk.SEConv2, seMid, 1, false)
		for c := 0; c < C; c++ {
			g := float32(1.0 / (1.0 + math.Exp(-float64(seGate[c]))))
			row := x[c*frames : (c+1)*frames]
			resRow := residual[c*frames : (c+1)*frames]
			for t := 0; t < frames; t++ {
				row[t] = row[t]*g + resRow[t]
			}
		}

		h = x
		blockOuts[bi] = x
	}

	// MFA: concat blockOuts[1:] (all SE-Res2Net blocks) along channel dim -> Conv1d(1536->1536, k=1) + ReLU.
	totalMFA := 0
	for _, b := range blockOuts {
		totalMFA += len(b)
	}
	cat := make([]float32, totalMFA)
	off := 0
	for _, b := range blockOuts {
		copy(cat[off:], b)
		off += len(b)
	}
	h = conv1dSameReflect(&se.MFA, cat, frames, true) // [1536, frames]

	// Attentive Statistics Pooling (ASP).
	C := se.MFA.OutCh
	const eps = 1e-12
	invT := 1.0 / float64(frames)
	aspIn := make([]float32, 3*C*frames)
	copy(aspIn[0:C*frames], h)
	for c := 0; c < C; c++ {
		row := h[c*frames : (c+1)*frames]
		var sum float64
		for t := 0; t < frames; t++ {
			sum += float64(row[t])
		}
		mean := sum * invT
		var vsum float64
		for t := 0; t < frames; t++ {
			d := float64(row[t]) - mean
			vsum += d * d
		}
		stdVal := float32(math.Sqrt(math.Max(vsum*invT, eps)))
		meanVal := float32(mean)
		mRow := aspIn[(C+c)*frames : (C+c+1)*frames]
		sRow := aspIn[(2*C+c)*frames : (2*C+c+1)*frames]
		for t := 0; t < frames; t++ {
			mRow[t] = meanVal
			sRow[t] = stdVal
		}
	}
	// IMPORTANT: modeling_qwen3_tts.py runs self.conv(self.tanh(self.tdnn(attention)))
	// where self.tdnn includes ReLU! Both ReLU AND tanh must be applied.
	attnMid := conv1dSameReflect(&se.ASPTDNN, aspIn, frames, true)
	for i, v := range attnMid {
		attnMid[i] = float32(math.Tanh(float64(v)))
	}
	attnLogits := conv1dSameReflect(&se.ASPConv, attnMid, frames, false) // [C, frames]

	pooled := make([]float32, 2*C)
	for c := 0; c < C; c++ {
		lRow := attnLogits[c*frames : (c+1)*frames]
		xRow := h[c*frames : (c+1)*frames]
		maxL := float64(lRow[0])
		for t := 1; t < frames; t++ {
			if float64(lRow[t]) > maxL {
				maxL = float64(lRow[t])
			}
		}
		var wSum float64
		weights := make([]float64, frames)
		for t := 0; t < frames; t++ {
			w := math.Exp(float64(lRow[t]) - maxL)
			weights[t] = w
			wSum += w
		}
		invW := 1.0 / wSum
		var mean float64
		for t := 0; t < frames; t++ {
			w := weights[t] * invW
			weights[t] = w
			mean += w * float64(xRow[t])
		}
		var vsum float64
		for t := 0; t < frames; t++ {
			d := float64(xRow[t]) - mean
			vsum += weights[t] * d * d
		}
		pooled[c] = float32(mean)
		pooled[C+c] = float32(math.Sqrt(math.Max(vsum, eps)))
	}

	// Final linear projection fc(3072 -> 1024, k=1).
	embed := conv1dSameReflect(&se.FC, pooled, 1, false)
	return embed, nil
}

// --- Exact 24 kHz Log-Mel Spectrogram matching modeling_qwen3_tts.py ---

const (
	melNFFT    = 1024
	melNumMels = 128
	melSR      = 24000
	melHop     = 256
	melWin     = 1024
	melFMin    = 0.0
	melFMax    = 12000.0
	melBins    = melNFFT/2 + 1 // 513
)

var (
	melInitOnce sync.Once
	melBasis24k []float32 // [128, 513]
	hannWin1024 []float64 // periodic Hann window [1024]
	fftBitRev   [melNFFT]int
	fftCos      [melNFFT / 2]float64
	fftSin      [melNFFT / 2]float64
)

func slaneyHzToMel(f float64) float64 {
	const fSp = 200.0 / 3.0
	const minLogHz = 1000.0
	const minLogMel = minLogHz / fSp
	logStep := math.Log(6.4) / 27.0
	if f >= minLogHz {
		return minLogMel + math.Log(f/minLogHz)/logStep
	}
	return f / fSp
}

func slaneyMelToHz(m float64) float64 {
	const fSp = 200.0 / 3.0
	const minLogHz = 1000.0
	const minLogMel = minLogHz / fSp
	logStep := math.Log(6.4) / 27.0
	if m >= minLogMel {
		return minLogHz * math.Exp(logStep*(m-minLogMel))
	}
	return fSp * m
}

func initMelTables() {
	melInitOnce.Do(func() {
		// Periodic Hann window matching torch.hann_window(1024, periodic=True).
		hannWin1024 = make([]float64, melWin)
		for n := 0; n < melWin; n++ {
			hannWin1024[n] = 0.5 * (1.0 - math.Cos(2.0*math.Pi*float64(n)/float64(melWin)))
		}

		// Slaney-normalized mel filterbank matching librosa.filters.mel(sr=24000, n_fft=1024, n_mels=128, fmin=0, fmax=12000).
		minMel := slaneyHzToMel(melFMin)
		maxMel := slaneyHzToMel(melFMax)
		melPts := make([]float64, melNumMels+2)
		for i := range melPts {
			melPts[i] = slaneyMelToHz(minMel + (maxMel-minMel)*float64(i)/float64(melNumMels+1))
		}
		fftFreqs := make([]float64, melBins)
		for k := 0; k < melBins; k++ {
			fftFreqs[k] = float64(k) * (float64(melSR) / float64(melNFFT))
		}
		melBasis24k = make([]float32, melNumMels*melBins)
		for i := 0; i < melNumMels; i++ {
			fLo := melPts[i]
			fMid := melPts[i+1]
			fHi := melPts[i+2]
			dLo := fMid - fLo
			dHi := fHi - fMid
			enorm := 2.0 / (fHi - fLo)
			row := melBasis24k[i*melBins : (i+1)*melBins]
			for k := 0; k < melBins; k++ {
				f := fftFreqs[k]
				lower := (f - fLo) / dLo
				upper := (fHi - f) / dHi
				w := math.Min(lower, upper)
				if w < 0 {
					w = 0
				}
				row[k] = float32(w * enorm)
			}
		}

		// 1024-pt radix-2 FFT tables.
		const bits = 10
		for i := 0; i < melNFFT; i++ {
			r := 0
			for b := 0; b < bits; b++ {
				if (i>>b)&1 != 0 {
					r |= 1 << (bits - 1 - b)
				}
			}
			fftBitRev[i] = r
		}
		for k := 0; k < melNFFT/2; k++ {
			ang := -2.0 * math.Pi * float64(k) / float64(melNFFT)
			fftCos[k] = math.Cos(ang)
			fftSin[k] = math.Sin(ang)
		}
	})
}

func fft1024Real(re, im *[melNFFT]float64) {
	for i := 0; i < melNFFT; i++ {
		j := fftBitRev[i]
		if i < j {
			re[i], re[j] = re[j], re[i]
			im[i], im[j] = im[j], im[i]
		}
	}
	for size := 2; size <= melNFFT; size <<= 1 {
		half := size >> 1
		step := melNFFT / size
		for start := 0; start < melNFFT; start += size {
			tw := 0
			for k := 0; k < half; k++ {
				uRe := re[start+k]
				uIm := im[start+k]
				c := fftCos[tw]
				s := fftSin[tw]
				vr := re[start+k+half]
				vi := im[start+k+half]
				tRe := vr*c - vi*s
				tIm := vr*s + vi*c
				re[start+k] = uRe + tRe
				im[start+k] = uIm + tIm
				re[start+k+half] = uRe - tRe
				im[start+k+half] = uIm - tIm
				tw += step
			}
		}
	}
}

// MelSpectrogram24k computes [128, frames] log-mel spectrogram matching
// Qwen3-TTS mel_spectrogram(n_fft=1024, num_mels=128, sr=24000, hop=256, win=1024, fmin=0, fmax=12000, center=False).
func MelSpectrogram24k(audio []float32) ([]float32, int) {
	initMelTables()
	pad := (melNFFT - melHop) / 2 // 384
	paddedLen := len(audio) + 2*pad
	if paddedLen < melNFFT {
		return nil, 0
	}
	padded := make([]float64, paddedLen)
	for i := 0; i < paddedLen; i++ {
		padded[i] = float64(audio[reflectIndex(i-pad, len(audio))])
	}
	frames := (paddedLen-melNFFT)/melHop + 1
	mel := make([]float32, melNumMels*frames)
	var re, im [melNFFT]float64
	var mag [melBins]float32

	for t := 0; t < frames; t++ {
		start := t * melHop
		for n := 0; n < melNFFT; n++ {
			re[n] = padded[start+n] * hannWin1024[n]
			im[n] = 0
		}
		fft1024Real(&re, &im)
		for k := 0; k < melBins; k++ {
			mag[k] = float32(math.Sqrt(re[k]*re[k] + im[k]*im[k] + 1e-9))
		}
		for m := 0; m < melNumMels; m++ {
			row := melBasis24k[m*melBins : (m+1)*melBins]
			var sum float32
			for k := 0; k < melBins; k++ {
				sum += row[k] * mag[k]
			}
			if sum < 1e-5 {
				sum = 1e-5
			}
			mel[m*frames+t] = float32(math.Log(float64(sum)))
		}
	}
	return mel, frames
}
