package qwen3tts

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"strings"
)

// AudioMetrics holds objective acoustic quality & loudness diagnostics for a waveform.
type AudioMetrics struct {
	PeakDBFS          float64 `json:"peak_dbfs"`
	RMSDBFS           float64 `json:"rms_dbfs"`
	ApproxLUFS        float64 `json:"lufs"`
	DCOffset          float64 `json:"dc_offset"`
	ClippedSamples    int     `json:"clipped_samples"`
	LeadingSilenceMs  float64 `json:"leading_silence_ms"`
	TrailingSilenceMs float64 `json:"trailing_silence_ms"`
	SpeechRatio       float64 `json:"speech_ratio"`
	MedianF0Hz        float64 `json:"median_f0_hz,omitempty"`
	F0IQRST           float64 `json:"f0_iqr_st,omitempty"`
	F0StdST           float64 `json:"f0_std_st,omitempty"`
	DynamicRangeDB    float64 `json:"dynamic_range_db,omitempty"`
	NaturalPauses     int     `json:"natural_pauses,omitempty"`
	SpeakerCosine     float64 `json:"speaker_cosine,omitempty"`
	CharsPerSec       float64 `json:"chars_per_sec,omitempty"`
}

// TakeScoreOptions configures gender, ECAPA speaker-cosine, and prosody gating for Best-of-N selection.
type TakeScoreOptions struct {
	TargetGender          string    // "male", "female", or ""
	Expressive            bool      // reward lively natural F0 contour & dynamic range, penalize monotone speech
	TargetSpeakerEmbed    []float32 // optional reference ECAPA embedding
	CandidateSpeakerEmbed []float32 // optional candidate ECAPA embedding
}

// MasterOptions configures optional game-dialogue mastering post-processing.
type MasterOptions struct {
	Enabled         bool
	RemoveDC        bool
	TrimSilence     bool
	TrimThresholdDB float64 // default -46 dBFS
	PadLeadMs       int     // default 35 ms
	PadTrailMs      int     // default 160 ms
	TargetLUFS      float64 // default -16.0 LUFS; 0 disables loudness gain
	PeakLimitDBFS   float64 // default -1.0 dBFS
}

// DefaultMasterOptions returns broadcast/game-dialogue friendly mastering settings.
func DefaultMasterOptions() MasterOptions {
	return MasterOptions{
		Enabled:         true,
		RemoveDC:        true,
		TrimSilence:     true,
		TrimThresholdDB: -46.0,
		PadLeadMs:       35,
		PadTrailMs:      160,
		TargetLUFS:      -16.0,
		PeakLimitDBFS:   -1.0,
	}
}

// ReadWAVMonoF32 parses a RIFF/WAVE file (PCM16 or IEEE float32, any channel count)
// and returns mono samples normalized to [-1, 1] along with its sample rate.
func ReadWAVMonoF32(path string) ([]float32, int, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, fmt.Errorf("open wav %s: %w", path, err)
	}
	defer f.Close()
	data, err := io.ReadAll(f)
	if err != nil {
		return nil, 0, fmt.Errorf("read wav %s: %w", path, err)
	}
	return DecodeWAVMonoF32(data)
}

// DecodeWAVMonoF32 decodes a RIFF/WAVE byte slice into mono float32 samples in [-1, 1].
func DecodeWAVMonoF32(data []byte) ([]float32, int, error) {
	if len(data) < 12 || string(data[0:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return nil, 0, fmt.Errorf("not a valid RIFF/WAVE file")
	}
	var (
		hasFmt        bool
		audioFormat   uint16
		numChannels   uint16
		sampleRate    uint32
		bitsPerSample uint16
		pcmData       []byte
	)
	off := 12
	for off+8 <= len(data) {
		id := string(data[off : off+4])
		size := int(binary.LittleEndian.Uint32(data[off+4 : off+8]))
		off += 8
		if size < 0 || off+size > len(data) {
			break
		}
		payload := data[off : off+size]
		switch id {
		case "fmt ":
			if size < 16 {
				return nil, 0, fmt.Errorf("truncated fmt chunk (%d bytes)", size)
			}
			audioFormat = binary.LittleEndian.Uint16(payload[0:2])
			numChannels = binary.LittleEndian.Uint16(payload[2:4])
			sampleRate = binary.LittleEndian.Uint32(payload[4:8])
			bitsPerSample = binary.LittleEndian.Uint16(payload[14:16])
			// WAVE_FORMAT_EXTENSIBLE (0xFFFE) stores subformat GUID at offset 24.
			if audioFormat == 0xFFFE && size >= 26 {
				audioFormat = binary.LittleEndian.Uint16(payload[24:26])
			}
			hasFmt = true
		case "data":
			pcmData = payload
		}
		off += size
		if size%2 == 1 {
			off++
		}
	}
	if !hasFmt {
		return nil, 0, fmt.Errorf("wav missing fmt chunk")
	}
	if pcmData == nil {
		return nil, 0, fmt.Errorf("wav missing data chunk")
	}
	if numChannels == 0 || sampleRate == 0 {
		return nil, 0, fmt.Errorf("invalid wav format: ch=%d sr=%d", numChannels, sampleRate)
	}
	ch := int(numChannels)
	invCh := float32(1.0 / float64(ch))

	switch {
	case audioFormat == 1 && bitsPerSample == 16:
		frameBytes := ch * 2
		frames := len(pcmData) / frameBytes
		out := make([]float32, frames)
		for i := 0; i < frames; i++ {
			var sum float32
			base := i * frameBytes
			for c := 0; c < ch; c++ {
				s := int16(binary.LittleEndian.Uint16(pcmData[base+c*2 : base+c*2+2]))
				sum += float32(s) / 32768.0
			}
			out[i] = sum * invCh
		}
		return out, int(sampleRate), nil
	case audioFormat == 3 && bitsPerSample == 32:
		frameBytes := ch * 4
		frames := len(pcmData) / frameBytes
		out := make([]float32, frames)
		for i := 0; i < frames; i++ {
			var sum float32
			base := i * frameBytes
			for c := 0; c < ch; c++ {
				bits := binary.LittleEndian.Uint32(pcmData[base+c*4 : base+c*4+4])
				sum += math.Float32frombits(bits)
			}
			out[i] = sum * invCh
		}
		return out, int(sampleRate), nil
	default:
		return nil, 0, fmt.Errorf("unsupported wav encoding: format=%d bits=%d (want PCM16 or float32)", audioFormat, bitsPerSample)
	}
}

// ResampleLinear resamples mono audio from srcRate to dstRate.
// When downsampling, a gentle Hann-windowed low-pass FIR suppresses aliasing.
func ResampleLinear(samples []float32, srcRate, dstRate int) []float32 {
	if len(samples) == 0 || srcRate <= 0 || dstRate <= 0 || srcRate == dstRate {
		return samples
	}
	in := samples
	if dstRate < srcRate {
		// Windowed-sinc anti-alias prefilter at 0.45 * dstRate.
		cutoff := 0.45 * float64(dstRate) / float64(srcRate)
		half := 16
		taps := make([]float64, 2*half+1)
		var norm float64
		for i := -half; i <= half; i++ {
			var h float64
			if i == 0 {
				h = 2.0 * cutoff
			} else {
				x := math.Pi * float64(i)
				h = math.Sin(2.0*cutoff*x) / x
			}
			w := 0.5 * (1.0 - math.Cos(2.0*math.Pi*float64(i+half)/float64(2*half)))
			taps[i+half] = h * w
			norm += taps[i+half]
		}
		for i := range taps {
			taps[i] /= norm
		}
		filt := make([]float32, len(samples))
		n := len(samples)
		for i := 0; i < n; i++ {
			var acc float64
			for k := -half; k <= half; k++ {
				j := i + k
				if j < 0 {
					j = 0
				} else if j >= n {
					j = n - 1
				}
				acc += float64(samples[j]) * taps[k+half]
			}
			filt[i] = float32(acc)
		}
		in = filt
	}
	ratio := float64(srcRate) / float64(dstRate)
	outLen := int(math.Round(float64(len(in)) * float64(dstRate) / float64(srcRate)))
	if outLen < 1 {
		outLen = 1
	}
	out := make([]float32, outLen)
	last := len(in) - 1
	for i := 0; i < outLen; i++ {
		pos := float64(i) * ratio
		idx := int(pos)
		if idx >= last {
			out[i] = in[last]
			continue
		}
		frac := float32(pos - float64(idx))
		out[i] = in[idx]*(1-frac) + in[idx+1]*frac
	}
	return out
}

type biquad struct {
	b0, b1, b2, a1, a2 float64
	z1, z2             float64
}

func (b *biquad) process(x float64) float64 {
	y := b.b0*x + b.z1
	b.z1 = b.b1*x - b.a1*y + b.z2
	b.z2 = b.b2*x - b.a2*y
	return y
}

// kWeightingFilters builds the ITU-R BS.1770-4 Stage 1 high-shelf + Stage 2 RLB
// high-pass biquads computed dynamically via bilinear transform for sampleRate.
func kWeightingFilters(sampleRate int) (stage1, stage2 biquad) {
	fs := float64(sampleRate)
	if fs <= 0 {
		fs = DefaultSampleRate
	}
	// Stage 1: acoustic head-model high-shelf (+4 dB around 1681.974 Hz, Q=0.707175).
	const (
		dbGain = 3.999843853973347
		f0S1   = 1681.974450955533
		qS1    = 0.7071752369554196
	)
	k1 := math.Tan(math.Pi * f0S1 / fs)
	vh := math.Pow(10.0, dbGain/20.0)
	vb := math.Pow(vh, 0.4996667741545416)
	a0 := 1.0 + k1/qS1 + k1*k1
	stage1 = biquad{
		b0: (vh + vb*k1/qS1 + k1*k1) / a0,
		b1: 2.0 * (k1*k1 - vh) / a0,
		b2: (vh - vb*k1/qS1 + k1*k1) / a0,
		a1: 2.0 * (k1*k1 - 1.0) / a0,
		a2: (1.0 - k1/qS1 + k1*k1) / a0,
	}

	// Stage 2: RLB weighting high-pass (f0=38.135 Hz, Q=0.500327).
	const (
		f0S2 = 38.13547087602444
		qS2  = 0.5003270373238773
	)
	k2 := math.Tan(math.Pi * f0S2 / fs)
	d2 := 1.0 + k2/qS2 + k2*k2
	stage2 = biquad{
		b0: 1.0 / d2,
		b1: -2.0 / d2,
		b2: 1.0 / d2,
		a1: 2.0 * (k2*k2 - 1.0) / d2,
		a2: (1.0 - k2/qS2 + k2*k2) / d2,
	}
	return stage1, stage2
}

// integratedLUFS computes ITU-R BS.1770-4 gated integrated loudness in LUFS for mono audio.
func integratedLUFS(samples []float32, sampleRate int) float64 {
	if len(samples) == 0 || sampleRate <= 0 {
		return -99.0
	}
	s1, s2 := kWeightingFilters(sampleRate)
	kw := make([]float64, len(samples))
	var totalPow float64
	for i, x := range samples {
		y := s2.process(s1.process(float64(x)))
		p := y * y
		kw[i] = p
		totalPow += p
	}
	blockLen := (sampleRate * 400) / 1000 // 400 ms
	hopLen := (sampleRate * 100) / 1000   // 100 ms (75% overlap)
	if len(kw) < blockLen || blockLen <= 0 || hopLen <= 0 {
		meanPow := totalPow / float64(len(kw))
		if meanPow <= 1e-12 {
			return -99.0
		}
		return -0.691 + 10.0*math.Log10(meanPow)
	}
	var blockPows []float64
	// Prefix sums for O(N) sliding block energy.
	prefix := make([]float64, len(kw)+1)
	for i, p := range kw {
		prefix[i+1] = prefix[i] + p
	}
	for start := 0; start+blockLen <= len(kw); start += hopLen {
		meanPow := (prefix[start+blockLen] - prefix[start]) / float64(blockLen)
		lufs := -99.0
		if meanPow > 1e-12 {
			lufs = -0.691 + 10.0*math.Log10(meanPow)
		}
		if lufs > -70.0 {
			blockPows = append(blockPows, meanPow)
		}
	}
	if len(blockPows) == 0 {
		return -99.0
	}
	var absSum float64
	for _, p := range blockPows {
		absSum += p
	}
	relGate := (-0.691 + 10.0*math.Log10(absSum/float64(len(blockPows)))) - 10.0
	var relSum float64
	relCount := 0
	for _, p := range blockPows {
		if -0.691+10.0*math.Log10(p) > relGate {
			relSum += p
			relCount++
		}
	}
	if relCount == 0 {
		return -99.0
	}
	return -0.691 + 10.0*math.Log10(relSum/float64(relCount))
}

func linToDB(x float64) float64 {
	if x <= 1e-9 {
		return -180.0
	}
	return 20.0 * math.Log10(x)
}

func dbToLin(db float64) float64 {
	return math.Pow(10.0, db/20.0)
}

// MeasureAudio computes peak, RMS, BS.1770-4 integrated LUFS, DC offset, clipping,
// and leading/trailing/overall silence ratios for mono PCM16 audio.
func MeasureAudio(pcm []int16, sampleRate int) AudioMetrics {
	if len(pcm) == 0 {
		return AudioMetrics{PeakDBFS: -180, RMSDBFS: -180, ApproxLUFS: -99}
	}
	if sampleRate <= 0 {
		sampleRate = DefaultSampleRate
	}
	fs := make([]float32, len(pcm))
	var (
		peak   float64
		sum    float64
		sumSq  float64
		clips  int
		active int
	)
	const silenceLin = 0.005 // ~ -46 dBFS
	leadIdx := len(pcm)
	lastActive := -1
	for i, s := range pcm {
		if s >= 32767 || s <= -32767 {
			clips++
		}
		v := float64(s) / 32768.0
		fs[i] = float32(v)
		av := math.Abs(v)
		if av > peak {
			peak = av
		}
		sum += v
		sumSq += v * v
		if av > silenceLin {
			active++
			if leadIdx == len(pcm) {
				leadIdx = i
			}
			lastActive = i
		}
	}
	rms := math.Sqrt(sumSq / float64(len(pcm)))
	leadMs := float64(leadIdx) * 1000.0 / float64(sampleRate)
	trailMs := float64(len(pcm)) * 1000.0 / float64(sampleRate)
	if lastActive >= 0 {
		trailMs = float64(len(pcm)-1-lastActive) * 1000.0 / float64(sampleRate)
	}
	medF0, _, f0IQR, f0Std := estimateF0ContourStats(pcm, sampleRate)
	dynDB, pauses := measureFrameDynamicsAndPauses(fs, sampleRate)
	return AudioMetrics{
		PeakDBFS:          linToDB(peak),
		RMSDBFS:           linToDB(rms),
		ApproxLUFS:        integratedLUFS(fs, sampleRate),
		DCOffset:          sum / float64(len(pcm)),
		ClippedSamples:    clips,
		LeadingSilenceMs:  leadMs,
		TrailingSilenceMs: trailMs,
		SpeechRatio:       float64(active) / float64(len(pcm)),
		MedianF0Hz:        medF0,
		F0IQRST:           f0IQR,
		F0StdST:           f0Std,
		DynamicRangeDB:    dynDB,
		NaturalPauses:     pauses,
	}
}

func measureFrameDynamicsAndPauses(samples []float32, sampleRate int) (dynamicRangeDB float64, naturalPauses int) {
	if len(samples) == 0 || sampleRate <= 0 {
		return 0, 0
	}
	frameLen := (sampleRate * 20) / 1000 // 20 ms
	if frameLen <= 0 || len(samples) < frameLen {
		return 0, 0
	}
	nFrames := len(samples) / frameLen
	const (
		activeDB = -46.0
		pauseDB  = -42.0
		minPause = 6  // 120 ms
		maxPause = 40 // 800 ms
	)
	activeRMSDB := make([]float64, 0, nFrames)
	isQuiet := make([]bool, nFrames)
	firstActive, lastActive := -1, -1
	for f := 0; f < nFrames; f++ {
		base := f * frameLen
		var sumSq float64
		for i := 0; i < frameLen; i++ {
			v := float64(samples[base+i])
			sumSq += v * v
		}
		db := linToDB(math.Sqrt(sumSq / float64(frameLen)))
		if db > activeDB {
			activeRMSDB = append(activeRMSDB, db)
			if firstActive < 0 {
				firstActive = f
			}
			lastActive = f
		}
		isQuiet[f] = db < pauseDB
	}
	if len(activeRMSDB) >= 5 {
		sort.Float64s(activeRMSDB)
		p20 := percentileSorted(activeRMSDB, 0.20)
		p90 := percentileSorted(activeRMSDB, 0.90)
		dynamicRangeDB = p90 - p20
	}
	if firstActive >= 0 && lastActive > firstActive {
		run := 0
		for f := firstActive + 1; f < lastActive; f++ {
			if isQuiet[f] {
				run++
			} else {
				if run >= minPause && run <= maxPause {
					naturalPauses++
				}
				run = 0
			}
		}
		if run >= minPause && run <= maxPause {
			naturalPauses++
		}
	}
	return dynamicRangeDB, naturalPauses
}

// MasterPCM16 applies DC removal, breath-safe silence trimming with edge fades,
// BS.1770-4 integrated LUFS makeup gain, and a smooth tanh soft-knee peak limiter.
func MasterPCM16(pcm []int16, sampleRate int, opts MasterOptions) ([]int16, AudioMetrics) {
	if len(pcm) == 0 {
		return pcm, MeasureAudio(pcm, sampleRate)
	}
	if sampleRate <= 0 {
		sampleRate = DefaultSampleRate
	}
	if !opts.Enabled {
		return pcm, MeasureAudio(pcm, sampleRate)
	}
	threshDB := opts.TrimThresholdDB
	if threshDB == 0 {
		threshDB = -46.0
	}
	peakDB := opts.PeakLimitDBFS
	if peakDB == 0 {
		peakDB = -1.0
	}
	padLead := opts.PadLeadMs
	if padLead <= 0 {
		padLead = 35
	}
	padTrail := opts.PadTrailMs
	if padTrail <= 0 {
		padTrail = 160
	}

	fs := make([]float32, len(pcm))
	var sum float64
	for i, s := range pcm {
		v := float64(s) / 32768.0
		fs[i] = float32(v)
		sum += v
	}

	// 1. Remove DC offset.
	if opts.RemoveDC {
		dc := float32(sum / float64(len(fs)))
		for i := range fs {
			fs[i] -= dc
		}
	}

	// 2. Breath-safe leading/trailing silence trim with short fades.
	if opts.TrimSilence {
		thresh := float32(dbToLin(threshDB))
		first, last := -1, -1
		for i, v := range fs {
			if v > thresh || v < -thresh {
				if first < 0 {
					first = i
				}
				last = i
			}
		}
		if first >= 0 && last >= first {
			start := first - (sampleRate*padLead)/1000
			if start < 0 {
				start = 0
			}
			end := last + 1 + (sampleRate*padTrail)/1000
			if end > len(fs) {
				end = len(fs)
			}
			fs = fs[start:end]
			fadeIn := (sampleRate * 5) / 1000
			fadeOut := (sampleRate * 10) / 1000
			if fadeIn > len(fs)/4 {
				fadeIn = len(fs) / 4
			}
			if fadeOut > len(fs)/4 {
				fadeOut = len(fs) / 4
			}
			for i := 0; i < fadeIn; i++ {
				fs[i] *= float32(0.5 * (1.0 - math.Cos(math.Pi*float64(i)/float64(fadeIn))))
			}
			for i := 0; i < fadeOut; i++ {
				j := len(fs) - 1 - i
				fs[j] *= float32(0.5 * (1.0 - math.Cos(math.Pi*float64(i)/float64(fadeOut))))
			}
		}
	}

	// 3. Integrated LUFS loudness normalization with safe gain clamp.
	if opts.TargetLUFS < 0 {
		lufs := integratedLUFS(fs, sampleRate)
		if lufs > -60.0 {
			gainDB := opts.TargetLUFS - lufs
			if gainDB > 24.0 {
				gainDB = 24.0
			} else if gainDB < -18.0 {
				gainDB = -18.0
			}
			gain := float32(dbToLin(gainDB))
			for i := range fs {
				fs[i] *= gain
			}
		}
	}

	// 4. Smooth soft-knee tanh limiter targeting PeakLimitDBFS.
	limit := dbToLin(peakDB)
	knee := 0.85 * limit
	headroom := limit - knee
	if headroom > 1e-6 {
		for i, v := range fs {
			x := float64(v)
			ax := math.Abs(x)
			if ax > knee {
				y := knee + headroom*math.Tanh((ax-knee)/headroom)
				if x < 0 {
					y = -y
				}
				fs[i] = float32(y)
			}
		}
	}

	out := float32ToPCM16(fs)
	return out, MeasureAudio(out, sampleRate)
}

// InferTargetGender detects explicit English/Spanish voice gender cues from an instruct prompt.
func InferTargetGender(instruct string) string {
	s := " " + strings.ToLower(instruct) + " "
	maleHits := 0
	femaleHits := 0
	for _, tok := range []string{" male ", "baritone", "barítono", "baritono", " bass ", "tenor", " man ", "hombre", "masculina", "masculino", "trovador", " boy ", "gentleman"} {
		if strings.Contains(s, tok) {
			maleHits++
		}
	}
	for _, tok := range []string{"female", "woman", "soprano", "mezzo", "contralto", "femenina", "femenino", "mujer", "lady", " girl "} {
		if strings.Contains(s, tok) {
			femaleHits++
		}
	}
	if maleHits > 0 && femaleHits == 0 {
		return "male"
	}
	if femaleHits > 0 && maleHits == 0 {
		return "female"
	}
	return ""
}

func cosineSimilarityF32(a, b []float32) float64 {
	if len(a) == 0 || len(a) != len(b) {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		fa := float64(a[i])
		fb := float64(b[i])
		dot += fa * fb
		na += fa * fa
		nb += fb * fb
	}
	if na <= 1e-12 || nb <= 1e-12 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

// ScoreTake ranks candidate TTS takes higher when EOS is reached cleanly,
// audio is unclipped, silence is balanced, and speaking rate is natural.
func ScoreTake(text string, stats SynthesisStats, metrics AudioMetrics) float64 {
	return ScoreTakeWithOptions(text, stats, &metrics, TakeScoreOptions{})
}

// ScoreTakeWithOptions extends ScoreTake with median-F0 gender gating and ECAPA speaker-cosine scoring.
func ScoreTakeWithOptions(text string, stats SynthesisStats, metrics *AudioMetrics, opts TakeScoreOptions) float64 {
	score := 100.0
	if !stats.ReachedEOS {
		score -= 40.0
	}
	if metrics.ClippedSamples > 0 {
		score -= float64(minInt(metrics.ClippedSamples, 200)) * 0.25
	}
	if metrics.ApproxLUFS < -38.0 {
		score -= (-38.0 - metrics.ApproxLUFS) * 1.5
	}
	if metrics.SpeechRatio < 0.35 {
		score -= (0.35 - metrics.SpeechRatio) * 60.0
	}
	dur := stats.DurationSeconds
	if dur <= 0 && stats.SampleRate > 0 {
		dur = float64(stats.Samples) / float64(stats.SampleRate)
	}
	nChars := len([]rune(text))
	if dur > 0.25 && nChars > 0 {
		cps := float64(nChars) / dur
		// Ideal conversational/dramatic rate: ~10-19 chars/sec.
		if cps < 6.0 {
			score -= (6.0 - cps) * 6.0
		} else if cps > 25.0 {
			score -= (cps - 25.0) * 4.0
		}
	}
	switch strings.ToLower(strings.TrimSpace(opts.TargetGender)) {
	case "male":
		if metrics.MedianF0Hz > 175.0 {
			score -= 55.0
		} else if metrics.MedianF0Hz > 160.0 {
			score -= 15.0
		}
	case "female":
		if metrics.MedianF0Hz > 0 && metrics.MedianF0Hz < 155.0 {
			score -= 55.0
		} else if metrics.MedianF0Hz >= 155.0 && metrics.MedianF0Hz < 168.0 {
			score -= 15.0
		}
	}
	if len(opts.TargetSpeakerEmbed) > 0 && len(opts.TargetSpeakerEmbed) == len(opts.CandidateSpeakerEmbed) {
		cos := cosineSimilarityF32(opts.TargetSpeakerEmbed, opts.CandidateSpeakerEmbed)
		metrics.SpeakerCosine = cos
		score += 45.0 * cos
		if cos < 0.65 {
			score -= 35.0
		}
	}
	if opts.Expressive {
		// Reward lively human pitch contour and natural volume dynamics; penalize flat robotic delivery.
		if metrics.F0IQRST > 0 {
			switch {
			case metrics.F0IQRST < 2.2:
				score -= (2.2 - metrics.F0IQRST) * 12.0 // up to ~ -25 for flat pitch
			case metrics.F0IQRST >= 2.6 && metrics.F0IQRST <= 7.0:
				score += math.Min(18.0, (metrics.F0IQRST-2.2)*5.0)
			case metrics.F0IQRST > 7.0 && metrics.F0IQRST <= 11.0:
				score += 18.0 - (metrics.F0IQRST-7.0)*2.5
			case metrics.F0IQRST > 11.0:
				score -= math.Min(20.0, (metrics.F0IQRST-11.0)*4.0) // penalize chaotic pitch glitches
			}
		}
		if metrics.DynamicRangeDB > 0 {
			switch {
			case metrics.DynamicRangeDB < 4.5:
				score -= (4.5 - metrics.DynamicRangeDB) * 3.5 // up to ~ -15 for flat loudness
			case metrics.DynamicRangeDB >= 5.5 && metrics.DynamicRangeDB <= 14.0:
				score += math.Min(12.0, (metrics.DynamicRangeDB-4.5)*2.0)
			case metrics.DynamicRangeDB > 14.0 && metrics.DynamicRangeDB <= 20.0:
				score += 12.0 - (metrics.DynamicRangeDB-14.0)*0.8
			case metrics.DynamicRangeDB > 20.0:
				score -= math.Min(10.0, (metrics.DynamicRangeDB-20.0)*1.5)
			}
		}
	}
	return score
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
