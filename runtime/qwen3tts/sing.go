package qwen3tts

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
)

// MelodyNote represents a single musical note (or rest when FreqHz == 0) in beats.
type MelodyNote struct {
	FreqHz float64
	Beats  float64
}

// SingOptions configures formant-preserving TD-PSOLA singing pitch retargeting.
type SingOptions struct {
	Melody           []MelodyNote
	BPM              float64 // default 72
	VibratoHz        float64 // default 5.3 Hz
	VibratoSemitones float64 // default 0.22 semitones
	PortamentoMs     float64 // default 65 ms
	PitchBlend       float64 // 0..1 blend toward target pitch (default 0.92)
	MinRatio         float64 // default 0.62 (~ -8 semitones)
	MaxRatio         float64 // default 1.68 (~ +9 semitones)
}

var semitoneOffsets = map[byte]int{
	'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11,
}

// ParseMelody parses comma- or space-separated notes like
// "D4:2, F4:2, G4:2, A4:3, R:1, D4:4" into equal-temperament MelodyNote slices.
func ParseMelody(spec string) ([]MelodyNote, error) {
	cleaned := strings.ReplaceAll(spec, ",", " ")
	fields := strings.Fields(cleaned)
	if len(fields) == 0 {
		return nil, fmt.Errorf("melody specification is empty")
	}
	notes := make([]MelodyNote, 0, len(fields))
	for _, tok := range fields {
		notePart := tok
		beats := 1.0
		if idx := strings.IndexByte(tok, ':'); idx >= 0 {
			notePart = tok[:idx]
			b, err := strconv.ParseFloat(tok[idx+1:], 64)
			if err != nil || b <= 0 || math.IsNaN(b) || math.IsInf(b, 0) {
				return nil, fmt.Errorf("invalid beat duration in %q", tok)
			}
			beats = b
		}
		upper := strings.ToUpper(strings.TrimSpace(notePart))
		if upper == "R" || upper == "-" || upper == "REST" {
			notes = append(notes, MelodyNote{FreqHz: 0, Beats: beats})
			continue
		}
		if len(upper) < 2 {
			return nil, fmt.Errorf("invalid note %q", tok)
		}
		semi, ok := semitoneOffsets[upper[0]]
		if !ok {
			return nil, fmt.Errorf("invalid pitch class in %q", tok)
		}
		pos := 1
		if pos < len(upper) && (upper[pos] == '#' || upper[pos] == 'B') {
			if upper[pos] == '#' {
				semi++
			} else {
				semi--
			}
			pos++
		}
		oct, err := strconv.Atoi(upper[pos:])
		if err != nil || oct < 1 || oct > 7 {
			return nil, fmt.Errorf("invalid octave in %q (want 1..7)", tok)
		}
		midi := (oct+1)*12 + semi
		freq := 440.0 * math.Pow(2.0, float64(midi-69)/12.0)
		notes = append(notes, MelodyNote{FreqHz: freq, Beats: beats})
	}
	return notes, nil
}

// yinFramePitch runs the YIN difference estimator on one window of samples.
// Returns (f0Hz, true) if confidently voiced, else (0, false).
func yinFramePitch(frame []float64, sampleRate int, minLag, maxLag int, threshold float64) (float64, bool) {
	half := len(frame) / 2
	if maxLag >= half {
		maxLag = half - 1
	}
	if minLag < 2 {
		minLag = 2
	}
	if maxLag <= minLag {
		return 0, false
	}
	// Energy gate: skip near-silent frames (< -42 dBFS RMS).
	var sumSq float64
	for _, x := range frame {
		sumSq += x * x
	}
	if math.Sqrt(sumSq/float64(len(frame))) < 0.008 {
		return 0, false
	}

	cmnd := make([]float64, maxLag+1)
	cmnd[0] = 1.0
	var running float64
	for tau := 1; tau <= maxLag; tau++ {
		var d float64
		for j := 0; j < half; j++ {
			diff := frame[j] - frame[j+tau]
			d += diff * diff
		}
		running += d
		if running > 1e-12 {
			cmnd[tau] = d * float64(tau) / running
		} else {
			cmnd[tau] = 1.0
		}
	}

	bestTau := -1
	for tau := minLag; tau < maxLag; tau++ {
		if cmnd[tau] < threshold {
			for tau+1 < maxLag && cmnd[tau+1] < cmnd[tau] {
				tau++
			}
			bestTau = tau
			break
		}
	}
	if bestTau < 0 {
		return 0, false
	}

	// Parabolic interpolation around bestTau.
	better := float64(bestTau)
	if bestTau > minLag && bestTau < maxLag {
		s0 := cmnd[bestTau-1]
		s1 := cmnd[bestTau]
		s2 := cmnd[bestTau+1]
		denom := 2.0 * (2.0*s1 - s2 - s0)
		if math.Abs(denom) > 1e-9 {
			delta := (s2 - s0) / denom
			if delta > -1 && delta < 1 {
				better = float64(bestTau) + delta
			}
		}
	}
	if better <= 0 {
		return 0, false
	}
	return float64(sampleRate) / better, true
}

// EstimateMedianF0Hz estimates the median fundamental frequency (Hz) and voiced ratio
// of mono PCM16 speech/singing using YIN (40 ms window, 20 ms hop, 60–400 Hz range).
func EstimateMedianF0Hz(pcm []int16, sampleRate int) (medianF0 float64, voicedRatio float64) {
	med, vr, _, _ := estimateF0ContourStats(pcm, sampleRate)
	return med, vr
}

// estimateF0ContourStats computes median F0 (Hz), voiced ratio, interquartile range (semitones),
// and standard deviation (semitones) across voiced frames in one YIN pass.
func estimateF0ContourStats(pcm []int16, sampleRate int) (medianF0, voicedRatio, iqrST, stdST float64) {
	if len(pcm) == 0 || sampleRate <= 0 {
		return 0, 0, 0, 0
	}
	win := (sampleRate * 40) / 1000
	hop := (sampleRate * 20) / 1000
	if win < 64 || hop < 16 || len(pcm) < win {
		return 0, 0, 0, 0
	}
	minLag := sampleRate / 400
	maxLag := sampleRate / 60
	frame := make([]float64, win)
	var pitches []float64
	speechFrames := 0

	for start := 0; start+win <= len(pcm); start += hop {
		var sumSq float64
		for i := 0; i < win; i++ {
			v := float64(pcm[start+i]) / 32768.0
			frame[i] = v
			sumSq += v * v
		}
		if math.Sqrt(sumSq/float64(win)) < 0.008 {
			continue
		}
		speechFrames++
		if f0, ok := yinFramePitch(frame, sampleRate, minLag, maxLag, 0.15); ok {
			pitches = append(pitches, f0)
		}
	}
	if speechFrames == 0 || len(pitches) == 0 {
		return 0, 0, 0, 0
	}
	sort.Float64s(pitches)
	mid := len(pitches) / 2
	if len(pitches)%2 == 0 {
		medianF0 = 0.5 * (pitches[mid-1] + pitches[mid])
	} else {
		medianF0 = pitches[mid]
	}
	voicedRatio = float64(len(pitches)) / float64(speechFrames)
	if len(pitches) >= 4 && medianF0 > 0 {
		sts := make([]float64, len(pitches))
		var sum float64
		for i, f := range pitches {
			st := 12.0 * math.Log2(f/medianF0)
			sts[i] = st
			sum += st
		}
		p25 := percentileSorted(sts, 0.25)
		p75 := percentileSorted(sts, 0.75)
		iqrST = p75 - p25
		mean := sum / float64(len(sts))
		var varSum float64
		for _, st := range sts {
			d := st - mean
			varSum += d * d
		}
		stdST = math.Sqrt(varSum / float64(len(sts)))
	}
	return medianF0, voicedRatio, iqrST, stdST
}

func percentileSorted(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	if len(sorted) == 1 || p <= 0 {
		return sorted[0]
	}
	if p >= 1 {
		return sorted[len(sorted)-1]
	}
	idx := p * float64(len(sorted)-1)
	lo := int(math.Floor(idx))
	hi := int(math.Ceil(idx))
	if lo == hi {
		return sorted[lo]
	}
	frac := idx - float64(lo)
	return sorted[lo]*(1-frac) + sorted[hi]*frac
}

func medianFilter5(vals []float64, voiced []bool) {
	n := len(vals)
	out := make([]float64, n)
	copy(out, vals)
	buf := make([]float64, 0, 5)
	for i := 0; i < n; i++ {
		if !voiced[i] {
			continue
		}
		buf = buf[:0]
		for j := i - 2; j <= i+2; j++ {
			if j >= 0 && j < n && voiced[j] && vals[j] > 0 {
				buf = append(buf, vals[j])
			}
		}
		if len(buf) >= 3 {
			sort.Float64s(buf)
			out[i] = buf[len(buf)/2]
		}
	}
	copy(vals, out)
}

// RetargetSingingPCM16 applies formant-preserving TD-PSOLA pitch-contour retargeting
// so spoken/chanted speech follows opts.Melody with smooth portamento and vibrato.
func RetargetSingingPCM16(pcm []int16, sampleRate int, opts SingOptions) ([]int16, error) {
	if len(pcm) == 0 {
		return pcm, nil
	}
	if len(opts.Melody) == 0 {
		return nil, fmt.Errorf("singing melody is empty")
	}
	if sampleRate <= 0 {
		sampleRate = DefaultSampleRate
	}
	if opts.BPM <= 0 {
		opts.BPM = 72.0
	}
	if opts.VibratoHz <= 0 {
		opts.VibratoHz = 5.3
	}
	if opts.VibratoSemitones < 0 {
		opts.VibratoSemitones = 0
	}
	if opts.PortamentoMs <= 0 {
		opts.PortamentoMs = 65.0
	}
	if opts.PitchBlend <= 0 {
		opts.PitchBlend = 0.92
	}
	if opts.PitchBlend > 1 {
		opts.PitchBlend = 1
	}
	if opts.MinRatio <= 0 {
		opts.MinRatio = 0.62
	}
	if opts.MaxRatio <= 0 {
		opts.MaxRatio = 1.68
	}

	x := make([]float64, len(pcm))
	for i, s := range pcm {
		x[i] = float64(s) / 32768.0
	}

	// 1. Frame-wise YIN pitch tracking (35 ms window, 10 ms hop).
	win := (sampleRate * 35) / 1000
	hop := (sampleRate * 10) / 1000
	if win < 64 || hop < 16 || len(x) < win {
		return pcm, nil
	}
	nFrames := (len(x)-win)/hop + 1
	f0s := make([]float64, nFrames)
	voiced := make([]bool, nFrames)
	minLag := sampleRate / 480
	maxLag := sampleRate / 60
	var voicedPitches []float64
	for f := 0; f < nFrames; f++ {
		start := f * hop
		if hz, ok := yinFramePitch(x[start:start+win], sampleRate, minLag, maxLag, 0.18); ok {
			f0s[f] = hz
			voiced[f] = true
			voicedPitches = append(voicedPitches, hz)
		}
	}
	if len(voicedPitches) == 0 {
		return pcm, nil
	}
	medianFilter5(f0s, voiced)

	// Compute speaker median F0 and melody median F0 for automatic octave-folding.
	sort.Float64s(voicedPitches)
	spkMedF0 := voicedPitches[len(voicedPitches)/2]
	var melPitches []float64
	totalBeats := 0.0
	for _, n := range opts.Melody {
		totalBeats += n.Beats
		if n.FreqHz > 0 {
			melPitches = append(melPitches, n.FreqHz)
		}
	}
	if totalBeats <= 0 || len(melPitches) == 0 {
		return pcm, nil
	}
	sort.Float64s(melPitches)
	melMedF0 := melPitches[len(melPitches)/2]
	// Only octave-fold when the melody center sits more than ~8 semitones away from the speaker.
	logRatio := math.Log2(spkMedF0 / melMedF0)
	octShift := 0.0
	if math.Abs(logRatio) > 0.65 {
		octShift = math.Round(logRatio)
	}
	octScale := math.Pow(2.0, octShift)

	// Cumulative beat boundaries for fast lookup.
	beatStarts := make([]float64, len(opts.Melody))
	acc := 0.0
	for i, n := range opts.Melody {
		beatStarts[i] = acc
		acc += n.Beats
	}

	// Find active voiced span [firstVoiced..lastVoiced] in samples.
	firstF, lastF := -1, -1
	for f, v := range voiced {
		if v {
			if firstF < 0 {
				firstF = f
			}
			lastF = f
		}
	}
	firstS := firstF * hop
	lastS := lastF*hop + win
	if lastS > len(x) {
		lastS = len(x)
	}
	spanLen := float64(lastS - firstS)
	if spanLen <= 1 {
		return pcm, nil
	}

	f0AtSample := func(idx int) (float64, bool) {
		f := (idx - win/2) / hop
		if f < 0 {
			f = 0
		} else if f >= nFrames {
			f = nFrames - 1
		}
		if !voiced[f] {
			return 0, false
		}
		return f0s[f], true
	}

	targetF0AtSample := func(idx int) (float64, bool) {
		if idx < firstS || idx > lastS {
			return 0, false
		}
		beatPos := (float64(idx-firstS) / spanLen) * totalBeats
		if beatPos >= totalBeats {
			beatPos = totalBeats - 1e-6
		}
		ni := len(opts.Melody) - 1
		for i := 0; i < len(opts.Melody); i++ {
			if beatPos < beatStarts[i]+opts.Melody[i].Beats {
				ni = i
				break
			}
		}
		cur := opts.Melody[ni]
		if cur.FreqHz <= 0 {
			return 0, false
		}
		freq := cur.FreqHz * octScale

		// Smooth cosine portamento from previous voiced note.
		noteDurSec := (cur.Beats / totalBeats) * (spanLen / float64(sampleRate))
		posInNoteSec := ((beatPos - beatStarts[ni]) / totalBeats) * (spanLen / float64(sampleRate))
		portSec := opts.PortamentoMs / 1000.0
		if ni > 0 && opts.Melody[ni-1].FreqHz > 0 && portSec > 0 && posInNoteSec < portSec {
			prevFreq := opts.Melody[ni-1].FreqHz * octScale
			alpha := 0.5 * (1.0 - math.Cos(math.Pi*posInNoteSec/portSec))
			freq = math.Exp(math.Log(prevFreq)*(1-alpha) + math.Log(freq)*alpha)
		}

		// Delayed-onset singing vibrato rising over 160 ms into held notes.
		if opts.VibratoSemitones > 0 && noteDurSec > 0.25 {
			vibRise := math.Min(1.0, math.Max(0.0, (posInNoteSec-0.08)/0.16))
			tSec := float64(idx) / float64(sampleRate)
			semiOff := opts.VibratoSemitones * vibRise * math.Sin(2.0*math.Pi*opts.VibratoHz*tSec)
			freq *= math.Pow(2.0, semiOff/12.0)
		}
		return freq, true
	}

	// 2. Group contiguous voiced frames into segments.
	type seg struct{ start, end int }
	var segs []seg
	inSeg := false
	sStart := 0
	for f := 0; f < nFrames; f++ {
		if voiced[f] && !inSeg {
			inSeg = true
			sStart = f * hop
		} else if !voiced[f] && inSeg {
			inSeg = false
			sEnd := (f-1)*hop + win/2
			if sEnd > len(x) {
				sEnd = len(x)
			}
			if sEnd-sStart > sampleRate/50 {
				segs = append(segs, seg{sStart, sEnd})
			}
		}
	}
	if inSeg {
		sEnd := len(x)
		if sEnd-sStart > sampleRate/50 {
			segs = append(segs, seg{sStart, sEnd})
		}
	}

	// Start output as a copy of input (unvoiced/consonants remain untouched).
	out := make([]float64, len(x))
	copy(out, x)
	xfadeLen := (sampleRate * 8) / 1000 // 8 ms edge blend

	for _, sg := range segs {
		// 3. Extract pitch marks snapped to local positive-energy peak inside [sg.start..sg.end).
		var marks []int
		pos := sg.start
		for pos < sg.end {
			f0, ok := f0AtSample(pos)
			if !ok || f0 <= 0 {
				f0 = spkMedF0
			}
			t0 := float64(sampleRate) / f0
			rad := int(math.Max(4.0, 0.25*t0))
			lo := pos - rad
			if lo < sg.start {
				lo = sg.start
			}
			hi := pos + rad
			if hi >= sg.end {
				hi = sg.end - 1
			}
			bestIdx := pos
			if bestIdx >= sg.end {
				bestIdx = sg.end - 1
			}
			bestVal := x[bestIdx]
			for j := lo; j <= hi; j++ {
				if x[j] > bestVal {
					bestVal = x[j]
					bestIdx = j
				}
			}
			if len(marks) == 0 || bestIdx > marks[len(marks)-1]+int(0.45*t0) {
				marks = append(marks, bestIdx)
			}
			next := bestIdx + int(math.Round(t0))
			if next <= pos {
				next = pos + int(math.Max(8.0, t0))
			}
			pos = next
		}
		if len(marks) < 3 {
			continue
		}

		// 4. Formant-preserving TD-PSOLA overlap-add with Hann energy normalization.
		segLen := sg.end - sg.start
		synBuf := make([]float64, segLen)
		winSum := make([]float64, segLen)
		sPos := float64(sg.start)
		mi := 0
		for int(sPos) < sg.end {
			sIdx := int(math.Round(sPos))
			fOrig, ok := f0AtSample(sIdx)
			if !ok || fOrig <= 0 {
				fOrig = spkMedF0
			}
			fOut := fOrig
			if fTgt, hasTgt := targetF0AtSample(sIdx); hasTgt && fTgt > 0 {
				blend := math.Exp(math.Log(fOrig)*(1-opts.PitchBlend) + math.Log(fTgt)*opts.PitchBlend)
				ratio := blend / fOrig
				if ratio < opts.MinRatio {
					ratio = opts.MinRatio
				} else if ratio > opts.MaxRatio {
					ratio = opts.MaxRatio
				}
				fOut = fOrig * ratio
			}
			tSyn := float64(sampleRate) / fOut

			// Advance nearest analysis pitch mark monotonically.
			for mi+1 < len(marks) && math.Abs(float64(marks[mi+1]-sIdx)) < math.Abs(float64(marks[mi]-sIdx)) {
				mi++
			}
			m := marks[mi]
			tAna := tSyn
			if mi > 0 && mi+1 < len(marks) {
				tAna = 0.5 * float64(marks[mi+1]-marks[mi-1])
			} else if mi+1 < len(marks) {
				tAna = float64(marks[mi+1] - marks[mi])
			} else if mi > 0 {
				tAna = float64(marks[mi] - marks[mi-1])
			}
			// Keep grain width matched to min/max period so pitch-up never smears adjacent formants.
			halfW := int(math.Round(math.Max(16.0, math.Min(tAna, tSyn*1.15))))
			wLen := 2*halfW + 1
			for k := -halfW; k <= halfW; k++ {
				dst := sIdx + k - sg.start
				src := m + k
				if dst < 0 || dst >= segLen || src < 0 || src >= len(x) {
					continue
				}
				w := 0.5 * (1.0 - math.Cos(2.0*math.Pi*float64(k+halfW)/float64(wLen-1)))
				synBuf[dst] += x[src] * w
				winSum[dst] += w
			}
			sPos += tSyn
		}

		// Normalize and crossfade cleanly into unvoiced borders.
		for i := 0; i < segLen; i++ {
			val := x[sg.start+i]
			if winSum[i] > 1e-4 {
				val = synBuf[i] / winSum[i]
			}
			blend := 1.0
			if i < xfadeLen {
				blend = 0.5 * (1.0 - math.Cos(math.Pi*float64(i)/float64(xfadeLen)))
			} else if segLen-1-i < xfadeLen {
				blend = 0.5 * (1.0 - math.Cos(math.Pi*float64(segLen-1-i)/float64(xfadeLen)))
			}
			out[sg.start+i] = x[sg.start+i]*(1-blend) + val*blend
		}
	}

	res := make([]int16, len(out))
	for i, v := range out {
		if v > 1 {
			v = 1
		} else if v < -1 {
			v = -1
		}
		res[i] = int16(math.Round(v * 32767.0))
	}
	return res, nil
}
