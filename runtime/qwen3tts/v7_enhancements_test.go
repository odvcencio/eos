package qwen3tts

import (
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func synthHarmonicWave(sr int, durSec, f0 float64) []int16 {
	n := int(float64(sr) * durSec)
	pcm := make([]int16, n)
	for i := 0; i < n; i++ {
		t := float64(i) / float64(sr)
		// Warm harmonic glottal-like spectrum.
		v := 0.50*math.Sin(2*math.Pi*f0*t) +
			0.25*math.Sin(2*math.Pi*2*f0*t) +
			0.12*math.Sin(2*math.Pi*3*f0*t) +
			0.06*math.Sin(2*math.Pi*4*f0*t)
		pcm[i] = int16(math.Round(v * 0.6 * 32767.0))
	}
	return pcm
}

func TestParseMelody(t *testing.T) {
	notes, err := ParseMelody("D4:2, F4:1.5, R:0.5, G#4:2, Bb3")
	if err != nil {
		t.Fatalf("ParseMelody: %v", err)
	}
	if len(notes) != 5 {
		t.Fatalf("expected 5 notes, got %d", len(notes))
	}
	if math.Abs(notes[0].FreqHz-293.6648) > 0.05 || notes[0].Beats != 2 {
		t.Fatalf("unexpected D4: %+v", notes[0])
	}
	if notes[2].FreqHz != 0 || notes[2].Beats != 0.5 {
		t.Fatalf("expected rest R:0.5, got %+v", notes[2])
	}
	if math.Abs(notes[4].FreqHz-233.0819) > 0.05 || notes[4].Beats != 1 {
		t.Fatalf("unexpected Bb3: %+v", notes[4])
	}
	if _, err := ParseMelody("Q9:1"); err == nil {
		t.Fatalf("expected error on invalid pitch class")
	}
}

func TestEstimateMedianF0Hz(t *testing.T) {
	const sr = 24000
	male := synthHarmonicWave(sr, 0.8, 120.0)
	fM, vM := EstimateMedianF0Hz(male, sr)
	if vM < 0.8 || math.Abs(fM-120.0) > 3.0 {
		t.Fatalf("male F0=%.2f Hz voiced=%.2f (want ~120 Hz)", fM, vM)
	}
	female := synthHarmonicWave(sr, 0.8, 220.0)
	fF, vF := EstimateMedianF0Hz(female, sr)
	if vF < 0.8 || math.Abs(fF-220.0) > 3.0 {
		t.Fatalf("female F0=%.2f Hz voiced=%.2f (want ~220 Hz)", fF, vF)
	}
}

func TestInferTargetGenderAndGatedScore(t *testing.T) {
	if g := InferTargetGender("Voz masculina fría de barítono"); g != "male" {
		t.Fatalf("got %q want male", g)
	}
	if g := InferTargetGender("Ethereal young woman mezzo-soprano"); g != "female" {
		t.Fatalf("got %q want female", g)
	}
	if g := InferTargetGender("Neutral narrator"); g != "" {
		t.Fatalf("got %q want empty", g)
	}

	st := SynthesisStats{ReachedEOS: true, DurationSeconds: 5.0, Samples: 120000, SampleRate: 24000}
	mGood := AudioMetrics{ApproxLUFS: -16, SpeechRatio: 0.72, MedianF0Hz: 118}
	mDrift := AudioMetrics{ApproxLUFS: -16, SpeechRatio: 0.72, MedianF0Hz: 215}
	sGood := ScoreTakeWithOptions("A deep ominous line of dialogue.", st, &mGood, TakeScoreOptions{TargetGender: "male"})
	sDrift := ScoreTakeWithOptions("A deep ominous line of dialogue.", st, &mDrift, TakeScoreOptions{TargetGender: "male"})
	if sGood <= sDrift+40 {
		t.Fatalf("expected strong male gender gate margin: good=%.2f drift=%.2f", sGood, sDrift)
	}

	ref := []float32{1, 0, 0}
	same := []float32{0.95, 0.05, 0}
	diff := []float32{0.1, 0.99, 0}
	mSame := mGood
	mDiff := mGood
	scSame := ScoreTakeWithOptions("Hello.", st, &mSame, TakeScoreOptions{TargetSpeakerEmbed: ref, CandidateSpeakerEmbed: same})
	scDiff := ScoreTakeWithOptions("Hello.", st, &mDiff, TakeScoreOptions{TargetSpeakerEmbed: ref, CandidateSpeakerEmbed: diff})
	if scSame <= scDiff+40 || mSame.SpeakerCosine < 0.9 {
		t.Fatalf("expected speaker cosine gate: same=%.2f (cos=%.3f) diff=%.2f (cos=%.3f)", scSame, mSame.SpeakerCosine, scDiff, mDiff.SpeakerCosine)
	}
}

func TestRetargetSingingPCM16(t *testing.T) {
	const sr = 24000
	in := synthHarmonicWave(sr, 1.0, 200.0)
	melody, err := ParseMelody("D4:4") // 293.66 Hz
	if err != nil {
		t.Fatalf("ParseMelody: %v", err)
	}
	out, err := RetargetSingingPCM16(in, sr, SingOptions{
		Melody:           melody,
		BPM:              72,
		VibratoSemitones: 0.0,
		PitchBlend:       1.0,
	})
	if err != nil {
		t.Fatalf("RetargetSingingPCM16: %v", err)
	}
	if math.Abs(float64(len(out)-len(in)))/float64(len(in)) > 0.02 {
		t.Fatalf("duration drifted: %d -> %d", len(in), len(out))
	}
	fOut, voiced := EstimateMedianF0Hz(out, sr)
	if voiced < 0.5 || math.Abs(fOut-293.66)/293.66 > 0.05 {
		t.Fatalf("expected retargeted F0 ~293.66 Hz, got %.2f Hz (voiced=%.2f)", fOut, voiced)
	}
	m := MeasureAudio(out, sr)
	if m.ClippedSamples != 0 {
		t.Fatalf("expected 0 clips, got %d", m.ClippedSamples)
	}
}

func TestAuditionHTTPHandler(t *testing.T) {
	dir := t.TempDir()
	wav := EncodeWAVPCM16(synthHarmonicWave(24000, 0.2, 440.0), 24000)
	if err := os.WriteFile(filepath.Join(dir, "sample.wav"), wav, 0o644); err != nil {
		t.Fatalf("write sample: %v", err)
	}
	h := AuditionHTTPHandler(dir)

	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/", nil))
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "/audio/sample.wav") {
		t.Fatalf("GET / unexpected: code=%d body=%q", rec.Code, rec.Body.String())
	}

	rec2 := httptest.NewRecorder()
	h.ServeHTTP(rec2, httptest.NewRequest(http.MethodGet, "/audio/sample.wav", nil))
	if rec2.Code != http.StatusOK || rec2.Header().Get("Content-Type") != "audio/wav" || rec2.Body.Len() != len(wav) {
		t.Fatalf("GET /audio/sample.wav unexpected: code=%d ct=%q len=%d", rec2.Code, rec2.Header().Get("Content-Type"), rec2.Body.Len())
	}

	rec3 := httptest.NewRecorder()
	h.ServeHTTP(rec3, httptest.NewRequest(http.MethodGet, "/audio/..secret.wav", nil))
	if rec3.Code != http.StatusBadRequest {
		t.Fatalf("expected path traversal blocked (400), got %d", rec3.Code)
	}
}

func TestCodec12HzEncoderPyTorchParity(t *testing.T) {
	refPath := os.Getenv("EOS_CODEC_ENC_PARITY_REF")
	wavPath := os.Getenv("EOS_CODEC_ENC_PARITY_WAV")
	modelDir := os.Getenv("EOS_CODEC_ENC_PARITY_MODEL")
	if refPath == "" || wavPath == "" || modelDir == "" {
		t.Skip("set EOS_CODEC_ENC_PARITY_REF, EOS_CODEC_ENC_PARITY_WAV, EOS_CODEC_ENC_PARITY_MODEL to run live 12Hz encoder parity test")
	}
	raw, err := os.ReadFile(refPath)
	if err != nil {
		t.Fatalf("read ref: %v", err)
	}
	var ref struct {
		Frames        int       `json:"frames"`
		NumQuantizers int       `json:"num_quantizers"`
		Codes         [][]int32 `json:"codes"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatalf("parse ref: %v", err)
	}
	eng, err := LoadEngine(modelDir, QuantQ8)
	if err != nil {
		t.Fatalf("LoadEngine: %v", err)
	}
	defer eng.Close()
	if !eng.HasCodecEncoder() {
		t.Fatalf("expected 0.6B-Base to load CodecEncoder weights")
	}
	codes, frames, err := eng.ExtractRefCodesFromWAV(wavPath)
	if err != nil {
		t.Fatalf("ExtractRefCodesFromWAV: %v", err)
	}
	if frames != ref.Frames {
		t.Fatalf("frame count mismatch: got %d want %d", frames, ref.Frames)
	}
	nQ := ref.NumQuantizers
	total := frames * nQ
	matched := 0
	semMatched := 0
	for f := 0; f < frames; f++ {
		if codes[f*nQ] == ref.Codes[f][0] {
			semMatched++
		}
		for q := 0; q < nQ; q++ {
			if codes[f*nQ+q] == ref.Codes[f][q] {
				matched++
			}
		}
	}
	pct := 100.0 * float64(matched) / float64(total)
	semPct := 100.0 * float64(semMatched) / float64(frames)
	t.Logf("12Hz CodecEncoder parity: frames=%d nQ=%d exact_match=%d/%d (%.2f%%) sem_q0=%.2f%%",
		frames, nQ, matched, total, pct, semPct)
	t.Logf("frame0 go=%v", codes[:nQ])
	t.Logf("frame0 pt=%v", ref.Codes[0])
	if pct < 98.0 {
		t.Fatalf("12Hz CodecEncoder parity below 98%%: %.2f%%", pct)
	}
}
