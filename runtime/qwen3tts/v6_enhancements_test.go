package qwen3tts

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"testing"
)

func TestMasterAndMeasureAudio(t *testing.T) {
	const sr = 24000
	// Build a 1.5s clip: 200ms silence + 1s 1kHz sine at -22 dBFS with DC offset + 300ms silence.
	lead := sr / 5
	body := sr
	trail := (sr * 3) / 10
	pcm := make([]int16, lead+body+trail)
	amp := dbToLin(-22.0)
	const dc = 0.04
	for i := 0; i < len(pcm); i++ {
		v := dc
		if i >= lead && i < lead+body {
			v += amp * math.Sin(2*math.Pi*1000.0*float64(i-lead)/float64(sr))
		}
		pcm[i] = int16(math.Round(v * 32767.0))
	}

	raw := MeasureAudio(pcm, sr)
	if math.Abs(raw.DCOffset-dc) > 0.002 {
		t.Fatalf("expected DC offset ~%.3f, got %.5f", dc, raw.DCOffset)
	}
	if raw.ApproxLUFS >= -19.0 {
		t.Fatalf("expected unmastered loudness below -19 LUFS, got %.2f", raw.ApproxLUFS)
	}

	opts := DefaultMasterOptions()
	opts.TargetLUFS = -16.0
	opts.PeakLimitDBFS = -1.0
	mastered, m := MasterPCM16(pcm, sr, opts)

	if len(mastered) >= len(pcm) {
		t.Fatalf("expected silence trim to shorten clip (%d -> %d)", len(pcm), len(mastered))
	}
	if math.Abs(m.DCOffset) > 0.002 {
		t.Fatalf("expected DC offset removed, got %.5f", m.DCOffset)
	}
	if math.Abs(m.ApproxLUFS-(-16.0)) > 1.2 {
		t.Fatalf("expected mastered LUFS ~-16.0, got %.2f", m.ApproxLUFS)
	}
	if m.PeakDBFS > -0.95 {
		t.Fatalf("expected peak <= -1.0 dBFS, got %.2f", m.PeakDBFS)
	}
	if m.ClippedSamples != 0 {
		t.Fatalf("expected 0 clipped samples, got %d", m.ClippedSamples)
	}
	if m.LeadingSilenceMs > 50 || m.TrailingSilenceMs > 180 {
		t.Fatalf("unexpected remaining silence after breath-safe trim: lead=%.1f trail=%.1f", m.LeadingSilenceMs, m.TrailingSilenceMs)
	}
}

func TestDecodeWAVWithExtraChunks(t *testing.T) {
	// Build a valid PCM16 stereo WAV with a JUNK chunk inserted before data.
	sr := uint32(16000)
	ch := uint16(2)
	frames := 4
	dataBytes := frames * int(ch) * 2
	junk := []byte("ABCD")
	buf := make([]byte, 0, 12+8+16+8+len(junk)+8+dataBytes)
	buf = append(buf, "RIFF"...)
	buf = binary.LittleEndian.AppendUint32(buf, uint32(4+8+16+8+len(junk)+8+dataBytes))
	buf = append(buf, "WAVE"...)
	buf = append(buf, "fmt "...)
	buf = binary.LittleEndian.AppendUint32(buf, 16)
	buf = binary.LittleEndian.AppendUint16(buf, 1) // PCM
	buf = binary.LittleEndian.AppendUint16(buf, ch)
	buf = binary.LittleEndian.AppendUint32(buf, sr)
	buf = binary.LittleEndian.AppendUint32(buf, sr*uint32(ch)*2)
	buf = binary.LittleEndian.AppendUint16(buf, ch*2)
	buf = binary.LittleEndian.AppendUint16(buf, 16)
	buf = append(buf, "JUNK"...)
	buf = binary.LittleEndian.AppendUint32(buf, uint32(len(junk)))
	buf = append(buf, junk...)
	buf = append(buf, "data"...)
	buf = binary.LittleEndian.AppendUint32(buf, uint32(dataBytes))
	for i := 0; i < frames; i++ {
		buf = binary.LittleEndian.AppendUint16(buf, uint16(int16(16384)))
		v2 := int16(-8192)
		buf = binary.LittleEndian.AppendUint16(buf, uint16(v2))
	}
	mono, gotSR, err := DecodeWAVMonoF32(buf)
	if err != nil {
		t.Fatalf("DecodeWAVMonoF32: %v", err)
	}
	if gotSR != 16000 || len(mono) != frames {
		t.Fatalf("got sr=%d len=%d, want 16000 and %d", gotSR, len(mono), frames)
	}
	want := float32((16384.0 - 8192.0) / 2.0 / 32768.0)
	if math.Abs(float64(mono[0]-want)) > 1e-5 {
		t.Fatalf("got mono[0]=%f want %f", mono[0], want)
	}
}

func TestResampleLinear(t *testing.T) {
	in := make([]float32, 4800)
	for i := range in {
		in[i] = float32(math.Sin(2 * math.Pi * 440.0 * float64(i) / 48000.0))
	}
	same := ResampleLinear(in, 24000, 24000)
	if len(same) != len(in) {
		t.Fatalf("same-rate resample changed length")
	}
	down := ResampleLinear(in, 48000, 24000)
	if len(down) != 2400 {
		t.Fatalf("expected 2400 samples, got %d", len(down))
	}
}

func TestScoreTake(t *testing.T) {
	good := ScoreTake("Hello brave adventurer.", SynthesisStats{ReachedEOS: true, DurationSeconds: 1.5, Samples: 36000, SampleRate: 24000}, AudioMetrics{ApproxLUFS: -16, SpeechRatio: 0.72})
	bad := ScoreTake("Hello brave adventurer.", SynthesisStats{ReachedEOS: false, DurationSeconds: 1.5, Samples: 36000, SampleRate: 24000}, AudioMetrics{ApproxLUFS: -16, SpeechRatio: 0.72, ClippedSamples: 50})
	if good <= bad {
		t.Fatalf("expected clean take (%f) > clipped non-EOS take (%f)", good, bad)
	}
}

type fakeCloseSnap struct {
	closed bool
}

func (f *fakeCloseSnap) Close() error {
	f.closed = true
	return nil
}

func TestPrefixCacheClosesSnapshots(t *testing.T) {
	e := &Engine{
		prefixCache:     make(map[prefixCacheKey]cachedPrefixEntry),
		maxPrefixCached: 2,
	}
	s1 := &fakeCloseSnap{}
	s2 := &fakeCloseSnap{}
	s3 := &fakeCloseSnap{}
	k1 := prefixCacheKey{Language: "en", Instruct: "1"}
	k2 := prefixCacheKey{Language: "en", Instruct: "2"}
	k3 := prefixCacheKey{Language: "en", Instruct: "3"}
	e.storePrefixSnapshot(k1, s1, 10)
	e.storePrefixSnapshot(k2, s2, 10)
	e.storePrefixSnapshot(k3, s3, 10)
	if !s1.closed {
		t.Fatalf("expected evicted snapshot s1 to be closed")
	}
	if s2.closed || s3.closed {
		t.Fatalf("expected active snapshots s2, s3 to remain open")
	}
	e.ClearPrefixCache()
	if !s2.closed || !s3.closed {
		t.Fatalf("expected ClearPrefixCache to close remaining snapshots")
	}
}

type seamTestCodec struct {
	upsample int
	calls    int
}

func (c *seamTestCodec) Decode(codes []int32, frames int) ([]float32, error) {
	c.calls++
	out := make([]float32, frames*c.upsample)
	// Return slightly different DC offsets per call to prove crossfade smooths the seam.
	offset := float32(0.0)
	if c.calls > 1 {
		offset = 0.5
	}
	for i := range out {
		out[i] = offset
	}
	return out, nil
}
func (c *seamTestCodec) Close() error { return nil }

func TestStreamingCrossfadeSmoothsBoundary(t *testing.T) {
	cfg, weights := makeSyntheticFixture(t, 24, 16, 4, 16, "custom_voice", "1b7")
	eng, err := NewEngineFromParts(cfg, weights, mockTokenizer{})
	if err != nil {
		t.Fatalf("NewEngineFromParts: %v", err)
	}
	defer eng.Close()

	upsample := cfg.SpeechTok.DecodeUpsampleRate
	if upsample <= 0 {
		upsample = cfg.SpeechTok.DecoderConfig.TotalUpsample()
	}
	if upsample < 16 {
		upsample = 16
	}
	codecNo := &seamTestCodec{upsample: upsample}
	eng.SetCodecBackend(codecNo)

	pcmNoXfade, _, statsNo, err := eng.Synthesize(context.Background(), SynthesisRequest{
		Text:              "hi",
		Language:          "english",
		MinNewTokens:      6,
		MaxNewTokens:      6,
		FirstChunkFrames:  2,
		ChunkFrames:       2,
		LeftContextFrames: 1,
		CrossfadeSamples:  -1,
		Seed:              7,
	})
	if err != nil {
		t.Fatalf("Synthesize no-xfade: %v", err)
	}
	if codecNo.calls < 2 {
		t.Fatalf("expected multiple codec chunks, got %d", codecNo.calls)
	}

	codecYes := &seamTestCodec{upsample: upsample}
	eng.SetCodecBackend(codecYes)
	pcmXfade, _, statsYes, err := eng.Synthesize(context.Background(), SynthesisRequest{
		Text:              "hi",
		Language:          "english",
		MinNewTokens:      6,
		MaxNewTokens:      6,
		FirstChunkFrames:  2,
		ChunkFrames:       2,
		LeftContextFrames: 1,
		CrossfadeSamples:  upsample / 2,
		Seed:              7,
	})
	if err != nil {
		t.Fatalf("Synthesize xfade: %v", err)
	}
	if len(pcmXfade) != len(pcmNoXfade) || statsYes.Samples != statsNo.Samples {
		t.Fatalf("crossfade changed total length: %d vs %d", len(pcmXfade), len(pcmNoXfade))
	}
	maxJump := func(buf []int16) int {
		mx := 0
		for i := 1; i < len(buf); i++ {
			d := int(buf[i]) - int(buf[i-1])
			if d < 0 {
				d = -d
			}
			if d > mx {
				mx = d
			}
		}
		return mx
	}
	jNo := maxJump(pcmNoXfade)
	jYes := maxJump(pcmXfade)
	if jYes >= jNo/4 {
		t.Fatalf("expected crossfade to sharply reduce boundary step: no-xfade=%d xfade=%d", jNo, jYes)
	}
}

func TestMelSpectrogramAndReflect(t *testing.T) {
	if got := reflectIndex(-1, 5); got != 1 {
		t.Fatalf("reflectIndex(-1,5)=%d want 1", got)
	}
	if got := reflectIndex(5, 5); got != 3 {
		t.Fatalf("reflectIndex(5,5)=%d want 3", got)
	}
	audio := make([]float32, 24000)
	for i := range audio {
		audio[i] = float32(0.2 * math.Sin(2*math.Pi*220.0*float64(i)/24000.0))
	}
	mel, frames := MelSpectrogram24k(audio)
	// pad=384 -> paddedLen=24768 -> (24768-1024)/256 + 1 = 93
	if frames != 93 {
		t.Fatalf("expected 93 mel frames for 1s @24kHz, got %d", frames)
	}
	if len(mel) != 128*frames {
		t.Fatalf("unexpected mel len %d", len(mel))
	}
	for i, v := range mel {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite mel at %d: %f", i, v)
		}
	}
}

func TestSpeakerEncoderPyTorchParity(t *testing.T) {
	refPath := os.Getenv("EOS_SPK_PARITY_REF")
	wavPath := os.Getenv("EOS_SPK_PARITY_WAV")
	modelDir := os.Getenv("EOS_SPK_PARITY_MODEL")
	if refPath == "" || wavPath == "" || modelDir == "" {
		t.Skip("set EOS_SPK_PARITY_REF, EOS_SPK_PARITY_WAV, EOS_SPK_PARITY_MODEL to run live ECAPA parity test")
	}
	raw, err := os.ReadFile(refPath)
	if err != nil {
		t.Fatalf("read ref: %v", err)
	}
	var ref struct {
		MelFrames  int       `json:"mel_frames"`
		MelFirst10 []float64 `json:"mel_first10"`
		Emb        []float64 `json:"emb"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatalf("parse ref: %v", err)
	}
	audio, sr, err := ReadWAVMonoF32(wavPath)
	if err != nil {
		t.Fatalf("ReadWAVMonoF32: %v", err)
	}
	if sr != 24000 {
		t.Fatalf("expected 24000 Hz, got %d", sr)
	}
	mel, frames := MelSpectrogram24k(audio)
	if frames != ref.MelFrames {
		t.Fatalf("mel frames mismatch: got %d want %d", frames, ref.MelFrames)
	}
	maxMelDiff := 0.0
	for i := 0; i < len(ref.MelFirst10); i++ {
		d := math.Abs(float64(mel[i*frames]) - ref.MelFirst10[i])
		if d > maxMelDiff {
			maxMelDiff = d
		}
	}
	t.Logf("mel frames=%d first10 max_abs=%.6f", frames, maxMelDiff)

	eng, err := LoadEngine(modelDir, QuantQ8)
	if err != nil {
		t.Fatalf("LoadEngine: %v", err)
	}
	defer eng.Close()
	if !eng.HasSpeakerEncoder() {
		t.Fatalf("expected 0.6B-Base to load speaker_encoder weights")
	}
	emb, err := eng.ExtractSpeakerEmbeddingFromWAV(wavPath)
	if err != nil {
		t.Fatalf("ExtractSpeakerEmbeddingFromWAV: %v", err)
	}
	if len(emb) != len(ref.Emb) {
		t.Fatalf("emb len mismatch: got %d want %d", len(emb), len(ref.Emb))
	}
	var dot, na, nb, maxAbs float64
	for i := range emb {
		a := float64(emb[i])
		b := ref.Emb[i]
		dot += a * b
		na += a * a
		nb += b * b
		d := math.Abs(a - b)
		if d > maxAbs {
			maxAbs = d
		}
	}
	cos := dot / (math.Sqrt(na) * math.Sqrt(nb))
	t.Logf("ECAPA-TDNN parity: cosine=%.8f max_abs=%.6f go_norm=%.6f pt_norm=%.6f", cos, maxAbs, math.Sqrt(na), math.Sqrt(nb))
	if cos < 0.9999 || maxAbs > 0.05 {
		t.Fatalf("ECAPA-TDNN parity below bar: cosine=%.8f max_abs=%.6f", cos, maxAbs)
	}
}
