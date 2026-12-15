package neutts

import (
	"context"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"
)

type identityCodec struct{ windowSizes []int }

func BenchmarkNeuCodecWaveform(b *testing.B) {
	fft := newInverseCodecFFT()
	scratch := new(NeuCodec).getScratch(chunkFrames)
	spectrum := make([]float32, chunkFrames*2*codecBins)
	for i := range spectrum {
		spectrum[i] = float32(math.Sin(float64(i)))
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		fft.waveform(spectrum, chunkFrames, scratch.columns)
	}
}

func TestNeuTTSWAVPeakPreservesHeadroom(t *testing.T) {
	quiet := []float32{0.2, -0.7}
	if gain := protectWAVPeak(quiet); gain != 1 || !slices.Equal(quiet, []float32{0.2, -0.7}) {
		t.Fatalf("in-range audio changed with gain %g: %v", gain, quiet)
	}
	loud := []float32{-1.1, 0.55, 0}
	if gain := protectWAVPeak(loud); gain >= 1 || math.Abs(float64(loud[0]+0.99)) > 1e-6 || loud[1] != -loud[0]/2 || loud[2] != 0 {
		t.Fatalf("expected uniform attenuation with positive headroom, got gain %g and %v", gain, loud)
	}
}

func TestNeuTTSSamplerUsesTopKAndMinimumLength(t *testing.T) {
	logits := make([]float32, speechTopK+8)
	stop := int32(len(logits) - 1)
	logits[stop] = 100
	if token, err := sampleSpeechToken(logits, stop, 0, DefaultSpeechSeed); token != 37 || err != nil {
		t.Fatalf("first draw = %d, %v, want token 37 with the stop token masked", token, err)
	}
	if token, err := sampleSpeechToken(logits, stop, 0, 7); token != 19 || err != nil {
		t.Fatalf("first draw with seed 7 = %d, %v, want token 19", token, err)
	}
	if token, err := sampleSpeechToken(logits, stop, speechMinTokens, DefaultSpeechSeed); token != stop || err != nil {
		t.Fatalf("draw after minimum length = %d, %v, want stop token %d", token, err, stop)
	}
}

func (c *identityCodec) Decode(ctx context.Context, codes []uint16) ([]float32, error) {
	c.windowSizes = append(c.windowSizes, len(codes))
	wave := make([]float32, len(codes)*FrameSamples)
	for frame, code := range codes {
		for j := range FrameSamples {
			wave[frame*FrameSamples+j] = float32(code) / 65536
		}
	}
	return wave, ctx.Err()
}

func TestNeuTTSStreamPreservesSamples(t *testing.T) {
	for _, frames := range []int{1, 2, 29, 30, 54, 55, 179} {
		t.Run(fmt.Sprint(frames), func(t *testing.T) {
			ref := make([]uint16, 130)
			for i := range ref {
				ref[i] = 65535
			}
			var codec identityCodec
			stream := newAudioStream(&codec, ref)
			var pcm []float32
			emit := func(samples []float32) error {
				pcm = append(pcm, samples...)
				return nil
			}
			ctx := context.Background()
			for code := 1; code <= frames; code++ {
				if err := stream.push(ctx, uint16(code), emit); err != nil {
					t.Fatal(err)
				}
				if code < chunkFrames+lookAhead && len(pcm) != 0 {
					t.Fatal("audio emitted before initial context was available")
				}
			}
			if frames >= chunkFrames+lookAhead && len(pcm) == 0 {
				t.Fatal("first audio was delayed until the end")
			}
			if err := stream.finish(ctx, emit); err != nil {
				t.Fatal(err)
			}
			if len(pcm) != FrameSamples*frames {
				t.Fatalf("got %d samples for %d codes", len(pcm), frames)
			}
			for i, sample := range pcm {
				want := float32(1+i/FrameSamples) / 65536
				if math.Abs(float64(sample-want)) > 1e-8 {
					t.Fatalf("sample %d: got %f, want %f", i, sample, want)
				}
			}
			for _, width := range codec.windowSizes {
				if width > codecMaxCodes {
					t.Fatalf("codec window is %d frames", width)
				}
			}
		})
	}
}

func TestNeuTTSEarlyChunkRejoinsTheRegularWindow(t *testing.T) {
	const frames = 79
	render := func(first int) (pcm []float32, firstAt, firstSize int) {
		stream := newAudioStream(&identityCodec{}, make([]uint16, 100))
		stream.firstFrames = first
		code := 0
		emit := func(samples []float32) error {
			if len(pcm) == 0 {
				firstAt, firstSize = code, len(samples)
			}
			pcm = append(pcm, samples...)
			return nil
		}
		for code = 1; code <= frames; code++ {
			if err := stream.push(context.Background(), uint16(code), emit); err != nil {
				t.Fatal(err)
			}
		}
		if err := stream.finish(context.Background(), emit); err != nil {
			t.Fatal(err)
		}
		return pcm, firstAt, firstSize
	}
	baseline, _, _ := render(0)
	for _, first := range []int{1, 10, 24} {
		pcm, start, size := render(first)
		if start != first+lookAhead || size != first*FrameSamples || len(pcm) != len(baseline) {
			t.Fatalf("first=%d: got start=%d, chunk=%d, length=%d", first, start, size, len(pcm))
		}
		tail := (first + 2*overlap) * FrameSamples
		if !slices.Equal(pcm[tail:], baseline[tail:]) {
			t.Fatalf("first=%d changed samples after the crossfade", first)
		}
	}
}

func TestNeuTTSCodecIFFT(t *testing.T) {
	fft := newInverseCodecFFT()
	var bins [codecBins]complex64
	bins[0], bins[1], bins[333], bins[codecBins-1] = 3+7i, 2-5i, 0.25+1.25i, 4+6i
	var frame [codecFFTSize]float32
	fft.frame(&frame, &bins)
	for i, sample := range frame {
		theta := 2 * math.Pi * float64(i) / codecFFTSize
		want := (3 + 4*math.Cos(math.Pi*float64(i)) + 4*math.Cos(theta) + 10*math.Sin(theta) +
			0.5*math.Cos(333*theta) - 2.5*math.Sin(333*theta)) / codecFFTSize
		if math.Abs(float64(sample)-want) > 1e-7 {
			t.Fatalf("sample %d: got %.9f, want %.9f", i, sample, want)
		}
	}
}

func TestNeuTTSCodecOverlapAdd(t *testing.T) {
	fft := newInverseCodecFFT()
	const frames = 3
	spectrum := make([]float32, frames*2*codecBins)
	for frame := range frames {
		for bin := 1; bin < codecBins; bin++ {
			spectrum[frame*2*codecBins+bin] = float32(math.Inf(-1))
		}
	}
	scratch := new(NeuCodec).getScratch(frames)
	for i := range scratch.columns {
		scratch.columns[i] = float32(math.NaN())
	}
	pcm := fft.waveform(spectrum, frames, scratch.columns)
	clear(scratch.columns)
	if len(pcm) != frames*FrameSamples {
		t.Fatalf("got %d audio samples", len(pcm))
	}
	const pad = (codecFFTSize - FrameSamples) / 2
	for i, got := range pcm {
		var sum, energy float64
		for frame := range frames {
			k := i + pad - frame*FrameSamples
			if k >= 0 && k < codecFFTSize {
				w := 0.5 - 0.5*math.Cos(2*math.Pi*float64(k)/codecFFTSize)
				sum += w / codecFFTSize
				energy += w * w
			}
		}
		if !(math.Abs(float64(got)-sum/energy) <= 1e-8) {
			t.Fatalf("sample %d: got %.9f, want %.9f", i, got, sum/energy)
		}
	}
}

func TestNeuTTSCodecCodeAndConvolution(t *testing.T) {
	var code [8]float32
	unpackCodecCode(code[:], 0xe4e4)
	if want := [8]float32{-1, -0.5, 0, 0.5, -1, -0.5, 0, 0.5}; code != want {
		t.Fatalf("decoded code %v, want %v", code, want)
	}
	proj := codecProjection{
		in: 2, out: 1, taps: 3, weight: []float32{1, 2, 3, 4, 5, 6}, bias: []float32{7},
	}
	var dst [3]float32
	proj.apply(dst[:], []float32{1, 2, 3, 4, 5, 6}, make([]float32, 18))
	if want := [3]float32{52, 93, 66}; dst != want {
		t.Fatalf("convolution %v, want %v", dst, want)
	}
}

type streamProbe struct {
	release <-chan struct{}
}

func (p streamProbe) Voice() string { return "dave" }
func (p streamProbe) HasLine(input string) bool {
	return input == "pa-touchdown"
}
func (p streamProbe) Stream(ctx context.Context, _ string, emit func([]float32) error) (Synthesis, error) {
	if err := emit([]float32{0.5}); err != nil {
		return Synthesis{}, err
	}
	select {
	case <-ctx.Done():
		return Synthesis{}, ctx.Err()
	case <-p.release:
	}
	err := emit([]float32{-1, 1})
	return Synthesis{ReachedEnd: true}, err
}

func TestNeuTTSHTTPStreamsBeforeCompletion(t *testing.T) {
	release := make(chan struct{})
	server := httptest.NewServer(HTTPHandler(streamProbe{release}))
	defer server.Close()
	client := &http.Client{Timeout: 3 * time.Second}
	resp, err := client.Post(server.URL+"/v1/audio/speech", "application/json", strings.NewReader(
		`{"voice":"dave","input":"pa-touchdown","response_format":"pcm"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 || resp.Header.Get("X-Audio-Sample-Rate") != "24000" ||
		resp.Header.Get("X-Audio-Format") != "pcm_s16le" || resp.Header.Get("X-Audio-Channels") != "1" {
		t.Fatalf("unexpected speech headers: %d %v", resp.StatusCode, resp.Header)
	}
	var first [2]byte
	_, err = io.ReadFull(resp.Body, first[:])
	close(release)
	if err != nil || binary.LittleEndian.Uint16(first[:]) != 16384 {
		t.Fatalf("first PCM sample = %v, err = %v", first, err)
	}
	rest, err := io.ReadAll(resp.Body)
	if err != nil || len(rest) != 4 || rest[0] != 0 || rest[1] != 128 || rest[2] != 255 || rest[3] != 127 {
		t.Fatalf("remaining PCM = %v, err = %v", rest, err)
	}
	if status := resp.Trailer.Get("X-Eos-Speech-Status"); status != "end" {
		t.Fatalf("speech status = %q", status)
	}
}
