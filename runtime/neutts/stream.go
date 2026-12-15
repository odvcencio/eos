package neutts

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
)

const (
	SampleRate   = 24000
	FrameSamples = 480
	chunkFrames  = 25
	lookAhead    = 5
	lookBack     = 50
	overlap      = 1
)

// Codec reconstructs mono waveform samples from 50 Hz NeuCodec indices.
type Codec interface {
	Decode(context.Context, []uint16) ([]float32, error)
}

type audioStream struct {
	codec        Codec
	codes        []uint16
	consumed     int
	tail         []weightedSample
	firstFrames  int
	earlySamples int
	earlyTail    []float32
}

type weightedSample struct{ sum, weight float32 }

func newAudioStream(codec Codec, reference []uint16) *audioStream {
	return &audioStream{codec: codec, codes: append([]uint16(nil), reference...), consumed: len(reference)}
}

func (s *audioStream) push(ctx context.Context, code uint16, emit func([]float32) error) error {
	s.codes = append(s.codes, code)
	if s.firstFrames > 0 && len(s.codes)-s.consumed == s.firstFrames+lookAhead {
		wave, err := s.window(ctx, s.firstFrames, false)
		if err != nil {
			return err
		}
		n := s.firstFrames * FrameSamples
		if err := emit(wave[:n]); err != nil {
			return err
		}
		s.earlySamples, s.earlyTail = n, wave[n:]
		s.firstFrames = 0
		return nil
	}
	if len(s.codes)-s.consumed < chunkFrames+lookAhead {
		return nil
	}
	return s.decode(ctx, chunkFrames, false, emit)
}

func (s *audioStream) finish(ctx context.Context, emit func([]float32) error) error {
	remaining := len(s.codes) - s.consumed
	if remaining == 0 {
		return nil
	}
	return s.decode(ctx, remaining, true, emit)
}

func (s *audioStream) window(ctx context.Context, frames int, final bool) ([]float32, error) {
	start := max(s.consumed-lookBack-overlap, 0)
	end := min(s.consumed+frames+lookAhead+overlap, len(s.codes))
	wave, err := s.codec.Decode(ctx, s.codes[start:end])
	if err != nil {
		return nil, err
	}
	if len(wave) != (end-start)*FrameSamples {
		return nil, fmt.Errorf("NeuCodec returned %d samples for %d frames", len(wave), end-start)
	}
	first, emitSamples := (s.consumed-start)*FrameSamples, frames*FrameSamples
	last := first + emitSamples
	if !final {
		last += 2 * overlap * FrameSamples
	}
	if last > len(wave) {
		return nil, fmt.Errorf("NeuCodec window is shorter than the requested audio")
	}
	chunk := wave[first:last]
	for i, sample := range chunk {
		if math.IsNaN(float64(sample)) || math.IsInf(float64(sample), 0) {
			return nil, fmt.Errorf("NeuCodec returned a non-finite sample at %d", first+i)
		}
	}
	return chunk, nil
}

func (s *audioStream) decode(ctx context.Context, frames int, final bool, emit func([]float32) error) error {
	chunk, err := s.window(ctx, frames, final)
	if err != nil {
		return err
	}
	emitSamples := frames * FrameSamples
	output := make([]float32, emitSamples)
	tail := make([]weightedSample, len(chunk)-emitSamples)
	for i, sample := range chunk {
		position := float32(i+1) / float32(len(chunk)+1)
		weight := min(position, 1-position)
		mix := weightedSample{sum: sample * weight, weight: weight}
		if i < len(s.tail) {
			mix.sum += s.tail[i].sum
			mix.weight += s.tail[i].weight
		}
		if offset := i - s.earlySamples; offset >= 0 && offset < len(s.earlyTail) {
			// Return to the regular codec window over two overlapped frames.
			fade := float32(offset+1) / float32(len(s.earlyTail)+1)
			mix.sum = (1-fade)*s.earlyTail[offset]*mix.weight + fade*mix.sum
		}
		if i < emitSamples {
			output[i] = mix.sum / mix.weight
		} else {
			tail[i-emitSamples] = mix
		}
	}
	if err := emit(output[s.earlySamples:]); err != nil {
		return err
	}
	s.earlySamples, s.earlyTail = 0, nil
	s.tail = tail
	s.consumed += frames
	return nil
}

// PCM16LE packs normalized waveform samples as signed little-endian PCM.
func PCM16LE(samples []float32) []byte {
	payload := make([]byte, 2*len(samples))
	for i, sample := range samples {
		value := min(max(math.Round(float64(sample)*32768), -32768), 32767)
		binary.LittleEndian.PutUint16(payload[2*i:], uint16(int16(value)))
	}
	return payload
}
