package neutts

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
)

var cueFileID = regexp.MustCompile(`^[a-z0-9][a-z0-9_-]{0,127}$`)

type renderedCue struct {
	ID        string  `json:"id"`
	Text      string  `json:"text"`
	File      string  `json:"file"`
	Seed      uint64  `json:"sampling_seed"`
	PCMSHA256 string  `json:"pcm_sha256"`
	PCMGain   float32 `json:"pcm_gain"`
	Fallback  string  `json:"fallback,omitempty"`
	Status    string  `json:"status"`
	Pickup    bool    `json:"pickup,omitempty"`
	Short     bool    `json:"short,omitempty"`
	Synthesis
}

// RenderWAVs publishes a mono PCM WAV for each cue and seed in a new directory.
// With no seeds, it uses the same seed as Stream.
func (a *Air) RenderWAVs(ctx context.Context, dir string, progress io.Writer, seeds ...uint64) (int, error) {
	if len(seeds) == 0 {
		seeds = []uint64{DefaultSpeechSeed}
	}
	seen := make(map[uint64]bool, len(seeds))
	for _, seed := range seeds {
		if seen[seed] {
			return 0, fmt.Errorf("duplicate WAV sampling seed %d", seed)
		}
		seen[seed] = true
	}
	for _, line := range a.voice.Lines {
		if !cueFileID.MatchString(line.ID) {
			return 0, fmt.Errorf("invalid WAV cue ID %q", line.ID)
		}
	}
	if _, err := os.Lstat(dir); !os.IsNotExist(err) {
		if err != nil {
			return 0, err
		}
		return 0, fmt.Errorf("render directory %q already exists", dir)
	}
	stage, err := os.MkdirTemp(filepath.Dir(dir), "."+filepath.Base(dir)+"-")
	if err != nil {
		return 0, err
	}
	defer os.RemoveAll(stage)
	cues := make([]renderedCue, 0, len(a.voice.Lines)*len(seeds))
	for _, seed := range seeds {
		var take performance
		for i, line := range a.voice.Lines {
			var history *performance
			if line.pickup || (i+1 < len(a.voice.Lines) && a.voice.Lines[i+1].pickup) {
				history = &take
			}
			file := line.ID + ".wav"
			if len(seeds) > 1 {
				file = fmt.Sprintf("%s-seed-%d.wav", line.ID, seed)
			}
			cue, err := a.renderWAV(ctx, stage, file, line, seed, history)
			if err != nil {
				return len(cues), fmt.Errorf("render %s with seed %d: %w", line.ID, seed, err)
			}
			cues = append(cues, cue)
			if progress != nil {
				fmt.Fprintf(progress, "Rendered %s  %.2fs  %s\n", file, float64(cue.SampleCount)/SampleRate, cue.Status)
			}
		}
	}
	manifest, err := json.MarshalIndent(struct {
		Voice      string        `json:"voice"`
		SampleRate int           `json:"sample_rate"`
		Channels   int           `json:"channels"`
		Cues       []renderedCue `json:"cues"`
	}{a.Voice(), SampleRate, 1, cues}, "", "  ")
	if err != nil {
		return len(cues), err
	}
	if err := os.WriteFile(filepath.Join(stage, "manifest.json"), append(manifest, '\n'), 0o644); err != nil {
		return len(cues), err
	}
	if err := os.Rename(stage, dir); err != nil {
		return len(cues), err
	}
	return len(cues), nil
}

func (a *Air) renderWAV(ctx context.Context, dir, file string, line Line, seed uint64, take *performance) (renderedCue, error) {
	var samples []float32
	fallback := ""
	if line.pickup && (take == nil || !take.complete) {
		fallback = "incomplete_reference"
		line.pickup = false
	}
	checkSpeech := take != nil || line.short
	var stats Synthesis
	for {
		var err error
		stats, err = a.streamLine(ctx, line, seed, func(chunk []float32) error {
			samples = append(samples, chunk...)
			return nil
		}, take)
		if err != nil {
			return renderedCue{}, err
		}
		if !checkSpeech {
			break
		}
		active := false
		if take != nil {
			active = take.trim(samples)
		} else {
			_, _, active = activeFrames(samples)
		}
		reason, err := line.retryReason(active, stats.ReachedEnd)
		if err != nil {
			return renderedCue{}, err
		}
		if reason == "" {
			break
		}
		fallback = reason
		samples = samples[:0]
	}
	gain := protectWAVPeak(samples)
	pcm := PCM16LE(samples)
	header := waveHeader(len(pcm))
	if err := os.WriteFile(filepath.Join(dir, file), append(header[:], pcm...), 0o644); err != nil {
		return renderedCue{}, err
	}
	status := "limit"
	if stats.ReachedEnd {
		status = "end"
	}
	sum := sha256.Sum256(pcm)
	return renderedCue{
		ID: line.ID, Text: line.Text, File: file, Seed: seed, PCMSHA256: hex.EncodeToString(sum[:]), PCMGain: gain,
		Fallback: fallback, Status: status, Synthesis: stats, Pickup: line.pickup, Short: line.short,
	}, nil
}

func protectWAVPeak(samples []float32) float32 {
	var peak float32
	for _, sample := range samples {
		peak = max(peak, sample, -sample)
	}
	if peak < 32767.0/32768.0 {
		return 1
	}
	gain := 0.99 / peak
	for i := range samples {
		samples[i] *= gain
	}
	return gain
}

func waveHeader(pcmBytes int) [44]byte {
	var h [44]byte
	copy(h[0:4], "RIFF")
	binary.LittleEndian.PutUint32(h[4:8], uint32(pcmBytes)+36)
	copy(h[8:16], "WAVEfmt ")
	binary.LittleEndian.PutUint32(h[16:20], 16)
	binary.LittleEndian.PutUint16(h[20:22], 1) // PCM
	binary.LittleEndian.PutUint16(h[22:24], 1) // mono
	binary.LittleEndian.PutUint32(h[24:28], SampleRate)
	binary.LittleEndian.PutUint32(h[28:32], SampleRate*2)
	binary.LittleEndian.PutUint16(h[32:34], 2)
	binary.LittleEndian.PutUint16(h[34:36], 16)
	copy(h[36:40], "data")
	binary.LittleEndian.PutUint32(h[40:44], uint32(pcmBytes))
	return h
}
