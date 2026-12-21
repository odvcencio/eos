package qwen3tts

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

var safeScriptID = regexp.MustCompile(`^[A-Za-z0-9._-]+$`)

// CastMember defines default voice/language/style parameters for a character.
type CastMember struct {
	Speaker              string   `json:"speaker,omitempty"`
	Language             string   `json:"language,omitempty"`
	Instruct             string   `json:"instruct,omitempty"`
	NegInstruct          string   `json:"neg_instruct,omitempty"`
	RefText              string   `json:"ref_text,omitempty"`
	RefAudio             string   `json:"ref_audio,omitempty"`
	XVectorOnly          bool     `json:"x_vector_only,omitempty"`
	TargetGender         string   `json:"target_gender,omitempty"`
	Seed                 *uint64  `json:"seed,omitempty"`
	Temperature          *float64 `json:"temperature,omitempty"`
	TopK                 *int     `json:"top_k,omitempty"`
	TopP                 *float64 `json:"top_p,omitempty"`
	MinP                 *float64 `json:"min_p,omitempty"`
	CFGScale             *float64 `json:"cfg_scale,omitempty"`
	SubtalkerTemperature *float64 `json:"subtalker_temperature,omitempty"`
	SubtalkerTopK        *int     `json:"subtalker_top_k,omitempty"`
	SubtalkerTopP        *float64 `json:"subtalker_top_p,omitempty"`
	SubtalkerMinP        *float64 `json:"subtalker_min_p,omitempty"`
	RepetitionPenalty    *float64 `json:"repetition_penalty,omitempty"`
}

// ScriptLine defines one localization cue to render.
type ScriptLine struct {
	ID                   string   `json:"id"`
	Character            string   `json:"character,omitempty"`
	Speaker              string   `json:"speaker,omitempty"`
	Language             string   `json:"language,omitempty"`
	Text                 string   `json:"text"`
	Instruct             string   `json:"instruct,omitempty"`
	NegInstruct          string   `json:"neg_instruct,omitempty"`
	RefAudio             string   `json:"ref_audio,omitempty"`
	RefText              string   `json:"ref_text,omitempty"`
	XVectorOnly          bool     `json:"x_vector_only,omitempty"`
	TargetGender         string   `json:"target_gender,omitempty"`
	Seed                 *uint64  `json:"seed,omitempty"`
	Takes                int      `json:"takes,omitempty"`
	BestOf               int      `json:"best_of,omitempty"`
	Temperature          *float64 `json:"temperature,omitempty"`
	TopK                 *int     `json:"top_k,omitempty"`
	TopP                 *float64 `json:"top_p,omitempty"`
	MinP                 *float64 `json:"min_p,omitempty"`
	CFGScale             *float64 `json:"cfg_scale,omitempty"`
	SubtalkerTemperature *float64 `json:"subtalker_temperature,omitempty"`
	SubtalkerTopK        *int     `json:"subtalker_top_k,omitempty"`
	SubtalkerTopP        *float64 `json:"subtalker_top_p,omitempty"`
	SubtalkerMinP        *float64 `json:"subtalker_min_p,omitempty"`
	RepetitionPenalty    *float64 `json:"repetition_penalty,omitempty"`
}

// Script is a batch localization script JSON with character cast defaults and lines.
type Script struct {
	Cast  map[string]CastMember `json:"cast,omitempty"`
	Lines []ScriptLine          `json:"lines"`
}

// RenderOptions supplies defaults for batch script rendering.
type RenderOptions struct {
	BaseSeed             uint64
	MaxNewTokens         int
	FirstChunkFrames     int
	ChunkFrames          int
	LeftContextFrames    int
	CrossfadeSamples     int
	Temperature          *float64
	TopK                 *int
	TopP                 *float64
	MinP                 *float64
	CFGScale             *float64
	NegInstruct          string
	SubtalkerTemperature *float64
	SubtalkerTopK        *int
	SubtalkerTopP        *float64
	SubtalkerMinP        *float64
	RepetitionPenalty    *float64
	ExpressiveScore      bool
	BestOf               int
	Master               MasterOptions
	ScriptDir            string
}

// ManifestEntry records metrics and output path for one rendered take.
type ManifestEntry struct {
	ID                 string        `json:"id"`
	Character          string        `json:"character,omitempty"`
	Speaker            string        `json:"speaker,omitempty"`
	Language           string        `json:"language,omitempty"`
	Take               int           `json:"take"`
	Seed               uint64        `json:"seed"`
	WAVPath            string        `json:"wav_path"`
	Frames             int           `json:"frames"`
	Samples            int           `json:"samples"`
	SampleRate         int           `json:"sample_rate"`
	DurationSeconds    float64       `json:"audio_duration_s"`
	TTFAMs             float64       `json:"ttfa_ms"`
	TotalMs            float64       `json:"total_ms"`
	RTF                float64       `json:"rtf"`
	CachedPrefixTokens int           `json:"cached_prefix_tokens"`
	ReachedEOS         bool          `json:"reached_eos"`
	Backend            string        `json:"backend"`
	Audio              *AudioMetrics `json:"audio,omitempty"`
}

// Manifest summarizes a batch script render run written to manifest.json.
type Manifest struct {
	GeneratedAt   string          `json:"generated_at"`
	Backend       string          `json:"backend"`
	SampleRate    int             `json:"sample_rate"`
	TotalTakes    int             `json:"total_takes"`
	TotalAudioSec float64         `json:"total_audio_s"`
	TotalWallMs   float64         `json:"total_wall_ms"`
	OverallRTF    float64         `json:"overall_rtf"`
	MeanTTFAMs    float64         `json:"mean_ttfa_ms"`
	Entries       []ManifestEntry `json:"entries"`
}

// ReadScript decodes a localization script JSON strictly rejecting unknown fields.
func ReadScript(r io.Reader) (Script, error) {
	var s Script
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&s); err != nil {
		return Script{}, fmt.Errorf("parse qwen3tts script: %w", err)
	}
	if err := dec.Decode(new(any)); err != io.EOF {
		return Script{}, fmt.Errorf("expected single JSON script object")
	}
	if len(s.Lines) == 0 {
		return Script{}, fmt.Errorf("script has no lines")
	}
	seen := make(map[string]struct{}, len(s.Lines))
	for _, line := range s.Lines {
		if !safeScriptID.MatchString(line.ID) {
			return Script{}, fmt.Errorf("invalid script line id %q", line.ID)
		}
		if _, dup := seen[line.ID]; dup {
			return Script{}, fmt.Errorf("duplicate script line id %q", line.ID)
		}
		seen[line.ID] = struct{}{}
		if strings.TrimSpace(line.Text) == "" {
			return Script{}, fmt.Errorf("script line %q has empty text", line.ID)
		}
		if line.Character != "" && s.Cast != nil {
			if _, ok := s.Cast[line.Character]; !ok {
				return Script{}, fmt.Errorf("script line %q references unknown character %q", line.ID, line.Character)
			}
		}
	}
	return s, nil
}

// RenderScript synthesizes every line (and take) into 24 kHz mono PCM16 WAV files
// and writes manifest.json into outDir.
func RenderScript(ctx context.Context, engine *Engine, script Script, outDir string, opts RenderOptions) (Manifest, error) {
	if engine == nil {
		return Manifest{}, fmt.Errorf("engine is nil")
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return Manifest{}, fmt.Errorf("create output directory %s: %w", outDir, err)
	}
	baseSeed := opts.BaseSeed
	if baseSeed == 0 {
		baseSeed = 42
	}

	wallStart := time.Now()
	manifest := Manifest{
		GeneratedAt: wallStart.UTC().Format(time.RFC3339),
		Backend:     engine.BackendName(),
		SampleRate:  DefaultSampleRate,
	}
	var sumTTFA float64

	for _, line := range script.Lines {
		var cast CastMember
		if line.Character != "" && script.Cast != nil {
			cast = script.Cast[line.Character]
		}
		speaker := firstNonEmpty(line.Speaker, cast.Speaker)
		language := firstNonEmpty(line.Language, cast.Language, "auto")
		instruct := firstNonEmpty(line.Instruct, cast.Instruct)
		negInstruct := firstNonEmpty(line.NegInstruct, cast.NegInstruct, opts.NegInstruct)
		refAudio := firstNonEmpty(line.RefAudio, cast.RefAudio)
		refText := firstNonEmpty(line.RefText, cast.RefText)
		xVecOnly := line.XVectorOnly || cast.XVectorOnly
		targetGender := firstNonEmpty(line.TargetGender, cast.TargetGender)
		if refAudio != "" && !filepath.IsAbs(refAudio) && opts.ScriptDir != "" {
			refAudio = filepath.Join(opts.ScriptDir, refAudio)
		}
		temp := firstPtr(line.Temperature, cast.Temperature, opts.Temperature)
		topK := firstPtr(line.TopK, cast.TopK, opts.TopK)
		topP := firstPtr(line.TopP, cast.TopP, opts.TopP)
		minP := firstPtr(line.MinP, cast.MinP, opts.MinP)
		cfgScale := firstPtr(line.CFGScale, cast.CFGScale, opts.CFGScale)
		subTemp := firstPtr(line.SubtalkerTemperature, cast.SubtalkerTemperature, opts.SubtalkerTemperature)
		subTopK := firstPtr(line.SubtalkerTopK, cast.SubtalkerTopK, opts.SubtalkerTopK)
		subTopP := firstPtr(line.SubtalkerTopP, cast.SubtalkerTopP, opts.SubtalkerTopP)
		subMinP := firstPtr(line.SubtalkerMinP, cast.SubtalkerMinP, opts.SubtalkerMinP)
		repPenalty := firstPtr(line.RepetitionPenalty, cast.RepetitionPenalty, opts.RepetitionPenalty)
		bestOf := line.BestOf
		if bestOf <= 0 {
			bestOf = opts.BestOf
		}
		if bestOf <= 0 {
			bestOf = 1
		}
		seedBase := baseSeed
		if cast.Seed != nil {
			seedBase = *cast.Seed
		}
		if line.Seed != nil {
			seedBase = *line.Seed
		}
		takes := line.Takes
		if takes <= 0 {
			takes = 1
		}

		firstChunk := opts.FirstChunkFrames
		chunkFrames := opts.ChunkFrames
		if chunkFrames <= 0 {
			// Offline batch rendering defaults to single-pass decode to avoid overlap work.
			chunkFrames = DefaultBatchChunkFrames
			if firstChunk <= 0 {
				firstChunk = chunkFrames
			}
		}

		for take := 0; take < takes; take++ {
			seed := seedBase + uint64(take)*uint64(bestOf)
			req := SynthesisRequest{
				Text:                 line.Text,
				Language:             language,
				Speaker:              speaker,
				Instruct:             instruct,
				NegInstruct:          negInstruct,
				RefText:              refText,
				RefAudio:             refAudio,
				XVectorOnly:          xVecOnly,
				TargetGender:         targetGender,
				ExpressiveScore:      opts.ExpressiveScore,
				Temperature:          temp,
				TopK:                 topK,
				TopP:                 topP,
				MinP:                 minP,
				CFGScale:             cfgScale,
				SubtalkerTemperature: subTemp,
				SubtalkerTopK:        subTopK,
				SubtalkerTopP:        subTopP,
				SubtalkerMinP:        subMinP,
				RepetitionPenalty:    repPenalty,
				Seed:                 seed,
				MaxNewTokens:         opts.MaxNewTokens,
				FirstChunkFrames:     firstChunk,
				ChunkFrames:          chunkFrames,
				LeftContextFrames:    opts.LeftContextFrames,
				CrossfadeSamples:     opts.CrossfadeSamples,
			}
			pcm, _, stats, metrics, err := engine.SynthesizeBestOf(ctx, req, bestOf, opts.Master)
			if err != nil {
				return manifest, fmt.Errorf("render line %q take %d: %w", line.ID, take+1, err)
			}

			fileName := line.ID + ".wav"
			if takes > 1 {
				fileName = fmt.Sprintf("%s_take%02d.wav", line.ID, take+1)
			}
			wavPath := filepath.Join(outDir, fileName)
			if err := WriteWAVPCM16(wavPath, pcm, stats.SampleRate); err != nil {
				return manifest, err
			}
			metricsCopy := metrics

			entry := ManifestEntry{
				ID:                 line.ID,
				Character:          line.Character,
				Speaker:            speaker,
				Language:           language,
				Take:               take + 1,
				Seed:               stats.Seed,
				WAVPath:            fileName,
				Frames:             stats.Frames,
				Samples:            stats.Samples,
				SampleRate:         stats.SampleRate,
				DurationSeconds:    stats.DurationSeconds,
				TTFAMs:             stats.TTFAMs,
				TotalMs:            float64(stats.TotalDuration.Microseconds()) / 1000.0,
				RTF:                stats.RTF,
				CachedPrefixTokens: stats.CachedPrefixTokens,
				ReachedEOS:         stats.ReachedEOS,
				Backend:            stats.Backend,
				Audio:              &metricsCopy,
			}
			manifest.Entries = append(manifest.Entries, entry)
			manifest.TotalTakes++
			manifest.TotalAudioSec += stats.DurationSeconds
			sumTTFA += stats.TTFAMs
			manifest.SampleRate = stats.SampleRate
			manifest.Backend = stats.Backend
		}
	}

	manifest.TotalWallMs = float64(time.Since(wallStart).Microseconds()) / 1000.0
	if manifest.TotalAudioSec > 0 {
		manifest.OverallRTF = (manifest.TotalWallMs / 1000.0) / manifest.TotalAudioSec
	}
	if manifest.TotalTakes > 0 {
		manifest.MeanTTFAMs = sumTTFA / float64(manifest.TotalTakes)
	}

	raw, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		return manifest, fmt.Errorf("marshal manifest.json: %w", err)
	}
	if err := os.WriteFile(filepath.Join(outDir, "manifest.json"), append(raw, '\n'), 0o644); err != nil {
		return manifest, fmt.Errorf("write manifest.json: %w", err)
	}
	return manifest, nil
}

// WriteWAVPCM16 encodes mono signed 16-bit little-endian PCM into a RIFF WAVE file.
func WriteWAVPCM16(path string, samples []int16, sampleRate int) error {
	data := EncodeWAVPCM16(samples, sampleRate)
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return fmt.Errorf("write WAV %s: %w", path, err)
	}
	return nil
}

// EncodeWAVPCM16 returns a complete RIFF WAVE payload for mono PCM16 samples.
func EncodeWAVPCM16(samples []int16, sampleRate int) []byte {
	if sampleRate <= 0 {
		sampleRate = DefaultSampleRate
	}
	dataSize := len(samples) * 2
	buf := make([]byte, 44+dataSize)
	copy(buf[0:4], "RIFF")
	binary.LittleEndian.PutUint32(buf[4:8], uint32(36+dataSize))
	copy(buf[8:12], "WAVE")
	copy(buf[12:16], "fmt ")
	binary.LittleEndian.PutUint32(buf[16:20], 16) // PCM fmt chunk size
	binary.LittleEndian.PutUint16(buf[20:22], 1) // PCM format
	binary.LittleEndian.PutUint16(buf[22:24], 1) // mono
	binary.LittleEndian.PutUint32(buf[24:28], uint32(sampleRate))
	binary.LittleEndian.PutUint32(buf[28:32], uint32(sampleRate*2)) // byte rate
	binary.LittleEndian.PutUint16(buf[32:34], 2)                    // block align
	binary.LittleEndian.PutUint16(buf[34:36], 16)                   // bits per sample
	copy(buf[36:40], "data")
	binary.LittleEndian.PutUint32(buf[40:44], uint32(dataSize))
	for i, s := range samples {
		binary.LittleEndian.PutUint16(buf[44+i*2:46+i*2], uint16(s))
	}
	return buf
}

// PCM16ToLEBytes encodes signed 16-bit PCM samples into little-endian bytes.
func PCM16ToLEBytes(samples []int16) []byte {
	out := make([]byte, len(samples)*2)
	for i, s := range samples {
		binary.LittleEndian.PutUint16(out[i*2:i*2+2], uint16(s))
	}
	return out
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if strings.TrimSpace(v) != "" {
			return v
		}
	}
	return ""
}

func firstPtr[T any](vals ...*T) *T {
	for _, v := range vals {
		if v != nil {
			return v
		}
	}
	return nil
}
