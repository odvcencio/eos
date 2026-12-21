package main

import (
	"context"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"time"

	"m31labs.dev/eos/runtime/qwen3tts"
)

const qwen3TTSUsage = "eos qwen3tts --model <hf-dir> [--quant q4|q8|bf16|f32] [--device cpu|cuda|metal|auto] [--text \"...\" --out out.wav [--speaker name] [--language spanish] [--instruct \"...\"] [--ref-audio ref.wav] [--seed 42]] [--script script.json --out-dir dir] [--listen 127.0.0.1:8080] [--master] [--target-lufs -16] [--trim-silence] [--best-of 1] [--temperature 0] [--sub-temperature 0] [--first-chunk-frames 0] [--chunk-frames 0] [--crossfade-samples 0] [--max-tokens 2048]"

func runQwen3TTS(args []string) error {
	fs := flag.NewFlagSet("qwen3tts", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	modelDir := fs.String("model", "", "Qwen3-TTS 12Hz Hugging Face snapshot directory")
	quantFlag := fs.String("quant", "q8", "linear weight storage mode: q4, q8, bf16, or f32")
	device := fs.String("device", "auto", "execution device: cpu, cuda, metal, or auto")
	text := fs.String("text", "", "single utterance text to synthesize")
	outWAV := fs.String("out", "", "output WAV path for --text mode")
	speaker := fs.String("speaker", "", "speaker name (custom_voice models)")
	language := fs.String("language", "auto", "target language (e.g. spanish, english, auto)")
	instruct := fs.String("instruct", "", "natural-language style/voice instruction")
	refAudio := fs.String("ref-audio", "", "reference WAV file for Base ECAPA-TDNN voice cloning")
	nonStreaming := fs.String("non-streaming", "", "override non_streaming_mode (true/false; empty = model default)")
	seed := fs.Uint64("seed", 42, "deterministic sampling seed")
	temperature := fs.Float64("temperature", -1, "talker sampling temperature (<0 = model default)")
	topK := fs.Int("top-k", -1, "talker top-k (<0 = model default)")
	topP := fs.Float64("top-p", -1, "talker top-p (<0 = model default)")
	subTemp := fs.Float64("sub-temperature", -1, "code predictor sampling temperature (<0 = model default)")
	subTopK := fs.Int("sub-top-k", -1, "code predictor top-k (<0 = model default)")
	subTopP := fs.Float64("sub-top-p", -1, "code predictor top-p (<0 = model default)")
	repPenalty := fs.Float64("rep-penalty", -1, "repetition penalty (<0 = model default)")
	masterFlag := fs.Bool("master", false, "apply DC removal, LUFS normalization, and soft-knee peak limiting")
	targetLUFS := fs.Float64("target-lufs", -16.0, "target integrated LUFS when --master is enabled")
	trimSilence := fs.Bool("trim-silence", false, "trim leading/trailing silence with breath-safe padding when --master is enabled")
	bestOf := fs.Int("best-of", 1, "generate N takes and keep highest-scoring take")
	scriptPath := fs.String("script", "", "batch localization script JSON path")
	outDir := fs.String("out-dir", "", "output directory for --script WAVs and manifest.json")
	listenAddr := fs.String("listen", "", "HTTP listen address for /v1/audio/speech and /healthz")
	firstChunk := fs.Int("first-chunk-frames", 0, "12Hz frames in first streaming audio chunk (0 = auto)")
	chunkFrames := fs.Int("chunk-frames", 0, "12Hz frames in subsequent audio chunks (0 = auto: 300 for --script, 16 for streaming)")
	leftContext := fs.Int("left-context-frames", qwen3tts.DefaultLeftContext, "left context frames for chunked codec decoding")
	crossfade := fs.Int("crossfade-samples", 0, "overlap-add crossfade samples at streaming chunk boundaries (0 = 240, <0 disables)")
	maxTokens := fs.Int("max-tokens", qwen3tts.DefaultMaxNewTokens, "maximum generated 12Hz codec frames")

	if err := fs.Parse(args); err != nil {
		return err
	}
	if *modelDir == "" || fs.NArg() != 0 {
		return fmt.Errorf("usage: %s", qwen3TTSUsage)
	}
	quant, err := qwen3tts.ParseQuantMode(*quantFlag)
	if err != nil {
		return err
	}

	var optTemp, optTopP, optSubTemp, optSubTopP, optRep *float64
	var optTopK, optSubTopK *int
	var optNonStream *bool
	if *temperature >= 0 {
		v := *temperature
		optTemp = &v
	}
	if *topK >= 0 {
		v := *topK
		optTopK = &v
	}
	if *topP >= 0 {
		v := *topP
		optTopP = &v
	}
	if *subTemp >= 0 {
		v := *subTemp
		optSubTemp = &v
	}
	if *subTopK >= 0 {
		v := *subTopK
		optSubTopK = &v
	}
	if *subTopP >= 0 {
		v := *subTopP
		optSubTopP = &v
	}
	if *repPenalty >= 0 {
		v := *repPenalty
		optRep = &v
	}
	switch strings.ToLower(strings.TrimSpace(*nonStreaming)) {
	case "":
	case "true", "1", "yes":
		b := true
		optNonStream = &b
	case "false", "0", "no":
		b := false
		optNonStream = &b
	default:
		return fmt.Errorf("invalid --non-streaming %q (want true or false)", *nonStreaming)
	}

	masterOpts := qwen3tts.MasterOptions{
		Enabled:         *masterFlag,
		RemoveDC:        true,
		TrimSilence:     *trimSilence,
		TrimThresholdDB: -46.0,
		PadLeadMs:       25,
		PadTrailMs:      120,
		TargetLUFS:      *targetLUFS,
		PeakLimitDBFS:   -1.0,
	}

	modes := 0
	if *text != "" {
		modes++
	}
	if *scriptPath != "" {
		modes++
	}
	if *listenAddr != "" {
		modes++
	}
	if modes != 1 {
		return fmt.Errorf("specify exactly one of --text, --script, or --listen\nusage: %s", qwen3TTSUsage)
	}
	if *text != "" && *outWAV == "" {
		return fmt.Errorf("--text requires --out <path.wav>")
	}
	if *scriptPath != "" && *outDir == "" {
		return fmt.Errorf("--script requires --out-dir <dir>")
	}

	engine, err := qwen3tts.LoadEngine(*modelDir, quant)
	if err != nil {
		return err
	}
	defer engine.Close()

	switch strings.ToLower(strings.TrimSpace(*device)) {
	case "cpu":
	case "cuda":
		if err := engine.EnableCUDA(0); err != nil {
			return err
		}
	case "metal":
		if err := engine.EnableMetal(); err != nil {
			return err
		}
	case "auto":
		if err := engine.EnableCUDA(0); err != nil {
			if mErr := engine.EnableMetal(); mErr != nil {
				// Fall back cleanly to pure-Go CPU when no GPU backend is available.
			}
		}
	default:
		return fmt.Errorf("invalid --device %q (want cpu, cuda, metal, or auto)", *device)
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	if *text != "" {
		req := qwen3tts.SynthesisRequest{
			Text:                 *text,
			Language:             *language,
			Speaker:              *speaker,
			Instruct:             *instruct,
			RefAudio:             *refAudio,
			NonStreamingMode:     optNonStream,
			Temperature:          optTemp,
			TopK:                 optTopK,
			TopP:                 optTopP,
			SubtalkerTemperature: optSubTemp,
			SubtalkerTopK:        optSubTopK,
			SubtalkerTopP:        optSubTopP,
			RepetitionPenalty:    optRep,
			Seed:                 *seed,
			MaxNewTokens:         *maxTokens,
			FirstChunkFrames:     *firstChunk,
			ChunkFrames:          *chunkFrames,
			LeftContextFrames:    *leftContext,
			CrossfadeSamples:     *crossfade,
		}
		pcm, _, stats, metrics, err := engine.SynthesizeBestOf(ctx, req, *bestOf, masterOpts)
		if err != nil {
			return err
		}
		if err := qwen3tts.WriteWAVPCM16(*outWAV, pcm, stats.SampleRate); err != nil {
			return err
		}
		fmt.Printf("wrote %s: backend=%s frames=%d duration=%.2fs ttfa=%.1fms rtf=%.3f lufs=%.1f peak=%.1fdBFS clips=%d cached_prefix=%d seed=%d eos=%v\n",
			*outWAV, stats.Backend, stats.Frames, stats.DurationSeconds, stats.TTFAMs, stats.RTF, metrics.ApproxLUFS, metrics.PeakDBFS, metrics.ClippedSamples, stats.CachedPrefixTokens, stats.Seed, stats.ReachedEOS)
		return nil
	}

	if *scriptPath != "" {
		f, err := os.Open(*scriptPath)
		if err != nil {
			return err
		}
		script, err := qwen3tts.ReadScript(f)
		_ = f.Close()
		if err != nil {
			return err
		}
		manifest, err := qwen3tts.RenderScript(ctx, engine, script, *outDir, qwen3tts.RenderOptions{
			BaseSeed:             *seed,
			MaxNewTokens:         *maxTokens,
			FirstChunkFrames:     *firstChunk,
			ChunkFrames:          *chunkFrames,
			LeftContextFrames:    *leftContext,
			CrossfadeSamples:     *crossfade,
			Temperature:          optTemp,
			TopK:                 optTopK,
			TopP:                 optTopP,
			SubtalkerTemperature: optSubTemp,
			SubtalkerTopK:        optSubTopK,
			SubtalkerTopP:        optSubTopP,
			RepetitionPenalty:    optRep,
			BestOf:               *bestOf,
			Master:               masterOpts,
			ScriptDir:            filepath.Dir(*scriptPath),
		})
		if err != nil {
			return err
		}
		fmt.Printf("rendered %d takes to %s: backend=%s audio=%.2fs wall=%.1fms rtf=%.3f mean_ttfa=%.1fms\n",
			manifest.TotalTakes, *outDir, manifest.Backend, manifest.TotalAudioSec, manifest.TotalWallMs, manifest.OverallRTF, manifest.MeanTTFAMs)
		return nil
	}

	ln, err := net.Listen("tcp", *listenAddr)
	if err != nil {
		return fmt.Errorf("listen %s: %w", *listenAddr, err)
	}
	srv := &http.Server{
		Handler:           qwen3tts.HTTPHandler(engine),
		ReadHeaderTimeout: 10 * time.Second,
	}
	go func() {
		<-ctx.Done()
		shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutCtx)
	}()
	fmt.Printf("qwen3tts listening on http://%s (backend=%s, model=%s/%s)\n",
		ln.Addr().String(), engine.BackendName(), engine.Config().TTSModelType, engine.Config().TTSModelSize)
	if err := srv.Serve(ln); err != nil && err != http.ErrServerClosed {
		return err
	}
	return nil
}
