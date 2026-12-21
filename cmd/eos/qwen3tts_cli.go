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

const qwen3TTSUsage = "eos qwen3tts --model <hf-dir> [--quant q4|q8|bf16|f32] [--device cpu|cuda|metal|auto] [--preset raw|balanced|studio|expressive] [--text \"...\" --out out.wav [--speaker name] [--language spanish] [--instruct \"...\"] [--neg-instruct \"...\" --cfg-scale 1.25] [--ref-audio ref.wav [--ref-text \"...\"] [--x-vector-only]] [--target-gender auto|male|female|none] [--expressive-score] [--min-p 0.05] [--seed 42]] [--script script.json --out-dir dir] [--listen 127.0.0.1:8080] [--audition-dir <dir> --listen 0.0.0.0:8765]"

func runQwen3TTS(args []string) error {
	fs := flag.NewFlagSet("qwen3tts", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	modelDir := fs.String("model", "", "Qwen3-TTS 12Hz Hugging Face snapshot directory")
	auditionDir := fs.String("audition-dir", "", "serve a built-in browser WAV audition player from this directory (no --model required)")
	quantFlag := fs.String("quant", "q8", "linear weight storage mode: q4, q8, bf16, or f32")
	device := fs.String("device", "auto", "execution device: cpu, cuda, metal, or auto")
	preset := fs.String("preset", "balanced", "quality preset: raw, balanced, studio, or expressive (lively prosody, min-p, expressive best-of scoring)")
	text := fs.String("text", "", "single utterance text to synthesize")
	outWAV := fs.String("out", "", "output WAV path for --text mode")
	speaker := fs.String("speaker", "", "speaker name (custom_voice models)")
	language := fs.String("language", "auto", "target language (e.g. spanish, english, auto)")
	instruct := fs.String("instruct", "", "natural-language style/voice instruction")
	negInstruct := fs.String("neg-instruct", "", "optional negative style prompt for contrastive CFG (--cfg-scale > 1)")
	cfgScale := fs.Float64("cfg-scale", 1.0, "classifier-free/contrastive instruct guidance scale (>1 activates dual-branch CFG on instruct models)")
	refAudio := fs.String("ref-audio", "", "reference WAV file for Base voice cloning (ECAPA x-vector + 12Hz ICL when --ref-text is provided)")
	refText := fs.String("ref-text", "", "transcript of --ref-audio to enable full 12Hz ICL voice cloning")
	xVectorOnly := fs.Bool("x-vector-only", false, "force x-vector-only cloning even when --ref-text is provided")
	targetGender := fs.String("target-gender", "auto", "gender gate for --best-of scoring: auto, male, female, or none")
	expressiveScore := fs.Bool("expressive-score", false, "reward natural F0 contour and dynamic range in --best-of selection")
	singMelody := fs.String("sing-melody", "", "TD-PSOLA singing melody notes (e.g. \"D4:2, F4:2, G4:2, A4:3, D4:4\")")
	singBPM := fs.Float64("sing-bpm", 72.0, "tempo (BPM) for --sing-melody")
	singVibrato := fs.Float64("sing-vibrato", 0.22, "vibrato depth in semitones for --sing-melody")
	nonStreaming := fs.String("non-streaming", "", "override non_streaming_mode (true/false; empty = model default)")
	seed := fs.Uint64("seed", 42, "deterministic sampling seed")
	temperature := fs.Float64("temperature", -1, "talker sampling temperature (<0 = model default)")
	topK := fs.Int("top-k", -1, "talker top-k (<0 = model default)")
	topP := fs.Float64("top-p", -1, "talker top-p (<0 = model default)")
	minP := fs.Float64("min-p", -1, "talker dynamic min-p threshold relative to top token (<0 = disabled)")
	subTemp := fs.Float64("sub-temperature", -1, "code predictor sampling temperature (<0 = model default)")
	subTopK := fs.Int("sub-top-k", -1, "code predictor top-k (<0 = model default)")
	subTopP := fs.Float64("sub-top-p", -1, "code predictor top-p (<0 = model default)")
	subMinP := fs.Float64("sub-min-p", -1, "code predictor dynamic min-p threshold on CPU path (<0 = disabled)")
	repPenalty := fs.Float64("rep-penalty", -1, "repetition penalty (<0 = model default)")
	masterFlag := fs.Bool("master", false, "apply DC removal, LUFS normalization, and soft-knee peak limiting")
	targetLUFS := fs.Float64("target-lufs", -16.0, "target integrated LUFS when --master is enabled")
	trimSilence := fs.Bool("trim-silence", false, "trim leading/trailing silence with breath-safe padding when --master is enabled")
	bestOf := fs.Int("best-of", 1, "generate N takes and keep highest-scoring take")
	scriptPath := fs.String("script", "", "batch localization script JSON path")
	outDir := fs.String("out-dir", "", "output directory for --script WAVs and manifest.json")
	listenAddr := fs.String("listen", "", "HTTP listen address for /v1/audio/speech (or --audition-dir player) and /healthz")
	firstChunk := fs.Int("first-chunk-frames", 0, "12Hz frames in first streaming audio chunk (0 = auto)")
	chunkFrames := fs.Int("chunk-frames", 0, "12Hz frames in subsequent audio chunks (0 = auto: 300 for --script, 16 for streaming)")
	leftContext := fs.Int("left-context-frames", qwen3tts.DefaultLeftContext, "left context frames for chunked codec decoding")
	crossfade := fs.Int("crossfade-samples", 0, "overlap-add crossfade samples at streaming chunk boundaries (0 = 240, <0 disables)")
	maxTokens := fs.Int("max-tokens", qwen3tts.DefaultMaxNewTokens, "maximum generated 12Hz codec frames")

	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("usage: %s", qwen3TTSUsage)
	}
	// Standalone browser audition server requires no model checkpoint.
	if *auditionDir != "" {
		if *listenAddr == "" {
			*listenAddr = "127.0.0.1:8765"
		}
		ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
		defer stop()
		ln, err := net.Listen("tcp", *listenAddr)
		if err != nil {
			return fmt.Errorf("listen %s: %w", *listenAddr, err)
		}
		srv := &http.Server{
			Handler:           qwen3tts.AuditionHTTPHandler(*auditionDir),
			ReadHeaderTimeout: 10 * time.Second,
		}
		go func() {
			<-ctx.Done()
			shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			_ = srv.Shutdown(shutCtx)
		}()
		fmt.Printf("qwen3tts audition player listening on http://%s (dir=%s)\n", ln.Addr().String(), *auditionDir)
		if err := srv.Serve(ln); err != nil && err != http.ErrServerClosed {
			return err
		}
		return nil
	}

	if *modelDir == "" {
		return fmt.Errorf("usage: %s", qwen3TTSUsage)
	}
	quant, err := qwen3tts.ParseQuantMode(*quantFlag)
	if err != nil {
		return err
	}

	// Track which flags were explicitly set so --preset studio only fills unset defaults.
	setFlags := make(map[string]bool)
	fs.Visit(func(f *flag.Flag) { setFlags[f.Name] = true })

	useMaster := *masterFlag
	useTrim := *trimSilence
	useLUFS := *targetLUFS
	useTemp := *temperature
	useTopK := *topK
	useTopP := *topP
	useMinP := *minP
	useRep := *repPenalty
	useSubTemp := *subTemp
	useSubTopP := *subTopP
	useExprScore := *expressiveScore
	switch strings.ToLower(strings.TrimSpace(*preset)) {
	case "", "balanced":
	case "raw":
		if !setFlags["master"] {
			useMaster = false
		}
	case "studio":
		if !setFlags["master"] {
			useMaster = true
		}
		if !setFlags["trim-silence"] {
			useTrim = true
		}
		if !setFlags["target-lufs"] {
			useLUFS = -16.0
		}
		if !setFlags["sub-temperature"] {
			useSubTemp = 0.65
		}
	case "expressive":
		if !setFlags["master"] {
			useMaster = true
		}
		if !setFlags["trim-silence"] {
			useTrim = true
		}
		if !setFlags["target-lufs"] {
			useLUFS = -16.0
		}
		if !setFlags["temperature"] {
			useTemp = 1.0
		}
		if !setFlags["min-p"] {
			useMinP = 0.05
		}
		if !setFlags["top-p"] {
			useTopP = 0.95
		}
		if !setFlags["top-k"] {
			useTopK = 50
		}
		if !setFlags["rep-penalty"] {
			useRep = 1.06
		}
		if !setFlags["sub-temperature"] {
			useSubTemp = 0.80
		}
		if !setFlags["sub-top-p"] {
			useSubTopP = 0.92
		}
		if !setFlags["expressive-score"] {
			useExprScore = true
		}
	default:
		return fmt.Errorf("invalid --preset %q (want raw, balanced, studio, or expressive)", *preset)
	}

	var melodyNotes []qwen3tts.MelodyNote
	if strings.TrimSpace(*singMelody) != "" {
		melodyNotes, err = qwen3tts.ParseMelody(*singMelody)
		if err != nil {
			return fmt.Errorf("parse --sing-melody: %w", err)
		}
	}

	var optTemp, optTopP, optMinP, optCFG, optSubTemp, optSubTopP, optSubMinP, optRep *float64
	var optTopK, optSubTopK *int
	var optNonStream *bool
	if useTemp >= 0 {
		v := useTemp
		optTemp = &v
	}
	if useTopK >= 0 {
		v := useTopK
		optTopK = &v
	}
	if useTopP >= 0 {
		v := useTopP
		optTopP = &v
	}
	if useMinP >= 0 {
		v := useMinP
		optMinP = &v
	}
	if *cfgScale > 1.0 {
		v := *cfgScale
		optCFG = &v
	}
	if useSubTemp >= 0 {
		v := useSubTemp
		optSubTemp = &v
	}
	if *subTopK >= 0 {
		v := *subTopK
		optSubTopK = &v
	}
	if useSubTopP >= 0 {
		v := useSubTopP
		optSubTopP = &v
	}
	if *subMinP >= 0 {
		v := *subMinP
		optSubMinP = &v
	}
	if useRep >= 0 {
		v := useRep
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
		Enabled:         useMaster,
		RemoveDC:        true,
		TrimSilence:     useTrim,
		TrimThresholdDB: -46.0,
		PadLeadMs:       35,
		PadTrailMs:      160,
		TargetLUFS:      useLUFS,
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
			NegInstruct:          *negInstruct,
			RefAudio:             *refAudio,
			RefText:              *refText,
			XVectorOnly:          *xVectorOnly,
			TargetGender:         *targetGender,
			ExpressiveScore:      useExprScore,
			NonStreamingMode:     optNonStream,
			Temperature:          optTemp,
			TopK:                 optTopK,
			TopP:                 optTopP,
			MinP:                 optMinP,
			CFGScale:             optCFG,
			SubtalkerTemperature: optSubTemp,
			SubtalkerTopK:        optSubTopK,
			SubtalkerTopP:        optSubTopP,
			SubtalkerMinP:        optSubMinP,
			RepetitionPenalty:    optRep,
			Seed:                 *seed,
			MaxNewTokens:         *maxTokens,
			FirstChunkFrames:     *firstChunk,
			ChunkFrames:          *chunkFrames,
			LeftContextFrames:    *leftContext,
			CrossfadeSamples:     *crossfade,
		}
		preMaster := masterOpts
		if len(melodyNotes) > 0 {
			// Apply TD-PSOLA pitch retargeting before final mastering.
			preMaster.Enabled = false
		}
		pcm, _, stats, metrics, err := engine.SynthesizeBestOf(ctx, req, *bestOf, preMaster)
		if err != nil {
			return err
		}
		if len(melodyNotes) > 0 {
			pcm, err = qwen3tts.RetargetSingingPCM16(pcm, stats.SampleRate, qwen3tts.SingOptions{
				Melody:           melodyNotes,
				BPM:              *singBPM,
				VibratoSemitones: *singVibrato,
			})
			if err != nil {
				return fmt.Errorf("singing retarget: %w", err)
			}
			if masterOpts.Enabled {
				pcm, metrics = qwen3tts.MasterPCM16(pcm, stats.SampleRate, masterOpts)
			} else {
				metrics = qwen3tts.MeasureAudio(pcm, stats.SampleRate)
			}
			stats.Samples = len(pcm)
			if stats.SampleRate > 0 {
				stats.DurationSeconds = float64(len(pcm)) / float64(stats.SampleRate)
			}
		}
		if err := qwen3tts.WriteWAVPCM16(*outWAV, pcm, stats.SampleRate); err != nil {
			return err
		}
		fmt.Printf("wrote %s: backend=%s frames=%d duration=%.2fs ttfa=%.1fms rtf=%.3f lufs=%.1f peak=%.1fdBFS f0=%.0fHz f0_iqr=%.2fst dyn=%.1fdB pauses=%d spk_cos=%.3f clips=%d cached_prefix=%d seed=%d eos=%v\n",
			*outWAV, stats.Backend, stats.Frames, stats.DurationSeconds, stats.TTFAMs, stats.RTF, metrics.ApproxLUFS, metrics.PeakDBFS, metrics.MedianF0Hz, metrics.F0IQRST, metrics.DynamicRangeDB, metrics.NaturalPauses, metrics.SpeakerCosine, metrics.ClippedSamples, stats.CachedPrefixTokens, stats.Seed, stats.ReachedEOS)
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
			MinP:                 optMinP,
			CFGScale:             optCFG,
			NegInstruct:          *negInstruct,
			SubtalkerTemperature: optSubTemp,
			SubtalkerTopK:        optSubTopK,
			SubtalkerTopP:        optSubTopP,
			SubtalkerMinP:        optSubMinP,
			RepetitionPenalty:    optRep,
			ExpressiveScore:      useExprScore,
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
