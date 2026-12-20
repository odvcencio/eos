package main

import (
	"context"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"time"

	"m31labs.dev/eos/runtime/qwen3tts"
)

const qwen3TTSUsage = "eos qwen3tts --model <hf-dir> [--quant q8|bf16|f32] [--device cpu|cuda|metal|auto] [--text \"...\" --out out.wav [--speaker name] [--language spanish] [--instruct \"...\"] [--seed 42]] [--script script.json --out-dir dir] [--listen 127.0.0.1:8080] [--first-chunk-frames 4] [--chunk-frames 16] [--max-tokens 2048]"

func runQwen3TTS(args []string) error {
	fs := flag.NewFlagSet("qwen3tts", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	modelDir := fs.String("model", "", "Qwen3-TTS 12Hz Hugging Face snapshot directory")
	quantFlag := fs.String("quant", "q8", "linear weight storage mode: q8, bf16, or f32")
	device := fs.String("device", "auto", "execution device: cpu, cuda, metal, or auto")
	text := fs.String("text", "", "single utterance text to synthesize")
	outWAV := fs.String("out", "", "output WAV path for --text mode")
	speaker := fs.String("speaker", "", "speaker name (custom_voice models)")
	language := fs.String("language", "auto", "target language (e.g. spanish, english, auto)")
	instruct := fs.String("instruct", "", "natural-language style/voice instruction")
	seed := fs.Uint64("seed", 42, "deterministic sampling seed")
	scriptPath := fs.String("script", "", "batch localization script JSON path")
	outDir := fs.String("out-dir", "", "output directory for --script WAVs and manifest.json")
	listenAddr := fs.String("listen", "", "HTTP listen address for /v1/audio/speech and /healthz")
	firstChunk := fs.Int("first-chunk-frames", qwen3tts.DefaultFirstChunkFrames, "12Hz frames in first streaming audio chunk")
	chunkFrames := fs.Int("chunk-frames", qwen3tts.DefaultChunkFrames, "12Hz frames in subsequent streaming audio chunks")
	leftContext := fs.Int("left-context-frames", qwen3tts.DefaultLeftContext, "left context frames for chunked codec decoding")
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
		pcm, _, stats, err := engine.Synthesize(ctx, qwen3tts.SynthesisRequest{
			Text:              *text,
			Language:          *language,
			Speaker:           *speaker,
			Instruct:          *instruct,
			Seed:              *seed,
			MaxNewTokens:      *maxTokens,
			FirstChunkFrames:  *firstChunk,
			ChunkFrames:       *chunkFrames,
			LeftContextFrames: *leftContext,
		})
		if err != nil {
			return err
		}
		if err := qwen3tts.WriteWAVPCM16(*outWAV, pcm, stats.SampleRate); err != nil {
			return err
		}
		fmt.Printf("wrote %s: backend=%s frames=%d duration=%.2fs ttfa=%.1fms rtf=%.3f cached_prefix=%d eos=%v\n",
			*outWAV, stats.Backend, stats.Frames, stats.DurationSeconds, stats.TTFAMs, stats.RTF, stats.CachedPrefixTokens, stats.ReachedEOS)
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
			BaseSeed:          *seed,
			MaxNewTokens:      *maxTokens,
			FirstChunkFrames:  *firstChunk,
			ChunkFrames:       *chunkFrames,
			LeftContextFrames: *leftContext,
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
