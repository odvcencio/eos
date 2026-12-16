package main

import (
	"context"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"time"

	"m31labs.dev/eos/runtime/neutts"
)

const speechUsage = "eos speech --lm <air.mll> --codec <decoder.safetensors> --voice-pack <voice.json> [--device cpu|cuda|auto] [--adapter path] [--prefill-cache path] [--first-chunk-frames 25] [--open-text] [--script cues.json] [--listen 127.0.0.1:8080 | --render-dir path [--render-seed N]] [--max-tokens 384]"

func runSpeech(args []string) error {
	fs := flag.NewFlagSet("speech", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	lm := fs.String("lm", "", "NeuTTS Air .mll from eos import-lm")
	codecPath := fs.String("codec", "", "FP32 NeuCodec decoder-only safetensors")
	voice := fs.String("voice-pack", "", "pilot voice pack JSON with compiled prompts")
	device := fs.String("device", "cpu", "execution device: cpu, cuda, or auto")
	adapter := fs.String("adapter", "", "optional .needle or Hugging Face PEFT LoRA directory")
	address := fs.String("listen", "127.0.0.1:8080", "HTTP listen address")
	renderDir := fs.String("render-dir", "", "write all voice-pack cues as WAV files to a new directory")
	var renderSeeds []uint64
	fs.Func("render-seed", "sampling seed for WAV rendering (repeat for multiple takes, default 42)", func(value string) error {
		seed, err := strconv.ParseUint(value, 10, 64)
		if err != nil {
			return err
		}
		renderSeeds = append(renderSeeds, seed)
		return nil
	})
	tokens := fs.Int("max-tokens", 384, "maximum generated tokens per request")
	prefillCache := fs.String("prefill-cache", "", "load or build a prompt-state file for every cue before serving")
	firstFrames := fs.Int("first-chunk-frames", neutts.DefaultFirstChunkFrames, "number of 20 ms frames in the first audio chunk")
	scriptPath := fs.String("script", "", "JSON cues with optional delivery text and stressed IPA pronunciations")
	openText := fs.Bool("open-text", false, "allow arbitrary English text via runtime espeak-ng G2P in addition to voice-pack cues")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *lm == "" || *codecPath == "" || *voice == "" || fs.NArg() != 0 {
		return fmt.Errorf("usage: %s", speechUsage)
	}
	if len(renderSeeds) > 0 && *renderDir == "" {
		return fmt.Errorf("--render-seed requires --render-dir")
	}
	codec, err := neutts.OpenCodec(*codecPath)
	if err != nil {
		return err
	}
	air, err := neutts.OpenAirWithAdapter(*lm, *voice, codec, *tokens, *adapter)
	if err != nil {
		return err
	}
	defer air.Close()
	switch *device {
	case "cpu":
	case "cuda":
		if err := air.EnableCUDA(); err != nil {
			return err
		}
	case "auto":
		if err := air.EnableCUDA(); err != nil {
			fmt.Fprintf(os.Stderr, "NeuTTS CUDA unavailable (%v), falling back to CPU\n", err)
		}
	default:
		return fmt.Errorf("invalid --device %q (want cpu, cuda, or auto)", *device)
	}
	air, err = air.WithFirstChunkFrames(*firstFrames)
	if err != nil {
		return err
	}
	if *openText {
		air, err = air.WithOpenText(true)
		if err != nil {
			return err
		}
	}
	if *scriptPath != "" {
		file, err := os.Open(*scriptPath)
		if err != nil {
			return err
		}
		script, err := neutts.ReadScript(file)
		file.Close()
		if err != nil {
			return fmt.Errorf("read NeuTTS script: %w", err)
		}
		for _, line := range script.Lines {
			if line.Pickup && (*renderDir == "" || *prefillCache != "") {
				return fmt.Errorf("cue %q: pickup requires --render-dir without --prefill-cache", line.ID)
			}
		}
		ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
		air, err = air.WithScript(ctx, script)
		stop()
		if err != nil {
			return err
		}
	}
	fmt.Fprintf(os.Stderr, "NeuTTS ready on %s (codec=%s, open-text=%v)\n", air.BackendName(), codec.BackendName(), air.OpenTextEnabled())
	if *prefillCache != "" && air.BackendName() == "cpu" {
		ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
		fmt.Fprintln(os.Stderr, "Preparing NeuTTS cue prompt states")
		air, err = air.WithPrefillCache(ctx, *prefillCache)
		stop()
		if err != nil {
			return err
		}
		stats := air.PrefillCacheStats()
		fmt.Fprintf(os.Stderr, "NeuTTS prompt cache %s with %d cues and %d payload bytes\n", stats.Source, stats.Entries, stats.Bytes)
	}
	if *renderDir != "" {
		ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
		defer stop()
		count, err := air.RenderWAVs(ctx, *renderDir, os.Stderr, renderSeeds...)
		if err != nil {
			return err
		}
		fmt.Printf("Rendered %d WAVs to %s\n", count, *renderDir)
		return nil
	}
	listener, err := net.Listen("tcp", *address)
	if err != nil {
		return err
	}
	server := &http.Server{
		Handler:           neutts.HTTPHandler(air),
		ReadTimeout:       15 * time.Second,
		ReadHeaderTimeout: 5 * time.Second,
		IdleTimeout:       30 * time.Second,
	}
	fmt.Println(listener.Addr())
	return server.Serve(listener)
}
