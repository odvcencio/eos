package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	"image/color"
	_ "image/jpeg"
	"image/png"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"time"

	"m31labs.dev/eos/runtime/backends/cuda"
	"m31labs.dev/eos/runtime/imagerestore"
)

func runPackDenoiser(args []string) error {
	if len(args) != 2 {
		return fmt.Errorf("usage: eos pack-denoiser <weights.bin> <model.mll>")
	}
	f, err := os.Open(args[0])
	if err != nil {
		return err
	}
	defer f.Close()
	payload, err := io.ReadAll(io.LimitReader(f, imagerestore.PayloadBytes+1))
	if err != nil {
		return err
	}
	sealed, err := imagerestore.Seal(payload)
	if err != nil {
		return err
	}
	return os.WriteFile(args[1], sealed, 0o644)
}

func runApplyDenoiserUpdate(args []string) error {
	if len(args) != 3 {
		return fmt.Errorf("usage: eos apply-denoiser-update <base.mll> <camera.eos-update> <output.mll>")
	}
	data, err := imagerestore.ApplyUpdateFiles(args[0], args[1])
	if err != nil {
		return err
	}
	f, err := os.CreateTemp(filepath.Dir(args[2]), ".denoiser-*.mll")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	if _, err := f.Write(data); err != nil {
		_ = f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(f.Name(), args[2])
}

func runDenoiseImage(args []string) error {
	fs := flag.NewFlagSet("denoise-image", flag.ContinueOnError)
	tile := fs.Int("tile-size", 0, "limit CUDA workspace using aligned tiles (multiple of 16 pixels, 0 uses the full frame)")
	strength := fs.Float64("strength", 1, "constant denoising strength in [0, 1]")
	controller := fs.String("strength-controller", "", "model-bound spatial strength controller JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	args = fs.Args()
	if len(args) != 3 {
		return fmt.Errorf("usage: eos denoise-image [flags] <model.mll> <input.png|input.jpg> <output.png>")
	}
	img, err := readDenoiseImage(args[1])
	if err != nil {
		return err
	}
	bounds := img.Bounds()
	w, h := bounds.Dx(), bounds.Dy()
	count, err := imagerestore.RGBBytes(w, h)
	if err != nil {
		return err
	}
	input := make([]byte, count)
	for y := range h {
		for x := range w {
			c := color.NRGBAModel.Convert(img.At(x+bounds.Min.X, y+bounds.Min.Y)).(color.NRGBA)
			if c.A != 255 {
				return fmt.Errorf("denoiser requires an opaque RGB image")
			}
			idx := (y*w + x) * 3
			input[idx], input[idx+1], input[idx+2] = c.R, c.G, c.B
		}
	}
	runner, err := newDenoiseRunner(args[0], w, h, *strength, *controller, *tile)
	if err != nil {
		return err
	}
	defer runner.Close()
	output := make([]float32, count)
	if err := runner.RunRGB(input, output); err != nil {
		return err
	}
	result := image.NewNRGBA(image.Rect(0, 0, w, h))
	for i := range count / 3 {
		for c := range 3 {
			result.Pix[i*4+c] = uint8(math.Round(float64(output[i*3+c]) * 255))
		}
		result.Pix[i*4+3] = 255
	}
	f, err := os.Create(args[2])
	if err != nil {
		return err
	}
	if err := png.Encode(f, result); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}

func newDenoiseRunner(modelPath string, width, height int, strength float64, controllerPath string, tile int) (*denoiseRunner, error) {
	if !(strength >= 0 && strength <= 1) || (controllerPath != "" && strength != 1) {
		return nil, fmt.Errorf("select either --strength in [0, 1] or --strength-controller")
	}
	r, err := planDenoiseTiles(width, height, tile, controllerPath != "")
	if err != nil {
		return nil, err
	}
	model, err := imagerestore.Read(modelPath)
	if err != nil {
		return nil, err
	}
	var controller *imagerestore.StrengthController
	if controllerPath != "" {
		controller, err = imagerestore.ReadStrengthController(controllerPath)
		if err != nil {
			return nil, err
		}
	}
	r.device, err = cuda.NewTinyDenoiserWithStrength(model, r.width, r.height, float32(strength), controller)
	if err != nil {
		return nil, err
	}
	return r, nil
}

func readDenoiseImage(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	config, _, err := image.DecodeConfig(f)
	if err != nil {
		return nil, err
	}
	if _, err := imagerestore.RGBBytes(config.Width, config.Height); err != nil {
		return nil, err
	}
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return nil, err
	}
	img, _, err := image.Decode(f)
	return img, err
}

func runBenchDenoiser(args []string) error {
	fs := flag.NewFlagSet("bench-denoiser", flag.ContinueOnError)
	tile := fs.Int("tile-size", 0, "limit CUDA workspace using aligned tiles (multiple of 16 pixels, 0 uses the full frame)")
	width := fs.Int("width", 256, "frame width")
	height := fs.Int("height", 256, "frame height")
	warmup := fs.Int("warmup", 12, "untimed passes on the first frame")
	output := fs.String("predictions", "", "optional clamped float32 little-endian RGB output")
	samples := fs.Bool("latency-samples", false, "include the individual warm request timings in JSON")
	strength := fs.Float64("strength", 1, "constant denoising strength in [0, 1]")
	controller := fs.String("strength-controller", "", "model-bound spatial strength controller JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 2 || *warmup < 0 {
		return fmt.Errorf("usage: eos bench-denoiser [flags] <model.mll> <frames.rgb>")
	}
	frameBytes, err := imagerestore.RGBBytes(*width, *height)
	if err != nil {
		return err
	}
	inputFile, err := os.Open(fs.Arg(1))
	if err != nil {
		return err
	}
	defer inputFile.Close()
	info, err := inputFile.Stat()
	if err != nil {
		return err
	}
	if info.Size() == 0 || info.Size()%int64(frameBytes) != 0 {
		return fmt.Errorf("input must contain whole RGB8 frames of %d bytes", frameBytes)
	}
	modelSize, err := os.Stat(fs.Arg(0))
	if err != nil {
		return err
	}
	started := time.Now()
	runner, err := newDenoiseRunner(fs.Arg(0), *width, *height, *strength, *controller, *tile)
	if err != nil {
		return err
	}
	defer runner.Close()
	load := time.Since(started)
	var predictions *bufio.Writer
	var outputFile *os.File
	if *output != "" {
		outputFile, err = os.OpenFile(*output, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
		if err != nil {
			return err
		}
		defer outputFile.Close()
		predictions = bufio.NewWriterSize(outputFile, 1<<20)
	}
	input := make([]byte, frameBytes)
	pixels := make([]float32, frameBytes)
	var times []float64
	for range info.Size() / int64(frameBytes) {
		if _, err := io.ReadFull(inputFile, input); err != nil {
			return err
		}
		if len(times) == 0 {
			for range *warmup {
				if err := runner.RunRGB(input, pixels); err != nil {
					return err
				}
			}
		}
		start := time.Now()
		if err := runner.RunRGB(input, pixels); err != nil {
			return err
		}
		times = append(times, milliseconds(time.Since(start)))
		if predictions != nil {
			if err := binary.Write(predictions, binary.LittleEndian, pixels); err != nil {
				return err
			}
		}
	}
	if predictions != nil {
		if err := predictions.Flush(); err != nil {
			return err
		}
		if err := outputFile.Close(); err != nil {
			return err
		}
	}
	slices.Sort(times)
	p := func(q float64) float64 { return times[int(math.Ceil(q*float64(len(times))))-1] }
	strengthMode := "constant"
	if *controller != "" {
		strengthMode = "controller"
	}
	report := map[string]any{
		"backend": "cuda", "execution": "resident_packed_q4_fp16_activations_fp32_accumulate",
		"strength_mode":   strengthMode,
		"denoiser_passes": 1, "cuda_submission": "single_stream_batch",
		"width": *width, "height": *height, "frames": len(times), "warmup": *warmup,
		"p50_ms": p(.50), "p95_ms": p(.95), "p99_ms": p(.99), "load_ms": milliseconds(load),
		"device_allocation_bytes": runner.DeviceBytes(), "packed_weight_bytes": imagerestore.PayloadBytes,
		"model_file_bytes": modelSize.Size(), "host_image_buffer_bytes": len(input) + len(pixels)*4 + len(runner.input) + len(runner.output)*4,
	}
	if *tile != 0 {
		report["tile_size"] = *tile
		report["device_width"], report["device_height"] = runner.width, runner.height
		report["tiles_per_frame"] = runner.tiles
		if runner.tiles > 1 {
			report["cuda_submission"] = "sequential_tiles"
		}
	}
	if *samples {
		report["latency_samples_ms"] = times
	}
	return json.NewEncoder(os.Stdout).Encode(report)
}

func milliseconds(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }
