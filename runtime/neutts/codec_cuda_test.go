package neutts

import (
	"context"
	"math"
	"os"
	"testing"
	"time"
)

func syntheticNeuCodec() *NeuCodec {
	fill := func(n int, seed uint32) []float32 {
		out := make([]float32, n)
		x := seed + 1
		for i := range out {
			x = x*1664525 + 1013904223
			out[i] = (float32(int32(x>>8)&0xffff)/32768.0 - 1.0) * 0.02
		}
		return out
	}
	proj := func(in, out, taps int, bias bool, seed uint32) codecProjection {
		p := codecProjection{in: in, out: out, taps: taps, weight: fill(out*in*taps, seed)}
		if bias {
			p.bias = fill(out, seed+7)
		}
		return p
	}
	norm := func(bias bool, seed uint32) codecNorm {
		n := codecNorm{weight: fill(codecWidth, seed)}
		for i := range n.weight {
			n.weight[i] += 1.0
		}
		if bias {
			n.bias = fill(codecWidth, seed+13)
		}
		return n
	}
	res := func(seed uint32) codecResidual {
		return codecResidual{
			norm1: norm(true, seed+1), norm2: norm(true, seed+2),
			conv1: proj(codecWidth, codecWidth, 3, true, seed+3),
			conv2: proj(codecWidth, codecWidth, 3, true, seed+4),
		}
	}
	c := &NeuCodec{
		fsq:       proj(8, 2048, 1, true, 10),
		expand:    proj(2048, codecWidth, 1, true, 20),
		embed:     proj(codecWidth, codecWidth, 7, true, 30),
		spectrum:  proj(codecWidth, codecFFTSize+2, 1, true, 40),
		finalNorm: norm(true, 50),
		fft:       newInverseCodecFFT(),
	}
	for i := range c.prior {
		c.prior[i] = res(uint32(100 + i*10))
		c.post[i] = res(uint32(200 + i*10))
	}
	for i := range c.blocks {
		base := uint32(300 + i*20)
		c.blocks[i] = codecBlock{
			attNorm: norm(false, base+1), ffnNorm: norm(false, base+2),
			qkv:  proj(codecWidth, 3*codecWidth, 1, false, base+3),
			out:  proj(codecWidth, codecWidth, 1, false, base+4),
			up:   proj(codecWidth, 4*codecWidth, 1, false, base+5),
			down: proj(4*codecWidth, codecWidth, 1, false, base+6),
		}
	}
	return c
}

func TestNeuCodecCUDAParity(t *testing.T) {
	if os.Getenv("EOS_TEST_NEUCODEC_CUDA") != "1" {
		t.Skip("set EOS_TEST_NEUCODEC_CUDA=1 to run CUDA NeuCodec parity test")
	}
	var codec *NeuCodec
	if path := os.Getenv("EOS_NEUCODEC_PATH"); path != "" {
		var err error
		codec, err = OpenCodec(path)
		if err != nil {
			t.Fatal(err)
		}
	} else {
		codec = syntheticNeuCodec()
	}
	defer codec.Close()

	codes := make([]uint16, 75)
	for i := range codes {
		codes[i] = uint16((i*257 + 131) & 0xffff)
	}
	ctx := context.Background()

	cpuStart := time.Now()
	want, err := codec.Decode(ctx, codes)
	if err != nil {
		t.Fatal(err)
	}
	cpuDur := time.Since(cpuStart)

	if err := codec.EnableCUDA(); err != nil {
		t.Fatalf("EnableCUDA: %v", err)
	}
	// Warmup once
	if _, err := codec.Decode(ctx, codes); err != nil {
		t.Fatalf("CUDA warmup Decode: %v", err)
	}
	spec := make([]float32, len(codes)*(codecFFTSize+2))
	specStart := time.Now()
	if err := codec.cuda.DecodeSpectrum(codes, spec); err != nil {
		t.Fatalf("CUDA DecodeSpectrum: %v", err)
	}
	specDur := time.Since(specStart)

	got := make([]float32, len(codes)*FrameSamples)
	gpuStart := time.Now()
	if err := codec.cuda.DecodeWaveform(codes, got); err != nil {
		t.Fatalf("CUDA DecodeWaveform: %v", err)
	}
	gpuDur := time.Since(gpuStart)
	istftDur := gpuDur - specDur

	if len(got) != len(want) {
		t.Fatalf("len(got)=%d want=%d", len(got), len(want))
	}
	var sigPow, errPow, maxAbs float64
	for i := range want {
		w, g := float64(want[i]), float64(got[i])
		d := math.Abs(w - g)
		if d > maxAbs {
			maxAbs = d
		}
		sigPow += w * w
		errPow += (w - g) * (w - g)
	}
	snr := 10 * math.Log10(sigPow/max(errPow, 1e-30))
	t.Logf("NeuCodec 75 frames: CPU=%v GPU_full=%v (spec=%v istft_delta=%v) (%.1fx speedup) max|delta|=%.3e SNR=%.2f dB",
		cpuDur, gpuDur, specDur, istftDur, float64(cpuDur)/float64(gpuDur), maxAbs, snr)
	if snr < 95.0 {
		t.Fatalf("CUDA NeuCodec SNR %.2f dB < 95 dB (max|delta|=%.3e)", snr, maxAbs)
	}
}
