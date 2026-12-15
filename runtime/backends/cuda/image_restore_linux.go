//go:build linux && cgo

package cuda

/*
#include <cuda.h>
*/
import "C"

import (
	"fmt"
	"math"
	"sync"

	"m31labs.dev/eos/runtime/imagerestore"
)

// The layer graph stays on device. Intermediate images use FP16 storage with
// FP32 convolutions. Each block expands its Q4 weights into registers/shared
// memory and the full-resolution output layer fuses both residual additions.
const tinyDenoiserCUDA = `
__device__ __forceinline__ float half_to_float(unsigned short bits) {
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

__device__ __forceinline__ unsigned short float_to_half(float value) {
    unsigned short bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bits;
}

template<int Inputs, int Outputs, int Mode>
__device__ void denoise_layer(const void* input, void* output, const unsigned short* skip,
    const unsigned char* rgb, const unsigned char* weights, const unsigned short* bias,
    const float* scales, int iw, int ih, int ow, int oh, int sw, int sh, int strength_bits) {
    constexpr bool q4 = Mode > 0 && Mode < 4;
    __shared__ float expand[Inputs * Outputs * 9];
    for (int i = threadIdx.x; i < Inputs * Outputs * 9; i += blockDim.x) {
        int channel = i % Outputs;
        int physical = channel * Inputs * 9 + i / Outputs;
        if (q4) {
            unsigned char word = weights[physical / 2];
            int code = ((word >> (4 * (physical & 1))) & 15) - 8;
            expand[i] = ((float)code) * scales[channel];
        } else {
            expand[i] = half_to_float(((const unsigned short*)weights)[physical]);
        }
    }
    __syncthreads();
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= ow * oh * Outputs) return;
    int outChannel = index % Outputs;
    int px = index / Outputs % ow;
    int py = index / Outputs / ow;
    constexpr int stride = Mode == 1 ? 2 : 1;
    int boundW = Mode == 3 ? ow : iw;
    int boundH = Mode == 3 ? oh : ih;
    float sum = half_to_float(bias[outChannel]);
    for (int ky = 0; ky < 3; ++ky) {
        int y = py * stride + ky - 1;
        if (y < 0 || y >= boundH) continue;
        int iy = Mode == 3 ? y * ih / oh : y;
        for (int kx = 0; kx < 3; ++kx) {
            int x = px * stride + kx - 1;
            if (x < 0 || x >= boundW) continue;
            int ix = Mode == 3 ? x * iw / ow : x;
            int src = (iy * iw + ix) * Inputs;
            int skipIndex = Mode == 4 ? ((y * sh / ih) * sw + x * sw / iw) * Inputs : 0;
            for (int c = 0; c < Inputs; ++c) {
                float v = Mode == 0 ? ((const unsigned char*)input)[src + c] * (1.0f / 255.0f)
                                    : half_to_float(((const unsigned short*)input)[src + c]);
                if (Mode == 4) v += half_to_float(skip[skipIndex + c]);
                float w = expand[((c * 3 + ky) * 3 + kx) * Outputs + outChannel];
                sum = fmaf(v, w, sum);
            }
        }
    }
    if (Mode == 4) {
        float source = rgb[index] * (1.0f / 255.0f);
        float denoised = fminf(fmaxf(sum + source, 0.0f), 1.0f);
        float strength = __int_as_float(strength_bits);
        ((float*)output)[index] = strength == 1.0f ? denoised : fmaf(strength, denoised - source, source);
    } else {
        float v = sum / (1.0f + expf(-sum));
        if (Mode == 3) v += half_to_float(skip[index]);
        ((unsigned short*)output)[index] = float_to_half(v);
    }
}

extern "C" __global__ void eos_tiny_denoise(const void* input, void* output, const unsigned short* skip,
    const unsigned char* rgb, const unsigned char* weights, const unsigned short* bias,
    const float* scales, int iw, int ih, int ow, int oh, int sw, int sh, int mode, int strength_bits) {
    switch (mode) {
    case 0: denoise_layer<3,16,0>(input,output,skip,rgb,weights,bias,scales,iw,ih,ow,oh,sw,sh,strength_bits); break;
    case 1: denoise_layer<16,16,1>(input,output,skip,rgb,weights,bias,scales,iw,ih,ow,oh,sw,sh,strength_bits); break;
    case 2: denoise_layer<16,16,2>(input,output,skip,rgb,weights,bias,scales,iw,ih,ow,oh,sw,sh,strength_bits); break;
    case 3: denoise_layer<16,16,3>(input,output,skip,rgb,weights,bias,scales,iw,ih,ow,oh,sw,sh,strength_bits); break;
    case 4: denoise_layer<16,3,4>(input,output,skip,rgb,weights,bias,scales,iw,ih,ow,oh,sw,sh,strength_bits); break;
    }
}
`

type tinyDenoiseLayer struct {
	weight, bias, scale C.CUdeviceptr
	input, output, skip C.CUdeviceptr
	iw, ih, ow, oh      int
	sw, sh              int
	mode, channels      int
}

type TinyDenoiser struct {
	mu            sync.Mutex
	rt            *deviceRuntime
	kernel        *auxKernel
	controller    *tinyDenoiserController
	buffers       []C.CUdeviceptr
	layers        [imagerestore.LayerCount]tinyDenoiseLayer
	input, output C.CUdeviceptr
	pixels        int
	strengthBits  C.int
	deviceBytes   int64
	launches      cudaTypedBatch
}

// NewTinyDenoiser binds sealed weights and creates a batch-one CUDA workspace
// for the given dimensions. Repeated inference reuses all device allocations.
func NewTinyDenoiser(model *imagerestore.Model, width, height int) (*TinyDenoiser, error) {
	return NewTinyDenoiserWithStrength(model, width, height, 1, nil)
}

// NewTinyDenoiserWithStrength applies either a constant residual strength or
// a model-bound controller, while keeping the denoiser weights resident.
func NewTinyDenoiserWithStrength(model *imagerestore.Model, width, height int, strength float32, controller *imagerestore.StrengthController) (*TinyDenoiser, error) {
	pixels, err := imagerestore.RGBBytes(width, height)
	if err != nil {
		return nil, err
	}
	if model == nil {
		return nil, fmt.Errorf("CUDA denoiser requires a model")
	}
	if !imagerestore.ValidStrength(strength) || (controller != nil && strength != 1) {
		return nil, fmt.Errorf("denoiser requires either a strength in [0, 1] or a learned controller")
	}
	if controller != nil {
		if err := controller.ValidateFor(model); err != nil {
			return nil, err
		}
	}
	rt, err := newDeviceRuntime()
	if err != nil {
		return nil, err
	}
	d := &TinyDenoiser{rt: rt, pixels: pixels, strengthBits: C.int(math.Float32bits(strength))}
	if err := d.initialize(model, width, height); err != nil {
		d.Close()
		return nil, err
	}
	if controller != nil {
		if err := d.initializeController(controller, width, height); err != nil {
			d.Close()
			return nil, err
		}
	}
	d.prepareLaunches()
	return d, nil
}

func (d *TinyDenoiser) initialize(model *imagerestore.Model, width, height int) error {
	kernel, err := d.rt.compileAuxKernel(tinyDenoiserCUDA, "eos_tiny_denoise")
	if err != nil {
		return err
	}
	d.kernel = kernel
	halfW, halfH := (width+1)/2, (height+1)/2
	quarterW, quarterH := (halfW+1)/2, (halfH+1)/2
	var allocs [6]C.CUdeviceptr
	for i, size := range []int{d.pixels, 4 * d.pixels, width * height * 32, halfW * halfH * 32, quarterW * quarterH * 32, quarterW * quarterH * 32} {
		ptr, err := d.allocate(size)
		if err != nil {
			return err
		}
		allocs[i] = ptr
	}
	d.input, d.output = allocs[0], allocs[1]
	detail, half, quarter, body := allocs[2], allocs[3], allocs[4], allocs[5]
	d.layers = [imagerestore.LayerCount]tinyDenoiseLayer{
		{input: d.input, output: detail, iw: width, ih: height, ow: width, oh: height, mode: 0, channels: 16},
		{input: detail, output: half, iw: width, ih: height, ow: halfW, oh: halfH, mode: 1, channels: 16},
		{input: half, output: quarter, iw: halfW, ih: halfH, ow: quarterW, oh: quarterH, mode: 1, channels: 16},
		{input: quarter, output: body, iw: quarterW, ih: quarterH, ow: quarterW, oh: quarterH, mode: 2, channels: 16},
		{input: body, output: half, skip: half, iw: quarterW, ih: quarterH, ow: halfW, oh: halfH, mode: 3, channels: 16},
		{input: detail, output: d.output, skip: half, iw: width, ih: height, ow: width, oh: height, sw: halfW, sh: halfH, mode: 4, channels: 3},
	}
	for i := range d.layers {
		layer := &d.layers[i]
		data := model.Layer(i)
		destinations := []*C.CUdeviceptr{&layer.weight, &layer.bias, &layer.scale}
		for j, src := range [][]byte{data.Weight, data.Bias, data.Scale} {
			if len(src) == 0 {
				continue
			}
			ptr, err := d.allocate(len(src))
			if err != nil {
				return err
			}
			if err := d.rt.copyBytesToBuffer(ptr, src); err != nil {
				return err
			}
			*destinations[j] = ptr
		}
	}
	return nil
}

func (d *TinyDenoiser) allocate(size int) (C.CUdeviceptr, error) {
	ptr, err := d.rt.allocBytes(size)
	if err == nil {
		d.buffers = append(d.buffers, ptr)
		d.deviceBytes += int64(size)
	}
	return ptr, err
}

// DeviceBytes reports total live explicit allocations, including packed
// weights, activation buffers, and transfer buffers for the runner's shape.
func (d *TinyDenoiser) DeviceBytes() int64 { return d.deviceBytes }

func (d *TinyDenoiser) prepareLaunches() {
	for _, l := range d.layers {
		const block = 128
		grid := (l.ow*l.oh*l.channels + block - 1) / block
		d.launches.add(d.kernel, grid, block,
			cudaPointerLaunchArg(l.input), cudaPointerLaunchArg(l.output), cudaPointerLaunchArg(l.skip),
			cudaPointerLaunchArg(d.input), cudaPointerLaunchArg(l.weight), cudaPointerLaunchArg(l.bias), cudaPointerLaunchArg(l.scale),
			cudaIntLaunchArg(C.int(l.iw)), cudaIntLaunchArg(C.int(l.ih)), cudaIntLaunchArg(C.int(l.ow)), cudaIntLaunchArg(C.int(l.oh)),
			cudaIntLaunchArg(C.int(l.sw)), cudaIntLaunchArg(C.int(l.sh)), cudaIntLaunchArg(C.int(l.mode)),
			cudaIntLaunchArg(d.strengthBits),
		)
	}
	if d.controller != nil {
		d.appendControllerLaunches()
	}
}

// RunRGB processes interleaved RGB bytes and writes clamped, interleaved floats.
func (d *TinyDenoiser) RunRGB(input []byte, output []float32) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.rt == nil {
		return fmt.Errorf("CUDA denoiser is closed")
	}
	if len(input) != d.pixels || len(output) != d.pixels {
		return fmt.Errorf("CUDA denoiser needs %d RGB elements in each buffer", d.pixels)
	}
	if err := d.rt.copyBytesToBuffer(d.input, input); err != nil {
		return err
	}
	if err := d.rt.launchTypedBatch(&d.launches); err != nil {
		return fmt.Errorf("CUDA denoiser forward: %w", err)
	}
	return d.rt.downloadFloat32(output, d.output)
}

func (d *TinyDenoiser) Close() {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.rt == nil {
		return
	}
	for _, ptr := range d.buffers {
		_ = d.rt.freeBuffer(ptr)
	}
	d.rt.destroyAuxKernel(d.kernel)
	if d.controller != nil {
		d.rt.destroyAuxKernel(d.controller.kernel)
	}
	d.rt.close()
	d.rt = nil
}
