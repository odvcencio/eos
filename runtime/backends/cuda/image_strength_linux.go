//go:build linux && cgo

package cuda

/*
#include <cuda.h>
*/
import "C"

import (
	"math"

	"m31labs.dev/eos/runtime/imagerestore"
)

const tinyDenoiserStrengthCUDA = `
constexpr int coarse_tile = 16;
constexpr int fine_tile = 8;
constexpr int local_features = 12;
constexpr int extended_features = 16;

template<int Inputs, int Hidden>
__device__ float strength_mlp(const float* f, const float* parameters) {
    const float* output_weights = parameters + 1 + Hidden * (Inputs + 1);
    float gain = parameters[0] + output_weights[0];
    for (int h = 0; h < Hidden; ++h) {
        const float* row = parameters + 1 + h * (Inputs + 1);
        float value = row[0];
        for (int i = 0; i < Inputs; ++i) value = fmaf(row[i + 1], f[i], value);
        gain = fmaf(output_weights[h + 1], tanhf(value), gain);
    }
    return __saturatef(gain);
}

// A block measures one tile. Each thread handles one 2x2 cell.
// The contextual path also measures Haar subbands over 4x4 cells.
template<bool Context, int Tile>
__device__ void measure_tile(const unsigned char* rgb, const float* output, const float* parameters,
    float* strengths, float* features, int width, int height, int tile_cols) {
    constexpr int cells = Tile / 2;
    constexpr int samples = cells * cells;
    constexpr int warp_width = samples < 32 ? samples : 32;
    constexpr int warps = (samples + 31) / 32;
    int cell_x = threadIdx.x % cells, cell_y = threadIdx.x / cells;
    int x = (blockIdx.x % tile_cols) * Tile + 2 * cell_x;
    int y = (blockIdx.x / tile_cols) * Tile + 2 * cell_y;
    int x0 = min(x, width - 1), x1 = min(x + 1, width - 1);
    int y0 = min(y, height - 1), y1 = min(y + 1, height - 1);
    int a = 3 * (y0 * width + x0), b = 3 * (y0 * width + x1);
    int c = 3 * (y1 * width + x0), d = 3 * (y1 * width + x1);
    enum { light, light2, checker, activity, low_e, hv_e, diag_e, hv_dot, diag_dot, drift,
           mid_noisy = drift + 3, mid_residual, mid_dot, context_count };
    constexpr int count = Context ? context_count : mid_noisy;
    float stat[count] = {};
    __shared__ float coarse_rgb[3][samples], coarse_residual[3][samples];
    for (int channel = 0; channel < 3; ++channel) {
        float xa = rgb[a + channel] * (1.0f / 255.0f), xb = rgb[b + channel] * (1.0f / 255.0f);
        float xc = rgb[c + channel] * (1.0f / 255.0f), xd = rgb[d + channel] * (1.0f / 255.0f);
        float ra = output[a + channel] - xa, rb = output[b + channel] - xb;
        float rc = output[c + channel] - xc, rd = output[d + channel] - xd;
        float l = .25f * (xa + xb + xc + xd);
        float h = .25f * (xa + xb - xc - xd), v = .25f * (xa - xb + xc - xd);
        float q = .25f * (xa - xb - xc + xd);
        float rl = .25f * (ra + rb + rc + rd);
        float rh = .25f * (ra + rb - rc - rd), rv = .25f * (ra - rb + rc - rd);
        float rq = .25f * (ra - rb - rc + rd);
        stat[light] += (channel == 1 ? .5f : .25f) * l;
        stat[checker] += q * q;
        stat[activity] += h * h + v * v;
        stat[low_e] += rl * rl;
        stat[hv_e] += rh * rh + rv * rv;
        stat[diag_e] += rq * rq;
        stat[hv_dot] -= rh * h + rv * v;
        stat[diag_dot] -= rq * q;
        stat[drift + channel] = rl;
        if (Context) {
            coarse_rgb[channel][threadIdx.x] = l;
            coarse_residual[channel][threadIdx.x] = rl;
        }
    }
    if (Context) {
        __syncthreads();
        int i = threadIdx.x;
        if ((cell_x & 1) == 0 && (cell_y & 1) == 0) {
            for (int channel = 0; channel < 3; ++channel) {
                const float* x4 = coarse_rgb[channel] + i;
                const float* r4 = coarse_residual[channel] + i;
                float h = .25f * (x4[0] + x4[1] - x4[cells] - x4[cells + 1]);
                float v = .25f * (x4[0] - x4[1] + x4[cells] - x4[cells + 1]);
                float q = .25f * (x4[0] - x4[1] - x4[cells] + x4[cells + 1]);
                float rh = .25f * (r4[0] + r4[1] - r4[cells] - r4[cells + 1]);
                float rv = .25f * (r4[0] - r4[1] + r4[cells] - r4[cells + 1]);
                float rq = .25f * (r4[0] - r4[1] - r4[cells] + r4[cells + 1]);
                stat[mid_noisy] += h * h + v * v + q * q;
                stat[mid_residual] += rh * rh + rv * rv + rq * rq;
                stat[mid_dot] -= rh * h + rv * v + rq * q;
            }
        }
    }
    stat[light2] = stat[light] * stat[light];
    __shared__ float warp[warps][count];
    const unsigned int lanes = __activemask();
    #pragma unroll
    for (int i = 0; i < count; ++i) {
        float total = stat[i];
        for (int stride = warp_width / 2; stride > 0; stride >>= 1)
            total += __shfl_down_sync(lanes, total, stride, warp_width);
        if ((threadIdx.x & 31) == 0) warp[threadIdx.x >> 5][i] = total;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    for (int i = 0; i < count; ++i) {
        float scale = i >= mid_noisy ? (4.0f / (3 * samples)) :
            ((i >= checker && i < drift) ? (1.0f / (3 * samples)) : (1.0f / samples));
        float sum = warp[0][i];
        for (int w = 1; w < warps; ++w) sum += warp[w][i];
        stat[i] = sum * scale;
    }
    float total = stat[low_e] + stat[hv_e] + stat[diag_e];
    float rms = sqrtf(total), noise = sqrtf(stat[checker]);
    float color_drift = 0;
    for (int i = 0; i < 3; ++i) color_drift += stat[drift + i] * stat[drift + i];
    constexpr float eps = 1e-6f;
    float f[local_features + 1] = {stat[light], sqrtf(fmaxf(0, stat[light2] - stat[light] * stat[light])),
        noise, sqrtf(stat[activity]), rms, sqrtf(stat[low_e]), stat[low_e] / (total + eps),
        sqrtf(color_drift * (1.0f / 3.0f)),
        fminf(3, fmaxf(-3, stat[hv_dot] / (stat[hv_e] + eps))),
        fminf(3, fmaxf(-3, stat[diag_dot] / (stat[diag_e] + eps))),
        fminf(3, fmaxf(-3, (stat[hv_dot] + stat[diag_dot]) / (total + eps))),
        rms / (rms + 2 * noise + 1.0f / 255.0f), parameters[0]};
    if (Context) {
        float* dst = features + blockIdx.x * extended_features;
        for (int i = 0; i < local_features; ++i) dst[i] = f[i];
        dst[12] = sqrtf(stat[mid_noisy]);
        dst[13] = sqrtf(stat[mid_residual]);
        dst[14] = fminf(3, fmaxf(-3, stat[mid_dot] / (stat[mid_residual] + eps)));
        dst[15] = stat[mid_residual] / (total + eps);
    } else {
        strengths[blockIdx.x] = strength_mlp<local_features + 1, 8>(f, parameters);
    }
}

extern "C" __global__ void eos_tiny_strength(const unsigned char* rgb, float* output,
    const float* parameters, float* strengths, float* features, int width, int height,
    int mode, int interpolation_bits, int tile_size) {
    const bool fine = tile_size == fine_tile;
    int shift = fine ? 3 : 4;
    int tile_cols = (width + tile_size - 1) >> shift;
    int tile_rows = (height + tile_size - 1) >> shift;
    int coarse_cols = (width + coarse_tile - 1) / coarse_tile;
    int coarse_rows = (height + coarse_tile - 1) / coarse_tile;
    float* coarse = fine ? features + tile_cols * tile_rows * extended_features : features;
    if (mode == 1) {
        measure_tile<false, coarse_tile>(rgb, output, parameters, strengths, features, width, height, tile_cols);
        return;
    }
    if (mode == 2) {
        measure_tile<true, coarse_tile>(rgb, output, parameters, strengths, coarse, width, height, coarse_cols);
        return;
    }
    if (mode == 4) {
        measure_tile<true, fine_tile>(rgb, output, parameters, strengths, features, width, height, tile_cols);
        return;
    }
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (mode == 3) {
        if (i >= tile_cols * tile_rows) return;
        int x = i % tile_cols, y = i / tile_cols;
        // Both profile versions use a 3x3 neighborhood on the 16px grid.
        int parent_x = fine ? x / 2 : x, parent_y = fine ? y / 2 : y;
        float f[2 * extended_features + 1] = {};
        for (int dy = -1; dy <= 1; ++dy) {
            int row = min(max(0, parent_y + dy), coarse_rows - 1) * coarse_cols;
            for (int dx = -1; dx <= 1; ++dx) {
                int n = row + min(max(0, parent_x + dx), coarse_cols - 1);
                const float* adjacent = coarse + n * extended_features;
                for (int k = 0; k < extended_features; ++k) f[extended_features + k] += adjacent[k];
            }
        }
        for (int k = 0; k < extended_features; ++k) {
            f[k] = features[i * extended_features + k];
            f[extended_features + k] *= 1.0f / 9.0f;
        }
        f[2 * extended_features] = parameters[0];
        strengths[i] = strength_mlp<2 * extended_features + 1, 12>(f, parameters);
        return;
    }

    if (i >= width * height) return;
    int x = i % width, y = i / width;
    float mix = __int_as_float(interpolation_bits);
    float gain = strengths[(y >> shift) * tile_cols + (x >> shift)];
    if (mix > 0) {
        float inv_tile = fine ? (1.0f / fine_tile) : (1.0f / coarse_tile);
        float fx = (x + .5f) * inv_tile - .5f, fy = (y + .5f) * inv_tile - .5f;
        int ix = __float2int_rd(fx), iy = __float2int_rd(fy);
        float dx = fx - ix, dy = fy - iy;
        int x0 = min(max(0, ix), tile_cols - 1), x1 = min(max(0, ix + 1), tile_cols - 1);
        int y0 = min(max(0, iy), tile_rows - 1), y1 = min(max(0, iy + 1), tile_rows - 1);
        float a = strengths[y0 * tile_cols + x0] * (1 - dx) + strengths[y0 * tile_cols + x1] * dx;
        float b = strengths[y1 * tile_cols + x0] * (1 - dx) + strengths[y1 * tile_cols + x1] * dx;
        float smooth = a * (1 - dy) + b * dy;
        gain = mix == 1 ? smooth : fmaf(mix, smooth - gain, gain);
    }
    for (int c = 0; c < 3; ++c) {
        int j = 3 * i + c;
        float source = rgb[j] * (1.0f / 255.0f);
        output[j] = __saturatef(fmaf(gain, output[j] - source, source));
    }
}
`

type tinyDenoiserController struct {
	kernel                *auxKernel
	parameters, mapBuffer C.CUdeviceptr
	features              C.CUdeviceptr
	width, height         int
	tiles                 int
	coarseTiles           int
	tileSize              int
	interpolationBits     C.int
}

func (d *TinyDenoiser) initializeController(profile *imagerestore.StrengthController, width, height int) error {
	kernel, err := d.rt.compileAuxKernel(tinyDenoiserStrengthCUDA, "eos_tiny_strength")
	if err != nil {
		return err
	}
	const coarse = imagerestore.StrengthTileSize
	tile := profile.TileSize()
	c := &tinyDenoiserController{kernel: kernel, width: width, height: height,
		interpolationBits: C.int(math.Float32bits(profile.Interpolation())),
		tileSize:          tile,
		tiles:             ((width + tile - 1) / tile) * ((height + tile - 1) / tile),
		coarseTiles:       ((width + coarse - 1) / coarse) * ((height + coarse - 1) / coarse)}
	d.controller = c
	params := append([]float32{profile.Scalar()}, profile.Parameters()...)
	c.parameters, err = d.allocate(4 * len(params))
	if err != nil {
		return err
	}
	if err := d.rt.copyFloat32ToBuffer(c.parameters, params); err != nil {
		return err
	}
	c.mapBuffer, err = d.allocate(4 * c.tiles)
	if err != nil {
		return err
	}
	if profile.UsesContext() {
		tiles := c.tiles
		if tile < coarse {
			tiles += c.coarseTiles
		}
		c.features, err = d.allocate(4 * tiles * imagerestore.ContextStrengthFeatures)
	}
	return err
}

func (d *TinyDenoiser) appendControllerLaunches() {
	c := d.controller
	mode := C.int(1)
	if c.features != 0 {
		mode = 2
	}
	args := []cudaTypedLaunchArg{
		cudaPointerLaunchArg(d.input), cudaPointerLaunchArg(d.output),
		cudaPointerLaunchArg(c.parameters), cudaPointerLaunchArg(c.mapBuffer), cudaPointerLaunchArg(c.features),
		cudaIntLaunchArg(C.int(c.width)), cudaIntLaunchArg(C.int(c.height)), cudaIntLaunchArg(mode),
		cudaIntLaunchArg(c.interpolationBits), cudaIntLaunchArg(C.int(c.tileSize)),
	}
	const modeArg = 7
	d.launches.add(c.kernel, c.coarseTiles, 64, args...)
	if c.tileSize == imagerestore.FineStrengthTileSize {
		args[modeArg] = cudaIntLaunchArg(4)
		d.launches.add(c.kernel, c.tiles, 16, args...)
	}
	if c.features != 0 {
		args[modeArg] = cudaIntLaunchArg(3)
		d.launches.add(c.kernel, (c.tiles+63)/64, 64, args...)
	}
	args[modeArg] = cudaIntLaunchArg(0)
	const block = 128
	d.launches.add(c.kernel, (d.pixels/3+block-1)/block, block, args...)
}
