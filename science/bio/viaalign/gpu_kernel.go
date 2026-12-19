package viaalign

import (
	"errors"
	"fmt"
	"math"
)

var ErrCUDAUnavailable = errors.New("viaalign: CUDA runtime/driver unavailable")

// WGSLBatchDALIKernelSource is a WGSL compute shader that evaluates batched
// equal-length C-alpha DALI full distance-matrix phi sums.
//
// Buffers:
//   - binding 0: query_coords  (L*3 packed f32 XYZ Angstrom coordinates)
//   - binding 1: target_coords (B*L*3 packed f32 XYZ Angstrom coordinates)
//   - binding 2: scores        (B f32 output scores, one per target chain)
//   - binding 3: params        (uniform: batch_size, length)
const WGSLBatchDALIKernelSource = `
struct Params {
    batch_size: u32,
    length: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> query_coords: array<f32>;
@group(0) @binding(1) var<storage, read> target_coords: array<f32>;
@group(0) @binding(2) var<storage, read_write> scores: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

fn pair_phi(a: f32, b: f32) -> f32 {
    let mean = 0.5 * (a + b);
    if (mean == 0.0) {
        return 0.2;
    }
    return (0.2 - abs(a - b) / mean) * exp(-(mean * mean) / 400.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= params.batch_size) {
        return;
    }

    let length = params.length;
    if (length == 0u) {
        scores[b] = 0.0;
        return;
    }

    let base = b * length * 3u;
    var sum: f32 = 0.2 * f32(length);

    for (var i: u32 = 0u; i < length; i = i + 1u) {
        let qi = i * 3u;
        let ti = base + qi;
        let qix = query_coords[qi];
        let qiy = query_coords[qi + 1u];
        let qiz = query_coords[qi + 2u];
        let tix = target_coords[ti];
        let tiy = target_coords[ti + 1u];
        let tiz = target_coords[ti + 2u];

        for (var j: u32 = i + 1u; j < length; j = j + 1u) {
            let qj = j * 3u;
            let tj = base + qj;
            let qdx = qix - query_coords[qj];
            let qdy = qiy - query_coords[qj + 1u];
            let qdz = qiz - query_coords[qj + 2u];
            let tdx = tix - target_coords[tj];
            let tdy = tiy - target_coords[tj + 1u];
            let tdz = tiz - target_coords[tj + 2u];
            let dq = sqrt(qdx * qdx + qdy * qdy + qdz * qdz);
            let dt = sqrt(tdx * tdx + tdy * tdy + tdz * tdz);
            sum = sum + 2.0 * pair_phi(dq, dt);
        }
    }

    scores[b] = sum;
}
`

// CUDABatchDALIKernelSource is a standalone CUDA C kernel equivalent to
// WGSLBatchDALIKernelSource for batched equal-length C-alpha DALI full
// distance-matrix phi sums.
const CUDABatchDALIKernelSource = `
__device__ __forceinline__ float viaalign_pair_phi(float a, float b) {
    float mean = 0.5f * (a + b);
    if (mean == 0.0f) {
        return 0.2f;
    }
    return (0.2f - fabsf(a - b) / mean) * expf(-(mean * mean) / 400.0f);
}

extern "C" __global__ void viaalign_batch_dali_score(
    const float* __restrict__ query_coords,
    const float* __restrict__ target_coords,
    float* __restrict__ scores,
    int batch_size,
    int length
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch_size) {
        return;
    }
    if (length <= 0) {
        scores[b] = 0.0f;
        return;
    }

    long long base = (long long)b * (long long)length * 3LL;
    float sum = 0.2f * (float)length;

    for (int i = 0; i < length; ++i) {
        int qi = i * 3;
        long long ti = base + (long long)qi;
        float qix = query_coords[qi];
        float qiy = query_coords[qi + 1];
        float qiz = query_coords[qi + 2];
        float tix = target_coords[ti];
        float tiy = target_coords[ti + 1];
        float tiz = target_coords[ti + 2];

        for (int j = i + 1; j < length; ++j) {
            int qj = j * 3;
            long long tj = base + (long long)qj;
            float qdx = qix - query_coords[qj];
            float qdy = qiy - query_coords[qj + 1];
            float qdz = qiz - query_coords[qj + 2];
            float tdx = tix - target_coords[tj];
            float tdy = tiy - target_coords[tj + 1];
            float tdz = tiz - target_coords[tj + 2];
            float dq = sqrtf(qdx * qdx + qdy * qdy + qdz * qdz);
            float dt = sqrtf(tdx * tdx + tdy * tdy + tdz * tdz);
            sum += 2.0f * viaalign_pair_phi(dq, dt);
        }
    }

    scores[b] = sum;
}

__device__ __forceinline__ float viaalign_pair_phi_fast(float a, float b) {
    float mean = 0.5f * (a + b);
    if (mean == 0.0f) return 0.2f;
    if (mean > 60.0f) return 0.0f;
    return (0.2f - fabsf(a - b) / mean) * expf(-(mean * mean) / 400.0f);
}

extern "C" __global__ void viaalign_batch_dali_score_fast(
    const float* __restrict__ query_dists,
    const float* __restrict__ target_coords,
    float* __restrict__ scores,
    int batch_size,
    int length
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch_size) return;
    if (length <= 0) { scores[b] = 0.0f; return; }
    long long base = (long long)b * length * 3LL;
    float sum = 0.2f * (float)length;
    for (int i = 0; i < length; ++i) {
        long long ti = base + (long long)i * 3LL;
        for (int j = i + 1; j < length; ++j) {
            long long tj = base + (long long)j * 3LL;
            float dx = target_coords[ti] - target_coords[tj];
            float dy = target_coords[ti + 1] - target_coords[tj + 1];
            float dz = target_coords[ti + 2] - target_coords[tj + 2];
            float dt = sqrtf(dx * dx + dy * dy + dz * dz);
            float dq = query_dists[(long long)i * length + j];
            sum += 2.0f * viaalign_pair_phi_fast(dq, dt);
        }
    }
    scores[b] = sum;
}
`

// PrecomputeQueryDists returns the symmetric Euclidean distance matrix.
func PrecomputeQueryDists(queryCoords []float32, length int) ([]float32, error) {
	if length < 0 || len(queryCoords) != length*3 {
		return nil, fmt.Errorf("viaalign: invalid packed query dimensions")
	}
	dists := make([]float32, length*length)
	for i := 0; i < length; i++ {
		for j := i + 1; j < length; j++ {
			a, b := i*3, j*3
			dx, dy, dz := queryCoords[a]-queryCoords[b], queryCoords[a+1]-queryCoords[b+1], queryCoords[a+2]-queryCoords[b+2]
			d := float32(math.Sqrt(float64(dx*dx + dy*dy + dz*dz)))
			dists[i*length+j], dists[j*length+i] = d, d
		}
	}
	return dists, nil
}

type WindowOwner struct {
	ChainIndex int
	TargetName string
	Offset     int
}

// PackChainWindows packs sliding coordinate windows and their source metadata.
func PackChainWindows(chains []*Chain, length, step int) ([]float32, []WindowOwner, error) {
	if length < 0 {
		return nil, nil, fmt.Errorf("viaalign: invalid window length %d", length)
	}
	var packed []float32
	var owners []WindowOwner
	for ci, c := range chains {
		if c == nil {
			return nil, nil, fmt.Errorf("viaalign: chain at index %d is nil", ci)
		}
		n := len(c.Residues)
		if n < length {
			continue
		}
		offsets := make([]int, 0)
		if step <= 0 {
			offsets = append(offsets, 0)
		} else {
			for off := 0; off+length <= n; off += step {
				offsets = append(offsets, off)
			}
			tail := n - length
			if offsets[len(offsets)-1] != tail {
				offsets = append(offsets, tail)
			}
		}
		for _, off := range offsets {
			for i := 0; i < length; i++ {
				v := c.Residues[off+i].CA
				if !isFiniteVec3(v) {
					return nil, nil, fmt.Errorf("viaalign: non-finite coordinate in chain %q residue %d", c.Name, off+i)
				}
				packed = append(packed, float32(v.X), float32(v.Y), float32(v.Z))
			}
			owners = append(owners, WindowOwner{ChainIndex: ci, TargetName: c.Name, Offset: off})
		}
	}
	return packed, owners, nil
}

// PackChainCoords packs the first length C-alpha coordinates from each chain.
func PackChainCoords(chains []*Chain, length int) ([]float32, error) {
	if length < 0 {
		return nil, fmt.Errorf("viaalign: invalid prefix length %d", length)
	}
	if len(chains) != 0 && length > int(^uint(0)>>1)/3/len(chains) {
		return nil, fmt.Errorf("viaalign: coordinate batch too large")
	}
	out := make([]float32, len(chains)*length*3)
	for b, c := range chains {
		if c == nil {
			return nil, fmt.Errorf("viaalign: chain at index %d is nil", b)
		}
		if len(c.Residues) < length {
			return nil, fmt.Errorf("viaalign: chain %q has %d residues, need at least %d", c.Name, len(c.Residues), length)
		}
		for i := 0; i < length; i++ {
			v := c.Residues[i].CA
			if !isFiniteVec3(v) {
				return nil, fmt.Errorf("viaalign: non-finite coordinate in chain %q residue %d", c.Name, i)
			}
			k := (b*length + i) * 3
			out[k], out[k+1], out[k+2] = float32(v.X), float32(v.Y), float32(v.Z)
		}
	}
	return out, nil
}

// BatchDALIScorePackedCPU is the float32 reference for the CUDA kernel.
func BatchDALIScorePackedCPU(queryCoords, targetCoords []float32, batchSize, length int) ([]float32, error) {
	if batchSize < 0 || length < 0 || len(queryCoords) != length*3 || len(targetCoords) != batchSize*length*3 {
		return nil, fmt.Errorf("viaalign: invalid packed batch dimensions")
	}
	out := make([]float32, batchSize)
	for b := 0; b < batchSize; b++ {
		s := float32(.2) * float32(length)
		base := b * length * 3
		for i := 0; i < length; i++ {
			for j := i + 1; j < length; j++ {
				qi, qj, ti, tj := i*3, j*3, base+i*3, base+j*3
				qdx, qdy, qdz := queryCoords[qi]-queryCoords[qj], queryCoords[qi+1]-queryCoords[qj+1], queryCoords[qi+2]-queryCoords[qj+2]
				tdx, tdy, tdz := targetCoords[ti]-targetCoords[tj], targetCoords[ti+1]-targetCoords[tj+1], targetCoords[ti+2]-targetCoords[tj+2]
				dq := float32(math.Sqrt(float64(qdx*qdx + qdy*qdy + qdz*qdz)))
				dt := float32(math.Sqrt(float64(tdx*tdx + tdy*tdy + tdz*tdz)))
				mean := .5 * (dq + dt)
				phi := float32(.2)
				if mean != 0 {
					phi = (.2 - float32(math.Abs(float64(dq-dt)))/mean) * float32(math.Exp(float64(-mean*mean/400)))
				}
				s += 2 * phi
			}
		}
		out[b] = s
	}
	return out, nil
}

// BatchDALIScoreCPU is the pure-Go reference implementation matching
// WGSLBatchDALIKernelSource and CUDABatchDALIKernelSource. It computes the full
// equal-length C-alpha DALI distance-matrix phi sum over the first length
// residues of query and each chain in targets.
func BatchDALIScoreCPU(query *Chain, targets []*Chain, length int) ([]float64, error) {
	if query == nil {
		return nil, fmt.Errorf("viaalign: query chain is nil")
	}
	if length < 0 {
		return nil, fmt.Errorf("viaalign: invalid prefix length %d", length)
	}
	if len(query.Residues) < length {
		return nil, fmt.Errorf("viaalign: query chain %q has %d residues, need at least %d", query.Name, len(query.Residues), length)
	}
	for idx, tgt := range targets {
		if tgt == nil {
			return nil, fmt.Errorf("viaalign: target chain at index %d is nil", idx)
		}
		if len(tgt.Residues) < length {
			return nil, fmt.Errorf("viaalign: target chain %d (%q) has %d residues, need at least %d", idx, tgt.Name, len(tgt.Residues), length)
		}
	}

	scores := make([]float64, len(targets))
	if len(targets) == 0 || length == 0 {
		return scores, nil
	}

	dq := make([]float64, length*length)
	for i := 0; i < length; i++ {
		qi := query.Residues[i].CA
		row := i * length
		for j := i + 1; j < length; j++ {
			dq[row+j] = dist(qi, query.Residues[j].CA)
		}
	}

	diag := 0.2 * float64(length)
	for b, tgt := range targets {
		s := diag
		for i := 0; i < length; i++ {
			ti := tgt.Residues[i].CA
			row := i * length
			for j := i + 1; j < length; j++ {
				dt := dist(ti, tgt.Residues[j].CA)
				s += 2.0 * PairPhi(dq[row+j], dt)
			}
		}
		scores[b] = s
	}

	return scores, nil
}
