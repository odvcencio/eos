package viaalign

import "fmt"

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
`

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
