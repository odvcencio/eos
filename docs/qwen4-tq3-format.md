# Eos Qwen4 TQ3 expert bank format

The `tq3g128-v1` layout stores the routed experts of the Qwen4-35B-A3B text decoder. Each layer has 256 experts and two files. Eos uses the checkpoint's expert IDs as file indices.

| File | Matrix shape per expert | Bytes per expert | Bytes per layer file |
|---|---:|---:|---:|
| `layer-NN-gate-up.tq3g128-v1` | 1,024 × 2,048 | 851,968 | 218,103,808 |
| `layer-NN-down.tq3g128-v1` | 2,048 × 512 | 425,984 | 109,051,904 |

Layers are numbered `00` through `39`. Each file concatenates 256 fixed-stride expert records in ascending ID order. The gate/up matrix has 512 gate rows followed by 512 up-projection rows. Matrices use row-major order. Each group contains 128 adjacent columns from a single row.

## Expert record

The first section contains the 3-bit centroid codes for each group in row-major order. Eight successive codes form a 24-bit little-endian word. The first code occupies bits 0 through 2. Each group occupies 48 bytes in this section.

The second section contains a little-endian FP32 norm for each group in the same order. The norm is the length of the original group before rotation and quantization. The record contains no padding. A gate/up record has 786,432 code bytes followed by 65,536 norm bytes. A down record has 393,216 code bytes followed by 32,768 norm bytes.

## Rotation and reconstruction

The companion `quantizer.json` gives the eight centroids and the three randomized Walsh-Hadamard rounds in application order. Each round gathers `input[Perm[i]] * Signs1[i]`, applies a normalized 128-point Walsh-Hadamard transform, and scatters `output[Perm[i]] = transformed[i] * Signs2[i]`. An inverse round swaps the two sign vectors. Full inversion applies inverse rounds in reverse order.

To reconstruct a group, map its 128 codes to their centroids, apply the inverse rotation, and multiply by the stored norm. Eos instead applies the forward rotation to the activation group and computes the dot product against its centroids scaled by the norm.

## Compact GPU norms

When requested, Eos copies the same code section and converts the FP32 norms to one byte each as it loads the GPU bank. A zero norm uses code zero. A positive norm uses `round(8 * log2(norm)) + 129`, with representable norms from `2^-16` through `2^15.75`. Code `k` reconstructs to `2^((k-129)/8)` for nonzero codes. With this GPU representation, the total expert bank occupies 12,331,253,760 bytes.

The published bank retains its FP32 norms. The 80 expert files sum to 13,086,228,480 bytes. `manifest.json` records the exact checkpoint revision, dimensions, and file digests.
