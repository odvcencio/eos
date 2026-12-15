# Eos-NeDO v4

Eos-NeDO v4 (`arch: "nedo_v4"`) — this page documents only the
verified v4 architecture, Hugging Face release, artifacts, and
benchmarks.

## Architecture

- `agg_layers = 4`, `k_his = 4`, `input_dim = 31`, `dir_out_dim = 5`
- `laplacian_agg = true`, `edge_weight_agg = true`,
  `global_context = true`
- `curvature_precond = true` (`diag(H)`)
- `local_scale = true` (`local_scale_max = 2.0`)
- `residual_skip = true` (`alpha = 0.5 * sigmoid(r4)`; decoupled
  damped-Jacobi contraction in `(0, 0.5)`)
- `max_log_scale_delta = 0.5`, `scale_min = 1e-4`, `scale_max = 2.0`
- `ema_decay = 0.999`

## Cross-Platform Parity

- CUDA vs CPU `hanging_sheet` parity: `abs_diff = 1.479e-09`
  (`H=16` smoke).
- `.mll` FP16/Q8 golden verification: FP16 `< 2e-3`, Q8 `< 2e-2`.
- WebGPU WGSL and CPU support.

## Hugging Face Release

- Repository: `M31-Labs/eos-nedo`
- Commit: https://huggingface.co/M31-Labs/eos-nedo/commit/fd5335ca46db27101d8fd628817aa61053f596c3

## Artifacts & Exact Verified CUDA 30-iter Benchmarks

- `eos-nedo-v3-96-fp16.mll` (`462,150` params, `960,018` B):
  `hanging_sheet=4.666e-06`, `stiffness_100x=0.032458`,
  `stiffness_1000x=0.102848`, `anisotropic_20x=9.570e-04`,
  `mass_100x=6.819e-06`, `large_dt_30hz=3.904e-05`,
  `tet_twist=3.114e-08`.
- `eos-nedo-v4-32-fp16.mll` (`71,462` params, `149,143` B) and
  `eos-nedo-v4-32-q8.mll` (`93,056` B):
  - FP16: `hanging_sheet=1.446e-06`, `stiffness_100x=0.038114`,
    `stiffness_1000x=0.026166`, `stiffness_10000x=0.026775`,
    `anisotropic_20x=0.001315`, `anisotropic_100x=0.016549`,
    `mass_100x=1.267e-06`, `large_dt_30hz=6.690e-05`,
    `tet_twist=1.192e-07`
  - Q8: `hanging_sheet=1.036e-06`, `stiffness_100x=0.032613`,
    `stiffness_1000x=0.020348`, `stiffness_10000x=0.026969`,
    `anisotropic_20x=0.001113`, `anisotropic_100x=0.013266`,
    `mass_100x=2.270e-06`, `large_dt_30hz=3.334e-05`,
    `tet_twist=2.767e-07`
- `eos-nedo-v4-96-fp16.mll` (`626,022` params, `1,258,263` B) and
  `eos-nedo-v4-96-q8.mll` (`677,405` B):
  - FP16: `hanging_sheet=2.970e-06`, `stiffness_100x=0.008620`,
    `stiffness_1000x=0.013532`, `stiffness_10000x=0.015155`,
    `anisotropic_20x=9.198e-04`, `anisotropic_100x=0.013547`,
    `mass_100x=1.564e-06`, `large_dt_30hz=1.090e-05`,
    `tet_twist=3.253e-09`
  - Q8: `hanging_sheet=2.563e-06`, `stiffness_100x=0.012509`,
    `stiffness_1000x=0.009374`, `stiffness_10000x=0.010351`,
    `anisotropic_20x=7.937e-04`, `anisotropic_100x=0.018151`,
    `mass_100x=1.586e-06`, `large_dt_30hz=1.315e-05`,
    `tet_twist=8.170e-09`
- `eos-nedo-v4-128-fp16.mll` (`1,109,126` params, `2,224,472` B) and
  `eos-nedo-v4-128-q8.mll` (`1,175,422` B):
  - FP16: `hanging_sheet=1.687e-07`, `stiffness_100x=0.025559`,
    `stiffness_1000x=0.028964`, `stiffness_10000x=0.028262`,
    `anisotropic_20x=7.254e-04`, `anisotropic_100x=0.012586`,
    `mass_100x=3.187e-07`, `large_dt_30hz=1.460e-05`,
    `tet_twist=9.628e-08`
  - Q8: `hanging_sheet=6.237e-07`, `stiffness_100x=0.020065`,
    `stiffness_1000x=0.019477`, `stiffness_10000x=0.020173`,
    `anisotropic_20x=9.065e-04`, `anisotropic_100x=0.016660`,
    `mass_100x=4.023e-07`, `large_dt_30hz=2.023e-05`,
    `tet_twist=8.780e-08`
