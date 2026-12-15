# Tiny 4-bit denoiser on SIDD

Eos runs a six-convolution RGB denoiser on Linux CUDA. The `.mll` file contains four packed Q4 convolution weights, FP32 per-output-channel scales, and FP16 input and output weights and biases. The CUDA runner uploads those tensors once, expands each block’s Q4 weights into shared memory, and keeps FP16 activations on the device. It accumulates in FP32 and returns clamped sRGB values. Shapes from 1 to 8192 pixels per side are accepted, subject to available device memory.

```sh
eos denoise-image sidd-io.mll noisy.png restored.png
eos bench-denoiser --width 256 --height 256 sidd-io.mll validation-noisy.rgb
```

The benchmark reads contiguous, interleaved RGB8 frames. It times the host-to-device upload, native execution, and float output readback. It reports cold model load separately. Device allocation counts cover the model and reusable input, output, and activation buffers. CUDA context and compiler caches are outside that count.

## Reproduce the SIDD comparison

Use the paired 160-image SIDD Small sRGB tar archive for training and the 1,280-block SIDD validation archive distributed with YeTI for scoring. The script takes the packed Kodak input/output checkpoint from the earlier [LoRA notebook](../scripts/colab/eos_image_restoration_lora_qat.ipynb). It trains the input and output layers on SIDD Small, checks that the four packed body layers are byte-identical to the starting checkpoint, and trains a full Q4 control from that same checkpoint. Neither run uses the validation blocks for updates. [SIDD dataset](https://abdokamel.github.io/sidd/) · [SIDD Small archive mirror](https://huggingface.co/datasets/Anbinh93/image_restoration) · [Validation archive mirror](https://huggingface.co/datasets/BWLim/YeTI)

```sh
python3 scripts/bench_sidd_denoiser.py \
  --starting-weights runs/eos-image-lora-kodak-pilot/seed-17-w4-input-output-only.npz \
  --train-tar /path/to/SIDD_Small.tar \
  --validation-tar /path/to/sidd_val.tar.gz \
  --eos /path/to/eos \
  --work-dir /path/to/scratch \
  --out-dir runs/eos-sidd-native-w4
```

Training uses PyTorch. The quality and latency numbers come from the native Eos predictions. The script compares native outputs with a PyTorch FP32 reference, scores PSNR and Gaussian-window SSIM on rounded sRGB8, and saves the sealed models, metrics, and matched crops. These are public validation-set scores.

## Held-out camera updates

`bench_sidd_camera_updates.py` holds out each of the five cameras in turn. Physical scenes 007 and 008 are excluded from both source training and calibration. Each target camera contributes eight paired calibration captures from the other scenes, and each held-out capture contributes sixteen fixed 256 × 256 test crops. The full fine-tune uses the same source model, calibration captures, and optimization budget as the compact updates.

The input/output update stores 883 FP16 values and is 1,839 bytes. The channel calibration update adds 64 FP16 gains across the four body convolutions and 32 FP16 biases for the last two body layers. It is 2,031 bytes, including the base file SHA-256 and update checksum. Eos applies the gains to the stored scales and preserves the packed Q4 coordinate codes. Both files produce a normal sealed MLL, so the inference graph and workspace are the same as for the base.

```sh
eos apply-denoiser-update source.mll io-affine.eos-update calibrated.mll
eos denoise-image calibrated.mll noisy.png restored.png
```

```sh
python3 scripts/bench_sidd_camera_updates.py \
  --train-tar /path/to/SIDD_Small.tar \
  --starting-weights runs/eos-image-lora-kodak-pilot/seed-17-w4-input-output-only.npz \
  --eos /path/to/eos \
  --work-dir /path/to/scratch \
  --out-dir runs/eos-sidd-camera-updates
```

The script verifies each native update against a separately merged weight export and measures every variant in Eos. It checks the 2 KiB update budget and a maximum 0.5 dB gap to full fine-tuning separately for every camera. These scene-disjoint SIDD Small results use a custom split.
