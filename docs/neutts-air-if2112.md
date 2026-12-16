# IF 2112 stadium PA pilot

Eos synthesizes a fixed voice with the NeuTTS Air Qwen2 backbone and the full-size NeuCodec decoder on CPU. The pilot uses Neuphonic's bundled Dave reference and the PA cue slugs in IF 2112's `stadiumaudio/voice.go`. Prompt compilation and the upstream comparison run offline. The server uses the Eos CPU backend and Go's HTTP server.

The pilot uses a Q8 backbone and the FP32 NeuCodec decoder. The upstream reference loads the official backbone weights in FP32 and runs the official NeuCodec ONNX graph.

## Prepare the models and voice

Accept the Hugging Face access terms for both model repositories and use an authenticated Hugging Face CLI. The reference tools need a CPU PyTorch install, `transformers>=4.57,<5`, `onnx`, `onnxruntime`, `safetensors`, `phonemizer`, and a system eSpeak NG library.

```sh
pilot_dir="$PWD/runs/neutts-air-if2112"
game_catalog=../iff-2112/stadiumaudio/voice.go
mkdir -p "$pilot_dir/samples"

hf download neuphonic/neutts-air \
  config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors \
  --revision 3bf9403646f0ca46a3f2250355d2ce4d1f70559c --local-dir "$pilot_dir/air"
hf download neuphonic/neucodec-onnx-decoder model.onnx \
  --revision ac01424f74ea25b245132252168e2191b3d859fa --local-dir "$pilot_dir/codec"

for sample in dave.pt dave.txt; do
  curl -fsSL "https://raw.githubusercontent.com/neuphonic/neutts/ac69851f28fc63a487917e7c2e27f0d75c759cba/samples/$sample" \
    -o "$pilot_dir/samples/$sample"
done

python3 scripts/prepare_neutts_air.py voice --air "$pilot_dir/air" \
  --samples "$pilot_dir/samples" --catalog "$game_catalog" --out "$pilot_dir/voice-dave.json"
python3 scripts/prepare_neutts_air.py codec --onnx "$pilot_dir/codec/model.onnx" \
  --out "$pilot_dir/codec-fp32.safetensors"

CGO_ENABLED=0 go build -o "$pilot_dir/eos" ./cmd/eos
"$pilot_dir/eos" import-lm --source "$pilot_dir/air" --quant q8 --out "$pilot_dir/air-q8.mll"
```

## Serve a cue

```sh
"$pilot_dir/eos" speech --lm "$pilot_dir/air-q8.mll" --codec "$pilot_dir/codec-fp32.safetensors" \
  --voice-pack "$pilot_dir/voice-dave.json"
```

```sh
curl --fail-with-body --no-buffer http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"voice":"dave","input":"pa-touchdown","response_format":"pcm"}' \
  --output pa-touchdown.pcm
```

The response streams mono signed 16-bit little-endian PCM at 24 kHz. Pass a known cue slug or its exact text. Read the `X-Eos-Speech-Status` trailer to distinguish a natural stop, a token limit, or a failure after streaming has started.

## GPU acceleration (CUDA)

Build with `CGO_ENABLED=1` and pass `--device cuda` (or `--device auto`) to run both the Qwen2-0.5B Air backbone (with CUDA Graph decode, speech-token logit row slicing, and LoRA support) and the embedded-PTX NeuCodec decoder (including GPU 1920-point inverse STFT and Hann overlap-add) on CUDA device 0 without needing a `.eoskv` prefill cache:

```sh
CGO_ENABLED=1 go build -o "$pilot_dir/eos-cuda" ./cmd/eos
"$pilot_dir/eos-cuda" speech --device cuda --lm "$pilot_dir/air-q8.mll" \
  --codec "$pilot_dir/codec-fp32.safetensors" --voice-pack "$pilot_dir/voice-dave.json" \
  --first-chunk-frames 6
```

## Open-text synthesis

By default `eos speech` serves only the precompiled cue slugs and exact texts in the `--voice-pack`. Pass `--open-text` (requires `espeak-ng` in `PATH`) to also accept arbitrary English sentences at runtime while keeping voice-pack cues on their precompiled prompts:

```sh
"$pilot_dir/eos-cuda" speech --device cuda --open-text --lm "$pilot_dir/air-q8.mll" \
  --codec "$pilot_dir/codec-fp32.safetensors" --voice-pack "$pilot_dir/voice-dave.json" \
  --first-chunk-frames 6
```

```sh
curl --fail-with-body --no-buffer http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"voice":"dave","input":"Good evening, fans! Kickoff is moments away.","response_format":"pcm"}' \
  --output open-text.pcm
```

When `--open-text` is active, `GET /healthz` sets `X-Eos-Open-Text: 1`. Each non-catalog sentence is phonemized with `espeak-ng` (`en-us` stressed IPA with punctuation preserved), wrapped in the voice pack's reference transcript and NeuCodec reference codes, and streamed as mono 24 kHz signed 16-bit PCM.

## Record an IF 2112 announcer in Cicada

On Windows, put the Cicada project on a local Windows drive so Studio can lock its take journal. Enable your microphone in **Audio**, then record and finish a take in **Takes**. Read at your intended PA pace.

> Good afternoon, fans. Welcome to rivalry Saturday. The teams are ready, the crowd is on its feet, and kickoff is moments away.

Save the words you actually spoke in a UTF-8 text file. The preparation step resamples the saved take to 16 kHz mono, trims the edge silence, and encodes it once with the full NeuCodec model. Use a Python environment with CPU PyTorch, `transformers==5.20.1`, `numpy`, and `phonemizer`. Install FFmpeg and eSpeak NG on the host. The full encoder requires access to `neuphonic/neucodec`.

```sh
hf download neuphonic/neucodec config.json preprocessor_config.json model.safetensors \
  --revision a940021324df13a07f44185f0a17c6dac3698179 --local-dir "$pilot_dir/neucodec-encoder"
CGO_ENABLED=0 go build -o "$pilot_dir/eos-announcer" ./cmd/eos

python3 scripts/prepare_neutts_air.py recorded-voice \
  --wav /path/to/cicada-take.wav --transcript /path/to/spoken-words.txt \
  --out-dir "$pilot_dir/voices/if2112-announcer"
```

The output directory contains the prepared reference, the 22-cue `voice.json`, the reusable `prompts.eoskv`, and 24 kHz mono PCM WAV files under `wav/`. The manifest records each cue's frame count, PCM hash, and whether it ended naturally. Eos renders the cues and can stream them on CPU. The recording conditions the same model weights used for the Dave baseline.

Add `--cue pa-blocked-kick` to prepare and render a pickup for that cue alone. Pass `--delivery-text 'Blocked kick. Loose ball.'` to use an even read while keeping the game's cue slug and script in the voice pack. Use a separate output directory for the pickup.

To audition different deliveries from an existing cue, give `eos speech` a new `--render-dir` and repeat `--render-seed` for each take. Eos reuses the same prompt cache across takes. It includes each seed in the manifest and in the WAV filenames when rendering multiple takes. A batch without seed flags uses the same deterministic seed, `42`, as HTTP streaming.

When a batch WAV would hit the 16-bit sample limit, Eos attenuates the entire cue before PCM conversion and records the gain in the manifest.

```sh
custom_dir="$pilot_dir/voices/if2112-announcer"
"$pilot_dir/eos-announcer" speech --lm "$pilot_dir/air-q8.mll" --codec "$pilot_dir/codec-fp32.safetensors" \
  --voice-pack "$custom_dir/voice.json" --prefill-cache "$custom_dir/prompts.eoskv"
```

## Train and audition an adapter

Give `scripts/train_neutts_air_lora.py` a JSON manifest with a `voice` name, a `reference` object, `samples`, and `audition` lines. The reference and supervised samples carry `wav` paths relative to the manifest and exact `text`. Give each sample a unique `id`, a `split` of `train` or `validation`, and an `origin` of `recorded` or `synthetic`. Give audition lines separate IDs and text. Use the same Python environment as the reference encoder, with CUDA PyTorch for GPU training.

```sh
python3 scripts/train_neutts_air_lora.py prepare --air "$pilot_dir/air" --encoder "$pilot_dir/neucodec-encoder" \
  --manifest /path/to/dataset.json --out /path/to/prepared
python3 scripts/train_neutts_air_lora.py train --air "$pilot_dir/air" --examples /path/to/prepared/examples.json \
  --out /path/to/trial --steps 128 --eval-every 16
```

Training freezes Air's base weights and updates rank-4 Q and V projections by default. The loss supervises only target speech tokens and the end marker. The script exports the checkpoint with the lowest recorded-validation loss. Listen to the held-out audition lines before choosing a candidate for the game.

For small CPU runs, add `--device cpu --base-dtype bfloat16 --last-layers 4` to the training command. This caches each example after the frozen prefix and updates the final four layers in FP32.

If logits exhaust memory, try `--loss-chunk-size 32`. This projects up to 32 target positions at once during training and validation. Each position still scores the entire vocabulary. Smaller chunks save memory at the cost of more passes over the output weights. The default of 0 projects the whole target at once.

Pass `--adapter /path/to/trial/adapter` to `eos speech` to apply the PEFT export to the resident Q8 model. The same flag accepts a `.needle` file. Give each model and adapter combination a separate `--prefill-cache` path. The Eos arm of `bench_neutts_air.py` accepts the same adapter flag for paired evaluation.

## Precompute all cue prompts

Pass `--prefill-cache` with a file path to prepare every cue before the server listens. The first build evaluates the prompt tokens and writes the per-layer keys and values and the next-token logits. Each speech request still generates the speech codes and runs NeuCodec. Later processes load the same cache file. Its identity includes the backbone package, voice pack, adapter, and active CPU SIMD backend.

```sh
"$pilot_dir/eos" speech --lm "$pilot_dir/air-q8.mll" --codec "$pilot_dir/codec-fp32.safetensors" \
  --voice-pack "$pilot_dir/voice-dave.json" --prefill-cache "$pilot_dir/dave-pa-prefill.eoskv" \
  --first-chunk-frames 6
```

`--first-chunk-frames 6` makes the first chunk 120 ms with a shorter NeuCodec window. The decoder rejoins its normal 25-frame schedule with a 40 ms overlap. The status headers on `/healthz` give the cache entry count, payload bytes, and whether the file was built or loaded. The `X-Eos-Cached-Prompt-Tokens` trailer records the number of reused positions in each completed request.

Run the Eos benchmark with the same two flags to time the cached path. Omit `--cue` to benchmark all 22 cues. The HTTP measurements record both first PCM and the arrival of the first 20 ms frame whose RMS reaches −40 dBFS.

## Compare with upstream

Run both arms sequentially on the same Linux CPU allocation. The upstream arm runs the official weights in Hugging Face Transformers and the official NeuCodec graph in ONNX Runtime. Both use temperature 1, top-50 sampling, a minimum of 50 generated tokens, and the same seed and compiled prompt IDs. Both arms measure raw pre-watermark output with the same rolling context and overlap. The harness aligns the ONNX export's half-hop trim at each waveform boundary.

For native Eos-only localhost HTTP benchmarking without Python, run the Ferrous Wheel harness:

```bash
ferrous-wheel run scripts/bench_neutts_air_eos.fw -- \
  --eos "$pilot_dir/eos" --lm "$pilot_dir/air-q8.mll" \
  --codec "$pilot_dir/codec-fp32.safetensors" \
  --voice-pack "$pilot_dir/voice-dave.json" \
  --device cuda --out "$pilot_dir/eos-q8-sampled"
```

To run the paired comparison against the upstream PyTorch + ONNX Runtime reference:

```bash
cues=(--cue pa-touchdown --cue pa-field-goal --cue pa-field-goal-no-good
      --cue pa-first-down --cue pa-two-minute --cue pa-rivalry-welcome)
common=(--voice-pack "$pilot_dir/voice-dave.json" --threads 4 --repeats 1)
python3 scripts/bench_neutts_air.py eos --eos "$pilot_dir/eos" --lm "$pilot_dir/air-q8.mll" \
  --codec "$pilot_dir/codec-fp32.safetensors" --out "$pilot_dir/eos-q8-sampled" "${common[@]}" "${cues[@]}"
python3 scripts/bench_neutts_air.py upstream --air "$pilot_dir/air" --onnx "$pilot_dir/codec/model.onnx" \
  --out "$pilot_dir/upstream-f32-sampled" "${common[@]}" "${cues[@]}"
python3 scripts/bench_neutts_air.py compare --eos-results "$pilot_dir/eos-q8-sampled" \
  --upstream-results "$pilot_dir/upstream-f32-sampled" --out "$pilot_dir/comparison-q8-vs-f32-sampled.json"
```

The reports record warm time to first PCM sample, real-time factor, audio seconds per wall second, model load time, peak process RSS, and requests that hit the token limit. Eos time to first audio includes localhost HTTP delivery. The upstream timer stops when the reference produces PCM in process.

Compare the paired WAVs for intelligibility, stadium delivery, and audible joins. Listen to the good and missed field goals together to catch a dropped negation. The comparison records duration, rail samples, and waveform SNR for equally long clips. Waveform parity measures fidelity to the reference implementation. Listening grades the announcer.

## Direct names and delivery

Pass `--script game.json` to `eos speech` to use the speaker from the voice pack with a new set of cues. Install `espeak-ng` on the machine compiling the script.

```json
{
  "pronunciations": {
    "Paslen": "pˈæslən",
    "Dorrawen": "dˈɔːɹəwɛn"
  },
  "lines": [
    {
      "id": "runner",
      "text": "Number 21, Paslen Dorrawen.",
      "delivery": "Number twenty one, {Paslen} {Dorrawen}."
    },
    {
      "id": "breakaway",
      "text": "There goes Dorrawen!",
      "delivery": "There goes {Dorrawen}!"
    }
  ]
}
```

The caption stays in the WAV manifest. Put the words to speak in `delivery`, or omit it to speak `text`. Braces select a case-sensitive dictionary entry in stressed IPA. Use plain IPA without slashes. The engine phonemizes surrounding words and preserves punctuation. A missing entry stops compilation and names the cue.

The script replaces the cue list for this invocation. Give each cue a unique lowercase filename-safe ID and a unique caption because either can select a cue over HTTP. Arbitrary text still requires `--open-text`. Dictionary markers apply only to script cues.

To compare performances, add `--render-dir takes --render-seed 42 --render-seed 73`. Choose a fresh output directory. Check the manifest for a natural end before selecting a take.

### Carry a performance across WAV cues

Use `pickup` when a speaker continues the same thought. Use `short` for a quick reaction that could finish in less than a second.

```json
{
  "lines": [
    {"id": "snap", "text": "Costa takes the snap."},
    {"id": "throw", "text": "Looks right, throws!", "pickup": true},
    {"id": "catch", "text": "He's got it!", "pickup": true, "short": true},
    {"id": "reset", "text": "The final score is thirteen to ten."}
  ]
}
```

Run with `--script calls.json --render-dir calls --render-seed 73`. Each pickup uses the previous cue's spoken delivery and generated speech tokens as its reference. Eos trims quiet frames from that reference and writes each cue to a separate WAV. Omit `pickup` to return to the voice pack. Reset between scenes and speakers to limit pronunciation and voice drift.

The first cue cannot be a pickup. Pickups require an ordered offline render without `--prefill-cache`. Each seed starts fresh. The `short` option allows the model to stop after 200 ms instead of one second. It does not set a target duration.

The WAV manifest records which options produced each file. Check `fallback` for a retry after a silent or truncated pickup, an incomplete reference, or a silent short reaction. The activity check measures energy. Listen for missed words and changes in speaker identity before using a take.

### Pronounce a script in British English

Set `dialect` at the top level of the script. Eos uses the same eSpeak voice for the reference transcript and the cue text, including pickups.

```json
{
  "dialect": "en-gb",
  "lines": [{"id": "clock", "text": "Fourth quarter, last chance!"}]
}
```

Use `en-us` for American English or omit the field for the existing default. A dialect controls pronunciation. The voice pack still supplies the speaker. Check names and short reactions by ear, especially when the model learned a different accent. Dictionary entries keep their explicit IPA. The selection applies only to the script and leaves unrelated open-text requests unchanged.
