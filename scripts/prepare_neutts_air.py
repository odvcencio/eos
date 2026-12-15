#!/usr/bin/env python3
"""Prepare voice packs and audio for the native Eos IF 2112 speech pilot."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import wave


DAVE_CODES_SHA256 = "6d3465d01ec65cb421ff2c1803c56ff91b9502b9303b3846989f04119523f361"
DAVE_TEXT_SHA256 = "2b94a10f7bc2e181e29fa400267771bbc8f258e36ec19846607864906c4cd9fa"
PA_LINE = re.compile(r'^\s*\{Slug: ("pa-[a-z-]+"), Role: "PA", Prompt: ("(?:[^"\\]|\\.)*")\},$', re.M)
REPO = Path(__file__).resolve().parents[1]
PILOT = REPO / "runs/neutts-air-if2112"
CATALOG = REPO.parent / "iff-2112/stadiumaudio/voice.go"


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def pa_catalog(path):
    lines = [
        {"id": json.loads(slug), "text": json.loads(text)}
        for slug, text in PA_LINE.findall(path.read_text())
    ]
    if not lines or len({line["id"] for line in lines}) != len(lines):
        raise ValueError(f"missing or duplicate PA cues in {path}")
    return lines


def prepare_voice(args):
    from transformers import AutoTokenizer

    if args.samples is not None:
        import torch

        ref_codes, ref_text = args.samples / "dave.pt", args.samples / "dave.txt"
        if sha256(ref_codes) != DAVE_CODES_SHA256 or sha256(ref_text) != DAVE_TEXT_SHA256:
            raise ValueError("expected the bundled Dave samples from the pinned NeuTTS source")
        codes = torch.load(ref_codes, weights_only=True, map_location="cpu").flatten().tolist()
        voice = "dave"
    else:
        ref_text = args.transcript
        data = json.loads(args.reference_codes.read_text(encoding="utf-8"))
        if data.get("version") != 1:
            raise ValueError("invalid NeuCodec reference file version")
        codes = data.get("codes")
        voice = args.voice_name.strip()
    lines = pa_catalog(args.catalog)
    if args.cue is not None:
        lines = [line for line in lines if line["id"] == args.cue]
        if not lines:
            raise ValueError(f"unknown PA cue {args.cue!r}")
    if args.delivery_text is not None:
        lines[0]["delivery_text"] = args.delivery_text.strip()
    reference = ref_text.read_text(encoding="utf-8").strip()
    tokenizer = AutoTokenizer.from_pretrained(args.air, local_files_only=True)
    payload = compile_voice_pack(tokenizer, sha256(args.air / "tokenizer.json"), voice, reference, codes, lines)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"Prepared {len(lines)} PA cues for {voice}", flush=True)


def compile_voice_pack(tokenizer, tokenizer_sha256, voice, reference, codes, lines):
    from phonemizer.backend import EspeakBackend

    if not isinstance(codes, list) or not codes or not all(type(code) is int and 0 <= code < 65536 for code in codes):
        raise ValueError("expected a nonempty list of 16-bit NeuCodec reference indices")
    if not reference or not voice:
        raise ValueError("a voice name and exact reference transcript are required")
    phonemizer = EspeakBackend(
        "en-us", preserve_punctuation=True, with_stress=True,
        words_mismatch="ignore", language_switch="remove-flags",
    )
    chat = tokenizer.encode("user: Convert the text to speech:<|TEXT_REPLACE|>\nassistant:<|SPEECH_REPLACE|>")
    vocab = tokenizer.get_vocab()
    text_index = chat.index(vocab["<|TEXT_REPLACE|>"])
    speech_index = chat.index(vocab["<|SPEECH_REPLACE|>"])
    speech_prompt = tokenizer.encode("".join(f"<|speech_{code}|>" for code in codes), add_special_tokens=False)
    if speech_prompt != [vocab[f"<|speech_{code}|>"] for code in codes]:
        raise ValueError("tokenizer did not preserve the reference codes as individual speech tokens")

    phones = phonemizer.phonemize([reference] + [line.get("delivery_text", line["text"]) for line in lines])
    base_phones = " ".join(phones[0].split())
    compiled = []
    for line, target_phones in zip(lines, phones[1:], strict=True):
        text_phones = base_phones + " " + " ".join(target_phones.split())
        prompt = (
            chat[:text_index] + [vocab["<|TEXT_PROMPT_START|>"]]
            + tokenizer.encode(text_phones, add_special_tokens=False)
            + [vocab["<|TEXT_PROMPT_END|>"]] + chat[text_index + 1:speech_index]
            + [vocab["<|SPEECH_GENERATION_START|>"]] + speech_prompt
        )
        if len(prompt) >= 2048:
            raise ValueError(f"the reference and cue {line['id']} exceed Air's 2048-token speech context")
        compiled.append({**line, "prompt_tokens": prompt})
    return {
        "version": 1, "voice": voice, "reference": reference,
        "tokenizer_sha256": tokenizer_sha256, "reference_codes": codes, "lines": compiled,
    }


def prepare_reference_audio(wav_path):
    import numpy as np

    rate = 16000
    # At 50 codes/second, recordings beyond this cannot fit Air's context.
    max_seconds = 41
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(wav_path), "-map", "0:a:0",
        "-ac", "1", "-ar", str(rate), "-t", str(max_seconds), "-f", "f32le", "pipe:1",
    ])
    waveform = np.frombuffer(raw, dtype="<f4")
    if waveform.size == 0 or not np.isfinite(waveform).all():
        raise ValueError("reference WAV has no finite audio")
    if waveform.size >= max_seconds * rate:
        raise ValueError("select the short reference passage from this recording before encoding")
    # Trim edge silence and retain 120 ms around the detected take.
    hop = rate // 50
    frames = np.pad(waveform, (0, -len(waveform) % hop)).reshape(-1, hop)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    active = np.flatnonzero(rms >= max(0.001, float(rms.max()) * 0.04))
    if not len(active):
        raise ValueError("reference take is silent or below the recording level needed for encoding")
    pad = int(0.12 * rate)
    start = max(int(active[0]) * hop - pad, 0)
    stop = min((int(active[-1]) + 1) * hop + pad, len(waveform))
    segment = waveform[start:stop]
    peak = float(np.max(np.abs(segment)))
    gain = min(1.0, 0.99 / peak)
    pcm = np.rint(segment * (32768 * gain)).astype("<i2")
    return pcm, {
        "input_samples": len(waveform), "retained_samples": len(pcm),
        "retained_start": start, "sample_rate": rate, "gain": gain,
    }


def encode_reference_pcm(encoder, extractor, pcm):
    import torch
    inputs = extractor(
        audio=pcm.astype("float32") / 32768, sampling_rate=extractor.sampling_rate, return_tensors="pt",
    ).to(encoder.device, encoder.dtype)
    with torch.inference_mode():
        encoded = encoder.encode(**inputs).audio_codes
    if encoded.ndim != 3 or tuple(encoded.shape[:2]) != (1, 1):
        raise ValueError(f"expected one NeuCodec codebook, got {tuple(encoded.shape)}")
    codes = encoded[0, 0].tolist()
    if not codes or not all(type(code) is int and 0 <= code < 65536 for code in codes):
        raise ValueError("NeuCodec returned invalid reference indices")
    return codes


def encode_reference(args):
    import torch
    from transformers import AutoFeatureExtractor, AutoModel

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    pcm, audio = prepare_reference_audio(args.wav)
    extractor = AutoFeatureExtractor.from_pretrained(args.encoder, local_files_only=True)
    if extractor.sampling_rate != audio["sample_rate"]:
        raise ValueError(f"unexpected NeuCodec encoder sample rate {extractor.sampling_rate}")
    encoder = AutoModel.from_pretrained(args.encoder, local_files_only=True, dtype=torch.float32).eval()
    if encoder.config.model_type != "neucodec":
        raise ValueError(f"expected the official NeuCodec model in {args.encoder}")
    codes = encode_reference_pcm(encoder, extractor, pcm)
    with wave.open(str(args.normalized_wav), "wb") as w:
        w.setparams((1, 2, audio["sample_rate"], 0, "NONE", "not compressed"))
        w.writeframes(pcm.tobytes())
    result = {
        "version": 1, "codes": codes, "source_wav_sha256": sha256(args.wav),
        "encoder_model_sha256": sha256(args.encoder / "model.safetensors"),
        **audio,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Encoded {len(codes)} reference codes from {len(pcm) / audio['sample_rate']:.2f}s of speech", flush=True)


def render_recorded_voice(args):
    root = args.pilot_dir
    encoder = args.encoder or root / "neucodec-encoder"
    eos = args.eos or root / "eos-announcer"
    for path in (args.wav, args.transcript, args.catalog, eos, root / "air-q8.mll",
                 root / "codec-fp32.safetensors", encoder / "model.safetensors"):
        if not path.is_file():
            raise ValueError(f"required voice pipeline file is missing: {path}")
    out = args.out_dir.resolve()
    if out.exists():
        raise ValueError(f"voice output already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "GOMAXPROCS": str(args.threads), "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"}
    prep = [sys.executable, "-B", str(Path(__file__).resolve())]
    with tempfile.TemporaryDirectory(prefix="." + out.name + "-", dir=out.parent) as pending:
        stage = Path(pending)
        transcript = stage / "transcript.txt"
        transcript.write_bytes(args.transcript.read_bytes())
        codes, voice = stage / "reference-codes.json", stage / "voice.json"
        subprocess.run(prep + [
            "encode", "--wav", str(args.wav), "--encoder", str(encoder), "--threads", str(args.threads),
            "--normalized-wav", str(stage / "reference-16k.wav"), "--out", str(codes),
        ], check=True, env=env)
        prompt_args = [
            "voice", "--air", str(root / "air"), "--catalog", str(args.catalog), "--out", str(voice),
            "--reference-codes", str(codes), "--transcript", str(transcript), "--voice-name", args.voice_name,
        ]
        if args.cue is not None:
            prompt_args += ["--cue", args.cue]
        if args.delivery_text is not None:
            prompt_args += ["--delivery-text", args.delivery_text]
        subprocess.run(prep + prompt_args, check=True, env=env)
        subprocess.run([
            str(eos.resolve()), "speech", "--lm", str(root / "air-q8.mll"),
            "--codec", str(root / "codec-fp32.safetensors"), "--voice-pack", str(voice),
            "--prefill-cache", str(stage / "prompts.eoskv"), "--render-dir", str(stage / "wav"),
        ], check=True, env=env)
        if out.exists():
            raise ValueError(f"voice output appeared during rendering: {out}")
        stage.rename(out)
    print(f"Voice pack and WAVs ready in {out}", flush=True)


def decoder_shapes():
    shapes = {}

    def weights(name, shape, bias):
        shapes[name + ".weight"] = shape
        if bias:
            shapes[name + ".bias"] = (shape[0],)

    width = 1024
    base = "generator.backbone"
    weights("generator.quantizer.project_out", (2048, 8), True)
    weights("fc_post_a", (width, 2048), True)
    weights(base + ".embed", (width, width, 7), True)
    weights(base + ".final_layer_norm", (width,), True)
    weights("generator.head.out", (1922, width), True)
    for section in ("prior_net", "post_net"):
        for i in range(2):
            for j in (1, 2):
                weights(f"{base}.{section}.{i}.norm{j}", (width,), True)
                weights(f"{base}.{section}.{i}.conv{j}", (width, width, 3), True)
    for i in range(12):
        block = f"{base}.transformers.{i}"
        for norm in ("att_norm", "ffn_norm"):
            weights(f"{block}.{norm}", (width,), False)
        weights(block + ".att.c_attn", (3 * width, width), False)
        weights(block + ".att.c_proj", (width, width), False)
        weights(block + ".mlp.fc1", (4 * width, width), False)
        weights(block + ".mlp.fc2", (width, 4 * width), False)
    return shapes


def onnx_weights(path, shapes):
    import numpy as np
    import onnx
    from onnx import numpy_helper

    graph = onnx.load(path, load_external_data=False).graph
    initializers = {item.name: item for item in graph.initializer}
    aliases = dict(initializers)
    for item in graph.initializer:
        for prop in item.metadata_props:
            if prop.key == "pkg.torch.onnx.original_node_name":
                aliases[prop.value] = item

    def module_nodes(parameter):
        module = "model." + parameter.rsplit(".", 1)[0]
        pattern = re.compile(r"(?<![\w.])" + re.escape(module) + r"(?![\w.])")
        for node in graph.node:
            info = " ".join([node.name, node.doc_string] + [prop.value for prop in node.metadata_props])
            if pattern.search(info):
                yield node

    def linear_operand(parameter, shape):
        candidates = {}
        for node in module_nodes(parameter):
            if node.op_type not in {"MatMul", "Gemm"} or len(node.input) < 2:
                continue
            if node.input[1] not in initializers:
                continue
            item = initializers[node.input[1]]
            transposed = node.op_type == "MatMul" or not any(
                a.name == "transB" and a.i for a in node.attribute
            )
            expected = shape[::-1] if transposed else shape
            if tuple(item.dims) == expected:
                candidates[item.name] = (item, transposed)
        if len(candidates) != 1:
            raise ValueError(f"ONNX graph lacks a unique named linear operand for {parameter}")
        return next(iter(candidates.values()))

    def group_norm_affine(parameter, width):
        # The published graph lowers GroupNorm to InstanceNormalization and
        # folds each channel's affine parameters into the following Mul/Add.
        op = "Mul" if parameter.endswith(".weight") else "Add"
        candidates = {
            input_name
            for node in module_nodes(parameter) if node.op_type == op
            for input_name in node.input if input_name in initializers
            and tuple(initializers[input_name].dims) in {(width,), (width, 1), (1, width, 1)}
        }
        if len(candidates) != 1:
            raise ValueError(f"ONNX graph lacks a unique GroupNorm affine tensor for {parameter}")
        return initializers[candidates.pop()]

    for name, shape in shapes.items():
        item = aliases.get(name) or aliases.get(f"model.{name}") or aliases.get("p_model_" + name.replace(".", "_"))
        transpose = False
        if item is None and len(shape) == 2:
            item, transpose = linear_operand(name, shape)
        if item is None and re.search(r"\.(?:prior_net|post_net)\.\d+\.norm[12]\.(?:weight|bias)$", name):
            item = group_norm_affine(name, shape[0])
        if item is None:
            raise ValueError(f"ONNX graph lacks named NeuCodec weight {name}")
        value = numpy_helper.to_array(item, base_dir=str(path.parent))
        if transpose:
            value = value.T
        elif len(shape) == 1 and value.size == shape[0]:
            value = value.reshape(shape)
        if value.shape != shape or value.dtype != np.float32:
            raise ValueError(f"{name} has {value.dtype} {value.shape}, expected float32 {shape}")
        yield name, np.ascontiguousarray(value)


def prepare_codec(args):
    from safetensors.numpy import save_file

    weights = dict(onnx_weights(args.onnx, decoder_shapes()))
    save_file(weights, args.out, metadata={"source_model_onnx_sha256": sha256(args.onnx)})
    print(f"Packed {len(weights)} NeuCodec decoder tensors")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    single_cue = argparse.ArgumentParser(add_help=False)
    single_cue.add_argument("--cue", help="prepare one catalog cue by slug")
    single_cue.add_argument("--delivery-text", help="pronunciation or punctuation for the selected cue")
    catalog = sub.add_parser("catalog", help="Print IF 2112 PA cues as JSON")
    catalog.add_argument("--catalog", type=Path, required=True)
    voice = sub.add_parser("voice", parents=[single_cue], help="Compile a reference and the PA prompts")
    voice.add_argument("--air", type=Path, required=True)
    source = voice.add_mutually_exclusive_group(required=True)
    source.add_argument("--samples", type=Path, help="directory containing the pinned Dave reference")
    source.add_argument("--reference-codes", type=Path, help="reference-codes.json produced by encode")
    voice.add_argument("--transcript", type=Path)
    voice.add_argument("--voice-name", default="if2112-announcer")
    voice.add_argument("--catalog", type=Path, required=True)
    voice.add_argument("--out", type=Path, required=True)
    codec = sub.add_parser("codec", help="Pack the official FP32 NeuCodec ONNX decoder's weights")
    codec.add_argument("--onnx", type=Path, required=True)
    codec.add_argument("--out", type=Path, required=True)
    encode = sub.add_parser("encode", help="Encode a local WAV once with the official NeuCodec model")
    encode.add_argument("--wav", type=Path, required=True)
    encode.add_argument("--encoder", type=Path, required=True)
    encode.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    encode.add_argument("--normalized-wav", type=Path, required=True)
    encode.add_argument("--out", type=Path, required=True)
    recording = sub.add_parser("recorded-voice", parents=[single_cue], help="Build a voice pack and render PA cues in native Eos")
    recording.add_argument("--wav", type=Path, required=True)
    recording.add_argument("--transcript", type=Path, required=True)
    recording.add_argument("--out-dir", type=Path, required=True)
    recording.add_argument("--voice-name", default="if2112-announcer")
    recording.add_argument("--pilot-dir", type=Path, default=PILOT)
    recording.add_argument("--catalog", type=Path, default=CATALOG)
    recording.add_argument("--encoder", type=Path)
    recording.add_argument("--eos", type=Path)
    recording.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    args = cli.parse_args()
    if getattr(args, "delivery_text", None) is not None and (args.cue is None or not args.delivery_text.strip()):
        cli.error("--delivery-text requires --cue and nonempty text")
    if args.mode == "voice":
        if args.reference_codes is not None and args.transcript is None:
            voice.error("--reference-codes requires --transcript")
        prepare_voice(args)
    elif args.mode == "codec":
        prepare_codec(args)
    elif args.mode == "encode":
        encode_reference(args)
    elif args.mode == "recorded-voice":
        render_recorded_voice(args)
    else:
        print(json.dumps(pa_catalog(args.catalog), indent=2))


if __name__ == "__main__":
    main()
