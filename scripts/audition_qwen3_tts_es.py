#!/usr/bin/env python3
"""Spanish game-cast audition & deterministic golden parity dump for Qwen3-TTS 12Hz.

Generates Neutral Latin American Spanish (NO Castilian ceceo) takes across
three characters using Qwen3-TTS-12Hz-1.7B-VoiceDesign, compares against
runtime voice cloning on Qwen3-TTS-12Hz-0.6B-Base, writes audition_report.json,
and dumps deterministic golden parity fixtures for Eos (CPU / CUDA / Metal).

Usage:
    python scripts/audition_qwen3_tts_es.py \
        --vd-model /home/draco/work/eos/datasets/qwen3-tts/1.7B-VoiceDesign \
        --base-model /home/draco/work/eos/datasets/qwen3-tts/0.6B-Base \
        --out-dir /home/draco/work/eos/runs/qwen3-tts-es-audition
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch

# Neutral Latin American Spanish voice-design cast specification.
# Every instruction explicitly requests neutral LatAm pronunciation and forbids Castilian ceceo/distinción.
CAST_TAKES: List[Dict[str, str]] = [
    # El Narrador (3 emotional registers)
    {
        "filename": "narrador_apertura_epica.wav",
        "character": "El Narrador",
        "register": "apertura_epica",
        "instruct": (
            "Voz masculina madura de barítono cálido y cinematográfico, narrador de videojuego épico "
            "en español latinoamericano neutro (seseo natural, sin ceceo castellano ni acento regional marcado). "
            "Ritmo pausado y majestuoso, dicción cristalina, presencia profunda y serena."
        ),
        "text": (
            "Antes de que el último faro se apagara sobre la bahía de Ceniza, los viejos cronistas "
            "juraron que el mar guardaba el eco de tres imperios olvidados. Esta noche, las campanas "
            "vuelven a sonar."
        ),
    },
    {
        "filename": "narrador_susurro_tenso.wav",
        "character": "El Narrador",
        "register": "susurro_tenso",
        "instruct": (
            "Voz masculina grave y contenida, casi un susurro tenso de suspenso en español latinoamericano "
            "neutro (sin ceceo castellano). Respiración cercana, ritmo lento con pausas inquietantes, "
            "atmósfera oscura e íntima."
        ),
        "text": (
            "No enciendas la linterna. Si miras con cuidado entre las columnas del muelle, verás que "
            "las sombras no se mueven con el viento... te están esperando."
        ),
    },
    {
        "filename": "narrador_batalla_dramatica.wav",
        "character": "El Narrador",
        "register": "batalla_dramatica",
        "instruct": (
            "Voz masculina épica y poderosa, narrador de batalla climática en español latinoamericano "
            "neutro (sin ceceo castellano). Energía alta, proyección firme, ritmo urgente y dramático "
            "sin perder claridad en las consonantes."
        ),
        "text": (
            "¡Las murallas ceden bajo el fuego de los colosos! Cientos de estandartes atraviesan el "
            "humo mientras el puente de hierro cruje sobre el abismo. ¡No habrá retirada esta noche!"
        ),
    },
    # Valeria (protagonista, 3 emotional registers)
    {
        "filename": "valeria_sarcasmo.wav",
        "character": "Valeria",
        "register": "sarcasmo",
        "instruct": (
            "Voz femenina joven adulta de contralto ágil y expresiva, protagonista de acción con ingenio "
            "mordaz, en español latinoamericano neutro (seseo natural, sin ceceo castellano). Tono "
            "sarcástico, relajado y ligeramente burlón, con ritmo vivo."
        ),
        "text": (
            "Qué plan tan brillante: entramos por la puerta principal, saludamos a los guardias y "
            "rezamos para que olviden cómo usar una espada. En serio, ¿siempre improvisas así?"
        ),
    },
    {
        "filename": "valeria_combate_urgencia.wav",
        "character": "Valeria",
        "register": "combate_urgencia",
        "instruct": (
            "Voz femenina joven adulta firme e intensa en medio del combate, español latinoamericano "
            "neutro (sin ceceo castellano). Proyección urgente y decidida, respiración agitada pero "
            "controlada, dicción precisa y valiente."
        ),
        "text": (
            "¡Cúbrete detrás de los arcos! Voy a distraer al centinela mientras cruzas la pasarela. "
            "¡Cuando escuches el disparo, corre sin mirar atrás!"
        ),
    },
    {
        "filename": "valeria_reflexion_suave.wav",
        "character": "Valeria",
        "register": "reflexion_suave",
        "instruct": (
            "Voz femenina joven adulta suave, sincera y melancólica en un momento tranquilo, español "
            "latinoamericano neutro (sin ceceo castellano). Volumen moderado, calidez vulnerable, "
            "pausas naturales de reflexión."
        ),
        "text": (
            "Pensé que si recuperábamos el reloj de mi padre todo volvería a su lugar. Ahora entiendo "
            "que hay heridas que el tiempo no cierra... solo nos enseña a caminar con ellas."
        ),
    },
    # Kael (antagonist, 2 emotional registers)
    {
        "filename": "kael_amenaza_fria.wav",
        "character": "Kael",
        "register": "amenaza_fria",
        "instruct": (
            "Voz masculina fría, calculadora y elegante de antagonista, timbre medio-bajo aterciopelado, "
            "español latinoamericano neutro (seseo natural, sin ceceo castellano). Control absoluto, "
            "ritmo lento e implacable, amenaza serena y peligrosa."
        ),
        "text": (
            "Te di tres oportunidades para entregar la llave y marcharte con vida. Admirable tu "
            "terquedad, Valeria... aunque suele ser la última virtud que conservan los vencidos."
        ),
    },
    {
        "filename": "kael_furia.wav",
        "character": "Kael",
        "register": "furia",
        "instruct": (
            "Voz masculina de antagonista desatando furia contenida que estalla con autoridad feroz, "
            "español latinoamericano neutro (sin ceceo castellano). Timbre grave y resonante, intensidad "
            "alta, articulación cortante y amenazadora."
        ),
        "text": (
            "¡Basta de juegos! ¿Crees que puedes incendiar mi ciudad y llamarlo justicia? ¡Voy a "
            "derribar esta fortaleza piedra por piedra hasta que supliques por el silencio!"
        ),
    },
]

CLONE_TEST_TEXT = (
    "Las torres del puerto ardían en silencio mientras el viento del sur borraba las últimas "
    "huellas sobre la piedra húmeda. Nadie recordaba quién dio la orden."
)

GOLDEN_TEXT = "La niebla cubría el puerto cuando sonó la primera campana."
GOLDEN_INSTRUCT = (
    "Voz masculina madura de barítono sereno, narrador en español latinoamericano neutro "
    "(seseo natural, sin ceceo castellano). Ritmo pausado y dicción clara."
)
GOLDEN_LANGUAGE = "Spanish"
GOLDEN_MAX_NEW_TOKENS = 24
GOLDEN_CODEC_FRAMES = 12


def audio_metrics(wav: np.ndarray, sr: int) -> Dict[str, Any]:
    wav_f32 = np.asarray(wav, dtype=np.float32).reshape(-1)
    if wav_f32.size == 0:
        return {
            "sample_rate": int(sr),
            "num_samples": 0,
            "audio_seconds": 0.0,
            "rms_dbfs": None,
            "peak_amp": 0.0,
            "clipped": False,
        }
    rms = float(np.sqrt(np.mean(np.square(wav_f32), dtype=np.float64)))
    peak = float(np.max(np.abs(wav_f32)))
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-12))
    return {
        "sample_rate": int(sr),
        "num_samples": int(wav_f32.size),
        "audio_seconds": round(float(wav_f32.size) / float(sr), 4),
        "rms_dbfs": round(rms_dbfs, 2),
        "peak_amp": round(peak, 5),
        "clipped": bool(peak >= 0.999),
    }


def _normalize_es(text: str) -> List[str]:
    import re

    t = text.lower()
    t = re.sub(r"[^\w\sáéíóúüñ]", " ", t)
    return [w for w in t.split() if w]


def _word_error_rate(ref: str, hyp: str) -> float:
    r = _normalize_es(ref)
    h = _normalize_es(hyp)
    if not r:
        return 0.0
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r, start=1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(h, start=1):
            cur = dp[j]
            cost = 0 if rw == hw else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return float(dp[-1]) / float(len(r))


def try_load_whisper() -> Tuple[Optional[str], Any]:
    """Load an already-installed Whisper backend without downloading huge models."""
    try:
        import faster_whisper  # type: ignore

        return "faster-whisper", faster_whisper
    except ImportError:
        pass
    try:
        import whisper  # type: ignore

        return "whisper", whisper
    except ImportError:
        pass
    return None, None


def pick_attn_implementation() -> str:
    try:
        import flash_attn  # noqa: F401

        return "flash_attention_2"
    except ImportError:
        return "sdpa"


def seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_voicedesign_audition(
    vd_model_path: str,
    out_dir: Path,
    golden_dir: Path,
    device: str,
    attn_impl: str,
    seed: int,
    skip_golden: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    from qwen_tts import Qwen3TTSModel

    print(f"[1/2] Loading 1.7B-VoiceDesign from {vd_model_path} ({attn_impl}) ...")
    t_load = time.perf_counter()
    tts = Qwen3TTSModel.from_pretrained(
        vd_model_path,
        device_map=device,
        dtype=torch.bfloat16,
        attn_implementation=attn_impl,
    )
    load_s = time.perf_counter() - t_load
    print(f"      Loaded in {load_s:.2f}s | supported_languages={sorted(tts.model.get_supported_languages())}")

    results: List[Dict[str, Any]] = []
    for idx, take in enumerate(CAST_TAKES):
        seed_all(seed + idx)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        wavs, sr = tts.generate_voice_design(
            text=take["text"],
            language="Spanish",
            instruct=take["instruct"],
            non_streaming_mode=True,
            max_new_tokens=1024,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        peak_vram_mb = (
            torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
        )

        wav = np.asarray(wavs[0], dtype=np.float32)
        out_path = out_dir / take["filename"]
        sf.write(str(out_path), wav, sr, subtype="PCM_16")
        metrics = audio_metrics(wav, sr)
        x_rt = metrics["audio_seconds"] / wall_s if wall_s > 0 else 0.0

        rec = {
            "filename": take["filename"],
            "path": str(out_path),
            "character": take["character"],
            "register": take["register"],
            "model": "Qwen3-TTS-12Hz-1.7B-VoiceDesign",
            "language": "Spanish",
            "instruct": take["instruct"],
            "text": take["text"],
            "wall_time_s": round(wall_s, 3),
            "x_rt": round(x_rt, 3),
            "peak_vram_mb": round(peak_vram_mb, 1),
            **metrics,
        }
        results.append(rec)
        print(
            f"      [{idx + 1}/{len(CAST_TAKES)}] {take['filename']}: "
            f"{metrics['audio_seconds']:.2f}s audio in {wall_s:.2f}s ({x_rt:.2f}xRT) "
            f"rms={metrics['rms_dbfs']:.1f}dBFS peak={metrics['peak_amp']:.3f} "
            f"vram={peak_vram_mb:.0f}MB"
        )

    golden_summary: Dict[str, Any] = {}
    if not skip_golden:
        golden_summary = dump_golden_bundle(tts, golden_dir, attn_impl=attn_impl, seed=seed)

    # Free VRAM before loading 0.6B-Base
    del tts
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results, golden_summary


@torch.no_grad()
def dump_golden_bundle(
    tts: Any,
    golden_dir: Path,
    attn_impl: str,
    seed: int,
) -> Dict[str, Any]:
    golden_dir.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    tts.model.eval()

    assistant_text = tts._build_assistant_text(GOLDEN_TEXT)
    instruct_text = tts._build_instruct_text(GOLDEN_INSTRUCT)
    input_ids_list = tts._tokenize_texts([assistant_text])
    instruct_ids_list = tts._tokenize_texts([instruct_text])

    # Capture first generated step logits from talker.codec_head
    captured: Dict[str, Any] = {}

    def _codec_head_hook(_module: Any, _inputs: Any, output: torch.Tensor) -> None:
        if "first_step_logits" not in captured:
            last_logits = output[0, -1, :].detach().float().cpu()
            top_vals, top_ids = torch.topk(last_logits, k=10)
            captured["first_step_logits"] = last_logits
            captured["first_step_top10_ids"] = top_ids.tolist()
            captured["first_step_top10_logits"] = [round(float(x), 6) for x in top_vals.tolist()]
            captured["prefill_seq_len"] = int(output.shape[1])

    hook = tts.model.talker.codec_head.register_forward_hook(_codec_head_hook)
    try:
        gen_kwargs = tts._merge_generate_kwargs(
            do_sample=False,
            subtalker_dosample=False,
            max_new_tokens=GOLDEN_MAX_NEW_TOKENS,
            repetition_penalty=1.0,
        )
        t0 = time.perf_counter()
        talker_codes_list, _ = tts.model.generate(
            input_ids=input_ids_list,
            instruct_ids=instruct_ids_list,
            languages=[GOLDEN_LANGUAGE],
            non_streaming_mode=True,
            **gen_kwargs,
        )
        gen_s = time.perf_counter() - t0
    finally:
        hook.remove()

    codes_tensor = talker_codes_list[0].detach().cpu().to(torch.long)  # [T, 16]
    codes_list = codes_tensor.tolist()

    wavs, fs = tts.model.speech_tokenizer.decode([{"audio_codes": talker_codes_list[0]}])
    wav_f32 = np.asarray(wavs[0], dtype="<f4").reshape(-1)
    wav_path = golden_dir / "golden_1b7_wav.f32"
    wav_f32.tofile(str(wav_path))

    # Also save a playable WAV copy for quick listening
    sf.write(str(golden_dir / "golden_1b7_wav.wav"), wav_f32, fs, subtype="PCM_16")

    lang_id = tts.model.config.talker_config.codec_language_id.get(GOLDEN_LANGUAGE.lower())
    golden_json = {
        "model": "Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "text": GOLDEN_TEXT,
        "instruct": GOLDEN_INSTRUCT,
        "language": GOLDEN_LANGUAGE,
        "language_id": int(lang_id) if lang_id is not None else None,
        "non_streaming_mode": True,
        "do_sample": False,
        "subtalker_dosample": False,
        "repetition_penalty": 1.0,
        "max_new_tokens": GOLDEN_MAX_NEW_TOKENS,
        "attn_implementation": attn_impl,
        "torch_dtype": "bfloat16",
        "seed": seed,
        "sample_rate": int(fs),
        "num_samples": int(wav_f32.size),
        "codes_shape": [int(codes_tensor.shape[0]), int(codes_tensor.shape[1])],
        "prefill_seq_len": captured.get("prefill_seq_len"),
        "input_ids": input_ids_list[0][0].detach().cpu().tolist(),
        "instruct_ids": instruct_ids_list[0][0].detach().cpu().tolist(),
        "codes": codes_list,
        "first_step_top10_ids": captured["first_step_top10_ids"],
        "first_step_top10_logits": captured["first_step_top10_logits"],
        "gen_wall_time_s": round(gen_s, 3),
        "wav_f32_path": str(wav_path),
    }
    json_path = golden_dir / "golden_1b7_voicedesign.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(golden_json, f, indent=2, ensure_ascii=False)

    # Standalone 12Hz codec golden slice (codes[:12])
    slice_len = min(GOLDEN_CODEC_FRAMES, int(codes_tensor.shape[0]))
    codes_12_tensor = talker_codes_list[0][:slice_len].contiguous()
    wavs_12, fs_12 = tts.model.speech_tokenizer.decode([{"audio_codes": codes_12_tensor}])
    wav_12_f32 = np.asarray(wavs_12[0], dtype="<f4").reshape(-1)
    codec_wav_path = golden_dir / "golden_codec_wav.f32"
    wav_12_f32.tofile(str(codec_wav_path))

    codec_json_path = golden_dir / "golden_codec_codes.json"
    with open(codec_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "tokenizer": "Qwen3-TTS-Tokenizer-12Hz",
                "sample_rate": int(fs_12),
                "num_samples": int(wav_12_f32.size),
                "shape": [slice_len, int(codes_12_tensor.shape[1])],
                "codes": codes_12_tensor.detach().cpu().tolist(),
                "wav_f32_path": str(codec_wav_path),
            },
            f,
            indent=2,
        )

    print(
        f"      Golden bundle saved: codes={list(codes_tensor.shape)}, "
        f"wav={wav_f32.size} samples, top1=({captured['first_step_top10_ids'][0]}, "
        f"{captured['first_step_top10_logits'][0]:.4f}), codec_slice=[{slice_len}, {codes_12_tensor.shape[1]}]"
    )
    return {
        "golden_json_path": str(json_path),
        "golden_wav_f32_path": str(wav_path),
        "golden_codec_codes_path": str(codec_json_path),
        "golden_codec_wav_f32_path": str(codec_wav_path),
        "codes_shape": [int(codes_tensor.shape[0]), int(codes_tensor.shape[1])],
        "wav_num_samples": int(wav_f32.size),
        "codec_slice_shape": [slice_len, int(codes_12_tensor.shape[1])],
        "codec_wav_num_samples": int(wav_12_f32.size),
        "first_step_top10_ids": captured["first_step_top10_ids"],
        "first_step_top10_logits": captured["first_step_top10_logits"],
    }


def run_base_clone_comparison(
    base_model_path: str,
    ref_wav_path: Path,
    ref_text: str,
    out_dir: Path,
    device: str,
    attn_impl: str,
    seed: int,
) -> Dict[str, Any]:
    from qwen_tts import Qwen3TTSModel

    print(f"[2/2] Loading 0.6B-Base from {base_model_path} ({attn_impl}) ...")
    t_load = time.perf_counter()
    tts = Qwen3TTSModel.from_pretrained(
        base_model_path,
        device_map=device,
        dtype=torch.bfloat16,
        attn_implementation=attn_impl,
    )
    print(f"      Loaded in {time.perf_counter() - t_load:.2f}s")

    seed_all(seed + 100)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    wavs, sr = tts.generate_voice_clone(
        text=CLONE_TEST_TEXT,
        language="Spanish",
        ref_audio=str(ref_wav_path),
        ref_text=ref_text,
        x_vector_only_mode=False,
        non_streaming_mode=True,
        max_new_tokens=1024,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
    )

    wav = np.asarray(wavs[0], dtype=np.float32)
    out_path = out_dir / "narrador_0b6_clone.wav"
    sf.write(str(out_path), wav, sr, subtype="PCM_16")
    metrics = audio_metrics(wav, sr)
    x_rt = metrics["audio_seconds"] / wall_s if wall_s > 0 else 0.0
    print(
        f"      narrador_0b6_clone.wav: {metrics['audio_seconds']:.2f}s audio in {wall_s:.2f}s "
        f"({x_rt:.2f}xRT) rms={metrics['rms_dbfs']:.1f}dBFS peak={metrics['peak_amp']:.3f} "
        f"vram={peak_vram_mb:.0f}MB"
    )
    del tts
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "filename": "narrador_0b6_clone.wav",
        "path": str(out_path),
        "character": "El Narrador (0.6B-Base clone)",
        "register": "clone_icl_comparison",
        "model": "Qwen3-TTS-12Hz-0.6B-Base",
        "language": "Spanish",
        "ref_audio": str(ref_wav_path),
        "ref_text": ref_text,
        "text": CLONE_TEST_TEXT,
        "wall_time_s": round(wall_s, 3),
        "x_rt": round(x_rt, 3),
        "peak_vram_mb": round(peak_vram_mb, 1),
        **metrics,
    }


def maybe_score_whisper(takes: List[Dict[str, Any]]) -> Tuple[bool, str]:
    backend, mod = try_load_whisper()
    if backend is None:
        return False, "skipped (neither faster-whisper nor whisper is installed in this environment)"
    try:
        if backend == "faster-whisper":
            model = mod.WhisperModel("small", device="cuda", compute_type="float16")
            for take in takes:
                segs, _ = model.transcribe(take["path"], language="es")
                hyp = " ".join(s.text.strip() for s in segs)
                take["whisper_transcript"] = hyp
                take["wer_es"] = round(_word_error_rate(take["text"], hyp), 4)
        else:
            model = mod.load_model("small")
            for take in takes:
                res = model.transcribe(take["path"], language="es")
                hyp = res.get("text", "").strip()
                take["whisper_transcript"] = hyp
                take["wer_es"] = round(_word_error_rate(take["text"], hyp), 4)
        return True, f"scored with {backend} (small, language=es)"
    except Exception as exc:
        return False, f"skipped ({backend} failed: {exc})"


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3-TTS 12Hz Spanish game-cast audition")
    parser.add_argument(
        "--vd-model",
        type=str,
        default="/home/draco/work/eos/datasets/qwen3-tts/1.7B-VoiceDesign",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="/home/draco/work/eos/datasets/qwen3-tts/0.6B-Base",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="/home/draco/work/eos/runs/qwen3-tts-es-audition",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-golden", action="store_true")
    parser.add_argument("--skip-clone", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    golden_dir = out_dir / "golden"
    out_dir.mkdir(parents=True, exist_ok=True)
    golden_dir.mkdir(parents=True, exist_ok=True)

    attn_impl = pick_attn_implementation()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"Device: {args.device} ({gpu_name}) | attn={attn_impl} | torch={torch.__version__}")

    takes, golden_summary = run_voicedesign_audition(
        vd_model_path=args.vd_model,
        out_dir=out_dir,
        golden_dir=golden_dir,
        device=args.device,
        attn_impl=attn_impl,
        seed=args.seed,
        skip_golden=args.skip_golden,
    )

    if not args.skip_clone:
        ref_take = CAST_TAKES[0]
        clone_rec = run_base_clone_comparison(
            base_model_path=args.base_model,
            ref_wav_path=out_dir / ref_take["filename"],
            ref_text=ref_take["text"],
            out_dir=out_dir,
            device=args.device,
            attn_impl=attn_impl,
            seed=args.seed,
        )
        takes.append(clone_rec)

    wer_ran, wer_note = maybe_score_whisper(takes)

    report = {
        "device": args.device,
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "attn_implementation": attn_impl,
        "seed": args.seed,
        "whisper_wer_ran": wer_ran,
        "whisper_wer_note": wer_note,
        "takes": takes,
        "golden": golden_summary,
    }
    report_path = out_dir / "audition_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Done. Report written to {report_path}")


if __name__ == "__main__":
    sys.exit(main() or 0)
