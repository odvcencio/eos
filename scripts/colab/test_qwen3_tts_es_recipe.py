# coding=utf-8
"""Unit tests for scripts/colab/qwen3_tts_es_recipe.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import qwen3_tts_es_recipe as recipe  # noqa: E402


# ---------------------------------------------------------------------------
# Lightweight Mock Tokenizer / Config / Model (0.6B & 1.7B geometries)
# ---------------------------------------------------------------------------


class MockProcessor:
    """Deterministic word/special-token tokenizer mirroring Qwen3-TTS chat tags."""

    SPECIAL = {
        "<|im_start|>": 151644,
        "<|im_end|>": 151645,
        "assistant": 77091,
        "user": 872,
        "\n": 198,
    }

    def __call__(self, text: str, return_tensors: str = "pt", padding: bool = True):
        # Split keeping special markers and newline
        tokens: List[int] = []
        s = text
        i = 0
        while i < len(s):
            matched = False
            for marker, tid in self.SPECIAL.items():
                if s.startswith(marker, i):
                    tokens.append(tid)
                    i += len(marker)
                    matched = True
                    break
            if matched:
                continue
            if s[i].isspace():
                i += 1
                continue
            j = i
            while j < len(s) and not s[j].isspace() and not s[j:].startswith("<|"):
                j += 1
            word = s[i:j]
            tokens.append(100 + (sum(ord(ch) for ch in word) % 5000))
            i = j
        return {"input_ids": torch.tensor([tokens], dtype=torch.long)}


def make_mock_config(text_hidden_size: int = 2048, hidden_size: int = 1024):
    talker_cfg = SimpleNamespace(
        text_hidden_size=text_hidden_size,
        hidden_size=hidden_size,
        vocab_size=3072,
        num_code_groups=16,
        codec_think_id=2154,
        codec_nothink_id=2155,
        codec_think_bos_id=2156,
        codec_think_eos_id=2157,
        codec_pad_id=2148,
        codec_bos_id=2149,
        codec_eos_token_id=2150,
        codec_language_id={
            "english": 2050,
            "spanish": 2054,
            "french": 2061,
        },
        spk_id={},
        spk_is_dialect={},
    )
    return SimpleNamespace(
        tts_model_type="base",
        tts_pad_token_id=151671,
        tts_bos_token_id=151672,
        tts_eos_token_id=151673,
        talker_config=talker_cfg,
    )


class MockCodePredictor(nn.Module):
    def __init__(self, hidden_size: int, num_code_groups: int = 16, vocab_size: int = 2048):
        super().__init__()
        self.codec_embedding = nn.ModuleList(
            [nn.Embedding(vocab_size, hidden_size) for _ in range(num_code_groups - 1)]
        )
        self.head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self):
        return self.codec_embedding


class MockTalkerBackbone(nn.Module):
    def __init__(self, text_vocab_size: int, text_hidden_size: int, codec_vocab_size: int, hidden_size: int):
        super().__init__()
        self.text_embedding = nn.Embedding(text_vocab_size, text_hidden_size)
        self.codec_embedding = nn.Embedding(codec_vocab_size, hidden_size)


class MockTalker(nn.Module):
    def __init__(self, text_hidden_size: int, hidden_size: int, num_code_groups: int = 16):
        super().__init__()
        self.model = MockTalkerBackbone(160000, text_hidden_size, 3072, hidden_size)
        self.text_projection_calls = 0
        self._proj = nn.Linear(text_hidden_size, hidden_size, bias=False)
        self.codec_head = nn.Linear(hidden_size, 3072, bias=False)
        self.code_predictor = MockCodePredictor(hidden_size, num_code_groups=num_code_groups)
        self.last_sub_hidden: torch.Tensor | None = None
        self.last_sub_codes: torch.Tensor | None = None
        self.last_inputs_embeds: torch.Tensor | None = None

    def text_projection(self, x: torch.Tensor) -> torch.Tensor:
        self.text_projection_calls += 1
        return self._proj(x)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        output_hidden_states: bool = True,
    ):
        self.last_inputs_embeds = inputs_embeds
        # Return inputs_embeds itself as hidden_states so tests can inspect exact causal alignment!
        logits = self.codec_head(inputs_embeds)
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            ignore_index=-100,
        )
        return SimpleNamespace(
            loss=loss,
            logits=logits,
            hidden_states=([inputs_embeds], None),
        )

    def forward_sub_talker_finetune(self, codec_ids: torch.Tensor, talker_hidden_states: torch.Tensor):
        self.last_sub_codes = codec_ids
        self.last_sub_hidden = talker_hidden_states
        assert codec_ids.shape[0] == talker_hidden_states.shape[0]
        assert codec_ids.shape[1] == 16
        assert talker_hidden_states.shape[1] == self.model.codec_embedding.embedding_dim
        logits = self.code_predictor.head(talker_hidden_states)
        loss = nn.functional.cross_entropy(logits, codec_ids[:, 1])
        return logits, loss


class MockSpeakerEncoder(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.proj = nn.Linear(128, hidden_size, bias=False)

    def forward(self, mels: torch.Tensor) -> torch.Tensor:
        return self.proj(mels.mean(dim=1))


class MockQwen3TTS(nn.Module):
    def __init__(self, text_hidden_size: int, hidden_size: int):
        super().__init__()
        self.talker = MockTalker(text_hidden_size, hidden_size)
        self.speaker_encoder = MockSpeakerEncoder(hidden_size)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_default_manifest_roundtrip_and_validation(tmp_path: Path):
    manifest = recipe.build_default_es_gamecast_manifest()
    recipe.validate_manifest(manifest)
    assert manifest.speaker_id_map() == {"el_narrador": 3000, "valeria": 3001, "kael": 3002}
    assert manifest.accent_policy == "neutral_latam_seseo_no_castilian_ceceo"

    out = manifest.save_json(tmp_path / "cast.json")
    loaded = recipe.CastManifest.load_json(out)
    recipe.validate_manifest(loaded)
    assert loaded.speaker_id_map() == manifest.speaker_id_map()
    assert len(loaded.lore_glossary) >= 3

    with pytest.raises(ValueError):
        recipe.assign_speaker_ids(["a"] * 73, start_id=3000, vocab_size=3072)
    with pytest.raises(ValueError):
        recipe.assign_speaker_ids(["valeria", "VALERIA"])


def test_openslr_plan_and_line_index(tmp_path: Path):
    plan = recipe.build_openslr_download_plan(["SLR71", "SLR72", "SLR73", "SLR75"])
    assert [p["id"] for p in plan] == ["SLR71", "SLR72", "SLR73", "SLR75"]

    idx = tmp_path / "line_index.csv"
    idx.write_text("utt01, Hola mundo desde Bogotá\nutt02, Qué buen día\n", encoding="utf-8")
    rows = recipe.load_openslr_line_index(idx, tmp_path / "wavs", "SLR72", max_samples=1)
    assert len(rows) == 1
    assert rows[0]["utt_id"] == "SLR72_utt01"
    assert rows[0]["language"] == "spanish"
    assert rows[0]["text"] == "Hola mundo desde Bogotá"


def test_dataset_explicit_spanish_instruct_and_multicharacter_alignment():
    cfg = make_mock_config(text_hidden_size=2048, hidden_size=1024)
    proc = MockProcessor()
    spk_map = {"el_narrador": 3000, "valeria": 3001, "kael": 3002}
    rows = [
        {
            "speaker": "el_narrador",
            "language": "spanish",
            "instruct": "Barítono épico latinoamericano neutro",
            "text": "La campana sonó en el puerto",
            "audio_codes": [[10 + t] + [q for q in range(1, 16)] for t in range(5)],
        },
        {
            "speaker": "valeria",
            "language": "spanish",
            "instruct": "Contralto sarcástica",
            "text": "Qué plan tan brillante",
            "audio_codes": [[40 + t] + [q for q in range(1, 16)] for t in range(3)],
        },
        {
            "speaker": "kael",
            "language": "auto",
            "instruct": "Voz fría",
            "text": "Tres oportunidades",
            "audio_codes": [[80 + t] + [q for q in range(1, 16)] for t in range(4)],
        },
    ]

    ds = recipe.MultiSpeakerInstructDataset(
        rows,
        processor=proc,
        config=cfg,
        speaker_id_map=spk_map,
        instruct_dropout=0.0,
        seed=7,
    )
    batch = ds.collate_fn([ds[0], ds[1], ds[2]])

    # Row 0: explicit Spanish with instruct
    i_len0 = int(batch["instruct_lengths"][0])
    assert i_len0 > 0
    assert batch["language_ids"][0] == 2054
    role_start = i_len0
    assert batch["input_ids"][0, role_start : role_start + 3, 0].tolist() == [151644, 77091, 198]
    # Codec prefill right after role_ids MUST be [think, think_bos, spanish=2054, think_eos, spk_id]
    prefill0 = batch["input_ids"][0, role_start + 3 : role_start + 8, 1].tolist()
    assert prefill0 == [2154, 2156, 2054, 2157, 3000]
    assert int(batch["spk_positions"][0]) == role_start + 7
    assert int(batch["spk_ids"][0]) == 3000
    # tts_pad aligned over prefill + spk, then tts_bos + codec_pad
    assert (batch["input_ids"][0, role_start + 3 : role_start + 8, 0] == cfg.tts_pad_token_id).all()
    assert int(batch["input_ids"][0, role_start + 8, 0]) == cfg.tts_bos_token_id
    assert int(batch["input_ids"][0, role_start + 8, 1]) == cfg.talker_config.codec_pad_id

    # Check BOS -> first audio frame -> EOS alignment
    bos0 = int(batch["bos_positions"][0])
    assert int(batch["input_ids"][0, bos0, 0]) == cfg.tts_pad_token_id
    assert int(batch["input_ids"][0, bos0, 1]) == cfg.talker_config.codec_bos_id
    assert int(batch["codec_0_labels"][0, bos0]) == -100
    assert batch["codec_0_labels"][0, bos0 + 1 : bos0 + 6].tolist() == [10, 11, 12, 13, 14]
    assert int(batch["codec_0_labels"][0, bos0 + 6]) == cfg.talker_config.codec_eos_token_id
    assert batch["audio_mask"][0, bos0 + 1 : bos0 + 6].all()
    assert not batch["audio_mask"][0, bos0]
    assert not batch["audio_mask"][0, bos0 + 6]

    # Row 1: Valeria = 3001
    assert int(batch["spk_ids"][1]) == 3001
    assert int(batch["input_ids"][1, int(batch["spk_positions"][1]), 1]) == 3001

    # Row 2: language="auto" uses [nothink, think_bos, think_eos, spk_id=3002]
    i_len2 = int(batch["instruct_lengths"][2])
    assert int(batch["language_ids"][2]) == -1
    prefill2 = batch["input_ids"][2, i_len2 + 3 : i_len2 + 7, 1].tolist()
    assert prefill2 == [2155, 2156, 2157, 3002]


def test_dataset_instruct_dropout_and_live_spk_mask():
    cfg = make_mock_config(text_hidden_size=2048, hidden_size=1024)
    proc = MockProcessor()
    spk_map = {"el_narrador": 3000}
    rows = [
        {
            "speaker": "el_narrador",
            "language": "spanish",
            "instruct": "Should be dropped",
            "text": "Hola puerto oscuro",
            "audio_codes": [[5 + t] + [0] * 15 for t in range(3)],
            "ref_audio": "dummy.wav",
        }
    ]
    ds = recipe.MultiSpeakerInstructDataset(
        rows,
        processor=proc,
        config=cfg,
        speaker_id_map=spk_map,
        instruct_dropout=1.0,
        use_live_speaker_encoder=True,
        mel_extractor=lambda _: torch.randn(1, 32, 128),
    )
    batch = ds.collate_fn([ds[0]])
    assert int(batch["instruct_lengths"][0]) == 0
    spk_pos = int(batch["spk_positions"][0])
    # Without instruct: 3 (role) + 4 (think tags) = 7
    assert spk_pos == 7
    assert not bool(batch["codec_embedding_mask"][0, spk_pos, 0])
    assert "ref_mels" in batch and batch["ref_mels"].shape == (1, 32, 128)


@pytest.mark.parametrize("hidden_size", [1024, 2048])
def test_training_loss_text_projection_and_causal_subtalker_alignment(hidden_size: int):
    torch.manual_seed(0)
    cfg = make_mock_config(text_hidden_size=2048, hidden_size=hidden_size)
    model = MockQwen3TTS(text_hidden_size=2048, hidden_size=hidden_size)
    proc = MockProcessor()
    spk_map = {"el_narrador": 3000, "valeria": 3001}
    rows = [
        {
            "speaker": "el_narrador",
            "language": "spanish",
            "instruct": "Narrador épico neutro",
            "text": "La niebla cubría el puerto",
            "audio_codes": [[100 + t] + [1 + q for q in range(15)] for t in range(4)],
        },
        {
            "speaker": "valeria",
            "language": "spanish",
            "instruct": "Sarcasmo ágil",
            "text": "Vamos ya",
            "audio_codes": [[200 + t] + [2 + q for q in range(15)] for t in range(3)],
        },
    ]
    ds = recipe.MultiSpeakerInstructDataset(
        rows, processor=proc, config=cfg, speaker_id_map=spk_map, instruct_dropout=0.0
    )
    batch = ds.collate_fn([ds[0], ds[1]])

    out = recipe.compute_training_loss(model, batch, sub_talker_weight=0.3)
    assert model.talker.text_projection_calls == 1
    assert model.talker.last_inputs_embeds.shape[-1] == hidden_size
    assert torch.isfinite(out["loss"])

    # Verify causal alignment: hidden passed for frame 0 == input_embed at bos_pos!
    bos0 = int(batch["bos_positions"][0])
    assert model.talker.last_sub_codes.shape == (7, 16)
    assert int(model.talker.last_sub_codes[0, 0]) == 100
    torch.testing.assert_close(
        model.talker.last_sub_hidden[0],
        model.talker.last_inputs_embeds[0, bos0],
    )

    # Also test 1.7B -> 0.6B KL distillation loss branch
    teacher_logits = torch.randn(
        batch["input_ids"].shape[0], batch["input_ids"].shape[1] - 1, 3072
    )
    out_distill = recipe.compute_training_loss(
        model,
        batch,
        teacher_codec0_logits=teacher_logits,
        distill_alpha=0.5,
        distill_temp=2.0,
    )
    assert torch.isfinite(out_distill["distill_loss"])
    assert float(out_distill["distill_loss"]) > 0.0


def test_initialize_speaker_embeddings_and_custom_voice_export(tmp_path: Path):
    torch.manual_seed(123)
    model = MockQwen3TTS(text_hidden_size=2048, hidden_size=1024)
    manifest = recipe.build_default_es_gamecast_manifest()
    spk_map = manifest.speaker_id_map()

    mels = {
        "el_narrador": [torch.randn(1, 20, 128), torch.randn(1, 24, 128)],
        "valeria": [torch.randn(1, 18, 128)],
        "kael": [torch.randn(1, 22, 128)],
    }
    mean_embs = recipe.initialize_speaker_embeddings(model, mels, spk_map)
    for name, spk_id in spk_map.items():
        torch.testing.assert_close(
            model.talker.model.codec_embedding.weight[spk_id].cpu(),
            mean_embs[name],
        )

    # Stage a fake source model directory with config.json + tokenizer_config.json
    src_dir = tmp_path / "src_model"
    src_dir.mkdir()
    base_cfg = {
        "tts_model_type": "base",
        "talker_config": {
            "hidden_size": 1024,
            "text_hidden_size": 2048,
            "vocab_size": 3072,
            "codec_language_id": {"spanish": 2054},
            "spk_id": {},
            "spk_is_dialect": {},
        },
    }
    (src_dir / "config.json").write_text(json.dumps(base_cfg), encoding="utf-8")
    (src_dir / "generation_config.json").write_text(json.dumps({"do_sample": True}), encoding="utf-8")

    out_dir = tmp_path / "exported_custom_voice"
    summary = recipe.export_custom_voice_checkpoint(
        model=model,
        src_model_dir=src_dir,
        output_dir=out_dir,
        manifest=manifest,
        mean_speaker_embeddings=mean_embs,
    )

    assert summary["dropped_speaker_encoder_keys"] > 0
    exported_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert exported_cfg["tts_model_type"] == "custom_voice"
    assert exported_cfg["talker_config"]["spk_id"] == spk_map
    assert exported_cfg["talker_config"]["spk_is_dialect"] == {
        "el_narrador": False,
        "valeria": False,
        "kael": False,
    }
    assert exported_cfg["eos_cast_metadata"]["language"] == "spanish"
    assert exported_cfg["eos_cast_metadata"]["language_id"] == 2054
    assert (out_dir / "generation_config.json").exists()

    sd = load_file(str(out_dir / "model.safetensors"))
    assert not any(k.startswith("speaker_encoder") for k in sd.keys())
    for name, spk_id in spk_map.items():
        torch.testing.assert_close(
            sd["talker.model.codec_embedding.weight"][spk_id],
            mean_embs[name],
        )


def test_quality_gate_helpers():
    assert recipe.compute_wer_es("¡Hola, bahía de Ceniza!", "hola bahía de ceniza") == 0.0
    assert recipe.compute_wer_es("uno dos tres cuatro", "uno dos tres cinco") == pytest.approx(0.25)

    sr = 24000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    clean_wav = 0.2 * np.sin(2.0 * np.pi * 220.0 * t)
    emb = np.array([1.0, 0.2, -0.3], dtype=np.float32)

    ok = recipe.evaluate_take_qc(
        ref_text="La niebla cubría el puerto.",
        hyp_text="la niebla cubría el puerto",
        wav=clean_wav,
        sr=sr,
        spk_emb=emb,
        centroid_emb=emb,
    )
    assert ok["passed"] is True
    assert ok["wer_es"] == 0.0
    assert ok["speaker_cosine"] == pytest.approx(1.0)

    bad_clip = recipe.evaluate_take_qc(
        ref_text="La niebla cubría el puerto.",
        hyp_text="algo completamente distinto",
        wav=np.ones(sr, dtype=np.float32),
        sr=sr,
        spk_emb=emb,
        centroid_emb=-emb,
    )
    assert bad_clip["passed"] is False
    assert any("clipped" in r for r in bad_clip["reasons"])
    assert any("high_wer" in r for r in bad_clip["reasons"])
    assert any("low_spk_cosine" in r for r in bad_clip["reasons"])
