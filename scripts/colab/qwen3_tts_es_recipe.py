# coding=utf-8
"""Reusable Spanish Game-Cast Fine-Tuning & Distillation Recipe for Qwen3-TTS 12Hz.

Fixes all three upstream `finetuning/sft_12hz.py` + `finetuning/dataset.py` bugs:
  1. Applies `model.talker.text_projection(model.talker.model.text_embedding(input_text_ids))`
     so both 0.6B (text_hidden=2048 -> hidden=1024) and 1.7B (2048 -> 2048) match inference.
  2. Uses explicit `codec_think_id + codec_think_bos_id + language_id (spanish=2054) +
     codec_think_eos_id` AND prepends `<|im_start|>user\\n{instruct}<|im_end|>\\n` with
     configurable `instruct_dropout` (default 0.2), aligned exactly to
     `Qwen3TTSForConditionalGeneration.generate(..., non_streaming_mode=True)`.
  3. Supports N distinct game characters mapped to reserved codec IDs `3000..3000+N-1`,
     initializing each character's row in `talker.model.codec_embedding.weight` from its
     mean `speaker_encoder(ref_mel)` embedding, injecting per-sample speaker embeddings at
     `batch["spk_pos"]` (never hardcoded index 6), supporting LoRA or full BF16 SFT and
     1.7B -> 0.6B teacher-curated distillation, and exporting clean Eos-compatible
     CustomVoice checkpoints (`config.json` + `model.safetensors`, dropping `speaker_encoder`).

Also fixes the subtle causal alignment in `forward_sub_talker_finetune`: pairs
`hidden_states[audio_mask[:, 1:]]` with `codec_ids[audio_mask]` so the Talker hidden
state predicting `codec_0[t]` is fed to the CodePredictor predicting `codec_1..15[t]`.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

# Verified Qwen3-TTS 12Hz special token IDs (identical across 0.6B-Base and 1.7B-VoiceDesign)
DEFAULT_SPANISH_LANG_ID = 2054
DEFAULT_RESERVED_SPK_ID_START = 3000
DEFAULT_TALKER_VOCAB_SIZE = 3072
DEFAULT_SAMPLE_RATE = 24000

LORA_TARGET_MODULES: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

# Neutral Latin American Spanish OpenSLR anchor corpora (optional pronunciation grounding)
OPENSLR_LATAM_ES_ANCHORS: Dict[str, Dict[str, Any]] = {
    "SLR71": {
        "name": "Crowdsourced high-quality Chilean Spanish speech data set",
        "region": "Chile (LatAm seseo)",
        "url": "https://www.openslr.org/71/",
        "license": "CC-BY-SA-4.0",
        "notes": "Clean studio/mobile utterances; filter fast colloquial turns.",
    },
    "SLR72": {
        "name": "Crowdsourced high-quality Colombian Spanish speech data set",
        "region": "Colombia (LatAm neutral-leaning seseo)",
        "url": "https://www.openslr.org/72/",
        "license": "CC-BY-SA-4.0",
        "notes": "Primary recommended LatAm neutral anchor for clarity and pacing.",
    },
    "SLR73": {
        "name": "Crowdsourced high-quality Peruvian Spanish speech data set",
        "region": "Peru (LatAm neutral-leaning seseo)",
        "url": "https://www.openslr.org/73/",
        "license": "CC-BY-SA-4.0",
        "notes": "Strong consonant clarity and low ceceo risk.",
    },
    "SLR75": {
        "name": "Crowdsourced high-quality Venezuelan Spanish speech data set",
        "region": "Venezuela (LatAm seseo)",
        "url": "https://www.openslr.org/75/",
        "license": "CC-BY-SA-4.0",
        "notes": "Good expressive prosody anchor; filter aspirated /s/ if aiming strict neutral.",
    },
}


# ---------------------------------------------------------------------------
# Neutral Latin American Spanish Cast Manifest Schema
# ---------------------------------------------------------------------------


@dataclass
class RegisterSpec:
    name: str
    instruct: str
    example_lines: List[str] = field(default_factory=list)


@dataclass
class CharacterSpec:
    name: str
    display_name: str
    role: str
    spk_id: int
    base_voice_instruct: str
    registers: List[RegisterSpec] = field(default_factory=list)
    ref_audio: Optional[str] = None
    ref_text: Optional[str] = None


@dataclass
class LoreTerm:
    term: str
    phonetic_hint: str
    notes: str = ""


@dataclass
class CastManifest:
    project_name: str
    language: str = "spanish"
    accent_policy: str = "neutral_latam_seseo_no_castilian_ceceo"
    sample_rate: int = DEFAULT_SAMPLE_RATE
    characters: List[CharacterSpec] = field(default_factory=list)
    lore_glossary: List[LoreTerm] = field(default_factory=list)
    openslr_anchors: List[str] = field(default_factory=lambda: ["SLR72", "SLR73"])
    metadata: Dict[str, Any] = field(default_factory=dict)

    def speaker_id_map(self) -> Dict[str, int]:
        return {c.name.lower(): int(c.spk_id) for c in self.characters}

    def character_by_name(self, name: str) -> CharacterSpec:
        key = name.lower()
        for c in self.characters:
            if c.name.lower() == key:
                return c
        raise KeyError(f"Unknown character {name!r}; available={sorted(self.speaker_id_map())}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        return p

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CastManifest":
        chars = [
            CharacterSpec(
                name=c["name"],
                display_name=c.get("display_name", c["name"]),
                role=c.get("role", "character"),
                spk_id=int(c["spk_id"]),
                base_voice_instruct=c["base_voice_instruct"],
                registers=[RegisterSpec(**r) for r in c.get("registers", [])],
                ref_audio=c.get("ref_audio"),
                ref_text=c.get("ref_text"),
            )
            for c in data.get("characters", [])
        ]
        lore = [LoreTerm(**t) for t in data.get("lore_glossary", [])]
        return cls(
            project_name=data["project_name"],
            language=data.get("language", "spanish"),
            accent_policy=data.get("accent_policy", "neutral_latam_seseo_no_castilian_ceceo"),
            sample_rate=int(data.get("sample_rate", DEFAULT_SAMPLE_RATE)),
            characters=chars,
            lore_glossary=lore,
            openslr_anchors=list(data.get("openslr_anchors", ["SLR72", "SLR73"])),
            metadata=dict(data.get("metadata", {})),
        )

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "CastManifest":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def assign_speaker_ids(
    names: Sequence[str],
    start_id: int = DEFAULT_RESERVED_SPK_ID_START,
    vocab_size: int = DEFAULT_TALKER_VOCAB_SIZE,
) -> Dict[str, int]:
    """Map N unique character names to contiguous reserved codec IDs [start_id, start_id + N)."""
    seen: List[str] = []
    for raw in names:
        key = raw.strip().lower()
        if not key:
            raise ValueError("Character name must be non-empty")
        if key in seen:
            raise ValueError(f"Duplicate character name: {key!r}")
        seen.append(key)
    max_slots = vocab_size - start_id
    if len(seen) > max_slots:
        raise ValueError(
            f"Too many speakers ({len(seen)}) for reserved range [{start_id}, {vocab_size})"
        )
    return {name: start_id + idx for idx, name in enumerate(seen)}


def validate_manifest(
    manifest: CastManifest,
    vocab_size: int = DEFAULT_TALKER_VOCAB_SIZE,
    start_id: int = DEFAULT_RESERVED_SPK_ID_START,
) -> None:
    if manifest.language.lower() != "spanish":
        raise ValueError(f"Expected Spanish cast manifest, got language={manifest.language!r}")
    if not manifest.characters:
        raise ValueError("Manifest must declare at least one character")
    seen_names: set[str] = set()
    seen_ids: set[int] = set()
    for char in manifest.characters:
        cname = char.name.strip().lower()
        if not cname or cname in seen_names:
            raise ValueError(f"Invalid or duplicate character name: {char.name!r}")
        if not (start_id <= char.spk_id < vocab_size):
            raise ValueError(
                f"Character {char.name!r} spk_id={char.spk_id} outside reserved range "
                f"[{start_id}, {vocab_size})"
            )
        if char.spk_id in seen_ids:
            raise ValueError(f"Duplicate spk_id={char.spk_id} on character {char.name!r}")
        seen_names.add(cname)
        seen_ids.add(char.spk_id)
    for anchor in manifest.openslr_anchors:
        if anchor not in OPENSLR_LATAM_ES_ANCHORS:
            raise ValueError(
                f"Unknown OpenSLR anchor {anchor!r}; expected one of {sorted(OPENSLR_LATAM_ES_ANCHORS)}"
            )


def build_default_es_gamecast_manifest(project_name: str = "bahia_de_ceniza_es") -> CastManifest:
    """Default 3-character Neutral Latin American Spanish game-cast bible."""
    ids = assign_speaker_ids(["el_narrador", "valeria", "kael"])
    manifest = CastManifest(
        project_name=project_name,
        language="spanish",
        accent_policy="neutral_latam_seseo_no_castilian_ceceo",
        characters=[
            CharacterSpec(
                name="el_narrador",
                display_name="El Narrador",
                role="narrator",
                spk_id=ids["el_narrador"],
                base_voice_instruct=(
                    "Voz masculina madura de barítono cálido y cinematográfico en español "
                    "latinoamericano neutro (seseo natural, sin ceceo castellano)."
                ),
                registers=[
                    RegisterSpec(
                        name="apertura_epica",
                        instruct=(
                            "Voz masculina madura de barítono cálido y cinematográfico, ritmo "
                            "pausado y majestuoso, español latinoamericano neutro (sin ceceo castellano)."
                        ),
                        example_lines=[
                            "Antes de que el último faro se apagara sobre la bahía de Ceniza, "
                            "las campanas volvieron a sonar."
                        ],
                    ),
                    RegisterSpec(
                        name="susurro_tenso",
                        instruct=(
                            "Voz masculina grave y contenida, casi un susurro tenso de suspenso, "
                            "español latinoamericano neutro (sin ceceo castellano)."
                        ),
                        example_lines=[
                            "No enciendas la linterna. Las sombras del muelle te están esperando."
                        ],
                    ),
                    RegisterSpec(
                        name="batalla_dramatica",
                        instruct=(
                            "Voz masculina épica y enérgica de batalla climática, proyección firme, "
                            "español latinoamericano neutro (sin ceceo castellano)."
                        ),
                        example_lines=[
                            "¡Las murallas ceden bajo el fuego de los colosos! ¡No habrá retirada!"
                        ],
                    ),
                ],
            ),
            CharacterSpec(
                name="valeria",
                display_name="Valeria",
                role="protagonist",
                spk_id=ids["valeria"],
                base_voice_instruct=(
                    "Voz femenina joven adulta de contralto ágil y expresiva en español "
                    "latinoamericano neutro (seseo natural, sin ceceo castellano)."
                ),
                registers=[
                    RegisterSpec(
                        name="sarcasmo",
                        instruct=(
                            "Voz femenina joven adulta, tono sarcástico, ágil y burlón, "
                            "español latinoamericano neutro (sin ceceo castellano)."
                        ),
                        example_lines=[
                            "Qué plan tan brillante: entramos por la puerta principal y improvisamos."
                        ],
                    ),
                    RegisterSpec(
                        name="combate_urgencia",
                        instruct=(
                            "Voz femenina joven adulta urgente, firme y decidida en combate, "
                            "español latinoamericano neutro (sin ceceo castellano)."
                        ),
                        example_lines=[
                            "¡Cúbrete detrás de los arcos! ¡Corre sin mirar atrás!"
                        ],
                    ),
                    RegisterSpec(
                        name="reflexion_suave",
                        instruct=(
                            "Voz femenina joven adulta suave, sincera y melancólica, "
                            "español latinoamericano neutro (sin ceceo castellano)."
                        ),
                        example_lines=[
                            "Hay heridas que el tiempo no cierra... solo nos enseña a caminar con ellas."
                        ],
                    ),
                ],
            ),
            CharacterSpec(
                name="kael",
                display_name="Kael",
                role="antagonist",
                spk_id=ids["kael"],
                base_voice_instruct=(
                    "Voz masculina fría, elegante y calculadora de antagonista en español "
                    "latinoamericano neutro (seseo natural, sin ceceo castellano)."
                ),
                registers=[
                    RegisterSpec(
                        name="amenaza_fria",
                        instruct=(
                            "Voz masculina fría, serena y peligrosa, ritmo lento e implacable, "
                            "español latinoamericano neutro (sin ceceo castellano)."
                        ),
                        example_lines=[
                            "Te di tres oportunidades para entregar la llave y marcharte con vida."
                        ],
                    ),
                    RegisterSpec(
                        name="furia",
                        instruct=(
                            "Voz masculina grave estallando en furia contenida y autoridad feroz, "
                            "español latinoamericano neutro (sin ceceo castellano)."
                        ),
                        example_lines=[
                            "¡Basta de juegos! ¡Voy a derribar esta fortaleza piedra por piedra!"
                        ],
                    ),
                ],
            ),
        ],
        lore_glossary=[
            LoreTerm("Bahía de Ceniza", "ba-HÍ-a de se-NI-sa", "Soft /s/ on 'Ceniza', never /θ/."),
            LoreTerm("Kael", "ka-EL", "Two distinct vowels, crisp initial /k/."),
            LoreTerm("Valeria", "ba-LE-ria", "Neutral bilabial/labiodental, stress on 'le'."),
            LoreTerm("Aurelia", "au-RE-lia", "Diphthong 'au', stress on 're'."),
        ],
        openslr_anchors=["SLR72", "SLR73", "SLR71", "SLR75"],
    )
    validate_manifest(manifest)
    return manifest


def build_openslr_download_plan(
    anchors: Sequence[str] = ("SLR72", "SLR73"),
    target_dir: str = "/content/openslr_es",
) -> List[Dict[str, Any]]:
    """Return structured metadata + shell URLs for optional LatAm Spanish anchor datasets."""
    plan: List[Dict[str, Any]] = []
    for code in anchors:
        if code not in OPENSLR_LATAM_ES_ANCHORS:
            raise ValueError(f"Unsupported OpenSLR anchor: {code!r}")
        info = OPENSLR_LATAM_ES_ANCHORS[code]
        plan.append(
            {
                "id": code,
                "name": info["name"],
                "region": info["region"],
                "url": info["url"],
                "license": info["license"],
                "dest": os.path.join(target_dir, code),
                "notes": info["notes"],
            }
        )
    return plan


def load_openslr_line_index(
    index_path: Union[str, Path],
    audio_root: Union[str, Path],
    anchor_id: str,
    max_samples: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Parse an OpenSLR `line_index.csv` (utt_id, transcript) into utterance records."""
    records: List[Dict[str, Any]] = []
    root = Path(audio_root)
    with open(index_path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            parts = raw.split(",", 1)
            if len(parts) != 2:
                continue
            utt_id, transcript = parts[0].strip(), parts[1].strip()
            if not utt_id or not transcript:
                continue
            wav_path = root / f"{utt_id}.wav"
            records.append(
                {
                    "utt_id": f"{anchor_id}_{utt_id}",
                    "speaker": f"anchor_{anchor_id.lower()}",
                    "register": "neutral_anchor",
                    "language": "spanish",
                    "instruct": (
                        "Habla natural y clara en español latinoamericano neutro "
                        "(seseo natural, sin ceceo castellano)."
                    ),
                    "text": transcript,
                    "audio": str(wav_path),
                    "source": f"openslr:{anchor_id}",
                }
            )
            if max_samples is not None and len(records) >= max_samples:
                break
    return records


# ---------------------------------------------------------------------------
# Prompt Builders (aligned to Qwen3TTSModel._build_*_text)
# ---------------------------------------------------------------------------


def build_assistant_text(text: str) -> str:
    return f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"


def build_instruct_text(instruct: str) -> str:
    return f"<|im_start|>user\n{instruct}<|im_end|>\n"


# ---------------------------------------------------------------------------
# Fixed Multi-Speaker + Instruct + Explicit Language Dataset
# ---------------------------------------------------------------------------


class MultiSpeakerInstructDataset(Dataset):
    """Dataset fixing upstream `TTSDataset` bugs for multi-character Spanish SFT.

    Exact per-sample layout (matches `Qwen3TTSForConditionalGeneration.generate`
    with `non_streaming_mode=True`):

      [instruct_ids (I, text only)]
      [role_ids = <|im_start|>assistant\\n (3, text only)]
      [codec_prefill_tags (P): think, think_bos, lang_id, think_eos  |  tts_pad * P]
      [spk_id (1, reserved 3000+i OR injected speaker_encoder emb)  |  tts_pad]
      [codec_pad (1)                                                |  tts_bos]
      [codec_pad * B                                                |  body_ids (B)]
      [codec_pad (1)                                                |  tts_eos]
      [codec_bos (1)                                                |  tts_pad]
      [audio_codes[0..C-1] (C)                                      |  tts_pad * C]
      [codec_eos (1)                                                |  tts_pad]
    """

    def __init__(
        self,
        data_list: Sequence[Dict[str, Any]],
        processor: Any,
        config: Any,
        speaker_id_map: Dict[str, int],
        default_language: str = "spanish",
        instruct_dropout: float = 0.2,
        seed: int = 42,
        use_live_speaker_encoder: bool = False,
        mel_extractor: Optional[Callable[[str], torch.Tensor]] = None,
    ) -> None:
        self.data_list = list(data_list)
        self.processor = processor
        self.config = config
        self.speaker_id_map = {k.lower(): int(v) for k, v in speaker_id_map.items()}
        self.default_language = default_language.lower()
        self.instruct_dropout = float(instruct_dropout)
        self.rng = random.Random(seed)
        self.use_live_speaker_encoder = bool(use_live_speaker_encoder)
        self.mel_extractor = mel_extractor

        if not (0.0 <= self.instruct_dropout <= 1.0):
            raise ValueError(f"instruct_dropout must be in [0, 1], got {self.instruct_dropout}")

    def __len__(self) -> int:
        return len(self.data_list)

    def _tokenize(self, text: str) -> torch.Tensor:
        out = self.processor(text=text, return_tensors="pt", padding=True)
        ids = out["input_ids"]
        if ids.dim() == 2:
            ids = ids[0]
        return ids.to(torch.long)

    def _resolve_language_id(self, language: Optional[str]) -> Optional[int]:
        lang = (language or self.default_language).strip().lower()
        if lang == "auto":
            return None
        lang_map = self.config.talker_config.codec_language_id
        if lang not in lang_map:
            raise ValueError(f"Unsupported language {lang!r}; available={sorted(lang_map)}")
        return int(lang_map[lang])

    def _resolve_speaker_id(self, item: Dict[str, Any]) -> int:
        if "spk_id" in item and item["spk_id"] is not None:
            return int(item["spk_id"])
        spk_name = str(item.get("speaker", "")).strip().lower()
        if spk_name not in self.speaker_id_map:
            raise KeyError(
                f"Speaker {spk_name!r} not in speaker_id_map={sorted(self.speaker_id_map)}"
            )
        return self.speaker_id_map[spk_name]

    def _default_extract_mel(self, audio_path: str) -> torch.Tensor:
        import librosa
        from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram

        wav, sr = librosa.load(audio_path, sr=DEFAULT_SAMPLE_RATE, mono=True)
        wav = np.asarray(wav, dtype=np.float32)
        mels = mel_spectrogram(
            torch.from_numpy(wav).unsqueeze(0),
            n_fft=1024,
            num_mels=128,
            sampling_rate=DEFAULT_SAMPLE_RATE,
            hop_size=256,
            win_size=1024,
            fmin=0,
            fmax=12000,
        ).transpose(1, 2)
        return mels

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.data_list[idx]
        text_full = self._tokenize(build_assistant_text(item["text"]))
        if text_full.shape[0] < 9:
            raise ValueError(
                f"Tokenized assistant prompt too short ({text_full.shape[0]}) for text={item['text']!r}"
            )
        # Strip trailing `<|im_end|>\n<|im_start|>assistant\n` (5 tokens), matching upstream
        role_ids = text_full[:3]
        body_ids = text_full[3:-5]

        raw_instruct = item.get("instruct") or ""
        keep_instruct = bool(raw_instruct.strip()) and (self.rng.random() >= self.instruct_dropout)
        if keep_instruct:
            instruct_ids = self._tokenize(build_instruct_text(raw_instruct.strip()))
        else:
            instruct_ids = torch.empty(0, dtype=torch.long)

        language_id = self._resolve_language_id(item.get("language"))
        spk_id = self._resolve_speaker_id(item)

        audio_codes = torch.as_tensor(item["audio_codes"], dtype=torch.long)
        if audio_codes.dim() != 2 or audio_codes.shape[1] != self.config.talker_config.num_code_groups:
            raise ValueError(
                f"Expected audio_codes shape [T, {self.config.talker_config.num_code_groups}], "
                f"got {tuple(audio_codes.shape)}"
            )

        ref_mel = None
        if self.use_live_speaker_encoder and item.get("ref_audio"):
            extractor = self.mel_extractor or self._default_extract_mel
            ref_mel = extractor(item["ref_audio"])

        return {
            "instruct_ids": instruct_ids,
            "role_ids": role_ids,
            "body_ids": body_ids,
            "language_id": language_id,
            "spk_id": spk_id,
            "audio_codes": audio_codes,
            "ref_mel": ref_mel,
            "speaker": str(item.get("speaker", "")),
        }

    def collate_fn(self, batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        tc = self.config.talker_config
        num_q = int(tc.num_code_groups)

        seq_lens: List[int] = []
        for s in batch:
            i_len = int(s["instruct_ids"].shape[0])
            p_len = 4 if s["language_id"] is not None else 3
            b_len = int(s["body_ids"].shape[0])
            c_len = int(s["audio_codes"].shape[0])
            # I + 3(role) + P + 1(spk) + 1(tts_bos/codec_pad) + B + 1(tts_eos) + 1(codec_bos) + C + 1(codec_eos)
            seq_lens.append(i_len + 3 + p_len + 1 + 1 + b_len + 1 + 1 + c_len + 1)

        bsz = len(batch)
        max_len = max(seq_lens)

        input_ids = torch.zeros((bsz, max_len, 2), dtype=torch.long)
        codec_ids = torch.zeros((bsz, max_len, num_q), dtype=torch.long)
        text_embedding_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
        codec_embedding_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
        audio_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        codec_0_labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        spk_positions = torch.zeros((bsz,), dtype=torch.long)
        spk_ids = torch.zeros((bsz,), dtype=torch.long)
        language_ids = torch.full((bsz,), -1, dtype=torch.long)
        instruct_lengths = torch.zeros((bsz,), dtype=torch.long)
        bos_positions = torch.zeros((bsz,), dtype=torch.long)

        for row, s in enumerate(batch):
            ins = s["instruct_ids"]
            role = s["role_ids"]
            body = s["body_ids"]
            lang_id = s["language_id"]
            spk_id = int(s["spk_id"])
            ac = s["audio_codes"]

            i_len = int(ins.shape[0])
            b_len = int(body.shape[0])
            c_len = int(ac.shape[0])

            if lang_id is not None:
                prefill_tags = [
                    int(tc.codec_think_id),
                    int(tc.codec_think_bos_id),
                    int(lang_id),
                    int(tc.codec_think_eos_id),
                ]
                language_ids[row] = int(lang_id)
            else:
                prefill_tags = [
                    int(tc.codec_nothink_id),
                    int(tc.codec_think_bos_id),
                    int(tc.codec_think_eos_id),
                ]
            p_len = len(prefill_tags)

            pos = 0
            # 1) Optional instruct prefix (text channel only)
            if i_len > 0:
                input_ids[row, pos : pos + i_len, 0] = ins
                text_embedding_mask[row, pos : pos + i_len] = True
                pos += i_len
            instruct_lengths[row] = i_len

            # 2) Assistant role prefix `<|im_start|>assistant\n` (text channel only)
            input_ids[row, pos : pos + 3, 0] = role
            text_embedding_mask[row, pos : pos + 3] = True
            pos += 3

            # 3) Codec language think/nothink tags + tts_pad
            input_ids[row, pos : pos + p_len, 0] = int(self.config.tts_pad_token_id)
            input_ids[row, pos : pos + p_len, 1] = torch.tensor(prefill_tags, dtype=torch.long)
            text_embedding_mask[row, pos : pos + p_len] = True
            codec_embedding_mask[row, pos : pos + p_len] = True
            pos += p_len

            # 4) Speaker slot (reserved spk_id 3000+i OR live speaker_encoder embedding)
            spk_pos = pos
            spk_positions[row] = spk_pos
            spk_ids[row] = spk_id
            input_ids[row, spk_pos, 0] = int(self.config.tts_pad_token_id)
            input_ids[row, spk_pos, 1] = spk_id
            text_embedding_mask[row, spk_pos] = True
            # If injecting live speaker_encoder embedding, suppress table lookup at spk_pos
            codec_embedding_mask[row, spk_pos] = not self.use_live_speaker_encoder
            pos += 1

            # 5) tts_bos + codec_pad
            input_ids[row, pos, 0] = int(self.config.tts_bos_token_id)
            input_ids[row, pos, 1] = int(tc.codec_pad_id)
            text_embedding_mask[row, pos] = True
            codec_embedding_mask[row, pos] = True
            pos += 1

            # 6) Text body + codec_pad
            if b_len > 0:
                input_ids[row, pos : pos + b_len, 0] = body
                input_ids[row, pos : pos + b_len, 1] = int(tc.codec_pad_id)
                text_embedding_mask[row, pos : pos + b_len] = True
                codec_embedding_mask[row, pos : pos + b_len] = True
                pos += b_len

            # 7) tts_eos + codec_pad
            input_ids[row, pos, 0] = int(self.config.tts_eos_token_id)
            input_ids[row, pos, 1] = int(tc.codec_pad_id)
            text_embedding_mask[row, pos] = True
            codec_embedding_mask[row, pos] = True
            pos += 1

            # 8) tts_pad + codec_bos (predicts audio_codes[0, 0] after shift!)
            bos_pos = pos
            bos_positions[row] = bos_pos
            input_ids[row, bos_pos, 0] = int(self.config.tts_pad_token_id)
            input_ids[row, bos_pos, 1] = int(tc.codec_bos_id)
            text_embedding_mask[row, bos_pos] = True
            codec_embedding_mask[row, bos_pos] = True
            pos += 1

            # 9) Audio codec frames [0..C-1]
            input_ids[row, pos : pos + c_len, 0] = int(self.config.tts_pad_token_id)
            input_ids[row, pos : pos + c_len, 1] = ac[:, 0]
            text_embedding_mask[row, pos : pos + c_len] = True
            codec_embedding_mask[row, pos : pos + c_len] = True
            audio_mask[row, pos : pos + c_len] = True
            codec_ids[row, pos : pos + c_len, :] = ac
            codec_0_labels[row, pos : pos + c_len] = ac[:, 0]
            pos += c_len

            # 10) Stop token codec_eos + tts_pad
            input_ids[row, pos, 0] = int(self.config.tts_pad_token_id)
            input_ids[row, pos, 1] = int(tc.codec_eos_token_id)
            text_embedding_mask[row, pos] = True
            codec_embedding_mask[row, pos] = True
            codec_0_labels[row, pos] = int(tc.codec_eos_token_id)
            pos += 1

            attention_mask[row, :pos] = 1

        out: Dict[str, Any] = {
            "input_ids": input_ids,
            "codec_ids": codec_ids,
            "text_embedding_mask": text_embedding_mask.unsqueeze(-1),
            "codec_embedding_mask": codec_embedding_mask.unsqueeze(-1),
            "audio_mask": audio_mask,
            "codec_mask": audio_mask,  # backward-compatible alias
            "attention_mask": attention_mask,
            "codec_0_labels": codec_0_labels,
            "spk_positions": spk_positions,
            "spk_ids": spk_ids,
            "language_ids": language_ids,
            "instruct_lengths": instruct_lengths,
            "bos_positions": bos_positions,
        }

        if any(s["ref_mel"] is not None for s in batch):
            ref_mels = [s["ref_mel"] for s in batch]
            if all(m is not None for m in ref_mels):
                max_t = max(m.shape[1] for m in ref_mels)
                padded = []
                for m in ref_mels:
                    if m.shape[1] < max_t:
                        m = F.pad(m, (0, 0, 0, max_t - m.shape[1]))
                    padded.append(m)
                out["ref_mels"] = torch.cat(padded, dim=0)
        return out


# ---------------------------------------------------------------------------
# Fixed Training Step (text_projection + multi-speaker + LoRA/SFT + distill)
# ---------------------------------------------------------------------------


@torch.no_grad()
def initialize_speaker_embeddings(
    model: nn.Module,
    speaker_ref_mels: Dict[str, Sequence[torch.Tensor]],
    speaker_id_map: Dict[str, int],
) -> Dict[str, torch.Tensor]:
    """Initialize each character's row in `codec_embedding.weight[spk_id]` with its mean x-vector."""
    if getattr(model, "speaker_encoder", None) is None:
        raise ValueError("Model has no speaker_encoder; compute embeddings using a Base model first.")

    weight = model.talker.model.codec_embedding.weight
    device = weight.device
    dtype = weight.dtype
    mean_embeddings: Dict[str, torch.Tensor] = {}

    for raw_name, mels in speaker_ref_mels.items():
        name = raw_name.lower()
        if name not in speaker_id_map:
            raise KeyError(f"Speaker {name!r} missing from speaker_id_map")
        if not mels:
            raise ValueError(f"No reference mels provided for speaker {name!r}")
        embs = []
        for mel in mels:
            mel_t = mel.to(device=device, dtype=dtype)
            if mel_t.dim() == 2:
                mel_t = mel_t.unsqueeze(0)
            embs.append(model.speaker_encoder(mel_t)[0].detach().float())
        mean_emb = torch.stack(embs, dim=0).mean(dim=0)
        spk_id = int(speaker_id_map[name])
        weight[spk_id].copy_(mean_emb.to(device=device, dtype=dtype))
        mean_embeddings[name] = mean_emb.cpu()

    return mean_embeddings


def build_talker_input_embeddings(
    model: nn.Module,
    batch: Dict[str, Any],
    use_live_speaker_encoder: bool = False,
) -> torch.Tensor:
    """Build Talker input embeddings with Bug #1 fixed (`text_projection` always applied!)."""
    input_ids = batch["input_ids"]
    codec_ids = batch["codec_ids"]
    text_mask = batch["text_embedding_mask"]
    codec_mask = batch["codec_embedding_mask"]
    audio_mask = batch["audio_mask"]

    input_text_ids = input_ids[:, :, 0]
    input_codec_ids = input_ids[:, :, 1]

    # FIX #1: Always project text embeddings through `talker.text_projection`!
    # 0.6B: text_hidden=2048 -> hidden=1024; 1.7B: text_hidden=2048 -> hidden=2048.
    raw_text_emb = model.talker.model.text_embedding(input_text_ids)
    proj_text_emb = model.talker.text_projection(raw_text_emb)
    input_text_embedding = proj_text_emb * text_mask.to(proj_text_emb.dtype)

    input_codec_embedding = (
        model.talker.model.codec_embedding(input_codec_ids) * codec_mask.to(proj_text_emb.dtype)
    )

    # FIX #3: Inject per-sample speaker embedding at `batch["spk_positions"]` (NOT hardcoded 6!)
    if use_live_speaker_encoder and "ref_mels" in batch and batch["ref_mels"] is not None:
        spk_embs = model.speaker_encoder(
            batch["ref_mels"].to(device=proj_text_emb.device, dtype=proj_text_emb.dtype)
        ).detach()
        spk_positions = batch["spk_positions"]
        batch_indices = torch.arange(input_ids.shape[0], device=proj_text_emb.device)
        input_codec_embedding[batch_indices, spk_positions, :] = spk_embs

    input_embeddings = input_text_embedding + input_codec_embedding

    num_q = codec_ids.shape[2]
    audio_mask_f = audio_mask.unsqueeze(-1).to(input_embeddings.dtype)
    cp_embeds = model.talker.code_predictor.get_input_embeddings()
    for q in range(1, num_q):
        q_emb = cp_embeds[q - 1](codec_ids[:, :, q]) * audio_mask_f
        input_embeddings = input_embeddings + q_emb

    return input_embeddings


def compute_training_loss(
    model: nn.Module,
    batch: Dict[str, Any],
    sub_talker_weight: float = 0.3,
    use_live_speaker_encoder: bool = False,
    teacher_codec0_logits: Optional[torch.Tensor] = None,
    distill_alpha: float = 0.5,
    distill_temp: float = 2.0,
) -> Dict[str, torch.Tensor]:
    """Compute Talker CE + causally aligned CodePredictor CE + optional 1.7B->0.6B KL distill."""
    input_embeddings = build_talker_input_embeddings(
        model=model,
        batch=batch,
        use_live_speaker_encoder=use_live_speaker_encoder,
    )
    attention_mask = batch["attention_mask"]
    codec_0_labels = batch["codec_0_labels"]
    audio_mask = batch["audio_mask"]
    codec_ids = batch["codec_ids"]

    outputs = model.talker(
        inputs_embeds=input_embeddings[:, :-1, :],
        attention_mask=attention_mask[:, :-1],
        labels=codec_0_labels[:, 1:],
        output_hidden_states=True,
    )

    hidden_states = outputs.hidden_states[0][-1]  # [B, T-1, H]
    # Causal alignment: hidden state at t-1 predicts frame t (codec_0..15)
    talker_hidden_states = hidden_states[audio_mask[:, 1:]]
    talker_codec_ids = codec_ids[audio_mask]

    _, sub_talker_loss = model.talker.forward_sub_talker_finetune(
        talker_codec_ids, talker_hidden_states
    )

    loss_ce = outputs.loss + sub_talker_weight * sub_talker_loss
    distill_loss = torch.zeros((), device=loss_ce.device, dtype=loss_ce.dtype)

    if teacher_codec0_logits is not None and distill_alpha > 0.0:
        student_logits = outputs.logits  # [B, T-1, V]
        valid = codec_0_labels[:, 1:] != -100
        if valid.any():
            t_log_p = F.log_softmax(teacher_codec0_logits[valid].float() / distill_temp, dim=-1)
            s_log_p = F.log_softmax(student_logits[valid].float() / distill_temp, dim=-1)
            distill_loss = F.kl_div(s_log_p, t_log_p, log_target=True, reduction="batchmean") * (
                distill_temp * distill_temp
            )
            total_loss = (1.0 - distill_alpha) * loss_ce + distill_alpha * distill_loss.to(
                loss_ce.dtype
            )
        else:
            total_loss = loss_ce
    else:
        total_loss = loss_ce

    return {
        "loss": total_loss,
        "talker_loss": outputs.loss,
        "sub_talker_loss": sub_talker_loss,
        "distill_loss": distill_loss,
    }


def apply_lora_to_qwen3_tts(
    model: nn.Module,
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Sequence[str] = LORA_TARGET_MODULES,
) -> nn.Module:
    """Wrap Talker + CodePredictor linear projections with LoRA adapters (requires `peft`)."""
    from peft import LoraConfig, get_peft_model

    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=list(target_modules),
        bias="none",
        modules_to_save=None,
    )
    model.talker = get_peft_model(model.talker, lora_cfg)
    # Keep speaker codec embedding rows trainable for new game character IDs 3000+i
    if hasattr(model.talker, "base_model"):
        emb = model.talker.base_model.model.model.codec_embedding.weight
        emb.requires_grad_(True)
    return model


# ---------------------------------------------------------------------------
# Eos-Compatible CustomVoice Export
# ---------------------------------------------------------------------------


def build_custom_voice_config(
    base_config: Dict[str, Any],
    manifest: CastManifest,
) -> Dict[str, Any]:
    """Produce a CustomVoice config.json dict aligned with Eos and upstream Qwen3-TTS."""
    validate_manifest(manifest)
    cfg = json.loads(json.dumps(base_config))
    cfg["tts_model_type"] = "custom_voice"
    talker_cfg = dict(cfg.get("talker_config", {}))
    talker_cfg["spk_id"] = {c.name.lower(): int(c.spk_id) for c in manifest.characters}
    talker_cfg["spk_is_dialect"] = {c.name.lower(): False for c in manifest.characters}
    cfg["talker_config"] = talker_cfg
    cfg["eos_cast_metadata"] = {
        "project_name": manifest.project_name,
        "language": manifest.language,
        "language_id": int(talker_cfg.get("codec_language_id", {}).get("spanish", DEFAULT_SPANISH_LANG_ID)),
        "accent_policy": manifest.accent_policy,
        "characters": [
            {
                "name": c.name.lower(),
                "display_name": c.display_name,
                "role": c.role,
                "spk_id": int(c.spk_id),
                "registers": [r.name for r in c.registers],
            }
            for c in manifest.characters
        ],
        "lore_glossary": [asdict(t) for t in manifest.lore_glossary],
    }
    return cfg


def export_custom_voice_checkpoint(
    model: nn.Module,
    src_model_dir: Union[str, Path],
    output_dir: Union[str, Path],
    manifest: CastManifest,
    mean_speaker_embeddings: Optional[Dict[str, torch.Tensor]] = None,
    merge_lora: bool = True,
) -> Dict[str, Any]:
    """Save clean Eos-compatible CustomVoice checkpoint (drops `speaker_encoder.*`)."""
    from safetensors.torch import save_file

    validate_manifest(manifest)
    src = Path(src_model_dir)
    dst = Path(output_dir)
    dst.mkdir(parents=True, exist_ok=True)

    # Copy tokenizer/generation metadata files (skip large weight files we overwrite)
    if src.is_dir():
        for entry in src.iterdir():
            if entry.name in {"model.safetensors", "config.json"}:
                continue
            target = dst / entry.name
            if entry.is_dir():
                shutil.copytree(entry, target, dirs_exist_ok=True)
            elif entry.suffix not in {".bin", ".pt", ".safetensors"}:
                shutil.copy2(entry, target)

    with open(src / "config.json", "r", encoding="utf-8") as f:
        base_cfg = json.load(f)
    out_cfg = build_custom_voice_config(base_cfg, manifest)
    out_cfg_path = dst / "config.json"
    with open(out_cfg_path, "w", encoding="utf-8") as f:
        json.dump(out_cfg, f, indent=2, ensure_ascii=False)

    # Merge LoRA adapters if present
    talker = getattr(model, "talker", None)
    if merge_lora and talker is not None and hasattr(talker, "merge_and_unload"):
        model.talker = talker.merge_and_unload()

    raw_sd = model.state_dict()
    clean_sd: Dict[str, torch.Tensor] = {}
    dropped_keys: List[str] = []
    for k, v in raw_sd.items():
        if k.startswith("speaker_encoder"):
            dropped_keys.append(k)
            continue
        clean_sd[k] = v.detach().to("cpu").contiguous()

    emb_key = "talker.model.codec_embedding.weight"
    if mean_speaker_embeddings and emb_key in clean_sd:
        weight = clean_sd[emb_key].clone()
        for char in manifest.characters:
            cname = char.name.lower()
            if cname in mean_speaker_embeddings:
                vec = mean_speaker_embeddings[cname].detach().to(dtype=weight.dtype, device=weight.device)
                weight[int(char.spk_id)] = vec
        clean_sd[emb_key] = weight

    safetensors_path = dst / "model.safetensors"
    save_file(clean_sd, str(safetensors_path))

    return {
        "output_dir": str(dst),
        "config_path": str(out_cfg_path),
        "safetensors_path": str(safetensors_path),
        "num_tensors": len(clean_sd),
        "dropped_speaker_encoder_keys": len(dropped_keys),
        "spk_id": out_cfg["talker_config"]["spk_id"],
    }


# ---------------------------------------------------------------------------
# Automated Quality Gate Helpers (Whisper WER + Speaker Cosine + RMS/Clipping)
# ---------------------------------------------------------------------------


def normalize_es_text(text: str) -> List[str]:
    t = text.lower()
    t = re.sub(r"[^\w\sáéíóúüñ]", " ", t)
    return [w for w in t.split() if w]


def compute_wer_es(reference: str, hypothesis: str) -> float:
    ref = normalize_es_text(reference)
    hyp = normalize_es_text(hypothesis)
    if not ref:
        return 0.0
    dp = list(range(len(hyp) + 1))
    for i, rw in enumerate(ref, start=1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(hyp, start=1):
            cur = dp[j]
            cost = 0 if rw == hw else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return float(dp[-1]) / float(len(ref))


def cosine_similarity(a: Union[np.ndarray, torch.Tensor], b: Union[np.ndarray, torch.Tensor]) -> float:
    va = np.asarray(a.detach().float().cpu().numpy() if isinstance(a, torch.Tensor) else a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b.detach().float().cpu().numpy() if isinstance(b, torch.Tensor) else b, dtype=np.float64).reshape(-1)
    na = np.linalg.norm(va)
    nb = np.linalg.norm(vb)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def compute_audio_qc(
    wav: np.ndarray,
    sr: int,
    min_rms_dbfs: float = -40.0,
    max_peak: float = 0.999,
    min_duration_s: float = 0.4,
    max_duration_s: float = 25.0,
) -> Dict[str, Any]:
    w = np.asarray(wav, dtype=np.float32).reshape(-1)
    duration_s = float(w.size) / float(sr) if sr > 0 else 0.0
    if w.size == 0:
        return {
            "passed": False,
            "reasons": ["empty_audio"],
            "duration_s": 0.0,
            "rms_dbfs": None,
            "peak_amp": 0.0,
            "clipped": False,
        }
    rms = float(np.sqrt(np.mean(np.square(w), dtype=np.float64)))
    peak = float(np.max(np.abs(w)))
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-12))
    clipped = peak >= max_peak
    reasons: List[str] = []
    if duration_s < min_duration_s:
        reasons.append(f"too_short ({duration_s:.2f}s < {min_duration_s:.2f}s)")
    if duration_s > max_duration_s:
        reasons.append(f"too_long ({duration_s:.2f}s > {max_duration_s:.2f}s)")
    if rms_dbfs < min_rms_dbfs:
        reasons.append(f"too_quiet ({rms_dbfs:.1f}dBFS < {min_rms_dbfs:.1f}dBFS)")
    if clipped:
        reasons.append(f"clipped (peak={peak:.4f} >= {max_peak:.4f})")
    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "duration_s": round(duration_s, 4),
        "rms_dbfs": round(rms_dbfs, 2),
        "peak_amp": round(peak, 5),
        "clipped": clipped,
    }


def evaluate_take_qc(
    ref_text: str,
    hyp_text: Optional[str],
    wav: np.ndarray,
    sr: int,
    spk_emb: Optional[Union[np.ndarray, torch.Tensor]] = None,
    centroid_emb: Optional[Union[np.ndarray, torch.Tensor]] = None,
    max_wer: float = 0.12,
    min_spk_cosine: float = 0.72,
    min_rms_dbfs: float = -40.0,
) -> Dict[str, Any]:
    audio_res = compute_audio_qc(wav, sr, min_rms_dbfs=min_rms_dbfs)
    reasons = list(audio_res["reasons"])
    wer: Optional[float] = None
    if hyp_text is not None:
        wer = compute_wer_es(ref_text, hyp_text)
        if wer > max_wer:
            reasons.append(f"high_wer ({wer:.3f} > {max_wer:.3f})")
    spk_cos: Optional[float] = None
    if spk_emb is not None and centroid_emb is not None:
        spk_cos = cosine_similarity(spk_emb, centroid_emb)
        if spk_cos < min_spk_cosine:
            reasons.append(f"low_spk_cosine ({spk_cos:.3f} < {min_spk_cosine:.3f})")
    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "audio": audio_res,
        "wer_es": round(wer, 4) if wer is not None else None,
        "speaker_cosine": round(spk_cos, 4) if spk_cos is not None else None,
    }
