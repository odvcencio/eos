"""Run one or both independent public-data recipes from a fresh Colab directory."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

# Only these research files are embedded in the standalone notebook.
FILES = """
run.py export.py fetch.py publicref.py references.json beir.py
held_out.py compare_retrieval.py portable.py low_bits.py check_low_bits.py retrieval_data.json lexical.json prepare_retrieval.py train_retrieval.py lexical.py
distill_vectors.py cache_vectors.py bench_static.py bench_encoders.py bench_tiny.py
fuse.py check_fusion.py ablate_lexical.py
prepare_mlm.py train_mlm.py encoder.py check_encoder.py check_retrieval.py
train_encoder.py bench_context.py
plain_documents.py plain_questions.json document_gates.py document_intents.py document_intents.json
similarity_data.json similarity.py
notes.py note_choices.py score_notes.py transfer_probes.py calibrate_scales.py
reading.py records.py reading_report.py test_reading.py recall.py reading_frames.json train_sign.py retrieval_report.py training_seeds.py
text_tasks.py text_tasks.json open_qa.py open_data.json lm_data.json qa_data.json additional.json holdouts.json informal.jsonl
lm.py prepare.py pretrain.py check_decoder.py depth.py check_depth.py calibrate_gates.py qa_common.py tasks.py sft.py
gates.py robust_gates.py bank.py train_needles.py check_mixture.py check_qat.py
train_addon.py weekday_cases.py check_gates.py evaluate_lm.py relations.py bench_choices.py check_choices.py
paraphrase.py fresh.py bench_bank.py bench_language.py bench_answers.py deployment.py
concise.py contrast.py evidence.py more_text.py
""".split()

R = "retrieval/32768/"
SMALL_VOCABS = (16384, 12288, 8192)
NANO_MODELS = ("tiny-margins-64", "tiny-margins-128", "full-tiny-vectors-64", "full-tiny-vectors-128")
SECONDARY = (
    "tiny-vectors-64",
    "tiny-vectors-128",
    "vectors-256",
    "inkling-vectors-256",
    "qwen4-vectors-256",
    "both-vectors-256",
    "fused-256",
    "vectors-512",
    "full-tiny-vectors-64",
    "full-tiny-vectors-128",
    "full-vectors-256",
    "full-qwen4-vectors-256",
    "full-vectors-512",
)
TASKS = ("geography", "ordering", "elements")
# Each compressed student is specified before scoring. No benchmark-based fitting.
LOW_BIT_SOURCES = {
    8192: ("full-tiny-vectors-128",),
    12288: ("full-tiny-vectors-128",),
    16384: ("full-tiny-vectors-64", "full-tiny-vectors-128"),
    32768: ("full-tiny-vectors-128", "full-qwen4-vectors-256", "full-vectors-512"),
}


WIDE_VOCABS = (8192, 16384, 65535)
WIDE_STUDENTS = ("full-vectors-256", "full-vectors-512")
SEEDS = {
    "omni-128": "retrieval/8192/full-tiny-vectors-128",
    "omni-256": "retrieval/32768/full-vectors-256",
    "omni-512": "retrieval/8192/full-vectors-512",
}


def low_bit_choices(vocab, wide=False):
    for stem in WIDE_STUDENTS if wide else LOW_BIT_SOURCES[vocab]:
        for bits in (1, 2, 3):
            yield f"{stem}-q{bits}", stem, bits


@dataclass(frozen=True)
class Step:
    name: str
    command: str
    outputs: tuple = ()
    resume: str = ""


def folder_files(folder, files):
    return tuple(f"{folder}/{name}" for name in files)


def causal_model(folder):
    return folder_files(
        folder, ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"]
    )


def adapters(folder, names=TASKS):
    return tuple(
        p
        for name in names
        for p in folder_files(
            folder + "/" + name, ["adapter_config.json", "needle_spec.json", "adapter_model.safetensors"]
        )
    )


def student(name, root=R):
    return folder_files(
        root + name,
        [
            "vocab.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "eos_static_embedder.safetensors",
            "eos_static_embedder_weights.json",
        ],
    )


def students(tag, dims=(128, 256, 512)):
    return tuple(p for d in dims for p in student(f"{tag}-{d}"))


def training_seeds():
    return Step(
        "training-seeds",
        "training_seeds.py",
        tuple(p for name in SEEDS for p in student(name, "seeds/")) + ("seeds/conversions.json",),
    )


def wide_steps(vocab):
    folder = f"retrieval/{vocab}/"
    tag = f"wide-{vocab}-"
    if vocab not in SMALL_VOCABS:
        yield Step(
            tag + "data", f"prepare_retrieval.py --reuse-data --vocab {vocab}", (folder + "vocab.txt",)
        )
    for key, script, extra, prefix in [
        ("margins", "train_retrieval.py", "", "margins"),
        ("full", "distill_vectors.py", " --full-cache --epochs 2", "full-vectors"),
    ]:
        yield Step(
            tag + key,
            f"{script} --host-data --vocab {vocab}" + extra,
            tuple(p for d in (128, 256, 512) for p in student(f"{prefix}-{d}", folder)),
        )
    names = ["full-vectors-128", *WIDE_STUDENTS]
    yield Step(
        tag + "scores",
        f"bench_static.py --vocab {vocab} " + " ".join(names),
        tuple(folder + "bench-" + key + ".json" for key in names),
    )


def packed_steps(vocab, wide=False):
    tag = "wide-lowbit" if wide else "lowbit"
    root = ("wide_planes" if wide else "planes") + f"/{vocab}/"
    names = [name for name, _, _ in low_bit_choices(vocab, wide)]
    flag = " --wide" if wide else ""
    yield Step(
        f"{tag}-fit-{vocab}",
        f"low_bits.py {vocab} fit" + flag,
        tuple(root + k + ".pyz" for k in names) + (root + "fit.json",),
    )
    for part in ("main", "second"):
        yield Step(
            f"{tag}-{vocab}-{part}",
            f"low_bits.py {vocab} {part}" + flag,
            tuple(root + part + "/bench-" + k + ".json" for k in names),
        )


def retrieval(research):
    yield Step("embed-data", "fetch.py retrieval_data.json")
    yield Step(
        "embed-pairs",
        "prepare_retrieval.py",
        (R + "vocab.txt", "retrieval/train.json", "retrieval/dev.json"),
    )
    yield Step("embed-controls", "bench_encoders.py", ("ref-minilm.json", "ref-bge.json", "ref-qwen.json"))
    yield Step(
        "embed-small-controls",
        "bench_tiny.py",
        ("ref-potion2.json", "ref-potion8.json", "ref-staticmrl.json"),
    )
    yield Step(
        "embed-initialize",
        "lexical.py",
        tuple(R + k + "-init.safetensors" for k in ("inkling", "qwen4", "both")),
    )
    yield Step("embed-cache", "cache_vectors.py", ("retrieval/minilm.json", "retrieval/bge.json"))
    yield Step("embed-check", "check_retrieval.py")
    for init in ("", "inkling", "qwen4", "both"):
        label = init or "scratch"
        tag = init + "-" if init else ""
        option = " --init " + init if init else ""
        yield Step(label + "-margins", "train_retrieval.py" + option, students(tag + "margins"))
        yield Step(label + "-vectors", "distill_vectors.py" + option, students(tag + "vectors"))
        keys = [f"{tag}{kind}-{d}" for kind in ("margins", "vectors") for d in (128, 256, 512)]
        yield Step(
            label + "-scores",
            "bench_static.py " + " ".join(keys),
            tuple(R + f"bench-{k}.json" for k in keys),
        )
    yield Step(
        "tiny", "train_retrieval.py --tiny --epochs 4 --lr 0.0025", students("tiny-margins", (64, 128))
    )
    yield Step("tiny-vectors", "distill_vectors.py --tiny --lr 0.0012", students("tiny-vectors", (64, 128)))
    yield Step(
        "tiny-scores",
        "bench_static.py tiny-margins-64 tiny-margins-128 tiny-vectors-64 tiny-vectors-128",
        (R + "bench-tiny-vectors-64.json",),
    )
    yield Step("fusion-check", "check_fusion.py")
    yield Step("fusion", "fuse.py", students("fused", (64, 128, 256, 512)) + (R + "fused-selection.json",))
    if research:
        yield Step("labels", "train_retrieval.py --no-teacher", students("labels"))
        yield Step(
            "labels-scores",
            "bench_static.py labels-128 labels-256 labels-512",
            (R + "bench-labels-128.json",),
        )
        yield Step(
            "teacher-extension",
            "cache_vectors.py --extend",
            ("retrieval/full/minilm.json", "retrieval/full/bge.json"),
        )
        for label, option, dims in [
            ("vectors", "", (128, 256, 512)),
            ("tiny-vectors", " --tiny", (64, 128)),
            ("qwen4-vectors", " --init qwen4", (128, 256, 512)),
        ]:
            tag = "full-" + label
            yield Step(tag, "distill_vectors.py --full-cache --epochs 2" + option, students(tag, dims))
            keys = [f"{tag}-{d}" for d in dims]
            yield Step(
                tag + "-scores",
                "bench_static.py " + " ".join(keys),
                tuple(R + f"bench-{k}.json" for k in keys),
            )
        yield Step("second-audit", "held_out.py audit", ("held_out/protocol.json", "held_out/overlap.json"))
        for mode in ("static", "minilm", "bge", "qwen"):
            ref_names = ("potion2", "potion8", "staticmrl") if mode == "static" else (mode,)
            yield Step(
                "second-" + mode,
                "held_out.py " + mode,
                tuple("held_out/ref-" + k + ".json" for k in ref_names),
            )
        yield Step(
            "second-students",
            "held_out.py students",
            ("held_out/exports.json",) + tuple("held_out/bench-" + name + ".json" for name in SECONDARY),
        )
        for vocab in SMALL_VOCABS:
            folder = f"retrieval/{vocab}/"
            tag = f"vocab-{vocab}-"
            storage = " --host-data" if vocab < 16384 else ""
            yield Step(
                tag + "data", f"prepare_retrieval.py --reuse-data --vocab {vocab}", (folder + "vocab.txt",)
            )
            yield Step(
                tag + "margins",
                f"train_retrieval.py --vocab {vocab} --tiny --epochs 4 --lr 0.0025" + storage,
                tuple(p for key in NANO_MODELS[:2] for p in student(key, folder)),
            )
            yield Step(
                tag + "full",
                f"distill_vectors.py --vocab {vocab} --full-cache --epochs 2 --tiny" + storage,
                tuple(p for key in NANO_MODELS[2:] for p in student(key, folder)),
            )
            yield Step(
                tag + "scores",
                f"bench_static.py --vocab {vocab} " + " ".join(NANO_MODELS),
                tuple(folder + "bench-" + k + ".json" for k in NANO_MODELS),
            )
        yield Step(
            "small-generalization",
            "held_out.py smaller",
            tuple(f"held_out/{vocab}/bench-{k}.json" for vocab in SMALL_VOCABS for k in NANO_MODELS[2:]),
        )
        yield Step("lowbit-check", "check_low_bits.py")
        for vocab in LOW_BIT_SOURCES:
            yield from packed_steps(vocab)
        for vocab in WIDE_VOCABS:
            yield from wide_steps(vocab)
            yield from packed_steps(vocab, True)
        yield from packed_steps(32768, True)
        yield Step("compare-retrieval", "retrieval_report.py", ("retrieval-comparison.json",))
        yield training_seeds()
        yield from sign_steps()
        yield scale_step()
        yield Step("similarity-data", "fetch.py similarity_data.json")
        yield Step("similarity", "similarity.py", ("similarity.json",))
        yield Step("mlm-data", "fetch.py lm_data.json")
        yield Step("mlm-prepare", "prepare_mlm.py", (R + "mlm/sizes.json",))
        yield Step("encoder-check", "check_encoder.py")
        yield Step("mlm", "train_mlm.py", ("masked/encoder.safetensors",), "masked/resume.pt")
        yield Step(
            "context",
            "train_encoder.py --batch 256",
            ("context/encoder.safetensors", "context/hf/model.safetensors", "context/scores.json"),
        )
        yield Step("context-scores", "bench_context.py", ("context/bench-q4-256.json",))
        yield Step(
            "context-full",
            "train_encoder.py --full-cache --out contextual_full --batch 256 --warm-epochs 2 --epochs 0 --supervised 0.3 --qat-fraction 0.30 --lr 0.00015",
            (
                "contextual_full/encoder.safetensors",
                "contextual_full/hf/model.safetensors",
                "contextual_full/scores.json",
            ),
        )
        yield Step(
            "context-full-scores",
            "bench_context.py --folder contextual_full",
            ("contextual_full/bench-q4-256.json",),
        )


def plugin(prefix, base, source, bank, addon):
    yield Step(
        prefix + "needles",
        f"train_needles.py --base {base} --out {source}",
        adapters(source) + (source + "/history.json",),
    )
    yield Step(
        prefix + "robust-gates",
        f"robust_gates.py --source {source} --out {bank}",
        adapters(bank + "/adapters") + (bank + "/probes/gate-probes.jsonl",),
    )
    yield Step(
        prefix + "calendar",
        "train_addon.py --id calendar --train examples/counter_all_train.jsonl "
        f"--dev examples/counter_all_dev.jsonl --base {base} --bank {bank}/adapters --out {addon} "
        "--length 144 --completion answer_suffix_v1",
        adapters(addon + "/adapters", ["calendar"]) + (addon + "/history.json",),
    )
    cases = "test paraphrase calendar_test fresh contrast".split()
    if base != "instruction":
        cases.append("closed")
    paths = " ".join("examples/" + s + ".jsonl" for s in cases)
    report = f"reports/{addon}"
    yield Step(
        prefix + "qa",
        f"bench_bank.py --base {base} --bank {bank}/adapters {addon}/adapters "
        f"--cases {paths} --out {report} --ablate",
        tuple(f"{report}/{s}.json" for s in cases),
    )


def general(prefix, parent, base, source, bank, addon):
    yield Step(
        base,
        f"sft.py --base {parent} --out {base} --train-file general --extra-dev closed_dev "
        "--epochs 2 --qat-fraction 0.30 --lr 0.00016",
        causal_model(base) + (base + "/sft.json",),
    )
    yield from plugin(prefix + "-", base, source, bank, addon)
    models = [parent, base] if parent == "extended" else [base]
    yield Step(
        prefix + "-language",
        "bench_language.py --models " + " ".join(models),
        tuple(f"language-{name}.json" for name in models),
    )
    yield Step(
        base + "-base-only",
        f"bench_bank.py --base {base} --cases examples/closed.jsonl "
        f"examples/fresh.jsonl examples/contrast.jsonl examples/test.jsonl --out reports/{base}",
        tuple(f"reports/{base}/{name}.json" for name in ["closed", "fresh", "contrast", "test"]),
    )


def calibrated(label, base, bank, addon):
    dest = "calibrated_" + label
    return Step(
        "calibrate-" + label,
        f"calibrate_gates.py --out {dest} --profile calibrated --base {base} "
        f"--bank {bank}/adapters {addon}/adapters",
        adapters(dest, (*TASKS, "calendar")),
    )


def text_tasks():
    yield Step("text-data", "fetch.py text_tasks.json")
    yield Step(
        "documents",
        "text_tasks.py",
        folder_files(
            "examples",
            [
                "news_train.jsonl",
                "news_dev.jsonl",
                "review_train.jsonl",
                "review_dev.jsonl",
                "classify.jsonl",
                "classify_cpu.jsonl",
                "imdb.jsonl",
                "classification.json",
            ],
        ),
    )
    for group in ("classify", "imdb"):
        yield Step(
            "document-controls-" + group,
            "bench_answers.py --cases examples/" + group + ".jsonl",
            tuple(f"ref-{m}-{group}.json" for m in ("smol", "qwenlm")),
        )
    yield Step(
        "train-news",
        "train_addon.py --base small_general --id news --out small_news --bank small_empty --train examples/news_train.jsonl --dev examples/news_dev.jsonl --length 144 --epochs 4 --warm 0 --batch 96 --rank 8 --alpha 16 --lr 0.0015 --neighbor review --vary-scale",
        adapters("small_news/adapters", ["news"]) + ("small_news/history.json",),
    )
    yield Step(
        "train-review",
        "train_addon.py --base small_general --id review --out small_review --bank small_news/adapters --train examples/review_train.jsonl --dev examples/review_dev.jsonl --length 240 --epochs 5 --warm 1 --batch 64 --rank 8 --alpha 16 --lr 0.0015 --neighbor news",
        adapters("small_review/adapters", ["review"]) + ("small_review/history.json",),
    )
    yield Step(
        "document-qa",
        "bench_bank.py --base small_general --out reports/six "
        "--bank calibrated_small small_news/adapters small_review/adapters "
        "--cases examples/classify.jsonl examples/imdb.jsonl --ablate",
        ("reports/six/classify.json", "reports/six/imdb.json"),
    )
    groups = "test paraphrase calendar_test fresh contrast closed".split()
    yield Step(
        "document-regression",
        "bench_bank.py --base small_general --out reports/six "
        "--bank calibrated_small small_news/adapters small_review/adapters --cases "
        + " ".join(f"examples/{s}.jsonl" for s in groups),
        tuple(f"reports/six/{s}.json" for s in groups),
    )

    yield Step("check-choices", "check_choices.py")
    for name, model in [
        ("base", "small_general"),
        ("six", "small_general"),
        ("smol", "smol"),
        ("qwenlm", "qwenlm"),
    ]:
        bank = " --bank calibrated_small small_news/adapters small_review/adapters" if name == "six" else ""
        yield Step(
            "choices-" + name,
            f"bench_choices.py --model {model} --out choice/{name}" + bank,
            (f"choice/{name}/classify.json", f"choice/{name}/imdb.json"),
        )
    yield Step(
        "relations",
        "relations.py",
        folder_files("examples", ["update_train.jsonl", "update_dev.jsonl", "relations.jsonl"]),
    )
    yield Step(
        "update-elements",
        "train_addon.py --base small_general --id elements --out updated --bank calibrated_small --train examples/update_train.jsonl --dev examples/update_dev.jsonl --length 96 --epochs 6 --warm 0 --batch 96 --rank 8 --alpha 16 --lr 0.0004 --refresh",
        adapters("updated/adapters", (*TASKS, "calendar")) + ("updated/history.json",),
    )
    yield Step(
        "before-update",
        "bench_bank.py --base small_general --out reports/six --bank calibrated_small small_news/adapters small_review/adapters --cases examples/relations.jsonl --ablate",
        ("reports/six/relations.json",),
    )
    yield Step(
        "after-update",
        "bench_bank.py --base small_general --out reports/updated --bank updated/adapters small_news/adapters small_review/adapters --cases examples/relations.jsonl --ablate",
        ("reports/updated/relations.json",),
    )
    yield Step(
        "retention",
        "bench_bank.py --base small_general --out reports/updated --bank updated/adapters small_news/adapters small_review/adapters --cases examples/test.jsonl examples/paraphrase.jsonl examples/calendar_test.jsonl",
        folder_files("reports/updated", ["test.json", "paraphrase.json", "calendar_test.json"]),
    )


def plain_tasks():
    yield Step(
        "plain-instructions",
        "plain_documents.py",
        folder_files(
            "examples",
            [
                "plain_news_train.jsonl",
                "plain_news_dev.jsonl",
                "plain_review_train.jsonl",
                "plain_review_dev.jsonl",
                "plain.jsonl",
                "plain_fresh.jsonl",
            ],
        ),
    )
    yield Step(
        "plain-news",
        "train_addon.py --base small_general --id news --out plain_news --bank plain_empty --train examples/plain_news_train.jsonl --dev examples/plain_news_dev.jsonl --length 144 --epochs 4 --warm 0 --batch 96 --rank 8 --alpha 16 --lr 0.0015 --neighbor plain_review --vary-scale --requires-context",
        adapters("plain_news/adapters", ["news"]) + ("plain_news/history.json",),
    )
    yield Step(
        "plain-review",
        "train_addon.py --base small_general --id review --out plain_review --bank plain_news/adapters --train examples/plain_review_train.jsonl --dev examples/plain_review_dev.jsonl --length 240 --epochs 5 --warm 1 --batch 64 --rank 8 --alpha 16 --lr 0.0015 --neighbor plain_news --requires-context",
        adapters("plain_review/adapters", ["review"]) + ("plain_review/history.json",),
    )
    yield Step(
        "plain-gates",
        "document_gates.py",
        tuple(
            f"document_gates/{bank}/{name}"
            for bank in ("original", "updated")
            for name in ("gate-probes.jsonl", "scores.json")
        ),
    )
    yield Step(
        "plain-before",
        "bench_bank.py --base small_general --out reports/original_docs --bank updated/adapters small_news/adapters small_review/adapters --cases examples/plain.jsonl examples/plain_fresh.jsonl",
        ("reports/original_docs/plain.json", "reports/original_docs/plain_fresh.json"),
    )
    yield Step(
        "plain-after",
        "bench_bank.py --base small_general --out reports/plain --bank updated/adapters plain_news/adapters plain_review/adapters --cases examples/classify.jsonl examples/imdb.jsonl examples/plain.jsonl examples/plain_fresh.jsonl",
        folder_files("reports/plain", ["classify.json", "imdb.json", "plain.json", "plain_fresh.json"]),
    )
    yield Step(
        "plain-regression",
        "bench_bank.py --base small_general --out reports/plain --bank updated/adapters plain_news/adapters plain_review/adapters --cases examples/test.jsonl examples/calendar_test.jsonl examples/paraphrase.jsonl examples/fresh.jsonl examples/contrast.jsonl examples/closed.jsonl examples/relations.jsonl",
        folder_files(
            "reports/plain",
            [
                "test.json",
                "calendar_test.json",
                "paraphrase.json",
                "fresh.json",
                "contrast.json",
                "closed.json",
                "relations.json",
            ],
        ),
    )
    yield Step(
        "choices-plain",
        "bench_choices.py --model small_general --out choice/plain --bank updated/adapters plain_news/adapters plain_review/adapters",
        ("choice/plain/classify.json", "choice/plain/imdb.json"),
    )


def report_step(name, group, bank, cases, ablate=False, base="small_general"):
    keys = cases.split()
    paths = " ".join("examples/" + key + ".jsonl" for key in keys)
    return Step(
        name,
        f"bench_bank.py --base {base} --out reports/{group} --bank {bank} --cases {paths}"
        + (" --ablate" if ablate else ""),
        tuple(f"reports/{group}/{key}.json" for key in keys),
    )


def reading_stages():
    docs = "updated/adapters document_bank"
    reader = docs + " reading_adapter/adapters"
    recall = docs + " recall_adapter/adapters"
    view = tuple(
        f"document_gates/{name}/{file}"
        for name in ("control", "balanced")
        for file in ("scores.json", "gate-probes.jsonl")
    )
    yield Step(
        "document-gates", "document_intents.py", adapters("document_bank", ["news", "review"]) + view
    )
    yield report_step("balanced-documents", "balanced", docs, "classify imdb plain plain_fresh")
    yield report_step(
        "balanced-retention",
        "balanced",
        docs,
        "test calendar_test paraphrase fresh contrast closed relations",
    )
    yield Step("reader-check", "test_reading.py")
    yield Step(
        "reader-data",
        "reading.py",
        folder_files(
            "examples", ["reader_train.jsonl", "reader_dev.jsonl", "ledger.jsonl", "reading.jsonl"]
        ),
    )
    yield Step(
        "reader",
        "train_addon.py --base small_general --id reader --out reading_adapter --bank updated/adapters --train examples/reader_train.jsonl --dev examples/reader_dev.jsonl --length 160 --epochs 4 --warm 0 --batch 88 --rank 8 --alpha 16 --lr 0.0012 --requires-context --neighbor plain_news --neighbor plain_review --probe-positive squad novel absent",
        adapters("reading_adapter/adapters", ["reader"]) + ("reading_adapter/history.json",),
    )
    yield report_step("reader-qa", "reader", reader, "ledger reading", True)
    checks = "classify imdb plain plain_fresh test paraphrase calendar_test closed relations"
    yield report_step("reader-retention", "reader", reader, checks)
    yield Step(
        "recall-data",
        "recall.py",
        folder_files("examples", ["recall_train.jsonl", "recall_dev.jsonl", "fields.jsonl"]),
    )
    yield Step(
        "recall",
        "train_addon.py --base small_general --id reader --out recall_adapter --bank reading_adapter/adapters --train examples/recall_train.jsonl --dev examples/recall_dev.jsonl --length 176 --epochs 4 --warm 0 --batch 80 --rank 8 --alpha 16 --lr 0.00065 --refresh",
        adapters("recall_adapter/adapters", ["reader"]) + ("recall_adapter/history.json",),
    )
    yield report_step("reader-fields", "reader", reader, "fields", True)
    yield report_step("recall-qa", "recall", recall, "fields ledger reading", True)
    yield report_step("recall-retention", "recall", recall, checks)
    yield Step("constrain-reader", "records.py", adapters("records/adapters", ["reader"]))
    records = docs + " records/adapters"
    yield report_step("record-reading", "records", records, "fields ledger reading", True)
    yield report_step("record-retention", "records", records, checks + " fresh contrast")
    yield Step("compare-reading", "reading_report.py", ("reading-report.json",))


def memory_steps():
    yield Step(
        "note-data",
        "notes.py",
        ("notes.jsonl.gz", "notes-test.json")
        + folder_files(
            "examples",
            ["notes_train.jsonl", "notes_dev.jsonl", "notes_closed_dev.jsonl", "notes_closed.jsonl"],
        ),
    )
    yield Step(
        "note-reader",
        "train_addon.py --base small_general --id facts --out note_reader --bank updated/adapters --train examples/notes_train.jsonl --dev examples/notes_dev.jsonl --length 176 --epochs 4 --warm 0 --batch 80 --rank 8 --alpha 16 --lr 0.001 --requires-context",
        adapters("note_reader/adapters", ["facts"]) + ("note_reader/history.json",),
    )
    yield report_step(
        "note-inference",
        "notebook_reader",
        "updated/adapters note_reader/adapters",
        "notes_closed_dev notes_closed",
        True,
    )
    yield Step(
        "note-comparison",
        "score_notes.py --responses reports/notebook_reader/notes_closed.json --out answers-notes.json",
        ("answers-notes.json",),
    )
    yield Step(
        "position-data",
        "note_choices.py",
        folder_files(
            "examples", ["pick_train.jsonl", "pick_dev.jsonl", "pick_closed_dev.jsonl", "pick_closed.jsonl"]
        ),
    )
    yield Step(
        "position-reader",
        "train_addon.py --base small_general --id choose --out note_choice --bank updated/adapters --train examples/pick_train.jsonl --dev examples/pick_dev.jsonl --length 176 --epochs 3 --warm 0 --batch 96 --rank 8 --alpha 16 --lr 0.001 --requires-context",
        adapters("note_choice/adapters", ["choose"]) + ("note_choice/history.json",),
    )
    yield report_step(
        "position-inference",
        "note_choice",
        "updated/adapters note_choice/adapters",
        "pick_closed_dev pick_closed",
        True,
    )
    yield Step(
        "position-comparison",
        "score_notes.py --cases examples/pick_closed.jsonl --responses reports/note_choice/pick_closed.json --extract --out answers-pick.json",
        ("answers-pick.json",),
    )


def deployment_steps():
    cases = ("closed", "test", "fields", "classify")
    paths = " ".join(f"examples/{s}.jsonl" for s in cases)
    for mode in ("weights", "x86"):
        yield Step(
            "simulate-" + mode,
            f"bench_bank.py --base small_general --out reports/{mode} "
            f"--bank updated/adapters document_bank records/adapters --cases {paths} --rounding {mode}",
            folder_files("reports/" + mode, [s + ".json" for s in cases]),
        )


def extended_specialists():
    # Train every matrix on the larger base. Only the question classifiers
    # can be reused, after checking that the BPE token IDs are identical.
    for tag, cmd in (
        (
            "elements",
            "train_addon.py --base enhanced --id elements --out extended_update --bank calibrated_enhanced --train examples/update_train.jsonl --dev examples/update_dev.jsonl --length 96 --epochs 6 --warm 0 --batch 96 --rank 8 --alpha 16 --lr 0.0004 --refresh",
        ),
        (
            "news",
            "train_addon.py --base enhanced --id news --out extended_news --bank plain_empty --train examples/plain_news_train.jsonl --dev examples/plain_news_dev.jsonl --length 144 --epochs 4 --warm 0 --batch 96 --rank 8 --alpha 16 --lr 0.0015 --neighbor plain_review --vary-scale --requires-context",
        ),
        (
            "review",
            "train_addon.py --base enhanced --id review --out extended_review --bank extended_news/adapters --train examples/plain_review_train.jsonl --dev examples/plain_review_dev.jsonl --length 240 --epochs 5 --warm 1 --batch 64 --rank 8 --alpha 16 --lr 0.0015 --neighbor plain_news --requires-context",
        ),
        (
            "reader",
            "train_addon.py --base enhanced --id reader --out extended_reading --bank calibrated_enhanced --train examples/reader_train.jsonl --dev examples/reader_dev.jsonl --length 160 --epochs 4 --warm 0 --batch 88 --rank 8 --alpha 16 --lr 0.0012 --requires-context --neighbor plain_news --neighbor plain_review --probe-positive squad novel absent",
        ),
        (
            "recall",
            "train_addon.py --base enhanced --id reader --out extended_recall --bank extended_reading/adapters --train examples/recall_train.jsonl --dev examples/recall_dev.jsonl --length 176 --epochs 4 --warm 0 --batch 80 --rank 8 --alpha 16 --lr 0.00065 --refresh",
        ),
    ):
        args = shlex.split(cmd)
        out = args[args.index("--out") + 1]
        task = args[args.index("--id") + 1]
        names = (*TASKS, "calendar") if task == "elements" else (task,)
        yield Step("larger-" + tag, cmd, adapters(out + "/adapters", names) + (out + "/history.json",))
    yield Step(
        "transfer-probes",
        "transfer_probes.py",
        adapters("extended_documents", ["reader", "news", "review"]),
    )
    bank = "extended_update/adapters extended_documents"
    yield report_step("larger-records", "larger", bank, "ledger fields reading", True, base="enhanced")
    yield report_step(
        "larger-tasks",
        "larger",
        bank,
        "test calendar_test paraphrase relations fresh contrast closed classify imdb plain plain_fresh",
        base="enhanced",
    )


def scale_step():
    keys = [(8192, 128), (8192, 256), (8192, 512), (32768, 512)]
    outputs = ["rescale/dev.json", "rescale/scores.json"]
    for v, d in keys:
        outputs.append(f"rescale/{v}/{d}.pyz")
        outputs.extend(f"rescale/{v}/{suite}/bench-{d}.json" for suite in ("main", "second"))
    return Step("rescale", "calibrate_scales.py", tuple(outputs))


def sign_steps():
    for size, dim in ((8192, 128), (8192, 512), (16384, 512), (32768, 512)):
        root = f"sign/{size}/"
        name = f"trained-{dim}-q1"
        yield Step(
            f"sign-{size}-{dim}",
            f"train_sign.py {size} {dim}",
            (
                root + name + ".pyz",
                root + name + ".json",
                root + "main/bench-" + name + ".json",
                root + "second/bench-" + name + ".json",
            ),
        )


def language(research):
    for file in ["lm_data", "qa_data", "holdouts"]:
        yield Step("causal-" + file, "fetch.py " + file + ".json")
    yield Step("tokenize", "prepare.py", ("tokens/sizes.json", "tokens/tokenizer.json"))
    for test in ("decoder", "mixture", "qat"):
        yield Step("test-" + test, "check_" + test + ".py")
    yield Step("pretrain", "pretrain.py", causal_model("pretrained") + ("pretrain.jsonl",), "resume.pt")
    yield Step(
        "tasks",
        "tasks.py",
        folder_files("examples", ["specialists.jsonl", "instructions.jsonl", "test.jsonl", "dev.jsonl"]),
    )
    for script, file in (
        ("paraphrase", "paraphrase"),
        ("weekday_cases", "calendar_test"),
        ("fresh", "fresh"),
        ("contrast", "contrast"),
        ("gates", "gates"),
    ):
        yield Step(
            script, script + ".py", ("examples/" + file + (".json" if file == "gates" else ".jsonl"),)
        )
    yield Step("instruction", "sft.py", causal_model("instruction") + ("instruction/sft.json",))
    yield from plugin("", "instruction", "adapters", "robust", "counter_all")
    yield Step(
        "language",
        "bench_language.py --models pretrained instruction",
        ("language-pretrained.json", "language-instruction.json"),
    )
    if research:
        yield Step(
            "controls",
            "bench_language.py --models smol qwenlm",
            ("language-smol.json", "language-qwenlm.json"),
        )
        yield Step("answers", "bench_answers.py", ("ref-smol-test.json", "ref-qwenlm-test.json"))
        yield Step(
            "few-shot",
            "bench_answers.py --few-shot",
            ("ref-smol-test-few.json", "ref-qwenlm-test-few.json"),
        )
        for tag, source, options in [
            ("expanded", "calendar", ""),
            ("counter", "counter", " --length 144 --completion answer_suffix_v1"),
        ]:
            yield Step(
                tag,
                f"train_addon.py --id calendar --train examples/{source}_train.jsonl "
                f"--dev examples/{source}_dev.jsonl --out {tag}" + options,
                adapters(tag + "/adapters", ["calendar"]),
            )
            report = "plus" if tag == "expanded" else tag
            yield Step(
                tag + "-eval",
                f"bench_bank.py --bank robust/adapters {tag}/adapters "
                f"--cases examples/calendar_test.jsonl examples/paraphrase.jsonl --out reports/{report} --ablate",
                (f"reports/{report}/calendar_test.json",),
            )
        yield Step("depth-check", "check_depth.py")
        for name in ("seven", "shared"):
            yield Step(
                "depth-" + name,
                "depth.py --out " + name + (" --shared" if name == "shared" else ""),
                causal_model(name) + (name + "/depth.json",),
            )
        yield Step(
            "depth-language",
            "bench_language.py --models seven shared",
            ("language-seven.json", "language-shared.json"),
        )
        yield Step("additional", "fetch.py additional.json")
        yield Step("additional-tokens", "more_text.py", ("tokens/additional.json",))
        yield Step(
            "extended",
            "pretrain.py --extend --steps 64000 --lr 0.0008",
            causal_model("extended") + ("extended/training/pretrain.jsonl",),
            "extended/training/resume.pt",
        )
        yield Step("concise", "concise.py", ("examples/concise.json",))
        yield Step("evidence", "evidence.py", ("examples/evidence.json",))
        yield Step("open-data", "fetch.py open_data.json")
        yield Step(
            "knowledge",
            "open_qa.py",
            ("examples/general.json", "examples/closed.jsonl", "examples/closed_dev.jsonl"),
        )
        yield Step(
            "closed-controls",
            "bench_answers.py --cases examples/closed.jsonl",
            ("ref-smol-closed.json", "ref-qwenlm-closed.json"),
        )
        yield Step(
            "instruction-closed",
            "bench_bank.py --base instruction --cases examples/closed.jsonl --out reports/instruction",
            ("reports/instruction/closed.json",),
        )
        yield Step(
            "calibration",
            "calibrate_gates.py --out calibrated",
            (
                "calibrated/probes/gates.json",
                "calibrated/probes/gate-probes.jsonl",
                "calibrated/calibration.json",
            ),
        )
        yield calibrated("v1", "instruction", "robust", "counter_all")
        yield from general("small", "seven", "small_general", "small_bank", "robust_small", "small_counter")
        yield calibrated("small", "small_general", "robust_small", "small_counter")
        yield from text_tasks()
        yield from plain_tasks()
        yield from reading_stages()
        yield from memory_steps()
        yield from deployment_steps()
        yield from general(
            "shared", "shared", "shared_general", "shared_bank", "robust_shared", "shared_counter"
        )
        yield calibrated("shared", "shared_general", "robust_shared", "shared_counter")
        yield from general(
            "extended", "extended", "enhanced", "enhanced_bank", "robust_enhanced", "extended_counter"
        )
        yield calibrated("enhanced", "enhanced", "robust_enhanced", "extended_counter")
        yield from extended_specialists()
        yield Step(
            "note-controls",
            "bench_answers.py --cases examples/notes_closed.jsonl",
            ("ref-smol-notes_closed.json", "ref-qwenlm-notes_closed.json"),
        )


def select_steps(stages, names):
    """Keep shared training stages identical between the short and full runs."""
    result = {}
    for stage in stages:
        if stage.name in result:
            raise ValueError(f"duplicate stage {stage.name}")
        result[stage.name] = stage
    requested = names.split()
    if len(requested) != len(set(requested)) or not set(requested) <= result.keys():
        raise ValueError("duplicate or unknown compact stage")
    for name in requested:
        yield result[name]


def compact(target):
    if target in {"embedder", "both"}:
        # All compact sizes use the same MiniLM and BGE training cache.
        yield from select_steps(
            retrieval(True),
            """
            embed-data embed-pairs embed-controls embed-small-controls embed-cache embed-check teacher-extension
            vocab-8192-data vocab-8192-margins vocab-8192-full vocab-8192-scores
            scratch-margins full-vectors full-vectors-scores
            lowbit-check lowbit-fit-8192 lowbit-8192-main
        """,
        )
        yield from wide_steps(8192)
        for size in (8192, 32768):
            yield from list(packed_steps(size, True))[:2]
        yield training_seeds()
    if target in {"language", "both"}:
        stages = list(language(True))
        yield from select_steps(
            stages,
            """
            causal-lm_data causal-qa_data causal-holdouts tokenize
            test-decoder test-mixture test-qat pretrain tasks paraphrase weekday_cases fresh contrast gates
            depth-check depth-seven additional additional-tokens concise evidence open-data knowledge
            small_general small-needles small-robust-gates small-calendar small-language
        """,
        )
        # Calibration needs the original gates solely for its before/after report.
        yield Step(
            "calibration",
            "calibrate_gates.py --out calibrated --baseline robust_small/adapters small_counter/adapters",
            (
                "calibrated/calibration.json",
                "calibrated/probes/gates.json",
                "calibrated/probes/gate-probes.jsonl",
            ),
        )
        yield from select_steps(
            stages,
            """
            calibrate-small text-data documents train-news train-review
            document-qa document-regression relations update-elements before-update after-update retention
            check-choices plain-instructions plain-news plain-review plain-gates plain-before plain-after plain-regression choices-plain
        """,
        )
        yield from reading_stages()
        yield from memory_steps()


def recipe_args(parser):
    parser.add_argument("target", choices=["embedder", "language", "both"])
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--research", action="store_true", help="include slower controls and follow-up training"
    )
    group.add_argument(
        "--compact",
        action="store_true",
        help="train portable students and the compact decoder and its optional needles",
    )


def plan(target, research=False, compact_only=False):
    if target not in {"embedder", "language", "both"} or research and compact_only:
        raise ValueError("invalid target or preset")
    if compact_only:
        yield from compact(target)
        return
    if target in {"embedder", "both"}:
        yield from retrieval(research)
    if target in {"language", "both"}:
        yield from language(research)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def execute(step, state, signature):
    """Skip only completed stages of the same recipe with intact outputs."""
    meta = state / (step.name + ".json")
    argv = shlex.split(step.command)
    expected = [Path(name) for name in step.outputs]
    record = {"recipe": signature, "command": argv.copy()}
    if meta.exists():
        prior = json.loads(meta.read_text())
        if any(prior[k] != v for k, v in record.items()):
            raise ValueError(f"changed recipe at {step.name}, use a fresh run directory")
        for p in expected:
            if not p.is_file() or digest(p) != prior["outputs"].get(str(p)):
                raise ValueError(f"changed or missing output {p} in {step.name}")
        print("verified", step.name, flush=True)
        return
    pending = meta.with_suffix(".pending")
    if pending.exists() and json.loads(pending.read_text()) != record:
        raise ValueError(f"interrupted {step.name} belongs to a different recipe")
    if step.resume and Path(step.resume).is_file():
        argv = [*argv, "--resume"]
    pending.write_text(json.dumps(record))
    print("start", step.name, shlex.join(argv), flush=True)
    if argv[0] in {"train_addon.py", "depth.py"} or (
        argv[0] == "calibrate_gates.py" and "--profile" in argv
    ):
        # These trainers refuse existing output directories. Publish only
        # after success so an interrupted attempt can restart cleanly.
        idx = argv.index("--out") + 1
        out = Path(argv[idx])
        if out.exists():
            raise FileExistsError(out)
        with tempfile.TemporaryDirectory(dir=out.parent) as staging:
            argv[idx] = str(Path(staging) / "result")
            subprocess.run([sys.executable, "-u", *argv], check=True)
            Path(argv[idx]).rename(out)
    else:
        subprocess.run([sys.executable, "-u", *argv], check=True)
    hashes = {str(p): digest(p) for p in expected}
    tmp = meta.with_suffix(".tmp")
    tmp.write_text(json.dumps({**record, "outputs": hashes}, indent=2) + "\n")
    tmp.replace(meta)
    pending.unlink()


def main():
    ap = argparse.ArgumentParser()
    recipe_args(ap)
    ap.add_argument("--plan", action="store_true", help="show the commands and exit")
    args = ap.parse_args()
    stages = list(plan(args.target, args.research, args.compact))
    if args.plan:
        for step in stages:
            print(step.name, step.command)
        return
    os.chdir(Path(__file__).resolve().parent)
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Select a Colab GPU runtime supporting BF16. The tested device was an A100.")
    for key, n in {
        "OMP_NUM_THREADS": 4,
        "MKL_NUM_THREADS": 4,
        "RAYON_NUM_THREADS": 8,
        "TORCHINDUCTOR_COMPILE_THREADS": 3,
    }.items():
        os.environ.setdefault(key, str(n))
    key = hashlib.sha256()
    for name in sorted(FILES):
        key.update(name.encode() + bytes.fromhex(digest(Path(name))))
    state = Path("progress")
    state.mkdir(exist_ok=True)
    for step in stages:
        execute(step, state, key.hexdigest())


if __name__ == "__main__":
    main()
