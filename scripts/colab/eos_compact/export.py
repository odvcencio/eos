"""Collect selected checkpoints, metrics and test cases for CPU packaging."""

import argparse
import json
from pathlib import Path
import zipfile

from run import (
    recipe_args,
    LOW_BIT_SOURCES,
    WIDE_VOCABS,
    WIDE_STUDENTS,
    packed_steps,
    plain_tasks,
    reading_stages,
    memory_steps,
    deployment_steps,
    extended_specialists,
    scale_step,
    sign_steps,
    training_seeds,
    R,
    NANO_MODELS,
    SMALL_VOCABS,
    SECONDARY,
    adapters,
    causal_model,
    digest,
    plan,
    student,
)


def plain_exports():
    for stage in plain_tasks():
        if stage.name == "plain-instructions":
            yield from ("examples/plain.jsonl", "examples/plain_fresh.jsonl")
        else:
            yield from stage.outputs

    for step in (*reading_stages(), *memory_steps()):
        for name in step.outputs:
            if not name.endswith(("_train.jsonl", "_dev.jsonl")):
                yield name


def compact_files(target):
    if target in {"embedder", "both"}:
        yield from training_seeds().outputs
        for vocab, wide in [(8192, False), (8192, True), (32768, True)]:
            for step in list(packed_steps(vocab, wide))[:2]:
                yield from step.outputs
            name = "full-vectors-512" if wide else "full-tiny-vectors-128"
            root = f"retrieval/{vocab}/"
            yield from student(name, root)
            yield root + "bench-" + name + ".json"
        yield "portable.py"
        yield "compare_retrieval.py"
        for name in ("minilm", "bge", "qwen", "potion2", "potion8", "staticmrl"):
            yield "ref-" + name + ".json"
    if target in {"language", "both"}:
        yield from causal_model("small_general")
        yield from plain_exports()
        yield from (
            "small_general/sft.json",
            "language-small_general.json",
            "examples/general.json",
            "examples/classification.json",
            "calibrated/calibration.json",
            "updated/history.json",
        )
        yield from adapters("updated/adapters", ["geography", "elements", "ordering", "calendar"])
        for task in ("news", "review"):
            yield from adapters(f"small_{task}/adapters", [task])
            yield f"small_{task}/history.json"
        for group in ("test", "calendar_test", "paraphrase", "relations"):
            yield f"reports/updated/{group}.json"
        for group in (
            "test",
            "calendar_test",
            "paraphrase",
            "relations",
            "classify",
            "imdb",
            "fresh",
            "closed",
            "contrast",
        ):
            yield f"reports/six/{group}.json"
        for group in (
            "test",
            "calendar_test",
            "paraphrase",
            "relations",
            "classify_cpu",
            "fresh",
            "closed",
            "contrast",
        ):
            yield f"examples/{group}.jsonl"
    for stage in plan(target, compact_only=True):
        yield f"progress/{stage.name}.json"


def files(target, research, compact_only=False):
    if compact_only:
        if research:
            raise ValueError("choose one preset")
        yield from compact_files(target)
        return
    if target in {"embedder", "both"}:
        choices = [
            "tiny-vectors-64",
            "tiny-vectors-128",
            "vectors-128",
            "vectors-256",
            "inkling-vectors-256",
            "qwen4-vectors-256",
            "both-vectors-256",
            "fused-256",
            "vectors-512",
        ]
        if research:
            choices += [
                "full-tiny-vectors-64",
                "full-tiny-vectors-128",
                "full-vectors-256",
                "full-qwen4-vectors-256",
                "full-vectors-512",
            ]
            for vocab in SMALL_VOCABS:
                root = f"retrieval/{vocab}/"
                for name in NANO_MODELS[2:]:
                    yield from student(name, root)
                    yield root + "bench-" + name + ".json"
                    yield f"held_out/{vocab}/bench-{name}.json"
            for wide, vocabularies in [(False, LOW_BIT_SOURCES), (True, WIDE_VOCABS)]:
                for vocab in vocabularies:
                    for step in packed_steps(vocab, wide):
                        yield from step.outputs
                    if wide:
                        for key in WIDE_STUDENTS:
                            yield from student(key, f"retrieval/{vocab}/")
                            yield f"retrieval/{vocab}/bench-{key}.json"
            for step in packed_steps(32768, True):
                yield from step.outputs
            yield from training_seeds().outputs
            for step in sign_steps():
                yield from step.outputs
            yield "retrieval-comparison.json"
            yield from scale_step().outputs
            yield "similarity.json"
            yield from ["held_out/" + p + ".json" for p in ("protocol", "overlap", "exports")]
            for key in ("minilm", "bge", "qwen", "potion2", "potion8", "staticmrl"):
                yield f"held_out/ref-{key}.json"
            yield from [f"held_out/bench-{name}.json" for name in SECONDARY]
            for folder in ("context", "contextual_full"):
                yield folder + "/bench-q4-256.json"
                yield folder + "/scores.json"
                yield from [
                    folder + "/hf/" + p
                    for p in (
                        "config.json",
                        "model.safetensors",
                        "modules.json",
                        "sentence_bert_config.json",
                        "tokenizer.json",
                        "tokenizer_config.json",
                        "vocab.txt",
                        "1_Pooling/config.json",
                        "2_Normalize/config.json",
                    )
                ]
        for name in choices:
            yield from student(name)
            yield R + "bench-" + name + ".json"
        yield R + "vocab.txt"
        for key in ("minilm", "bge", "qwen", "potion2", "potion8", "staticmrl"):
            yield f"ref-{key}.json"
        yield "portable.py"
        yield "compare_retrieval.py"
    if target in {"language", "both"}:

        def bank(model, primary, calendar):
            yield from causal_model(model)
            yield model + "/sft.json"
            yield from adapters(primary + "/adapters")
            yield from adapters(calendar + "/adapters", ["calendar"])
            for part in [primary, calendar]:
                yield part + "/probes/gate-probes.jsonl"
            for name in ("test", "paraphrase", "calendar_test", "fresh", "contrast"):
                yield f"reports/{calendar}/{name}.json"

        yield from bank("instruction", "robust", "counter_all")
        for key in ("pretrained", "instruction"):
            yield f"language-{key}.json"
        if research:
            yield from bank("small_general", "robust_small", "small_counter")
            yield from plain_exports()
            yield from bank("shared_general", "robust_shared", "shared_counter")
            for model, addon in [
                ("small_general", "small_counter"),
                ("shared_general", "shared_counter"),
                ("enhanced", "extended_counter"),
            ]:
                yield f"reports/{addon}/closed.json"
                for group in ("closed", "fresh", "test", "contrast"):
                    yield f"reports/{model}/{group}.json"
            for base in ("seven", "shared"):
                yield f"{base}/depth.json"
            for key in (
                "smol",
                "qwenlm",
                "seven",
                "shared",
                "small_general",
                "shared_general",
                "extended",
                "enhanced",
            ):
                yield f"language-{key}.json"
            yield from (
                "examples/closed.jsonl",
                "reports/instruction/closed.json",
                "ref-smol-closed.json",
                "ref-qwenlm-closed.json",
            )
            yield from bank("enhanced", "robust_enhanced", "extended_counter")
            for stage in (*extended_specialists(), *deployment_steps()):
                yield from stage.outputs
            for ref in ("smol", "qwenlm"):
                yield f"ref-{ref}-notes_closed.json"
            yield "examples/general.json"
            yield "examples/classification.json"
            yield "calibrated/calibration.json"
            yield "calibrated/probes/gate-probes.jsonl"
            for key in ("v1", "small", "shared", "enhanced"):
                yield from adapters(f"calibrated_{key}", ["geography", "elements", "ordering", "calendar"])
            for key in ("news", "review"):
                yield from adapters(f"small_{key}/adapters", [key])
                yield f"small_{key}/history.json"
            for group in ("classify", "imdb"):
                for ref in ("smol", "qwenlm"):
                    yield f"ref-{ref}-{group}.json"
            for group in (
                "test",
                "paraphrase",
                "calendar_test",
                "fresh",
                "contrast",
                "closed",
                "classify",
                "imdb",
            ):
                yield f"reports/six/{group}.json"
            yield "examples/classify_cpu.jsonl"
            for name in ("base", "six", "smol", "qwenlm"):
                for group in ("classify", "imdb"):
                    yield f"choice/{name}/{group}.json"
            yield from adapters("updated/adapters", ["geography", "elements", "ordering", "calendar"])
            yield from ("updated/history.json", "examples/relations.jsonl", "reports/six/relations.json")
            for group in ("relations", "test", "paraphrase", "calendar_test"):
                yield f"reports/updated/{group}.json"
        for name in ("test", "paraphrase", "calendar_test", "fresh", "contrast"):
            yield f"examples/{name}.jsonl"
    for stage in plan(target, research):
        yield f"progress/{stage.name}.json"


def checked(root, name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != name:
        raise ValueError(f"unsafe path {name}")
    for part in path.parts:
        root = root / part
        if root.is_symlink():
            raise ValueError(f"unexpected symlink {name}")
    if not root.is_file():
        raise FileNotFoundError(name)
    return root


def archive(root, out, names):
    paths = {n: checked(root, n) for n in sorted(set(names))}
    hashes = {n: digest(p) for n, p in paths.items()}
    with zipfile.ZipFile(out, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        for name, path in paths.items():
            z.write(path, name)
        z.writestr("manifest.json", json.dumps(hashes, indent=2) + "\n")
    print(out, out.stat().st_size, digest(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    recipe_args(ap)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    archive(Path(__file__).resolve().parent, args.out, files(args.target, args.research, args.compact))
