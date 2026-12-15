"""Attach question probes to freshly trained factors on the ten-layer decoder."""

import json
from pathlib import Path
import shutil

from qa_common import source_id


def transfer_probe(source, donor, dest, base, old_base, task):
    if (base / "tokenizer.json").read_bytes() != (old_base / "tokenizer.json").read_bytes():
        raise ValueError("probes require identical token IDs")
    specs = []
    for directory, parent in ((source, base), (donor, old_base)):
        spec = json.loads((directory / "needle_spec.json").read_text())
        if spec["id"] != task or spec["base_model"] != source_id(parent):
            raise ValueError(f"wrong source for {task}")
        specs.append(spec)
    current, trained = specs
    current["token_gate"] = trained["token_gate"]
    dest.mkdir(parents=True)
    for file in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copyfile(source / file, dest / file)
        if (source / file).read_bytes() != (dest / file).read_bytes():
            raise ValueError("adapter changed")
    (dest / "needle_spec.json").write_text(json.dumps(current, allow_nan=False) + "\n")


if __name__ == "__main__":
    for name in ("news", "review", "reader"):
        documents = name != "reader"
        trained = Path("extended_" + (name if documents else "recall")) / "adapters" / name
        probe = Path("document_bank" if documents else "records/adapters") / name
        transfer_probe(
            trained, probe, Path("extended_documents") / name, Path("enhanced"), Path("small_general"), name
        )
