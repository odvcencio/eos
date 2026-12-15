"""Transfer distilled Focus checkpoints to eight separate NanoBEIR tasks."""

import torch
from word_distill import Trial
from word_fresh import NANO, load_small
from word_gain import write_json
from word_domains import measure_chunks
from word_report import balanced


@torch.inference_mode()
def run():
    torch.set_float32_matmul_precision("highest")
    model = Trial()
    scores = {k: {} for k in model.configs}
    for name in NANO:
        q, d, rel = load_small(name)
        a = model.encode([q[k] for k in rel])
        b = model.encode(list(d.values()))
        for k in scores:
            scores[k][name] = measure_chunks(a[k], b[k], d, rel)["per_query"]
        print(name, flush=True)
    result = balanced(scores)
    print(result["macro"], result["comparisons"], flush=True)
    write_json("distill-nano.json", dict(summary=result, scores=scores))


if __name__ == "__main__":
    run()
