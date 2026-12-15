"""Score larger instruction LMs on exactly the same questions as the small CPU LM."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from check_gates import rows
from evaluate_lm import budget, summary
from publicref import refs, snapshot


def demonstrations(item):
    """Fixed format examples. No copying from a scored question or its answers."""
    if item["kind"] == "boolq":
        return [
            ("The ferry operates only in summer.\nDoes it operate in winter?", "no"),
            ("Maria filed the report on Tuesday.\nWas the report filed on Tuesday?", "yes"),
        ]
    if item["context"]:
        return [
            ("The train stops at dawn.\nWhen does the train stop?", "dawn"),
            ("Maria saved the file in a blue folder.\nWhat year was the file saved?", "unknown"),
            ("The owl nests in the oak.\nWhere does the owl nest?", "the oak"),
        ]
    if item["kind"] == "arc":
        return [
            ("Which is a liquid?\nA) ice\nB) milk\nC) glass\nD) iron", "B"),
            ("Which is a mammal?\nA) oak\nB) trout\nC) moss\nD) rabbit", "D"),
        ]
    if len(item["tags"]) == 2:
        return [
            ("Capital of Australia? Which is least among 11, 29, 18?", "Canberra | 11"),
            ("What is the symbol of oxygen? What country has the capital Tokyo?", "O | Japan"),
            ("Which of 19, 4, 17 is largest? Name element number 1.", "19 | Hydrogen"),
        ]
    return [
        ("What is the capital of Australia?", "Canberra"),
        ("Tokyo is the capital of what country?", "Japan"),
        ("Which element has the symbol Na?", "Sodium"),
        ("What is the symbol for oxygen?", "O"),
        ("Which number is greatest among 14, 3, 27 and 9?", "27"),
    ]


def prompt(tokenizer, item, few_shot=False):
    if item["kind"] in ("news", "review", "classification_pair"):
        if few_shot:
            raise ValueError("the document benchmark uses zero-shot instructions")
        # Every system sees the same document followed by the same task text.
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": item["context"] + "\n" + item["question"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    if "note_ids" in item:
        instruction = (
            "Answer the final question using the related notes or your knowledge. "
            "Notes may be irrelevant. Give only the short answer, with no explanation."
        )
    elif item["context"]:
        instruction = (
            "Use the passage. Reply with the shortest answer, copied from the passage. "
            "If the answer cannot be determined, reply unknown."
        )
        if item["kind"] == "boolq":
            instruction = "Use the passage. Reply with yes or no only."
    elif item["kind"] == "mix":
        instruction = (
            "Answer both questions in order. Reply with only the two short values, "
            "separated by a vertical bar, in this format: first answer | second answer."
        )
    elif item["kind"] == "arc":
        instruction = "Reply with only the correct option letter."
    else:
        instruction = (
            "Give only the short answer, such as a name, number or symbol. "
            "Do not provide an explanation or repeat the question."
        )
    text = "\n\n".join(s for s in [instruction, item["context"], item["question"]] if s)
    turns = []
    if few_shot:
        for q, a in demonstrations(item):
            if q.casefold() in item["question"].casefold():
                continue
            turns.extend(
                [{"role": "user", "content": instruction + "\n\n" + q}, {"role": "assistant", "content": a}]
            )
    turns.append({"role": "user", "content": text})
    return tokenizer.apply_chat_template(
        turns, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


@torch.inference_mode()
def evaluate(key, cases, few_shot=False):
    path = snapshot(key)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, use_safetensors=True, local_files_only=True, trust_remote_code=False
        )
        .cuda()
        .eval()
    )
    examples = rows(cases)
    prompts = [prompt(tok, x, few_shot) for x in examples]
    outputs = {}
    for cap in sorted(set(map(budget, examples))):
        ids = sorted([i for i, x in enumerate(examples) if budget(x) == cap], key=lambda i: len(prompts[i]))
        for start in range(0, len(ids), 32):
            idx = ids[start : start + 32]
            inputs = tok(
                [prompts[i] for i in idx],
                add_special_tokens=False,
                return_tensors="pt",
                padding=True,
                return_token_type_ids=False,
            ).to("cuda")
            tokens = model.generate(
                **inputs,
                max_new_tokens=cap,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
            )
            generated = tokens[:, inputs.input_ids.shape[1] :]
            for i, s in zip(idx, tok.batch_decode(generated, skip_special_tokens=True)):
                outputs[i] = {"answer": s.strip()}
    assert len(outputs) == len(examples)
    stats = summary(examples, outputs)
    result = {
        "model": refs()[key]["repo"],
        "revision": refs()[key]["revision"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "scores": stats,
        "cases_sha256": hashlib.sha256(cases.read_bytes()).hexdigest(),
        "outputs": outputs,
    }
    result["few_shot"] = few_shot
    suffix = "-few" if few_shot else ""
    Path(f"ref-{key}-{cases.stem}{suffix}.json").write_text(json.dumps(result, indent=2))
    print(key, result["parameters"], {k: x["exact"] for k, x in stats.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--few-shot", action="store_true")
    ap.add_argument("--cases", type=Path, default=Path("examples/test.jsonl"))
    args = ap.parse_args()
    for name in ("smol", "qwenlm"):
        evaluate(name, args.cases, args.few_shot)
        gc.collect()
        torch.cuda.empty_cache()
