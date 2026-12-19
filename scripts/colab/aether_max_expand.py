"""Continue a Max semantic adapter on verified three-hop records in Colab.

Use a fresh --out folder. Each stage can also run separately in order. The
optional --control is both the starting point and the paired inference control.
The frozen Max checkpoint, training process and two evaluation servers run
sequentially so they never compete for the same GPU.
"""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

import aether_max_evidence as short
from qwen4_semantic_data import ACTIVE, INACTIVE, digest


TRAIN, VALID, TEST = 64, 16, 24  # per archive
# Each path starts with the anchor in the question. The other three
# values are the answer, in schema order. The source line is never a feature.
SCHEMAS = {
    "software": (("a_target", "b_maintainer", "c_deadline"), ("ticket", "symbol", "person", "date")),
    "operations": (("a_ticket", "b_date", "c_action"), ("person", "ticket", "date", "symbol")),
}
DOMAINS = {
    "software": {"review": ("patch", "reviewer", "merge"), "build": ("package", "publisher", "release")},
    "operations": {"oncall": ("incident", "shift", "runbook"), "delivery": ("parcel", "arrival", "scanner")},
}
INCIDENTS = "incidents"
SCHEMAS[INCIDENTS] = (("a_when", "b_tracking", "c_lead"), ("symbol", "date", "ticket", "person"))
DOMAINS[INCIDENTS] = {"failure": ("outage", "incident", "responder"),
                      "maintenance": ("downtime", "change", "engineer")}
LOGISTICS = "logistics"
SCHEMAS[LOGISTICS] = (("a_operator", "b_route", "c_manifest"), ("date", "person", "symbol", "ticket"))
DOMAINS[LOGISTICS] = {"freight": ("driver", "depot", "shipment"),
                      "warehouse": ("picker", "aisle", "order")}
ORIGINAL = ("software", "operations")

LAYOUTS = {
    "train": ("{status} {role}: {left} -> {right}", "{left}|{role}|{right}|{status}"),
    "validation": ("[{role}] {left} = {right} ({status})",),
    "test": ("{right} <- {left} ({status} {role})", "| {status} | {right} | {role} | {left} |"),
}


def entities(name, split):
    """Independently permute each column, then partition all values by split."""
    count = {"train": TRAIN, "validation": VALID, "test": TEST}[split]
    offset = list(SCHEMAS).index(name) * (TRAIN + VALID + TEST) + {
        "train": 0, "validation": TRAIN, "test": TRAIN + VALID}[split]

    def column(kind, values):
        random.Random("max-expand-v1:" + kind).shuffle(values)
        return values[offset:offset + count]

    names = [a + " " + b for a in "Ayla Blake Cara Dean Esme Flora Gabe Hal Isla Jasper Kai Mara Nia Otis Seth Zara".split()
             for b in "Abbott Boone Crane Doyle Ellis Field Gray Hunt Ingram Knight Lewis Mills Pratt Reed Sawyer Wu".split()]
    symbols = [a + "." + b for a in "audit binary cargo change depot event fleet guard host issues jobs kit ledger mail panel queue".split()
               for b in "accept check collect confirm deliver expand inspect load notify open put queue read rotate submit verify".split()]
    dates = [(datetime.date(2040, 1, 1) + datetime.timedelta(days=i)).isoformat() for i in range(800)]
    # The original two domains share a vocabulary. Each later domain
    # partitions its own vocabulary starting at zero.
    if name == LOGISTICS:
        offset %= TRAIN + VALID + TEST
        names = [a + " " + b for a in "Anya Joel Vera Miles Rosa Raul Sara Rory Hugo Neil Nora Gwen".split()
                 for b in "Lowe Byrd Grant Nash Webb Page Reese Burt Wade Bell West Hope".split()]
        symbols = [a + "." + b for a in "rail gate dock wharf crate train truck rack lift cart belt store".split()
                   for b in "west east south north pack sort load stack send hold move scan".split()]
        dates = [(datetime.date(2062, 1, 1) + datetime.timedelta(days=i)).isoformat() for i in range(256)]
        refs = [f"LG-{i}" for i in range(1000, 9000)]
    elif name == INCIDENTS:
        offset %= TRAIN + VALID + TEST
        names = [a + " " + b for a in "Rina Brett Jude Amir Liv Flynn Arun Adi Teo Gus Lily Mona".split()
                 for b in "Davis Baird May Long Fry Park Chen Diaz Kirk Lin Neal Tran".split()]
        symbols = [a + "." + b for a in "alerts timer broker search billing traces edge mirror api docs log runner".split()
                   for b in "check poll start watch store stop audit refresh decode flush sort scan".split()]
        dates = [(datetime.date(2051, 1, 1) + datetime.timedelta(days=i)).isoformat() for i in range(256)]
        refs = [f"IT-{i}" for i in range(1000, 9000)]
    else:
        refs = [f"ZX-{i}" for i in range(1000, 9000)]
    columns = dict(person=column("person", names), symbol=column("symbol", symbols),
                   date=column("date", dates), ticket=column("ticket", refs))
    return list(zip(*(columns[k] for k in SCHEMAS[name][1]), strict=True))


def parse(line):
    for layouts in LAYOUTS.values():
        for layout in layouts:
            pattern = re.escape(layout)
            for key in ("left", "right", "status", "role"):
                pattern = pattern.replace(re.escape("{" + key + "}"), f"(?P<{key}>[^|]+?)")
            if match := re.fullmatch(pattern, line):
                return match.groupdict()
    raise ValueError("unrecognized evidence record")


def index_archive(lines):
    active = {}
    for n, line in enumerate(lines, 1):
        row = parse(line)
        key = row["role"], row["left"]
        if row["status"] in ACTIVE:
            if key in active:
                raise ValueError("ambiguous active record")
            active[key] = n, row["right"]
        elif row["status"] not in INACTIVE:
            raise ValueError("unknown status")
    return active


def curriculum(name, heldout=False):
    fields, _ = SCHEMAS[name]
    rng = random.Random(f"max-expand-v1:{name}:{heldout}")
    records, cases = [], []
    for split in (("test",) if heldout else ("train", "validation")):
        values = entities(name, split)
        for i, path in enumerate(values):
            domain = list(DOMAINS[name])[i % 2]
            roles = DOMAINS[name][domain]
            layout = LAYOUTS[split][(i // 2) % len(LAYOUTS[split])]
            for j, role in enumerate(roles):
                records.append(layout.format(status=rng.choice(ACTIVE), role=role, left=path[j], right=path[j+1]))
                # Stronger holdout has a conflicting record at every hop.
                if heldout or j in (0, 1 + (i // 2) % 2):
                    other = values[(i + 2) % len(values)]
                    records.append(layout.format(status=rng.choice(INACTIVE), role=role, left=path[j], right=other[j+1]))
            cases.append((split, domain, i, path))
    rng.shuffle(records)
    index = index_archive(records)
    examples = []
    for split, domain, i, path in cases:
        roles = DOMAINS[name][domain]
        value, sources, answer = path[0], [], {}
        for field, role in zip(fields, roles, strict=True):
            n, value = index[role, value]
            sources.append(n)
            answer[field] = value
        if tuple(answer.values()) != path[1:]:
            raise ValueError("rendered path differs from the generated chain")
        # The Eos name matcher joins consecutive title-case words. Separate
        # the verb from personal names so the question links to the archive.
        trace_verb = "Trace records for" if SCHEMAS[name][1][0] == "person" else "Trace"
        verb = {"train": "Look up", "validation": trace_verb, "test": "Audit the records for"}[split]
        question = (f"{verb} {path[0]}. Follow {' then '.join(roles)}. Use current, approved or confirmed "
                    "records only. Ignore void, rejected and superseded entries. Return each value in order.")
        examples.append(dict(seed=f"max-v1-{domain}-{split}-{i}", domain=domain, split=split, question=question,
                             answer=json.dumps(answer, separators=(",", ":")), sources=sources))
    schema = dict(type="object", properties={k: dict(type="string") for k in fields},
                  required=list(fields), additionalProperties=False)
    fmt = dict(type="json_schema", json_schema=dict(name=name, strict=True, schema=schema))
    return dict(task="semantic-v1", archive="\n".join(records), examples=examples, response_format=fmt)


def verify(rows, teacher):
    fields = teacher["response_format"]["json_schema"]["schema"]["required"]
    cases = teacher["examples"]
    if len(rows) != len(fields) * len(cases):
        raise ValueError("incomplete native teacher trace")
    steps = iter(rows)
    for case in cases:
        if case["split"] not in ("train", "validation"):
            raise ValueError("test records cannot enter adapter training")
        expected = json.loads(case["answer"])
        previous, length = -1, None
        for key, source in zip(fields, case["sources"], strict=True):
            r = next(steps)
            n = r["prompt_tokens"]
            if (r["revision"] != short.REVISION or r["seed"] != case["seed"] or r["value"] != expected[key]
                    or type(r["source"]) is not int or r["source"] != source or type(r["position"]) is not int
                    or r["position"] <= previous or type(n) is not int or not 1024 <= n <= short.CONTEXT
                    or length not in (None, n)):
                raise ValueError("invalid native label, revision, ordering, context or source")
            previous, length = r["position"], n
            h, groups, pos = r["hidden"], r["groups"], r["positive"]
            if (len(h) != 2048 or not all(type(x) in (float, int) and math.isfinite(x) for x in h)
                    or not any(h) or type(pos) is not int or not 0 <= pos < len(groups)
                    or groups[pos]["count"] != 1):
                raise ValueError("missing hidden state or ambiguous alignment")
            for group in groups:
                keys = group["keys"]
                if (type(group["count"]) is not int or group["count"] <= 0 or not isinstance(keys, list)
                        or not keys or any(not isinstance(k, str) or not 1 <= len(k) <= 64 for k in keys)
                        or len(set(keys)) != len(keys)):
                    raise ValueError("invalid native span group")
            if not any(k.startswith("link/") for k in groups[pos]["keys"]):
                raise ValueError("unlinked target")
            r["query"] = []


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def trace(args, name):
    """One offline Eos invocation per schema. Resume only complete verified traces."""
    out = args.out
    teacher = curriculum(name)
    source = out / f"{name}.json"
    if json.loads(source.read_text()) != teacher:
        raise ValueError("changed training archive")
    manifest = out / f"{name}-trace.json"
    if manifest.exists():
        load_trace(out, name)
        return
    for block in (1024, 960):
        states = out / f"{name}-{block}.jsonl"
        log = out / f"{name}-{block}.log"
        print("tracing", name, block, flush=True)
        with log.open("x") as stream:
            result = subprocess.run(short.command(args, block) + ["--qwen4-trace-in", str(source),
                                    "--qwen4-trace-out", str(states)], stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode == 0:
            verify(read_rows(states), teacher)
            short.save(manifest, dict(block=block, sha256=digest(states.read_text())))
            return
        error = log.read_text()
        if block == 960 or "training archive not shared at sequence" not in error:
            raise RuntimeError(f"Max teacher failed, see {log}\n{error[-1600:]}")


def load_trace(out, name):
    meta = json.loads((out / f"{name}-trace.json").read_text())
    states = out / f"{name}-{meta['block']}.jsonl"
    if digest(states.read_text()) != meta["sha256"]:
        raise ValueError("changed teacher trace")
    rows = read_rows(states)
    verify(rows, curriculum(name))
    cut = TRAIN * len(SCHEMAS[name][0])
    return rows[:cut], rows[cut:], meta


def prior(path):
    if not path:
        return {}, None
    text = path.read_text()
    adapter = json.loads(text)
    keys = adapter["keys"]
    if (adapter["version"] != 2 or adapter["revision"] != short.REVISION or adapter["hidden"] != 2048
            or adapter.get("query") or adapter.get("intent") or not 1 <= len(keys) <= 4096
            or len(set(keys)) != len(keys) or len(adapter["w"]) != len(keys)
            or any(not isinstance(k, str) or not 1 <= len(k) <= 64 for k in keys)
            or any(len(row) != 2048 or not all(type(v) in (int, float) and abs(v) <= 1e4 for v in row)
                   for row in adapter["w"])):
        raise ValueError("incompatible Max semantic control")
    return dict(zip(keys, adapter["w"], strict=True)), digest(text)


def schemas(args):
    if args.logistics:
        return (*ORIGINAL, INCIDENTS, LOGISTICS)
    return (*ORIGINAL, INCIDENTS) if args.incidents else ORIGINAL


def fit(args):
    initial, control_hash = prior(args.control)
    train, valid, provenance = [], [], {}
    for name in schemas(args):
        tr, va, provenance[name] = load_trace(args.out, name)
        train.extend(tr)
        valid.extend(va)
    if args.replay:
        replay = read_rows(args.replay)
        short.verify_trace(replay, short.dataset("train")["examples"])
        cut = short.TRAIN * len(short.data.FIELDS)
        train.extend(replay[:cut])
        valid.extend(replay[cut:])
        provenance["replay"] = digest(args.replay.read_text())

    import torch
    import torch.nn.functional as F
    from train_qwen4_native import pointer_logits, pointer_tensors

    torch.manual_seed(0)
    torch.set_num_threads(3)
    keys = sorted(set(initial) | {k for r in train for g in r["groups"] for k in g["keys"]})
    if len(keys) > 4096:
        raise ValueError("copy vocabulary too large")
    tr, va = [pointer_tensors(list(short.contrastive(rows)), keys, [], "cuda") for rows in (train, valid)]
    base = torch.tensor([initial.get(k, [0.] * 2048) for k in keys], device="cuda", dtype=torch.float32)
    delta = torch.nn.Parameter(torch.zeros_like(base))
    opt = torch.optim.AdamW([delta], lr=.018, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 400, eta_min=.0003)

    @torch.no_grad()
    def metrics(batch):
        scores = pointer_logits(*batch[:-1], base + delta)
        losses = F.cross_entropy(scores, batch[-1], reduction="none").view(-1, 2)
        correct = (scores.argmax(1) == batch[-1]).view(-1, 2)
        return dict(loss=losses.mean(0).tolist(), correct=correct.sum(0).tolist(), pairs=len(correct))

    report = dict(control_sha256=control_hash, traces=provenance, gpu=torch.cuda.get_device_name(),
                  conditions=["linked", "links_removed"], parameters=base.numel(), initial=metrics(va))
    best = max(report["initial"]["loss"])
    best_weights = base
    report.update(step=0, validation=report["initial"])
    for step in range(1, 401):
        opt.zero_grad(set_to_none=True)
        logits = pointer_logits(*tr[:-1], base + delta)
        loss = F.cross_entropy(logits, tr[-1]) + 1e-4 * delta.square().sum(1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([delta], 1., error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step % 10 == 0:
            held = metrics(va)
            worst = max(held["loss"])
            if worst < best:
                best = worst
                best_weights = base + delta.detach()
                report.update(step=step, validation=held)

    # Only new training examples enter the speculative field centroids.
    # Eos verifies each proposal using the target model before emitting it.
    h = torch.tensor([r["hidden"] for r in train[:TRAIN * len(schemas(args)) * 3]], dtype=torch.float32)
    centroids = F.normalize(F.normalize(h, dim=1).reshape(-1, 3, 2048).mean(0), dim=1).tolist()
    adapter = dict(version=2, revision=short.REVISION, hidden=2048, keys=keys, query=[],
                   w=best_weights.tolist(), draft_first=centroids[0], draft=centroids[1:])
    folder = args.out / "fit"
    folder.mkdir()
    short.save(folder / "adapter.json", adapter)
    report["adapter_sha256"] = digest((folder / "adapter.json").read_text())
    short.save(folder / "metrics.json", report)
    print(json.dumps(report), flush=True)


def suites(names=ORIGINAL):
    return {**{name: curriculum(name, True) for name in names}, "retention": short.challenge()}


def payload(suite, case):
    prompt = suite["archive"] + "\n\n" + case["question"]
    return json.dumps(dict(short.ev.payload(prompt), response_format=suite["response_format"]))


def trial(url, suite, case):
    body = payload(suite, case)
    request = urllib.request.Request(url + "/v1/chat/completions", data=body.encode(),
                                     headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    try:
        with short.ev.OPENER.open(request, timeout=2400) as response:
            reply = json.load(response)
            headers = response.headers
        choice = reply["choices"][0]
        row = dict(content=choice["message"]["content"], finish_reason=choice["finish_reason"], usage=reply["usage"])
    except urllib.error.HTTPError as exc:
        with exc:
            if exc.code != 422 or not json.load(exc)["error"]["message"].startswith("incomplete constrained output"):
                raise
            headers = exc.headers
            row = dict(content="", finish_reason="incomplete",
                       usage=dict(prompt_tokens=int(headers["X-Eos-Prompt-Tokens"]),
                                  completion_tokens=int(headers["X-Eos-Completion-Tokens"])))
    return dict(row, elapsed_s=time.perf_counter() - started, cached=int(headers.get("X-Eos-Cached-Prompt-Tokens", 0)),
                request_sha256=digest(body), seed=case["seed"])


def score(suite, rows):
    outcomes, fields, domains = [], {}, {}
    for case, row in zip(suite["examples"], rows, strict=True):
        usage = row["usage"]
        if (row["seed"] != case["seed"] or row["request_sha256"] != digest(payload(suite, case))
                or not 512 <= usage["prompt_tokens"] <= short.CONTEXT or not 0 <= usage["completion_tokens"] <= 192
                or not 0 <= row["cached"] <= usage["prompt_tokens"] or not 0 < row["elapsed_s"] < math.inf):
            raise ValueError("changed request, length or timing")
        expected = json.loads(case["answer"])
        try:
            answer = json.loads(row["content"], object_pairs_hook=short.ev._unique)
        except (ValueError, TypeError, RecursionError):
            answer = None
        complete = (row["finish_reason"] == "stop" and isinstance(answer, dict)
                    and answer.keys() == expected.keys() and all(isinstance(v, str) for v in answer.values()))
        passed = complete and answer == expected
        outcomes.append(passed)
        for key, value in expected.items():
            fields[key] = fields.get(key, 0) + int(complete and answer[key] == value)
        group = domains.setdefault(case.get("domain", "retention"), dict(passed=0, total=0))
        group["passed"] += passed
        group["total"] += 1
    times = [row["elapsed_s"] for row in rows]
    tokens = [row["usage"]["completion_tokens"] for row in rows]
    return dict(total=len(rows), passed=sum(outcomes), per_field=fields, domains=domains,
                incomplete=sum(r["finish_reason"] != "stop" for r in rows),
                cached_requests=sum(r["cached"] > 0 for r in rows), first_s=times[0],
                warm_median_s=statistics.median(times[1:]), warm_p95_s=sorted(times[1:])[math.ceil(.95*(len(times)-1))-1],
                completion_tokens=sum(tokens), elapsed_s=sum(times), correct_per_second=sum(outcomes)/sum(times),
                end_to_end_tok_s=sum(tokens)/sum(times), warm_tok_s=sum(tokens[1:])/sum(times[1:])), outcomes


def run_arm(args, tests, name, adapter):
    cmd = short.command(args, 1024)
    if adapter:
        cmd += ["--qwen4-semantic-adapter", str(adapter)]
    log = args.out / f"{name}.log"
    results = {}
    with log.open("x") as stream, (args.out / f"{name}.jsonl").open("x") as writer:
        proc = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 360
            while not (match := re.search(r"HTTP listening on (http://127\.0\.0\.1:\d+)", log.read_text())):
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"Max failed to start, see {log}\n{log.read_text()[-1600:]}")
                time.sleep(.5)
            for label, suite in tests.items():
                rows = []
                for case in suite["examples"]:
                    row = trial(match[1], suite, case)
                    print(json.dumps(row, allow_nan=False), file=writer, flush=True)
                    rows.append(row)
                    if len(rows) == 1 or len(rows) % 8 == 0:
                        print(name, label, len(rows), row["usage"], "cached", row["cached"], flush=True)
                results[label] = score(suite, rows)
        finally:
            short.ev.bench._stop(proc)
    return results


def evaluate(args):
    tests = suites(schemas(args))
    if json.loads((args.out / "holdout.json").read_text()) != tests:
        raise ValueError("changed evaluation cases")
    metrics = json.loads((args.out / "fit/metrics.json").read_text())
    adapter = args.out / "fit/adapter.json"
    if (prior(args.control)[1] != metrics["control_sha256"]
            or digest(adapter.read_text()) != metrics["adapter_sha256"]):
        raise ValueError("changed control or trained adapter")
    before = run_arm(args, tests, "control", args.control)
    after = run_arm(args, tests, "trained", adapter)
    report = dict(revision=short.REVISION, banks=args.banks, adapter_sha256=metrics["adapter_sha256"],
                  control_sha256=metrics["control_sha256"],
                  runtime={k: v for k, v in os.environ.items() if k.startswith("EOS_RECURRENT_MOE_SEMANTIC_") or k == "EOS_RECURRENT_MOE_ARCHIVE_CUT"})
    for name in tests:
        control, first = before[name]
        trained, second = after[name]
        report[name] = dict(control=control, trained=trained, gained=sum(b and not a for a, b in zip(first, second)),
                            lost=sum(a and not b for a, b in zip(first, second)))
    short.save(args.out / "comparison.json", report)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eos", type=Path, default=Path("/content/eos"))
    parser.add_argument("--cache", type=Path, default=Path("/content/max"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--banks", type=int, default=0)
    parser.add_argument("--incidents", action="store_true", help="add incident and maintenance chains, with replay")
    parser.add_argument("--logistics", action="store_true", help="add date-led logistics chains and replay all earlier domains")
    parser.add_argument("--control", type=Path, help="prior semantic adapter for both warm start and evaluation")
    parser.add_argument("--replay", type=Path, help="optional states.jsonl from the original short teacher")
    parser.add_argument("--stage", choices=("all", "prepare", "trace", "fit", "evaluate"), default="all")
    args = parser.parse_args()
    prior(args.control)
    if args.stage in ("all", "prepare"):
        args.out.mkdir(parents=True, exist_ok=True)
        for name in schemas(args):
            short.save(args.out / f"{name}.json", curriculum(name))
        short.save(args.out / "holdout.json", suites(schemas(args)))
    if args.stage in ("all", "trace"):
        for name in schemas(args):
            trace(args, name)
    if args.stage == "fit":
        fit(args)
    if args.stage == "all":
        # Release the training CUDA context before the serial inference runs.
        subprocess.run([sys.executable, __file__, *sys.argv[1:], "--stage", "fit"], check=True)
    if args.stage in ("all", "evaluate"):
        evaluate(args)


if __name__ == "__main__":
    main()
