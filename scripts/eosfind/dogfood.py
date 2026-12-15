"""Small development set for sibling checkouts. No network, no source snippets in reports."""

import json
from pathlib import Path
import subprocess
import sys
import time

cases = {
    "eos": [
        ("how do we validate an omni index checksum", "runtime/omni/index.go"),
        ("pack three bit vectors", "runtime/omni/hybrid.go"),
        ("where are wordpiece tokens split", "runtime/omni/tokenizer.go"),
        ("how are hybrid search results reranked", "runtime/omni/index.go"),
        ("WriteHybridIndex", "runtime/omni/index.go"),
    ],
    "buckley": [
        ("which shell commands are read only", "pkg/approval/modes.go"),
        ("where do we decide whether a request can retry", "pkg/model/retry.go"),
        ("configure provider transport retry", "pkg/model/provider_transport.go"),
        ("prevent dangerous find flags", "pkg/approval/modes.go"),
        ("isReadOnlyCommand", "pkg/approval/modes.go"),
    ],
    "corkscrewdb": [
        ("delete stale code file entities", "collection.go"),
        ("how does bm25 split camel case identifiers", "bm25_index.go"),
        ("where is the default embedding provider chosen", "default_provider.go"),
        ("classify grpc errors for retries", "transport_grpc.go"),
        ("TokenizeCodeAware", "bm25_index.go"),
    ],
}


def run(binary, root):
    out = []
    for repo, rows in cases.items():
        for q, target in rows:
            assert (root / repo / target).is_file()
            r = {"repo": repo, "query": q, "target": target}
            for mode in ("hybrid", "lexical", "semantic"):
                start = time.perf_counter()
                p = subprocess.run(
                    [
                        binary,
                        "--dir",
                        root / repo,
                        "--mode",
                        mode,
                        "--top",
                        "5",
                        "--json",
                        q,
                    ],
                    capture_output=True,
                    check=True,
                )
                paths = [x["path"] for x in json.loads(p.stdout)]
                r[mode] = dict(
                    seconds=time.perf_counter() - start,
                    rank=paths.index(target) + 1 if target in paths else None,
                    paths=paths,
                )
            print(
                repo,
                q,
                [r[m]["rank"] for m in ("hybrid", "lexical", "semantic")],
                flush=True,
            )
            out.append(r)
    return out


if __name__ == "__main__":
    result = run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
    Path(sys.argv[3]).write_text(json.dumps(result, indent=2) + "\n")
