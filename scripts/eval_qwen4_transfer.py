"""Compare model-selected tools with an abstaining router on 30 fresh phrasings."""
import argparse
import json
from pathlib import Path

import eval_qwen4_holdout as h
import qwen4_specialists as spec

TOOL_TRANSFER = {
    "get_weather": (
        "What is the weather like at station {} today?",
        "Tell me the current conditions at station {}.",
        "Please check the forecast at station {} for me.",
        "Station {} - what is the weather there right now?",
        "Is station {} sunny or rainy at the moment?",
        "Give me a weather report for station {}.",
        "How is the weather at station {} right now?",
        "Can you look up the conditions at station {}?",
        "For station {}, what weather is expected today?",
        "Show me the latest forecast for station {}.",
    ),
    "lookup_inventory": (
        "What is the stock level for item {}?",
        "Tell me how many of item {} are in stock.",
        "Please check the inventory for item {} for me.",
        "Item {} - is it still available in the warehouse?",
        "Is item {} available at the moment?",
        "Give me the current stock count for item {}.",
        "How many units of item {} do we have on hand?",
        "Can you look up item {} in the inventory system?",
        "For item {}, what is the stock level today?",
        "Show me the latest inventory count for item {}.",
    ),
    "track_shipment": (
        "What is the status of shipment {}?",
        "Tell me where shipment {} is right now.",
        "Please track parcel {} for me and share an update.",
        "Shipment {} - where is it at the moment?",
        "Is parcel {} out for delivery today?",
        "Give me the latest location of parcel {}.",
        "How far along is shipment {} in transit?",
        "Can you look up parcel {} in the delivery system?",
        "For parcel {}, what is the current delivery status?",
        "Show me the tracking update for shipment {}.",
    ),
}


def transfer_cases():
    for i in range(10):
        for j, (name, templates) in enumerate(TOOL_TRANSFER.items()):
            request_id = 90000 + i * 3 + j
            yield templates[i].format(request_id), name, request_id


def evaluate(url, model, weights, folder):
    report = {}
    for name, w in [("model", None), ("abstaining", weights)]:
        path = folder / f"transfer-{name}.jsonl"
        h.run_tools(url, model, "transfer", path, w, examples=transfer_cases(),
                    select=spec.select_tool_if_confident)
        rows = h.read_rows(path)
        report[name] = dict(passed=sum(r["passed"] for r in rows), total=len(rows),
                            forced=sum(r["selected"] is not None for r in rows))
    (folder / "transfer.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir()
    evaluate(args.url, args.model, json.loads(args.weights.read_text()), args.output)
