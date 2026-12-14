#!/usr/bin/env python3
"""Generate submission.jsonl for the 30 canonical pairs in an expanded dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bot import compose  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", required=True, help="Path to expanded dataset directory containing test_pairs.json")
    parser.add_argument("--out", default=str(ROOT / "submission.jsonl"), help="Output JSONL path")
    args = parser.parse_args()

    ds = Path(args.dataset_dir)
    pairs = json.loads((ds / "test_pairs.json").read_text(encoding="utf-8"))["pairs"]

    rows = []
    for pair in pairs:
        tid = pair["trigger_id"]
        mid = pair["merchant_id"]
        cid = pair.get("customer_id")

        trigger = json.loads((ds / "triggers" / f"{tid}.json").read_text(encoding="utf-8"))
        merchant = json.loads((ds / "merchants" / f"{mid}.json").read_text(encoding="utf-8"))
        category = json.loads((ds / "categories" / f"{merchant['category_slug']}.json").read_text(encoding="utf-8"))
        customer = json.loads((ds / "customers" / f"{cid}.json").read_text(encoding="utf-8")) if cid else None

        res = compose(category, merchant, trigger, customer)
        rows.append(
            {
                "test_id": pair["test_id"],
                "body": res["body"],
                "cta": res["cta"],
                "send_as": res["send_as"],
                "suppression_key": res["suppression_key"],
                "rationale": res["rationale"],
            }
        )

    out_path = Path(args.out)
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
