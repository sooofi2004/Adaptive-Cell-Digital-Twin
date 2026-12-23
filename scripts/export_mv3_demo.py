"""Export a standalone Persian presentation from the verified LOSO issue ledgers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from digital_twin.mv3_folds import SCHEDULE
from digital_twin.mv3_online import OnlineTwin, digest, encode

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "reports/experiments/mv3_online/search"


def bundle():
    cohort = json.loads((ROOT / "data/processed/mv3_online.json").read_text())["series"]
    manifest = json.loads((TABLE / "loso_manifest.json").read_text())
    if digest(cohort) != manifest["targets"] or len(cohort) != 15:
        raise ValueError("use the evaluated release")
    result = {}
    for uid, rows in sorted(cohort.items()):
        path = ROOT / "runs/mv3_search/loso" / (uid.replace("/", "_") + ".json")
        twin = OnlineTwin.load_checkpoint(path, through=25)
        if twin.uid != uid or json.loads(twin.checkpoint())["payload"]["history"] != rows:
            raise ValueError("mismatched demo input")
        cases = {}
        for origin, leads in SCHEDULE.items():
            items = sorted(
                (f for f in twin.ledger if f["origin"] == origin), key=lambda f: f["horizon"]
            )
            if [f["horizon"] for f in items] != leads:
                raise ValueError("missing lead")
            first = items[0]["search"]
            cases[origin] = dict(
                matches=first["matches"],
                rate=first["radial"],
                forecasts=[
                    {k: f["search"][k] for k in ("model", "radius", "candidates", "band", "risk")}
                    for f in items
                ],
            )
        result[uid] = dict(radius=[r["values"]["radius"] for r in rows], cases=cases)
    metrics = {}
    for mode in ("loso", "loco"):
        table = pd.read_csv(TABLE / f"{mode}.csv")
        metrics[mode] = table[table.group == "all"].iloc[0].to_dict()
    return dict(data=result, metrics=metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/mv3_search/MV3-Demo.html")
    args = parser.parse_args()
    template = (ROOT / "app/mv3_demo.html").read_text(encoding="utf-8")
    page = template.replace("MV3_EXPORT_DATA", encode(bundle()).replace("<", r"\u003c"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")
    print(args.out)
