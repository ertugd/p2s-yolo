"""Summarize the test results of all runs as mean and standard deviation over the seeds.

    python summarize.py                 # all datasets
    python summarize.py --data dior     # one dataset
    python summarize.py --csv results/summary.csv

Reads runs/<data>/<stage>/<exp>_s<seed>/test_metrics.json, written by train.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
KEYS = [("precision", "P"), ("recall", "R"), ("mAP50", "mAP50"), ("coco_AP75", "mAP75"), ("mAP50-95", "mAP50-95"),
        ("APs", "AP_S"), ("APm", "AP_M"), ("APl", "AP_L"), ("ARs", "AR_S"), ("ARm", "AR_M"), ("ARl", "AR_L")]
COST = [("params_M", "Params M"), ("GFLOPs", "GFLOPs"), ("inference_ms", "Inference ms"), ("FPS", "FPS"),
        ("train_time_h", "Train h")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    groups = defaultdict(list)
    for f in sorted((HERE / "runs").glob("*/*/*/test_metrics.json")):
        data, stage, name = f.parts[-4], f.parts[-3], f.parts[-2]
        if a.data and data != a.data:
            continue
        exp = re.sub(r"_s\d+$", "", name)
        groups[(data, stage, exp)].append(json.loads(f.read_text()))
    rows = []
    for (data, stage, exp), runs in groups.items():
        row = {"data": data, "stage": stage, "model": exp, "n": len(runs)}
        for k, lab in KEYS:
            v = [100 * r[k] for r in runs if k in r]
            row[lab] = f"{mean(v):.2f}" + (f" ± {stdev(v):.2f}" if len(v) > 1 else "") if v else "-"
        for k, lab in COST:
            v = [r[k] for r in runs if r.get(k) is not None]
            row[lab] = f"{mean(v):.2f}" if v else "-"
        rows.append(row)
    if not rows:
        print("no test_metrics.json found under runs/")
        return
    cols = list(rows[0])
    w = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    print("  ".join(c.ljust(w[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r[c]).ljust(w[c]) for c in cols))
    if a.csv:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(a.csv, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=cols)
            wr.writeheader()
            wr.writerows(rows)


if __name__ == "__main__":
    main()
