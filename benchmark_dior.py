"""Preliminary benchmark (Table 3 of the paper): trains several nano YOLO models with identical settings on the
official DIOR partition, evaluates them on the test subset and compares the results.

Usage:
    python benchmark_dior.py                 # all models (finished runs are skipped, interrupted runs resume)
    python benchmark_dior.py --models yolo11n yolo26n
    python benchmark_dior.py --compare-only  # only rebuild the comparison tables and figures
"""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops, get_num_params

HERE = Path(__file__).resolve().parent
from paths import DATASETS  # noqa: E402
DATA = DATASETS["dior_official"]
PROJECT = HERE / "runs" / "dior"
RESULTS = HERE / "results" / "official" / "benchmark"

MODELS = {
    "yolov5n": "yolov5nu.pt",
    "yolov8n": "yolov8n.pt",
    "yolov9t": "yolov9t.pt",
    "yolov10n": "yolov10n.pt",
    "yolo11n": "yolo11n.pt",
    "yolo12n": "yolo12n.pt",
    "yolo26n": "yolo26n.pt",
}

TRAIN_ARGS = dict(
    data=str(DATA),
    epochs=100,
    imgsz=640,
    batch=16,
    seed=0,
    deterministic=True,
    workers=4,
    plots=True,
    verbose=True,
    exist_ok=True,
)

DEVICE = 0 if torch.cuda.is_available() else "cpu"


def train_finished(last_pt: Path) -> bool:
    # Ultralytics sets the checkpoint epoch to -1 when training has finished
    ckpt = torch.load(last_pt, map_location="cpu", weights_only=False)
    return ckpt.get("epoch", 0) == -1


def train(name, weights):
    run_dir = PROJECT / name
    last_pt = run_dir / "weights" / "last.pt"
    if last_pt.exists() and train_finished(last_pt):
        print(f"[{name}] training already finished, skipping.")
        return run_dir
    if last_pt.exists():
        print(f"[{name}] resuming interrupted training: {last_pt}")
        YOLO(str(last_pt)).train(resume=True)
    else:
        print(f"[{name}] training starts ({weights})")
        YOLO(weights).train(**TRAIN_ARGS, device=DEVICE, project=str(PROJECT), name=name)
    return run_dir


def evaluate(name, run_dir, project=None):
    project = project or PROJECT
    out_json = run_dir / "test_metrics.json"
    if out_json.exists():
        return json.loads(out_json.read_text())

    model = YOLO(str(run_dir / "weights" / "best.pt"))
    model.fuse()
    params = get_num_params(model.model)
    gflops = get_flops(model.model, TRAIN_ARGS["imgsz"])
    r = model.val(data=str(DATA), split="test", imgsz=TRAIN_ARGS["imgsz"], batch=16,
                  device=DEVICE, plots=True, project=str(project), name=f"{name}_test", exist_ok=True)

    names = r.names
    per_class = {names[int(c)]: float(ap) for c, ap in zip(r.ap_class_index, r.box.ap50)}
    per_class_5095 = {names[int(c)]: float(ap) for c, ap in zip(r.ap_class_index, r.box.ap)}

    train_time_h = None
    csv_path = run_dir / "results.csv"
    if csv_path.exists():
        rows = list(csv.DictReader(open(csv_path)))
        key = next((k for k in rows[0] if k.strip() == "time"), None)
        if key:
            train_time_h = float(rows[-1][key]) / 3600

    m = {
        "model": name,
        "precision": float(r.box.mp),
        "recall": float(r.box.mr),
        "mAP50": float(r.box.map50),
        "mAP50-95": float(r.box.map),
        "params_M": params / 1e6,
        "GFLOPs": gflops,
        "inference_ms": r.speed["inference"],
        "total_ms": sum(r.speed.values()),
        "FPS": 1000 / sum(r.speed.values()),
        "train_time_h": train_time_h,
        "ap50_per_class": per_class,
        "ap5095_per_class": per_class_5095,
    }
    out_json.write_text(json.dumps(m, indent=2))
    return m


def compare(names):
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in names:
        p = PROJECT / n / "test_metrics.json"
        if p.exists():
            rows.append(json.loads(p.read_text()))
    if not rows:
        print("No results to compare.")
        return
    rows.sort(key=lambda m: m["mAP50-95"], reverse=True)

    cols = ["model", "precision", "recall", "mAP50", "mAP50-95", "params_M", "GFLOPs",
            "inference_ms", "total_ms", "FPS", "train_time_h"]
    with open(RESULTS / "results_comparison.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for m in rows:
            w.writerow([m[c] if not isinstance(m[c], float) else round(m[c], 4) for c in cols])

    classes = list(rows[0]["ap50_per_class"].keys())
    with open(RESULTS / "per_class_ap50.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class"] + [m["model"] for m in rows])
        for c in classes:
            w.writerow([c] + [round(m["ap50_per_class"].get(c, 0), 4) for m in rows])

    print("\n" + "=" * 96)
    print(f"{'model':10s} {'P':>7s} {'R':>7s} {'mAP50':>7s} {'mAP50-95':>9s} {'Params(M)':>10s} "
          f"{'GFLOPs':>7s} {'inf(ms)':>8s} {'FPS':>7s} {'train(h)':>9s}")
    for m in rows:
        th = f"{m['train_time_h']:.2f}" if m["train_time_h"] else "-"
        print(f"{m['model']:10s} {m['precision']*100:7.2f} {m['recall']*100:7.2f} {m['mAP50']*100:7.2f} "
              f"{m['mAP50-95']*100:9.2f} {m['params_M']:10.2f} {m['GFLOPs']:7.1f} "
              f"{m['inference_ms']:8.2f} {m['FPS']:7.1f} {th:>9s}")
    print("=" * 96)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        labels = [m["model"] for m in rows]
        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        x = np.arange(len(rows))
        ax[0].bar(x - 0.2, [m["mAP50"] * 100 for m in rows], 0.4, label="mAP50")
        ax[0].bar(x + 0.2, [m["mAP50-95"] * 100 for m in rows], 0.4, label="mAP50-95")
        ax[0].set_xticks(x, labels, rotation=30)
        ax[0].set_ylabel("%")
        ax[0].set_title("DIOR test - dogruluk")
        ax[0].legend()
        ax[0].grid(axis="y", alpha=0.3)
        for m in rows:
            ax[1].scatter(m["inference_ms"], m["mAP50-95"] * 100, s=m["params_M"] * 40)
            ax[1].annotate(m["model"], (m["inference_ms"], m["mAP50-95"] * 100),
                           textcoords="offset points", xytext=(5, 5))
        ax[1].set_xlabel("inference (ms/image)")
        ax[1].set_ylabel("mAP50-95 (%)")
        ax[1].set_title("Hiz / dogruluk (nokta boyutu = parametre)")
        ax[1].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(RESULTS / "comparison.png", dpi=150)

        fig, ax = plt.subplots(figsize=(16, 6))
        wdt = 0.8 / len(rows)
        cx = np.arange(len(classes))
        for i, m in enumerate(rows):
            ax.bar(cx + i * wdt, [m["ap50_per_class"].get(c, 0) * 100 for c in classes], wdt, label=m["model"])
        ax.set_xticks(cx + 0.4 - wdt / 2, classes, rotation=45, ha="right")
        ax.set_ylabel("AP50 (%)")
        ax.set_title("DIOR test - AP50 per class")
        ax.legend(ncol=len(rows))
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(RESULTS / "per_class_ap50.png", dpi=150)
    except Exception as e:
        print(f"Grafik uretilemedi: {e}")
    print(f"Results: {RESULTS}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--compare-only", action="store_true")
    a = ap.parse_args()

    if not a.compare_only:
        print(f"Cihaz: {'GPU ' + torch.cuda.get_device_name(0) if DEVICE == 0 else 'CPU'}")
        for name in a.models:
            t0 = time.time()
            try:
                run_dir = train(name, MODELS[name])
                m = evaluate(name, run_dir)
                print(f"[{name}] test mAP50={m['mAP50']*100:.2f}  mAP50-95={m['mAP50-95']*100:.2f}  "
                      f"({(time.time() - t0) / 3600:.2f} saat)")
            except Exception as e:
                print(f"[{name}] HATA: {e!r} -> sonraki modele geciliyor")
            torch.cuda.empty_cache()
            compare(list(MODELS))
    compare(list(MODELS))


if __name__ == "__main__":
    main()
