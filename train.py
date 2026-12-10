"""Train and test the four models of P2S-YOLO (Ultralytics 8.4.118).

Stage 1, from the COCO-pre-trained YOLOv11n weights (yolo11n.pt):
    baseline   YOLOv11n
    p2         YOLOv11n-P2 (P2 head, one stage); COCO weights copied with the layer-aligned transfer
Stage 2, from the stage-1 YOLOv11n model of seed 0 (runs/<data>/stage1/baseline_s0/weights/best.pt):
    control    YOLOv11n-control (same architecture, 100 more epochs)
    p2s        P2S-YOLO (P2 architecture, weights copied with the layer-aligned transfer, 100 more epochs)

Usage:
    python train.py --data dior --exp baseline --seeds 0 1 2
    python train.py --data dior --exp p2 --seeds 0 1 2
    python train.py --data dior --exp control p2s --seeds 0 1 2
    python train.py --data visdrone --exp baseline --seeds 0 && python train.py --data visdrone --exp control p2s --seeds 0
Each run is written to runs/<data>/<stage>/<exp>_s<seed>/ with test_metrics.json. Restarting the same command
continues an interrupted run.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paths import DATASETS  # noqa: E402

P2_CFG = HERE / "Modules" / "cfg" / "yolo11n-p2.yaml"
# Models with the P2 head use batch 8, because the stride-4 maps do not fit into 8 GB at batch 16.
# The library accumulates gradients to a nominal batch of 64, so the effective batch is the same for all models.
EXPERIMENTS = {
    "baseline": dict(stage="stage1", p2=False, batch=16),
    "p2":       dict(stage="stage1", p2=True, batch=8),
    "control":  dict(stage="stage2", p2=False, batch=16),
    "p2s":      dict(stage="stage2", p2=True, batch=8),
}
TRAIN_ARGS = dict(epochs=100, imgsz=640, deterministic=True, workers=4, plots=True, exist_ok=True)


def finished(last_pt: Path) -> bool:
    import torch
    return torch.load(last_pt, map_location="cpu", weights_only=False).get("epoch", 0) == -1


def train(exp: str, data: str, seed: int, batch: int | None, mem_frac: float | None) -> Path:
    import torch
    import ultralytics.data.build as ul_build
    from ultralytics import YOLO
    from Modules import load_pretrained

    # Ultralytics draws the data order from a fixed generator seed plus RANK; args.seed only sets the weight
    # initialization. After a full weight transfer, different seeds would give identical runs. Tying RANK to
    # the seed makes the seed change the order of the training images as well (seed 0 = library default).
    ul_build.RANK = ul_build.RANK + 1000 * seed
    if mem_frac and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(mem_frac, 0)
    e = EXPERIMENTS[exp]
    b = batch or e["batch"]
    name = f"{exp}_s{seed}" if batch is None else f"{exp}_b{b}_s{seed}"
    project = HERE / "runs" / data / e["stage"]
    run_dir = project / name
    last = run_dir / "weights" / "last.pt"

    def no_auto_batch(trainer):
        trainer._oom_retries = 3  # never halve the batch silently after an OOM in the first epoch

    if last.exists() and finished(last):
        print(f"[{name}] training finished, skipping")
    elif last.exists():
        model = YOLO(str(last)); model.add_callback("on_train_epoch_start", no_auto_batch); model.train(resume=True)
    else:
        if e["stage"] == "stage1":
            src = "yolo11n.pt"
        else:
            src = str(HERE / "runs" / data / "stage1" / "baseline_s0" / "weights" / "best.pt")
            if not Path(src).exists():
                raise FileNotFoundError(f"stage 2 needs the stage-1 YOLOv11n model of seed 0: {src}")
        if e["p2"]:
            model = YOLO(str(P2_CFG)); load_pretrained(model, src)
        else:
            model = YOLO(src)
        model.add_callback("on_train_epoch_start", no_auto_batch)
        model.train(**TRAIN_ARGS, data=str(DATASETS[data]), batch=b, seed=seed,
                    device=0 if torch.cuda.is_available() else "cpu", project=str(project), name=name)
    return run_dir


def evaluate(run_dir: Path, data: str) -> dict:
    out = run_dir / "test_metrics.json"
    if out.exists():
        return json.loads(out.read_text())
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops, get_num_params
    import coco_eval

    dev = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(run_dir / "weights" / "best.pt")); model.fuse()
    params, gflops = get_num_params(model.model), get_flops(model.model, 640)
    r = model.val(data=str(DATASETS[data]), split="test", imgsz=640, batch=16, device=dev, save_json=True, plots=True,
                  project=str(run_dir.parent), name=f"{run_dir.name}_test", exist_ok=True)
    names = r.names
    train_h = None
    if (run_dir / "results.csv").exists():
        rows = list(csv.DictReader(open(run_dir / "results.csv")))
        k = next((k for k in rows[0] if k.strip() == "time"), None)
        train_h = float(rows[-1][k]) / 3600 if k else None
    m = {"model": run_dir.name, "precision": float(r.box.mp), "recall": float(r.box.mr), "mAP50": float(r.box.map50),
         "mAP50-95": float(r.box.map), "params_M": params / 1e6, "GFLOPs": gflops, "inference_ms": r.speed["inference"],
         "total_ms": sum(r.speed.values()), "FPS": 1000 / sum(r.speed.values()), "train_time_h": train_h,
         "ap50_per_class": {names[int(c)]: float(a) for c, a in zip(r.ap_class_index, r.box.ap50)},
         "ap5095_per_class": {names[int(c)]: float(a) for c, a in zip(r.ap_class_index, r.box.ap)}}
    pred = run_dir.parent / f"{run_dir.name}_test" / "predictions.json"
    if pred.exists() and coco_eval.available():
        m.update(coco_eval.coco_metrics(pred, names, DATASETS[data].parent))
    out.write_text(json.dumps(m, indent=2))
    print(f"[{run_dir.name}] test mAP50 {m['mAP50']:.4f}  mAP50-95 {m['mAP50-95']:.4f}")
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", choices=["dior", "visdrone"], default="dior")
    ap.add_argument("--exp", nargs="+", choices=list(EXPERIMENTS), default=["p2s"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--batch", type=int, default=None, help="override the batch size (e.g. 16 for the additional P2S run)")
    ap.add_argument("--mem-frac", type=float, default=0.0, help="optional GPU memory cap, e.g. 0.85")
    a = ap.parse_args()
    for x in a.exp:
        for s in a.seeds:
            evaluate(train(x, a.data, s, a.batch, a.mem_frac or None), a.data)


if __name__ == "__main__":
    main()
