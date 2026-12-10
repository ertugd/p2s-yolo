"""DIOR (Pascal VOC, horizontal boxes) -> YOLO format.

Split options:
  --split official (default): ImageSets/Main/{train,val,test}.txt -> <DIOR_ROOT>/yolo
  --split r721 --seed 0: all 23,463 images are shuffled with a fixed seed and split 7:2:1 (train/val/test)
                         -> <DIOR_ROOT>/yolo_721_s0. This is the partition of the paper.
Images are hard-linked, not copied (no extra disk space).
"""
import argparse
import os
import random
import shutil
import zipfile
import collections
import xml.etree.ElementTree as ET
from pathlib import Path

from paths import DIOR_ROOT as ROOT  # noqa: E402
ANN_ZIP = ROOT / "DIOR-20260927T143938Z-1-003" / "DIOR" / "Annotations.zip"
IMG_DIRS = [ROOT / "JPEGImages-trainval-002" / "JPEGImages-trainval",
            ROOT / "JPEGImages-test-001" / "JPEGImages-test"]
SPLIT_DIR = ROOT / "ImageSets" / "Main"
OUT = ROOT / "yolo"  # --split r721 ile dataset/yolo_721_s<seed>
SPLIT, SEED = "official", 0

# official DIOR class order
CLASSES = ["airplane", "airport", "baseballfield", "basketballcourt", "bridge",
           "chimney", "dam", "Expressway-Service-area", "Expressway-toll-station",
           "golffield", "groundtrackfield", "harbor", "overpass", "ship", "stadium",
           "storagetank", "tenniscourt", "trainstation", "vehicle", "windmill"]
CLS_ID = {c.lower(): i for i, c in enumerate(CLASSES)}


def find_image(stem):
    for d in IMG_DIRS:
        p = d / f"{stem}.jpg"
        if p.exists():
            return p
    raise FileNotFoundError(stem)


def link(src, dst):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def convert(xml_bytes):
    root = ET.fromstring(xml_bytes)
    w = float(root.find("size/width").text)
    h = float(root.find("size/height").text)
    lines, skipped = [], 0
    for obj in root.iter("object"):
        name = obj.find("name").text.strip().lower()
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = max(0.0, min(x1, x2)), min(w, max(x1, x2))
        y1, y2 = max(0.0, min(y1, y2)), min(h, max(y1, y2))
        if x2 - x1 < 1 or y2 - y1 < 1:
            skipped += 1
            continue
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"{CLS_ID[name]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines, skipped


def split_ids():
    """Official split (ImageSets/Main) or a random 7:2:1 split of all images with a fixed seed."""
    official = {s: [l.strip() for l in open(SPLIT_DIR / f"{s}.txt") if l.strip()] for s in ("train", "val", "test")}
    if SPLIT == "official":
        return official
    ids = sorted(official["train"] + official["val"] + official["test"])
    random.Random(SEED).shuffle(ids)
    n_tr, n_va = int(len(ids) * 0.7), int(len(ids) * 0.2)
    return {"train": sorted(ids[:n_tr]), "val": sorted(ids[n_tr:n_tr + n_va]), "test": sorted(ids[n_tr + n_va:])}


def main():
    z = zipfile.ZipFile(ANN_ZIP)
    stats = {}
    for split, ids in split_ids().items():
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
        cnt, skipped = collections.Counter(), 0
        for stem in ids:
            lines, s = convert(z.read(f"Annotations/Horizontal Bounding Boxes/{stem}.xml"))
            skipped += s
            for l in lines:
                cnt[int(l.split()[0])] += 1
            (OUT / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
            link(find_image(stem), OUT / "images" / split / f"{stem}.jpg")
        stats[split] = (len(ids), cnt, skipped)
        print(f"{split:5s}: {len(ids)} images, {sum(cnt.values())} objects, {skipped} invalid boxes skipped")

    yaml = [f"path: {OUT.as_posix()}", "train: images/train", "val: images/val",
            "test: images/test", f"nc: {len(CLASSES)}", "names:"]
    yaml += [f"  {i}: {c}" for i, c in enumerate(CLASSES)]
    (OUT / "data.yaml").write_text("\n".join(yaml) + "\n")
    print(f"\n{'class':26s} {'train':>7s} {'val':>7s} {'test':>7s}")
    for i, c in enumerate(CLASSES):
        print(f"{c:26s} " + " ".join(f"{stats[s][1][i]:7d}" for s in ("train", "val", "test")))
    print(f"\ndata.yaml -> {OUT / 'data.yaml'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["official", "r721"], default="official",
                    help="official: ImageSets/Main; r721: all images, random 7:2:1 (train/val/test)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    SPLIT, SEED = a.split, a.seed
    OUT = ROOT / ("yolo" if SPLIT == "official" else f"yolo_721_s{SEED}")
    main()
