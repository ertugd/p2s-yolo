"""Dataset locations. By default the repository is expected at Dior/code/p2s-yolo, with
Dior/dataset (DIOR) and <parent of Dior>/VisDrone2019-DET. Override with environment variables."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIOR_ROOT = Path(os.environ.get("P2S_DIOR_ROOT", HERE.parents[1] / "dataset"))
VISDRONE_ROOT = Path(os.environ.get("P2S_VISDRONE_ROOT", HERE.parents[2] / "VisDrone2019-DET"))
DATASETS = {
    "dior": DIOR_ROOT / "yolo_721_s0" / "data.yaml",          # prepare_dior.py --split r721 --seed 0
    "dior_official": DIOR_ROOT / "yolo" / "data.yaml",        # prepare_dior.py (official split)
    "visdrone": VISDRONE_ROOT / "yolo" / "data.yaml",          # prepare_visdrone.py
}
