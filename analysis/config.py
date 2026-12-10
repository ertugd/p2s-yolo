"""Paths for the P2S-YOLO analysis. Edit DATA if your dataset folders are elsewhere."""
import os
from pathlib import Path

import sys
HERE = Path(__file__).resolve().parent        # p2s-yolo/analysis
REPO = HERE.parent                            # p2s-yolo/
sys.path.insert(0, str(REPO))
from paths import DATASETS  # noqa: E402
DATA = {'dior': DATASETS['dior'].parent, 'vis': DATASETS['visdrone'].parent}
RUNS = REPO / 'runs'          # runs/<data>/<stage>/<exp>_s<seed>/weights/best.pt
VAL = HERE / 'val'            # stored test predictions (run_val.py)
OUT = HERE / 'out'            # statistics, Grad-CAM results
os.makedirs(OUT, exist_ok=True)


def weights(tag):
    """'dior__stage2__p2s_s0' -> runs/dior/stage2/p2s_s0/weights/best.pt"""
    return RUNS.joinpath(*tag.split('__')) / 'weights' / 'best.pt'
