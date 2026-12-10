"""P2S-YOLO helpers: layer-aligned weight transfer."""
from pathlib import Path

from .transfer import load_pretrained

CFG_DIR = Path(__file__).resolve().parent / "cfg"
__all__ = ["load_pretrained", "CFG_DIR"]
