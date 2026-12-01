"""Create a tiny fake C-NMC / ALL-IDB2 tree for smoke-testing the pipeline
(no real data). Blasts are drawn as larger dark nuclei so the task is learnable."""
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def cell(blast: bool, rng: random.Random, size: int = 96) -> Image.Image:
    img = Image.new("RGB", (size, size), (235, 215, 225))
    d = ImageDraw.Draw(img)
    r = rng.randint(30, 40) if blast else rng.randint(16, 24)
    c = size // 2 + rng.randint(-5, 5)
    col = (70, 40, 120) if blast else (130, 90, 160)
    d.ellipse([c - r, c - r, c + r, c + r], fill=col)
    arr = np.asarray(img).astype(np.int16) + np.random.default_rng(rng.randint(0, 1 << 30)).integers(-12, 12, (size, size, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def main(root="data_synthetic", n_patients=24, per_patient=12):
    rng = random.Random(0)
    root = Path(root)
    for pid in range(n_patients):
        blast = pid % 2 == 0
        cls = "all" if blast else "hem"
        tag = f"{pid}" if blast else f"H{pid}"
        d = root / "cnmc" / f"fold_{pid % 3}" / cls
        d.mkdir(parents=True, exist_ok=True)
        for k in range(per_patient):
            cell(blast, rng).save(d / f"UID_{tag}_{k}_1_{cls}.bmp")
    ext = root / "allidb2"; ext.mkdir(parents=True, exist_ok=True)
    for i in range(40):
        cell(i % 2 == 1, rng).save(ext / f"Im{i:03d}_{i % 2}.tif")
    print("synthetic data in", root)


if __name__ == "__main__":
    main(*sys.argv[1:2])
