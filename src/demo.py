"""Test the 18-point feature extractor and ROC computation on synthetic inputs."""
import json
from pathlib import Path

import numpy as np

from features import extract
from geometry import CLIP_LEN, CLIPS, repair
from roc import roc_metrics


def example():
    # Toy coordinates in the order defined in geometry.POINTS.
    neutral = np.array([
        [-46, 18], [-31, 37], [0, 52], [31, 37], [46, 18],
        [-32, 0], [-22, -4], [-12, 0], [-22, 4],
        [12, 0], [22, -4], [32, 0], [22, 4], [0, 14],
        [-18, 27], [0, 24], [18, 27], [0, 30],
    ], dtype=np.float32)
    t = np.arange(CLIP_LEN * CLIPS) / 20
    points = np.tile(neutral, (len(t), 1, 1))
    phase = (t % 3.5) - 1.5
    points[:, [6, 8, 10, 12], 1] *= (1 - .98 * np.exp(-(phase / .09) ** 2))[:, None]
    points[:, 17, 1] += 4 * np.sin(2 * np.pi * 1.3 * t)
    points += np.random.default_rng(7).normal(0, .04, points.shape)
    points[20:22, 14] = np.nan
    return repair(points, np.isfinite(points).all(axis=2))


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "protocol" / "features.json"
    names = json.loads(path.read_text(encoding="utf-8"))
    general, blink = extract(example(), names["general"], names["blink"])
    assert general.shape == (12, 656) and np.isfinite(general).all()
    assert blink.shape == (12, 482) and np.isfinite(blink).all()
    assert roc_metrics([1, 0], [0.5, 0.5])["eer"] == 50.0
    print("Synthetic check passed. General", general.shape, "Blink candidates", blink.shape)
