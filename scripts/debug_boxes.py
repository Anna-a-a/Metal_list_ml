#!/usr/bin/env python3
"""Отладка: рисует GT-рамки на исходных фото test-сплита.

Назначение: понять, попадают ли аннотации ndjson на текст маркировки.
Результат: data/tmp/debug_overlay_*.jpg — открыть глазами.

Запуск: python scripts/debug_boxes.py [--n 6]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
YOLO_DIR = ROOT / "data" / "yolo"
OUT_DIR = ROOT / "data" / "tmp"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()

    import cv2

    splits = json.loads((ROOT / "data" / "splits.json").read_text(encoding="utf-8"))
    test_recs = [r for r in splits["images"] if r["split"] == "test"][: args.n]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for rec in test_recs:
        stem = Path(rec["safe_name"]).stem
        label_path = YOLO_DIR / "labels" / "test" / f"{stem}.txt"
        img = cv2.imread(str(RAW_DIR / rec["file"]))
        if img is None or not label_path.is_file():
            print(f"Пропуск: {rec['file']}")
            continue
        h, w = img.shape[:2]
        if label_path.is_file():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) != 9:
                    continue
                pts = [(int(float(parts[1 + 2 * i]) * w), int(float(parts[2 + 2 * i]) * h))
                       for i in range(4)]
                cv2.polylines(img, [__import__("numpy").array(pts)], True, (0, 0, 255), 3)
        out = OUT_DIR / f"debug_overlay_{stem}.jpg"
        cv2.imwrite(str(out), img)
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
