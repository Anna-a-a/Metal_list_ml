#!/usr/bin/env python3
"""Этап 4 ТЗ №1: вырезка эталонных кропов маркировки для распознавания.

Режет исходные фото (data/raw/) по GT-рамкам из data/yolo/labels/,
выпрямляет поворот и сохраняет PNG-кропы в data/crops/<split>/.
Назначение: отлаживать распознавание (Tesseract/EasyOCR/дообучение)
не зависимости от качества детектора — детектор подменяется эталоном.

Выход:
  data/crops/<split>/<safe_name>__b<box_idx>.png
  data/crops/crops_index.json — crop -> (file, split, box_idx, points_px)

Запуск:
  pip install opencv-python
  python scripts/make_crops.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
YOLO_DIR = ROOT / "data" / "yolo"
SPLITS = ROOT / "data" / "splits.json"
CROPS_DIR = ROOT / "data" / "crops"

PAD_PX = 8          # запас вокруг рамки
MIN_SIDE_PX = 24    # слишком мелкие рамки пропускаем
UPSCALE = 3         # кропы мелкие — увеличиваем для OCR-моделей


def load_labels(split: str, safe_name: str) -> list[list[float]]:
    stem = Path(safe_name).stem  # safe_name хранится с расширением (.jpg)
    path = YOLO_DIR / "labels" / split / f"{stem}.txt"
    if not path.is_file():
        return []
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 9:
            boxes.append([float(v) for v in parts[1:]])
    return boxes


def main() -> int:
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        print(f"Нет зависимости: {exc}. pip install opencv-python", file=sys.stderr)
        return 1

    if not SPLITS.is_file():
        print("Нет data/splits.json — сначала scripts/convert_obb_to_yolo.py",
              file=sys.stderr)
        return 1

    splits = json.loads(SPLITS.read_text(encoding="utf-8"))

    if CROPS_DIR.exists():
        import shutil
        shutil.rmtree(CROPS_DIR)
    CROPS_DIR.mkdir(parents=True, exist_ok=True)

    index = []
    stats = {"saved": 0, "skipped_tiny": 0, "images_no_labels": 0}

    for rec in splits["images"]:
        safe_name, split = rec["safe_name"], rec["split"]
        boxes = load_labels(split, safe_name)
        if not boxes:
            stats["images_no_labels"] += 1
            continue

        img = cv2.imread(str(RAW_DIR / rec["file"]))
        if img is None:
            print(f"Не читается: {rec['file']}", file=sys.stderr)
            return 1
        h, w = img.shape[:2]

        out_dir = CROPS_DIR / split
        out_dir.mkdir(parents=True, exist_ok=True)

        for bi, pts_norm in enumerate(boxes):
            pts = np.array(
                [[pts_norm[2 * i] * w, pts_norm[2 * i + 1] * h] for i in range(4)],
                dtype=np.float32,
            )
            rect = cv2.minAreaRect(pts)  # ((cx, cy), (w_, h_), angle)
            (cx, cy), (rw, rh), angle = rect
            if min(rw, rh) < MIN_SIDE_PX:
                stats["skipped_tiny"] += 1
                continue

            # Поворачиваем весь кадр так, чтобы рамка стала по осям,
            # затем режем с запасом. Так проще и надёжнее прямого warp.
            m = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
            cos, sin = abs(m[0, 0]), abs(m[0, 1])
            nw = int(h * sin + w * cos)
            nh = int(h * cos + w * sin)
            m[0, 2] += nw / 2 - cx
            m[1, 2] += nh / 2 - cy
            rotated = cv2.warpAffine(
                img, m, (nw, nh), flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )

            # Координаты рамки в повёрнутом кадре (теперь она по осям).
            pts_r = (m @ np.vstack([pts.T, np.ones(4)])).T
            x1 = max(int(pts_r[:, 0].min()) - PAD_PX, 0)
            y1 = max(int(pts_r[:, 1].min()) - PAD_PX, 0)
            x2 = min(int(pts_r[:, 0].max()) + PAD_PX, nw)
            y2 = min(int(pts_r[:, 1].max()) + PAD_PX, nh)
            crop = rotated[y1:y2, x1:x2]
            if crop.size == 0:
                stats["skipped_tiny"] += 1
                continue

            # Текст на фото оказывается повёрнут на 180° относительно
            # минимального повёрнутугольника (конвенция угла OpenCV >= 4.5):
            # разворачиваем кроп, иначе OCR видит «вверх ногами».
            crop = cv2.rotate(crop, cv2.ROTATE_180)

            crop = cv2.resize(crop, None, fx=UPSCALE, fy=UPSCALE,
                              interpolation=cv2.INTER_CUBIC)
            crop_name = f"{Path(safe_name).stem}__b{bi}.png"
            cv2.imwrite(str(out_dir / crop_name), crop)

            index.append(
                {
                    "crop": f"{split}/{crop_name}",
                    "file": rec["file"],
                    "split": split,
                    "box_idx": bi,
                }
            )
            stats["saved"] += 1

    (CROPS_DIR / "crops_index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    by_split: dict[str, int] = {}
    for item in index:
        by_split[item["split"]] = by_split.get(item["split"], 0) + 1
    print(f"Кропов сохранено: {stats['saved']}  ->  {by_split}")
    print(f"Пропущено мелких рамок: {stats['skipped_tiny']}, "
          f"кадров без меток: {stats['images_no_labels']}")
    print(f"Индекс -> {CROPS_DIR.relative_to(ROOT)}/crops_index.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
