#!/usr/bin/env python3
"""Этап 3 ТЗ №1: конвертация iron-lists.ndjson (OBB) в датасет YOLO.

Что делает:
  1. Читает аннотации из iron-lists.ndjson (повёрнутые рамки, класс "text").
  2. Делит листы на train/val/test 70/15/15 ПО ЛИСТАМ, seed=42
     (каждый кадр — уникальный лист, утечки по листам нет by design).
  3. Копирует изображения в data/yolo/images/<split>/ под безопасными
     латинскими именами (кириллица и пробелы в путях ломают часть тулчейна).
  4. Пишет метки YOLO OBB: "<cls> x1 y1 x2 y2 x3 y3 x4 y4" (нормализованные,
     прижаты к [0,1]) в data/yolo/labels/<split>/.
  5. Пишет data/yolo/data.yaml и data/splits.json (карта file->split для
     последующих этапов: OCR, оценка Exact Match/CER).

Запуск:  python scripts/convert_obb_to_yolo.py
Повторный запуск перезаписывает data/yolo и data/splits.json (seed фиксирован).
Зависимости: только stdlib.
"""

from __future__ import annotations

import csv
import json
import random
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NDJSON = ROOT / "iron-lists.ndjson"
RAW_DIR = ROOT / "data" / "raw"
YOLO_DIR = ROOT / "data" / "yolo"
SPLITS_JSON = ROOT / "data" / "splits.json"

SEED = 42
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}

NAME_RE = re.compile(
    r"^Труба №(?P<truba>\d+)\s+"
    r"Плавка №(?P<plavka>\S+)\s+"
    r"Лист №(?P<list>\d+)\.jpe?g$",
    re.IGNORECASE,
)


def sheet_id_of(filename: str) -> str:
    m = NAME_RE.match(filename)
    if not m:
        raise ValueError(f"Имя не по шаблону поставщика: {filename}")
    return f"{m['truba']}-{m['plavka']}-{m['list']}"


def load_records(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("type") != "image":
                continue
            records.append(rec)
    return records


def assign_splits(sheet_ids: list[str]) -> dict[str, str]:
    """sheet_id -> split, детерминированно по seed."""
    rng = random.Random(SEED)
    ids = sorted(sheet_ids)
    rng.shuffle(ids)
    n = len(ids)
    n_train = round(n * RATIOS["train"])
    n_val = round(n * RATIOS["val"])
    assign = {}
    for i, sid in enumerate(ids):
        if i < n_train:
            assign[sid] = "train"
        elif i < n_train + n_val:
            assign[sid] = "val"
        else:
            assign[sid] = "test"
    return assign


def clamp_box(points: list[float]) -> list[float] | None:
    """Прижать нормализованные координаты к [0,1]; отбросить вырожденные."""
    clamped = [min(max(v, 0.0), 1.0) for v in points]
    xs = clamped[0::2]
    ys = clamped[1::2]
    if max(xs) - min(xs) < 1e-4 or max(ys) - min(ys) < 1e-4:
        return None  # рамка схлопнулась за пределами кадра
    return [round(v, 6) for v in clamped]


def main() -> int:
    records = load_records(NDJSON)
    if not records:
        print("В ndjson нет записей type=image", file=sys.stderr)
        return 1

    # sheet_id уникален на кадр (иначе разбиение по листам сломается).
    sheet_ids = [sheet_id_of(r["file"]) for r in records]
    if len(set(sheet_ids)) != len(sheet_ids):
        print("ВНИМАНИЕ: есть дубли sheet_id — утечка кадров одного листа "
              "между сплитами возможна!", file=sys.stderr)

    split_of = assign_splits(sheet_ids)

    # Пересоздаём каталог датасета.
    if YOLO_DIR.exists():
        shutil.rmtree(YOLO_DIR)
    for split in RATIOS:
        (YOLO_DIR / "images" / split).mkdir(parents=True)
        (YOLO_DIR / "labels" / split).mkdir(parents=True)

    mapping_rows = []
    stats = {"kept": 0, "dropped_boxes": 0}
    for idx, rec in enumerate(records, start=1):
        filename = rec["file"]
        sid = sheet_id_of(filename)
        split = split_of[sid]
        safe_name = f"img_{idx:04d}.jpg"

        src = RAW_DIR / filename
        if not src.is_file():
            print(f"Нет файла на диске: {filename}", file=sys.stderr)
            return 1
        shutil.copy2(src, YOLO_DIR / "images" / split / safe_name)

        label_lines = []
        for box in rec.get("annotations", {}).get("obb", []):
            # box = [cls, x1, y1, x2, y2, x3, y3, x4, y4]
            points = clamp_box([float(v) for v in box[1:9]])
            if points is None:
                stats["dropped_boxes"] += 1
                continue
            stats["kept"] += 1
            label_lines.append("0 " + " ".join(str(v) for v in points))

        label_path = YOLO_DIR / "labels" / split / f"img_{idx:04d}.txt"
        label_path.write_text("\n".join(label_lines) + ("\n" if label_lines else ""),
                              encoding="utf-8")

        mapping_rows.append(
            {
                "safe_name": safe_name,
                "file": filename,
                "sheet_id": sid,
                "split": split,
                "orig_split": rec.get("split", ""),
                "n_boxes": len(label_lines),
            }
        )

    # data.yaml для ultralytics (task: obb).
    data_yaml = YOLO_DIR / "data.yaml"
    data_yaml.write_text(
        "# Автогенерация: scripts/convert_obb_to_yolo.py (seed=42)\n"
        "path: data/yolo\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: text\n",
        encoding="utf-8",
    )

    # splits.json — единый источник правды о сплитах для всех этапов.
    SPLITS_JSON.write_text(
        json.dumps(
            {"seed": SEED, "ratios": RATIOS, "images": mapping_rows},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )

    # Карта имён — удобно для ручной сверки и разметки.
    with (YOLO_DIR / "mapping.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(mapping_rows[0].keys()))
        writer.writeheader()
        writer.writerows(mapping_rows)

    counts = {s: sum(1 for r in mapping_rows if r["split"] == s) for s in RATIOS}
    print(f"Изображений: {len(mapping_rows)}  ->  {counts}")
    print(f"Рамок сохранено: {stats['kept']},  отброшено (за кадром): {stats['dropped_boxes']}")
    print(f"Датасет: {YOLO_DIR.relative_to(ROOT)}/  (data.yaml, mapping.csv)")
    print(f"Сплиты:  {SPLITS_JSON.relative_to(ROOT)}")
    print("\nОбучение детектора (ultralytics):")
    print("  pip install ultralytics")
    print("  yolo obb train data=data/yolo/data.yaml model=yolo11n-obb.pt epochs=50 imgsz=1280")
    return 0


if __name__ == "__main__":
    sys.exit(main())
