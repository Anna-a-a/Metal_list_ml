#!/usr/bin/env python3
"""Этап 0 ТЗ №1: инвентаризация архива и генерация файла-справочника.

Что делает:
  1. Обходит data/raw/*.jpg, проверяет читаемость и разрешение (ожидается 1280x720).
  2. Разбирает имена файлов по шаблону поставщика:
       "Труба №NNNNN Плавка №XXXX-YYYYYY Лист №NNNNNNNNN.jpg"
  3. Сопоставляет с annotated-датасетом iron-lists.ndjson (split, число OBB-равок).
  4. Пишет data/inventory.csv — полная инвентаризация.
  5. Пишет data/directory.csv — файл-справочник для проверки листов
     (п.6.4 ТЗ). Все листы из датасета помечены статусом "to_production"
     (допущение: датасет получен с приёмки — ТРЕБУЕТ подтверждения заказчика).
  6. Печатает сводку и находки (дубли, битые файлы, расхождения с ndjson).

Запуск:  python scripts/make_inventory.py
Зависимости: Pillow  (pip install pillow)
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
NDJSON = ROOT / "iron-lists.ndjson"
INVENTORY_CSV = ROOT / "data" / "inventory.csv"
DIRECTORY_CSV = ROOT / "data" / "directory.csv"

EXPECTED_SIZE = (1280, 720)
NAME_RE = re.compile(
    r"^Труба №(?P<truba>\d+)\s+"
    r"Плавка №(?P<plavka>[0-9]{4}-[0-9A-Za-z\u0410-\u042F\u0430-\u044F]+)\s+"
    r"Лист №(?P<list>\d+)\.jpe?g$",
    re.IGNORECASE,
)


def load_ndjson_index(path: Path) -> dict[str, dict]:
    """file -> {split, n_boxes} по записям type=image."""
    index: dict[str, dict] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("type") != "image":
                continue
            boxes = rec.get("annotations", {}).get("obb", [])
            index[rec["file"]] = {
                "split": rec.get("split", ""),
                "n_boxes": len(boxes),
                "width": rec.get("width"),
                "height": rec.get("height"),
            }
    return index


def check_image(path: Path) -> tuple[bool, int, int, str]:
    """Возвращает (readable, width, height, error)."""
    try:
        from PIL import Image

        with Image.open(path) as im:
            im.verify()  # дешёвая проверка целостности
        with Image.open(path) as im:
            return True, im.width, im.height, ""
    except ImportError:
        return False, 0, 0, "Pillow не установлен (pip install pillow)"
    except Exception as exc:  # битый/-obорванный файл
        return False, 0, 0, f"{type(exc).__name__}: {exc}"


def main() -> int:
    if not RAW_DIR.is_dir():
        print(f"Нет каталога {RAW_DIR}", file=sys.stderr)
        return 1
    if not NDJSON.is_file():
        print(f"Нет файла {NDJSON}", file=sys.stderr)
        return 1

    ndjson_index = load_ndjson_index(NDJSON)

    files = sorted(p for p in RAW_DIR.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    rows = []
    problems: list[str] = []
    name_counter: Counter[str] = Counter()

    for path in files:
        name = path.name
        name_counter[name] += 1
        m = NAME_RE.match(name)
        truba = m.group("truba") if m else ""
        plavka = m.group("plavka") if m else ""
        lst = m.group("list") if m else ""

        readable, w, h, err = check_image(path)
        size_ok = (w, h) == EXPECTED_SIZE
        meta = ndjson_index.get(name)

        if not m:
            problems.append(f"Имя не по шаблону поставщика: {name}")
        if not readable:
            problems.append(f"Битый/нечитаемый файл: {name} ({err})")
        elif not size_ok:
            problems.append(f"Неожиданное разрешение {w}x{h}: {name}")
        if meta is None:
            problems.append(f"Нет аннотаций в ndjson: {name}")
        elif meta.get("split") == "":
            problems.append(f"Нет split в ndjson: {name}")

        rows.append(
            {
                "file": name,
                "readable": int(readable),
                "width": w,
                "height": h,
                "size_ok": int(size_ok),
                "truba": truba,
                "plavka": plavka,
                "list": lst,
                "split": meta["split"] if meta else "",
                "n_boxes": meta["n_boxes"] if meta else 0,
                "in_ndjson": int(meta is not None),
            }
        )

    for name, cnt in name_counter.items():
        if cnt > 1:
            problems.append(f"Дублирующееся имя: {name} x{cnt}")

    files_on_disk = {r["file"] for r in rows}
    for name in sorted(set(ndjson_index) - files_on_disk):
        problems.append(f"Есть в ndjson, нет на диске: {name}")

    INVENTORY_CSV.parent.mkdir(parents=True, exist_ok=True)
    with INVENTORY_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Файл-справочник: ключ — тройка (труба, плавка, лист).
    directory = {}
    for r in rows:
        if r["truba"]:
            sheet_id = f"{r['truba']}-{r['plavka']}-{r['list']}"
            directory.setdefault(
                sheet_id,
                {
                    "sheet_id": sheet_id,
                    "truba": r["truba"],
                    "plavka": r["plavka"],
                    "list": r["list"],
                    "status": "to_production",  # допущение, см. докстринг
                    "file": r["file"],
                },
            )

    with DIRECTORY_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["sheet_id", "truba", "plavka", "list", "status", "file"]
        )
        writer.writeheader()
        writer.writerows(directory.values())

    # Сводка.
    splits = Counter(r["split"] for r in rows)
    boxes = Counter(r["n_boxes"] for r in rows if r["in_ndjson"])
    print(f"Файлов на диске:            {len(files)}")
    print(f"Записей в ndjson:           {len(ndjson_index)}")
    print(f"Читаемых, 1280x720:         "
          f"{sum(1 for r in rows if r['readable'] and r['size_ok'])}")
    print(f"Splits:                     {dict(splits)}")
    print(f"OBB-равок на кадр:          {dict(boxes)}")
    print(f"Уникальных листов (справочник): {len(directory)}")
    print(f"Инвентаризация -> {INVENTORY_CSV.relative_to(ROOT)}")
    print(f"Справочник      -> {DIRECTORY_CSV.relative_to(ROOT)}")

    if problems:
        print(f"\nНаходок: {len(problems)}")
        for p in problems[:30]:
            print(f"  - {p}")
        if len(problems) > 30:
            print(f"  ... и ещё {len(problems) - 30}")
        return 2
    print("\nНаходок нет — данные чистые.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
