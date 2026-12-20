#!/usr/bin/env python3
"""Этап 1 ТЗ №1: эталонный текст (ground truth) из имён файлов.

Имена файлов выписаны ребятами с фото, поэтому блок "Плавка ... Лист ..."
считаем эталонным текстом маркировки (подтверждено автором 15.12).
"Труба №..." в эталон не включаем — по словам автора он не входит
в размеченную область на фото.

Что пишет:
  data/gt.jsonl — по одной записи на кадр:
    {file, safe_name, split, plavka, list, expected_text}
  expected_text — строки эталона в порядке сверху вниз; порядок строк
  на фото будет уточнён визуальной проверкой (см. notes/open_questions.md).

Запуск: python scripts/make_gt.py  (зависит от data/splits.json)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "splits.json"
GT_JSONL = ROOT / "data" / "gt.jsonl"

NAME_RE = re.compile(
    r"^Труба №\d+\s+"
    r"Плавка №(?P<plavka>\S+)\s+"
    r"Лист №(?P<list>\d+)\.jpe?g$",
    re.IGNORECASE,
)


def main() -> int:
    if not SPLITS.is_file():
        print("Нет data/splits.json — сначала запусти scripts/convert_obb_to_yolo.py",
              file=sys.stderr)
        return 1

    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    rows = []
    for rec in splits["images"]:
        m = NAME_RE.match(rec["file"])
        if not m:
            print(f"Имя не по шаблону: {rec['file']}", file=sys.stderr)
            return 1
        plavka = f"Плавка №{m['plavka']}"
        lst = f"Лист №{m['list']}"
        rows.append(
            {
                "file": rec["file"],
                "safe_name": rec["safe_name"],
                "split": rec["split"],
                "plavka": m["plavka"],
                "list": m["list"],
                # Порядок строк на фото уточняется; для полнотного текста
                # CER используем склейку с пробелом-разделителем строк.
                "expected_lines": [plavka, lst],
            }
        )

    with GT_JSONL.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts = {}
    for r in rows:
        counts[r["split"]] = counts.get(r["split"], 0) + 1
    print(f"Записей: {len(rows)}  ->  {counts}")
    print(f"Эталон -> {GT_JSONL.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
