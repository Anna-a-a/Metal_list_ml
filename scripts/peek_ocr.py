#!/usr/bin/env python3
"""Зонд: что EasyOCR видит на ЦЕЛЫХ оригинальных фото test-сплита.

Никаких кропов и поворотов — чистый факт: распознаётся ли маркировка
на исходных кадрах вообще. Печатает все находки с уверенностями.

Запуск: python scripts/peek_ocr.py [--n 3]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()

    splits = json.loads((ROOT / "data" / "splits.json").read_text(encoding="utf-8"))
    test_recs = [r for r in splits["images"] if r["split"] == "test"][: args.n]

    import easyocr

    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    for rec in test_recs:
        path = RAW_DIR / rec["file"]
        print(f"\n=== {rec['file']}")
        results = reader.readtext(str(path), detail=1)
        if not results:
            print("  (ничего не найдено)")
        for box, text, conf in results:
            print(f"  conf={conf:.2f}  {text!r}")
        print(f"  эталон: plavka={rec['sheet_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
