#!/usr/bin/env python3
"""Этап 2 ТЗ №1: baseline-оценка Tesseract (кандидат 1 из ТЗ).

Метрики (на выбранном сплите, по умолчанию test):
  - Exact Match итогового номера: распознанные Плавка+Лист == эталон
    (эталон из data/gt.jsonl, т.е. из имён файлов — подтверждено автором);
  - CER по всему распознанному тексту против эталонных строк.

Подготовка (один раз):
  brew install tesseract tesseract-lang
  pip install pytesseract pillow

Запуск:
  python scripts/eval_baseline.py                 # test-сплит
  python scripts/eval_baseline.py --split val     # другой сплит
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
GT_JSONL = ROOT / "data" / "gt.jsonl"
REPORT_CSV = ROOT / "reports" / "baseline.csv"

PLAVKA_RE = re.compile(r"Плавка\s*№?\s*(\d{4}-[0-9A-Za-zА-Яа-я]+)", re.IGNORECASE)
LIST_RE = re.compile(r"Лист\s*№?\s*(\d+)", re.IGNORECASE)
WS_RE = re.compile(r"\s+")


def norm(text: str) -> str:
    """Нормализация для CER: пробелы в один, без регистра."""
    return WS_RE.sub(" ", text).strip().lower()


def levenshtein(a: str, b: str) -> int:
    """Классическое расстояние редактирования (строки короткое)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(expected: str, recognized: str) -> float:
    dist = levenshtein(norm(expected), norm(recognized))
    return dist / max(len(norm(expected)), 1)


def parse_fields(text: str) -> tuple[str, str]:
    mp = PLAVKA_RE.search(text)
    ml = LIST_RE.search(text)
    return (mp.group(1) if mp else "", ml.group(1) if ml else "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = ap.parse_args()

    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        print(f"Нет зависимости: {exc}. pip install pytesseract pillow", file=sys.stderr)
        return 1

    gt_rows = [json.loads(line) for line in GT_JSONL.read_text(encoding="utf-8").splitlines() if line]
    subset = [r for r in gt_rows if r["split"] == args.split]
    if not subset:
        print(f"В сплите {args.split} нет записей", file=sys.stderr)
        return 1

    REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for row in subset:
        path = RAW_DIR / row["file"]
        text = pytesseract.image_to_string(Image.open(path), lang="rus+eng")
        plavka, lst = parse_fields(text)
        exact = (plavka == row["plavka"] and lst == row["list"] and plavka != "")
        expected_text = " ".join(row["expected_lines"])
        results.append(
            {
                "file": row["file"],
                "split": row["split"],
                "expected": expected_text,
                "recognized": norm(text),
                "gt_plavka": row["plavka"],
                "gt_list": row["list"],
                "pred_plavka": plavka,
                "pred_list": lst,
                "exact_match": int(exact),
                "cer": round(cer(expected_text, text), 4),
            }
        )

    with REPORT_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    n = len(results)
    em = sum(r["exact_match"] for r in results) / n
    avg_cer = sum(r["cer"] for r in results) / n
    print(f"Split: {args.split}  ({n} кадров)")
    print(f"Exact Match (Плавка+Лист): {em:.1%}   (цель ТЗ >= 75%)")
    print(f"CER (средний):             {avg_cer:.1%}   (цель ТЗ <= 15%)")
    print(f"Детализация -> {REPORT_CSV.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
