#!/usr/bin/env python3
"""Этап 4 ТЗ №1: оценка распознавания по GT-кропам (data/crops/).

В отличие от eval_baseline.py (цельные кадры, EM 0%/CER 98.6%) здесь:
  - вход — выпрямленные и увеличенные кропы строк маркировки;
  - распознанный текст прогоняется через домен-постобработку (postprocess.py);
  - Exact Match считается по полям Плавка/Лист на кадр;
  - CER — минимальное расстояние от OCR каждого кропа до любой эталонной
    строки кадра (учитывает, что кроп может содержать строку, не попавшую
    в эталон, например «толщину»).

Запуск (из окружения ocr):
  python scripts/eval_recognition.py [--engine tesseract] [--split test]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import warnings
from pathlib import Path

# Глушим косметический шум torch/EasyOCR (pin_memory/MPS и пр.).
warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from postprocess import normalize, parse_marking  # noqa: E402
import directory_match  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CROPS_DIR = ROOT / "data" / "crops"
GT_JSONL = ROOT / "data" / "gt.jsonl"
REPORT_DIR = ROOT / "reports"


def norm(text: str) -> str:
    return normalize(text).lower()


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def ocr_tesseract(crop_path: Path) -> str:
    import pytesseract
    from PIL import Image

    return pytesseract.image_to_string(
        Image.open(crop_path), lang="rus+eng", config="--psm 7"
    )


def make_easyocr_ocr():
    """EasyOCR без кириллицы: маркировка в основном цифры + латиница.

    allowlist режет мусор; кириллическая В в плавках будет прочитана как B/V —
    postprocess.parse_marking работает с этим корректно.

    Автоориентация: листы на конвейере лежат под произвольным углом, поэтому
    кроп пробуется в 4 поворотах (0/90/180/270), выбирается поворот с
    максимальной средней уверенностью. Ранний выход при уверенном результате.
    """
    import cv2
    import easyocr

    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    allow = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-№ "
    ROTATIONS = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE]

    def _score(img):
        results = reader.readtext(img, allowlist=allow, detail=1, paragraph=True)
        if not results:
            return "", 0.0
        text = " ".join(r[1] for r in results)
        conf = sum(float(r[2]) for r in results) / len(results)
        return text, conf

    def _ocr(crop_path: Path) -> str:
        img = cv2.imread(str(crop_path))
        if img is None:
            return ""
        best_text, best_conf = "", 0.0
        for rot in ROTATIONS:
            text, conf = _score(img if rot is None else cv2.rotate(img, rot))
            if conf > best_conf:
                best_text, best_conf = text, conf
            if best_conf >= 0.7 and len(best_text) >= 6:
                break  # уверенный результат — не тратим время на остальные повороты
        return best_text

    return _ocr


def eval_full_image(args) -> int:
    """Кандидат 2 из ТЗ: EasyOCR по целому кадру без кропов.

    Склейка всех найденных фрагментов + домен-постобработка. Проверяет,
    читается ли маркировка на фото в принципе, минуя геометрию кропов.
    """
    import time as _time

    gt = {
        json.loads(line)["file"]: json.loads(line)
        for line in GT_JSONL.read_text(encoding="utf-8").splitlines() if line
    }
    splits = json.loads((ROOT / "data" / "splits.json").read_text(encoding="utf-8"))
    subset = [r for r in splits["images"]
              if r["split"] == args.split and r["file"] in gt]
    if not subset:
        print(f"Для сплита {args.split} нет записей", file=sys.stderr)
        return 1

    print("Загрузка EasyOCR...")
    import easyocr
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    dir_rows = directory_match.load_directory() if args.engine == "easyocr_dict" else None

    import cv2

    ROTATIONS = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180,
                 cv2.ROTATE_90_COUNTERCLOCKWISE]

    def _scan(img_path: Path) -> tuple[str, str, str]:
        """OCR кадра во всех 4 ориентациях + словарь. Ранний выход,
        когда оба поля найдены (часть фото лежит вертикально)."""
        img = cv2.imread(str(img_path))
        best = ("", "", "")
        for rot in ROTATIONS:
            view = img if rot is None else cv2.rotate(img, rot)
            found = reader.readtext(view, detail=1)
            # Порядок чтения: сверху вниз, слева направо.
            found.sort(key=lambda r: (min(p[1] for p in r[0]), min(p[0] for p in r[0])))
            joined = " ".join(text for _, text, _ in found)
            if args.engine == "easyocr_dict":
                plavka, lst = directory_match.resolve(joined, dir_rows)
            else:
                p = parse_marking(joined)
                plavka, lst = p["plavka"], p["list"]
            if plavka and lst:
                return plavka, lst, joined
            if (plavka or lst) and not (best[0] or best[1]):
                best = (plavka, lst, joined)
        return best

    results = []
    t0 = _time.time()
    for i, rec in enumerate(subset, start=1):
        gt_row = gt[rec["file"]]
        plavka, lst, joined = _scan(ROOT / "data" / "raw" / rec["file"])
        pred = {"plavka": plavka, "list": lst}
        exact = pred["plavka"] == gt_row["plavka"] and pred["list"] == gt_row["list"]
        gt_text = " ".join(gt_row["expected_lines"])
        cer_val = levenshtein(norm(gt_text), norm(joined)) / max(len(norm(gt_text)), 1)
        results.append(
            {
                "file": rec["file"],
                "expected": gt_text,
                "recognized": norm(joined),
                "gt_plavka": gt_row["plavka"],
                "gt_list": gt_row["list"],
                "pred_plavka": pred["plavka"],
                "pred_list": pred["list"],
                "exact_match": int(exact),
                "cer": round(cer_val, 4),
            }
        )
        n_done = len(results)
        print(
            f"[{i}/{len(subset)}] EM={int(exact)} "
            f"(текущий EM {sum(r['exact_match'] for r in results)/n_done:.0%}, "
            f"осталось ~{( _time.time()-t0)/n_done*(len(subset)-i)/60:.1f} мин)",
            flush=True,
        )

    report_csv = REPORT_DIR / f"recognition_{args.engine}.csv"
    report_csv.parent.mkdir(parents=True, exist_ok=True)
    with report_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    n = len(results)
    em = sum(r["exact_match"] for r in results) / n
    avg_cer = sum(r["cer"] for r in results) / n
    print(f"Engine: {args.engine}   Split: {args.split}  ({n} кадров)")
    print(f"Exact Match (Плавка+Лист): {em:.1%}   (цель ТЗ >= 75%)")
    print(f"CER (средний):             {avg_cer:.1%}   (цель ТЗ <= 15%)")
    print(f"Детализация -> {report_csv.relative_to(ROOT)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="tesseract",
                    choices=["tesseract", "easyocr", "easyocr_full", "easyocr_dict"])
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    if args.engine in ("easyocr_full", "easyocr_dict"):
        return eval_full_image(args)

    if args.engine == "easyocr":
        print("Загрузка EasyOCR (первый запуск качает веса ~100 МБ)...")
        ocr_fn = make_easyocr_ocr()
    else:
        ocr_fn = ocr_tesseract

    index = json.loads((CROPS_DIR / "crops_index.json").read_text(encoding="utf-8"))
    gt = {
        json.loads(line)["file"]: json.loads(line)
        for line in GT_JSONL.read_text(encoding="utf-8").splitlines() if line
    }

    # Группируем кропы по исходным файлам.
    by_file: dict[str, list[dict]] = {}
    for item in index:
        if item["split"] == args.split:
            by_file.setdefault(item["file"], []).append(item)

    if not by_file:
        print(f"Для сплита {args.split} нет кропов — запусти make_crops.py", file=sys.stderr)
        return 1

    results = []
    items = sorted(by_file.items())
    t0 = time.time()
    for i, (fname, crops) in enumerate(items, start=1):
        gt_row = gt.get(fname)
        if gt_row is None:
            continue
        texts = []
        for crop in crops:
            try:
                texts.append(ocr_fn(CROPS_DIR / crop["crop"]))
            except Exception as exc:  # не роняем весь прогон
                print(f"OCR failed {crop['crop']}: {exc}", file=sys.stderr)
        joined = " ".join(texts)
        pred = parse_marking(joined)

        exact = pred["plavka"] == gt_row["plavka"] and pred["list"] == gt_row["list"]
        # CER: для каждого эталонного слова-строки — мин. расстояние по кропам.
        gt_lines = [norm(s) for s in gt_row["expected_lines"]]
        crop_norms = [norm(t) for t in texts if norm(t)]
        if crop_norms and gt_lines:
            cer = sum(
                min(levenshtein(g, c) for c in crop_norms) / max(len(g), 1)
                for g in gt_lines
            ) / len(gt_lines)
        else:
            cer = 1.0

        results.append(
            {
                "file": fname,
                "expected": " ".join(gt_row["expected_lines"]),
                "recognized": norm(joined),
                "gt_plavka": gt_row["plavka"],
                "gt_list": gt_row["list"],
                "pred_plavka": pred["plavka"],
                "pred_list": pred["list"],
                "exact_match": int(exact),
                "cer": round(cer, 4),
            }
        )
        n_done = len(results)
        em_so_far = sum(r["exact_match"] for r in results) / n_done
        eta = (time.time() - t0) / n_done * (len(items) - i)
        print(
            f"[{i}/{len(items)}] EM={exact and 1 or 0} "
            f"(текущий EM {em_so_far:.0%}, CER {sum(r['cer'] for r in results)/n_done:.2f}, "
            f"осталось ~{eta/60:.1f} мин): {fname[:60]}",
            flush=True,
        )

    report_csv = REPORT_DIR / f"recognition_{args.engine}.csv"
    report_csv.parent.mkdir(parents=True, exist_ok=True)
    with report_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    n = len(results)
    em = sum(r["exact_match"] for r in results) / n
    avg_cer = sum(r["cer"] for r in results) / n
    print(f"Engine: {args.engine}   Split: {args.split}  ({n} кадров, {len(index)} кропов всего)")
    print(f"Exact Match (Плавка+Лист): {em:.1%}   (цель ТЗ >= 75%)")
    print(f"CER (средний):             {avg_cer:.1%}   (цель ТЗ <= 15%)")
    print(f"Детализация -> {report_csv.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
