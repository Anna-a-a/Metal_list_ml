#!/usr/bin/env python3
"""Сопоставление OCR-фрагментов с файлом-справочником (data/directory.csv).

Идея (ТЗ п.9, «похожие символы: шаблоны и словарь значений»): все 360
номеров Плавки/Листа известны заранее. Вместо распознавания номера с нуля
ищем в «сыром» OCR-тексте ВАРИАНТЫ известных номеров с учётом типовых
OCR-подстановок (В->8/B, Z->2, О->0, l->1...).

Использование:
    from directory_match import load_directory, resolve
    dir_rows = load_directory()
    plavka, lst = resolve("2023- 811431 19030-10o2 ...", dir_rows)
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIRECTORY_CSV = ROOT / "data" / "directory.csv"

# Подстановки, применяемые к OCR-тексту (в обе стороны от known-номера):
FOLD = {
    "О": "0", "о": "0", "o": "0",       # О/о -> 0
    "l": "1", "I": "1", "|": "1",       # l/I/| -> 1
    "б": "6", "Б": "6",                 # кириллическая б -> 6
    "З": "3",                           # кириллическая З -> 3
}

# Варианты букв в Плавке, которыми OCR может их заменить:
LETTER_VARIANTS = {
    "В": ("В", "B", "8"),
    "V": ("V", "W", "U"),
    "Z": ("Z", "2", "S"),
}

NON_ALNUM = re.compile(r"[^0-9A-ZА-Яa-я]")


def load_directory(path: Path = DIRECTORY_CSV) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fold(text: str) -> str:
    """Нормализация OCR-текста: верхний регистр, подстановки, только буковки/цифры."""
    out = []
    for ch in text.upper():
        out.append(FOLD.get(ch, ch))
    return "".join(NON_ALNUM.sub("", "".join(out)))


def _plavka_variants(plavka: str) -> list[str]:
    """Все OCR-варианты известного номера плавки (буквы -> похожие символы)."""
    variants = {plavka}
    # Буквы встречаются по одной на хвост; перебираем независимые замены.
    positions = [i for i, ch in enumerate(plavka) if ch in LETTER_VARIANTS]
    if not positions:
        return list(variants)
    import itertools

    for combo in itertools.product(*(LETTER_VARIANTS[plavka[i]] for i in positions)):
        chars = list(plavka)
        for pos, rep in zip(positions, combo):
            chars[pos] = rep
        variants.add("".join(chars))
    return list(variants)


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


YEAR_ANCHOR = "2023"  # все плавки датасета начинаются с 2023-; якорь для быстрого поиска


def match_plavka(cleaned: str, directory: list[dict],
                 max_mismatch: int = 1) -> str:
    """Известный номер плавки: точное вхождение или нечёткое сопоставление
    с <= max_mismatch опечатками (OCR теряет/дублирует символы).

    Перебираем только позиции якоря года — это дешёво и отсекает 99% справочника.
    """
    # Быстрый путь: точное вхождение.
    for row in directory:
        for variant in _plavka_variants(row["plavka"]):
            if fold(variant) in cleaned:
                return row["plavka"]

    # Нечёткий поиск по якорям года.
    best, best_d = "", max_mismatch + 1
    for idx in range(len(cleaned) - len(YEAR_ANCHOR) + 1):
        if cleaned[idx:idx + len(YEAR_ANCHOR)] != YEAR_ANCHOR:
            continue
        for row in directory:
            for variant in _plavka_variants(row["plavka"]):
                fv = fold(variant)
                for w in (len(fv) - 1, len(fv), len(fv) + 1):
                    seg = cleaned[idx:idx + w]
                    if len(seg) < len(fv) - 1:
                        continue
                    d = _levenshtein(fv, seg)
                    if d < best_d:
                        best, best_d = row["plavka"], d
    return best if best_d <= max_mismatch else ""


# Короткие номера (Лист №8, №3...) — ловушки для поиска подстрок: игнорируем.
MIN_LIST_LEN = 6


def match_list(cleaned: str, directory: list[dict], max_mismatch: int = 1) -> str:
    """Известный номер листа: точное вхождение или окно с <= max_mismatch опечатками."""
    known = sorted(
        {row["list"] for row in directory if len(row["list"]) >= MIN_LIST_LEN},
        key=len, reverse=True,
    )
    # Точное вхождение.
    for lst in known:
        if lst in cleaned:
            return lst
    # Окно с опечатками.
    best, best_mm = "", max_mismatch + 1
    for lst in known:
        n = len(lst)
        for start in range(len(cleaned) - n + 1):
            mm = sum(1 for a, b in zip(cleaned[start:start + n], lst) if a != b)
            if mm < best_mm:
                best, best_mm = lst, mm
                if mm == 0:
                    return lst
    return best if best_mm <= max_mismatch else ""


def resolve(ocr_text: str, directory: list[dict] | None = None) -> tuple[str, str]:
    """(plavka, list) по OCR-тексту и справочнику."""
    if directory is None:
        directory = load_directory()
    cleaned = fold(ocr_text)
    return match_plavka(cleaned, directory), match_list(cleaned, directory)


if __name__ == "__main__":
    # Самопроверка на фрагментах из реального прогона peek_ocr (кадр 64211):
    # эталон plavka=2023-В111431, list=190301002.
    directory = load_directory()
    # Порядок фрагментов — как их отдаёт eval_recognition (отсортировано
    # по позиции чтения): «2023-» стоит ПЕРЕД хвостом «811431».
    samples = [
        ("Tp42 22:00:23 JmJ I7ric 2023- 811431 17.09*7827*17040 MMK 19030-10o2",
         "2023-В111431", "190301002"),
        ("2023-V32005 12 3 4", "2023-V32005", ""),
    ]
    ok = True
    for text, want_p, want_l in samples:
        p, l = resolve(text, directory)
        status = "OK " if (p == want_p and l == want_l) else "FAIL"
        ok &= status == "OK "
        print(f"{status} -> plavka={p!r} (хотел {want_p!r}), list={l!r} (хотел {want_l!r})")
    print("Все проверки пройдены" if ok else "ЕСТЬ ПАДЕНИЯ")
