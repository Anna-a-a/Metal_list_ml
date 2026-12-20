#!/usr/bin/env python3
"""Этап 4 ТЗ №1: постобработка распознанного текста под домен маркировки.

Решает риски из ТЗ п.9 (похожие символы, кириллица/латиница):
  - нормализация пробелов/символа №;
  - разбор по шаблону «Плавка №XXXX-LETTERS», «Лист №NNN»;
  - исправление похожих символов с учётом позиции:
      * в номере Плавки (после дефиса) допустимы буквы В/V/Z (разные
        плавильные серии — см. notes/open_questions.md п.5), а цифровые
        символы чиним: О->0;
      * в номере Листа (только цифры): О->0, l/I->1, B->8, Z->2 (по
       风险提示 ТЗ; спорные Z->2 не применяем, т.к. в Плавках Z легальна,
        а в Листах по данным бывают только цифры);
  - извлечение дополнительных строк (толщина/габариты), если есть.

Модуль без внешних зависимостей; используется и оффлайн-оценкой, и
Streamlit-приложением.
"""

from __future__ import annotations

import re

# Ключевые слова допускают типовые OCR-подстановки (точечный шрифт):
# П->P/n/r, л->l/I/1, а->a/A, в->B, к->K, с->c, т->T, р->p, у->y, б->6.
_NUM = r"\s*[№#N]?\s*"  # № может быть прочитан как # или N
PLAVKA_RE = re.compile(
    r"[ПPпpnr]\s*[лlI1]\s*[аAа]\s*[вBb]\s*[кK]\s*[аAа]" + _NUM +
    r"(\d{4})[-—–\s]*([0-9A-Za-zА-Яа-я]+)",
    re.IGNORECASE,
)
LIST_RE = re.compile(
    r"[ЛlI1]\s*[и1lL]\s*[сCc]\s*[тT]" + _NUM + r"(\d+)", re.IGNORECASE
)
TRUBA_RE = re.compile(
    r"[Тт]\s*[рpP]\s*[уyY]\s*[б6]\s*[аAа]" + _NUM + r"(\d+)", re.IGNORECASE
)
DIGITS_RE = re.compile(r"\d+")

# Отображения похожих символов по позициям.
IN_LETTER_PART = {"0": "О"}   # в буквенной части плавки цифра 0 -> буква О редка;
                              # на практике чаще наоборот, поэтому не применяем.
IN_DIGITS = {"О": "0", "о": "0", "l": "1", "I": "1", "|": "1", "B": "8", "b": "8"}


def normalize(text: str) -> str:
    """Единый вид: № без пробелов-ловушек, дефисы нормализованы."""
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*№\s*", "№", text)
    text = re.sub(r"[—–]", "-", text)
    return text.strip()


def fix_digits_in_token(token: str) -> str:
    """Чиним похожие символы только внутри цифровых Runs токена."""
    def _fix(match: re.Match[str]) -> str:
        run = match.group(0)
        return "".join(IN_DIGITS.get(ch, ch) for ch in run)

    # Применяем замены по позициям: заменяем только не-цифровые символы,
    # стоящие среди цифр (контекст задаёт сам шаблон ниже).
    return _fix(DIGITS_RE, token) if any(c.isdigit() for c in token) else token


def fix_plavka(plavka: str) -> str:
    """Плавка вида 2023-В108382: буквы В/V/Z легальны, чиним О->0 в цифрах."""
    m = re.match(r"^(\d{4})-?([0-9A-Za-zА-Яа-я]+)$", plavka)
    if not m:
        return plavka
    year, tail = m.groups()
    # Внутри хвоста цифры могут содержать 'О' — чиним; буквы не трогаем.
    tail = "".join("0" if ch in ("О", "о") else ch for ch in tail)
    return f"{year}-{tail}"


def parse_marking(text: str) -> dict:
    """Извлечение полей из распознанного текста.

    Возвращает: {truba, plavka, list, extras: [строки]}, где plavka/list —
    исправленные значения или "" если поле не найдено.
    """
    text = normalize(text)
    out = {"truba": "", "plavka": "", "list": "", "extras": []}

    m = TRUBA_RE.search(text)
    if m:
        out["truba"] = m.group(1)

    m = PLAVKA_RE.search(text)
    if m:
        out["plavka"] = fix_plavka(f"{m.group(1)}-{m.group(2)}")

    m = LIST_RE.search(text)
    if m:
        # В листе по данным только цифры; чиним явные подмены букв (О->0 и т.п.).
        out["list"] = "".join(IN_DIGITS.get(ch, ch) for ch in m.group(1))
        out["list"] = re.sub(r"\D", "", out["list"]) or m.group(1)

    # Дополнительные строки (толщина/габариты): ищем явные ключевые слова.
    for mm in re.finditer(
        r"(?:Толщина|Width|Ширина|Длина|Length)\s*№?\s*([\d.,x×]+)",
        text, re.IGNORECASE,
    ):
        out["extras"].append(mm.group(0))

    return out


def exact_match(pred: dict, gt_plavka: str, gt_list: str) -> bool:
    """Итоговая метрика ТЗ: номер (Плавка+Лист) совпадает полностью."""
    return pred["plavka"] == gt_plavka and pred["list"] == gt_list and bool(gt_plavka)


if __name__ == "__main__":
    # Мини-самопроверка: python scripts/postprocess.py
    samples = [
        ("rlaBKa №2023-В108382 Лист №191401001", "2023-В108382", "191401001"),
        ("Плавка № 2023-Z33495 Лист №8", "2023-Z33495", "8"),
        ("Плавка №2023-О108382 Лист №191401001", "2023-0108382", "191401001"),
        ("труба №40329 плавка №2023-В108382 лист №191401001", "2023-В108382", "191401001"),
    ]
    ok = True
    for text, want_p, want_l in samples:
        p = parse_marking(text)
        status = "OK " if (p["plavka"], p["list"]) == (want_p, want_l) else "FAIL"
        ok &= status == "OK "
        print(f"{status} {text!r} -> plavka={p['plavka']!r} list={p['list']!r}")
    print("Все проверки пройдены" if ok else "ЕСТЬ ПАДЕНИЯ")
