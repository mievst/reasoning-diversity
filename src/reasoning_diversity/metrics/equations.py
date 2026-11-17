r"""Div-Equ из Diversity-Aware Policy Optimization (Yao et al., arXiv 2505.23433).

Из ответа берутся все формулы в ``$...$`` до ``\boxed{``, содержащие ``=``, ``<``, ``>``,
``≤`` или ``≥``; каждая «чистится» (убираются пробелы, скобки, LaTeX-команды) и
отбрасывается, если после чистки в ней остались посторонние символы.
Div-Equ задачи = |уникальные уравнения| / |все уравнения| по k ответам.

Портировано из ``eval/clean_and_find_equ.py`` авторов
(https://github.com/nigelyaoj/R1_zero_Div, Apache-2.0, см. THIRD_PARTY_NOTICES.md).
Логика сохранена вместе с её особенностями — например, ``matrix`` вырезается раньше
``pmatrix``, а ``$$...$$`` разбирается нежадным ``\$.*?\$`` как у авторов, — чтобы
метрика совпадала с их числами. Не «исправлять» без отдельного флага.

Флаг — ``latex_delimiters=True``: формулы в ``\(...\)`` и ``\[...\]`` тоже считаются.
У авторов их нет, а многие модели (RL-Zero, базовые Qwen3.5) пишут только так: без флага
Div-Equ у них не определён на большей части задач.
"""

import re
from collections.abc import Sequence

_REMOVE = [
    "(", ")", "[", "]", "{", "}", "_", "\\\\", "\\", " ", "\n", "&", "}", "{", "\\",
    "left", "right", "begin", "end", "align", "text", "array", "cases", "matrix",
    "pmatrix", "bmatrix", "vmatrix", "Vmatrix", "mathbb", "mathbf", "mathcal", "times",
    "100%", "cdot",
]  # fmt: skip
_ALLOWED = re.compile(r"[\d+\-*/^().,!a-zA-Zπ<>=√e|{}']+")
_FORBIDDEN = ["***", "###", "|||", "___", "^^^", "~~~", "+++", "===", "\n", "=>", '"']
_INLINE_MATH = re.compile(r"\$.*?\$", re.DOTALL)


def clean_equation(eq: str) -> str | None:
    """Нормализовать формулу; None, если она отбрасывается (``check_and_clear_equation``)."""
    eq = eq.replace(" ", "").replace("\n", "").replace("^", "**")
    if eq.startswith("$") and eq.endswith("$"):
        eq = eq[1:-1].strip()
    if eq.startswith("\\begin{align*}") and eq.endswith("\\end{align*}"):
        eq = eq[len("\\begin{align*}") : -len("\\end{align*}")].strip()
    if not eq:
        return None
    for token in _REMOVE:
        eq = eq.replace(token, "")
    if not _ALLOWED.fullmatch(eq):
        return None
    if any(bad in eq for bad in _FORBIDDEN):
        return None
    return eq


def extract_equations(text: str, latex_delimiters: bool = False) -> list[str]:
    r"""Нормализованные уравнения и неравенства из ответа (``extract_equations``).

    Args:
        text: Ответ модели.
        latex_delimiters: Считать формулами и ``\(...\)``, ``\[...\]`` (у авторов — только ``$``).
    """
    idx = text.find("\\boxed{")
    if idx != -1:
        text = text[:idx]
    if latex_delimiters:
        for delimiter in ("\\(", "\\)", "\\[", "\\]"):
            text = text.replace(delimiter, "$")
    text = text.replace("\\leq", "<=").replace("\\geq", ">=")
    equations = []
    for eq in _INLINE_MATH.findall(text):
        if not any(sign in eq for sign in ("=", "<", ">", "≤", "≥")):
            continue
        cleaned = clean_equation(eq)
        if cleaned is not None:
            equations.append(cleaned)
    return equations


def div_equ(texts: Sequence[str], latex_delimiters: bool = False) -> float:
    """Div-Equ набора ответов на одну задачу: |уникальные| / |все| уравнения.

    Args:
        texts: Ответы на задачу.
        latex_delimiters: См. ``extract_equations``.

    Returns:
        Значение в (0, 1]; nan, если уравнений нет ни в одном ответе.
    """
    equations = [eq for text in texts for eq in extract_equations(text, latex_delimiters)]
    if not equations:
        return float("nan")
    return len(set(equations)) / len(equations)
