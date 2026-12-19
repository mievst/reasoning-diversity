"""Проверка математических свидетельств на ручных контролях E1."""

from fractions import Fraction
from itertools import product


def parse_evidence(attempt: dict) -> list[tuple[Fraction, ...]] | None:
    """Разрешить только рациональные числа, без исполнения текста модели."""
    if not attempt["structure_ok"] or not attempt["json"]["steps"]:
        return None
    blocks = [step.get("evidence") for step in attempt["json"]["steps"]]
    if not all(isinstance(block, list) for block in blocks):
        return None
    evidence = [row for block in blocks for row in block]
    try:
        if not all(
            isinstance(row, list) and all(isinstance(x, str) for x in row) for row in evidence
        ):
            return None
        return [tuple(Fraction(x) for x in row) for row in evidence]
    except (ValueError, ZeroDivisionError):
        return None


def check_coins(evidence: list[tuple[Fraction, ...]], high: int, method: str, status: str) -> bool:
    """Проверить полный список оплат или контрпример к чётности."""
    solutions = {
        (x, y, z)
        for x, y, z in product(range(11), range(5), range(3))
        if 2 * x + 5 * y + high * z == 20
    }
    if status == "inapplicable":
        return (
            method == "parity"
            and len(evidence) == 1
            and len(evidence[0]) == 3
            and evidence[0] in solutions
            and evidence[0][1] % 2 == 1
        )
    if status != "applied" or any(len(row) != 3 for row in evidence):
        return False
    if method == "parity" and any(row[1] % 1 != 0 for row in evidence):
        return False
    actual = {(x, 2 * y if method == "parity" else y, z) for x, y, z in evidence}
    return actual == solutions and len(evidence) == len(solutions)


def check_roots(evidence: list[tuple[Fraction, ...]], right: int, method: str, status: str) -> bool:
    """Проверить расстояния до корней по коэффициентам обеих ветвей."""
    if len(evidence) != 1:
        return False
    (row,) = evidence
    if method == "common" and status == "applied":
        return len(row) == 1 and row[0] > 0 and 4 * row[0] ** 2 == right * row[0] ** 2 == 4
    if len(row) != 2:
        return False
    left, distance = row
    if not (left > 0 and distance > 0 and 4 * left**2 == right * distance**2 == 4):
        return False
    return (method == "branches" and status == "applied") or (
        method == "common" and status == "inapplicable" and left != distance
    )


def verify_control(attempt: dict, family: str, method: str, parameter: int) -> str:
    """Различить проверенный успех, неприменимость и верный итог без свидетельства."""
    evidence = parse_evidence(attempt)
    status = attempt["reported_status"]
    if evidence is not None:
        check = check_coins if family == "123" else check_roots
        if check(evidence, parameter, method, status):
            if status == "inapplicable":
                return "verified_inapplicable"
            return "verified_success" if attempt["correct"] else "wrong_answer"
    if attempt["correct"]:
        return "correct_without_verified_step"
    return "unverified"


def check_linear(row: tuple[Fraction, ...], data: list, method: str) -> bool:
    """Проверить подстановку или коэффициенты линейной комбинации."""
    a, b, c, d, e, f = map(Fraction, data)
    if method == "substitution" and len(row) == 3:
        index, intercept, slope = row
        if index not in (1, 2):
            return False
        x, y, target = (a, b, c) if index == 1 else (d, e, f)
        return intercept * x == target and slope * x == -y
    if method == "elimination" and len(row) == 2:
        m, n = row
        p, q = m * a + n * d, m * b + n * e
        return m != 0 and n != 0 and (p == 0) != (q == 0)
    return False


def check_quadratic(row: tuple[Fraction, ...], data: list, method: str) -> bool:
    """Проверить коэффициенты сдвига или обратного раскрытия скобок."""
    if len(row) != 3:
        return False
    a, b, c = map(Fraction, data)
    if method == "shift":
        h, linear, constant = row
        return linear == 2 * a * h + b == 0 and constant == a * h**2 + b * h + c
    leading, h, k = row
    return leading == a and -2 * leading * h == b and leading * h**2 + k == c


def check_gap(row: tuple[Fraction, ...], data: list, method: str) -> bool:
    """Проверить формулы Виета или ось симметрии и половину разности корней."""
    if len(row) != 2:
        return False
    k, a = map(Fraction, data)
    if method == "vieta":
        return row == (a, k * (a - k))
    return row == (a / 2, (a / 2 - k) ** 2)


PANEL_CHECKS = {"414": check_linear, "445": check_quadratic, "389": check_gap}


def verify_panel(attempt: dict, family: str, method: str, parameter: list) -> bool:
    """Зачесть верный итог с точным свидетельством запрошенной операции."""
    evidence = parse_evidence(attempt)
    return bool(
        attempt["correct"]
        and attempt["reported_status"] == "applied"
        and evidence is not None
        and len(evidence) == 1
        and PANEL_CHECKS[family](evidence[0], parameter, method)
    )
