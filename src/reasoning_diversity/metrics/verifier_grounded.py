"""Сравнение сигнатур в парном тесте approaches."""

from statistics import mean


def successful_attempts(cell: dict) -> list[bool]:
    """Для диагностики учитывать статус reader, для остальных ячеек брать оценку ответа."""
    return cell.get("applied_and_correct", cell["correct"])


def coverage_at_2(cells: dict, left: str, right: str) -> dict | None:
    """Сравнить AA, AB и BB на изменённых условиях с равными весами."""
    if left not in cells or right not in cells:
        return None
    aa, ab, bb = [], [], []
    for variant, cell in cells[left].items():
        if variant == "original":
            continue
        a = successful_attempts(cell)
        b = successful_attempts(cells[right][variant])
        if len(a) != len(b):
            raise ValueError("Для сравнения нужны одинаковые числа попыток")
        if len(a) < 2:
            return None
        # У запросов общий начальный seed. Берём разные индексы попыток
        # и для повторов, и для смеси, чтобы исключить совпадающие потоки.
        for x, y, scores in ((a, a, aa), (a, b, ab), (b, b, bb)):
            scores.append(
                mean(
                    success_x or success_y
                    for i, success_x in enumerate(x)
                    for j, success_y in enumerate(y)
                    if i != j
                )
            )
    if not ab:
        return None
    ca, mixed, cb = mean(aa), mean(ab), mean(bb)
    return {
        "aa": ca,
        "ab": mixed,
        "bb": cb,
        "premium": mixed - (ca + cb) / 2,
        "gain_over_best": mixed - max(ca, cb),
    }


def compare(signatures: dict[str, list[float]]) -> dict:
    """Среднее L1 по вариантам и четыре сравнения как в тесте парафразов."""

    def distance(left: str, right: str) -> float:
        return mean(abs(a - b) for a, b in zip(signatures[left], signatures[right], strict=True))

    within = [distance("a", "ap"), distance("b", "bp")]
    between = [distance("a", "b"), distance("ap", "bp")]
    return compare_distances(*within, *between)


def compare_distances(
    within_a: float, within_b: float, between_originals: float, between_paraphrases: float
) -> dict:
    """Один и тот же парный тест для любых попарных расстояний."""
    within = (within_a, within_b)
    between = (between_originals, between_paraphrases)
    return {
        "within_a": within[0],
        "within_b": within[1],
        "between_originals": between[0],
        "between_paraphrases": between[1],
        "concordance": mean((b > w) + 0.5 * (b == w) for b in between for w in within),
    }
